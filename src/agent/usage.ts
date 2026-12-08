import type { Store, UsageSource } from "../storage/store";
import { costUsd } from "./config";
import type { TokenUsage } from "./types";

/**
 * Users whose ledger write failed in this process. The budget guard refuses
 * their next turns: a ledger that dropped a row counts less than what was
 * spent, so the cap can no longer be trusted. Cleared only by a restart, after
 * the store is fixed.
 *
 * Per process on purpose — it needs no store, which is what just failed. With
 * many instances (serverless) each one trips on its own failed write; the
 * read side of the guard is fail-closed too, so a store that is down for
 * everyone refuses everywhere.
 */
const failedLedgerWrites = new Set<string>();

export function ledgerWriteFailed(userId: string): boolean {
  return failedLedgerWrites.has(userId);
}

/** For tests. */
export function resetLedgerWriteFailures(): void {
  failedLedgerWrites.clear();
}

/**
 * Writes one row to the usage ledger, which the budget guard sums.
 *
 * Never throws: failing to account for a call must not take down the reply
 * that was already paid for. Instead it fails closed for the turns AFTER it
 * (see `failedLedgerWrites`).
 */
export async function recordUsage(
  store: Store,
  entry: { userId: string; threadId: string | null; usage: TokenUsage; source?: UsageSource },
): Promise<void> {
  try {
    await store.insertUsage(entry.userId, {
      threadId: entry.threadId,
      model: entry.usage.model,
      inputTokens: entry.usage.inputTokens ?? 0,
      outputTokens: entry.usage.outputTokens ?? 0,
      costUsd: entry.usage.costUsd ?? 0,
      source: entry.source ?? "turn",
    });
  } catch (error) {
    failedLedgerWrites.add(entry.userId);
    console.error("[agent] failed to record usage; refusing this user's next turns until restart:", error);
  }
}

/** The subset of LangChain's `usage_metadata` this module reads. */
interface UsageMetadataLike {
  input_tokens?: number;
  output_tokens?: number;
  input_token_details?: { cache_read?: number; cache_creation?: number };
}

/**
 * LangChain `usage_metadata` -> ledger usage, with cache pricing.
 *
 * Without usage (the provider sent none, the stream was cut midway) the spend
 * does NOT become zero: tokens are estimated at 3 characters per token of the
 * JSON-serialized input and output, the input billed as uncached and the output
 * at the output price. English runs closer to 4 characters per token and JSON
 * adds quotes and escapes, so the estimate errs high — and it logs an error. A
 * silent zero would blind the budget guard exactly when something is wrong.
 */
export function usageFromCall(
  model: string,
  metadata: unknown,
  estimate: { input: unknown; output: unknown },
): TokenUsage {
  const usage = metadata as UsageMetadataLike | undefined;
  if (typeof usage?.input_tokens !== "number" || typeof usage.output_tokens !== "number") {
    const tokens = (v: unknown) => Math.ceil(JSON.stringify(v ?? "").length / 3);
    const input = tokens(estimate.input);
    const output = tokens(estimate.output);
    console.error(
      `[agent] call to ${model} returned no usage_metadata; the ledger gets an estimate ` +
        `(${input} in / ${output} out).`,
    );
    return { model, inputTokens: input, outputTokens: output, costUsd: costUsd(model, input, output) };
  }
  const cacheRead = usage.input_token_details?.cache_read ?? 0;
  const cacheWrite = usage.input_token_details?.cache_creation ?? 0;
  return {
    model,
    inputTokens: usage.input_tokens,
    outputTokens: usage.output_tokens,
    costUsd: costUsd(model, usage.input_tokens, usage.output_tokens, cacheRead, cacheWrite),
  };
}
