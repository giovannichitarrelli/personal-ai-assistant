import type { Store } from "../storage/store";
import { dailyBudgetUsd } from "./config";
import { ledgerWriteFailed } from "./usage";

export interface BudgetResult {
  ok: boolean;
  /** NaN when the ledger could not be read or a write to it failed. */
  spentUsd: number;
  capUsd: number;
}

/**
 * Daily budget guard: sums today's ledger (local midnight of the process time
 * zone) and compares it with the cap.
 *
 * Fail-closed. If the ledger cannot be read, or a write to it failed earlier,
 * there is no reliable cap at all, so the turn is refused; the cost of erring
 * here is a "try again later", not lost data. A per-process rate limit would
 * not cover this: in serverless it counts per instance, not per user.
 *
 * Throws when AGENT_DAILY_BUDGET_USD is invalid: no turn runs on a cap nobody set.
 */
export async function withinBudget(store: Store, userId: string): Promise<BudgetResult> {
  const startOfDay = new Date();
  startOfDay.setHours(0, 0, 0, 0);
  const capUsd = dailyBudgetUsd();
  if (ledgerWriteFailed(userId)) return { ok: false, spentUsd: Number.NaN, capUsd };

  let spentUsd: number;
  try {
    spentUsd = await store.sumCostSince(userId, startOfDay);
  } catch (error) {
    console.error("[agent] budget guard could not read the usage ledger:", error);
    return { ok: false, spentUsd: Number.NaN, capUsd };
  }

  // A corrupt sum is treated like an unreadable ledger.
  if (!Number.isFinite(spentUsd)) return { ok: false, spentUsd: Number.NaN, capUsd };
  return { ok: spentUsd < capUsd, spentUsd, capUsd };
}
