/**
 * Agent configuration: models, step limits, context window and cost table.
 */

/** Model for the agent turn. Override with `ANTHROPIC_MODEL`; it needs a row in PRICES. */
export const DEFAULT_MODEL = "claude-sonnet-5-5";

export function currentModel(): string {
  return process.env.ANTHROPIC_MODEL?.trim() || DEFAULT_MODEL;
}

/**
 * Auxiliary model: rolling summary, memory extraction and contradiction judging.
 * Cheap and tool-free — none of these jobs need the turn model.
 */
export const DEFAULT_AUX_MODEL = "claude-haiku-5-5";

export function auxModel(): string {
  return process.env.ANTHROPIC_AUX_MODEL?.trim() || DEFAULT_AUX_MODEL;
}

/**
 * Real embeddings (only when OPENAI_API_KEY is set). 1536 dims is plenty for a
 * single user's volume; in Postgres the `vector(1536)` column pins this, so
 * changing it there means a migration.
 */
export const EMBEDDING_MODEL = "text-embedding-3-small";
export const EMBEDDING_DIMENSIONS = 1536;

/** Max model calls per turn (guards against a tool-calling loop). */
export const MAX_AGENT_STEPS = 10;

/** How many history messages enter the context next to the rolling summary. */
export const HISTORY_WINDOW = 20;

/** Every how many messages the thread's rolling summary is recomputed. */
export const SUMMARY_INTERVAL = 15;

/**
 * Price per 1M tokens (USD).
 *
 * Check against the provider's pricing page when changing models: this table
 * feeds the budget guard, so a wrong number here is a wrong spending cap.
 * Cache write is the 5-minute TTL (1.25x input); only Anthropic has cache prices.
 */
interface Price {
  input: number;
  output: number;
  cacheRead?: number;
  cacheWrite?: number;
}

/** The most expensive row: unknown models are billed as this one. */
const FALLBACK_PRICE_MODEL = "claude-opus-5-5";

const PRICES: Record<string, Price> = {
  "claude-opus-5-5": { input: 4, output: 20, cacheRead: 0.2, cacheWrite: 5 },
  "claude-sonnet-5-5": { input: 2, output: 10, cacheRead: 0.1, cacheWrite: 2.5 },
  "claude-haiku-5-5": { input: 0.1, output: 0.5, cacheRead: 0.01, cacheWrite: 0.125 },
  // Embeddings have no output tokens. Cheap enough to look irrelevant, but
  // indexing a large document is thousands of tokens at once and the budget
  // guard has to see it.
  "text-embedding-3-small": { input: 0.02, output: 0 },
};

/**
 * USD cost of one call.
 *
 * `inputTokens` is the TOTAL input, cache included — that is what LangChain's
 * `usage_metadata` reports for Anthropic (input + cache_read + cache_creation).
 * The cache parts are taken out of the total and billed at their own price.
 *
 * An unknown model is billed at the most expensive price in the table: erring
 * high trips the cap early; erring low silently blows the bill.
 */
export function costUsd(
  model: string,
  inputTokens: number,
  outputTokens: number,
  cacheRead = 0,
  cacheWrite = 0,
): number {
  let p = PRICES[model];
  if (!p) {
    console.warn(`[agent] no price for model "${model}"; billing it as ${FALLBACK_PRICE_MODEL}.`);
    p = PRICES[FALLBACK_PRICE_MODEL]!;
  }
  const uncached = Math.max(0, inputTokens - cacheRead - cacheWrite);
  return (
    (uncached * p.input +
      cacheRead * (p.cacheRead ?? p.input) +
      cacheWrite * (p.cacheWrite ?? p.input) +
      outputTokens * p.output) /
    1_000_000
  );
}

export const DEFAULT_DAILY_BUDGET_USD = 1;

/**
 * Daily spend cap across every model call, in USD. Override with
 * AGENT_DAILY_BUDGET_USD; unset or empty means the default, 0 blocks every
 * turn. Anything else that is not a number >= 0 throws: silently falling back
 * to a default would run on a cap the operator did not choose.
 */
export function dailyBudgetUsd(): number {
  const raw = process.env.AGENT_DAILY_BUDGET_USD?.trim();
  if (!raw) return DEFAULT_DAILY_BUDGET_USD;
  const value = Number(raw);
  if (!Number.isFinite(value) || value < 0) {
    throw new Error(`AGENT_DAILY_BUDGET_USD must be a number >= 0 (USD per day), got "${raw}".`);
  }
  return value;
}
