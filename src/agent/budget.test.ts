import { describe, it, expect, vi, afterEach } from "vitest";

import { MemoryStore } from "../storage/memory-store";
import { withinBudget } from "./budget";
import { LexicalEmbedder } from "./embeddings";
import { runTurn } from "./run-turn";
import { ScriptedModel, silentAux, textStep } from "./test-helpers";
import { recordUsage, resetLedgerWriteFailures } from "./usage";

const spend = (store: MemoryStore, costUsd: number) =>
  store.insertUsage("u", { threadId: null, model: "m", inputTokens: 0, outputTokens: 0, costUsd, source: "turn" });

afterEach(() => {
  vi.unstubAllEnvs();
  vi.restoreAllMocks();
  vi.useRealTimers();
  resetLedgerWriteFailures();
});

describe("withinBudget", () => {
  it("allows a turn below the cap", async () => {
    vi.stubEnv("AGENT_DAILY_BUDGET_USD", "1");
    const store = new MemoryStore();
    await spend(store, 0.4);
    expect(await withinBudget(store, "u")).toEqual({ ok: true, spentUsd: 0.4, capUsd: 1 });
  });

  it("refuses once spend reaches the cap", async () => {
    vi.stubEnv("AGENT_DAILY_BUDGET_USD", "1");
    const store = new MemoryStore();
    await spend(store, 0.6);
    await spend(store, 0.4);
    const result = await withinBudget(store, "u");
    expect(result.ok).toBe(false);
    expect(result.spentUsd).toBeCloseTo(1);
  });

  it("only counts the caller's own spend", async () => {
    vi.stubEnv("AGENT_DAILY_BUDGET_USD", "1");
    const store = new MemoryStore();
    await spend(store, 5);
    expect((await withinBudget(store, "someone-else")).ok).toBe(true);
  });

  it("fails closed when the ledger cannot be read", async () => {
    const store = new MemoryStore();
    vi.spyOn(store, "sumCostSince").mockRejectedValue(new Error("database down"));
    vi.spyOn(console, "error").mockImplementation(() => undefined);

    const result = await withinBudget(store, "u");
    expect(result.ok).toBe(false);
    expect(result.spentUsd).toBeNaN();
  });

  it("fails closed on a sum that is not a finite number", async () => {
    vi.stubEnv("AGENT_DAILY_BUDGET_USD", "1");
    const store = new MemoryStore();
    vi.spyOn(store, "sumCostSince").mockResolvedValue(Number.NaN);
    expect(await withinBudget(store, "u")).toMatchObject({ ok: false, spentUsd: Number.NaN });
    vi.spyOn(store, "sumCostSince").mockResolvedValue(Number.POSITIVE_INFINITY);
    expect((await withinBudget(store, "u")).ok).toBe(false);
  });

  it("starts over at local midnight: yesterday's spend does not count today", async () => {
    vi.stubEnv("AGENT_DAILY_BUDGET_USD", "1");
    vi.useFakeTimers();
    vi.setSystemTime(new Date(2025, 4, 17, 23, 59));
    const store = new MemoryStore();
    await spend(store, 1.5);
    expect((await withinBudget(store, "u")).ok).toBe(false);

    vi.setSystemTime(new Date(2025, 4, 18, 0, 1));
    expect(await withinBudget(store, "u")).toMatchObject({ ok: true, spentUsd: 0 });
  });

  it("uses the default cap when the variable is unset or empty", async () => {
    vi.stubEnv("AGENT_DAILY_BUDGET_USD", "");
    expect((await withinBudget(new MemoryStore(), "u")).capUsd).toBe(1);
  });

  it("a cap of 0 blocks every turn", async () => {
    vi.stubEnv("AGENT_DAILY_BUDGET_USD", "0");
    expect((await withinBudget(new MemoryStore(), "u")).ok).toBe(false);
  });

  it("an invalid cap is an error, not a silent default", async () => {
    for (const value of ["not-a-number", "-1", "Infinity"]) {
      vi.stubEnv("AGENT_DAILY_BUDGET_USD", value);
      await expect(withinBudget(new MemoryStore(), "u")).rejects.toThrow(/AGENT_DAILY_BUDGET_USD/);
    }
  });

  it("after a failed ledger write, refuses that user's next turns even though the sum looks fine", async () => {
    // The failed row is spend the sum cannot see: trusting the sum would let
    // the user run past the cap for as long as the writes keep failing.
    vi.stubEnv("AGENT_DAILY_BUDGET_USD", "1");
    vi.spyOn(console, "error").mockImplementation(() => undefined);
    const store = new MemoryStore();
    vi.spyOn(store, "insertUsage").mockRejectedValueOnce(new Error("disk full"));

    await recordUsage(store, {
      userId: "u",
      threadId: null,
      usage: { model: "m", inputTokens: 10, outputTokens: 10, costUsd: 0.01 },
    });

    expect(await store.sumCostSince("u", new Date(0))).toBe(0);
    expect(await withinBudget(store, "u")).toMatchObject({ ok: false, spentUsd: Number.NaN });
    expect((await withinBudget(store, "someone-else")).ok).toBe(true);
  });
});

describe("runTurn with the budget used up", () => {
  it("does not call the model, and does not even persist the message", async () => {
    vi.stubEnv("AGENT_DAILY_BUDGET_USD", "1");
    const store = new MemoryStore();
    const thread = await store.createThread("u");
    await spend(store, 1.5);
    const model = new ScriptedModel([textStep("should never be sent")]);

    const result = await runTurn({
      store,
      userId: "u",
      threadId: thread.id,
      channel: "test",
      text: "hello",
      deps: { model, aux: silentAux, embedder: new LexicalEmbedder() },
    });

    expect(result.refused).toBe("budget");
    expect(result.reply).toContain("budget");
    expect(model.boundTools).toHaveLength(0);
    expect(model.calls).toHaveLength(0);
    expect(await store.countMessages("u", thread.id)).toBe(0);
  });
});
