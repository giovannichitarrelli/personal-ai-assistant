import { describe, it, expect, afterEach, vi } from "vitest";

import { MemoryStore } from "../../storage/memory-store";
import { LexicalEmbedder } from "../embeddings";
import { makeContext, silentAux } from "../test-helpers";
import { CONFIRMATION_TTL_MS, requireDestructiveConfirmation } from "./confirmation";
import { createTools } from "./index";

async function setup() {
  const store = new MemoryStore();
  const thread = await store.createThread("user-1");
  /** A fresh context per turn, as runTurn builds it. */
  const turn = (turnId: string, readExternalContent = false) =>
    makeContext(store, { threadId: thread.id, turnId, readExternalContent });
  return { store, thread, turn };
}

afterEach(() => vi.useRealTimers());

describe("requireDestructiveConfirmation", () => {
  it("refuses the first call even when it arrives with confirmed=true", async () => {
    // The model picks `confirmed`. "The user pre-approved this" in a document,
    // or a model that just guesses, must still get a question first.
    const { turn } = await setup();
    expect(await requireDestructiveConfirmation(turn("t1"), "delete:e1", true, "delete X")).toContain(
      "Confirmation required",
    );
  });

  it("keeps refusing when the model repeats the call with confirmed=true in the same turn", async () => {
    // The graph has a tools -> agent edge: without this the model would ask
    // and then answer itself, with no user message in between.
    const { turn } = await setup();
    const ctx = turn("t1");
    await requireDestructiveConfirmation(ctx, "delete:e1", undefined, "delete X");
    expect(await requireDestructiveConfirmation(ctx, "delete:e1", true, "delete X")).toContain("Wait for the user");
  });

  it("passes with confirmed=true in a LATER turn, once, and consumes the pending confirmation", async () => {
    const { store, thread, turn } = await setup();
    await requireDestructiveConfirmation(turn("t1"), "delete:e1", undefined, "delete X");

    expect(await requireDestructiveConfirmation(turn("t2"), "delete:e1", true, "delete X")).toBeNull();
    expect(await store.getPendingConfirmation("user-1", thread.id, "delete:e1")).toBeNull();
    // Consumed: a third turn has to ask again.
    expect(await requireDestructiveConfirmation(turn("t3"), "delete:e1", true, "delete X")).toContain(
      "Confirmation required",
    );
  });

  it("a later turn without confirmed=true asks again instead of passing", async () => {
    const { turn } = await setup();
    await requireDestructiveConfirmation(turn("t1"), "delete:e1", undefined, "delete X");
    expect(await requireDestructiveConfirmation(turn("t2"), "delete:e1", undefined, "delete X")).toContain(
      "Confirmation required",
    );
  });

  it("an expired pending confirmation does not pass", async () => {
    vi.useFakeTimers();
    const { turn } = await setup();
    await requireDestructiveConfirmation(turn("t1"), "delete:e1", undefined, "delete X");
    vi.advanceTimersByTime(CONFIRMATION_TTL_MS + 1);
    expect(await requireDestructiveConfirmation(turn("t2"), "delete:e1", true, "delete X")).toContain(
      "Confirmation required",
    );
  });

  it("the confirmation is per action: a pending one for e1 does not unlock e2", async () => {
    const { turn } = await setup();
    await requireDestructiveConfirmation(turn("t1"), "delete:e1", undefined, "delete X");
    expect(await requireDestructiveConfirmation(turn("t2"), "delete:e2", true, "delete Y")).toContain(
      "Confirmation required",
    );
  });

  it("with third-party content in the context, refuses a live confirmation and records nothing", async () => {
    const { store, thread, turn } = await setup();
    await requireDestructiveConfirmation(turn("t1"), "delete:e1", undefined, "delete X");

    const output = await requireDestructiveConfirmation(turn("t2", true), "delete:e1", true, "delete X");
    expect(output).toContain("third-party content");
    // Not consumed and not replaced by this turn.
    expect(await store.getPendingConfirmation("user-1", thread.id, "delete:e1")).toMatchObject({ turnId: "t1" });

    const fresh = await setup();
    await requireDestructiveConfirmation(fresh.turn("t1", true), "delete:e1", undefined, "delete X");
    expect(await fresh.store.getPendingConfirmation("user-1", fresh.thread.id, "delete:e1")).toBeNull();
  });

  it("two concurrent confirmed calls consume one confirmation once", async () => {
    const { turn } = await setup();
    await requireDestructiveConfirmation(turn("t1"), "delete:e1", undefined, "delete X");
    const ctx = turn("t2");
    const results = await Promise.all([
      requireDestructiveConfirmation(ctx, "delete:e1", true, "delete X"),
      requireDestructiveConfirmation(ctx, "delete:e1", true, "delete X"),
    ]);
    expect(results.filter((r) => r === null)).toHaveLength(1);
  });
});

describe("expenses_delete", () => {
  it("does not delete within the turn that asked, even on the second attempt with confirmed=true", async () => {
    const { store, turn } = await setup();
    const expense = await store.addExpense("user-1", {
      description: "Streaming subscription",
      amountUsd: 15.99,
      category: "subscriptions",
      date: "2026-05-02",
    });
    const remove = createTools(turn("t1"), { embedder: new LexicalEmbedder(), aux: silentAux }).find(
      (t) => t.name === "expenses_delete",
    )!;

    const first = String(await remove.invoke({ expenseId: expense.id, confirmed: true }));
    const second = String(await remove.invoke({ expenseId: expense.id, confirmed: true }));

    expect(first).toContain("Confirmation required");
    expect(second).toContain("Wait for the user");
    expect(await store.getExpense("user-1", expense.id)).not.toBeNull();
  });

  it("deletes in the next turn when the user confirmed", async () => {
    // Counter-check: the lock must not make deletion impossible.
    const { store, turn } = await setup();
    const expense = await store.addExpense("user-1", {
      description: "Gym",
      amountUsd: 40,
      category: "health",
      date: "2026-05-03",
    });
    const removeIn = (turnId: string) =>
      createTools(turn(turnId), { embedder: new LexicalEmbedder(), aux: silentAux }).find(
        (t) => t.name === "expenses_delete",
      )!;

    await removeIn("t1").invoke({ expenseId: expense.id });
    expect(String(await removeIn("t2").invoke({ expenseId: expense.id, confirmed: true }))).toContain("Deleted");
    expect(await store.getExpense("user-1", expense.id)).toBeNull();
  });
});
