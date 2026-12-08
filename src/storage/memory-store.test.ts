import { describe, it, expect } from "vitest";

import { MemoryStore, cosineSimilarity } from "./memory-store";
import type { NewMemory } from "./store";

const memory = (content: string, embedding: number[], extra: Partial<NewMemory> = {}): NewMemory => ({
  kind: "fact",
  content,
  embedding,
  confidence: 0.8,
  topic: "general",
  source: "cli",
  sourceThreadId: null,
  ...extra,
});

describe("MemoryStore — isolation by userId", () => {
  it("user B neither reads nor supersedes user A's memory", async () => {
    const store = new MemoryStore();
    const idA = await store.insertMemory("user-a", memory("Prefers window seats", [1, 0, 0]));
    const idB = await store.insertMemory("user-b", memory("Has a cat", [0, 1, 0]));

    expect(await store.matchMemories("user-b", [1, 0, 0], 10)).toEqual([
      expect.objectContaining({ id: idB }),
    ]);
    expect(await store.listMemories("user-b")).toHaveLength(1);

    // A leaked id is not enough: B cannot supersede or reinforce A's row.
    await store.supersedeMemories("user-b", [idA], idB);
    await store.reinforceMemory("user-b", idA, { confidence: 0.1 });

    const [a] = await store.listMemories("user-a");
    expect(a).toMatchObject({ id: idA, supersededBy: null, confidence: 0.8 });
  });

  it("a user cannot point their own memories at another user's row", async () => {
    const store = new MemoryStore();
    const idA = await store.insertMemory("user-a", memory("Prefers window seats", [1, 0]));
    const idB = await store.insertMemory("user-b", memory("Has a cat", [0, 1]));

    await expect(store.supersedeMemories("user-b", [idB], idA)).rejects.toThrow(/not found/);
    expect((await store.listMemories("user-b"))[0]).toMatchObject({ id: idB, supersededBy: null });
  });

  it("pending confirmations are scoped to the owner and the thread", async () => {
    const store = new MemoryStore();
    const thread = await store.createThread("user-a");
    const pending = { threadId: thread.id, key: "k", turnId: "t1", expiresAt: new Date(Date.now() + 60_000).toISOString() };
    await store.putPendingConfirmation("user-a", pending);

    await expect(store.putPendingConfirmation("user-b", pending)).rejects.toThrow();
    expect(await store.getPendingConfirmation("user-b", thread.id, "k")).toBeNull();
    expect(await store.takePendingConfirmation("user-b", thread.id, "k")).toBe(false);
    expect(await store.takePendingConfirmation("user-a", thread.id, "k")).toBe(true);
    expect(await store.takePendingConfirmation("user-a", thread.id, "k")).toBe(false);
  });

  it("threads, messages, expenses and usage are scoped to the owner", async () => {
    const store = new MemoryStore();
    const thread = await store.createThread("user-a");
    await store.insertMessages("user-a", thread.id, [
      { role: "user", content: [{ type: "text", text: "hi" }], toolCalls: null, toolCallId: null, toolName: null },
    ]);
    const expense = await store.addExpense("user-a", {
      description: "Coffee",
      amountUsd: 4.5,
      category: "food",
      date: "2026-03-01",
    });
    await store.insertUsage("user-a", {
      threadId: thread.id,
      model: "m",
      inputTokens: 1,
      outputTokens: 1,
      costUsd: 0.5,
      source: "turn",
    });

    expect(await store.getThread("user-b", thread.id)).toBeNull();
    expect(await store.listRecentMessages("user-b", thread.id, 10)).toEqual([]);
    await expect(store.insertMessages("user-b", thread.id, [])).rejects.toThrow();
    expect(await store.getExpense("user-b", expense.id)).toBeNull();
    expect(await store.deleteExpense("user-b", expense.id)).toBe(false);
    expect(await store.getExpense("user-a", expense.id)).not.toBeNull();
    expect(await store.sumCostSince("user-b", new Date(0))).toBe(0);
    expect(await store.sumCostSince("user-a", new Date(0))).toBeCloseTo(0.5);
  });
});

describe("MemoryStore — memories", () => {
  it("matchMemories ignores superseded memories", async () => {
    const store = new MemoryStore();
    const old = await store.insertMemory("u", memory("Rent is 1200 USD", [1, 0]));
    const replacement = await store.insertMemory("u", memory("Rent is 1400 USD", [0.9, 0.1]));
    await store.supersedeMemories("u", [old], replacement);

    const matches = await store.matchMemories("u", [1, 0], 10);
    expect(matches.map((m) => m.id)).toEqual([replacement]);
    // Superseded is kept, never deleted.
    expect(await store.listMemories("u", { includeSuperseded: true })).toHaveLength(2);
  });

  it("reinforcement reclassifies only a memory that is still general", async () => {
    const store = new MemoryStore();
    const general = await store.insertMemory("u", memory("a", [1]));
    const classified = await store.insertMemory("u", memory("b", [1], { topic: "health" }));
    await store.reinforceMemory("u", general, { confidence: 0.85, topicIfGeneral: "finances" });
    await store.reinforceMemory("u", classified, { confidence: 0.85, topicIfGeneral: "finances" });

    const byId = new Map((await store.listMemories("u")).map((m) => [m.id, m]));
    expect(byId.get(general)).toMatchObject({ topic: "finances", confidence: 0.85 });
    expect(byId.get(classified)).toMatchObject({ topic: "health", confidence: 0.85 });
  });

  it("replaceChunks leaves a single generation per document", async () => {
    const store = new MemoryStore();
    const doc = { id: "doc-1", title: "Notes" };
    await store.replaceChunks("u", doc, [{ content: "v1", embedding: [1, 0] }]);
    await store.replaceChunks("u", doc, [{ content: "v2", embedding: [1, 0] }]);
    expect((await store.matchChunks("u", [1, 0], 10)).map((c) => c.content)).toEqual(["v2"]);
  });
});

describe("cosineSimilarity", () => {
  it("is 1 for parallel vectors, 0 for orthogonal and for a zero vector", () => {
    expect(cosineSimilarity([1, 2], [2, 4])).toBeCloseTo(1);
    expect(cosineSimilarity([1, 0], [0, 1])).toBe(0);
    expect(cosineSimilarity([0, 0], [1, 1])).toBe(0);
  });

  it("refuses vectors of different sizes", () => {
    expect(() => cosineSimilarity([1], [1, 0])).toThrow(/mismatch/);
  });
});
