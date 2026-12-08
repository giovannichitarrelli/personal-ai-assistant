import { describe, it, expect } from "vitest";

import { MemoryStore, cosineSimilarity } from "../storage/memory-store";
import { vi } from "vitest";

import { LEXICAL_DIMENSIONS, LexicalEmbedder, OpenAIEmbedder, embedWithLedger } from "./embeddings";

const embedder = new LexicalEmbedder();
const one = async (text: string) => (await embedder.embed([text])).vectors[0]!;

describe("LexicalEmbedder (offline fake)", () => {
  it("is deterministic", async () => {
    expect(await one("My rent is 1200 USD")).toEqual(await one("My rent is 1200 USD"));
  });

  it("returns L2-normalized vectors of the fixed size", async () => {
    const v = await one("Prefers short answers in the morning");
    expect(v).toHaveLength(LEXICAL_DIMENSIONS);
    expect(Math.sqrt(v.reduce((s, x) => s + x * x, 0))).toBeCloseTo(1);
  });

  it("identical texts score 1, case and spacing aside", async () => {
    expect(cosineSimilarity(await one("Likes  green tea"), await one("likes green TEA"))).toBeCloseTo(1);
  });

  it("near-identical texts land above the 0.72 contradiction threshold", async () => {
    // The memory pipeline relies on this: a changed value must still reach
    // the contradiction judge instead of being stored as an unrelated fact.
    const sim = cosineSimilarity(await one("My rent is 1200 USD a month"), await one("My rent is 1400 USD a month"));
    expect(sim).toBeGreaterThan(0.72);
    expect(sim).toBeLessThan(1);
  });

  it("unrelated texts score low", async () => {
    expect(cosineSimilarity(await one("Has a dog named Pixel"), await one("Works night shifts"))).toBeLessThan(0.3);
  });

  it("keeps input order and costs nothing", async () => {
    const result = await embedder.embed(["alpha", "beta"]);
    expect(result.vectors[0]).toEqual(await one("alpha"));
    expect(result.vectors[1]).toEqual(await one("beta"));
    expect(result.costUsd).toBe(0);
  });

  it("rejects empty text", async () => {
    await expect(embedder.embed(["ok", "   "])).rejects.toThrow(/empty/);
  });
});

describe("OpenAIEmbedder", () => {
  it("without usage in the response, estimates tokens high instead of booking zero", async () => {
    vi.spyOn(console, "error").mockImplementation(() => undefined);
    const real = new OpenAIEmbedder("test-key");
    // Stand-in for the network call: data without `usage`.
    Object.assign(real, {
      client: {
        embeddings: {
          create: async ({ input }: { input: string[] }) => ({
            data: input.map((_, index) => ({ index, embedding: [1, 0] })),
          }),
        },
      },
    });

    const text = "x".repeat(300);
    const result = await real.embed([text]);

    expect(result.tokens).toBe(100);
    expect(result.costUsd).toBeGreaterThan(0);
    vi.restoreAllMocks();
  });
});

describe("embedWithLedger", () => {
  it("books an embedding row for the user", async () => {
    const store = new MemoryStore();
    const spy = { calls: 0 };
    const original = store.insertUsage.bind(store);
    store.insertUsage = async (userId, usage) => {
      spy.calls++;
      expect(usage).toMatchObject({ source: "embedding", model: "lexical-hash-256" });
      return original(userId, usage);
    };
    const vectors = await embedWithLedger(store, embedder, { userId: "u", texts: ["a b c"] });
    expect(vectors).toHaveLength(1);
    expect(spy.calls).toBe(1);
  });
});
