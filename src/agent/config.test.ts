import { describe, it, expect, vi } from "vitest";

import { costUsd } from "./config";

describe("costUsd", () => {
  it("Opus 5.5: 1M uncached input = $4; 1M output = $20", () => {
    expect(costUsd("claude-opus-5-5", 1_000_000, 0)).toBeCloseTo(4);
    expect(costUsd("claude-opus-5-5", 0, 1_000_000)).toBeCloseTo(20);
  });

  it("cache is taken out of the input total and billed separately", () => {
    // 1M input, all of it read from cache.
    expect(costUsd("claude-opus-5-5", 1_000_000, 0, 1_000_000)).toBeCloseTo(0.2);
    // 1M input, all of it written to cache (5 min = 1.25x input).
    expect(costUsd("claude-opus-5-5", 1_000_000, 0, 0, 1_000_000)).toBeCloseTo(5);
    // Mixed: 200k uncached + 700k read + 100k written.
    expect(costUsd("claude-opus-5-5", 1_000_000, 0, 700_000, 100_000)).toBeCloseTo(
      0.8 + 0.14 + 0.5,
    );
  });

  it("the auxiliary model keeps its own price", () => {
    expect(costUsd("claude-haiku-5-5", 1_000_000, 1_000_000)).toBeCloseTo(0.6);
  });

  it("an unknown model warns and is billed at the highest price (errs high)", () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    expect(costUsd("made-up-model", 1_000_000, 0)).toBeCloseTo(4);
    expect(warn).toHaveBeenCalledWith(expect.stringContaining("made-up-model"));
    warn.mockRestore();
  });
});
