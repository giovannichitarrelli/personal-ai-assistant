import { describe, it, expect, vi } from "vitest";

import { drainBackground, scheduleInBackground } from "./background";

describe("scheduleInBackground", () => {
  it("returns BEFORE the task finishes", async () => {
    // The module's whole requirement: memory extraction costs a model call and
    // must stay off the path of the reply.
    let finished = false;

    const start = Date.now();
    scheduleInBackground(async () => {
      await new Promise((r) => setTimeout(r, 60));
      finished = true;
    }, "test");
    const elapsed = Date.now() - start;

    expect(finished).toBe(false);
    expect(elapsed).toBeLessThan(30);

    await new Promise((r) => setTimeout(r, 100));
    expect(finished).toBe(true);
  });

  it("returns no promise — there is nothing to await by mistake", () => {
    const result = scheduleInBackground(async () => undefined, "test");
    expect(result).toBeUndefined();
  });

  it("swallows a task rejection instead of raising unhandledRejection", async () => {
    const spy = vi.spyOn(console, "error").mockImplementation(() => undefined);

    expect(() =>
      scheduleInBackground(async () => {
        throw new Error("failed in the background");
      }, "task X"),
    ).not.toThrow();

    await drainBackground();
    expect(spy).toHaveBeenCalled();
    expect(String(spy.mock.calls[0]?.[0])).toContain("task X");
    spy.mockRestore();
  });

  it("survives a synchronous error while building the task", () => {
    const spy = vi.spyOn(console, "error").mockImplementation(() => undefined);

    expect(() =>
      scheduleInBackground(() => {
        throw new Error("blew up before becoming a promise");
      }, "task Y"),
    ).not.toThrow();

    expect(spy).toHaveBeenCalled();
    spy.mockRestore();
  });
});

describe("drainBackground", () => {
  it("waits for pending tasks, including ones scheduled while draining", async () => {
    const done: string[] = [];
    scheduleInBackground(async () => {
      await new Promise((r) => setTimeout(r, 20));
      done.push("first");
      scheduleInBackground(async () => {
        await new Promise((r) => setTimeout(r, 20));
        done.push("second");
      }, "nested");
    }, "outer");

    await drainBackground();
    expect(done).toEqual(["first", "second"]);
  });

  it("resolves immediately when nothing is pending", async () => {
    await expect(drainBackground()).resolves.toBeUndefined();
  });
});
