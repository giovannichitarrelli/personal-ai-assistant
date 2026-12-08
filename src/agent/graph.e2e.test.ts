import { describe, it, expect } from "vitest";

import { MemoryStore } from "../storage/memory-store";
import { drainBackground } from "./background";
import { runTurn } from "./run-turn";

/**
 * Against the real APIs (Anthropic; OpenAI too when OPENAI_API_KEY is set).
 * Costs a few cents. Run with RUN_AGENT_E2E=1 ANTHROPIC_API_KEY=... npm test
 */
describe.skipIf(!process.env.RUN_AGENT_E2E)("agent end to end", () => {
  it("adds an expense from plain language", async () => {
    const store = new MemoryStore();
    const thread = await store.createThread("e2e-user");

    await runTurn({
      store,
      userId: "e2e-user",
      threadId: thread.id,
      channel: "test",
      text: "I spent 12.50 USD on lunch today, put it under food.",
    });

    const { rows: expenses } = await store.listExpenses("e2e-user");
    expect(expenses).toHaveLength(1);
    expect(expenses[0]!.amountUsd).toBe(12.5);
  }, 60_000);

  it("remembers a fact across threads", async () => {
    const store = new MemoryStore();
    const first = await store.createThread("e2e-user");
    await runTurn({
      store,
      userId: "e2e-user",
      threadId: first.id,
      channel: "test",
      text: "Please remember that my favorite color is teal.",
    });
    await drainBackground();

    const second = await store.createThread("e2e-user");
    const result = await runTurn({
      store,
      userId: "e2e-user",
      threadId: second.id,
      channel: "test",
      text: "What is my favorite color?",
    });

    expect(result.reply.toLowerCase()).toContain("teal");
  }, 90_000);
});
