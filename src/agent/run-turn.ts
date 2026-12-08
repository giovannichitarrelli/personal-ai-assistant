import { randomUUID } from "node:crypto";

import type { AIMessage } from "@langchain/core/messages";

import type { Store } from "../storage/store";
import { anthropicAux } from "./aux-model";
import { scheduleInBackground } from "./background";
import { withinBudget } from "./budget";
import { defaultEmbedder } from "./embeddings";
import { RECURSION_LIMIT, createAgentGraph, type GraphDeps } from "./graph";
import { textOfContent } from "./history";
import { extractTurnMemories } from "./memory";
import { EMPTY_MEMORY_CONTEXT, type AgentContext, type TokenUsage } from "./types";

export interface TurnResult {
  reply: string;
  /**
   * Why the turn never reached the model, or null when it did.
   * `budget`: over the daily cap, or the ledger is unreadable or missed a write.
   */
  refused: "empty_message" | "budget" | null;
  usage: TokenUsage | null;
}

/**
 * One user turn, from any channel adapter (this CLI, a web route, a webhook).
 *
 * budget guard -> graph (which persists the user message with the rest of the
 * turn) -> schedule memory extraction. If the graph throws, nothing of the turn
 * is persisted: no orphan user message that a retry would duplicate, and no
 * pending confirmation the user never saw.
 */
export async function runTurn(params: {
  store: Store;
  userId: string;
  threadId: string;
  channel: string;
  text: string;
  deps?: GraphDeps;
}): Promise<TurnResult> {
  const { store, userId, threadId, channel } = params;
  const text = params.text.trim();
  if (!text) return { reply: "Say something and I will help.", refused: "empty_message", usage: null };

  // Before ANY model call. Fail-closed: an unreadable ledger refuses the turn.
  const budget = await withinBudget(store, userId);
  if (!budget.ok) {
    const reason = Number.isNaN(budget.spentUsd)
      ? "I could not check today's spending, so I am not calling the model."
      : `Today's AI budget is used up (${budget.spentUsd.toFixed(2)} of ${budget.capUsd.toFixed(2)} USD).`;
    return { reply: `${reason} Try again later.`, refused: "budget", usage: null };
  }

  const deps: GraphDeps = { ...params.deps, embedder: params.deps?.embedder ?? defaultEmbedder() };
  const ctx: AgentContext = {
    store,
    userId,
    threadId,
    channel,
    turnId: randomUUID(),
    readExternalContent: false,
    askedConfirmations: [],
    memory: EMPTY_MEMORY_CONTEXT,
  };
  let final;
  try {
    final = await createAgentGraph(ctx, deps).invoke({ input: text }, { recursionLimit: RECURSION_LIMIT });
  } catch (err) {
    // The user never saw the question: a pending left behind would let their
    // next unrelated "yes" (or a model's confirmed=true) pass.
    await store.deletePendingConfirmationsOfTurn(userId, ctx.turnId);
    throw err;
  }

  const last = final.messages.at(-1) as AIMessage | undefined;
  const lastText = last?.getType() === "ai" ? textOfContent(last.content).trim() : "";
  const answer =
    lastText ||
    (last?.tool_calls?.length
      ? "I stopped before finishing: this request needed more steps than I am allowed in one turn."
      : "I could not produce an answer this time.");
  // Deterministic, not left to the model: whatever it wrote, the user sees
  // exactly what a "yes" in their next message would confirm.
  const reply = ctx.askedConfirmations.reduce(
    (acc, action) => `${acc}\n\nConfirm: ${action}? Reply yes to proceed.`,
    answer,
  );

  // After the reply, off its path. When third-party content is in the context,
  // the assistant's text may quote it: the extractor then only sees the user's
  // own words, so planted text cannot become a permanent memory this way either.
  scheduleInBackground(
    () =>
      extractTurnMemories(
        { store, userId, threadId, source: channel, embedder: deps.embedder, aux: deps.aux ?? anthropicAux },
        { user: text, assistant: ctx.readExternalContent ? "" : reply },
      ),
    "memory extraction",
  );

  return { reply, refused: null, usage: final.usage };
}
