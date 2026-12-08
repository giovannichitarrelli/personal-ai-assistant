/**
 * Stand-ins shared by the tests. No API key is needed anywhere: the turn model
 * follows a script, the aux model answers by job name, embeddings are lexical.
 */
import { AIMessage, type BaseMessage } from "@langchain/core/messages";

import type { Store } from "../storage/store";
import type { AuxCall } from "./aux-model";
import type { TurnModel } from "./graph";
import { EMPTY_MEMORY_CONTEXT, type AgentContext } from "./types";

const USAGE = { input_tokens: 500, output_tokens: 30, total_tokens: 530 };

/** An assistant step that calls tools. */
export function toolStep(...calls: { name: string; args: Record<string, unknown> }[]): AIMessage {
  return new AIMessage({
    content: "",
    tool_calls: calls.map((c, i) => ({ ...c, id: `call-${c.name}-${i}-${Math.random().toString(36).slice(2, 8)}`, type: "tool_call" as const })),
    usage_metadata: USAGE,
  });
}

/** An assistant step that answers in text. */
export function textStep(text: string): AIMessage {
  return new AIMessage({ content: text, usage_metadata: USAGE });
}

/** Replays `script` one step per call and records what it was sent. */
export class ScriptedModel implements TurnModel {
  readonly calls: BaseMessage[][] = [];
  readonly boundTools: string[][] = [];

  constructor(private readonly script: AIMessage[]) {}

  bindTools(tools: { name: string }[]) {
    this.boundTools.push(tools.map((t) => t.name));
    return {
      invoke: async (messages: BaseMessage[]) => {
        this.calls.push(messages);
        return this.script.shift() ?? textStep("ok");
      },
    };
  }
}

/** Aux model that extracts nothing, judges nothing and summarizes to a fixed line. */
export const silentAux: AuxCall = async ({ name }) => ({
  output: name === "extract_memories" ? { memories: [] } : name === "judge_contradiction" ? { obsolete: [] } : { summary: "summary" },
  raw: new AIMessage({ content: "", usage_metadata: { input_tokens: 100, output_tokens: 10, total_tokens: 110 } }),
});

export function makeContext(store: Store, overrides: Partial<AgentContext> = {}): AgentContext {
  return {
    store,
    userId: "user-1",
    threadId: "thread-1",
    channel: "test",
    turnId: "turn-1",
    readExternalContent: false,
    askedConfirmations: [],
    memory: EMPTY_MEMORY_CONTEXT,
    ...overrides,
  };
}
