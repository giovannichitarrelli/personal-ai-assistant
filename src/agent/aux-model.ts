import { ChatAnthropic } from "@langchain/anthropic";
import type { BaseMessage } from "@langchain/core/messages";
import type { z } from "zod";

import { auxModel } from "./config";

export interface AuxRequest {
  /** Name of the forced output tool; also tells a test stand-in which job this is. */
  name: string;
  schema: z.ZodObject<z.ZodRawShape>;
  messages: BaseMessage[];
}

export interface AuxResponse {
  /** Unvalidated: the caller runs `schema.safeParse` AFTER booking the cost. */
  output: unknown;
  /** The raw model message, read for `usage_metadata`. */
  raw: { usage_metadata?: unknown; content?: unknown };
}

/**
 * One structured call to the auxiliary model (summary, memory extraction,
 * contradiction judging).
 *
 * A function type rather than a model instance so it can be injected: tests
 * pass a stand-in and never need an API key.
 */
export type AuxCall = (request: AuxRequest) => Promise<AuxResponse>;

export function requireAnthropicKey(): string {
  const apiKey = process.env.ANTHROPIC_API_KEY?.trim();
  if (!apiKey) throw new Error("ANTHROPIC_API_KEY is not set.");
  return apiKey;
}

/** Claude (Haiku by default) through `withStructuredOutput`, with the raw message kept for the ledger. */
export const anthropicAux: AuxCall = async ({ name, schema, messages }) => {
  const model = new ChatAnthropic({ model: auxModel(), apiKey: requireAnthropicKey(), maxTokens: 1024 });
  const result = await model.withStructuredOutput(schema, { name, includeRaw: true }).invoke(messages);
  return { output: result.parsed, raw: result.raw };
};
