import type { AgentContext } from "../types";
import { createExpenseTools } from "./expenses";
import { createMemoryTools, type ToolOptions } from "./memory";

export type { ToolOptions };

/**
 * Tools whose output is third-party content. Calling one turns the
 * external-content lock on for the rest of the turn and of the thread.
 */
export const EXTERNAL_CONTENT_TOOLS: ReadonlySet<string> = new Set(["memory_search_documents"]);

/** Single source of the tool list, for the graph and for the test that iterates every schema. */
export function createTools(ctx: AgentContext, options: ToolOptions = {}) {
  return [...createExpenseTools(ctx), ...createMemoryTools(ctx, options)];
}
