import type { MemoryMatch, MemoryRecord, Store } from "../storage/store";

export interface TokenUsage {
  model: string;
  inputTokens: number;
  outputTokens: number;
  costUsd: number;
}

export const ZERO_USAGE: TokenUsage = {
  model: "",
  inputTokens: 0,
  outputTokens: 0,
  costUsd: 0,
};

/** Memories loaded for one turn by `load_context`. */
export interface MemoryContext {
  /** Preferences: always included, no vector search involved. */
  pinned: MemoryRecord[];
  /** Top-N by similarity x confidence x recency. */
  retrieved: MemoryMatch[];
  /**
   * Pinned preferences or the vector search failed: an empty list is a
   * failure, not "nothing relevant". The prompt says so to the model.
   */
  degraded?: true;
}

export const EMPTY_MEMORY_CONTEXT: MemoryContext = { pinned: [], retrieved: [] };

/**
 * Per-turn context injected into every tool.
 *
 * `userId` ALWAYS comes from the runtime (the authenticated session or the
 * channel adapter), never from a model argument. Tools are built by factories
 * that close over this object, and no tool schema has a `userId` field: the
 * model has no way to name a different owner.
 *
 * A new context is created for every turn.
 */
export interface AgentContext {
  store: Store;
  userId: string;
  threadId: string;
  /** Which adapter the turn came from ("cli", "web", ...). Informational. */
  channel: string;
  /**
   * Unique per turn. A pending confirmation records the turn that asked for
   * it, and a call from that same turn can never confirm it.
   */
  turnId: string;
  /**
   * Can third-party content (a document excerpt) be in this turn's context?
   * Set by the runtime, never by the model: in `load_context` from the thread
   * and its history, in the agent node before a batch that reads a document
   * runs, and by the tool that read it. While true, writes and destructive
   * actions refuse.
   */
  readExternalContent: boolean;
  /**
   * Actions this turn recorded a pending confirmation for. The runtime appends
   * the question to the reply (the user always sees what they would confirm)
   * and deletes the pendings if the turn fails.
   */
  askedConfirmations: string[];
  memory: MemoryContext;
}
