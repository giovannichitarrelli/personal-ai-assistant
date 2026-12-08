/**
 * Storage contract for the agent.
 *
 * Every method takes `userId` first and must filter by it. In production the
 * agent's tools run with a privileged database role that bypasses row-level
 * security, so this filter IS the access control: a method that accepts an id
 * without the owner would let one user read or mutate another user's rows as
 * soon as an id leaks.
 *
 * `MemoryStore` (memory-store.ts) is the in-memory implementation used by the
 * CLI and the tests. A Postgres + pgvector implementation fits the same shape.
 */

// ─── Threads and messages ───────────────────────────────────────────────────

export interface ThreadRecord {
  id: string;
  userId: string;
  title: string | null;
  /** Rolling summary of the messages that fell out of the history window. */
  summary: string | null;
  /**
   * When a turn of this thread last brought third-party content (a document
   * excerpt) into the context. Once set, every later turn of the thread runs
   * with the external-content lock on: the content (or the assistant's text
   * quoting it, or a summary derived from either) can still be in the context.
   * Porting to Postgres: backfill it for existing threads whose external
   * content already left the history window, or they come back unlocked.
   */
  externalContentAt: string | null;
  createdAt: string;
  updatedAt: string;
}

export type MessageRole = "user" | "assistant" | "tool";

export interface TextPart {
  type: "text";
  text: string;
}

/** Persisted content. Only text today; the array leaves room for other parts. */
export type ContentPart = TextPart | { type: string; [key: string]: unknown };

export interface MessageRow {
  role: MessageRole;
  content: ContentPart[] | null;
  /** Tool calls requested by an assistant message, as LangChain emits them. */
  toolCalls: unknown[] | null;
  /** On a `tool` message: the id of the call it answers. */
  toolCallId: string | null;
  toolName: string | null;
}

export interface StoredMessage extends MessageRow {
  id: string;
  threadId: string;
  createdAt: string;
}

// ─── Long-term memory ───────────────────────────────────────────────────────

export type MemoryKind = "fact" | "preference" | "episode";

/** `general` is the default; two different non-general topics never contradict each other. */
export const MEMORY_TOPICS = [
  "profile",
  "person",
  "goal",
  "decision",
  "health",
  "finances",
  "career",
  "family",
  "studies",
  "general",
] as const;
export type MemoryTopic = (typeof MEMORY_TOPICS)[number];

export interface NewMemory {
  kind: MemoryKind;
  content: string;
  embedding: number[];
  /** 0..1 */
  confidence: number;
  topic: MemoryTopic;
  /** Where it came from (channel name, "manual", ...). Informational. */
  source: string;
  sourceThreadId: string | null;
}

export interface MemoryRecord {
  id: string;
  kind: MemoryKind;
  content: string;
  confidence: number;
  topic: MemoryTopic;
  source: string;
  /** Id of the memory that replaced this one. Memories are never deleted. */
  supersededBy: string | null;
  createdAt: string;
  updatedAt: string;
}

export interface MemoryMatch extends MemoryRecord {
  /** Cosine similarity to the query, -1..1. */
  similarity: number;
}

// ─── Documents (RAG) ────────────────────────────────────────────────────────

export interface NewChunk {
  content: string;
  embedding: number[];
}

export interface ChunkMatch {
  id: string;
  documentId: string;
  title: string;
  chunkIndex: number;
  content: string;
  similarity: number;
}

// ─── Usage ledger ───────────────────────────────────────────────────────────

/** What the spend paid for. A closed set: the Postgres column has a CHECK on it. */
export type UsageSource = "turn" | "summary" | "memory" | "embedding";

export interface UsageRecord {
  threadId: string | null;
  model: string;
  inputTokens: number;
  outputTokens: number;
  costUsd: number;
  source: UsageSource;
}

// ─── Pending confirmations ──────────────────────────────────────────────────

/**
 * A destructive action the assistant asked the user to confirm. It can only be
 * confirmed by a LATER turn of the same thread, before `expiresAt`.
 */
export interface PendingConfirmation {
  threadId: string;
  /** Identifies the action, e.g. `expenses_delete:<id>`. */
  key: string;
  /** The turn that asked. A call from this same turn never confirms it. */
  turnId: string;
  /** ISO timestamp. */
  expiresAt: string;
}

// ─── Expenses (the demo domain) ─────────────────────────────────────────────

export interface NewExpense {
  description: string;
  amountUsd: number;
  category: string;
  /** YYYY-MM-DD */
  date: string;
}

export interface ExpenseRecord extends NewExpense {
  id: string;
  createdAt: string;
}

// ─── The contract ───────────────────────────────────────────────────────────

export interface Store {
  createThread(userId: string, title?: string | null): Promise<ThreadRecord>;
  getThread(userId: string, threadId: string): Promise<ThreadRecord | null>;
  /** No-op when the thread does not belong to `userId`. */
  updateThread(
    userId: string,
    threadId: string,
    patch: { title?: string | null; summary?: string | null; externalContentAt?: string | null },
  ): Promise<void>;
  countMessages(userId: string, threadId: string): Promise<number>;
  /** The newest `limit` messages, returned oldest first. */
  listRecentMessages(userId: string, threadId: string, limit: number): Promise<StoredMessage[]>;
  /** Appends in order; rows of one call keep their relative order. */
  insertMessages(userId: string, threadId: string, rows: MessageRow[]): Promise<void>;

  /** Most similar first. Superseded memories never match. */
  matchMemories(userId: string, embedding: number[], limit: number): Promise<MemoryMatch[]>;
  /** Returns the new memory id. */
  insertMemory(userId: string, memory: NewMemory): Promise<string>;
  /**
   * Sets the confidence of an existing memory and touches `updatedAt`. When
   * `topicIfGeneral` is given, the topic changes only if it is still `general`:
   * an already-classified memory is never reclassified by reinforcement.
   */
  reinforceMemory(
    userId: string,
    memoryId: string,
    update: { confidence: number; topicIfGeneral?: MemoryTopic },
  ): Promise<void>;
  /**
   * Marks `ids` as replaced by `byId`. Ids owned by another user are ignored;
   * throws when `byId` is not a memory of `userId`.
   */
  supersedeMemories(userId: string, ids: string[], byId: string): Promise<void>;
  /** Active `preference` memories, highest confidence then most recent first. */
  listPinnedPreferences(userId: string, limit: number): Promise<MemoryRecord[]>;
  /** Newest first. */
  listMemories(userId: string, options?: { includeSuperseded?: boolean }): Promise<MemoryRecord[]>;

  /** Replaces every chunk of the document (re-indexing never leaves two generations). */
  replaceChunks(
    userId: string,
    document: { id: string; title: string },
    chunks: NewChunk[],
  ): Promise<void>;
  /** Most similar first. */
  matchChunks(userId: string, embedding: number[], limit: number): Promise<ChunkMatch[]>;

  /** Upserts by (threadId, key). */
  putPendingConfirmation(userId: string, pending: PendingConfirmation): Promise<void>;
  getPendingConfirmation(userId: string, threadId: string, key: string): Promise<PendingConfirmation | null>;
  /**
   * Deletes the pending confirmation. True only for the caller that actually
   * removed it, so two concurrent calls cannot both consume one confirmation
   * (in Postgres: `delete ... returning`).
   */
  takePendingConfirmation(userId: string, threadId: string, key: string): Promise<boolean>;
  /** Deletes every pending confirmation recorded by `turnId` (a turn that failed). */
  deletePendingConfirmationsOfTurn(userId: string, turnId: string): Promise<void>;

  insertUsage(userId: string, usage: UsageRecord): Promise<void>;
  /** Sum of `costUsd` recorded at or after `since`. */
  sumCostSince(userId: string, since: Date): Promise<number>;

  addExpense(userId: string, expense: NewExpense): Promise<ExpenseRecord>;
  /** Newest date first. `total` and `totalUsd` cover every match, not just the returned page. */
  listExpenses(
    userId: string,
    options?: { since?: string; limit?: number },
  ): Promise<{ rows: ExpenseRecord[]; total: number; totalUsd: number }>;
  getExpense(userId: string, expenseId: string): Promise<ExpenseRecord | null>;
  /** True when a row owned by `userId` was deleted. */
  deleteExpense(userId: string, expenseId: string): Promise<boolean>;
}
