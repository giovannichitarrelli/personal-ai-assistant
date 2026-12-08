import { randomUUID } from "node:crypto";

import type {
  ChunkMatch,
  ExpenseRecord,
  MemoryMatch,
  MemoryRecord,
  MemoryTopic,
  MessageRow,
  NewChunk,
  NewExpense,
  NewMemory,
  PendingConfirmation,
  StoredMessage,
  Store,
  ThreadRecord,
  UsageRecord,
} from "./store";

interface MemoryRow extends MemoryRecord {
  userId: string;
  embedding: number[];
  sourceThreadId: string | null;
}

interface ChunkRow {
  id: string;
  userId: string;
  documentId: string;
  title: string;
  chunkIndex: number;
  content: string;
  embedding: number[];
}

interface UsageRow extends UsageRecord {
  userId: string;
  createdAt: Date;
}

interface ExpenseRow extends ExpenseRecord {
  userId: string;
}

export function cosineSimilarity(a: number[], b: number[]): number {
  if (a.length !== b.length) {
    // Two embedders mixed in one index is a bug, not a low score.
    throw new Error(`Embedding size mismatch: ${a.length} vs ${b.length}.`);
  }
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    const x = a[i]!;
    const y = b[i]!;
    dot += x * y;
    na += x * x;
    nb += y * y;
  }
  return na === 0 || nb === 0 ? 0 : dot / Math.sqrt(na * nb);
}

const now = () => new Date().toISOString();

function toMemoryRecord(row: MemoryRow): MemoryRecord {
  return {
    id: row.id,
    kind: row.kind,
    content: row.content,
    confidence: row.confidence,
    topic: row.topic,
    source: row.source,
    supersededBy: row.supersededBy,
    createdAt: row.createdAt,
    updatedAt: row.updatedAt,
  };
}

function toExpenseRecord(row: ExpenseRow): ExpenseRecord {
  const { userId: _owner, ...record } = row;
  return { ...record };
}

/**
 * In-memory `Store` with real cosine similarity. Not persistent: the process
 * is the database. Every read returns copies, so callers cannot mutate state
 * behind the owner filter.
 */
export class MemoryStore implements Store {
  private threads = new Map<string, ThreadRecord>();
  private messages: (StoredMessage & { userId: string })[] = [];
  private memories: MemoryRow[] = [];
  private chunks: ChunkRow[] = [];
  private usage: UsageRow[] = [];
  private expenses: ExpenseRow[] = [];
  private pendingConfirmations: (PendingConfirmation & { userId: string })[] = [];

  private ownThread(userId: string, threadId: string): ThreadRecord | undefined {
    const thread = this.threads.get(threadId);
    return thread && thread.userId === userId ? thread : undefined;
  }

  async createThread(userId: string, title: string | null = null): Promise<ThreadRecord> {
    const at = now();
    const thread: ThreadRecord = {
      id: randomUUID(),
      userId,
      title,
      summary: null,
      externalContentAt: null,
      createdAt: at,
      updatedAt: at,
    };
    this.threads.set(thread.id, thread);
    return { ...thread };
  }

  async getThread(userId: string, threadId: string): Promise<ThreadRecord | null> {
    const thread = this.ownThread(userId, threadId);
    return thread ? { ...thread } : null;
  }

  async updateThread(
    userId: string,
    threadId: string,
    patch: { title?: string | null; summary?: string | null; externalContentAt?: string | null },
  ): Promise<void> {
    const thread = this.ownThread(userId, threadId);
    if (!thread) return;
    if (patch.title !== undefined) thread.title = patch.title;
    if (patch.summary !== undefined) thread.summary = patch.summary;
    if (patch.externalContentAt !== undefined) thread.externalContentAt = patch.externalContentAt;
    thread.updatedAt = now();
  }

  async countMessages(userId: string, threadId: string): Promise<number> {
    return this.messages.filter((m) => m.userId === userId && m.threadId === threadId).length;
  }

  async listRecentMessages(userId: string, threadId: string, limit: number): Promise<StoredMessage[]> {
    const own = this.messages.filter((m) => m.userId === userId && m.threadId === threadId);
    return own.slice(Math.max(0, own.length - limit)).map(({ userId: _owner, ...m }) => structuredClone(m));
  }

  async insertMessages(userId: string, threadId: string, rows: MessageRow[]): Promise<void> {
    if (!this.ownThread(userId, threadId)) throw new Error("Thread not found.");
    const at = now();
    for (const row of rows) {
      this.messages.push({ ...structuredClone(row), id: randomUUID(), threadId, userId, createdAt: at });
    }
  }

  async matchMemories(userId: string, embedding: number[], limit: number): Promise<MemoryMatch[]> {
    return this.memories
      .filter((m) => m.userId === userId && m.supersededBy === null)
      .map((m) => ({ ...toMemoryRecord(m), similarity: cosineSimilarity(m.embedding, embedding) }))
      .sort((a, b) => b.similarity - a.similarity)
      .slice(0, limit);
  }

  async insertMemory(userId: string, memory: NewMemory): Promise<string> {
    const at = now();
    const row: MemoryRow = {
      id: randomUUID(),
      userId,
      kind: memory.kind,
      content: memory.content,
      embedding: [...memory.embedding],
      confidence: memory.confidence,
      topic: memory.topic,
      source: memory.source,
      sourceThreadId: memory.sourceThreadId,
      supersededBy: null,
      createdAt: at,
      updatedAt: at,
    };
    this.memories.push(row);
    return row.id;
  }

  async reinforceMemory(
    userId: string,
    memoryId: string,
    update: { confidence: number; topicIfGeneral?: MemoryTopic },
  ): Promise<void> {
    const row = this.memories.find((m) => m.id === memoryId && m.userId === userId);
    if (!row) return;
    row.confidence = update.confidence;
    if (update.topicIfGeneral && row.topic === "general") row.topic = update.topicIfGeneral;
    row.updatedAt = now();
  }

  async supersedeMemories(userId: string, ids: string[], byId: string): Promise<void> {
    if (!this.memories.some((m) => m.id === byId && m.userId === userId)) {
      throw new Error("Replacement memory not found for this user.");
    }
    const at = now();
    for (const row of this.memories) {
      if (row.userId === userId && ids.includes(row.id)) {
        row.supersededBy = byId;
        row.updatedAt = at;
      }
    }
  }

  async listPinnedPreferences(userId: string, limit: number): Promise<MemoryRecord[]> {
    return this.memories
      .filter((m) => m.userId === userId && m.kind === "preference" && m.supersededBy === null)
      .sort((a, b) => b.confidence - a.confidence || b.updatedAt.localeCompare(a.updatedAt))
      .slice(0, limit)
      .map(toMemoryRecord);
  }

  async listMemories(userId: string, options: { includeSuperseded?: boolean } = {}): Promise<MemoryRecord[]> {
    return this.memories
      .filter((m) => m.userId === userId && (options.includeSuperseded || m.supersededBy === null))
      .map(toMemoryRecord)
      .reverse();
  }

  async replaceChunks(
    userId: string,
    document: { id: string; title: string },
    chunks: NewChunk[],
  ): Promise<void> {
    this.chunks = this.chunks.filter((c) => !(c.userId === userId && c.documentId === document.id));
    chunks.forEach((chunk, chunkIndex) => {
      this.chunks.push({
        id: randomUUID(),
        userId,
        documentId: document.id,
        title: document.title,
        chunkIndex,
        content: chunk.content,
        embedding: [...chunk.embedding],
      });
    });
  }

  async matchChunks(userId: string, embedding: number[], limit: number): Promise<ChunkMatch[]> {
    return this.chunks
      .filter((c) => c.userId === userId)
      .map(({ userId: _owner, embedding: vector, ...c }) => ({
        ...c,
        similarity: cosineSimilarity(vector, embedding),
      }))
      .sort((a, b) => b.similarity - a.similarity)
      .slice(0, limit);
  }

  async putPendingConfirmation(userId: string, pending: PendingConfirmation): Promise<void> {
    if (!this.ownThread(userId, pending.threadId)) throw new Error("Thread not found.");
    this.pendingConfirmations = this.pendingConfirmations.filter(
      (p) => !(p.userId === userId && p.threadId === pending.threadId && p.key === pending.key),
    );
    this.pendingConfirmations.push({ ...pending, userId });
  }

  async getPendingConfirmation(userId: string, threadId: string, key: string): Promise<PendingConfirmation | null> {
    const found = this.pendingConfirmations.find((p) => p.userId === userId && p.threadId === threadId && p.key === key);
    if (!found) return null;
    const { userId: _owner, ...pending } = found;
    return pending;
  }

  async takePendingConfirmation(userId: string, threadId: string, key: string): Promise<boolean> {
    const before = this.pendingConfirmations.length;
    this.pendingConfirmations = this.pendingConfirmations.filter(
      (p) => !(p.userId === userId && p.threadId === threadId && p.key === key),
    );
    return this.pendingConfirmations.length < before;
  }

  async deletePendingConfirmationsOfTurn(userId: string, turnId: string): Promise<void> {
    this.pendingConfirmations = this.pendingConfirmations.filter((p) => !(p.userId === userId && p.turnId === turnId));
  }

  async insertUsage(userId: string, usage: UsageRecord): Promise<void> {
    this.usage.push({ ...usage, userId, createdAt: new Date() });
  }

  async sumCostSince(userId: string, since: Date): Promise<number> {
    return this.usage
      .filter((u) => u.userId === userId && u.createdAt >= since)
      .reduce((sum, u) => sum + u.costUsd, 0);
  }

  async addExpense(userId: string, expense: NewExpense): Promise<ExpenseRecord> {
    const row: ExpenseRow = { ...expense, id: randomUUID(), userId, createdAt: now() };
    this.expenses.push(row);
    return toExpenseRecord(row);
  }

  async listExpenses(
    userId: string,
    options: { since?: string; limit?: number } = {},
  ): Promise<{ rows: ExpenseRecord[]; total: number; totalUsd: number }> {
    const rows = this.expenses
      .filter((e) => e.userId === userId && (!options.since || e.date >= options.since))
      .sort((a, b) => b.date.localeCompare(a.date) || b.createdAt.localeCompare(a.createdAt));
    return {
      rows: rows.slice(0, options.limit ?? rows.length).map(toExpenseRecord),
      total: rows.length,
      totalUsd: rows.reduce((sum, e) => sum + e.amountUsd, 0),
    };
  }

  async getExpense(userId: string, expenseId: string): Promise<ExpenseRecord | null> {
    const row = this.expenses.find((e) => e.id === expenseId && e.userId === userId);
    return row ? toExpenseRecord(row) : null;
  }

  async deleteExpense(userId: string, expenseId: string): Promise<boolean> {
    const before = this.expenses.length;
    this.expenses = this.expenses.filter((e) => !(e.id === expenseId && e.userId === userId));
    return this.expenses.length < before;
  }
}
