import OpenAI from "openai";

import type { Store } from "../storage/store";
import { EMBEDDING_DIMENSIONS, EMBEDDING_MODEL, costUsd } from "./config";
import { recordUsage } from "./usage";

export interface EmbeddingResult {
  vectors: number[][];
  tokens: number;
  costUsd: number;
}

export interface Embedder {
  /** Goes to the ledger. */
  model: string;
  /** One vector per text, in input order. */
  embed(texts: string[]): Promise<EmbeddingResult>;
}

function clean(texts: string[]): string[] {
  const cleaned = texts.map((t) => t.replace(/\s+/g, " ").trim());
  // Rejected before leaving the machine: the API bills and errors on it, and
  // the vector of an empty string would mean nothing anyway.
  if (cleaned.some((t) => t.length === 0)) throw new Error("Cannot embed empty text.");
  return cleaned;
}

/**
 * Without `usage` in the response the cost must not become zero: 1 token per
 * 3 characters errs high for English (closer to 4) — the budget guard's side.
 */
export function estimateEmbeddingTokens(texts: string[]): number {
  const tokens = texts.reduce((sum, t) => sum + Math.ceil(t.length / 3), 0);
  console.error(`[agent] embedding response had no usage; the ledger gets an estimate (${tokens} tokens).`);
  return tokens;
}

/** Items per request. The API accepts more, but smaller batches fail less. */
const BATCH_SIZE = 64;

/**
 * Real embeddings through the raw OpenAI SDK rather than a LangChain wrapper:
 * the wrapper does not expose `usage.prompt_tokens`, and without that number
 * the budget guard cannot see what indexing a document costs.
 */
export class OpenAIEmbedder implements Embedder {
  readonly model = EMBEDDING_MODEL;
  private client: OpenAI;

  constructor(apiKey: string) {
    this.client = new OpenAI({ apiKey });
  }

  async embed(texts: string[]): Promise<EmbeddingResult> {
    const cleaned = clean(texts);
    const vectors: number[][] = [];
    let tokens = 0;

    for (let i = 0; i < cleaned.length; i += BATCH_SIZE) {
      const batch = cleaned.slice(i, i + BATCH_SIZE);
      const response = await this.client.embeddings.create({
        model: EMBEDDING_MODEL,
        input: batch,
        dimensions: EMBEDDING_DIMENSIONS,
      });
      // The API keeps order, but the index is in the response: using it costs
      // nothing and guards against a silent chunk/vector misalignment that
      // would be impossible to notice later.
      const ordered = [...response.data].sort((a, b) => a.index - b.index);
      for (const item of ordered) vectors.push(item.embedding);
      tokens += response.usage?.prompt_tokens ?? estimateEmbeddingTokens(batch);
    }

    return { vectors, tokens, costUsd: costUsd(EMBEDDING_MODEL, tokens, 0) };
  }
}

export const LEXICAL_DIMENSIONS = 256;

/** FNV-1a, 32 bit. */
function hash(token: string): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < token.length; i++) {
    h ^= token.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0;
}

/**
 * Offline stand-in: a bag of lowercase tokens hashed into 256 buckets and
 * L2-normalized. Deterministic and free.
 *
 * It is LEXICAL, not semantic — "rent is 1200" and "rent is 1400"
 * score high (so dedupe and the contradiction judge still fire), but
 * "apartment" and "flat" score 0. Set OPENAI_API_KEY for real recall.
 */
export class LexicalEmbedder implements Embedder {
  readonly model = "lexical-hash-256";

  async embed(texts: string[]): Promise<EmbeddingResult> {
    const vectors = clean(texts).map((text) => {
      const vector = new Array<number>(LEXICAL_DIMENSIONS).fill(0);
      for (const token of text.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? []) {
        const bucket = hash(token) % LEXICAL_DIMENSIONS;
        vector[bucket] = vector[bucket]! + 1;
      }
      const norm = Math.sqrt(vector.reduce((sum, x) => sum + x * x, 0));
      // Text with no word characters (only punctuation) stays the zero vector.
      return norm === 0 ? vector : vector.map((x) => x / norm);
    });
    return { vectors, tokens: 0, costUsd: 0 };
  }
}

/** OpenAI when OPENAI_API_KEY is set, the lexical fake otherwise. */
export function defaultEmbedder(): Embedder {
  const apiKey = process.env.OPENAI_API_KEY?.trim();
  return apiKey ? new OpenAIEmbedder(apiKey) : new LexicalEmbedder();
}

/**
 * Embeds and books the cost in the ledger with source `embedding`.
 *
 * Used by every path that embeds on the user's behalf (memories, chunks, the
 * load_context query). Ledger failures never break the operation:
 * `recordUsage` swallows them.
 */
export async function embedWithLedger(
  store: Store,
  embedder: Embedder,
  params: { userId: string; threadId?: string | null; texts: string[] },
): Promise<number[][]> {
  if (params.texts.length === 0) return [];
  const result = await embedder.embed(params.texts);

  await recordUsage(store, {
    userId: params.userId,
    threadId: params.threadId ?? null,
    usage: { model: embedder.model, inputTokens: result.tokens, outputTokens: 0, costUsd: result.costUsd },
    source: "embedding",
  });

  return result.vectors;
}
