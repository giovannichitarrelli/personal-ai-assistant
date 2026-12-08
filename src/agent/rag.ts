import { readFile, stat } from "node:fs/promises";
import { basename, resolve } from "node:path";

import type { ChunkMatch, Store } from "../storage/store";
import { withinBudget } from "./budget";
import { embedWithLedger, type Embedder } from "./embeddings";

// ─── Chunking ───────────────────────────────────────────────────────────────

/**
 * Characters per token: the usual average for English prose. Code and other
 * languages run more tokens per character, so their chunks come out larger in
 * tokens. Good enough: the cut does not need to be exact, and counting for
 * real would need a tokenizer dependency.
 */
const CHARS_PER_TOKEN = 4;

/** ~800 tokens per chunk with ~100 of overlap. */
export const TOKENS_PER_CHUNK = 800;
export const OVERLAP_TOKENS = 100;

const MAX_CHUNK_CHARS = TOKENS_PER_CHUNK * CHARS_PER_TOKEN;
const OVERLAP_CHARS = OVERLAP_TOKENS * CHARS_PER_TOKEN;

/** Splits a block that is too large, preferring the end of a sentence. */
function splitBlock(block: string, max: number): string[] {
  if (block.length <= max) return [block];
  const parts: string[] = [];
  let rest = block;
  while (rest.length > max) {
    const window = rest.slice(0, max);
    // Last sentence end in the second half of the window: cutting mid-sentence
    // degrades the chunk's embedding.
    const sentenceEnd = Math.max(
      window.lastIndexOf(". "),
      window.lastIndexOf("! "),
      window.lastIndexOf("? "),
      window.lastIndexOf("\n"),
    );
    const cut = sentenceEnd > max * 0.5 ? sentenceEnd + 1 : max;
    parts.push(rest.slice(0, cut).trim());
    rest = rest.slice(cut);
  }
  if (rest.trim()) parts.push(rest.trim());
  return parts.filter(Boolean);
}

/**
 * Splits text into ~800-token chunks with ~100 tokens of overlap, on paragraph
 * boundaries whenever possible.
 *
 * The overlap exists because the answer often sits right on the seam: without
 * it, one chunk ends in "the late fee is" and the next starts with "50 USD",
 * and neither answers on its own.
 */
export function splitIntoChunks(text: string): string[] {
  const clean = text.replace(/\r\n/g, "\n").replace(/\n{3,}/g, "\n\n").trim();
  if (!clean) return [];

  // Pieces of an oversized paragraph leave room for the overlap seed (+ "\n\n"),
  // or the seed would not fit and the seam of a giant paragraph would get none.
  const blocks = clean
    .split(/\n\s*\n/)
    .flatMap((b) => splitBlock(b.trim(), MAX_CHUNK_CHARS - OVERLAP_CHARS - 2))
    .filter((b) => b.length > 0);

  const chunks: string[] = [];
  let current = "";
  for (const block of blocks) {
    if (!current) {
      current = block;
      continue;
    }
    if (current.length + block.length + 2 <= MAX_CHUNK_CHARS) {
      current = `${current}\n\n${block}`;
      continue;
    }
    chunks.push(current);
    // Seed the next chunk with the tail of the previous one (the overlap),
    // starting at a word boundary.
    const tail = current.slice(-OVERLAP_CHARS);
    const firstSpace = tail.indexOf(" ");
    const seed = firstSpace > 0 ? tail.slice(firstSpace + 1) : tail;
    current = seed ? `${seed.trim()}\n\n${block}` : block;
    // The seed may push a large block over the ceiling.
    if (current.length > MAX_CHUNK_CHARS) current = block;
  }
  if (current.trim()) chunks.push(current);
  return chunks;
}

// ─── Indexing ───────────────────────────────────────────────────────────────

/** Embeds the chunks and replaces every previous chunk of the document. Returns the chunk count. */
export async function indexDocument(
  store: Store,
  embedder: Embedder,
  params: { userId: string; documentId: string; title: string; text: string },
): Promise<number> {
  const chunks = splitIntoChunks(params.text);
  if (chunks.length === 0) throw new Error("No readable text in this document.");

  const vectors = await embedWithLedger(store, embedder, { userId: params.userId, texts: chunks });
  if (vectors.length !== chunks.length) throw new Error("Embedding count does not match chunk count.");

  await store.replaceChunks(
    params.userId,
    { id: params.documentId, title: params.title },
    chunks.map((content, i) => ({ content, embedding: vectors[i]! })),
  );
  return chunks.length;
}

/** Larger files are refused before reading: indexing cost grows with size. */
export const MAX_INGEST_BYTES = 1_000_000;

/**
 * Indexes a local text file. Reads any path the process can read, so it is
 * for the local operator at the keyboard (the CLI's /ingest); a channel facing
 * other people must take uploads instead, never a path.
 *
 * Indexing embeds every chunk: it spends like a turn, so it obeys the same cap.
 * The absolute path is the document id, so ingesting a file again replaces its
 * chunks instead of adding a second copy. Returns a message for the operator.
 */
export async function ingestFile(
  store: Store,
  embedder: Embedder,
  params: { userId: string; path: string },
): Promise<string> {
  const name = basename(params.path);
  const budget = await withinBudget(store, params.userId);
  if (!budget.ok) return "Not indexing: today's AI budget is used up or the spending could not be checked.";
  const { size } = await stat(params.path);
  if (size > MAX_INGEST_BYTES) return `Not indexing: ${name} is larger than 1 MB.`;

  const chunks = await indexDocument(store, embedder, {
    userId: params.userId,
    documentId: resolve(params.path),
    title: name,
    text: await readFile(params.path, "utf8"),
  });
  return `Indexed ${name}: ${chunks} excerpt(s).`;
}

// ─── Search ─────────────────────────────────────────────────────────────────

/** Minimum similarity for an excerpt to be worth showing. Below it is noise. */
export const MIN_CHUNK_SIMILARITY = 0.25;

export async function searchChunks(
  store: Store,
  embedder: Embedder,
  params: { userId: string; query: string; limit?: number; threadId?: string | null },
): Promise<ChunkMatch[]> {
  const query = params.query.trim();
  if (!query) return [];
  const [embedding] = await embedWithLedger(store, embedder, {
    userId: params.userId,
    threadId: params.threadId,
    texts: [query.slice(0, 1000)],
  });
  if (!embedding) return [];
  const matches = await store.matchChunks(params.userId, embedding, params.limit ?? 6);
  return matches.filter((m) => m.similarity >= MIN_CHUNK_SIMILARITY);
}
