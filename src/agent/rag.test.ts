import { describe, it, expect } from "vitest";

import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { vi, afterEach } from "vitest";

import { MemoryStore } from "../storage/memory-store";
import { LexicalEmbedder } from "./embeddings";
import { MAX_INGEST_BYTES, ingestFile, splitIntoChunks, TOKENS_PER_CHUNK } from "./rag";

const MAX_CHARS = TOKENS_PER_CHUNK * 4;

/** A paragraph of roughly `chars` characters, made of real words so there are spaces. */
function paragraph(chars: number, marker: string): string {
  const word = `${marker} `;
  return word.repeat(Math.ceil(chars / word.length)).slice(0, chars).trim();
}

describe("splitIntoChunks", () => {
  it("splits long text into several chunks under the ceiling", () => {
    const text = Array.from({ length: 12 }, (_, i) => paragraph(600, `p${i}`)).join("\n\n");
    const chunks = splitIntoChunks(text);

    expect(chunks.length).toBeGreaterThan(1);
    for (const c of chunks) expect(c.length).toBeLessThanOrEqual(MAX_CHARS);
  });

  it("overlaps the end of one chunk into the start of the next", () => {
    const text = Array.from({ length: 12 }, (_, i) => paragraph(600, `p${i}`)).join("\n\n");
    const chunks = splitIntoChunks(text);

    // The overlap saves the answer that falls right on the seam.
    const lastWord = chunks[0]!.slice(-80).trim().split(/\s+/).pop()!;
    expect(chunks[1]).toContain(lastWord);
  });

  it("does not split a text that fits whole", () => {
    const text = "Lease agreement.\n\nMonthly rent: 1,200.00 USD.\n\nDue date: the 5th.";
    expect(splitIntoChunks(text)).toEqual([text]);
  });

  it("breaks one giant paragraph at a sentence boundary", () => {
    // A PDF without paragraph breaks is common; cutting mid-word would degrade the embedding.
    const sentence = "The clause sets the amount owed by the tenant. ";
    const chunks = splitIntoChunks(sentence.repeat(200));

    expect(chunks.length).toBeGreaterThan(1);
    for (const c of chunks) expect(c.length).toBeLessThanOrEqual(MAX_CHARS);
    expect(chunks[0]!.endsWith("tenant.")).toBe(true);
  });

  it("overlaps across the seams of one giant paragraph too", () => {
    const words = Array.from({ length: 2000 }, (_, i) => `w${i}`).join(" ");
    const chunks = splitIntoChunks(words);

    expect(chunks.length).toBeGreaterThan(1);
    for (let i = 1; i < chunks.length; i++) {
      const lastWord = chunks[i - 1]!.trim().split(/\s+/).pop()!;
      expect(chunks[i]!.split(/\s+/)).toContain(lastWord);
      expect(chunks[i]!.length).toBeLessThanOrEqual(MAX_CHARS);
    }
  });

  it("returns an empty list for empty or whitespace-only text", () => {
    expect(splitIntoChunks("")).toEqual([]);
    expect(splitIntoChunks("   \n\n  \t ")).toEqual([]);
  });

  it("normalizes Windows line breaks and runs of blank lines", () => {
    expect(splitIntoChunks("line one\r\n\r\n\r\n\r\nline two")).toEqual(["line one\n\nline two"]);
  });

  it("keeps every paragraph — nothing is lost in the split", () => {
    const text = Array.from({ length: 10 }, (_, i) => paragraph(500, `para${i}`)).join("\n\n");
    const joined = splitIntoChunks(text).join(" ");
    for (let i = 0; i < 10; i++) expect(joined).toContain(`para${i}`);
  });
});

describe("ingestFile", () => {
  let dir = "";
  afterEach(async () => {
    vi.unstubAllEnvs();
    if (dir) await rm(dir, { recursive: true, force: true });
  });

  async function file(content: string) {
    dir = await mkdtemp(join(tmpdir(), "ingest-"));
    const path = join(dir, "notes.md");
    await writeFile(path, content);
    return path;
  }

  it("indexes a file, and re-ingesting it replaces its chunks", async () => {
    const store = new MemoryStore();
    const embedder = new LexicalEmbedder();
    const path = await file("Lease renewal is due in June.");

    expect(await ingestFile(store, embedder, { userId: "u", path })).toContain("Indexed notes.md");
    await ingestFile(store, embedder, { userId: "u", path });

    const [vector] = (await embedder.embed(["lease renewal"])).vectors;
    expect(await store.matchChunks("u", vector!, 10)).toHaveLength(1);
  });

  it("refuses when the daily budget is used up", async () => {
    vi.stubEnv("AGENT_DAILY_BUDGET_USD", "0");
    const store = new MemoryStore();
    const path = await file("Lease renewal is due in June.");

    expect(await ingestFile(store, new LexicalEmbedder(), { userId: "u", path })).toContain("Not indexing");
    expect(await store.matchChunks("u", new Array(256).fill(1), 10)).toHaveLength(0);
  });

  it("refuses a file over the size cap without indexing it", async () => {
    const store = new MemoryStore();
    const path = await file("word ".repeat(MAX_INGEST_BYTES / 5 + 1));

    expect(await ingestFile(store, new LexicalEmbedder(), { userId: "u", path })).toContain("larger than 1 MB");
    expect(await store.matchChunks("u", new Array(256).fill(1), 10)).toHaveLength(0);
  });
});
