import { extname } from "node:path";
import { createInterface } from "node:readline/promises";

import { drainBackground } from "./agent/background";
import { withinBudget } from "./agent/budget";
import { dailyBudgetUsd } from "./agent/config";
import { defaultEmbedder } from "./agent/embeddings";
import { ingestFile } from "./agent/rag";
import { runTurn } from "./agent/run-turn";
import { MemoryStore } from "./storage/memory-store";

const HELP = `Commands:
  /ingest <file.txt|file.md>  index a document the assistant can search
  /new                        start a new conversation (memories carry over)
  /memories                   list what the assistant remembers
  /usage                      today's spend against the daily cap
  /quit                       exit (waits for background memory work)`;

async function main(): Promise<void> {
  if (!process.env.ANTHROPIC_API_KEY?.trim()) {
    console.error("ANTHROPIC_API_KEY is not set. Copy .env.example, fill it in, and run: ANTHROPIC_API_KEY=... npm start");
    process.exit(1);
  }
  try {
    dailyBudgetUsd();
  } catch (error) {
    console.error((error as Error).message);
    process.exit(1);
  }

  const store = new MemoryStore();
  const userId = "local-user";
  const embedder = defaultEmbedder();
  let thread = await store.createThread(userId);
  const rl = createInterface({ input: process.stdin, output: process.stdout });

  console.log(`Personal assistant (memory is in-process and lost on exit). Embeddings: ${embedder.model}.`);
  console.log(HELP);

  try {
    for (;;) {
      let line: string;
      try {
        line = (await rl.question("\n> ")).trim();
      } catch {
        break; // stdin closed (Ctrl+D)
      }
      if (!line) continue;

      if (line === "/quit") break;

      if (line === "/new") {
        thread = await store.createThread(userId);
        console.log("New conversation.");
        continue;
      }

      if (line === "/memories") {
        const memories = await store.listMemories(userId);
        console.log(
          memories.length
            ? memories.map((m) => `- [${m.kind}/${m.topic}, ${m.confidence.toFixed(2)}] ${m.content}`).join("\n")
            : "No memories yet.",
        );
        continue;
      }

      if (line === "/usage") {
        const budget = await withinBudget(store, userId);
        console.log(
          Number.isNaN(budget.spentUsd)
            ? "Could not read today's spending: turns are refused until that is fixed."
            : `Spent today: ${budget.spentUsd.toFixed(4)} USD of ${budget.capUsd.toFixed(2)} USD.`,
        );
        continue;
      }

      if (line.startsWith("/ingest")) {
        const path = line.slice("/ingest".length).trim();
        if (![".txt", ".md"].includes(extname(path).toLowerCase())) {
          console.log("Usage: /ingest <file.txt|file.md>");
          continue;
        }
        try {
          console.log(await ingestFile(store, embedder, { userId, path }));
        } catch (error) {
          console.log(`Could not ingest ${path}: ${(error as Error).message}`);
        }
        continue;
      }

      if (line.startsWith("/")) {
        console.log(HELP);
        continue;
      }

      try {
        const result = await runTurn({ store, userId, threadId: thread.id, channel: "cli", text: line, deps: { embedder } });
        console.log(result.reply);
      } catch (error) {
        console.error(`Error: ${(error as Error).message}`);
      }
    }
  } finally {
    rl.close();
    await drainBackground();
  }
}

await main();
