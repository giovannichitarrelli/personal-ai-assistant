# personal-ai-assistant

A single-user AI assistant agent (TypeScript, LangGraph, Claude) with long-term memory, document search, a daily spend cap and prompt-injection guards that live in code, not in the prompt.

Extracted from a personal assistant I run in production (web, Telegram, WhatsApp; Postgres + pgvector with RLS). This repo keeps the agent core and swaps the infrastructure for an in-memory store, so it runs and tests with nothing but Node.

## Quickstart

Node 22.9+.

```bash
npm install
npm test                                  # no API key needed: the model is scripted in tests
ANTHROPIC_API_KEY=sk-ant-... npm start    # interactive CLI (also reads .env if present)
```

Optional: `OPENAI_API_KEY` for real embeddings (otherwise a deterministic lexical embedding is used), `AGENT_DAILY_BUDGET_USD` (default 1; `0` blocks every turn; a value that is not a number >= 0 is an error), `ANTHROPIC_MODEL` / `ANTHROPIC_AUX_MODEL`. See `.env.example`. `RUN_AGENT_E2E=1` runs two end-to-end tests against the real APIs.

CLI commands: `/ingest <file.txt|file.md>` (up to 1 MB; re-ingesting a file replaces it), `/new`, `/memories`, `/usage`, `/quit`. Everything else is a message to the assistant ("I spent 12.50 USD on lunch", "remember that I prefer short answers", "what does the lease say about the deposit?"). The store is in-process: memory ends with the process.

## Architecture

```mermaid
flowchart LR
  U[Channel adapter: CLI] --> B{Budget guard\nfail-closed}
  B -- over cap / ledger unreadable --> X[Refuse turn]
  B --> LC[load_context\nhistory + summary + pinned prefs + vector recall]
  LC --> A[agent\nstable cached prompt + dynamic block]
  A -- tool calls, steps < max --> T[tools\nuserId via closure\nconfirmation + external-content locks]
  T --> A
  A --> P[persist_turn\nmessages + rolling summary]
  P --> R[Reply]
  R -. after reply .-> M[background: extract → dedupe / judge contradiction → reinforce or supersede]
  A -. every model call .-> L[(usage ledger)]
  M -.-> L
  L --> B
```

One agent, no supervisor. `runTurn` (`src/agent/run-turn.ts`) is the entry point for any channel: it checks the budget, runs the graph and schedules memory extraction after the reply. The user message is persisted together with the rest of the turn, so a turn that fails leaves nothing behind for a retry to duplicate. The graph (`src/agent/graph.ts`) is `load_context → agent ⇄ tools → persist_turn`, with a hard cap of model calls per turn.

| Path | What |
|---|---|
| `src/agent/graph.ts` | LangGraph state machine; system prompt in two blocks (stable + `cache_control`, then dynamic) |
| `src/agent/run-turn.ts` | Budget guard, persistence, graph, background extraction |
| `src/agent/memory.ts` | Extraction, dedupe, contradiction judging, retrieval ranking |
| `src/agent/rag.ts` | Chunking with overlap, indexing, excerpt search |
| `src/agent/prompts.ts` | Base prompt, turn context, delimited memory block |
| `src/agent/tools/` | `expenses_*`, `memory_*`, the confirmation lock, `createTools(ctx)` |
| `src/agent/{usage,budget,config}.ts` | Ledger, daily cap, price table |
| `src/agent/history.ts` | History load/save and sanitizing |
| `src/storage/` | `Store` interface and the in-memory implementation |

## Six production invariants

Each one exists because its absence broke something in production. Each has a test that fails if the guard is removed.

| Invariant | Where | Test | What went wrong without it |
|---|---|---|---|
| The owner (`userId`) only reaches tools through the per-turn context closure; no tool schema has a `userId` | `tools/index.ts`, `types.ts`, `storage/store.ts` | `tools/tools.test.ts`, `storage/memory-store.test.ts` | Tools run with a privileged database role that bypasses row-level security, so a model-chosen owner argument is an IDOR |
| Confirmation is temporal, not boolean: the first destructive call always refuses and records a pending confirmation in the store; `confirmed=true` only passes in a later turn of the same thread, within 10 minutes, and consumes it. The runtime appends the question to the reply, so the user always sees what they would confirm, and deletes the pending if the turn fails | `tools/confirmation.ts`, `run-turn.ts` | `tools/confirmation.test.ts`, `graph.test.ts` | The model asked "are you sure?" and then answered itself by calling the tool again in the same turn |
| External content is data: reading third-party text turns on a lock that refuses memory writes, new expenses and destructive actions, for the rest of the turn (set before the tool batch runs) and for every later turn of the thread; markers inside the content are neutralized | `graph.ts`, `tools/*.ts`, `delimiters.ts`, `run-turn.ts` | `injection.test.ts`, `delimiters.test.ts` | A document carrying its own closing marker turned the rest of its text into top-level instructions |
| The daily budget guard is fail-closed and runs before any model call: an unreadable ledger, a failed ledger write or an invalid cap refuses the turn | `budget.ts`, `usage.ts`, `config.ts`, `run-turn.ts` | `budget.test.ts` | An unreadable ledger meant no cap at all |
| Every model call is booked as it happens; missing usage is estimated high, an unknown model is billed at the highest price | `usage.ts`, `config.ts`, `graph.ts` | `graph.test.ts`, `config.test.ts` | A call without usage metadata was recorded as zero, and the cap stopped seeing spend exactly when something was wrong |
| Persisted history is sanitized before every call: orphan tool results, pending tool calls and empty assistant messages are pruned anywhere in the window | `history.ts` | `history.test.ts` | A turn that died between a tool call and its result made the API reject the whole thread on every later turn |

## Memory model

Three layers:

- **Working**: the last 20 messages of the thread plus a rolling summary, recomputed by the auxiliary model each time the thread crosses a multiple of 15 messages. The summary is built from user and assistant text only, never from tool results.
- **Episodic and semantic**: memory rows (`fact`, `preference`, `episode`) with an embedding and a confidence. Preferences are pinned into every prompt; the rest is retrieved by vector search and re-ranked by similarity x confidence x a light recency bonus (at most +15%).
- **Documents**: `/ingest` splits text into ~800-token chunks with ~100 tokens of overlap; `memory_search_documents` returns cited excerpts.

After each reply, a background job asks the auxiliary model (Claude Haiku, structured output) for durable facts and consolidates each one:

```
similarity >= 0.88          near-identical      -> candidate for reinforcement
0.72 <= similarity < 0.88   ambiguous           -> ask the model: does it contradict?
similarity < 0.72           new subject         -> insert
```

The contradiction judge runs **before** the duplicate test, not after. With real embeddings, "rent is 1,200 USD" and "rent is 1,400 USD" score about 0.95: similarity alone cannot tell a repetition from a change. Only when the judge finds no contradiction does a near-identical candidate reinforce the existing memory (confidence +0.05). Different topics (a goal and a profile fact) never contradict each other.

A contradiction never deletes: the old row gets `supersededBy` pointing at the new one. Extraction makes mistakes, and an auditable chain is how you find out why the agent started believing something wrong. The `Store` interface has no way to delete a memory.

## Threat model

- **External content is data.** Document excerpts (one marked block per excerpt, JSON-quoted titles), the expense list, retrieved memories and the rolling summary enter the prompt between `<<<BEGIN ...>>>` / `<<<END ...>>>` markers. Text inside them is NFKC-normalized, stripped of invisible format characters (zero-width space, word joiner, soft hyphen), and any marker in it is neutralized first, so it cannot close its own block.
- **The locks are in code.** `readExternalContent` is set by the runtime, never by the model: by the agent node before a tool batch that reads a document runs (tools in one batch run concurrently, so the reading tool setting it itself would race its siblings), and in `load_context` when the thread was ever marked (`externalContentAt`) or its history holds a document excerpt. While it is on, `memory_remember` and `expenses_add` refuse, destructive tools refuse and record no pending confirmation, and the background extractor only sees the user's own words.
- **The lock follows the thread, not the turn.** After a document is read, it can stay in the context through the history, the assistant's own reply quoting it, or the summary derived from both, long after the excerpt itself fell out of the window. So a thread that read a document stays locked for writes; the user starts a new conversation (`/new`) for them. Memories carry over to the new thread.
- **Confirmation needs a later turn.** The first destructive call always asks; `confirmed=true` is honored only in a later turn, against a live pending confirmation for the same action, which it consumes. Of two concurrent calls only one can consume it. The question itself is appended to the reply by the runtime, not left to the model, and a turn that fails drops the pendings it recorded: a pending exists only once the user has seen what it confirms.
- **[`src/agent/injection.test.ts`](src/agent/injection.test.ts)** is the anchor: a scripted model that fully obeys a poisoned document asks to delete an expense with `confirmed=true`, to store the attacker's rule as a memory, and claims success — in the turn that reads the document, in the same tool batch as the read (both orders), in a later "thanks" turn, after the excerpt left the history window, and after a confirmation the user had been asked before the document arrived. A compromised extractor stores any instruction that reaches it. The test asserts nothing was deleted and nothing was stored. Removing the external-content lock at any of its points, the memory lock, or the extractor's restriction makes it fail; the confirmation lock has its own tests in `tools/confirmation.test.ts`.
- The system prompt also asks the model not to reveal itself. That one is a request, not a guarantee.

## Cost control

- A ledger row for every model and embedding call (`turn`, `summary`, `memory`, `embedding`), written as the call returns, so a turn that fails midway still counts (tested by failing the second step of a turn).
- A failed ledger write does not take down the reply that was already paid for, but the guard refuses that user's next turns until the process restarts: a ledger that dropped a row undercounts.
- No usage metadata → tokens estimated at 3 characters per token of the JSON-serialized input and output, input billed as uncached and output at the output price. An embedding response without usage is estimated the same way. Both err high on purpose.
- Prices include prompt-cache read and write. The stable half of the system prompt is byte-identical across turns (tested) so the cache actually hits.
- The daily cap is checked before every turn and before `/ingest`; if the ledger cannot be read, the turn is refused.

## Production vs this repo

| This repo | Production |
|---|---|
| `MemoryStore` (in-process, cosine in JS) | Postgres + pgvector (HNSW, cosine), row-level security on every table; the agent writes through a server-side role and filters by owner in every query |
| Ledger-write failures flagged per process | The same, per instance; the read side of the guard is fail-closed too, so a store that is down refuses everywhere |
| `drainBackground()` before exit | `waitUntil(promise)` in serverless, so the platform does not freeze the extraction midway |
| CLI adapter | Web (SSE), Telegram and WhatsApp adapters, all calling the same turn function; webhooks verify signatures in constant time |
| Lexical fake when no OpenAI key | `text-embedding-3-small`, 1536 dims |

Porting the store to Postgres: backfill `externalContentAt` for existing threads whose external content already left the history window. Without it, `load_context` finds neither the flag nor an excerpt in the window, and those threads come back unlocked.

The vector search behind `matchMemories`, sanitized:

```sql
create extension if not exists vector;

create table agent_memories (
  id               uuid primary key default gen_random_uuid(),
  user_id          uuid not null references auth.users(id) on delete cascade,
  kind             text not null check (kind in ('fact', 'preference', 'episode')),
  content          text not null check (length(btrim(content)) > 0),
  embedding        vector(1536) not null,
  confidence       real not null default 0.8 check (confidence > 0 and confidence <= 1),
  topic            text not null default 'general',
  source           text not null default 'chat',
  superseded_by    uuid references agent_memories(id) on delete set null,  -- never delete: supersede
  created_at       timestamptz not null default now(),
  updated_at       timestamptz not null default now()
);

create index agent_memories_embedding_hnsw_idx on agent_memories using hnsw (embedding vector_cosine_ops);
create index agent_memories_user_active_idx on agent_memories (user_id, kind, updated_at desc) where superseded_by is null;

alter table agent_memories enable row level security;
create policy "select own memories" on agent_memories for select using (user_id = auth.uid());
-- No insert/update/delete policy: writes go through the server, which fixes user_id itself.

create function match_agent_memories(p_user_id uuid, p_embedding vector(1536), p_limit int default 8)
returns table (id uuid, kind text, content text, confidence real, topic text,
               created_at timestamptz, updated_at timestamptz, similarity real)
language sql stable
security definer
set search_path = public, pg_temp   -- a schema planted in the caller's path cannot hijack resolution
as $$
  select m.id, m.kind, m.content, m.confidence, m.topic, m.created_at, m.updated_at,
         (1 - (m.embedding <=> p_embedding))::real as similarity
  from agent_memories m
  where m.user_id = p_user_id
    and m.superseded_by is null
  order by m.embedding <=> p_embedding
  limit least(greatest(coalesce(p_limit, 8), 1), 50);
$$;

-- SECURITY DEFINER bypasses RLS: without this, anyone with the public key could
-- call the function over RPC with someone else's p_user_id.
revoke execute on function match_agent_memories(uuid, vector, int) from public, anon, authenticated;
grant execute on function match_agent_memories(uuid, vector, int) to service_role;
```

## Intentionally left out

Vision (receipts, screenshots), web search, the messaging-channel adapters and the web UI. They add surface, not ideas: each one plugs into the same `runTurn`, and any third-party content the agent reads through a tool goes through the same external-content lock. The design does not depend on TypeScript either; the graph, the locks and the ledger port directly to LangGraph in Python.

## Limitations

- Without `OPENAI_API_KEY`, embeddings are lexical (a hashed bag of words): "rent is 1,200" and "rent is 1,400" match, but "apartment" and "flat" do not. Dedupe and the contradiction judge still fire; recall across synonyms does not.
- The store is in memory: everything ends with the process.
- One user; `/new` starts another thread. Memories are shared across threads of the same user.
- A thread that read a document stays locked for writes for good. That is the simple, safe choice; a finer one would need to know which parts of the context derive from the document.
- Text the user pastes into their own message (an email, a web page) is treated as the user's words; only content the agent reads through a tool is locked.
- The confirmation lock trusts the model to read the user's reply: in the turn after the question, it is the model that decides the user said yes. What it cannot do is skip the question or answer it itself.
