import { describe, it, expect } from "vitest";
import { toJsonSchema } from "@langchain/core/utils/json_schema";

import { MemoryStore } from "../../storage/memory-store";
import { LexicalEmbedder } from "../embeddings";
import { runTurn } from "../run-turn";
import { ScriptedModel, makeContext, silentAux, textStep } from "../test-helpers";
import { createTools } from "./index";

/** Every property name at any depth of a JSON schema. */
function propertyNames(schema: unknown): string[] {
  if (!schema || typeof schema !== "object") return [];
  const node = schema as Record<string, unknown>;
  const own = node.properties && typeof node.properties === "object" ? Object.keys(node.properties) : [];
  return [...own, ...Object.values(node).flatMap(propertyNames)];
}

describe("tool schemas", () => {
  const tools = createTools(makeContext(new MemoryStore()), { embedder: new LexicalEmbedder(), aux: silentAux });

  it("covers exactly the tools the graph binds to the model", async () => {
    // Read from a real turn: a tool bound in the graph but missing from
    // createTools would escape the schema check below.
    const store = new MemoryStore();
    const thread = await store.createThread("user-1");
    const model = new ScriptedModel([textStep("ok")]);
    await runTurn({
      store,
      userId: "user-1",
      threadId: thread.id,
      channel: "test",
      text: "hi",
      deps: { model, aux: silentAux, embedder: new LexicalEmbedder() },
    });

    expect(model.boundTools).toHaveLength(1);
    expect([...model.boundTools[0]!].sort()).toEqual(tools.map((t) => t.name).sort());
  });

  // Tools run with a privileged store in production: the owner comes from the
  // context closure. A `userId` argument would let the model (or a document
  // talking through it) pick whose rows to read or change.
  it.each(tools.map((t) => [t.name, t] as const))("%s has no userId / user_id argument", (_name, tool) => {
    const names = propertyNames(toJsonSchema(tool.schema as Parameters<typeof toJsonSchema>[0]));
    expect(names.length).toBeGreaterThan(0);
    for (const name of names) expect(name.toLowerCase().replace(/[_-]/g, "")).not.toBe("userid");
  });
});
