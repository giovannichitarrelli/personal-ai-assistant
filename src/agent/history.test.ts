import { describe, it, expect } from "vitest";
import { AIMessage, HumanMessage, SystemMessage, ToolMessage } from "@langchain/core/messages";

import { MemoryStore } from "../storage/memory-store";
import type { MessageRow } from "../storage/store";
import { loadHistory, messageToRow, rowsToMessages, saveMessages, textContent } from "./history";

const call = (id: string, name: string) => ({ id, name, args: {}, type: "tool_call" as const });

function row(partial: Partial<MessageRow> & { role: MessageRow["role"] }): MessageRow {
  return { content: null, toolCalls: null, toolCallId: null, toolName: null, ...partial };
}

const types = (msgs: { getType(): string }[]) => msgs.map((m) => m.getType());

describe("rowsToMessages — history sanitizing", () => {
  it("drops orphan rows before the first user message", () => {
    const msgs = rowsToMessages([
      row({ role: "tool", content: textContent("leftover"), toolCallId: "c0" }),
      row({ role: "assistant", content: textContent("stray") }),
      row({ role: "user", content: textContent("hi") }),
    ]);

    expect(types(msgs)).toEqual(["human"]);
  });

  it("drops a tool result without its matching tool call", () => {
    // The API rejects the whole request in this case — the filter is not cosmetic.
    const msgs = rowsToMessages([
      row({ role: "user", content: textContent("hi") }),
      row({ role: "tool", content: textContent("orphan"), toolCallId: "ghost" }),
      row({ role: "assistant", content: textContent("hello") }),
    ]);

    expect(types(msgs)).toEqual(["human", "ai"]);
  });

  it("keeps a complete assistant(tool_calls) + tool pair", () => {
    const msgs = rowsToMessages([
      row({ role: "user", content: textContent("what did I spend?") }),
      row({ role: "assistant", toolCalls: [call("c1", "expenses_list")] }),
      row({ role: "tool", content: textContent("Coffee 4.50 USD"), toolCallId: "c1", toolName: "expenses_list" }),
      row({ role: "assistant", content: textContent("You spent 4.50 USD.") }),
    ]);

    expect(types(msgs)).toEqual(["human", "ai", "tool", "ai"]);
  });

  it("drops a trailing assistant whose tool call never got a result", () => {
    const msgs = rowsToMessages([
      row({ role: "user", content: textContent("what did I spend?") }),
      row({ role: "assistant", toolCalls: [call("c1", "expenses_list")] }),
    ]);

    expect(types(msgs)).toEqual(["human"]);
  });

  it("drops an assistant with a pending tool call in the MIDDLE of the history", () => {
    // The result came back before the call (rows of one turn out of order), so
    // it was dropped as an orphan and the call was left pending with a whole
    // turn after it — which gets every later request rejected.
    const msgs = rowsToMessages([
      row({ role: "user", content: textContent("anything pending?") }),
      row({ role: "assistant", content: textContent("You have 3.") }),
      row({ role: "tool", content: textContent("list"), toolCallId: "c1" }),
      row({ role: "assistant", toolCalls: [call("c1", "expenses_list")] }),
      row({ role: "user", content: textContent("I spent 12 USD on lunch") }),
    ]);

    expect(types(msgs)).toEqual(["human", "ai", "human"]);
  });

  it("prunes only the pending call and keeps the text and the resolved calls", () => {
    const msgs = rowsToMessages([
      row({ role: "user", content: textContent("summary?") }),
      row({
        role: "assistant",
        content: textContent("Checking..."),
        toolCalls: [call("c1", "expenses_list"), call("c2", "memory_search_documents")],
      }),
      row({ role: "tool", content: textContent("Coffee 4.50 USD"), toolCallId: "c1" }),
      row({ role: "user", content: textContent("and now?") }),
    ]);

    expect(types(msgs)).toEqual(["human", "ai", "tool", "human"]);
    expect((msgs[1] as AIMessage).tool_calls?.map((c) => c.id)).toEqual(["c1"]);
  });
});

  it("drops an assistant row with neither text nor tool calls", () => {
    // Replayed as `assistant: ""`, it gets every later request rejected.
    const msgs = rowsToMessages([
      row({ role: "user", content: textContent("hi") }),
      row({ role: "assistant", content: null }),
      row({ role: "user", content: textContent("hello?") }),
      row({ role: "assistant", content: textContent("Hello.") }),
    ]);

    expect(types(msgs)).toEqual(["human", "human", "ai"]);
  });
describe("messageToRow", () => {
  it("converts the three roles and skips system", () => {
    expect(messageToRow(new HumanMessage("hi"))?.role).toBe("user");

    const ai = messageToRow(new AIMessage({ content: "", tool_calls: [call("c1", "expenses_list")] }));
    expect(ai?.role).toBe("assistant");
    expect(ai?.content).toBeNull();
    expect(ai?.toolCalls).toHaveLength(1);

    const tool = messageToRow(new ToolMessage({ content: "ok", tool_call_id: "c1", name: "expenses_list" }));
    expect(tool).toMatchObject({ role: "tool", toolCallId: "c1", toolName: "expenses_list" });

    expect(messageToRow(new SystemMessage("rules"))).toBeNull();
    expect(messageToRow(new AIMessage(""))).toBeNull();
  });
});

describe("saveMessages + loadHistory", () => {
  it("round-trips through the store and windows to the newest rows", async () => {
    const store = new MemoryStore();
    const thread = await store.createThread("u");
    await saveMessages(store, {
      userId: "u",
      threadId: thread.id,
      messages: [
        new SystemMessage("not persisted"),
        new HumanMessage("first"),
        new AIMessage("reply one"),
        new HumanMessage("second"),
        new AIMessage({ content: "", tool_calls: [call("c1", "expenses_list")] }),
        new ToolMessage({ content: "none", tool_call_id: "c1", name: "expenses_list" }),
        new AIMessage("No expenses yet."),
      ],
    });

    const all = await loadHistory(store, { userId: "u", threadId: thread.id, limit: 20 });
    expect(types(all)).toEqual(["human", "ai", "human", "ai", "tool", "ai"]);

    // A window that starts mid-turn is sanitized back to a user message.
    const window = await loadHistory(store, { userId: "u", threadId: thread.id, limit: 3 });
    expect(types(window)).toEqual([]);
    const wider = await loadHistory(store, { userId: "u", threadId: thread.id, limit: 4 });
    expect(types(wider)).toEqual(["human", "ai", "tool", "ai"]);

    expect(await loadHistory(store, { userId: "other", threadId: thread.id, limit: 20 })).toEqual([]);
  });
});
