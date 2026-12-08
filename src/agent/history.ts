import { AIMessage, HumanMessage, ToolMessage, type BaseMessage } from "@langchain/core/messages";

import type { ContentPart, MessageRow, Store, TextPart } from "../storage/store";

export function textContent(text: string): ContentPart[] {
  return [{ type: "text", text }];
}

/** Text of a persisted or LangChain content value; non-text parts are skipped. */
export function textOfContent(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .filter((p): p is TextPart => {
      const part = p as { type?: string; text?: unknown };
      return part?.type === "text" && typeof part.text === "string";
    })
    .map((p) => p.text)
    .join("");
}

/**
 * Converts persisted rows into LangChain messages, sanitizing the history.
 *
 * The sanitizing is not cosmetic: the model APIs reject the WHOLE request when
 * a `tool` message has no matching tool call in the assistant message before
 * it, or when a tool call never got its result. That happens for real whenever
 * the history window cuts through a turn with tools, or a turn died between
 * the call and the result. And since history is persisted, an unsanitized
 * thread would stay broken forever.
 */
export function rowsToMessages(rows: MessageRow[]): BaseMessage[] {
  // 1. Drop orphan rows before the first user message.
  let start = 0;
  while (start < rows.length && rows[start]!.role !== "user") start++;

  const messages: BaseMessage[] = [];
  const openIds = new Set<string>();
  /** Index of an assistant message -> call ids it opened that got no result yet. */
  const pendingByMessage = new Map<number, Set<string>>();
  /** Tool call id -> index of the assistant message that opened it. */
  const ownerOfId = new Map<string, number>();

  for (const row of rows.slice(start)) {
    const text = textOfContent(row.content);

    if (row.role === "user") {
      openIds.clear();
      messages.push(new HumanMessage({ content: text }));
      continue;
    }

    if (row.role === "assistant") {
      const toolCalls = Array.isArray(row.toolCalls) ? row.toolCalls : [];
      // An empty assistant message is rejected by the API; older rows may hold one.
      if (toolCalls.length === 0 && !text) continue;
      if (toolCalls.length > 0) {
        openIds.clear();
        const pending = new Set<string>();
        for (const call of toolCalls) {
          const id = (call as { id?: string })?.id;
          if (id) {
            openIds.add(id);
            pending.add(id);
            ownerOfId.set(id, messages.length);
          }
        }
        pendingByMessage.set(messages.length, pending);
      }
      messages.push(new AIMessage({ content: text, tool_calls: toolCalls as AIMessage["tool_calls"] }));
      continue;
    }

    // role === "tool"
    const id = row.toolCallId ?? "";
    if (!openIds.has(id)) continue; // orphan result: drop
    openIds.delete(id);
    pendingByMessage.get(ownerOfId.get(id) ?? -1)?.delete(id);
    messages.push(new ToolMessage({ content: text, tool_call_id: id, name: row.toolName ?? undefined }));
  }

  // 2. Prune tool calls that never got a result, at ANY position — not only at
  //    the end. A pending call in the middle of the history gets the request
  //    rejected just the same. It happens when a turn hits MAX_AGENT_STEPS with
  //    a call open, when the window cuts through a turn, or when rows of one
  //    turn come back out of order.
  const removed = new Set<number>();
  for (const [index, pending] of pendingByMessage) {
    if (pending.size === 0) continue;
    const message = messages[index] as AIMessage;
    const kept = (message.tool_calls ?? []).filter((call) => !pending.has(call.id ?? ""));
    if (kept.length === 0 && !textOfContent(message.content)) {
      removed.add(index);
      continue;
    }
    messages[index] = new AIMessage({ content: message.content, tool_calls: kept });
  }

  return removed.size > 0 ? messages.filter((_, i) => !removed.has(i)) : messages;
}

/** Converts a LangChain message into a persistable row; system messages are not stored. */
export function messageToRow(message: BaseMessage): MessageRow | null {
  const type = message.getType();
  const text = textOfContent(message.content);

  if (type === "human") {
    return { role: "user", content: textContent(text), toolCalls: null, toolCallId: null, toolName: null };
  }

  if (type === "ai") {
    const calls = (message as AIMessage).tool_calls ?? [];
    // Nothing to persist: replayed as `assistant: ""` it would get every later request rejected.
    if (calls.length === 0 && !text) return null;
    return {
      role: "assistant",
      content: text ? textContent(text) : null,
      toolCalls: calls.length ? calls : null,
      toolCallId: null,
      toolName: null,
    };
  }

  if (type === "tool") {
    const tool = message as ToolMessage;
    return {
      role: "tool",
      content: textContent(text),
      toolCalls: null,
      toolCallId: tool.tool_call_id,
      toolName: tool.name ?? null,
    };
  }

  return null;
}

/** The newest `limit` rows of the thread, sanitized, oldest first. */
export async function loadHistory(
  store: Store,
  params: { userId: string; threadId: string; limit: number },
): Promise<BaseMessage[]> {
  const rows = await store.listRecentMessages(params.userId, params.threadId, params.limit);
  return rowsToMessages(rows);
}

export async function saveMessages(
  store: Store,
  params: { userId: string; threadId: string; messages: BaseMessage[] },
): Promise<void> {
  const rows = params.messages.map(messageToRow).filter((r): r is MessageRow => r !== null);
  if (rows.length === 0) return;
  await store.insertMessages(params.userId, params.threadId, rows);
}
