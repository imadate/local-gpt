export async function getModels() {
  const res = await fetch("/api/models");
  if (!res.ok) throw new Error(`Server returned ${res.status}`);
  return res.json();
}

// Ask the backend to preload a model and its prompt prefix (prompt caching); failures don't matter.
export const warmup = (model) =>
  fetch("/api/warmup", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ model }) }).catch(() => {});

// Streams agent events: reasoning | token | tool_call | tool_result | ask | done | error
// body: {thread_id, model, messages} to start a turn, or {thread_id, model, resume} to answer an `ask`.
export async function* streamChat(body, signal) {
  const res = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok) throw new Error(`Server returned ${res.status}`);

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) return;
    buffer += decoder.decode(value, { stream: true });
    const frames = buffer.split("\n\n");
    buffer = frames.pop();
    for (const frame of frames) {
      if (frame.startsWith("data:")) yield JSON.parse(frame.slice(5));
    }
  }
}
