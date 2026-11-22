// An error the server answered on purpose (blocked, rate limited, too large ...): its message is for the user.
export class ApiError extends Error {}

// If the backend has API keys configured, the key is read from localStorage["local-gpt:key"].
function authHeaders() {
  try {
    const key = localStorage.getItem("local-gpt:key");
    return key ? { Authorization: `Bearer ${key}` } : {};
  } catch { return {}; }
}

async function check(res) {
  if (res.ok) return res;
  let detail = "";
  try { const j = await res.json(); detail = typeof j.detail === "string" ? j.detail : ""; } catch { /* not JSON */ }
  const wait = res.headers.get("Retry-After");
  const msg = detail || (res.status === 401 ? "This server needs an API key." : `Server returned ${res.status}`);
  throw new ApiError(res.status === 429 && wait && !detail.includes("Try again") ? `${msg} (retry in ${wait}s)` : msg);
}

export async function getModels() {
  const res = await check(await fetch("/api/models", { headers: authHeaders() }));
  return res.json();
}

// Ask the backend to preload a model and its prompt prefix (prompt caching); failures don't matter.
export const warmup = (model) =>
  fetch("/api/warmup", { method: "POST", headers: { "Content-Type": "application/json", ...authHeaders() }, body: JSON.stringify({ model }) }).catch(() => {});

// Streams agent events: reasoning | token | tool_call | tool_result | ask | done | error
// body: {thread_id, model, messages} to start a turn, or {thread_id, model, resume} to answer an `ask`.
export async function* streamChat(body, signal) {
  const res = await check(await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json", ...authHeaders() },
    body: JSON.stringify(body),
    signal,
  }));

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
