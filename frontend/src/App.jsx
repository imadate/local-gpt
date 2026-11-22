import { useEffect, useRef, useState } from "react";
import { getModels, streamChat } from "./api.js";
import { useStore } from "./store.js";
import Message from "./Message.jsx";

const uid = () => crypto.randomUUID();

// Flatten stored messages into the plain text history the model needs.
const toApi = (msgs) =>
  msgs.map((m) => ({
    role: m.role,
    content: m.role === "user" ? m.content : m.parts.filter((p) => p.type === "text").map((p) => p.text).join(""),
  })).filter((m) => m.content);

// Apply one streamed event to an assistant message's parts.
function applyEvent(msg, ev) {
  const parts = [...msg.parts];
  const last = parts[parts.length - 1];
  if (ev.type === "token" || ev.type === "reasoning") {
    const type = ev.type === "token" ? "text" : "reasoning";
    if (last?.type === type) parts[parts.length - 1] = { ...last, text: last.text + ev.text };
    else parts.push({ type, text: ev.text });
  } else if (ev.type === "tool_call") {
    parts.push({ type: "tool", id: ev.id, name: ev.name, args: ev.args });
  } else if (ev.type === "tool_result") {
    const i = parts.findIndex((p) => p.id === ev.id);
    if (i >= 0) parts[i] = { ...parts[i], output: ev.output };
  } else if (ev.type === "error") {
    return { ...msg, parts, error: ev.message };
  }
  return { ...msg, parts };
}

export default function App() {
  const [state, setState] = useStore();
  const [models, setModels] = useState([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [sidebar, setSidebar] = useState(true);
  const abortRef = useRef(null);
  const bottomRef = useRef(null);

  const chat = state.chats.find((c) => c.id === state.activeId);
  const messages = chat?.messages || [];
  const model = state.model || models[0] || "";

  useEffect(() => {
    getModels()
      .then(({ models, default: def }) => {
        setModels(models);
        setState((s) => (s.model && models.includes(s.model) ? s : { ...s, model: models.includes(def) ? def : models[0] }));
      })
      .catch(() => {});
  }, [setState]);

  useEffect(() => { bottomRef.current?.scrollIntoView({ behavior: "smooth" }); }, [messages]);

  const updateChat = (id, fn) =>
    setState((s) => ({ ...s, chats: s.chats.map((c) => (c.id === id ? fn(c) : c)) }));

  const newChat = () => setState((s) => ({ ...s, activeId: null }));
  const deleteChat = (id) =>
    setState((s) => ({ ...s, chats: s.chats.filter((c) => c.id !== id), activeId: s.activeId === id ? null : s.activeId }));

  async function send() {
    const text = input.trim();
    if (!text || busy) return;

    let id = state.activeId;
    const userMsg = { id: uid(), role: "user", content: text };
    const botMsg = { id: uid(), role: "assistant", parts: [] };
    const history = [...messages, userMsg];

    if (!chat) {
      id = uid();
      const title = text.length > 40 ? text.slice(0, 40) + "…" : text;
      setState((s) => ({ ...s, activeId: id, chats: [{ id, title, messages: [userMsg, botMsg] }, ...s.chats] }));
    } else {
      updateChat(id, (c) => ({ ...c, messages: [...history, botMsg] }));
    }
    setInput("");
    setBusy(true);

    const controller = new AbortController();
    abortRef.current = controller;
    const patch = (ev) =>
      updateChat(id, (c) => ({ ...c, messages: c.messages.map((m) => (m.id === botMsg.id ? applyEvent(m, ev) : m)) }));

    try {
      for await (const ev of streamChat(toApi(history), model, controller.signal)) patch(ev);
    } catch (err) {
      if (err.name !== "AbortError") patch({ type: "error", message: `Could not reach the server: ${err.message}` });
    } finally {
      setBusy(false);
      abortRef.current = null;
    }
  }

  const onKeyDown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); }
  };

  return (
    <div className={`layout${sidebar ? "" : " collapsed"}`}>
      <aside>
        <button className="new" onClick={newChat}>✎ New chat</button>
        <nav>
          {state.chats.map((c) => (
            <div key={c.id} className={`item${c.id === state.activeId ? " active" : ""}`} onClick={() => !busy && setState((s) => ({ ...s, activeId: c.id }))}>
              <span>{c.title}</span>
              <button title="Delete" onClick={(e) => { e.stopPropagation(); if (!busy) deleteChat(c.id); }}>✕</button>
            </div>
          ))}
        </nav>
      </aside>

      <section className="chat">
        <header>
          <button className="icon" onClick={() => setSidebar((v) => !v)} title="Toggle sidebar">☰</button>
        </header>

        <main>
          <div className="thread">
            {messages.length === 0 ? (
              <div className="hero">What can I help with?</div>
            ) : (
              messages.map((m, i) => <Message key={m.id} msg={m} streaming={busy && i === messages.length - 1} />)
            )}
            <div ref={bottomRef} />
          </div>
        </main>

        <footer>
          <div className="composer">
            <textarea value={input} onChange={(e) => setInput(e.target.value)} onKeyDown={onKeyDown} placeholder="Message Local GPT" rows={1} />
            <select className="model" value={model} onChange={(e) => setState((s) => ({ ...s, model: e.target.value }))} disabled={busy} title="Model">
              {(models.length ? models : [model]).map((m) => <option key={m} value={m}>{m}</option>)}
            </select>
            {busy ? (
              <button className="send" onClick={() => abortRef.current?.abort()} title="Stop">■</button>
            ) : (
              <button className="send" onClick={send} disabled={!input.trim()} title="Send">↑</button>
            )}
          </div>
          <p className="hint">Local models can make mistakes. Check important info.</p>
        </footer>
      </section>
    </div>
  );
}
