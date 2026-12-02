import { useEffect, useRef, useState } from "react";
import { ApiError, getModels, streamChat, warmup } from "./api.js";
import { useStore } from "./store.js";
import Message from "./Message.jsx";

const uid = () => crypto.randomUUID();

const SUGGESTIONS = [
  { tag: "search", text: "What are the biggest tech stories this week?" },
  { tag: "code", text: "Write a Python script that finds duplicate files in a folder" },
  { tag: "explain", text: "Explain how transformers work, step by step" },
  { tag: "time", text: "How many days are left until the end of the year?" },
];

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
  } else if (ev.type === "cache") {
    return { ...msg, parts, cached: ev.kind };
  } else if (ev.type === "think_close") {
    // A </think> arrived with no opener: the text streamed so far in this reply was thinking.
    if (last?.type === "text") {
      parts.pop();
      const prev = parts[parts.length - 1];
      if (prev?.type === "reasoning") parts[parts.length - 1] = { ...prev, text: prev.text + last.text };
      else parts.push({ type: "reasoning", text: last.text });
    }
  } else if (ev.type === "tool_call") {
    parts.push({ type: "tool", id: ev.id, name: ev.name, args: ev.args });
  } else if (ev.type === "tool_result") {
    const i = parts.findIndex((p) => p.id === ev.id);
    if (i >= 0) parts[i] = { ...parts[i], output: ev.output };
  } else if (ev.type === "ask") {
    parts.push({ type: "ask", question: ev.question, options: ev.options || [] });
  } else if (ev.type === "answer") {
    const i = parts.map((p) => p.type).lastIndexOf("ask");
    if (i >= 0) parts[i] = { ...parts[i], answer: ev.text };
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
  const mainRef = useRef(null);
  const stickRef = useRef(true); // follow new text only while the user is at the bottom

  const chat = state.chats.find((c) => c.id === state.activeId);
  const messages = chat?.messages || [];
  const model = state.model || models[0] || "";

  // Load installed models; if the backend isn't up yet, keep retrying instead of leaving the list empty.
  useEffect(() => {
    let timer, stopped = false;
    const load = () =>
      getModels()
        .then(({ models, default: def }) => {
          if (stopped) return;
          setModels(models);
          setState((s) => (s.model && models.includes(s.model) ? s : { ...s, model: models.includes(def) ? def : models[0] }));
        })
        // Retry only while the server is unreachable. If it answered (401, 429 ...), retrying would just earn strikes.
        .catch((err) => { if (!stopped && !(err instanceof ApiError)) timer = setTimeout(load, 3000); });
    load();
    return () => { stopped = true; clearTimeout(timer); };
  }, [setState]);

  useEffect(() => { if (model && models.includes(model)) warmup(model); }, [model, models]);

  // Follow streaming text, but stop as soon as the user scrolls up; resume when they return to the bottom.
  const onScroll = () => {
    const el = mainRef.current;
    stickRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
  };
  useEffect(() => {
    const el = mainRef.current;
    if (el && stickRef.current) el.scrollTop = el.scrollHeight;
  }, [messages]);
  useEffect(() => { stickRef.current = true; }, [state.activeId]); // opening a chat starts at the bottom

  const updateChat = (id, fn) =>
    setState((s) => ({ ...s, chats: s.chats.map((c) => (c.id === id ? fn(c) : c)) }));

  const newChat = () => setState((s) => ({ ...s, activeId: null }));
  const deleteChat = (id) =>
    setState((s) => ({ ...s, chats: s.chats.filter((c) => c.id !== id), activeId: s.activeId === id ? null : s.activeId }));

  async function send(override) {
    const text = (override ?? input).trim();
    if (!text || busy) return;

    const pending = chat?.pending; // an `ask` is waiting: this message is the answer
    let id = state.activeId;
    let botId, body;

    if (pending) {
      botId = messages[messages.length - 1].id;
      body = { thread_id: pending, model, resume: text };
      updateChat(id, (c) => ({
        ...c, pending: null,
        messages: c.messages.map((m) => (m.id === botId ? applyEvent(m, { type: "answer", text }) : m)),
      }));
    } else {
      const userMsg = { id: uid(), role: "user", content: text };
      const botMsg = { id: uid(), role: "assistant", parts: [] };
      const history = [...messages, userMsg];
      botId = botMsg.id;
      body = { thread_id: uid(), model, messages: toApi(history) };
      if (!chat) {
        id = uid();
        const title = text.length > 40 ? text.slice(0, 40) + "…" : text;
        setState((s) => ({ ...s, activeId: id, chats: [{ id, title, messages: [userMsg, botMsg] }, ...s.chats] }));
      } else {
        updateChat(id, (c) => ({ ...c, messages: [...history, botMsg] }));
      }
    }
    setInput("");
    setBusy(true);
    stickRef.current = true; // a new message jumps to the bottom

    const controller = new AbortController();
    abortRef.current = controller;
    const patch = (ev) =>
      updateChat(id, (c) => ({
        ...c,
        // `ask` pauses the turn server-side; remember its thread so the next message resumes it.
        pending: ev.type === "ask" ? body.thread_id : ev.type === "error" ? null : c.pending,
        messages: c.messages.map((m) => (m.id === botId ? applyEvent(m, ev) : m)),
      }));

    try {
      for await (const ev of streamChat(body, controller.signal)) patch(ev);
    } catch (err) {
      if (err.name !== "AbortError")
        patch({ type: "error", message: err instanceof ApiError ? err.message : `Could not reach the server: ${err.message}` });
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
        <div className="brand"><span className="mark">◐</span> local<b>gpt</b></div>
        <button className="new" onClick={newChat}><span>+</span> New thread</button>
        <div className="side-label">Threads</div>
        <nav>
          {state.chats.map((c) => (
            <div key={c.id} className={`item${c.id === state.activeId ? " active" : ""}`} onClick={() => !busy && setState((s) => ({ ...s, activeId: c.id }))}>
              <span>{c.title}</span>
              <button title="Delete" onClick={(e) => { e.stopPropagation(); if (!busy) deleteChat(c.id); }}>✕</button>
            </div>
          ))}
          {state.chats.length === 0 && <div className="empty-nav">No threads yet</div>}
        </nav>
        <div className="side-foot"><span className="dot" /> runs on your machine</div>
      </aside>

      <section className="chat">
        <header>
          <button className="icon" onClick={() => setSidebar((v) => !v)} title="Toggle sidebar">☰</button>
          <span className="crumb">{chat ? chat.title : "New thread"}</span>
          <span className="status">{busy ? <><span className="spinner" /> working</> : <><span className="dot" /> {model || "no model"}</>}</span>
        </header>

        <main ref={mainRef} onScroll={onScroll}>
          <div className="thread">
            {messages.length === 0 ? (
              <div className="hero">
                <div className="hero-kicker">private · offline-first · yours</div>
                <h1>Ask <em>anything.</em><br />It stays here.</h1>
                <div className="suggest">
                  {SUGGESTIONS.map((x) => (
                    <button key={x.text} onClick={() => send(x.text)} disabled={busy || !model}>
                      <span className="tag">{x.tag}</span>{x.text}
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              messages.map((m, i) => <Message key={m.id} msg={m} streaming={busy && i === messages.length - 1} onAnswer={i === messages.length - 1 && chat?.pending && !busy ? send : null} />)
            )}
          </div>
        </main>

        <footer>
          <div className="composer">
            <textarea value={input} onChange={(e) => setInput(e.target.value)} onKeyDown={onKeyDown} placeholder={chat?.pending ? "Answer the question above…" : "Type a message…  (Enter to send, Shift+Enter for a new line)"} rows={1} />
            <div className="toolbar">
              <select className="model" value={model} onChange={(e) => setState((s) => ({ ...s, model: e.target.value }))} disabled={busy} title="Model">
                {(models.length ? models : [model]).map((m) => <option key={m} value={m}>{m}</option>)}
              </select>
              {busy ? (
                <button className="send" onClick={() => abortRef.current?.abort()} title="Stop">■ Stop</button>
              ) : (
                <button className="send" onClick={() => send()} disabled={!input.trim()} title="Send">Send ↵</button>
              )}
            </div>
          </div>
          <p className="hint">Local models can make mistakes. Check important info.</p>
        </footer>
      </section>
    </div>
  );
}
