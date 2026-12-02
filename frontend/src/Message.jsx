import Markdown from "./Markdown.jsx";

const TOOL_LABEL = {
  web_search: (a) => `Searched the web for “${a.query}”`,
  fetch_url: (a) => `Read ${a.url}`,
  run_python: () => "Ran Python code",
};

function Details({ summary, running, children }) {
  return (
    <details className="step">
      <summary>
        {running && <span className="spinner" />}
        {summary}
      </summary>
      <div className="step-body">{children}</div>
    </details>
  );
}

function Ask({ part, onAnswer }) {
  const waiting = part.answer === undefined;
  return (
    <div className="ask">
      <div className="ask-q">{part.question}</div>
      {waiting && onAnswer && part.options.length > 0 && (
        <div className="ask-options">
          {part.options.map((o) => <button key={o} onClick={() => onAnswer(o)}>{o}</button>)}
        </div>
      )}
      {waiting ? <div className="ask-hint">Type your answer below</div> : <div className="ask-a">{part.answer}</div>}
    </div>
  );
}

function Part({ part, streaming, onAnswer }) {
  if (part.type === "ask") return <Ask part={part} onAnswer={onAnswer} />;
  if (part.type === "text") return <Markdown>{part.text}</Markdown>;
  // Collapsed like the web-search steps: "Thinking…" while streaming, click to read the text.
  if (part.type === "reasoning")
    return <Details summary={streaming ? "Thinking…" : "Thought process"} running={streaming}><pre>{part.text}</pre></Details>;
  const label = (TOOL_LABEL[part.name] || (() => part.name))(part.args);
  const running = part.output === undefined;
  return (
    <Details summary={label} running={running}>
      {part.name === "run_python" && <pre>{part.args.code}</pre>}
      {!running && <pre>{part.output}</pre>}
    </Details>
  );
}

export default function Message({ msg, streaming, onAnswer }) {
  if (msg.role === "user")
    return <div className="row user"><div className="bubble"><div className="who">you</div>{msg.content}</div></div>;

  const last = msg.parts.length - 1;
  return (
    <div className="row assistant">
      <div className="content">
        <div className="who">local gpt</div>
        {msg.parts.map((p, i) => (
          <Part key={i} part={p} streaming={streaming && i === last} onAnswer={onAnswer} />
        ))}
        {streaming && msg.parts.length === 0 && <span className="spinner" />}
        {msg.cached && <div className="cached">⚡ Answered from cache{msg.cached === "semantic" ? " (similar question)" : ""}</div>}
        {msg.error && <div className="err">{msg.error}</div>}
      </div>
    </div>
  );
}
