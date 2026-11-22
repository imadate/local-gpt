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

function Part({ part, streaming }) {
  if (part.type === "text") return <Markdown>{part.text}</Markdown>;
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

export default function Message({ msg, streaming }) {
  if (msg.role === "user")
    return <div className="row user"><div className="bubble">{msg.content}</div></div>;

  const last = msg.parts.length - 1;
  return (
    <div className="row assistant">
      <div className="avatar">✦</div>
      <div className="content">
        {msg.parts.map((p, i) => (
          <Part key={i} part={p} streaming={streaming && i === last} />
        ))}
        {streaming && msg.parts.length === 0 && <span className="spinner" />}
        {msg.error && <div className="err">{msg.error}</div>}
      </div>
    </div>
  );
}
