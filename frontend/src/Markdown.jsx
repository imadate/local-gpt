import { useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

function CodeBlock({ lang, code }) {
  const [copied, setCopied] = useState(false);
  const copy = () => {
    navigator.clipboard.writeText(code);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };
  return (
    <div className="codeblock">
      <div className="codebar">
        <span>{lang || "code"}</span>
        <button onClick={copy}>{copied ? "Copied!" : "Copy code"}</button>
      </div>
      <pre><code>{code}</code></pre>
    </div>
  );
}

const components = {
  pre: ({ children }) => children,
  code({ className, children }) {
    const text = String(children);
    const lang = /language-(\w+)/.exec(className || "")?.[1];
    if (lang || text.includes("\n")) return <CodeBlock lang={lang} code={text.replace(/\n$/, "")} />;
    return <code className="inline">{children}</code>;
  },
  a: ({ href, children }) => <a href={href} target="_blank" rel="noreferrer">{children}</a>,
};

export default function Markdown({ children }) {
  return (
    <div className="md">
      <ReactMarkdown remarkPlugins={[remarkGfm]} components={components}>{children}</ReactMarkdown>
    </div>
  );
}
