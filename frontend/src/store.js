import { useEffect, useState } from "react";

const KEY = "local-gpt:state";
const load = () => {
  try { return JSON.parse(localStorage.getItem(KEY)) || {}; } catch { return {}; }
};

// Persisted chats + selected model.
export function useStore() {
  const [state, setState] = useState(() => {
    const s = load();
    return { chats: s.chats || [], activeId: s.activeId || null, model: s.model || null };
  });
  useEffect(() => {
    try { localStorage.setItem(KEY, JSON.stringify(state)); } catch { /* ignore */ }
  }, [state]);
  return [state, setState];
}
