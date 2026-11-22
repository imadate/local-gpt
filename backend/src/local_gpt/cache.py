"""Response cache: replay a stored answer for a repeated (or, optionally, paraphrased) question.

Only the *first* message of a chat is cached; later messages depend on the conversation, so the same
words can mean something else. An entry is keyed by model + the model's settings (a config edit
invalidates it) + the normalized question. Answers that asked the user something, failed, or were
produced for time-sensitive questions are never stored; answers that used web tools expire sooner.
"""

import hashlib
import json
import logging
import math
import re
import sqlite3
import threading
import time

import httpx

from . import config as settings, prompts

log = logging.getLogger("uvicorn.error")
_lock = threading.Lock()
_conns: dict = {}
_IGNORED = {"enabled", "keep_alive", "warmup"}  # settings that don't change the answer
_embed_failed = False


def _db() -> sqlite3.Connection:
    path = settings.cache()["path"]
    if path not in _conns:
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path, check_same_thread=False)
        conn.execute("""CREATE TABLE IF NOT EXISTS entries (
            key TEXT PRIMARY KEY, model TEXT, sig TEXT, question TEXT, emb TEXT,
            events TEXT, created REAL, hits INTEGER DEFAULT 0, ttl REAL)""")
        try:  # tables made before per-entry expiry existed
            conn.execute("ALTER TABLE entries ADD COLUMN ttl REAL")
        except sqlite3.OperationalError:
            pass
        _conns[path] = conn
    return _conns[path]


def _normalize(q: str) -> str:
    return re.sub(r"\s+", " ", q.strip().lower()).strip(" ?!.,;:")


def _signature(model: str, cfg: dict) -> str:
    relevant = {k: v for k, v in cfg.items() if k not in _IGNORED}
    return hashlib.sha256(json.dumps([model, relevant, prompts.fingerprint()], sort_keys=True, default=str).encode()).hexdigest()[:16]


def _volatile(question: str, c: dict) -> bool:
    words = "|".join(re.escape(k) for k in c["skip_keywords"])
    return len(question) > 2000 or bool(words and re.search(rf"\b({words})\b", question, re.I))


def _embed(text: str, c: dict) -> list[float] | None:
    global _embed_failed
    if not c["semantic"] or _embed_failed:
        return None
    try:
        r = httpx.post(settings.server()["base_url"] + "/api/embed",
                       json={"model": c["embedding_model"], "input": text}, timeout=30)
        r.raise_for_status()
        v = r.json()["embeddings"][0]
    except Exception as e:
        _embed_failed = True  # don't retry (and slow down) every message; restart/edit config to retry
        log.warning("semantic cache off: embedding model %r unavailable (%s). `ollama pull %s` to enable it.",
                    c["embedding_model"], e, c["embedding_model"])
        return None
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def lookup(model: str, cfg: dict, question: str) -> tuple[list[dict], str, float] | None:
    """Return (events, "exact" | "semantic", similarity) or None."""
    c = settings.cache()
    if not c["enabled"] or _volatile(question, c):
        return None
    sig, norm = _signature(model, cfg), _normalize(question)
    key = hashlib.sha256(f"{sig}|{norm}".encode()).hexdigest()
    now = time.time()
    with _lock:
        db = _db()
        row = db.execute("SELECT events FROM entries WHERE key=? AND created + COALESCE(ttl, ?) > ?", (key, c["ttl_hours"] * 3600, now)).fetchone()
        if row:
            db.execute("UPDATE entries SET hits=hits+1 WHERE key=?", (key,)); db.commit()
            return json.loads(row[0]), "exact", 1.0
        rows = db.execute("SELECT key, emb, events FROM entries WHERE sig=? AND created + COALESCE(ttl, ?) > ? AND emb IS NOT NULL",
                          (sig, c["ttl_hours"] * 3600, now)).fetchall()
    if not rows:
        return None
    q = _embed(question, c)
    if q is None:
        return None
    best = max(((sum(a * b for a, b in zip(q, json.loads(emb))), k, ev) for k, emb, ev in rows), key=lambda t: t[0])
    if best[0] < c["similarity_threshold"]:
        return None
    with _lock:
        db.execute("UPDATE entries SET hits=hits+1 WHERE key=?", (best[1],)); db.commit()
    return json.loads(best[2]), "semantic", round(best[0], 3)


def _compact(events: list[dict]) -> list[dict]:
    """Merge runs of reasoning/token events so a stored answer is a few rows, not thousands of chunks."""
    out: list[dict] = []
    for e in events:
        if out and e["type"] in ("reasoning", "token") and out[-1]["type"] == e["type"]:
            out[-1] = {**out[-1], "text": out[-1]["text"] + e["text"]}
        else:
            out.append(e)
    return out


def store(model: str, cfg: dict, question: str, events: list[dict]) -> bool:
    c = settings.cache()
    if not c["enabled"] or _volatile(question, c):
        return False
    types = {e["type"] for e in events}
    text = "".join(e.get("text", "") for e in events if e["type"] == "token")
    used = {e["name"] for e in events if e["type"] == "tool_call"}
    if (types & {"ask", "error", "cache"}) or not text.strip() or "*(Stopped after" in text:
        return False
    hours = c["short_ttl_hours"] if used & set(c["short_ttl_tools"]) else c["ttl_hours"]
    emb = _embed(question, c)
    sig, norm = _signature(model, cfg), _normalize(question)
    key = hashlib.sha256(f"{sig}|{norm}".encode()).hexdigest()
    payload = json.dumps([e for e in _compact(events) if e["type"] != "done"])
    with _lock:
        db = _db()
        db.execute("INSERT OR REPLACE INTO entries (key, model, sig, question, emb, events, created, ttl) VALUES (?,?,?,?,?,?,?,?)",
                   (key, model, sig, question, json.dumps(emb) if emb else None, payload, time.time(), hours * 3600))
        db.execute("DELETE FROM entries WHERE key NOT IN (SELECT key FROM entries ORDER BY created DESC LIMIT ?)",
                   (c["max_entries"],))
        db.commit()
    return True
