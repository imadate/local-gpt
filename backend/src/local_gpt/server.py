import json
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import httpx

from . import config
from .agent import run_agent, warm_up

@asynccontextmanager
async def lifespan(_: FastAPI):
    threading.Thread(target=warm_up, args=(config.default_model(),), daemon=True).start()
    yield


app = FastAPI(title="Local GPT", lifespan=lifespan)


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    thread_id: str
    messages: list[Message] = []  # starts a turn
    resume: str | None = None  # the user's answer to an `ask` event; continues that turn
    model: str | None = None


@app.get("/api/models")
def models():
    """Installed Ollama models that config.yaml has not disabled."""
    try:
        r = httpx.get(config.server()["base_url"] + "/api/tags", timeout=5)
        names = [m["name"] for m in r.json().get("models", [])]
    except Exception:
        names = []
    names = [n for n in names if config.is_enabled(n)]
    default = config.default_model(names)
    return {"default": default, "models": names or [default]}


class WarmupRequest(BaseModel):
    model: str


@app.post("/api/warmup")
def warmup(req: WarmupRequest):
    """Fire-and-forget: preload `model` and its prompt prefix (called when the user picks a model)."""
    threading.Thread(target=warm_up, args=(req.model,), daemon=True).start()
    return {"ok": True}


@app.post("/api/chat")
def chat(req: ChatRequest):
    def events():
        try:
            for ev in run_agent(req.thread_id, [m.model_dump() for m in req.messages], req.resume, req.model):
                yield f"data: {json.dumps(ev)}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


# Serve the built frontend if present (production: one process, one port).
_dist = Path(__file__).resolve().parents[3] / "frontend" / "dist"
if _dist.exists():
    app.mount("/", StaticFiles(directory=_dist, html=True), name="web")
