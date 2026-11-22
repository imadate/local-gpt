import json
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import httpx

from .agent import BASE_URL, MODEL, run_agent

app = FastAPI(title="Local GPT")


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: list[Message]
    model: str | None = None


@app.get("/api/models")
def models():
    """List locally installed models (Ollama); fall back to the default."""
    try:
        r = httpx.get(BASE_URL.removesuffix("/v1") + "/api/tags", timeout=5)
        names = [m["name"] for m in r.json().get("models", [])]
    except Exception:
        names = []
    return {"default": MODEL, "models": names or [MODEL]}


@app.post("/api/chat")
def chat(req: ChatRequest):
    def events():
        try:
            for ev in run_agent([m.model_dump() for m in req.messages], req.model):
                yield f"data: {json.dumps(ev)}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


# Serve the built frontend if present (production: one process, one port).
_dist = Path(__file__).resolve().parents[3] / "frontend" / "dist"
if _dist.exists():
    app.mount("/", StaticFiles(directory=_dist, html=True), name="web")
