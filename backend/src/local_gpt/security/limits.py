"""Request validation: strict shapes with Pydantic, size/token limits from config."""

from typing import Literal

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .. import config as settings

_ID = r"^[A-Za-z0-9_-]{8,64}$"


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["user", "assistant"]  # clients may never send a system/tool turn
    content: str


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    thread_id: str = Field(pattern=_ID)
    messages: list[Message] = Field(default_factory=list, max_length=200)
    resume: str | None = None  # the user's answer to an `ask`; continues that turn
    model: str | None = Field(default=None, max_length=100, pattern=r"^[\w.:/@+-]+$")


class WarmupRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str = Field(max_length=100, pattern=r"^[\w.:/@+-]+$")


def _texts(req: ChatRequest) -> list[str]:
    return [m.content for m in req.messages] + ([req.resume] if req.resume is not None else [])


def validate_chat(req: ChatRequest) -> None:
    """Raise HTTPException for requests that are well-formed JSON but not acceptable."""
    lim = settings.security()["limits"]
    if (req.resume is None) == (not req.messages):
        raise HTTPException(422, "Send either `messages` (new turn) or `resume` (answer to a question), not both or neither.")
    if req.messages and req.messages[-1].role != "user":
        raise HTTPException(422, "The last message must come from the user.")
    if len(req.messages) > lim["max_messages"]:
        raise HTTPException(413, f"Too many messages (max {lim['max_messages']}).")
    total = 0
    for text in _texts(req):
        if "\x00" in text:
            raise HTTPException(422, "Messages must not contain NUL bytes.")
        if not text.strip():
            raise HTTPException(422, "Messages must not be empty.")
        if len(text) > lim["max_message_chars"]:
            raise HTTPException(413, f"A message is too long (max {lim['max_message_chars']} characters).")
        total += len(text)
    if total / 4 > lim["max_input_tokens"]:
        raise HTTPException(413, f"Conversation too long (about {int(total / 4)} tokens; max {lim['max_input_tokens']}). Start a new chat.")


class BodyLimitMiddleware:
    """ASGI middleware: refuse oversized bodies up front (Content-Length) and while streaming."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] not in ("POST", "PUT", "PATCH"):
            return await self.app(scope, receive, send)
        limit = settings.security()["limits"]["max_body_bytes"]
        declared = dict(scope["headers"]).get(b"content-length")
        if declared and declared.isdigit() and int(declared) > limit:
            return await self._reject(send)
        seen = 0

        async def limited_receive():
            nonlocal seen
            msg = await receive()
            if msg["type"] == "http.request":
                seen += len(msg.get("body", b""))
                if seen > limit:
                    raise _TooLarge()
            return msg

        try:
            await self.app(scope, limited_receive, send)
        except _TooLarge:
            await self._reject(send)

    @staticmethod
    async def _reject(send):
        from . import metrics
        metrics.blocked.labels("body_too_large").inc()
        body = b'{"detail":"Request body too large."}'
        await send({"type": "http.response.start", "status": 413,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})


class _TooLarge(Exception):
    pass
