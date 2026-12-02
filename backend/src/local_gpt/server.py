import hmac
import json
import logging
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from . import config, prompts
from .agent import run_agent, warm_up
from .security import abuse, guard, hub, metrics
from .security.limits import BodyLimitMiddleware, ChatRequest, WarmupRequest, validate_chat

log = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(_: FastAPI):
    threading.Thread(target=warm_up, args=(config.default_model(),), daemon=True).start()
    sec = config.security()
    need_pii = sec["pii"]["input"] != "off" or sec["pii"]["output"] != "off"
    cl = sec["classifier"]
    threading.Thread(target=hub.warm, daemon=True, kwargs={
        "pii_entities": sec["pii"]["entities"] if need_pii else None,
        "secrets": sec["output"]["redact_secrets"],
        "jailbreak_threshold": cl["hub_threshold"] if cl["enabled"] and cl["backend"] == "hub" else None,
    }).start()
    yield


# --- identity, authentication, rate limiting ------------------------------------------------------------
def _rl() -> dict:
    return config.security()["rate_limit"]


def user_key(request: Request) -> str:
    return getattr(request.state, "user", None) if getattr(request.state, "user", "anonymous") != "anonymous" else get_remote_address(request)


def client_id(request: Request) -> str:
    u = getattr(request.state, "user", "anonymous")
    return u if u != "anonymous" else get_remote_address(request)


limiter = Limiter(
    key_func=get_remote_address,
    storage_uri=_rl()["storage_uri"],  # memory:// or redis://host:port (needs a restart to change)
    enabled=_rl()["enabled"],
    headers_enabled=True,
    in_memory_fallback_enabled=True,  # if Redis is unreachable, degrade to per-process limits instead of failing
)

app = FastAPI(title="Local GPT", lifespan=lifespan)
app.state.limiter = limiter
app.add_middleware(BodyLimitMiddleware)


def gate(request: Request) -> str:
    """Runs before every /api route: refuse banned clients, then authenticate. Returns the user name."""
    ip = get_remote_address(request)
    if left := abuse.banned_for(ip):
        metrics.blocked.labels("banned").inc()
        raise HTTPException(429, "Too many blocked requests from this client. Try again later.", headers={"Retry-After": str(left)})
    keys: dict = config.security()["auth"]["api_keys"] or {}
    user = "anonymous"
    if keys:
        header = request.headers.get("authorization", "")
        supplied = header[7:].strip() if header.lower().startswith("bearer ") else request.headers.get("x-api-key", "")
        user = next((name for name, key in keys.items() if supplied and hmac.compare_digest(str(key), supplied)), None)
        if user is None:
            metrics.auth_failures.inc()
            abuse.strike(ip, "auth")
            raise HTTPException(401, "Missing or invalid API key.", headers={"WWW-Authenticate": "Bearer"})
    request.state.user = user
    if left := abuse.banned_for(user) if user != "anonymous" else 0:
        metrics.blocked.labels("banned").inc()
        raise HTTPException(429, "This account is temporarily blocked. Try again later.", headers={"Retry-After": str(left)})
    return user


@app.exception_handler(RateLimitExceeded)
async def _rate_limited(request: Request, exc: RateLimitExceeded):
    metrics.rate_limited.labels("user" if getattr(request.state, "user", "anonymous") != "anonymous" else "ip").inc()
    abuse.strike(client_id(request), "rate_limit")
    resp = JSONResponse({"detail": f"Rate limit exceeded ({exc.detail}). Slow down."}, status_code=429)
    return request.app.state.limiter._inject_headers(resp, request.state.view_rate_limit)


@app.exception_handler(RequestValidationError)
async def _malformed(request: Request, exc: RequestValidationError):
    metrics.blocked.labels("malformed").inc()
    abuse.strike(get_remote_address(request), "malformed")
    first = exc.errors()[0] if exc.errors() else {}
    where = ".".join(str(p) for p in first.get("loc", [])[1:]) or "body"
    return JSONResponse({"detail": f"Invalid request: {where}: {first.get('msg', 'malformed payload')}"}, status_code=422)


# --- routes ---------------------------------------------------------------------------------------------
@app.get("/api/models", dependencies=[Depends(gate)])
@limiter.shared_limit(lambda: _rl()["per_ip"], scope="models")
def models(request: Request, response: Response):  # `response`: slowapi adds rate-limit headers to it
    """Installed Ollama models that config.yaml has not disabled."""
    try:
        r = httpx.get(config.server()["base_url"] + "/api/tags", timeout=5)
        names = [m["name"] for m in r.json().get("models", [])]
    except Exception:
        names = []
    names = [n for n in names if config.is_enabled(n)]
    default = config.default_model(names)
    return {"default": default, "models": names or [default]}


@app.post("/api/warmup", dependencies=[Depends(gate)])
@limiter.shared_limit(lambda: _rl()["warmup"], scope="warmup")
def warmup(request: Request, response: Response, req: WarmupRequest):
    """Fire-and-forget: preload `model` and its prompt prefix (called when the user picks a model)."""
    if config.is_enabled(req.model):
        threading.Thread(target=warm_up, args=(req.model,), daemon=True).start()
    return {"ok": True}


@app.post("/api/chat")
@limiter.shared_limit(lambda: _rl()["per_ip"], scope="chat-ip")
@limiter.shared_limit(lambda: _rl()["per_user"], scope="chat-user", key_func=user_key)
def chat(request: Request, req: ChatRequest, user: str = Depends(gate)):
    who = client_id(request)
    try:
        validate_chat(req)
    except HTTPException:
        metrics.blocked.labels("invalid").inc()
        abuse.strike(who, "invalid")
        raise

    texts = [m.content for m in req.messages] + ([req.resume] if req.resume is not None else [])
    verdict = guard.check(texts, [m.role for m in req.messages] + (['user'] if req.resume is not None else []))
    if verdict.risk != "low":
        log.warning("input risk=%s score=%.2f rules=%s stage=%s action=%s client=%s",
                    verdict.risk, verdict.score, verdict.rules, verdict.stage, verdict.action, who)
    if verdict.pii:
        log.info("input PII detected (%s): %s", config.security()["pii"]["input"], verdict.pii)
    if verdict.action == "block":
        metrics.blocked.labels("injection").inc()
        abuse.strike(who, "injection")
        raise HTTPException(400, "Your message was blocked by the security filter because it looks like an attempt to "
                                 "manipulate the assistant or reach protected resources. Rephrase it and try again.")

    if verdict.action == "refuse":  # answered here, the model never sees the message; not a strike, not cached
        metrics.blocked.labels("prompt_request").inc()
        text = prompts.get("messages.prompt_refusal")
        return StreamingResponse(iter([f"data: {json.dumps({'type': 'token', 'text': text})}\n\n",
                                       f"data: {json.dumps({'type': 'done'})}\n\n"]), media_type="text/event-stream")

    messages = [{"role": m.role, "content": verdict.texts[i]} for i, m in enumerate(req.messages)]
    resume = verdict.texts[-1] if req.resume is not None else None
    risk = verdict.risk if verdict.action in ("harden", "block") or verdict.risk != "low" else "low"

    def events():
        t0, outcome = time.perf_counter(), "ok"
        try:
            for ev in run_agent(req.thread_id, messages, resume, req.model, risk=risk):
                if ev["type"] == "ask":
                    outcome = "asked"
                elif ev["type"] == "error":
                    outcome = "error"
                yield f"data: {json.dumps(ev)}\n\n"
        except Exception as e:
            outcome = "error"
            msg = _friendly_error(e, req.model or config.default_model())
            yield f"data: {json.dumps({'type': 'error', 'message': msg})}\n\n"
        finally:
            metrics.request_seconds.labels(outcome).observe(time.perf_counter() - t0)

    return StreamingResponse(events(), media_type="text/event-stream")


def _friendly_error(e: Exception, model: str) -> str:
    """Turn a failure into one clear sentence for the user; the technical detail goes to the log."""
    import httpx
    try:
        from ollama import ResponseError
    except Exception:  # pragma: no cover
        ResponseError = ()
    if isinstance(e, (httpx.ConnectError, httpx.ConnectTimeout)) or "Connection refused" in str(e):
        log.error("chat failed: Ollama is not reachable (%s)", e)
        return prompts.get("messages.model_unreachable")
    if isinstance(e, httpx.TimeoutException):
        log.error("chat failed: the model stopped responding (%s)", e)
        return prompts.get("messages.model_timeout")
    if ResponseError and isinstance(e, ResponseError) and getattr(e, "status_code", 0) == 404:
        log.error("chat failed: model not found (%s)", e)
        return prompts.get("messages.model_missing").format(model=model)
    log.exception("chat failed")
    return prompts.get("messages.generic_error")


@app.get("/metrics")
def prometheus(request: Request):
    """Prometheus scrape endpoint. With API keys configured it needs one; otherwise loopback only."""
    if not config.security()["metrics"]["enabled"]:
        raise HTTPException(404)
    if config.security()["auth"]["api_keys"]:
        gate(request)
    elif (request.client.host if request.client else "") not in ("127.0.0.1", "::1", "localhost"):
        raise HTTPException(403, "Metrics are only available from this machine.")
    return Response(metrics.render(), media_type="text/plain; version=0.0.4")


# Serve the built frontend if present (production: one process, one port).
_dist = Path(__file__).resolve().parents[3] / "frontend" / "dist"
if _dist.exists():
    app.mount("/", StaticFiles(directory=_dist, html=True), name="web")
