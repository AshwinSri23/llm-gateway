"""The gateway's HTTP server: an OpenAI-compatible front that streams every response through unchanged and records
what happened. Week 1 scope: identify, map the model, forward, stream, record."""
from __future__ import annotations

import asyncio
import contextlib
import json
import time
import uuid

import aiohttp
from aiohttp import web
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from .config import Config
from .health import Health
from .metrics import Metrics
from .records import Records
from .stream import StreamObserver

CFG, METRICS, RECORDS, HEALTH, SESSION = (web.AppKey(n, t) for n, t in
    (("cfg", Config), ("metrics", Metrics), ("records", Records), ("health", Health), ("session", aiohttp.ClientSession)))
HOP_HEADERS = {"content-length", "transfer-encoding", "connection", "content-encoding"}


def error(status: int, message: str, kind: str) -> web.Response:
    return web.json_response({"error": {"message": message, "type": kind}}, status=status)


def bearer(request: web.Request) -> str | None:
    auth = request.headers.get("Authorization", "")
    if not auth.lower().startswith("bearer "):
        return None
    return auth[7:].strip() or None


def resolve_model(cfg: Config, requested: str | None) -> str | None:
    """Logical name -> itself; a backend's real model name -> the first logical name pointing at that backend."""
    name = requested or cfg.default_model
    if name in cfg.models:
        return name
    for logical, b in cfg.models.items():
        if cfg.backends[b].model == name:
            return logical
    return None


async def chat_completions(request: web.Request) -> web.StreamResponse:
    t_in = time.monotonic()
    app = request.app
    cfg, metrics = app[CFG], app[METRICS]
    try:
        body = json.loads(await request.read())
        if not isinstance(body, dict):
            raise ValueError("body must be a JSON object")
    except ValueError as e:
        return error(400, f"invalid JSON body: {e}", "invalid_request_error")

    client = cfg.client_for_key(bearer(request))
    logical = resolve_model(cfg, body.get("model"))
    if logical is None:
        return error(404, f"model {body.get('model')!r} not found; available: {sorted(cfg.models)}", "model_not_found")
    backend = cfg.backends[cfg.models[logical]]
    streaming = bool(body.get("stream"))
    upstream_body = dict(body, model=backend.model)
    if streaming:   # ask for the usage chunk so cache hits can be counted (standard OpenAI field; clients ignore it)
        upstream_body["stream_options"] = dict(body.get("stream_options") or {}, include_usage=True)

    labels = (client, logical, backend.name)
    rec = {"id": uuid.uuid4().hex[:12], "ts": time.time(), "client": client, "model": logical, "backend": backend.name,
           "stream": streaming, "tools": len(body.get("tools") or []), "messages": len(body.get("messages") or [])}
    obs = StreamObserver(streaming)
    outcome, status = "ok", None
    headers = {"Content-Type": "application/json"}
    if backend.api_key:
        headers["Authorization"] = f"Bearer {backend.api_key}"
    resp: web.StreamResponse | None = None
    try:
        t_sent = time.monotonic()
        metrics.overhead.observe(t_sent - t_in)
        rec["overhead_ms"] = round((t_sent - t_in) * 1000, 3)
        async with app[SESSION].post(f"{backend.url}/chat/completions", data=json.dumps(upstream_body),
                                     headers=headers) as up:
            status = up.status
            if up.status >= 400:
                outcome = f"backend_{up.status}"
            resp = web.StreamResponse(status=up.status, headers={k: v for k, v in up.headers.items()
                                                                  if k.lower() not in HOP_HEADERS})
            await resp.prepare(request)
            try:
                async for chunk in up.content.iter_any():
                    obs.feed(chunk)
                    await resp.write(chunk)
                await resp.write_eof()
            except (ConnectionResetError, asyncio.CancelledError):
                outcome = "client_disconnected"
                raise
    except (aiohttp.ClientConnectionError, aiohttp.ClientPayloadError, asyncio.TimeoutError) as e:
        if resp is None:                       # nothing sent to the client yet: a clean error is still possible
            outcome, status = "backend_unreachable", 502
            resp = error(502, f"backend {backend.name!r} unreachable: {e.__class__.__name__}", "backend_unreachable")
        else:
            outcome = "backend_dropped"        # mid-stream: the client already has part of an answer
    finally:
        obs.finish()
        t_end = time.monotonic()
        usage = obs.usage
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        if obs.first_token_at:
            metrics.ttft.labels(*labels).observe(obs.first_token_at - t_in)
        metrics.duration.labels(*labels).observe(t_end - t_in)
        metrics.requests.labels(*labels, outcome).inc()
        for counter, value in ((metrics.prompt_tokens, usage.get("prompt_tokens")), (metrics.cached_tokens, cached),
                               (metrics.completion_tokens, usage.get("completion_tokens"))):
            if value:
                counter.labels(*labels).inc(value)
        rec.update(outcome=outcome, status=status, total_s=round(t_end - t_in, 4),
                   ttft_s=round(obs.first_token_at - t_in, 4) if obs.first_token_at else None,
                   prompt_tokens=usage.get("prompt_tokens"), cached_tokens=cached,
                   completion_tokens=usage.get("completion_tokens"), request=body)
        app[RECORDS].write(rec)
    return resp


async def list_models(request: web.Request) -> web.Response:
    cfg = request.app[CFG]
    return web.json_response({"object": "list", "data": [
        {"id": m, "object": "model", "owned_by": "gateway", "backend": b} for m, b in cfg.models.items()]})


async def healthz(request: web.Request) -> web.Response:
    return web.json_response({"gateway": "ok", "backends": request.app[HEALTH].snapshot()})


async def metrics_endpoint(request: web.Request) -> web.Response:
    return web.Response(body=generate_latest(request.app[METRICS].registry), headers={"Content-Type": CONTENT_TYPE_LATEST})


async def recent_requests(request: web.Request) -> web.Response:
    if request.remote not in ("127.0.0.1", "::1"):
        return error(403, "admin endpoints are localhost only", "forbidden")
    try:
        n = max(1, min(int(request.query.get("last", "20")), 1000))
    except ValueError:
        return error(400, "last must be an integer", "invalid_request_error")
    return web.json_response(request.app[RECORDS].last(n))


def make_app(cfg: Config, health_interval: float = 2.0) -> web.Application:
    app = web.Application(client_max_size=64 * 1024 * 1024)       # agent prompts with tool schemas are large
    app[CFG] = cfg
    app[METRICS] = Metrics()
    app[RECORDS] = Records(cfg.records_dir, cfg.records_keep_days)
    app[HEALTH] = Health(cfg.backends, app[METRICS], interval=health_interval)

    async def lifecycle(app: web.Application):
        # no total timeout: long generations are normal; connect timeout catches a dead backend quickly
        app[SESSION] = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_connect=5),
                                             auto_decompress=False)
        poller = asyncio.create_task(app[HEALTH].run(app[SESSION]))
        yield
        poller.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await poller
        await app[SESSION].close()

    app.cleanup_ctx.append(lifecycle)
    app.router.add_post("/v1/chat/completions", chat_completions)
    app.router.add_get("/v1/models", list_models)
    app.router.add_get("/healthz", healthz)
    app.router.add_get("/metrics", metrics_endpoint)
    app.router.add_get("/admin/requests", recent_requests)
    return app
