"""The gateway's HTTP server: an OpenAI-compatible front. Each chat request is identified, rewritten into a
cache-friendly layout, routed to a backend, admitted interactive-first, then streamed back unchanged and recorded."""
from __future__ import annotations

import asyncio
import contextlib
import json
import time
import copy
import uuid

import aiohttp
from aiohttp import web
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from . import rewrite
from .config import Config, Model
from .health import Health
from .metrics import Metrics
from .queue import PriorityGate
from .records import Records
from .stream import StreamObserver

CFG, METRICS, RECORDS, HEALTH, SESSION, GATES = (web.AppKey(n, t) for n, t in
    (("cfg", Config), ("metrics", Metrics), ("records", Records), ("health", Health), ("session", aiohttp.ClientSession),
     ("gates", dict)))
THINK_PREFIX = "/think"
HOP_HEADERS = {"content-length", "transfer-encoding", "connection", "content-encoding"}


def error(status: int, message: str, kind: str) -> web.Response:
    return web.json_response({"error": {"message": message, "type": kind}}, status=status)


def bearer(request: web.Request) -> str | None:
    auth = request.headers.get("Authorization", "")
    if not auth.lower().startswith("bearer "):
        return None
    return auth[7:].strip() or None


def wants_thinking(request: web.Request, body: dict) -> bool:
    """Thinking is asked for by header, by a leading "/think" in the last user message (stripped), or explicitly in
    chat_template_kwargs."""
    if request.headers.get("X-Gateway-Think", "").lower() in ("1", "true", "yes"):
        return True
    if (body.get("chat_template_kwargs") or {}).get("enable_thinking") is True:
        return True
    for m in reversed(body.get("messages") or []):
        if isinstance(m, dict) and m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, str) and c.lstrip().startswith(THINK_PREFIX):
                m["content"] = c.lstrip()[len(THINK_PREFIX):].lstrip()
                return True
            break
    return False


def route(cfg: Config, client: str, requested: str | None, has_tools: bool, think: bool) -> tuple[str | None, int | None]:
    """(logical model, index of the route that chose it). The first matching route wins; else the requested model."""
    for i, r in enumerate(cfg.routes):
        if ((r.client is None or client in r.client) and (r.has_tools is None or r.has_tools == has_tools)
                and (r.think is None or r.think == think)):
            return r.model, i
    return resolve_model(cfg, requested), None


def apply_model_options(body: dict, model: Model) -> None:
    if model.thinking is not None:
        body["chat_template_kwargs"] = dict(body.get("chat_template_kwargs") or {}, enable_thinking=model.thinking)


def resolve_model(cfg: Config, requested: str | None) -> str | None:
    """Logical name -> itself; a backend's real model name -> the first logical name pointing at that backend."""
    name = requested or cfg.default_model
    if name in cfg.models:
        return name
    for m in cfg.models.values():
        if cfg.backends[m.backend].model == name:
            return m.name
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

    original = copy.deepcopy(body)                 # what the client sent, for the record and for replay
    client = cfg.client(bearer(request))
    think = wants_thinking(request, body)
    logical, route_idx = route(cfg, client.name, body.get("model"), bool(body.get("tools")), think)
    if logical is None:
        return error(404, f"model {body.get('model')!r} not found; available: {sorted(cfg.models)}", "model_not_found")
    model = cfg.models[logical]
    backend = cfg.backends[model.backend]
    streaming = bool(body.get("stream"))
    upstream_body = dict(body, model=backend.model)
    apply_model_options(upstream_body, model)
    rewritten = rewrite.apply(upstream_body, cfg.rewrites[client.rewrite]) if client.rewrite else None
    if streaming:   # ask for the usage chunk so cache hits can be counted (standard OpenAI field; clients ignore it)
        upstream_body["stream_options"] = dict(body.get("stream_options") or {}, include_usage=True)

    labels = (client.name, logical, backend.name)
    rec = {"id": uuid.uuid4().hex[:12], "ts": time.time(), "client": client.name, "priority": client.priority,
           "requested_model": original.get("model"), "model": logical, "route": route_idx, "think": think,
           "backend": backend.name, "stream": streaming, "tools": len(body.get("tools") or []),
           "messages": len(body.get("messages") or []), "rewrite": rewritten}
    obs = StreamObserver(streaming)
    outcome, status = "ok", None
    headers = {"Content-Type": "application/json"}
    if backend.api_key:
        headers["Authorization"] = f"Bearer {backend.api_key}"
    resp: web.StreamResponse | None = None
    gate: PriorityGate = app[GATES][backend.name]
    try:
        t_queued = time.monotonic()
        await gate.acquire(client.priority)
    except asyncio.CancelledError:
        metrics.requests.labels(*labels, "client_disconnected").inc()
        raise
    t_admitted = time.monotonic()
    metrics.queue_wait.labels(client.priority, backend.name).observe(t_admitted - t_queued)
    rec["queue_wait_s"] = round(t_admitted - t_queued, 4)
    try:
        t_sent = time.monotonic()
        overhead = (t_queued - t_in) + (t_sent - t_admitted)       # time in the gateway, excluding queueing
        metrics.overhead.observe(overhead)
        rec["overhead_ms"] = round(overhead * 1000, 3)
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
        gate.release()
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
                   completion_tokens=usage.get("completion_tokens"), request=original)
        app[RECORDS].write(rec)
    return resp


async def list_models(request: web.Request) -> web.Response:
    cfg = request.app[CFG]
    return web.json_response({"object": "list", "data": [
        {"id": m.name, "object": "model", "owned_by": "gateway", "backend": m.backend} for m in cfg.models.values()]})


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
    app[GATES] = {n: PriorityGate(b.max_concurrency) for n, b in cfg.backends.items()}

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
