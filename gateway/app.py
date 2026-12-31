"""The gateway's HTTP server: an OpenAI-compatible front. Each chat request is identified, rewritten into a
cache-friendly layout, routed to a backend, admitted interactive-first, then streamed back unchanged and recorded."""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import signal
import time
import uuid
from typing import Any

import aiohttp
from aiohttp import web
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from . import rewrite
from .config import Config, ConfigError, Model, load
from .health import Health
from .metrics import Metrics
from .queue import PriorityGate, QueueFull
from .records import Records
from .stream import StreamObserver
from .warmup import WarmupStore


class Live:
    """The current configuration. A holder, so a reload can swap it while the app is running."""

    def __init__(self, cfg: Config, path: str | None) -> None:
        self.cfg, self.path = cfg, path


# One typed key per piece of app state (not built in a loop: that would widen every key to `object` for the type checker).
LIVE = web.AppKey("live", Live)
METRICS = web.AppKey("metrics", Metrics)
RECORDS = web.AppKey("records", Records)
HEALTH = web.AppKey("health", Health)
SESSION = web.AppKey("session", aiohttp.ClientSession)
GATES = web.AppKey("gates", dict[str, PriorityGate])
WARMUP = web.AppKey("warmup", WarmupStore)       # absent when warm-up is not configured
log = logging.getLogger("gateway")
NOT_READY = (404, 503)   # from a backend whose model name the gateway configured, these mean "still loading"
HOP_HEADERS = {"content-length", "transfer-encoding", "connection", "content-encoding"}


def error(status: int, message: str, kind: str) -> web.Response:
    return web.json_response({"error": {"message": message, "type": kind}}, status=status)


def bearer(request: web.Request) -> str | None:
    auth = request.headers.get("Authorization", "")
    if not auth.lower().startswith("bearer "):
        return None
    return auth[7:].strip() or None


def wants_thinking(request: web.Request, body: dict, prefixes: tuple[str, ...]) -> bool:
    """Thinking is asked for by header, by a configured prefix on the last user message (e.g. "think:", matched
    case-insensitively and stripped), or explicitly in chat_template_kwargs."""
    if request.headers.get("X-Gateway-Think", "").lower() in ("1", "true", "yes"):
        return True
    if (body.get("chat_template_kwargs") or {}).get("enable_thinking") is True:
        return True
    for m in reversed(body.get("messages") or []):
        if isinstance(m, dict) and m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, str):
                text = c.lstrip()
                for p in prefixes:
                    if text[:len(p)].lower() == p.lower():
                        i = body["messages"].index(m)
                        body["messages"] = list(body["messages"])
                        body["messages"][i] = dict(m, content=text[len(p):].lstrip())   # copy; the original stays intact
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


async def end_cut_off(request: web.Request, resp: web.StreamResponse, kind: str, message: str) -> None:
    """The backend failed after part of the answer was sent, so the status can't change. Make sure the client notices:
    a stream gets an error event (OpenAI SDKs raise on it); any other body has its connection closed before the end."""
    if resp.headers.get("Content-Type", "").startswith("text/event-stream"):
        with contextlib.suppress(ConnectionResetError):          # the client may be gone too
            await resp.write(b"\n\ndata: " + json.dumps({"error": {"message": message, "type": kind}}).encode() + b"\n\n")
    elif request.transport is not None:
        request.transport.close()


async def chat_completions(request: web.Request) -> web.StreamResponse:
    t_in = time.monotonic()
    app = request.app
    cfg, metrics = app[LIVE].cfg, app[METRICS]
    try:
        body = json.loads(await request.read())
        if not isinstance(body, dict):
            raise ValueError("body must be a JSON object")
    except ValueError as e:
        return error(400, f"invalid JSON body: {e}", "invalid_request_error")

    original = dict(body, messages=list(body.get("messages") or []))   # what the client sent (shallow: never mutated)
    client = cfg.client(bearer(request))
    think = wants_thinking(request, body, cfg.think_prefixes)
    logical, route_idx = route(cfg, client.name, body.get("model"), bool(body.get("tools")), think)
    if logical is None:
        return error(404, f"model {body.get('model')!r} not found; available: {sorted(cfg.models)}", "model_not_found")
    model = cfg.models[logical]
    backend = cfg.backends[model.backend]
    streaming = bool(body.get("stream"))
    upstream_body = dict(body, model=backend.model)
    apply_model_options(upstream_body, model)
    rewritten = rewrite.apply(upstream_body, cfg.rewrites[client.rewrite]) if client.rewrite else None
    warm_job = None
    if rewritten and (warmup := app.get(WARMUP)) is not None and client.warmup:
        # hashing ~50 KB of tool schemas and maybe writing a file: done in a worker thread, off the request path
        warm_job = asyncio.get_running_loop().run_in_executor(
            None, warmup.observe, client.name, upstream_body["messages"][0]["content"], upstream_body["tools"])
    if streaming:   # ask for the usage chunk so cache hits can be counted (standard OpenAI field; clients ignore it)
        upstream_body["stream_options"] = dict(body.get("stream_options") or {}, include_usage=True)

    rec: dict[str, Any] = {"id": uuid.uuid4().hex[:12], "ts": time.time(), "client": client.name, "priority": client.priority,
           "requested_model": original.get("model"), "model": logical, "route": route_idx, "think": think,
           "backend": backend.name, "stream": streaming, "tools": len(body.get("tools") or []),
           "messages": len(body.get("messages") or []), "rewrite": rewritten, "warmup_saved": None}
    obs = StreamObserver(streaming)
    outcome, status = "ok", None
    resp: web.StreamResponse | None = None
    t_ready = time.monotonic()
    rec.update(queue_wait_s=0.0, overhead_ms=None)
    try:
        for attempt in range(2):               # one retry, only if nothing has reached the client yet
            target, info = await pick_backend(app, backend)
            rec.update(info)
            if target is None:
                outcome, status = "backend_down", 503
                resp = error(503, f"backend {backend.name!r} is down and did not come back within "
                                  f"{cfg.wait_for_backend_s:.0f} s", "backend_unavailable")
                break
            upstream_body["model"] = target.model
            rec["backend"] = target.name
            headers = {"Content-Type": "application/json"}
            if target.api_key:
                headers["Authorization"] = f"Bearer {target.api_key}"
            gate: PriorityGate = app[GATES][target.name]
            t_queued = time.monotonic()
            async with gate.slot(client.priority):
                t_admitted = time.monotonic()
                metrics.queue_wait.labels(client.priority, target.name).observe(t_admitted - t_queued)
                rec["queue_wait_s"] = round(rec["queue_wait_s"] + t_admitted - t_queued, 4)
                try:
                    overhead = (t_ready - t_in) + (time.monotonic() - t_admitted)   # time in the gateway itself
                    metrics.overhead.observe(overhead)
                    rec["overhead_ms"] = round(overhead * 1000, 3)
                    # sock_read limits silence, not total time, so long answers are fine but a hung backend is not
                    timeout = aiohttp.ClientTimeout(total=None, sock_connect=5, sock_read=target.read_timeout_s)
                    async with app[SESSION].post(f"{target.url}/chat/completions", data=json.dumps(upstream_body),
                                                 headers=headers, timeout=timeout) as up:
                        status = up.status
                        if up.status in NOT_READY and attempt == 0:
                            # the server is up but its model is not loaded yet (restart, model swap): wait and retry
                            await up.read()
                            app[HEALTH].mark_failed(target.name)
                            rec.setdefault("retries", []).append({"backend": target.name, "error": f"HTTP {up.status}"})
                            continue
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
                        except ConnectionResetError:
                            # the client hung up (aiohttp's ClientConnectionResetError is also a ClientConnectionError,
                            # so this must be caught before the backend-failure handler below). After the end of the
                            # stream it is a normal early close; before it, the client abandoned the answer.
                            outcome = "ok" if obs.done else "client_disconnected"
                    break
                except aiohttp.SocketTimeoutError:
                    # hung, not down: do not retry, which would hold a slot for a second full timeout
                    outcome = "backend_timeout"
                    if resp is None or not resp.prepared:
                        status = 504
                        resp = error(504, f"backend {target.name!r} sent nothing for {target.read_timeout_s:.0f} s",
                                     "backend_timeout")
                    else:
                        await end_cut_off(request, resp, outcome, f"backend {target.name!r} stopped mid-answer: silent for "
                                                                  f"{target.read_timeout_s:.0f} s")
                    break
                except (TimeoutError, aiohttp.ClientConnectionError, aiohttp.ClientPayloadError) as e:
                    if resp is not None and resp.prepared:
                        outcome = "backend_dropped"          # mid-stream: the client already has part of an answer
                        await end_cut_off(request, resp, outcome, f"backend {target.name!r} dropped the connection mid-answer")
                        break
                    resp = None
                    app[HEALTH].mark_failed(target.name)
                    rec.setdefault("retries", []).append({"backend": target.name, "error": e.__class__.__name__})
                    if attempt == 1:
                        outcome, status = "backend_unreachable", 502
                        resp = error(502, f"backend {target.name!r} unreachable: {e.__class__.__name__}",
                                     "backend_unreachable")
    except QueueFull:
        outcome, status = "queue_full", 429
        resp = error(429, f"too many requests waiting for backend {target.name!r}", "queue_full")
        resp.headers["Retry-After"] = "5"
    except (ConnectionResetError, asyncio.CancelledError):
        outcome = "ok" if obs.done else "client_disconnected"     # hanging up after the last chunk is a normal close
        raise
    finally:
        obs.finish()
        if outcome == "ok" and obs.empty:
            outcome = "empty_answer"       # passed through unchanged, but not logged as a success
            log.warning("empty answer from %s for client %s: %s tokens generated, no text or tool call reached the client",
                        rec["backend"], client.name, obs.usage["completion_tokens"])
        labels = (client.name, logical, rec["backend"])     # the backend that answered, which may be the fallback
        t_end = time.monotonic()
        if warm_job is not None:
            try:
                rec["warmup_saved"] = await asyncio.shield(warm_job)
            except (OSError, asyncio.CancelledError) as e:   # never fail a request over the warm-up set
                log.warning("could not save warm-up prefix: %r", e)
        usage = obs.usage
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        if obs.first_token_at:
            metrics.ttft.labels(*labels).observe(obs.first_token_at - t_in)
        metrics.duration.labels(*labels).observe(t_end - t_in)
        metrics.requests.labels(*labels, outcome).inc()
        if rec.get("fallback_from"):
            metrics.fallbacks.labels(rec["fallback_from"], rec["backend"]).inc()
        for counter, value in ((metrics.prompt_tokens, usage.get("prompt_tokens")), (metrics.cached_tokens, cached),
                               (metrics.completion_tokens, usage.get("completion_tokens"))):
            if value:
                counter.labels(*labels).inc(value)
        rec.update(outcome=outcome, status=status, total_s=round(t_end - t_in, 4),
                   ttft_s=round(obs.first_token_at - t_in, 4) if obs.first_token_at else None,
                   prompt_tokens=usage.get("prompt_tokens"), cached_tokens=cached,
                   completion_tokens=usage.get("completion_tokens"), request=original)
        app[RECORDS].write(rec)
    assert resp is not None, "every path through the retry loop sets a response (the last attempt always does)"
    return resp


async def pick_backend(app: web.Application, backend) -> tuple:
    """The backend to send to now: itself if up, else its fallback if that is up, else wait for it to come back
    (a restart or model swap) for up to wait_for_backend_s. Returns (backend or None, info for the record)."""
    cfg, health = app[LIVE].cfg, app[HEALTH]
    if health.is_up(backend.name):
        return backend, {}
    fb = cfg.backends.get(backend.fallback) if backend.fallback else None
    if fb is not None and health.is_up(fb.name):
        return fb, {"fallback_from": backend.name}
    t0 = time.monotonic()
    ok = await health.wait_up(backend.name, cfg.wait_for_backend_s)
    return (backend if ok else None), {"waited_for_backend_s": round(time.monotonic() - t0, 3)}


async def list_models(request: web.Request) -> web.Response:
    cfg = request.app[LIVE].cfg
    return web.json_response({"object": "list", "data": [
        {"id": m.name, "object": "model", "owned_by": "gateway", "backend": m.backend} for m in cfg.models.values()]})


async def healthz(request: web.Request) -> web.Response:
    return web.json_response({"gateway": "ok", "backends": request.app[HEALTH].snapshot()})


async def metrics_endpoint(request: web.Request) -> web.Response:
    m = request.app[METRICS]
    for name, gate in request.app[GATES].items():
        m.in_flight.labels(name).set(gate.in_flight)
        m.queue_depth.labels(name).set(gate.waiting)
    return web.Response(body=generate_latest(request.app[METRICS].registry), headers={"Content-Type": CONTENT_TYPE_LATEST})


async def recent_requests(request: web.Request) -> web.Response:
    if request.remote not in ("127.0.0.1", "::1"):
        return error(403, "admin endpoints are localhost only", "forbidden")
    try:
        n = max(1, min(int(request.query.get("last", "20")), 1000))
    except ValueError:
        return error(400, "last must be an integer", "invalid_request_error")
    return web.json_response(request.app[RECORDS].last(n))


def reload(app: web.Application) -> bool:
    """Re-read the config file. A bad file is logged and ignored; the running config stays. Requests in flight keep
    the config they started with. New backends get a queue and health state; removed ones stop being polled."""
    live = app[LIVE]
    if not live.path:
        return False
    try:
        new = load(live.path)
    except (OSError, ConfigError) as e:
        log.error("config reload failed, keeping the current config: %s", e)
        return False
    gates = app[GATES]
    for name, b in new.backends.items():
        if name in gates:
            gates[name].slots, gates[name].max_queue = b.max_concurrency, b.max_queue   # waiters carry over
        else:
            gates[name] = PriorityGate(b.max_concurrency, b.max_queue)
    app[HEALTH].set_backends(new.backends)
    live.cfg = new
    log.info("config reloaded from %s", live.path)
    return True


def make_app(cfg: Config, health_interval: float = 2.0, config_path: str | None = None) -> web.Application:
    app = web.Application(client_max_size=64 * 1024 * 1024)       # agent prompts with tool schemas are large
    app[LIVE] = Live(cfg, config_path)
    app[METRICS] = Metrics()
    app[RECORDS] = Records(cfg.records_dir, cfg.records_keep_days)
    app[HEALTH] = Health(cfg.backends, app[METRICS], interval=health_interval)
    app[GATES] = {n: PriorityGate(b.max_concurrency, b.max_queue) for n, b in cfg.backends.items()}
    if cfg.warmup_dir:
        app[WARMUP] = WarmupStore(cfg.warmup_dir, cfg.warmup_keep_per_client)

    async def lifecycle(app: web.Application):
        # no total timeout: long generations are normal; connect timeout catches a dead backend quickly
        app[SESSION] = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_connect=5),
                                             auto_decompress=False)
        poller = asyncio.create_task(app[HEALTH].run(app[SESSION]))
        if config_path:
            with contextlib.suppress(NotImplementedError, RuntimeError):     # no signals on some platforms / threads
                asyncio.get_running_loop().add_signal_handler(signal.SIGHUP, reload, app)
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
