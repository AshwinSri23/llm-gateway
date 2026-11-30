"""Regressions for issues found in the one-day soak (2026-10-05/06)."""
import asyncio
import statistics

import aiohttp

from gateway.app import RECORDS, make_app
from gateway.config import parse
from gateway.stream import StreamObserver
from tests.fake_backend import make_backend
from tests.test_rewrite_routing_queue import HERMES_TAIL, SYSTEM

# ~50 KB of tool schemas, like a real agent's
BIG_TOOLS = [{"type": "function", "function": {"name": f"tool_{i}", "description": "x" * 2400,
              "parameters": {"type": "object", "properties": {"arg": {"type": "string"}}}}} for i in range(20)]


def cfg(tmp_path, url):
    return parse({"backends": {"main": {"url": url, "model": "real-model"}}, "models": {"default": "main"},
                  "rewrite": {"hermes": {"volatile_tail": HERMES_TAIL}},
                  "clients": {"hermes": {"key_env": "GW_KS", "rewrite": "hermes"}},
                  "warmup": {"dir": str(tmp_path / "warm")}, "records": {"dir": str(tmp_path / "rec")}})


def body(user="hi", tools=BIG_TOOLS, stream=True):
    return {"model": "default", "stream": stream, "tools": tools,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]}


async def test_client_hanging_up_mid_stream_is_not_a_backend_failure(aiohttp_server, tmp_path, monkeypatch):
    monkeypatch.setenv("GW_KS", "k")
    backend = await aiohttp_server(make_backend(delay=0.2))
    gw = await aiohttp_server(make_app(cfg(tmp_path, str(backend.make_url("/v3"))), health_interval=0.05))
    async with aiohttp.ClientSession() as s:
        r = await s.post(gw.make_url("/v1/chat/completions"), json=body(), headers={"Authorization": "Bearer k"})
        await r.content.readline()                       # first bytes arrive, then the client goes away
        r.close()
    await asyncio.sleep(1.0)                              # let the gateway notice on its next write
    rec = gw.app[RECORDS].last(1)[0]
    assert rec["outcome"] == "client_disconnected"


def test_observer_marks_end_of_stream():
    obs = StreamObserver(streaming=True)
    obs.feed(b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n')
    assert not obs.done
    obs.feed(b"data: [DONE]\n\n")
    assert obs.done


async def test_think_prefix_does_not_alter_the_recorded_request(aiohttp_server, aiohttp_client, tmp_path, monkeypatch):
    monkeypatch.setenv("GW_KS", "k")
    backend = await aiohttp_server(make_backend())
    gw = await aiohttp_client(make_app(cfg(tmp_path, str(backend.make_url("/v3"))), health_interval=0.05))
    r = await gw.post("/v1/chat/completions", json=body("think: why?", stream=False), headers={"Authorization": "Bearer k"})
    await r.read()
    await asyncio.sleep(0.2)
    assert backend.app["seen"][-1]["messages"][-1]["content"] == "why?"
    assert gw.app[RECORDS].last(1)[0]["request"]["messages"][-1]["content"] == "think: why?"


async def test_overhead_stays_small_with_big_tool_schemas_and_warmup(aiohttp_server, aiohttp_client, tmp_path, monkeypatch):
    monkeypatch.setenv("GW_KS", "k")
    backend = await aiohttp_server(make_backend())
    gw = await aiohttp_client(make_app(cfg(tmp_path, str(backend.make_url("/v3"))), health_interval=0.05))
    for i in range(40):                                   # every 10th request has a new stable prompt -> a file write
        system = SYSTEM.replace("Be direct.", f"Be direct. v{i // 10}")
        b = dict(body(stream=False), messages=[{"role": "system", "content": system}, {"role": "user", "content": "hi"}])
        await (await gw.post("/v1/chat/completions", json=b, headers={"Authorization": "Bearer k"})).read()
    await asyncio.sleep(0.2)                               # last record lands after its warm-up job
    recs = gw.app[RECORDS].last(40)
    over = sorted(r["overhead_ms"] for r in recs)
    assert statistics.median(over) < 2 and over[int(len(over) * 0.95)] < 5
    assert sum(1 for r in recs if r["warmup_saved"]) == 4     # still saved, just off the request path
