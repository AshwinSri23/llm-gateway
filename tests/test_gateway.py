import json
import statistics

import pytest

from gateway.app import HEALTH, RECORDS, make_app
from gateway.config import ConfigError, parse
from tests.fake_backend import make_backend


@pytest.fixture
async def backend(aiohttp_server):
    return await aiohttp_server(make_backend(delay=0.01))


def config(tmp_path, backend_url, **extra):
    raw = {"listen": "127.0.0.1:0",
           "backends": {"main": {"url": backend_url, "model": "real-model"}},
           "models": {"default": "main"},
           "clients": {"discord": {"key_env": "GW_TEST_KEY"}},
           "records": {"dir": str(tmp_path / "records")}}
    raw.update(extra)
    return parse(raw)


@pytest.fixture
async def gw(aiohttp_client, backend, tmp_path, monkeypatch):
    monkeypatch.setenv("GW_TEST_KEY", "secret-discord")
    return await aiohttp_client(make_app(config(tmp_path, str(backend.make_url("/v3"))), health_interval=0.05))


def chat_body(stream=True, model="default"):
    return {"model": model, "stream": stream, "messages": [{"role": "user", "content": "hello"}]}


async def test_stream_passes_through_and_is_recorded(gw, backend):
    r = await gw.post("/v1/chat/completions", json=chat_body(), headers={"Authorization": "Bearer secret-discord"})
    assert r.status == 200 and r.headers["Content-Type"].startswith("text/event-stream")
    text = await r.text()
    assert '"hi"' in text and text.rstrip().endswith("data: [DONE]")
    sent = backend.app["seen"][-1]
    assert sent["model"] == "real-model" and sent["stream_options"]["include_usage"] is True
    rec = gw.app[RECORDS].last(1)[0]
    assert rec["client"] == "discord" and rec["outcome"] == "ok" and rec["backend"] == "main"
    assert rec["prompt_tokens"] == 120 and rec["cached_tokens"] == 100 and rec["ttft_s"] > 0


async def test_non_stream_body_is_identical(gw):
    r = await gw.post("/v1/chat/completions", json=chat_body(stream=False))
    d = await r.json()
    assert d["choices"][0]["message"]["content"] == "hi there"
    rec = gw.app[RECORDS].last(1)[0]
    assert rec["client"] == "anonymous" and rec["completion_tokens"] == 3


async def test_backend_model_name_is_accepted_and_unknown_is_404(gw):
    assert (await gw.post("/v1/chat/completions", json=chat_body(model="real-model"))).status == 200
    r = await gw.post("/v1/chat/completions", json=chat_body(model="nope"))
    assert r.status == 404 and (await r.json())["error"]["type"] == "model_not_found"


async def test_bad_json_is_400(gw):
    r = await gw.post("/v1/chat/completions", data=b"{not json", headers={"Content-Type": "application/json"})
    assert r.status == 400


async def test_backend_error_status_passes_through(gw, backend):
    backend.app["state"]["mode"] = "error500"
    r = await gw.post("/v1/chat/completions", json=chat_body())
    assert r.status == 500
    assert gw.app[RECORDS].last(1)[0]["outcome"] == "backend_500"


async def test_mid_stream_drop_is_recorded(gw, backend):
    backend.app["state"]["mode"] = "drop_mid_stream"
    r = await gw.post("/v1/chat/completions", json=chat_body())
    try:
        await r.read()
    except Exception:  # noqa: BLE001 - the client may see a truncated response
        pass
    assert gw.app[RECORDS].last(1)[0]["outcome"] == "backend_dropped"


async def test_backend_that_stays_down_is_503_after_waiting(aiohttp_client, tmp_path):
    cfg = config(tmp_path, "http://127.0.0.1:9/v3", availability={"wait_for_backend_s": 0.3})
    gw = await aiohttp_client(make_app(cfg, health_interval=0.05))
    r = await gw.post("/v1/chat/completions", json=chat_body())
    assert r.status == 503 and (await r.json())["error"]["type"] == "backend_unavailable"
    rec = gw.app[RECORDS].last(1)[0]
    assert rec["outcome"] == "backend_down" and rec["waited_for_backend_s"] >= 0.25


async def test_metrics_models_and_health(gw):
    r = await gw.post("/v1/chat/completions", json=chat_body(), headers={"Authorization": "Bearer secret-discord"})
    await r.read()                               # metrics are updated when the stream ends
    m = await (await gw.get("/metrics")).text()
    assert 'gw_requests_total{backend="main",client="discord",model="default",outcome="ok"} 1.0' in m
    assert 'gw_cached_tokens_total{backend="main",client="discord",model="default"} 100.0' in m
    models = await (await gw.get("/v1/models")).json()
    assert [x["id"] for x in models["data"]] == ["default"]
    h = await (await gw.get("/healthz")).json()
    assert h["backends"]["main"] == "up"


async def test_admin_requests_lists_recent(gw):
    for _ in range(3):
        await gw.post("/v1/chat/completions", json=chat_body(stream=False))
    rows = await (await gw.get("/admin/requests?last=2")).json()
    assert len(rows) == 2 and all(r["outcome"] == "ok" for r in rows)


async def test_gateway_overhead_is_small(gw):
    for _ in range(50):
        await gw.post("/v1/chat/completions", json=chat_body(stream=False))
    overhead = [r["overhead_ms"] for r in gw.app[RECORDS].last(50)]
    assert statistics.median(overhead) < 5


def test_health_state_does_not_flap(tmp_path):
    cfg = config(tmp_path, "http://127.0.0.1:9/v3")
    from gateway.health import Health
    from gateway.metrics import Metrics
    h = Health(cfg.backends, Metrics())
    h.observe("main", True)
    assert h.snapshot()["main"] == "up"
    h.observe("main", False)
    assert h.is_up("main")                       # one failure is not enough
    h.observe("main", False)
    assert not h.is_up("main")
    h.observe("main", True); h.observe("main", True)
    assert not h.is_up("main")                   # needs three good polls to come back
    h.observe("main", True)
    assert h.is_up("main")


@pytest.mark.parametrize("bad", [
    {"backends": {}},
    {"backends": {"main": {"url": "http://x"}}},                                      # missing model
    {"backends": {"main": {"url": "http://x", "model": "m"}}, "models": {"default": "other"}},
    {"backends": {"main": {"url": "http://x", "model": "m"}}, "clients": {"c": {"priority": "urgent"}}},
])
def test_invalid_configs_are_rejected(bad):
    with pytest.raises(ConfigError):
        parse(bad)
