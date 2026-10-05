import asyncio

from gateway.app import HEALTH, LIVE, RECORDS, make_app, reload
from gateway.config import parse
from tests.fake_backend import make_backend


def cfg(tmp_path, main_url, fallback_url=None, wait=5.0):
    backends = {"main": {"url": main_url, "model": "real-model"}}
    if fallback_url:
        backends["main"]["fallback"] = "spare"
        backends["spare"] = {"url": fallback_url, "model": "spare-model"}
    return parse({"backends": backends, "models": {"default": "main"},
                  "availability": {"wait_for_backend_s": wait}, "records": {"dir": str(tmp_path / "rec")}})


def chat(stream=True):
    return {"model": "default", "stream": stream, "messages": [{"role": "user", "content": "hi"}]}


async def test_request_waits_out_a_backend_restart(aiohttp_server, aiohttp_client, tmp_path):
    backend = await aiohttp_server(make_backend())
    gw = await aiohttp_client(make_app(cfg(tmp_path, str(backend.make_url("/v3"))), health_interval=0.05))
    await asyncio.sleep(0.1)                                  # health: up
    backend.app["state"]["mode"] = "down"                     # restart begins

    async def come_back():
        await asyncio.sleep(0.4)
        backend.app["state"]["mode"] = "ok"
    asyncio.create_task(come_back())
    r = await gw.post("/v1/chat/completions", json=chat())
    assert r.status == 200 and "[DONE]" in await r.text()
    rec = gw.app[RECORDS].last(1)[0]
    assert rec["outcome"] == "ok" and rec["waited_for_backend_s"] > 0.2
    assert rec["retries"][0]["backend"] == "main"             # the first attempt hit the restarting server


async def test_falls_back_while_main_is_down(aiohttp_server, aiohttp_client, tmp_path):
    spare = await aiohttp_server(make_backend(model="spare-model"))
    gw = await aiohttp_client(make_app(cfg(tmp_path, "http://127.0.0.1:9/v3", str(spare.make_url("/v3"))),
                                       health_interval=0.05))
    await asyncio.sleep(0.2)                                  # health: main down, spare up
    r = await gw.post("/v1/chat/completions", json=chat(stream=False))
    assert r.status == 200
    assert spare.app["seen"][-1]["model"] == "spare-model"
    rec = gw.app[RECORDS].last(1)[0]
    assert rec["fallback_from"] == "main" and rec["backend"] == "spare"
    m = await (await gw.get("/metrics")).text()
    assert 'gw_fallbacks_total{from_backend="main",to_backend="spare"} 1.0' in m


async def test_connection_failure_retries_on_fallback(aiohttp_server, aiohttp_client, tmp_path):
    main = await aiohttp_server(make_backend())
    spare = await aiohttp_server(make_backend(model="spare-model"))
    gw = await aiohttp_client(make_app(cfg(tmp_path, str(main.make_url("/v3")), str(spare.make_url("/v3"))),
                                       health_interval=10))       # no polling: the failure itself must reroute
    await asyncio.sleep(0.05)
    main.app["state"]["mode"] = "down"
    r = await gw.post("/v1/chat/completions", json=chat())
    assert r.status == 200 and "[DONE]" in await r.text()
    rec = gw.app[RECORDS].last(1)[0]
    assert rec["retries"][0]["backend"] == "main" and rec["backend"] == "spare"
    assert gw.app[HEALTH].snapshot()["main"] == "down"


async def test_mid_session_restart_loses_no_requests(aiohttp_server, aiohttp_client, tmp_path):
    """The week-3 exit check in miniature: a session of sequential requests while the backend restarts."""
    backend = await aiohttp_server(make_backend())
    gw = await aiohttp_client(make_app(cfg(tmp_path, str(backend.make_url("/v3"))), health_interval=0.05))

    async def restart():
        await asyncio.sleep(0.15)
        backend.app["state"]["mode"] = "down"
        await asyncio.sleep(0.5)
        backend.app["state"]["mode"] = "ok"
    asyncio.create_task(restart())
    statuses = []
    for _ in range(12):
        r = await gw.post("/v1/chat/completions", json=chat())
        await r.read()
        statuses.append(r.status)
        await asyncio.sleep(0.05)
    assert statuses == [200] * 12


async def test_reload_applies_a_good_config_and_ignores_a_bad_one(aiohttp_server, aiohttp_client, tmp_path):
    backend = await aiohttp_server(make_backend())
    url = str(backend.make_url("/v3"))
    path = tmp_path / "config.yaml"
    path.write_text(f"backends: {{main: {{url: '{url}', model: real-model}}}}\nmodels: {{default: main}}\n"
                    f"records: {{dir: '{tmp_path / 'rec'}'}}\n")
    from gateway.config import load
    gw = await aiohttp_client(make_app(load(path), health_interval=0.05, config_path=str(path)))
    path.write_text(path.read_text().replace("models: {default: main}", "models: {default: main, other: main}"))
    assert reload(gw.app) is True
    ids = [m["id"] for m in (await (await gw.get("/v1/models")).json())["data"]]
    assert ids == ["default", "other"]
    path.write_text("backends: {}\n")                         # invalid
    assert reload(gw.app) is False
    assert "other" in gw.app[LIVE].cfg.models                 # old config kept


async def test_request_waits_while_model_is_still_loading(aiohttp_server, aiohttp_client, tmp_path):
    """Found live: OVMS's port answers before the model loads (empty /models, 404 on chat). Must wait, not fail."""
    backend = await aiohttp_server(make_backend())
    gw = await aiohttp_client(make_app(cfg(tmp_path, str(backend.make_url("/v3"))), health_interval=0.05))
    await asyncio.sleep(0.1)
    backend.app["state"]["mode"] = "loading"

    async def loaded():
        await asyncio.sleep(0.4)
        backend.app["state"]["mode"] = "ok"
    asyncio.create_task(loaded())
    r = await gw.post("/v1/chat/completions", json=chat())
    assert r.status == 200 and "[DONE]" in await r.text()
    rec = gw.app[RECORDS].last(1)[0]
    assert rec["outcome"] == "ok" and rec["retries"][0]["error"] == "HTTP 404"


async def test_loading_backend_is_not_reported_up(aiohttp_server, aiohttp_client, tmp_path):
    backend = await aiohttp_server(make_backend())
    backend.app["state"]["mode"] = "loading"
    gw = await aiohttp_client(make_app(cfg(tmp_path, str(backend.make_url("/v3"))), health_interval=0.05))
    await asyncio.sleep(0.2)
    assert (await (await gw.get("/healthz")).json())["backends"]["main"] == "down"
