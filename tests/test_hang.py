"""A backend that accepts a request and never answers must not block everyone behind it."""
import asyncio
import json

import aiohttp
import pytest
from aiohttp import web

from gateway.app import GATES, RECORDS, make_app
from gateway.config import parse
from tests.fake_backend import make_backend

BODY = {"model": "default", "stream": True, "messages": [{"role": "user", "content": "hello"}]}


async def start(aiohttp_server, aiohttp_client, tmp_path, **backend_options):
    backend = await aiohttp_server(make_backend())
    cfg = parse({"backends": {"main": {"url": str(backend.make_url("/v3")), "model": "real-model", **backend_options}},
                 "models": {"default": "main"}, "records": {"dir": str(tmp_path / "records")}})
    return backend, await aiohttp_client(make_app(cfg, health_interval=0.05))


async def one_backend(aiohttp_server, tmp_path, chat, **backend_options):
    """Config for a backend whose chat handler the test supplies."""
    async def models(request):
        return web.json_response({"object": "list", "data": [{"id": "real-model"}]})

    app = web.Application()
    app.router.add_get("/v3/models", models)
    app.router.add_post("/v3/chat/completions", chat)
    server = await aiohttp_server(app)
    return parse({"backends": {"main": {"url": str(server.make_url("/v3")), "model": "real-model", **backend_options}},
                  "models": {"default": "main"}, "records": {"dir": str(tmp_path / "records")}})


async def test_hung_request_times_out_and_frees_the_slot(aiohttp_server, aiohttp_client, tmp_path):
    backend, gw = await start(aiohttp_server, aiohttp_client, tmp_path, read_timeout_s=0.3)
    backend.app["state"]["mode"] = "hang"
    r = await asyncio.wait_for(gw.post("/v1/chat/completions", json=BODY), 3)
    assert r.status == 504
    assert gw.app[RECORDS].last(1)[0]["outcome"] == "backend_timeout"

    backend.app["state"]["mode"] = "ok"
    r = await asyncio.wait_for(gw.post("/v1/chat/completions", json=BODY), 3)
    assert r.status == 200


async def test_full_queue_is_rejected_quickly(aiohttp_server, aiohttp_client, tmp_path):
    backend, gw = await start(aiohttp_server, aiohttp_client, tmp_path, read_timeout_s=1, max_queue=1)
    backend.app["state"]["mode"] = "hang"
    first = asyncio.create_task(gw.post("/v1/chat/completions", json=BODY))     # takes the only slot
    await asyncio.sleep(0.1)
    second = asyncio.create_task(gw.post("/v1/chat/completions", json=BODY))    # waits in the queue
    await asyncio.sleep(0.1)
    r = await asyncio.wait_for(gw.post("/v1/chat/completions", json=BODY), 0.5)  # no room left
    assert r.status == 429 and "Retry-After" in r.headers

    text = await (await gw.get("/metrics")).text()
    assert 'gw_in_flight{backend="main"} 1.0' in text and 'gw_queue_depth{backend="main"} 1.0' in text
    await asyncio.gather(first, second)


async def test_silence_mid_stream_ends_the_request_and_frees_the_slot(aiohttp_server, aiohttp_client, tmp_path):
    release = asyncio.Event()

    async def chat(request):
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        await resp.write(b'data: {"choices":[{"index":0,"delta":{"content":"hi"}}]}\n\n')
        await release.wait()
        return resp

    gw = await aiohttp_client(make_app(await one_backend(aiohttp_server, tmp_path, chat, read_timeout_s=0.3),
                                       health_interval=0.05))
    r = await gw.post("/v1/chat/completions", json=BODY)
    text = await asyncio.wait_for(r.text(), 3)
    release.set()
    assert "hi" in text and "[DONE]" not in text
    last = json.loads(text.strip().split("data: ")[-1])           # the client is told, so it can't mistake this for a full answer
    assert last["error"]["type"] == "backend_timeout"
    assert gw.app[RECORDS].last(1)[0]["outcome"] == "backend_timeout"
    assert gw.app[GATES]["main"].in_flight == 0


async def test_client_hanging_up_frees_the_slot_of_a_hung_request(aiohttp_server, tmp_path):
    """The read timeout is 300 s here, so only the hang-up can free the slot."""
    backend = await aiohttp_server(make_backend())
    backend.app["state"]["mode"] = "hang"
    cfg = parse({"backends": {"main": {"url": str(backend.make_url("/v3")), "model": "real-model"}},
                 "models": {"default": "main"}, "records": {"dir": str(tmp_path / "records")}})
    gw = await aiohttp_server(make_app(cfg, health_interval=0.05))      # test servers cancel on hang-up, like __main__
    async with aiohttp.ClientSession() as s:
        task = asyncio.create_task(s.post(gw.make_url("/v1/chat/completions"), json=BODY))
        await asyncio.sleep(0.3)
        assert gw.app[GATES]["main"].in_flight == 1
        task.cancel()
        await asyncio.sleep(0.3)
    assert gw.app[GATES]["main"].in_flight == 0
    assert gw.app[RECORDS].last(1)[0]["outcome"] == "client_disconnected"


async def test_client_closing_right_after_done_is_ok(aiohttp_server, tmp_path):
    """Clients often close at [DONE], before the backend ends the response. That answer was complete."""
    release = asyncio.Event()

    async def chat(request):
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        await resp.write(b"data: [DONE]\n\n")
        await release.wait()
        return resp

    cfg = await one_backend(aiohttp_server, tmp_path, chat)
    gw = await aiohttp_server(make_app(cfg, health_interval=0.05))
    async with aiohttp.ClientSession() as s:
        r = await s.post(gw.make_url("/v1/chat/completions"), json=BODY)
        await r.content.readline()
        r.close()
        await asyncio.sleep(0.3)
    release.set()
    assert gw.app[RECORDS].last(1)[0]["outcome"] == "ok"


async def test_backend_dropping_mid_stream_tells_the_client(aiohttp_server, aiohttp_client, tmp_path):
    backend, gw = await start(aiohttp_server, aiohttp_client, tmp_path)
    backend.app["state"]["mode"] = "drop_mid_stream"
    text = await (await gw.post("/v1/chat/completions", json=BODY)).text()
    assert json.loads(text.strip().split("data: ")[-1])["error"]["type"] == "backend_dropped"
    assert gw.app[RECORDS].last(1)[0]["outcome"] == "backend_dropped"


async def test_a_cut_off_json_answer_fails_instead_of_ending_normally(aiohttp_server, aiohttp_client, tmp_path):
    release = asyncio.Event()

    async def chat(request):
        resp = web.StreamResponse(headers={"Content-Type": "application/json"})
        await resp.prepare(request)
        await resp.write(b'{"choices": [')
        await release.wait()
        return resp

    gw = await aiohttp_client(make_app(await one_backend(aiohttp_server, tmp_path, chat, read_timeout_s=0.3),
                                       health_interval=0.05))
    r = await gw.post("/v1/chat/completions", json=dict(BODY, stream=False))
    with pytest.raises(aiohttp.ClientError):
        await asyncio.wait_for(r.read(), 3)
    release.set()
    assert gw.app[RECORDS].last(1)[0]["outcome"] == "backend_timeout"
