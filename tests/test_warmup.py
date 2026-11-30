import asyncio
import json
import os
import time

from gateway.app import RECORDS, make_app
from gateway.config import parse
from gateway.warmup import WarmupStore
from tests.fake_backend import make_backend
from tests.test_rewrite_routing_queue import HERMES_TAIL, SYSTEM, TOOLS

OTHER_TOOLS = TOOLS + [{"type": "function", "function": {"name": "cronjob", "parameters": {"type": "object", "properties": {}}}}]


def make(tmp_path, url, keep=3):
    return parse({"backends": {"main": {"url": url, "model": "real-model"}}, "models": {"default": "main"},
                  "rewrite": {"hermes": {"volatile_tail": HERMES_TAIL}},
                  "clients": {"hermes": {"key_env": "GW_KW", "rewrite": "hermes"}, "plain": {"key_env": "GW_KP"},
                              "bench": {"key_env": "GW_KB", "rewrite": "hermes", "warmup": False}},
                  "warmup": {"dir": str(tmp_path / "warm"), "keep_per_client": keep},
                  "records": {"dir": str(tmp_path / "rec")}})


def req(system=SYSTEM, tools=TOOLS, user="hi"):
    return {"model": "default", "tools": tools,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}


async def gateway(aiohttp_server, aiohttp_client, tmp_path, monkeypatch, keep=3):
    monkeypatch.setenv("GW_KW", "k-hermes")
    monkeypatch.setenv("GW_KP", "k-plain")
    monkeypatch.setenv("GW_KB", "k-bench")
    backend = await aiohttp_server(make_backend())
    return await aiohttp_client(make_app(make(tmp_path, str(backend.make_url("/v3")), keep), health_interval=0.05))


async def send(gw, body, key="k-hermes"):
    before = len(gw.app[RECORDS].last(10000))
    r = await gw.post("/v1/chat/completions", json=body, headers={"Authorization": f"Bearer {key}"})
    await r.read()
    for _ in range(100):           # the record is written once the warm-up worker is done, just after the response
        recs = gw.app[RECORDS].last(10000)
        if len(recs) > before:
            return recs[-1]
        await asyncio.sleep(0.01)
    raise AssertionError("no record written")


async def test_new_stable_prompt_is_saved_without_memory(aiohttp_server, aiohttp_client, tmp_path, monkeypatch):
    gw = await gateway(aiohttp_server, aiohttp_client, tmp_path, monkeypatch)
    rec = await send(gw, req())
    files = list((tmp_path / "warm").glob("*.json"))
    assert len(files) == 1 and rec["warmup_saved"] == files[0].name and files[0].name.startswith("hermes-")
    saved = json.loads(files[0].read_text())
    assert saved["tools"] == TOOLS and [m["role"] for m in saved["messages"]] == ["system"]
    text = files[0].read_text()
    assert "MEMORY" not in text and "short answers" not in text and "Conversation started" not in text
    assert oct(files[0].stat().st_mode & 0o777) == "0o600"
    assert oct((tmp_path / "warm").stat().st_mode & 0o777) == "0o700"


async def test_memory_or_date_changes_do_not_create_new_files(aiohttp_server, aiohttp_client, tmp_path, monkeypatch):
    gw = await gateway(aiohttp_server, aiohttp_client, tmp_path, monkeypatch)
    await send(gw, req())
    rec = await send(gw, req(SYSTEM.replace("short answers", "long answers").replace("October 05", "October 06"),
                             user="something else"))
    assert rec["warmup_saved"] is None
    assert len(list((tmp_path / "warm").glob("*.json"))) == 1


async def test_changed_stable_prompt_or_tools_create_new_files(aiohttp_server, aiohttp_client, tmp_path, monkeypatch):
    gw = await gateway(aiohttp_server, aiohttp_client, tmp_path, monkeypatch)
    await send(gw, req())
    await send(gw, req(SYSTEM.replace("Be direct.", "Be direct. Use tools.")))     # e.g. a guidance block added
    await send(gw, req(tools=OTHER_TOOLS))                                          # e.g. a toolset added
    assert len(list((tmp_path / "warm").glob("*.json"))) == 3


async def test_only_rewritten_clients_feed_the_warm_set(aiohttp_server, aiohttp_client, tmp_path, monkeypatch):
    gw = await gateway(aiohttp_server, aiohttp_client, tmp_path, monkeypatch)
    rec = await send(gw, req(), key="k-plain")
    assert rec["warmup_saved"] is None and not list((tmp_path / "warm").glob("*.json"))


def test_prune_keeps_the_newest_per_client(tmp_path):
    store = WarmupStore(tmp_path / "warm", keep_per_client=2)
    for i in range(4):
        store.observe("hermes", f"prompt {i}", TOOLS)
        os.utime(next((tmp_path / "warm").glob(f"hermes-{store.fingerprint(f'prompt {i}', TOOLS)}.json")),
                 (time.time() - 100 + i, time.time() - 100 + i))
    store.observe("other", "x", TOOLS)
    names = {p.name for p in (tmp_path / "warm").glob("*.json")}
    assert {f"hermes-{store.fingerprint(f'prompt {i}', TOOLS)}.json" for i in (2, 3)} <= names
    assert len([n for n in names if n.startswith("hermes-")]) == 2 and any(n.startswith("other-") for n in names)


async def test_clients_can_opt_out_of_the_warm_set(aiohttp_server, aiohttp_client, tmp_path, monkeypatch):
    gw = await gateway(aiohttp_server, aiohttp_client, tmp_path, monkeypatch)
    rec = await send(gw, req(), key="k-bench")
    assert rec["rewrite"] is not None                          # still rewritten for caching
    assert rec["warmup_saved"] is None and not list((tmp_path / "warm").glob("*.json"))
