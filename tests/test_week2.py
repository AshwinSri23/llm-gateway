import asyncio

import pytest

from gateway import rewrite
from gateway.app import RECORDS, make_app
from gateway.config import parse
from gateway.queue import PriorityGate
from tests.fake_backend import make_backend

SEP = "═" * 46
HERMES_TAIL = [rf"^{SEP}\n(?:MEMORY|USER PROFILE) \(", r"^Conversation started: "]
SYSTEM = ("You are Hermes Agent. Be direct.\n\nSkills index...\n\n"
          f"{SEP}\nMEMORY (your personal notes) [10% — 100/2,200 chars]\n{SEP}\nUser likes short answers.\n\n"
          "Conversation started: Monday, October 05, 2026\nModel: default")
TOOLS = [{"type": "function", "function": {"name": "terminal", "parameters": {"type": "object", "properties": {}}}}]


def cfg(tmp_path, url, **extra):
    raw = {"backends": {"main": {"url": url, "model": "real-model", "max_concurrency": 1},
                        "small": {"url": url, "model": "small-model"}},
           "models": {"default": {"backend": "main", "thinking": False}, "think": {"backend": "main", "thinking": True},
                      "small": "small"},
           "rewrite": {"hermes": {"volatile_tail": HERMES_TAIL}},
           "clients": {"discord": {"key_env": "GW_K1", "rewrite": "hermes"},
                       "aux": {"key_env": "GW_K2", "priority": "background"}},
           "routes": [{"match": {"client": "aux"}, "model": "small"},
                      {"match": {"think": True}, "model": "think"}],
           "records": {"dir": str(tmp_path / "rec")}}
    raw.update(extra)
    return parse(raw)


# --- rewrite -------------------------------------------------------------------------------------------------------

def test_split_moves_memory_and_date_after_tools(tmp_path):
    profile = cfg(tmp_path, "http://x/v3").rewrites["hermes"]
    body = {"tools": TOOLS, "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "hi"}]}
    info = rewrite.apply(body, profile)
    m = body["messages"]
    assert [x["role"] for x in m] == ["system", "system", "user"]
    assert m[0]["content"] == "You are Hermes Agent. Be direct.\n\nSkills index..."
    assert m[1]["content"].startswith(SEP + "\nMEMORY") and m[1]["content"].endswith("Model: default")
    assert info["moved_chars"] == len(m[1]["content"])
    assert m[0]["content"] + "\n\n" + m[1]["content"] == SYSTEM          # nothing lost, nothing added


def test_stable_part_is_identical_when_memory_or_date_change(tmp_path):
    profile = cfg(tmp_path, "http://x/v3").rewrites["hermes"]
    changed = SYSTEM.replace("short answers", "long answers").replace("October 05", "October 06")
    a, b = (rewrite.split_volatile(s, profile)[0] for s in (SYSTEM, changed))
    assert a == b


@pytest.mark.parametrize("body", [
    {"messages": [{"role": "system", "content": SYSTEM}]},                                    # no tools
    {"tools": TOOLS, "messages": [{"role": "system", "content": "No markers here."}]},        # nothing volatile
    {"tools": TOOLS, "messages": [{"role": "user", "content": "hi"}]},                        # no system message
    {"tools": TOOLS, "messages": [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]}]},  # not a string
])
def test_rewrite_leaves_other_shapes_unchanged(tmp_path, body):
    import copy
    before = copy.deepcopy(body)
    assert rewrite.apply(body, cfg(tmp_path, "http://x/v3").rewrites["hermes"]) is None
    assert body == before


# --- routing and thinking -----------------------------------------------------------------------------------------

@pytest.fixture
async def setup(aiohttp_server, aiohttp_client, tmp_path, monkeypatch):
    monkeypatch.setenv("GW_K1", "k-discord")
    monkeypatch.setenv("GW_K2", "k-aux")
    backend = await aiohttp_server(make_backend(delay=0.05, also=("small-model",)))   # serves both backends' models
    gw = await aiohttp_client(make_app(cfg(tmp_path, str(backend.make_url("/v3"))), health_interval=0.05))
    return gw, backend


def body(content="hello", tools=False, stream=False):
    b = {"model": "default", "stream": stream,
         "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]}
    if tools:
        b["tools"] = TOOLS
    return b


async def test_discord_request_is_rewritten_upstream_but_recorded_as_sent(setup):
    gw, backend = setup
    r = await gw.post("/v1/chat/completions", json=body(tools=True), headers={"Authorization": "Bearer k-discord"})
    await r.read()
    sent = backend.app["seen"][-1]
    assert [m["role"] for m in sent["messages"]] == ["system", "system", "user"]
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}
    rec = gw.app[RECORDS].last(1)[0]
    assert rec["rewrite"]["profile"] == "hermes"
    assert rec["request"]["messages"][0]["content"] == SYSTEM             # the original, for replay


async def test_think_prefix_routes_to_thinking_and_is_stripped(setup):
    gw, backend = setup
    r = await gw.post("/v1/chat/completions", json=body("/think why is the sky blue?"),
                      headers={"Authorization": "Bearer k-discord"})
    await r.read()
    sent = backend.app["seen"][-1]
    assert sent["chat_template_kwargs"] == {"enable_thinking": True}
    assert sent["messages"][-1]["content"] == "why is the sky blue?"
    assert gw.app[RECORDS].last(1)[0]["model"] == "think"


async def test_think_header_routes_to_thinking(setup):
    gw, backend = setup
    r = await gw.post("/v1/chat/completions", json=body(), headers={"X-Gateway-Think": "1"})
    await r.read()
    assert backend.app["seen"][-1]["chat_template_kwargs"]["enable_thinking"] is True


async def test_aux_client_goes_to_small_model(setup):
    gw, backend = setup
    r = await gw.post("/v1/chat/completions", json=body(), headers={"Authorization": "Bearer k-aux"})
    await r.read()
    assert backend.app["seen"][-1]["model"] == "small-model"
    rec = gw.app[RECORDS].last(1)[0]
    assert rec["model"] == "small" and rec["route"] == 0 and rec["priority"] == "background"


# --- priority queue -----------------------------------------------------------------------------------------------

async def test_gate_serves_interactive_before_background():
    gate = PriorityGate(1)
    order = []
    await gate.acquire("interactive")                   # slot busy

    async def waiter(name, prio):
        async with gate.slot(prio):
            order.append(name)
    tasks = [asyncio.create_task(waiter("bg1", "background")), asyncio.create_task(waiter("bg2", "background"))]
    await asyncio.sleep(0)
    tasks.append(asyncio.create_task(waiter("int1", "interactive")))
    await asyncio.sleep(0)
    gate.release()
    await asyncio.gather(*tasks)
    assert order == ["int1", "bg1", "bg2"]
    assert gate.in_flight == 0


async def test_cancelled_waiter_does_not_leak_a_slot():
    gate = PriorityGate(1)
    await gate.acquire("interactive")
    t = asyncio.create_task(gate.acquire("background"))
    await asyncio.sleep(0)
    t.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t
    gate.release()
    assert gate.in_flight == 0
    await asyncio.wait_for(gate.acquire("background"), 0.1)   # slot is free again


async def test_background_waits_while_interactive_streams(setup):
    gw, _ = setup
    interactive = asyncio.create_task(gw.post("/v1/chat/completions", json=body(stream=True),
                                              headers={"Authorization": "Bearer k-discord"}))
    await asyncio.sleep(0.02)
    # aux goes to the "small" backend, which has its own gate: it must NOT wait
    r = await gw.post("/v1/chat/completions", json=body(), headers={"Authorization": "Bearer k-aux"})
    await r.read()
    assert r.status == 200
    await (await interactive).read()
    recs = {r["client"]: r for r in gw.app[RECORDS].last(2)}
    assert recs["aux"]["queue_wait_s"] < 0.05


async def test_background_queues_behind_interactive_on_same_backend(aiohttp_server, aiohttp_client, tmp_path, monkeypatch):
    monkeypatch.setenv("GW_K1", "k-discord")
    monkeypatch.setenv("GW_K2", "k-aux")
    backend = await aiohttp_server(make_backend(delay=0.05))           # each stream takes ~0.15 s
    gw = await aiohttp_client(make_app(cfg(tmp_path, str(backend.make_url("/v3")), routes=[]), health_interval=0.05))
    first = asyncio.create_task(gw.post("/v1/chat/completions", json=body(stream=True),
                                        headers={"Authorization": "Bearer k-discord"}))
    await asyncio.sleep(0.02)
    bg = asyncio.create_task(gw.post("/v1/chat/completions", json=body(stream=True), headers={"Authorization": "Bearer k-aux"}))
    await asyncio.sleep(0.02)
    second = asyncio.create_task(gw.post("/v1/chat/completions", json=body(stream=True),
                                         headers={"Authorization": "Bearer k-discord"}))
    for t in (first, bg, second):
        await (await t).read()
    recs = gw.app[RECORDS].last(3)
    order = [r["client"] for r in sorted(recs, key=lambda r: r["ts"] + r["queue_wait_s"])]
    assert order == ["discord", "discord", "aux"]                      # the later interactive request overtook aux


async def test_replay_resends_recorded_requests(setup, tmp_path):
    from gateway import replay
    gw, backend = setup
    for _ in range(2):
        await (await gw.post("/v1/chat/completions", json=body(tools=True), headers={"Authorization": "Bearer k-discord"})).read()
    rec_file = sorted((tmp_path / "rec").glob("*.jsonl"))[-1]
    reqs = replay.load_requests(rec_file)
    assert len(reqs) == 2 and reqs[0]["messages"][0]["content"] == SYSTEM
    rows = await replay.replay(reqs, str(gw.make_url("/v1")), "k-discord", None, 64)
    s = replay.summarize(rows)
    assert s["requests"] == 2 and s["errors"] == 0 and s["first_ttft_s"] is not None
    assert backend.app["seen"][-1]["max_tokens"] == 64


@pytest.mark.parametrize("message", ["think: why is the sky blue?", "THINK: why is the sky blue?",
                                     "!think why is the sky blue?", "  /think why is the sky blue?"])
async def test_non_slash_think_prefixes(setup, message):
    """Hermes on Discord eats anything starting with "/" as its own command, so "think:" must work too."""
    gw, backend = setup
    r = await gw.post("/v1/chat/completions", json=body(message), headers={"Authorization": "Bearer k-discord"})
    await r.read()
    sent = backend.app["seen"][-1]
    assert sent["chat_template_kwargs"] == {"enable_thinking": True}
    assert sent["messages"][-1]["content"] == "why is the sky blue?"


async def test_thinking_word_inside_a_message_does_not_trigger(setup):
    gw, backend = setup
    r = await gw.post("/v1/chat/completions", json=body("I think: maybe tomorrow?"), headers={"Authorization": "Bearer k-discord"})
    await r.read()
    assert backend.app["seen"][-1]["chat_template_kwargs"] == {"enable_thinking": False}
