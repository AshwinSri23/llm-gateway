"""Tokens were generated but nothing reached the client: that must not be recorded as a success."""
import json

import pytest
from aiohttp import web

from gateway.app import RECORDS, make_app
from tests.test_hang import BODY, one_backend

USAGE = {"prompt_tokens": 11229, "completion_tokens": 26, "total_tokens": 11255}
CALL = [{"index": 0, "id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}}]


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("answer, usage, outcome", [
    ({"content": None}, USAGE, "empty_answer"),               # what OVMS sends after dropping a tool call
    ({"content": "", "tool_calls": []}, USAGE, "empty_answer"),
    ({"content": "hi"}, USAGE, "ok"),
    ({"content": None, "tool_calls": CALL}, USAGE, "ok"),
    ({"content": None, "reasoning_content": "hmm"}, USAGE, "ok"),
    ({"content": None}, None, "ok"),                          # no usage report: can't tell, so don't accuse
])
async def test_outcome(aiohttp_server, aiohttp_client, tmp_path, stream, answer, usage, outcome):
    answer = {"role": "assistant", **answer}

    async def chat(request):
        if not stream:
            return web.json_response({"choices": [{"index": 0, "message": answer}], "usage": usage})
        events = [{"choices": [{"index": 0, "delta": answer}]}, {"choices": [], "usage": usage}]
        text = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
        return web.Response(text=text, content_type="text/event-stream")

    gw = await aiohttp_client(make_app(await one_backend(aiohttp_server, tmp_path, chat), health_interval=0.05))
    r = await gw.post("/v1/chat/completions", json=dict(BODY, stream=stream))
    assert r.status == 200 and await r.text()
    assert gw.app[RECORDS].last(1)[0]["outcome"] == outcome
    assert f'outcome="{outcome}"' in await (await gw.get("/metrics")).text()
