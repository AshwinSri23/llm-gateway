"""A fake OpenAI-compatible backend for tests: streams SSE with delays, reports usage, and can fail on demand."""
from __future__ import annotations

import asyncio
import json

from aiohttp import web


def make_backend(model: str = "real-model", delay: float = 0.0, also: tuple[str, ...] = ()) -> web.Application:
    app = web.Application()
    app["seen"] = []          # request bodies received
    app["state"] = {"mode": "ok"}   # ok | error500 | drop_mid_stream | models_down | down | loading | hang

    async def models(request):
        if app["state"]["mode"] in ("models_down", "down"):
            return web.Response(status=503)
        if app["state"]["mode"] == "loading":         # port up, model not loaded yet (what OVMS does at start)
            return web.json_response({"object": "list", "data": []})
        return web.json_response({"object": "list", "data": [{"id": m} for m in (model, *also)]})

    async def chat(request):
        body = await request.json()
        if app["state"]["mode"] == "down":            # like a restarting server: the connection just closes
            request.transport.close()
            return web.Response()
        if app["state"]["mode"] == "loading":
            return web.json_response({"error": {"message": "Model with requested name is not found"}}, status=404)
        app["seen"].append(body)
        if app["state"]["mode"] == "hang":            # accepts the request, never answers; /models still looks healthy
            await asyncio.sleep(3600)
        if app["state"]["mode"] == "error500":
            return web.json_response({"error": {"message": "boom"}}, status=500)
        usage = {"prompt_tokens": 120, "completion_tokens": 3, "total_tokens": 123,
                 "prompt_tokens_details": {"cached_tokens": 100}}
        if not body.get("stream"):
            return web.json_response({"id": "x", "object": "chat.completion", "model": model, "usage": usage,
                                      "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi there"}}]})
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        for i, word in enumerate(["hi", " there", "!"]):
            await asyncio.sleep(delay)
            await resp.write(b"data: " + json.dumps({"choices": [{"index": 0, "delta": {"content": word}}]}).encode() + b"\n\n")
            if app["state"]["mode"] == "drop_mid_stream" and i == 0:
                request.transport.close()
                return resp
        if (body.get("stream_options") or {}).get("include_usage"):
            await resp.write(b"data: " + json.dumps({"choices": [], "usage": usage}).encode() + b"\n\n")
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp

    app.router.add_get("/v3/models", models)
    app.router.add_post("/v3/chat/completions", chat)
    return app


if __name__ == "__main__":      # python -m tests.fake_backend   (used by the Kubernetes demo; no GPU needed)
    web.run_app(make_backend(delay=0.2), host="0.0.0.0", port=8000, print=None)
