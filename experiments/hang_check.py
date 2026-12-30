"""One request hangs, then the model server recovers and 20 more arrive. How many get an answer?
Run on the old code and on the fix:  python -m experiments.hang_check"""
import asyncio
import collections
import json
import tempfile

import aiohttp
from aiohttp import web

from gateway.app import make_app
from gateway.config import parse
from tests.fake_backend import make_backend

BODY = {"model": "default", "stream": True, "messages": [{"role": "user", "content": "hello"}]}


async def serve(app):
    runner = web.AppRunner(app, handler_cancellation=False)      # worst case: only the timeout can free the slot
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0, shutdown_timeout=0.1)
    await site.start()
    return f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"


async def main():
    backend = make_backend()
    url = await serve(backend)
    gw = await serve(make_app(parse({
        "backends": {"main": {"url": url + "/v3", "model": "real-model", "read_timeout_s": 3}},
        "models": {"default": "main"}, "records": {"dir": tempfile.mkdtemp()}}), health_interval=0.2))

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as s:
        async def ask():
            try:
                async with s.post(gw + "/v1/chat/completions", json=BODY) as r:
                    await r.read()
                    return f"http_{r.status}"
            except TimeoutError:
                return "client_timeout"

        backend["state"]["mode"] = "hang"
        first = asyncio.create_task(ask())
        await asyncio.sleep(0.5)
        backend["state"]["mode"] = "ok"
        rest = collections.Counter(await asyncio.gather(*(ask() for _ in range(20))))
        async with s.get(gw + "/healthz") as r:
            print(json.dumps({"hung_request": await first, "next_20": dict(rest), "healthz": await r.json()}))


asyncio.run(main())
