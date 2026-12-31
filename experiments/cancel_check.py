"""A client gives up while the model is still reading a long prompt. How long does the next request wait?
python -m experiments.cancel_check old=http://127.0.0.1:19001 new=http://127.0.0.1:19002   (needs a real model server)"""
import asyncio
import json
import sys
import time
import uuid

import aiohttp

ROUNDS = 3
FILLER = "The quick brown fox jumps over the lazy dog near the quiet river bank. "


def body(text):
    return {"model": "default", "stream": True, "max_tokens": 8, "messages": [{"role": "user", "content": text}]}


async def first_token(s, url, text):
    t = time.monotonic()
    async with s.post(f"{url}/v1/chat/completions", json=body(text)) as r:
        r.raise_for_status()
        async for line in r.content:
            if line.startswith(b"data: {") and json.loads(line[6:]).get("choices"):
                await r.read()
                return time.monotonic() - t
    raise RuntimeError("no tokens in the answer")


async def main():
    targets = dict(a.split("=", 1) for a in sys.argv[1:])
    waits = {name: [] for name in targets}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120)) as s:
        for url in targets.values():
            await first_token(s, url, "Say hi.")                                 # warm-up
        for _ in range(ROUNDS):
            for name, url in targets.items():                                    # alternate, so drift hits both
                long = asyncio.create_task(first_token(s, url, f"{uuid.uuid4()} {FILLER * 500} Summarise."))   # uncached
                await asyncio.sleep(2)
                assert not long.done(), "the long prompt finished too early to cancel"
                long.cancel()
                await asyncio.sleep(0.1)
                waits[name].append(round(await first_token(s, url, f"{uuid.uuid4()} Say hi."), 2))
    print(json.dumps({"next_request_first_token_s": waits}))


asyncio.run(main())
