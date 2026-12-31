"""Send steady streaming requests and report failures:  python scripts/load.py http://127.0.0.1:9000 --seconds 60"""
import argparse
import asyncio
import collections
import json
import time

import aiohttp

BODY = {"model": "default", "stream": True, "messages": [{"role": "user", "content": "hello"}]}


async def one(session, url, results, times):
    t = time.monotonic()
    try:
        async with session.post(f"{url}/v1/chat/completions", json=BODY) as r:
            text = await r.text()
            ok = r.status == 200 and text.rstrip().endswith("data: [DONE]")     # a cut-off stream is a failure
            results["ok" if ok else f"http_{r.status}" if r.status != 200 else "truncated"] += 1
    except (TimeoutError, aiohttp.ClientError) as e:
        results[type(e).__name__] += 1
    times.append(time.monotonic() - t)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--rate", type=float, default=5, help="requests per second")
    a = ap.parse_args()
    results, times, tasks = collections.Counter(), [], []
    connector = aiohttp.TCPConnector(force_close=True, limit=0)       # a new connection each time, so all pods get traffic
    async with aiohttp.ClientSession(connector=connector, timeout=aiohttp.ClientTimeout(total=30)) as s:
        end = time.monotonic() + a.seconds
        while time.monotonic() < end:
            tasks.append(asyncio.create_task(one(s, a.url, results, times)))
            await asyncio.sleep(1 / a.rate)
        await asyncio.gather(*tasks)
    times.sort()
    print(json.dumps({"total": len(times), "failed": len(times) - results["ok"], "results": dict(results),
                      "p50_s": round(times[len(times) // 2], 3), "p95_s": round(times[int(len(times) * .95)], 3)}))


asyncio.run(main())
