"""Week-3 exit check: restart the model server mid-session and count failed requests.

Sends a short chat request every `--every` seconds for `--duration` seconds through the gateway and reports each
request's status, wait and latency. Restart the backend while it runs (e.g. `systemctl restart ovms-llm`).
  python -m experiments.restart_check --key $GW_KEY_TEST
Output: experiments/results/restart_check.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import aiohttp


async def main_async(url: str, key: str | None, duration: float, every: float, model: str) -> list[dict]:
    rows = []
    t0 = time.monotonic()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None)) as s:
        while time.monotonic() - t0 < duration:
            sent = time.monotonic()
            body = {"model": model, "max_tokens": 8, "messages": [{"role": "user", "content": "Say ok."}]}
            headers = {"Authorization": f"Bearer {key}"} if key else {}
            status: int | str
            try:
                async with s.post(f"{url}/chat/completions", json=body, headers=headers) as r:
                    status = r.status
                    await r.read()
            except aiohttp.ClientError as e:
                status = f"client error {e.__class__.__name__}"
            took = time.monotonic() - sent
            rows.append({"t": round(sent - t0, 1), "status": status, "latency_s": round(took, 2)})
            print(f"  t={sent - t0:5.1f}s  status {status}  latency {took:6.2f}s", flush=True)
            await asyncio.sleep(max(0.0, every - took))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:9000/v1")
    ap.add_argument("--key", help="gateway client key (omit when sending directly to the backend)")
    ap.add_argument("--model", default="default")
    ap.add_argument("--out", default="restart_check.json")
    ap.add_argument("--duration", type=float, default=120)
    ap.add_argument("--every", type=float, default=2)
    a = ap.parse_args()
    rows = asyncio.run(main_async(a.url, a.key, a.duration, a.every, a.model))
    failed = [r for r in rows if r["status"] != 200]
    summary = {"requests": len(rows), "failed": len(failed), "max_latency_s": max(r["latency_s"] for r in rows)}
    out = Path(__file__).parent / "results"; out.mkdir(exist_ok=True)
    (out / a.out).write_text(json.dumps({**summary, "rows": rows}, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
