"""Replay recorded requests, in order, against a gateway (or any OpenAI-compatible URL) and summarise the timings.

  python -m gateway.replay records/2026-10-05.jsonl --url http://127.0.0.1:9000/v1 --key $GW_KEY_DISCORD
Accepts gateway records (one JSON object per line with a "request") or plain request bodies, one per line.
Responses are streamed; max_tokens is capped so a replay measures prompt handling more than long answers.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

import aiohttp


def load_requests(path: Path) -> list[dict]:
    out = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        out.append(d.get("request", d))
    return out


async def send(session: aiohttp.ClientSession, url: str, key: str | None, body: dict) -> dict:
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    t0 = time.monotonic()
    first = None
    status = None
    async with session.post(f"{url}/chat/completions", data=json.dumps(body), headers=headers) as r:
        status = r.status
        async for line in r.content:
            line = line.strip()
            if first is None and line.startswith(b"data:") and line[5:].strip() not in (b"", b"[DONE]"):
                d = json.loads(line[5:])
                if any((c.get("delta") or {}).get(k) for c in d.get("choices") or []
                       for k in ("content", "reasoning_content", "tool_calls")):
                    first = time.monotonic()
    return {"status": status, "ttft_s": round(first - t0, 3) if first else None,
            "total_s": round(time.monotonic() - t0, 3)}


async def replay(requests: list[dict], url: str, key: str | None, model: str | None, max_tokens: int) -> list[dict]:
    rows = []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None)) as s:
        for i, body in enumerate(requests):
            body = dict(body, stream=True)
            if model:
                body["model"] = model
            body["max_tokens"] = min(int(body.get("max_tokens") or max_tokens), max_tokens)
            res = await send(s, url, key, body)
            rows.append({"i": i, **res})
            print(f"  {i:3d}  status {res['status']}  first token {res['ttft_s']}s  total {res['total_s']}s", flush=True)
    return rows


def summarize(rows: list[dict]) -> dict:
    ok = [r for r in rows if r["status"] == 200 and r["ttft_s"] is not None]
    return {"requests": len(rows), "errors": len(rows) - len(ok),
            "session_s": round(sum(r["total_s"] for r in rows), 2),
            "first_ttft_s": ok[0]["ttft_s"] if ok else None,
            "median_ttft_s": statistics.median(r["ttft_s"] for r in ok) if ok else None,
            "max_ttft_s": max((r["ttft_s"] for r in ok), default=None)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="gateway.replay")
    ap.add_argument("records", type=Path)
    ap.add_argument("--url", default="http://127.0.0.1:9000/v1")
    ap.add_argument("--key", help="client key to replay as (selects the client's rewrite and priority)")
    ap.add_argument("--model", help="override the model in every request")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args(argv)
    reqs = load_requests(a.records)[: a.limit]
    rows = asyncio.run(replay(reqs, a.url, a.key, a.model, a.max_tokens))
    print(json.dumps(summarize(rows)))
    return 0 if all(r["status"] == 200 for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
