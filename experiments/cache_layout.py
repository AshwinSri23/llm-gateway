"""Week-2 exit check: does the cache-aware rewrite keep agent turns fast after the agent's memory or date changes?

Takes a real recorded Hermes request (system prompt + tool schemas) and sends, per layout (rewrite off / on):
  cold   - first request (unique tag at the start of the system prompt, so nothing is cached)
  same   - the identical request again
  memory - one new memory note added (what a memory write does to the next session's prompt)
  date   - the date line changed (what midnight does)
Time to first token is measured through the gateway. Run with the gateway up and two client keys configured:
one with the rewrite profile, one without.
  python -m experiments.cache_layout records/2026-10-05.jsonl --rewrite-key K1 --plain-key K2
Output: experiments/results/cache_layout.json (timings only, no prompt text)
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import json
import re
import statistics
import time
from pathlib import Path

import aiohttp

from gateway.replay import send

MEMORY_HEADER = re.compile(r"(?m)^(═{46}\nMEMORY \(.*\n═{46}\n)")
DATE = re.compile(r"(?m)^Conversation started: .*$")


def base_request(records: Path) -> dict:
    for line in reversed(records.read_text().splitlines()):
        req = json.loads(line).get("request", {})
        if req.get("tools") and req.get("messages", [{}])[0].get("role") == "system":
            return req
    raise SystemExit("no recorded request with tools and a system prompt")


def variant(req: dict, tag: str, kind: str) -> dict:
    r = copy.deepcopy(req)
    s = tag + r["messages"][0]["content"]
    if kind == "memory":
        s, n = MEMORY_HEADER.subn(r"\1User asked for faster agent turns.\n§\n", s, count=1)
        assert n == 1, "no MEMORY block in this prompt"
    elif kind == "date":
        s, n = DATE.subn("Conversation started: Tuesday, October 06, 2026", s, count=1)
        assert n == 1, "no date line in this prompt"
    r["messages"][0]["content"] = s
    r.update(stream=True, max_tokens=16)
    return r


async def run(req: dict, url: str, keys: dict[str, str], rounds: int) -> list[dict]:
    rows = []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None)) as s:
        for rnd in range(rounds):
            for layout, key in keys.items():
                tag = f"[cache-layout {layout} {rnd} {time.time_ns()}]\n"
                for kind in ("cold", "same", "memory", "date"):
                    res = await send(s, url, key, variant(req, tag, "none" if kind in ("cold", "same") else kind))
                    rows.append({"round": rnd, "layout": layout, "kind": kind, **res})
                    print(f"  round {rnd}  {layout:8s} {kind:7s} first token {res['ttft_s']}s", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("records", type=Path)
    ap.add_argument("--url", default="http://127.0.0.1:9000/v1")
    ap.add_argument("--rewrite-key", required=True)
    ap.add_argument("--plain-key", required=True)
    ap.add_argument("--rounds", type=int, default=2)
    a = ap.parse_args()
    req = base_request(a.records)
    rows = asyncio.run(run(req, a.url, {"off": a.plain_key, "rewrite": a.rewrite_key}, a.rounds))
    summary = {f"{layout}/{kind}": statistics.median(r["ttft_s"] for r in rows if r["layout"] == layout and r["kind"] == kind)
               for layout in ("off", "rewrite") for kind in ("cold", "same", "memory", "date")}
    out = Path(__file__).parent / "results"; out.mkdir(exist_ok=True)
    (out / "cache_layout.json").write_text(json.dumps({"tools": len(req["tools"]), "median_ttft_s": summary,
                                                      "rows": rows}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
