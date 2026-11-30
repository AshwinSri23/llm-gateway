"""Measure what each technique in the serving stack contributes, on the live stack (OVMS + gateway), one at a time.

Each subcommand runs one comparison and writes experiments/results/stack/<name>.json (timings only, no prompt text):

  thinking         thinking off vs on (logical models `default` vs `think`), short and multi-step questions
  prefix-cache     a real agent request read cold (nothing cached) vs warm (prefix cached)
  overhead         the same small warm request sent directly to the backend vs through the gateway
  queue            an interactive request arriving behind two background ones: priority queue vs plain FIFO
  bandwidth        decode speed and DRAM traffic per token (Intel uncore memory-controller counters via perf)
  session          a recorded 21-request agent session replayed through the gateway
  first-turn       one new-session agent turn (run after a restart without, then with, the warm-up)

Run with the gateway and backend up. Keys come from the environment (GW_KEY_TEST, GW_KEY_AUX).
  python -m experiments.stack_metrics <subcommand> [--records DIR] [--trace FILE]
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import glob
import json
import os
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

import aiohttp

from experiments import manifest

GW = "http://127.0.0.1:9000/v1"
BACKEND = os.environ.get("STACK_BACKEND", "http://127.0.0.1:8000/v3")   # the model server itself
OUT = Path(__file__).parent / "results" / os.environ.get("STACK_OUT", "stack")
KEY = os.environ.get("GW_KEY_TEST")
AUX = os.environ.get("GW_KEY_AUX")


def save(name: str, data: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(manifest.attach(data), indent=1))
    summary = {k: v for k, v in data.items() if k != "rows"}
    print(json.dumps(summary, indent=1))


async def stream(session, url, body, key=None, headers=None) -> dict:
    """Streams one chat request; returns time to first token, total time and the usage report."""
    h = {"Content-Type": "application/json", **(headers or {})}
    if key:
        h["Authorization"] = f"Bearer {key}"
    body = dict(body, stream=True, stream_options={"include_usage": True})
    t0 = time.monotonic()
    usage: dict = {}
    first, status, answer_at = None, None, None
    async with session.post(f"{url}/chat/completions", data=json.dumps(body), headers=h) as r:
        status = r.status
        async for line in r.content:
            line = line.strip()
            if not line.startswith(b"data:") or line[5:].strip() in (b"", b"[DONE]"):
                continue
            d = json.loads(line[5:])
            usage = d.get("usage") or usage
            for c in d.get("choices") or []:
                delta = c.get("delta") or {}
                if first is None and (delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls")):
                    first = time.monotonic()
                if answer_at is None and (delta.get("content") or delta.get("tool_calls")):
                    answer_at = time.monotonic()           # first token of the answer itself (after any reasoning)
    end = time.monotonic()
    n = usage.get("completion_tokens")
    return {"status": status, "ttft_s": round(first - t0, 3) if first else None,
            "answer_start_s": round(answer_at - t0, 3) if answer_at else None, "total_s": round(end - t0, 3),
            "completion_tokens": n, "prompt_tokens": usage.get("prompt_tokens"),
            "decode_tok_s": round((n - 1) / (end - first), 2) if n and n > 1 and first and end > first else None}


def real_agent_request(records_dir: str, kind: str | None = None) -> dict:
    """The most recent recorded Hermes request with tools. kind: "cli" or "gateway" (the Discord/cron gateway's
    sessions also carry the cronjob tool), or None for either."""
    best = None
    for f in sorted(glob.glob(f"{records_dir}/*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            q = r["request"]
            # skip thinking requests: the thinking switch sits at the top of the prompt, so they never share a prefix
            if r["client"] == "hermes" and q.get("tools") and q["messages"][0].get("role") == "system" and not r.get("think"):
                is_gateway = "cronjob" in {t["function"]["name"] for t in q["tools"]}
                if kind is None or kind == ("gateway" if is_gateway else "cli"):
                    best = q
    if best is None:
        sys.exit("no recorded Hermes request with tools")
    return best


def tagged(req: dict, tag: str, max_tokens: int = 16) -> dict:
    r = copy.deepcopy(req)
    r["messages"][0]["content"] = tag + r["messages"][0]["content"]
    r["max_tokens"] = max_tokens
    r["model"] = "default"
    return r


# --- thinking -------------------------------------------------------------------------------------------------------

QUESTIONS = {"short": "What is the capital of Australia? Answer in one word.",
             "multi-step": "A train leaves at 14:35 and the trip takes 2 hours 50 minutes. At what time does it arrive?"}


async def thinking(a) -> None:
    rows = []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None)) as s:
        for rnd in range(a.rounds):
            for qname, q in QUESTIONS.items():
                for model in ("default", "think"):
                    body = {"model": model, "max_tokens": 2048, "messages": [{"role": "user", "content": q}]}
                    res = await stream(s, GW, body, KEY)
                    rows.append({"round": rnd, "question": qname, "model": model, **res})
                    print(f"  {qname:10s} {model:7s} answer starts {res['answer_start_s']}s  total {res['total_s']}s"
                          f"  tokens {res['completion_tokens']}", flush=True)
    med = lambda q, m, k: st.median(r[k] for r in rows if r["question"] == q and r["model"] == m)
    save("thinking", {"metric": "median seconds until the answer starts / total, completion tokens",
                      **{f"{q}/{m}": {"answer_start_s": med(q, m, "answer_start_s"), "total_s": med(q, m, "total_s"),
                                      "completion_tokens": med(q, m, "completion_tokens")}
                         for q in QUESTIONS for m in ("default", "think")}, "rows": rows})


# --- prefix cache ---------------------------------------------------------------------------------------------------

async def prefix_cache(a) -> None:
    req = real_agent_request(a.records)
    rows = []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None)) as s:
        for rnd in range(a.rounds):
            tag = f"[stack-metrics prefix {rnd} {time.time_ns()}]\n"   # unique start: nothing can be cached
            for kind in ("cold", "warm", "warm"):
                res = await stream(s, GW, tagged(req, tag), KEY)
                rows.append({"round": rnd, "kind": kind, **res})
                print(f"  round {rnd} {kind:5s} first token {res['ttft_s']}s  prompt {res['prompt_tokens']} tokens", flush=True)
    cold = [r["ttft_s"] for r in rows if r["kind"] == "cold"]
    warm = [r["ttft_s"] for r in rows if r["kind"] == "warm"]
    save("prefix_cache", {"prompt_tokens": rows[0]["prompt_tokens"], "tools": len(req["tools"]),
                          "cold_ttft_s_median": st.median(cold), "warm_ttft_s_median": st.median(warm),
                          "speedup": round(st.median(cold) / st.median(warm), 1), "rows": rows})


# --- gateway overhead -----------------------------------------------------------------------------------------------

async def overhead(a) -> None:
    model = json.loads(subprocess.run(["curl", "-s", f"{BACKEND}/models"], capture_output=True, text=True).stdout)["data"][0]["id"]
    body = {"max_tokens": 4, "messages": [{"role": "user", "content": "Say ok."}]}
    rows = []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None)) as s:
        await stream(s, BACKEND, dict(body, model=model))                   # warm the tiny prompt once
        for i in range(a.n):
            for path, url, m, key in (("direct", BACKEND, model, None), ("gateway", GW, "default", KEY)):
                res = await stream(s, url, dict(body, model=m), key)
                rows.append({"i": i, "path": path, **res})
    rec = json.loads(subprocess.run(["curl", "-s", f"http://127.0.0.1:9000/admin/requests?last={a.n}"],
                                    capture_output=True, text=True).stdout)
    inside = sorted(r["overhead_ms"] for r in rec if r.get("overhead_ms") is not None)
    med = lambda p: st.median(r["ttft_s"] for r in rows if r["path"] == p)
    save("overhead", {"n": a.n, "ttft_direct_s_median": med("direct"), "ttft_gateway_s_median": med("gateway"),
                      "added_ttft_ms_median": round((med("gateway") - med("direct")) * 1000, 2),
                      "gateway_internal_ms_p50": inside[len(inside) // 2],
                      "gateway_internal_ms_p99": inside[min(len(inside) - 1, int(len(inside) * 0.99))], "rows": rows})


# --- priority queue -------------------------------------------------------------------------------------------------

async def queue(a) -> None:
    long_body = {"model": "default", "max_tokens": 300,
                 "messages": [{"role": "user", "content": "Write a 250-word explanation of how a CPU cache works."}]}
    short_body = {"model": "default", "max_tokens": 16, "messages": [{"role": "user", "content": "Say ok."}]}
    results = {}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None)) as s:
        for mode, bg_key in (("priority", AUX), ("fifo", KEY)):   # fifo: the "background" work sent as interactive
            t0 = time.monotonic()
            bg1 = asyncio.create_task(stream(s, GW, long_body, bg_key))
            await asyncio.sleep(0.5)
            bg2 = asyncio.create_task(stream(s, GW, long_body, bg_key))
            await asyncio.sleep(0.5)
            user = await stream(s, GW, short_body, KEY)
            await asyncio.gather(bg1, bg2)
            results[mode] = {"user_request_total_s": user["total_s"], "elapsed_s": round(time.monotonic() - t0, 2)}
            print(f"  {mode:8s} user request took {user['total_s']}s", flush=True)
    save("queue", {"setup": "one long background request running, a second queued, then a short user request",
                   **results, "rows": []})


# --- decode speed and memory bandwidth -----------------------------------------------------------------------------

GEN_CHILD = r'''
import json, sys, time, urllib.request
url, model = sys.argv[1], sys.argv[2]
body = {"model": model, "max_tokens": 400, "stream": True, "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": "Write a detailed 350-word explanation of how DNS resolution works."}]}
t0 = time.monotonic(); first = None; usage = {}
req = urllib.request.Request(url + "/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req) as r:
    for line in r:
        line = line.strip()
        if line.startswith(b"data:") and line[5:].strip() not in (b"", b"[DONE]"):
            d = json.loads(line[5:]); usage = d.get("usage") or usage
            if first is None and any((c.get("delta") or {}).get("content") for c in d.get("choices") or []):
                first = time.monotonic()
end = time.monotonic()
print(json.dumps({"t_first": first - t0, "t_end": end - t0, "tokens": usage.get("completion_tokens")}))
'''


def perf_window(cmd: list[str]) -> tuple[list[tuple[float, float]], str]:
    """Run cmd under system-wide perf sampling DRAM reads every 100 ms. Returns [(t, MiB read)] and cmd's stdout.
    perf's readings go to stderr (as root it may not write a user's file in /tmp)."""
    sudo = [] if os.geteuid() == 0 else ["sudo", "-n"]          # system-wide uncore counters need root
    p = subprocess.run(sudo + ["perf", "stat", "-a", "-I", "100", "-x", ",",
                               "-e", "uncore_imc_free_running/data_read/", "--"] + cmd, capture_output=True, text=True)
    samples = []
    for line in p.stderr.splitlines():
        parts = line.strip().split(",")
        if len(parts) > 3 and parts[3].startswith("uncore_imc_free_running/data_read"):
            try:
                samples.append((float(parts[0]), float(parts[1])))
            except ValueError:
                pass
    if not samples:
        sys.exit(f"perf produced no samples: {p.stderr[-300:]}")
    return samples, p.stdout


def bandwidth(a) -> None:
    model = json.loads(subprocess.run(["curl", "-s", f"{BACKEND}/models"], capture_output=True, text=True).stdout)["data"][0]["id"]
    idle, _ = perf_window(["sleep", "3"])
    idle_mib_s = sum(m for _, m in idle) / (len(idle) * 0.1)
    rows = []
    for i in range(a.rounds):
        samples, out = perf_window([sys.executable, "-c", GEN_CHILD, BACKEND, model])
        g = json.loads(out.strip().splitlines()[-1])
        win = [m for t, m in samples if g["t_first"] + 0.1 <= t <= g["t_end"]]   # decode only (after prefill)
        secs = len(win) * 0.1
        read_gb = (sum(win) - idle_mib_s * secs) * 1.048576e6 / 1e9
        tok_s = (g["tokens"] - 1) / (g["t_end"] - g["t_first"])
        row = {"decode_tok_s": round(tok_s, 2), "dram_read_gb_s": round(read_gb / secs, 1),
               "gb_read_per_token": round(read_gb / (tok_s * secs), 2), "tokens": g["tokens"]}
        rows.append(row)
        print(f"  run {i}: {row}", flush=True)
    med = lambda k: st.median(r[k] for r in rows)
    save("bandwidth", {"model": model, "idle_dram_read_gb_s": round(idle_mib_s * 1.048576e6 / 1e9, 2),
                       "decode_tok_s": med("decode_tok_s"), "dram_read_gb_s": med("dram_read_gb_s"),
                       "gb_read_per_token": med("gb_read_per_token"), "theoretical_peak_gb_s": 136.5,
                       "share_of_peak": round(med("dram_read_gb_s") / 136.5, 2), "rows": rows})


# --- first turn of a new session (warm-up) ----------------------------------------------------------------------

async def first_turn(a) -> None:
    """The real agent request as a NEW session would send it: same stable prompt and tools, a new volatile tail
    (here a different date line). With the gateway's rewrite, only the stable part can come from the cache."""
    import re
    req = real_agent_request(a.records, a.kind)
    r = copy.deepcopy(req)
    r["messages"][0]["content"] = re.sub(r"(?m)^Conversation started: .*$",
                                         f"Conversation started: session {time.time_ns()}", r["messages"][0]["content"])
    if a.cold:                                   # a unique start: nothing cached, as after a restart with no warm-up
        r["messages"][0]["content"] = f"[cold {time.time_ns()}]\n" + r["messages"][0]["content"]
    r.update(model="default", max_tokens=16)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None)) as s:
        res = await stream(s, GW, r, KEY)
    path = OUT / "warmup.json"
    data = json.loads(path.read_text()) if path.exists() else {"rows": []}
    data["rows"].append({"label": a.label, **res})
    data.update({row["label"]: row["ttft_s"] for row in data["rows"]})
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1))
    print(f"  {a.label}: first token {res['ttft_s']}s  prompt {res['prompt_tokens']} tokens", flush=True)


# --- recorded session -----------------------------------------------------------------------------------------------

async def session(a) -> None:
    trace = [json.loads(line) for line in Path(a.trace).read_text().splitlines() if line.strip()]
    rows = []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None)) as s:
        t0 = time.monotonic()
        for r in trace:
            body = {"model": "default", "messages": r["full_messages"], "max_tokens": r["max_tokens"]}
            if r.get("tools"):
                body["tools"] = r["tools"]
            res = await stream(s, GW, body, KEY)
            rows.append({"id": r["id"], "agent_turn": bool(r.get("tools")), **res})
            print(f"  req {r['id']:2d} first token {res['ttft_s']}s total {res['total_s']}s", flush=True)
        total = time.monotonic() - t0
    agent = [r["ttft_s"] for r in rows if r["agent_turn"] and r["ttft_s"]]
    save("session", {"requests": len(rows), "errors": sum(r["status"] != 200 for r in rows),
                     "session_s": round(total, 1), "first_turn_ttft_s": rows[0]["ttft_s"],
                     "agent_turn_ttft_s_median": st.median(agent[1:]) if len(agent) > 1 else None, "rows": rows})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["thinking", "prefix-cache", "overhead", "queue", "bandwidth", "session", "first-turn"])
    ap.add_argument("--label", default="first_turn")
    ap.add_argument("--cold", action="store_true", help="first-turn: make the stable prompt uncached")
    ap.add_argument("--kind", choices=["cli", "gateway"], help="first-turn: which Hermes prompt to use")
    ap.add_argument("--records", default=os.path.expanduser("~/.local/state/llm-gateway/records"))
    ap.add_argument("--trace", help="recorded session (JSONL with full_messages, tools, max_tokens)")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--n", type=int, default=30)
    a = ap.parse_args()
    if a.what == "bandwidth":
        return bandwidth(a)
    fn = {"thinking": thinking, "prefix-cache": prefix_cache, "overhead": overhead, "queue": queue, "session": session,
          "first-turn": first_turn}[a.what]
    asyncio.run(fn(a))


if __name__ == "__main__":
    main()
