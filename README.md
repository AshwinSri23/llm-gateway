# LLM gateway for personal agents

An OpenAI-compatible gateway between personal AI agents (e.g. Hermes on Discord, a CLI, cron jobs) and self-hosted
model servers. It streams every response through unchanged and records what happened to each request.

Features: streaming passthrough, client identification, per-request records, Prometheus metrics, cache-aware prompt
rewriting, routing (including on-demand thinking), an interactive-first queue, replay of recorded traffic, and
availability during backend restarts (wait or fall back), with config reload on `SIGHUP`.

Per-technique measurements of the whole stack (prefix caching 66x, prompt layout 14-29x, warm-up 44x, no failed requests across restarts, +1.5 ms gateway cost): [experiments/results/STACK_METRICS.md](experiments/results/STACK_METRICS.md).

## Result: cache-aware prompt layout
Local chat templates put the system prompt *before* the tool schemas, and agents end their system prompt with text
that changes (memory notes, user profile, date). One changed memory note made the server re-read every tool schema.
The gateway moves that tail into a second system message after the tools, so the system prompt and tools stay one
cached prefix.

Measured on a real Hermes Agent request (18 tools, ~10.7k tokens) against Gemma 4 26B-A4B on an Intel Arc 140V iGPU,
median of 2 rounds (`experiments/cache_layout.py`):

| change since the last request | time to first token, as sent | with the rewrite |
|---|---|---|
| none | 0.33 s | 0.22 s |
| one new memory note | 17.1 s | **1.19 s** |
| the date line | 16.6 s | **0.58 s** |
| nothing cached (cold) | 19.8 s | 19.7 s |

Answer quality is unchanged on a 14-task tool-selection check (13/14 with and without). Gateway overhead on that
request: 0.8 ms.

## Run
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp config.example.yaml config.yaml          # point backends.main at your server
GW_KEY_DISCORD=... .venv/bin/python -m gateway --config config.yaml
```
Point a client at `http://127.0.0.1:9000/v1` with model `default` and its client key as the API key.

| endpoint | purpose |
|---|---|
| `POST /v1/chat/completions` | chat, streaming or not, passed through to the backend |
| `GET /v1/models` | the logical model names |
| `GET /metrics` | Prometheus: time to first token, request time, gateway overhead, tokens, cached tokens, backend up |
| `GET /healthz` | gateway and backend state |
| `GET /admin/requests?last=N` | recent request records (localhost only) |

## Result: no failed requests across a model-server restart
A request every 2 s for 100 s through the gateway, with the model server (OVMS, Gemma 4 26B-A4B) restarted at
t = 10 s (`experiments/restart_check.py`): **0 of 37 requests failed**; the one request sent during the restart
waited 28.6 s and then succeeded. The first run of this check found a real bug: a model server's HTTP port comes up
before its model is loaded (OVMS answers `/models` with an empty list and chat with 404), so "port answers" is not
"ready". Health now requires the backend's model to be listed, and a 404/503 before any streaming is retried once
after waiting.

## Result: a hung backend no longer blocks everyone
A model server can accept a request and never answer while its health check still passes. With one slot, that request
held the slot forever. `python -m experiments.hang_check` (fake backend, 3 s timeout) hangs one request, lets the
server recover, then sends 20 more:

| | hung request | next 20 |
|---|---|---|
| before | never answered (client gave up at 10 s) | 0 of 20 answered |
| after | 504 after the timeout | **20 of 20 answered** |

A backend that sends nothing for `read_timeout_s` (default 300) gets a 504 and frees its slot. A client that hangs up
frees its slot at once. When `max_queue` requests (default 20) are already waiting, new ones get a 429 with
`Retry-After`. `/metrics` adds `gw_in_flight` and `gw_queue_depth` per backend. The timeout limits silence, not total
time, so long streamed answers are fine; a non-streamed answer is silent until it is complete, so it must fit inside it.

## Result: one-day soak with real use (2026-10-05/06)
Hermes on Discord and the CLI ran through the gateway for ~23 hours, including two model-server restarts, a backend
swap to llama.cpp and back, and several gateway deploys. No request failed because of a backend. The soak found two
gateway issues, both fixed:
- **A client hanging up was recorded as a backend failure.** aiohttp's client-reset error is also a "connection
  error", so it fell into the backend-failure handler. Client disconnects are now classified as such (or as `ok` when
  the stream had already finished).
- **Overhead spikes to 13-31 ms** on the first request after a restart and on requests that saved a warm-up file,
  from deep-copying ~60 KB requests and hashing/writing on the request path. The copy is gone and warm-up bookkeeping
  runs in a worker thread: overhead on real agent requests is now 0.2-0.3 ms.

**Availability.** Backends are polled every 2 s and count as up only when their model is listed. A request for a
backend that is down goes to its `fallback` backend if one is configured and up; otherwise it waits up to
`availability.wait_for_backend_s` for the backend to come back. A connection failure, or a 404/503 before any byte has
reached the client, is retried once the same way. A response that already started streaming is never retried.

**Routing.** Clients ask for logical models (`default`, `think`); routes pick the model from the client, whether
the request has tools, and whether thinking was asked for (a leading `/think` in the message, which is stripped, or
an `X-Gateway-Think: 1` header). Each backend admits `max_concurrency` requests at a time; others wait, interactive
clients ahead of background ones, and a started request is never cancelled.

**Warm-up set.** With `warmup.dir` set, the gateway saves the stable part of each rewritten prompt (system text and
tool schemas, never the memory, profile or date tail) whenever a client's prompt changes, keeping the newest 3 per
client. A model server's warm-up can pre-load that folder at start and daily, so a new session's first turn is warm
even after the agent's skills or toolsets change. After a restart, a new Hermes session started in 1.7 s instead of
~20 s.

**Replay.** `python -m gateway.replay records/<day>.jsonl --key <client key>` resends recorded requests through the
gateway and summarises time to first token, so a configuration change is judged on real traffic.

For streaming requests the gateway asks the backend for the usage chunk (`stream_options.include_usage`), so
it can count prompt-cache hits. It is a standard OpenAI field, sent as the last chunk with no choices.

## Test
```bash
.venv/bin/pip install -r requirements-dev.txt && .venv/bin/python -m pytest -q
```
Tests run against a fake backend that streams, fails with an error status, or drops mid-stream; no GPU needed.
