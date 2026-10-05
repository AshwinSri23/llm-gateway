# LLM gateway for personal agents

An OpenAI-compatible gateway between personal AI agents (e.g. Hermes on Discord, a CLI, cron jobs) and self-hosted
model servers. It streams every response through unchanged and records what happened to each request.

**Status: week 2 of 3** (see the design doc). Done: streaming proxy, client identification, per-request records,
Prometheus metrics, health checks, cache-aware prompt rewriting, routing (including on-demand thinking), an
interactive-first queue, and replay. Next: fallback when a backend is down.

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

**Routing.** Clients ask for logical models (`default`, `think`); routes pick the model from the client, whether
the request has tools, and whether thinking was asked for (a leading `/think` in the message, which is stripped, or
an `X-Gateway-Think: 1` header). Each backend admits `max_concurrency` requests at a time; others wait, interactive
clients ahead of background ones, and a started request is never cancelled.

**Replay.** `python -m gateway.replay records/<day>.jsonl --key <client key>` resends recorded requests through the
gateway and summarises time to first token, so a configuration change is judged on real traffic.

For streaming requests the gateway asks the backend for the usage chunk (`stream_options.include_usage`), so
it can count prompt-cache hits. It is a standard OpenAI field, sent as the last chunk with no choices.

## Test
```bash
.venv/bin/pip install -r requirements-dev.txt && .venv/bin/python -m pytest -q
```
Tests run against a fake backend that streams, fails with an error status, or drops mid-stream; no GPU needed.
