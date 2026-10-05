# LLM gateway for personal agents

An OpenAI-compatible gateway between personal AI agents (e.g. Hermes on Discord, a CLI, cron jobs) and self-hosted
model servers. It streams every response through unchanged and records what happened to each request.

**Status: week 1 of 3** (see the design doc): transparent streaming proxy, client identification, logical model
names, per-request records, Prometheus metrics, backend health checks. Cache-aware prompt rewriting, routing and
fallback come next.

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

For streaming requests the gateway asks the backend for the usage chunk (`stream_options.include_usage`), so
it can count prompt-cache hits. It is a standard OpenAI field, sent as the last chunk with no choices.

## Test
```bash
.venv/bin/pip install -r requirements-dev.txt && .venv/bin/python -m pytest -q
```
Tests run against a fake backend that streams, fails with an error status, or drops mid-stream; no GPU needed.
