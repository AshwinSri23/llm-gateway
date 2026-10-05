"""Gateway configuration: one YAML file, validated into plain dataclasses."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Backend:
    name: str
    url: str                      # OpenAI-compatible base URL, e.g. http://127.0.0.1:8000/v3
    model: str                    # the backend's own model name
    api_key: str | None = None    # read from api_key_env, never written in the file


@dataclass(frozen=True)
class Client:
    name: str
    key: str | None               # bearer token that identifies this client (from key_env); None = no key
    priority: str = "interactive"


@dataclass(frozen=True)
class Config:
    listen_host: str
    listen_port: int
    backends: dict[str, Backend]
    models: dict[str, str]        # logical model name -> backend name
    default_model: str
    clients: dict[str, Client] = field(default_factory=dict)
    records_dir: Path = Path("records")
    records_keep_days: int = 7

    def client_for_key(self, key: str | None) -> str:
        if key:
            for c in self.clients.values():
                if c.key and c.key == key:
                    return c.name
        return "anonymous"


def _env(name: str | None) -> str | None:
    return os.environ.get(name) if name else None


def parse(raw: dict) -> Config:
    try:
        host, port = str(raw.get("listen", "127.0.0.1:9000")).rsplit(":", 1)
        backends = {n: Backend(n, b["url"].rstrip("/"), b["model"], _env(b.get("api_key_env")))
                    for n, b in (raw.get("backends") or {}).items()}
        models = dict(raw.get("models") or {n: n for n in backends})
        clients = {n: Client(n, _env(c.get("key_env")), c.get("priority", "interactive"))
                   for n, c in (raw.get("clients") or {}).items()}
        rec = raw.get("records") or {}
        cfg = Config(host, int(port), backends, models, raw.get("default_model") or next(iter(models), ""),
                     clients, Path(rec.get("dir", "records")), int(rec.get("keep_days", 7)))
    except (KeyError, TypeError, ValueError, AttributeError) as e:
        raise ConfigError(f"invalid config: {e!r}") from e
    if not cfg.backends:
        raise ConfigError("no backends configured")
    for logical, b in cfg.models.items():
        if b not in cfg.backends:
            raise ConfigError(f"model {logical!r} points at unknown backend {b!r}")
    if cfg.default_model not in cfg.models:
        raise ConfigError(f"default_model {cfg.default_model!r} is not in models")
    for c in cfg.clients.values():
        if c.priority not in ("interactive", "background"):
            raise ConfigError(f"client {c.name!r}: priority must be interactive or background")
    return cfg


def load(path: str | Path) -> Config:
    return parse(yaml.safe_load(Path(path).read_text()) or {})
