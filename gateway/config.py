"""Gateway configuration: one YAML file, validated into plain dataclasses."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

PRIORITIES = ("interactive", "background")


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Backend:
    name: str
    url: str                      # OpenAI-compatible base URL, e.g. http://127.0.0.1:8000/v3
    model: str                    # the backend's own model name
    api_key: str | None = None    # read from api_key_env, never written in the file
    max_concurrency: int = 1      # requests in flight at once; more wait in the priority queue
    fallback: str | None = None   # backend to use while this one is down (None = wait for it to come back)
    read_timeout_s: float = 300.0 # longest silence allowed, before the first byte or between chunks
    max_queue: int = 20           # requests allowed to wait for a slot; more are refused with 429


@dataclass(frozen=True)
class Model:
    """A logical model name clients ask for: a backend plus per-route options."""
    name: str
    backend: str
    thinking: bool | None = None  # None = pass the client's choice through


@dataclass(frozen=True)
class RewriteProfile:
    """Where a client's system prompt turns volatile. Everything from the earliest match to the end of the first
    system message moves into a second system message after the tool schemas."""
    name: str
    volatile_tail: tuple[re.Pattern, ...]


@dataclass(frozen=True)
class Client:
    name: str
    key: str | None               # bearer token that identifies this client (from key_env); None = no key
    priority: str = "interactive"
    rewrite: str | None = None    # rewrite profile name
    warmup: bool = True           # feed this client's stable prompts to the warm-up set (off for test clients)


@dataclass(frozen=True)
class Route:
    """First matching route picks the logical model. Unset matchers match anything."""
    model: str
    client: tuple[str, ...] | None = None
    has_tools: bool | None = None
    think: bool | None = None


@dataclass(frozen=True)
class Config:
    listen_host: str
    listen_port: int
    backends: dict[str, Backend]
    models: dict[str, Model]
    default_model: str
    clients: dict[str, Client] = field(default_factory=dict)
    rewrites: dict[str, RewriteProfile] = field(default_factory=dict)
    routes: tuple[Route, ...] = ()
    records_dir: Path = Path("records")
    records_keep_days: int = 7
    wait_for_backend_s: float = 120.0   # how long a request waits for a down backend (restart, model swap)
    # message prefixes that ask for thinking on one turn; stripped before sending. Some clients (e.g. Hermes on
    # Discord) treat any message starting with "/" as their own command, so non-slash forms are needed too.
    think_prefixes: tuple[str, ...] = ("/think", "think:", "!think")
    warmup_dir: Path | None = None      # where to keep the server's warm-up prefixes current (None = off)
    warmup_keep_per_client: int = 3

    def client(self, key: str | None) -> Client:
        if key:
            for c in self.clients.values():
                if c.key and c.key == key:
                    return c
        return Client("anonymous", None)


def _env(name: str | None) -> str | None:
    return os.environ.get(name) if name else None


def _model(name: str, raw) -> Model:
    if isinstance(raw, str):                       # short form: logical name -> backend
        return Model(name, raw)
    return Model(name, raw["backend"], raw.get("thinking"))


def _route(raw: dict) -> Route:
    match = raw.get("match") or {}
    clients = match.get("client")
    if isinstance(clients, str):
        clients = [clients]
    return Route(raw["model"], tuple(clients) if clients else None, match.get("has_tools"), match.get("think"))


def parse(raw: dict) -> Config:
    try:
        host, port = str(raw.get("listen", "127.0.0.1:9000")).rsplit(":", 1)
        backends = {n: Backend(n, b["url"].rstrip("/"), b["model"], _env(b.get("api_key_env")),
                               int(b.get("max_concurrency", 1)), b.get("fallback"),
                               float(b.get("read_timeout_s", 300)), int(b.get("max_queue", 20)))
                    for n, b in (raw.get("backends") or {}).items()}
        models = {n: _model(n, m) for n, m in (raw.get("models") or {n: n for n in backends}).items()}
        rewrites = {n: RewriteProfile(n, tuple(re.compile(p, re.M) for p in r.get("volatile_tail") or ()))
                    for n, r in (raw.get("rewrite") or {}).items()}
        clients = {n: Client(n, _env(c.get("key_env")), c.get("priority", "interactive"), c.get("rewrite"),
                             bool(c.get("warmup", True)))
                   for n, c in (raw.get("clients") or {}).items()}
        routes = tuple(_route(r) for r in raw.get("routes") or ())
        rec = raw.get("records") or {}
        cfg = Config(host, int(port), backends, models, raw.get("default_model") or next(iter(models), ""),
                     clients, rewrites, routes, Path(rec.get("dir", "records")), int(rec.get("keep_days", 7)),
                     float((raw.get("availability") or {}).get("wait_for_backend_s", 120)),
                     tuple(raw.get("think_prefixes") or ("/think", "think:", "!think")),
                     Path((raw.get("warmup") or {})["dir"]) if (raw.get("warmup") or {}).get("dir") else None,
                     int((raw.get("warmup") or {}).get("keep_per_client", 3)))
    except (KeyError, TypeError, ValueError, AttributeError, re.error) as e:
        raise ConfigError(f"invalid config: {e!r}") from e
    if not cfg.backends:
        raise ConfigError("no backends configured")
    for b in cfg.backends.values():
        if b.max_concurrency < 1:
            raise ConfigError(f"backend {b.name!r}: max_concurrency must be at least 1")
        if b.read_timeout_s <= 0 or b.max_queue < 0:
            raise ConfigError(f"backend {b.name!r}: read_timeout_s must be above 0 and max_queue at least 0")
        if b.fallback is not None and (b.fallback not in cfg.backends or b.fallback == b.name):
            raise ConfigError(f"backend {b.name!r}: fallback must be another configured backend")
    for m in cfg.models.values():
        if m.backend not in cfg.backends:
            raise ConfigError(f"model {m.name!r} points at unknown backend {m.backend!r}")
    if cfg.warmup_keep_per_client < 1:
        raise ConfigError("warmup.keep_per_client must be at least 1")
    if not all(isinstance(x, str) and x.strip() for x in cfg.think_prefixes):
        raise ConfigError("think_prefixes must be non-empty strings")
    if cfg.default_model not in cfg.models:
        raise ConfigError(f"default_model {cfg.default_model!r} is not in models")
    for c in cfg.clients.values():
        if c.priority not in PRIORITIES:
            raise ConfigError(f"client {c.name!r}: priority must be interactive or background")
        if c.rewrite and c.rewrite not in cfg.rewrites:
            raise ConfigError(f"client {c.name!r}: unknown rewrite profile {c.rewrite!r}")
    for r in cfg.routes:
        if r.model not in cfg.models:
            raise ConfigError(f"route to unknown model {r.model!r}")
    return cfg


def load(path: str | Path) -> Config:
    return parse(yaml.safe_load(Path(path).read_text()) or {})
