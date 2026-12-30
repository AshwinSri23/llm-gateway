"""Prometheus metrics. Each app gets its own registry, so tests and multiple apps never share counters."""
from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

LATENCY = (0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 15, 30, 60, 120, 300)
OVERHEAD = (0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.025, 0.05)
LABELS = ("client", "model", "backend")


class Metrics:
    def __init__(self) -> None:
        r = self.registry = CollectorRegistry()
        self.ttft = Histogram("gw_ttft_seconds", "Time to first token, as seen by the gateway", LABELS, buckets=LATENCY, registry=r)
        self.duration = Histogram("gw_request_seconds", "Total request time", LABELS, buckets=LATENCY, registry=r)
        self.overhead = Histogram("gw_gateway_overhead_seconds", "Time from receiving a request to sending it upstream",
                                  buckets=OVERHEAD, registry=r)
        self.requests = Counter("gw_requests", "Requests by outcome", LABELS + ("outcome",), registry=r)
        self.prompt_tokens = Counter("gw_prompt_tokens", "Prompt tokens reported by backends", LABELS, registry=r)
        self.cached_tokens = Counter("gw_cached_tokens", "Prompt tokens served from the prefix cache", LABELS, registry=r)
        self.completion_tokens = Counter("gw_completion_tokens", "Completion tokens reported by backends", LABELS, registry=r)
        self.queue_wait = Histogram("gw_queue_wait_seconds", "Time waiting for a backend slot", ("priority", "backend"),
                                    buckets=LATENCY, registry=r)
        self.fallbacks = Counter("gw_fallbacks", "Requests sent to a fallback backend", ("from_backend", "to_backend"),
                                 registry=r)
        self.in_flight = Gauge("gw_in_flight", "Requests a backend is working on now", ("backend",), registry=r)
        self.queue_depth = Gauge("gw_queue_depth", "Requests waiting for a backend slot", ("backend",), registry=r)
        self.backend_up = Gauge("gw_backend_up", "1 if the backend passed its health checks", ("backend",), registry=r)
