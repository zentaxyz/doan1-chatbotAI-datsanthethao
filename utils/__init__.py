"""Shared backend utility modules (telemetry, tracing, and reporting)."""

from .telemetry import (
    RequestTracer,
    TelemetryAggregator,
    bind_tracer,
    estimate_tokens,
    get_aggregator,
    get_current_tracer,
    normalize_role_label,
)

__all__ = [
    "RequestTracer",
    "TelemetryAggregator",
    "bind_tracer",
    "estimate_tokens",
    "get_aggregator",
    "get_current_tracer",
    "normalize_role_label",
]
