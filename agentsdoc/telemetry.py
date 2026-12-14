"""OpenTelemetry setup shared by the SDK and the gateway.

Spans follow the OpenTelemetry GenAI semantic conventions (still "Development"
status, so the version is pinned below): invoke_agent for a run, execute_tool for a
tool call, chat for a model call. The conventions define no cost attribute, so Agent’s Doc
adds its own: agentsdoc.cost.usd.
"""
from __future__ import annotations

import logging
import os

from opentelemetry import propagate, trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter

from agentsdoc.config import settings

GENAI_SEMCONV_VERSION = "1.37.0"
ATTR_COST = "agentsdoc.cost.usd"

_provider: TracerProvider | None = None
_extra_exporters: list[SpanExporter] = []


def setup(service_name: str = "agentsdoc") -> TracerProvider:
    global _provider
    if _provider is not None:
        return _provider
    res = Resource.create({
        "service.name": os.environ.get("OTEL_SERVICE_NAME", service_name),
        "agentsdoc.semconv.gen_ai": GENAI_SEMCONV_VERSION,
    })
    _provider = TracerProvider(resource=res)
    s = settings()
    if s.tracing:
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
            exp = OTLPSpanExporter(endpoint=s.otlp_endpoint.rstrip("/") + "/v1/traces", timeout=2)
            _provider.add_span_processor(BatchSpanProcessor(exp))
            # The collector being down must never break an agent.
            logging.getLogger("opentelemetry.exporter.otlp.proto.http.trace_exporter").setLevel(logging.CRITICAL)
            logging.getLogger("opentelemetry.sdk._shared_internal").setLevel(logging.CRITICAL)
        except Exception:  # pragma: no cover
            pass
    for e in _extra_exporters:
        _provider.add_span_processor(SimpleSpanProcessor(e))
    trace.set_tracer_provider(_provider)
    return _provider


def add_exporter(exporter: SpanExporter) -> None:
    """Attach an extra exporter (tests use an in-memory one)."""
    _extra_exporters.append(exporter)
    if _provider is not None:
        _provider.add_span_processor(SimpleSpanProcessor(exporter))


def tracer(name: str = "agentsdoc") -> trace.Tracer:
    setup()
    return _provider.get_tracer(name)


def inject_headers(headers: dict) -> dict:
    propagate.inject(headers)
    return headers


def extract_context(headers) -> object:
    return propagate.extract(headers)


def flush() -> None:
    if _provider is not None:
        _provider.force_flush(timeout_millis=3000)
