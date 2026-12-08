"""Trace the three axes of a Kedi program: Kedi's runtime, Pydantic AI and LangChain.

Each call adds its axis to the ones already on and leaves one ``KediInstrumentor`` installed
with all of them. The order of calls does not matter, a repeated call changes nothing, and every
model request is recorded once. Content capture combines the same way: once a call turns it on,
it stays on. Spans go to the global tracer provider: Logfire's
(``logfire.configure()``) or one the program set up. Without one, ``OTEL_EXPORTER_OTLP_ENDPOINT``
(or ``OTEL_EXPORTER_OTLP_TRACES_ENDPOINT``) gives an OTLP/HTTP exporter for traces and metrics.
"""

from __future__ import annotations

import os
from threading import RLock
from typing import Any

_lock = RLock()
_axes: frozenset[str] = frozenset()
_applied: dict[str, Any] | None = None


def instrument_kedi(capture_content: bool = False) -> None:
    """Trace Kedi's runtime: programs, procedures, model calls and tools."""

    _enable({"kedi"}, capture_content)


def instrument_pydantic_ai(capture_content: bool = False) -> None:
    """Trace Pydantic AI's agent runs, model requests and tools at their native detail."""

    _enable({"pydantic_ai"}, capture_content)


def instrument_langchain(capture_content: bool = False) -> None:
    """Trace LangChain's model requests, chains and tools (OpenLLMetry)."""

    _enable({"langchain"}, capture_content)


def instrument_all(capture_content: bool = False) -> None:
    """Every axis: Kedi, Pydantic AI, and LangChain where its instrumentation is installed."""

    axes = {"kedi", "pydantic_ai"}
    if _langchain_instrumentation_available():
        axes.add("langchain")
    _enable(axes, capture_content)


def _enable(axes: set[str], capture_content: bool) -> None:
    global _axes, _applied
    from . import KediInstrumentor

    if type(capture_content) is not bool:
        raise TypeError("capture_content must be a bool")
    with _lock:
        _ensure_providers()
        instrumentor = KediInstrumentor()
        if not instrumentor.is_instrumented_by_opentelemetry:
            _axes, _applied = frozenset(), None  # nothing on yet, or uninstrumented since
        elif _applied is None:
            raise RuntimeError(
                "KediInstrumentor is already installed with options of its own; uninstrument "
                "it before calling the instrument_* functions"
            )
        wanted = _axes | axes
        options: dict[str, Any] = {
            "runtime_detail": "lifecycle" if "kedi" in wanted else "off",
            "instrument_pydantic_ai": "pydantic_ai" in wanted,
            "instrument_langchain": "langchain" in wanted,
            "capture_content": capture_content or bool(_applied and _applied["capture_content"]),
        }
        if _applied is not None:
            if options == _applied:
                return
            instrumentor.uninstrument()
        # A version mismatch must fail here, not leave the program untraced without a word.
        instrumentor.instrument(raise_exception_on_conflict=True, **options)
        if not instrumentor.is_instrumented_by_opentelemetry:
            raise RuntimeError("Kedi instrumentation did not start")
        _axes, _applied = wanted, options


def _langchain_instrumentation_available() -> bool:
    from importlib.util import find_spec

    return (
        find_spec("langchain_core") is not None
        and find_spec("opentelemetry.instrumentation.langchain") is not None
    )


def _ensure_providers() -> None:
    """Keep a tracer provider that is already set; else set one up from the OTLP environment."""

    from opentelemetry import metrics, trace

    if type(trace.get_tracer_provider()) is not trace.ProxyTracerProvider:
        return
    if not (
        os.environ.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
        or os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")
    ):
        raise RuntimeError(
            "No OpenTelemetry tracer provider is set and no OTLP endpoint is configured: call "
            "configure_logfire() or set up a tracer provider first, or set "
            "OTEL_EXPORTER_OTLP_ENDPOINT"
        )
    try:
        from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    except ImportError as exc:
        raise ModuleNotFoundError(
            "Exporting to an OTLP endpoint requires opentelemetry-instrumentation-kedi[otlp]"
        ) from exc
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
    from opentelemetry.sdk.resources import SERVICE_NAME, Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    # OTEL_SERVICE_NAME and OTEL_RESOURCE_ATTRIBUTES apply; the service is "kedi" otherwise.
    defaults = {} if os.environ.get("OTEL_SERVICE_NAME") else {SERVICE_NAME: "kedi"}
    resource = Resource.create(defaults)
    tracer_provider = TracerProvider(resource=resource)
    tracer_provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(tracer_provider)
    if type(metrics.get_meter_provider()).__name__ == "_ProxyMeterProvider":
        reader = PeriodicExportingMetricReader(OTLPMetricExporter())
        metrics.set_meter_provider(MeterProvider(resource=resource, metric_readers=[reader]))


__all__ = ["instrument_all", "instrument_kedi", "instrument_langchain", "instrument_pydantic_ai"]
