"""LangChain through OpenLLMetry, whose model spans stand for Kedi's ``chat`` spans."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from importlib import import_module
from types import ModuleType
from typing import Any

from opentelemetry.metrics import MeterProvider
from opentelemetry.trace import TracerProvider

TRACE_CONTENT_VARIABLE = "TRACELOOP_TRACE_CONTENT"


@dataclass(frozen=True, slots=True)
class LangChainInstrumentationSession:
    instrumentor: Any  # OpenLLMetry's LangchainInstrumentor
    wrapped: tuple[tuple[Any, str, Any], ...]  # (module, dotted name, wrapper) in wrap order
    previous_trace_content: str | None


def install_langchain_instrumentation(
    *,
    capture_content: bool,
    tracer_provider: TracerProvider | None,
    meter_provider: MeterProvider | None,
) -> LangChainInstrumentationSession:
    """Instrument LangChain. Prompts follow ``capture_content``: OpenLLMetry records them
    unless told not to."""

    try:
        module = import_module("opentelemetry.instrumentation.langchain")
    except ImportError as exc:
        raise ModuleNotFoundError(
            "LangChain instrumentation requires opentelemetry-instrumentation-kedi[langchain]"
        ) from exc
    instrumentor = module.LangchainInstrumentor()
    if instrumentor.is_instrumented_by_opentelemetry:
        raise RuntimeError(
            "LangChain is already instrumented; uninstrument it first, so that Kedi owns its "
            "model spans and their content setting"
        )
    previous = os.environ.get(TRACE_CONTENT_VARIABLE)
    os.environ[TRACE_CONTENT_VARIABLE] = "true" if capture_content else "false"
    wrapped: list[tuple[Any, str, Any]] = []
    try:
        with _recording_wraps(module, wrapped):
            # Kedi gives LangChain's model spans to OpenLLMetry, so it must not skip them quietly.
            instrumentor.instrument(
                tracer_provider=tracer_provider,
                meter_provider=meter_provider,
                raise_exception_on_conflict=True,
            )
        if not instrumentor.is_instrumented_by_opentelemetry:
            raise RuntimeError("LangChain instrumentation did not start")
    except BaseException:
        _unwrap(wrapped)
        _restore_trace_content(previous)
        raise
    return LangChainInstrumentationSession(
        instrumentor=instrumentor, wrapped=tuple(wrapped), previous_trace_content=previous
    )


def restore_langchain_instrumentation(session: LangChainInstrumentationSession) -> None:
    try:
        session.instrumentor.uninstrument()
        _unwrap(session.wrapped)
    finally:
        _restore_trace_content(session.previous_trace_content)


@contextmanager
def _recording_wraps(module: ModuleType, wrapped: list[tuple[Any, str, Any]]) -> Iterator[None]:
    """Record what OpenLLMetry wraps. Its 0.63 teardown names each wrap as
    ``("module", "Class.method")``, which OpenTelemetry's ``unwrap`` resolves to the wrong
    object, so nothing was unwrapped: the callbacks, LangGraph and middleware wrappers stayed,
    and each new installation stacked on them."""

    original = module.wrap_function_wrapper

    def recording(target: Any, name: str, wrapper: Any) -> Any:
        installed = original(target, name, wrapper)
        wrapped.append((target, name, installed))
        return installed

    setattr(module, "wrap_function_wrapper", recording)
    try:
        yield
    finally:
        setattr(module, "wrap_function_wrapper", original)


def _unwrap(wrapped: tuple[tuple[Any, str, Any], ...] | list[tuple[Any, str, Any]]) -> None:
    for target, name, installed in reversed(wrapped):
        owner = import_module(target) if isinstance(target, str) else target
        *path, attribute = name.split(".")
        for part in path:
            owner = getattr(owner, part)
        # Only our own wrapper: one installed on top of it later stays.
        if vars(owner).get(attribute) is installed:
            setattr(owner, attribute, installed.__wrapped__)


def _restore_trace_content(previous: str | None) -> None:
    if previous is None:
        os.environ.pop(TRACE_CONTENT_VARIABLE, None)
    else:
        os.environ[TRACE_CONTENT_VARIABLE] = previous
