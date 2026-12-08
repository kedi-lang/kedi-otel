from __future__ import annotations

import os
from dataclasses import dataclass, replace
from importlib.metadata import PackageNotFoundError, version
from threading import RLock
from typing import Any, Collection, cast

from opentelemetry.instrumentation.instrumentor import BaseInstrumentor
from opentelemetry.metrics import MeterProvider
from opentelemetry.trace import TracerProvider

from kedi.telemetry import (
    TelemetryBackend,
    install_backend,
    restore_backend_if_current,
)

from ._pydantic import (
    PydanticInstrumentationSession,
    install_pydantic_instrumentation,
    restore_pydantic_instrumentation,
)
from .backend import KediTelemetryConfig, OpenTelemetryBackend, RuntimeDetail

_FALLBACK_VERSION = "0.1.4"
_PYDANTIC_NATIVE_OPERATIONS = frozenset({"run_agent", "chat", "call_tool"})
# OpenLLMetry's LangChain callbacks see each model request, in an agent run and in a direct
# call alike; Kedi's agent and tool spans stay Kedi's.
_LANGCHAIN_NATIVE_OPERATIONS = frozenset({"chat", "direct_chat"})
_TRACE_CONTENT_VARIABLE = "TRACELOOP_TRACE_CONTENT"
_CONFIGURATION_KEYS = frozenset(
    {
        "agent_enabled",
        "artifacts_enabled",
        "capture_binary_content",
        "capture_content",
        "capture_exception_messages",
        "capture_exception_stacktraces",
        "capture_model_request_parameters",
        "capture_source_paths",
        "capture_source_snippets",
        "capture_tool_definitions",
        "instrument_httpx",
        "instrument_langchain",
        "instrument_pydantic_ai",
        "max_metric_instruments",
        "meter_provider",
        "runtime_detail",
        "tracer_provider",
    }
)


def _package_version() -> str:
    try:
        return version("opentelemetry-instrumentation-kedi")
    except PackageNotFoundError:
        return _FALLBACK_VERSION


@dataclass(frozen=True, slots=True)
class _InstrumentationSession:
    backend: OpenTelemetryBackend
    previous_backend: TelemetryBackend
    pydantic: PydanticInstrumentationSession | None = None
    httpx: Any = None  # HTTPXClientInstrumentor, only when this session installed it
    langchain: _LangChainSession | None = None


@dataclass(frozen=True, slots=True)
class _LangChainSession:
    instrumentor: Any  # OpenLLMetry's LangchainInstrumentor
    previous_trace_content: str | None


class KediInstrumentationCleanupError(RuntimeError):
    """One or more independently attempted instrumentation cleanup steps failed."""

    def __init__(self, causes: tuple[BaseException, ...]) -> None:
        self.causes = causes
        summary = "; ".join(f"{type(exc).__name__}: {exc}" for exc in causes)
        super().__init__(f"Kedi instrumentation cleanup failed: {summary}")


class KediInstrumentor(BaseInstrumentor):
    """Install Kedi's OpenTelemetry backend and optional child instrumentors."""

    _lifecycle_lock = RLock()
    _active_session: _InstrumentationSession | None = None
    _pending_cleanup_error: KediInstrumentationCleanupError | None = None

    def instrumentation_dependencies(self) -> Collection[str]:
        return ("kedi >= 0.2.1, < 0.3", "pydantic-ai-slim >= 2.78.0, < 2.79")

    def instrument(self, **kwargs: Any) -> Any:
        with self._lifecycle_lock:
            return super().instrument(**kwargs)

    def uninstrument(self, **kwargs: Any) -> Any:
        with self._lifecycle_lock:
            self._pending_cleanup_error = None
            result = super().uninstrument(**kwargs)
            cleanup_error = self._pending_cleanup_error
            self._pending_cleanup_error = None
            if cleanup_error is not None:
                raise cleanup_error
            return result

    def _instrument(self, **kwargs: object) -> None:
        (
            config,
            tracer_provider,
            meter_provider,
            instrument_pydantic_ai,
            instrument_httpx,
            instrument_langchain,
        ) = _validated_configuration(kwargs)
        backend = OpenTelemetryBackend(
            version=_package_version(),
            config=config,
            tracer_provider=tracer_provider,
            meter_provider=meter_provider,
        )
        session = _InstrumentationSession(
            backend=backend,
            previous_backend=install_backend(backend),
        )
        try:
            if instrument_pydantic_ai and config.agent_enabled:
                pydantic_session = install_pydantic_instrumentation(
                    config=config,
                    tracer_provider=tracer_provider,
                    meter_provider=meter_provider,
                )
                session = replace(session, pydantic=pydantic_session)
            if instrument_httpx:
                session = replace(
                    session,
                    httpx=_ensure_httpx_instrumented(
                        tracer_provider=tracer_provider,
                        meter_provider=meter_provider,
                    ),
                )
            if instrument_langchain and config.agent_enabled:
                session = replace(
                    session,
                    langchain=_install_langchain_instrumentation(
                        capture_content=config.capture_content,
                        tracer_provider=tracer_provider,
                        meter_provider=meter_provider,
                    ),
                )
        except BaseException as exc:
            cleanup_error = _cleanup_session(session)
            if cleanup_error is not None:
                raise exc from cleanup_error
            raise
        self._active_session = session

    def _uninstrument(self, **kwargs: object) -> None:
        if kwargs:
            unknown = ", ".join(sorted(kwargs))
            raise TypeError(f"Unknown Kedi uninstrumentation options: {unknown}")
        session = self._active_session
        self._active_session = None
        if session is not None:
            self._pending_cleanup_error = _cleanup_session(session)

    def _restore_integrations(self) -> None:
        """Best-effort teardown retained for explicit lifecycle recovery."""

        with self._lifecycle_lock:
            session = self._active_session
            self._active_session = None
            if session is None:
                return
            cleanup_error = _cleanup_session(session)
            if cleanup_error is not None:
                raise cleanup_error


def _cleanup_session(
    session: _InstrumentationSession,
) -> KediInstrumentationCleanupError | None:
    failures: list[BaseException] = []
    if session.pydantic is not None:
        try:
            restore_pydantic_instrumentation(session.pydantic)
        except BaseException as exc:
            failures.append(exc)
    if session.httpx is not None:
        try:
            session.httpx.uninstrument()
        except BaseException as exc:
            failures.append(exc)
    if session.langchain is not None:
        try:
            _restore_langchain_instrumentation(session.langchain)
        except BaseException as exc:
            failures.append(exc)
    try:
        restore_backend_if_current(
            expected=session.backend,
            replacement=session.previous_backend,
        )
    except BaseException as exc:
        failures.append(exc)
    return KediInstrumentationCleanupError(tuple(failures)) if failures else None


def _validated_configuration(
    kwargs: dict[str, object],
) -> tuple[KediTelemetryConfig, TracerProvider | None, MeterProvider | None, bool, bool, bool]:
    unknown = set(kwargs) - _CONFIGURATION_KEYS
    if unknown:
        names = ", ".join(sorted(unknown))
        raise TypeError(f"Unknown Kedi instrumentation options: {names}")

    runtime_detail = kwargs.get("runtime_detail", "lifecycle")
    if runtime_detail not in {"off", "lifecycle", "detailed"}:
        raise ValueError(f"Unknown Kedi runtime detail: {runtime_detail!r}")
    instrument_pydantic_ai = _strict_bool(kwargs, "instrument_pydantic_ai", True)
    instrument_httpx = _strict_bool(kwargs, "instrument_httpx", False)
    instrument_langchain = _strict_bool(kwargs, "instrument_langchain", False)
    agent_enabled = _strict_bool(kwargs, "agent_enabled", True)
    max_metric_instruments = kwargs.get("max_metric_instruments", 128)
    if type(max_metric_instruments) is not int or max_metric_instruments < 1:
        raise TypeError("max_metric_instruments must be a positive int")
    native_owners: dict[str, frozenset[str]] = {}
    if agent_enabled and instrument_pydantic_ai:
        native_owners["pydantic"] = _PYDANTIC_NATIVE_OPERATIONS
    if agent_enabled and instrument_langchain:
        native_owners["langchain"] = _LANGCHAIN_NATIVE_OPERATIONS
    config = KediTelemetryConfig(
        runtime_detail=cast(RuntimeDetail, runtime_detail),
        agent_enabled=agent_enabled,
        artifacts_enabled=_strict_bool(kwargs, "artifacts_enabled", True),
        capture_content=_strict_bool(kwargs, "capture_content", False),
        capture_binary_content=_strict_bool(kwargs, "capture_binary_content", False),
        capture_source_paths=_strict_bool(kwargs, "capture_source_paths", False),
        capture_source_snippets=_strict_bool(kwargs, "capture_source_snippets", False),
        capture_model_request_parameters=_strict_bool(
            kwargs, "capture_model_request_parameters", False
        ),
        capture_tool_definitions=_strict_bool(kwargs, "capture_tool_definitions", False),
        capture_exception_messages=_strict_bool(kwargs, "capture_exception_messages", False),
        capture_exception_stacktraces=_strict_bool(kwargs, "capture_exception_stacktraces", False),
        max_metric_instruments=max_metric_instruments,
        native_span_owners=native_owners,
    )
    return (
        config,
        cast(TracerProvider | None, kwargs.get("tracer_provider")),
        cast(MeterProvider | None, kwargs.get("meter_provider")),
        instrument_pydantic_ai,
        instrument_httpx,
        instrument_langchain,
    )


def _strict_bool(kwargs: dict[str, object], name: str, default: bool) -> bool:
    value = kwargs.get(name, default)
    if type(value) is not bool:
        raise TypeError(f"{name} must be a bool")
    return cast(bool, value)


def _ensure_httpx_instrumented(
    *,
    tracer_provider: TracerProvider | None,
    meter_provider: MeterProvider | None,
) -> Any:
    """Instrument HTTPX, returning the instrumentor this session owns.

    Returns ``None`` when HTTPX is already instrumented by someone else, so
    cleanup never tears down instrumentation it did not install.
    """

    try:
        from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
    except ImportError as exc:
        raise ModuleNotFoundError(
            "HTTPX instrumentation requires opentelemetry-instrumentation-kedi[httpx]"
        ) from exc
    instrumentor = HTTPXClientInstrumentor()
    if instrumentor.is_instrumented_by_opentelemetry:
        return None
    instrumentor.instrument(
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
    )
    return instrumentor


def _install_langchain_instrumentation(
    *,
    capture_content: bool,
    tracer_provider: TracerProvider | None,
    meter_provider: MeterProvider | None,
) -> _LangChainSession:
    """Instrument LangChain with OpenLLMetry. Its model spans stand for Kedi's ``chat`` spans,
    so they follow ``capture_content`` (OpenLLMetry records prompts unless told not to)."""

    try:
        from opentelemetry.instrumentation.langchain import LangchainInstrumentor
    except ImportError as exc:
        raise ModuleNotFoundError(
            "LangChain instrumentation requires opentelemetry-instrumentation-kedi[langchain]"
        ) from exc
    instrumentor = LangchainInstrumentor()
    if instrumentor.is_instrumented_by_opentelemetry:
        raise RuntimeError(
            "LangChain is already instrumented; uninstrument it first, so that Kedi owns its "
            "model spans and their content setting"
        )
    previous = os.environ.get(_TRACE_CONTENT_VARIABLE)
    os.environ[_TRACE_CONTENT_VARIABLE] = "true" if capture_content else "false"
    try:
        instrumentor.instrument(tracer_provider=tracer_provider, meter_provider=meter_provider)
    except BaseException:
        _restore_trace_content(previous)
        raise
    return _LangChainSession(instrumentor=instrumentor, previous_trace_content=previous)


def _restore_langchain_instrumentation(session: _LangChainSession) -> None:
    try:
        session.instrumentor.uninstrument()
        # OpenLLMetry 0.63 unwraps the callback manager by a module path that misses the class,
        # so its handler would still join every callback manager made afterwards.
        from langchain_core.callbacks.base import BaseCallbackManager
        from opentelemetry.instrumentation.utils import unwrap

        if hasattr(BaseCallbackManager.__init__, "__wrapped__"):
            unwrap(BaseCallbackManager, "__init__")
    finally:
        _restore_trace_content(session.previous_trace_content)


def _restore_trace_content(previous: str | None) -> None:
    if previous is None:
        os.environ.pop(_TRACE_CONTENT_VARIABLE, None)
    else:
        os.environ[_TRACE_CONTENT_VARIABLE] = previous


from .axes import (  # noqa: E402  (they use KediInstrumentor, defined above)
    instrument_all,
    instrument_kedi,
    instrument_langchain,
    instrument_pydantic_ai,
)

__all__ = [
    "KediInstrumentationCleanupError",
    "KediInstrumentor",
    "KediTelemetryConfig",
    "OpenTelemetryBackend",
    "RuntimeDetail",
    "instrument_all",
    "instrument_kedi",
    "instrument_langchain",
    "instrument_pydantic_ai",
]
