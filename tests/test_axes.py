"""The instrument_* functions: one installation, any order, every model request recorded once."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterator
from typing import Any

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from opentelemetry.instrumentation.kedi import (
    KediInstrumentor,
    axes,
    instrument_all,
    instrument_kedi,
    instrument_langchain,
    instrument_pydantic_ai,
)

_EXPORTER = InMemorySpanExporter()
AXES: dict[str, Callable[..., None]] = {
    "kedi": instrument_kedi,
    "pydantic_ai": instrument_pydantic_ai,
    "langchain": instrument_langchain,
}


@pytest.fixture(autouse=True)
def global_provider() -> Iterator[None]:
    """The functions trace to the global provider, as Logfire's or the program's would be."""

    provider = trace.get_tracer_provider()
    if type(provider) is trace.ProxyTracerProvider:
        provider = TracerProvider()
        trace.set_tracer_provider(provider)
    if not getattr(provider, "_kedi_axes_exporter", False):
        provider.add_span_processor(SimpleSpanProcessor(_EXPORTER))  # type: ignore[attr-defined]
        provider._kedi_axes_exporter = True  # type: ignore[attr-defined]
    _EXPORTER.clear()
    yield
    instrumentor = KediInstrumentor()
    if instrumentor.is_instrumented_by_opentelemetry:
        instrumentor.uninstrument()
    axes._axes = frozenset()
    axes._applied = None


def _pydantic() -> Any:
    from pydantic_ai.messages import ModelResponse, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    from kedi.agent_adapter import PydanticAdapter

    def answer(_messages: Any, info: Any) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"x": "y"})])

    return PydanticAdapter(FunctionModel(answer))


def _langchain() -> Any:
    from langchain_core.language_models import BaseChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    from kedi.agent_adapter.adapters import LangChainAdapter

    class Hello(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "hello"

        def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
            return self

        def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kw: Any):
            usage = {"input_tokens": 11, "output_tokens": 3, "total_tokens": 14}
            message = AIMessage(content="Say hello back.", usage_metadata=usage)  # type: ignore[arg-type]
            return ChatResult(generations=[ChatGeneration(message=message)])

    return LangChainAdapter(Hello())


PROGRAMS = {
    "pydantic": (_pydantic, ">> Fill [x].\n= <x>\n"),
    "langchain": (_langchain, "[g] << Say hello.\n= <g>\n"),
}


def _run(adapter_kind: str, mode: str) -> None:
    from kedi.lang import compile_program, parse_program

    make, source = PROGRAMS[adapter_kind]
    selected = {"adapter": make()} if mode == "direct" else {"agent": make()}
    compile_program(parse_program(source), **selected).run_main()


def _model_spans() -> list[str]:
    """Spans standing for one model request: a chat operation that carries its usage."""

    return [
        span.name
        for span in _EXPORTER.get_finished_spans()
        if (span.attributes or {}).get("gen_ai.operation.name") == "chat"
        and "gen_ai.usage.input_tokens" in (span.attributes or {})
    ]


SEQUENCES = [
    *([name] for name in AXES),
    *(list(pair) for pair in itertools.permutations(AXES, 2)),
    list(AXES),
    ["langchain", "kedi", "pydantic_ai"],
]


@pytest.mark.parametrize("sequence", SEQUENCES, ids=lambda seq: "+".join(seq))
@pytest.mark.parametrize("adapter_kind", ["pydantic", "langchain"])
@pytest.mark.parametrize("mode", ["direct", "agent"])
def test_every_model_request_is_recorded_once(
    sequence: list[str], adapter_kind: str, mode: str
) -> None:
    for name in sequence:
        AXES[name]()
    _EXPORTER.clear()
    _run(adapter_kind, mode)
    assert len(_model_spans()) == 1, _model_spans()


@pytest.mark.parametrize("adapter_kind", ["pydantic", "langchain"])
@pytest.mark.parametrize("mode", ["direct", "agent"])
def test_instrument_all_records_every_request_once(adapter_kind: str, mode: str) -> None:
    instrument_all()
    _run(adapter_kind, mode)
    assert len(_model_spans()) == 1, _model_spans()


def test_a_repeated_call_changes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    instrument_all()
    calls: list[dict[str, Any]] = []
    original = KediInstrumentor.instrument

    def counting(self: KediInstrumentor, **kwargs: Any) -> Any:
        calls.append(kwargs)
        return original(self, **kwargs)

    monkeypatch.setattr(KediInstrumentor, "instrument", counting)
    processors = list(trace.get_tracer_provider()._active_span_processor._span_processors)  # type: ignore[attr-defined]
    instrument_all()
    instrument_kedi()
    assert calls == []
    assert list(trace.get_tracer_provider()._active_span_processor._span_processors) == processors  # type: ignore[attr-defined]
    # A new axis, or a new content setting, reinstalls once with everything requested so far.
    axes._axes = frozenset({"kedi"})
    axes._applied = None
    instrument_langchain()
    assert len(calls) == 1 and calls[0]["runtime_detail"] == "lifecycle"
    assert calls[0]["instrument_langchain"] is True


@pytest.mark.parametrize("capture_content", [False, True])
def test_content_follows_the_setting_on_every_axis(capture_content: bool) -> None:
    instrument_all(capture_content)
    _run("langchain", "direct")
    _run("pydantic", "agent")
    values = [
        str(value)
        for span in _EXPORTER.get_finished_spans()
        for value in (span.attributes or {}).values()
    ]
    recorded = any("Say hello" in value or "Fill" in value for value in values)
    assert recorded is capture_content


def test_without_a_provider_or_an_endpoint_it_fails_with_what_to_do(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(trace, "get_tracer_provider", lambda: trace.ProxyTracerProvider())
    for name in ("OTEL_EXPORTER_OTLP_ENDPOINT", "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(RuntimeError, match="OTEL_EXPORTER_OTLP_ENDPOINT"):
        instrument_kedi()
    assert not KediInstrumentor().is_instrumented_by_opentelemetry


def test_turning_langchain_off_leaves_no_handler_behind() -> None:
    import os

    from langchain_core.callbacks.manager import CallbackManager

    previous = os.environ.get("TRACELOOP_TRACE_CONTENT")
    instrument_langchain()
    assert os.environ["TRACELOOP_TRACE_CONTENT"] == "false"
    KediInstrumentor().uninstrument()
    assert CallbackManager(handlers=[]).handlers == []
    assert os.environ.get("TRACELOOP_TRACE_CONTENT") == previous
