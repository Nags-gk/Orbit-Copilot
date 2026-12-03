"""Collects the copilot's spans in memory and totals them per attempt."""
from __future__ import annotations

from functools import lru_cache

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter


@lru_cache(maxsize=1)  # a tracer provider can only be set once per process
def exporter() -> InMemorySpanExporter:
    memory = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(memory))
    trace.set_tracer_provider(provider)
    return memory


def collect() -> dict:
    """Totals for the spans finished since the last clear()."""
    spans = []
    for span in exporter().get_finished_spans():
        spans.append({
            "name": span.name,
            "ms": round((span.end_time - span.start_time) / 1e6, 2),
            **dict(span.attributes or {}),
        })
    models = [s for s in spans if s["name"] == "model_call"]

    def total(key):
        # None, not 0, when any call did not report: a partial sum would look cheap.
        values = [s.get(key) for s in models]
        return sum(values) if values and all(v is not None for v in values) else None

    return {
        "model_calls": len(models),
        "input_tokens": total("gen_ai.usage.input_tokens"),
        "output_tokens": total("gen_ai.usage.output_tokens"),
        "model_ms": round(sum(s["ms"] for s in models), 2),
        "tool_ms": round(sum(s["ms"] for s in spans if s["name"] == "execute_tool"), 2),
        "spans": spans,
    }
