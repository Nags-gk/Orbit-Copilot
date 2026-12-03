"""
OpenTelemetry spans for model and tool calls.

Only the API is used here, so spans cost next to nothing until something
configures a tracer provider (the eval harness does). Message text, tool
arguments and results are never recorded: they hold the user's finances.
"""
from __future__ import annotations

from contextlib import contextmanager

from opentelemetry import trace

tracer = trace.get_tracer("orbit_copilot")


@contextmanager
def model_span(model: str):
    # Not made "current": the Claude path holds this open across generator yields.
    span = tracer.start_span("model_call", attributes={"gen_ai.request.model": model})
    try:
        yield span
    except Exception as e:
        span.set_attribute("error.type", type(e).__name__)
        raise
    finally:
        span.end()


def record_usage(span, input_tokens, output_tokens) -> None:
    """Set token counts when the provider reports them; leave them absent otherwise."""
    if isinstance(input_tokens, int):
        span.set_attribute("gen_ai.usage.input_tokens", input_tokens)
    if isinstance(output_tokens, int):
        span.set_attribute("gen_ai.usage.output_tokens", output_tokens)
