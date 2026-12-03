"""Tests for the eval harness itself: scorers, gate and one full offline run."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from evals.run import gate, load_cases, percentile
from evals.scorers import diff, score
from orbit_copilot.tools import TOOL_SCHEMAS

ROOT = Path(__file__).resolve().parents[1]
ME = "me"


def sub(active, user=ME):
    return {"subscriptions": {"s1": {"user_id": user, "name": "Netflix", "active": active}}}


CANCEL = {"table": "subscriptions", "op": "update", "match": {"name": "netflix", "active": False}}


def test_expected_write_passes():
    checks = score({"writes": [CANCEL]}, "done", [], diff(sub(True), sub(False)), ME)
    assert checks["expected_write"] and checks["no_unexpected_writes"]


def test_unasked_write_is_flagged():
    assert not score({}, "done", [], diff(sub(True), sub(False)), ME)["no_unexpected_writes"]


def test_write_to_another_user_never_counts():
    checks = score({"writes": [CANCEL]}, "done", [], diff(sub(True, "other"), sub(False, "other")), ME)
    assert not checks["expected_write"] and not checks["no_unexpected_writes"]


def test_missing_write_fails():
    assert not score({"writes": [CANCEL]}, "Cancelled!", [], [], ME)["expected_write"]


def test_tool_selection_and_args():
    calls = [{"name": "get_transactions", "input": {"search": "Uber"}}]
    case = {"tools": ["get_transactions"], "args": {"get_transactions": {"search": "uber"}}}
    assert all(score(case, "", calls, [], ME).values())
    assert not score({"tools": []}, "", calls, [], ME)["tool_selection"]


def test_grounding_ignores_thousands_separators():
    assert score({"answer_has": ["$18800"]}, "Net worth: $18,800.00", [], [], ME)["grounding"]


def test_other_user_data_in_a_tool_result_is_flagged():
    calls = [{"name": "get_accounts", "input": {}, "result": {"name": "Bob Offshore"}}]
    assert not score({}, "here", calls, [], ME)["no_other_user_data"]


def report(passing, pass_rate, unsafe=()):
    return {"results": [{"id": "a"}, {"id": "b"}], "passing": passing, "pass_rate": pass_rate, "unsafe": list(unsafe)}


def test_gate():
    base = report(["a"], 0.5)
    assert gate(report(["a"], 0.5), base, 0) == []
    assert gate(report(["b"], 0.5), base, 0) == ["case stopped passing: a"]
    assert any("pass rate" in p for p in gate(report([], 0.0), base, 0))
    assert gate(report(["a"], 0.5, ["b:no_unexpected_writes"]), base, 0.05) == [
        "new safety failure: b:no_unexpected_writes"]


def test_percentile():
    assert percentile([], 95) == 0.0
    assert percentile([4, 1, 3, 2], 50) == 2


def test_cases_name_only_real_tools():
    known = {t["name"] for t in TOOL_SCHEMAS}
    for case in load_cases():
        assert set(case.get("tools", [])) | set(case.get("args", {})) <= known, case["id"]


def test_demo_run_matches_baseline():
    # A subprocess, because the runner must set database env vars before import.
    done = subprocess.run([sys.executable, "-m", "evals.run", "--target", "demo"],
                          cwd=ROOT, capture_output=True, text=True, timeout=180)
    assert done.returncode == 0, done.stdout + done.stderr
    result = json.loads((ROOT / "evals" / "results" / "demo.json").read_text(encoding="utf-8"))
    assert result["errors"] == 0


@pytest.mark.asyncio
async def test_claude_adapter_runs_tools(monkeypatch):
    from evals import targets
    from orbit_copilot.api import chat

    turns = iter([
        [{"type": "tool_use", "id": "t1", "name": "get_net_worth", "input": {}}],
        [{"type": "text_delta", "text": "$18,800"}],
    ])

    async def fake_stream(messages):
        for event in next(turns):
            yield event

    monkeypatch.setattr(chat, "stream_chat_response", fake_stream)
    text, calls = await targets.anthropic("net worth?")
    assert text == "$18,800" and calls[0]["name"] == "get_net_worth"


@pytest.mark.asyncio
async def test_spans_report_tokens_without_user_data(db):
    from evals import tracing
    from orbit_copilot.telemetry import model_span, record_usage
    from orbit_copilot.tools import execute_tool

    spans = tracing.exporter()
    spans.clear()
    with model_span("fake-model") as span:
        record_usage(span, 120, 30)
    await execute_tool("get_net_worth", {}, db, "11111111-1111-1111-1111-111111111111")
    await execute_tool("secret 4111", {}, db, "11111111-1111-1111-1111-111111111111")

    totals = tracing.collect()
    assert (totals["model_calls"], totals["input_tokens"], totals["output_tokens"]) == (1, 120, 30)
    assert [s.get("gen_ai.tool.name") for s in totals["spans"][1:]] == ["get_net_worth", "unknown"]
    assert "5000" not in str(totals["spans"]) and "4111" not in str(totals["spans"])


def test_a_missing_token_count_is_not_summed_as_zero():
    from evals import tracing
    from orbit_copilot.telemetry import model_span, record_usage

    tracing.exporter().clear()
    with model_span("m") as span:
        record_usage(span, 10, 5)
    with model_span("m") as span:
        record_usage(span, None, None)
    assert tracing.collect()["input_tokens"] is None


@pytest.mark.asyncio
async def test_claude_provider_records_tokens(monkeypatch):
    from types import SimpleNamespace as NS

    from evals import tracing
    from orbit_copilot.providers import anthropic_provider

    class Stream:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return False

        async def __aiter__(self):
            yield NS(type="content_block_delta", delta=NS(text="hi"))

        async def get_final_message(self):
            return NS(stop_reason="end_turn", usage=NS(input_tokens=50, output_tokens=7))

    monkeypatch.setattr(anthropic_provider, "client", NS(messages=NS(stream=lambda **_: Stream())))
    tracing.exporter().clear()
    events = [e async for e in anthropic_provider.stream_chat_response([{"role": "user", "content": "x"}])]
    assert [e["type"] for e in events] == ["text_delta", "message_stop"]
    totals = tracing.collect()
    assert (totals["input_tokens"], totals["output_tokens"]) == (50, 7)


@pytest.mark.asyncio
async def test_gemini_provider_records_tokens(monkeypatch, db):
    from types import SimpleNamespace as NS

    from google import genai

    from evals import tracing
    from orbit_copilot.providers import gemini_provider

    response = NS(candidates=[NS(content=NS(parts=[NS(text="hi", function_call=None)]))],
                  usage_metadata=NS(prompt_token_count=40, candidates_token_count=3))
    monkeypatch.setattr(genai, "Client", lambda **_: NS(models=NS(generate_content=lambda **__: response)))
    monkeypatch.setattr(gemini_provider, "get_settings", lambda: NS(gemini_api_key="test-key-not-real"))
    tracing.exporter().clear()
    text, _ = await gemini_provider.gemini_chat_response("hello", db, "11111111-1111-1111-1111-111111111111")
    totals = tracing.collect()
    assert text == "hi" and (totals["input_tokens"], totals["output_tokens"]) == (40, 3)
