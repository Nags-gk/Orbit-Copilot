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
