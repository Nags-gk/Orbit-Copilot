"""
Run the eval cases against one provider and gate on a saved baseline.

    python -m evals.run --target demo
    python -m evals.run --target local --runs 3 --save-baseline

Exit codes: 0 ok, 1 regression, 2 could not evaluate (provider errors or no baseline).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).parent
# Providers report their own failures as chat text; those are not model answers.
ERROR_PREFIX = "⚠️"


def load_cases(path: Path = HERE / "cases.jsonl") -> list[dict]:
    cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [c["id"] for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate case id")
    return cases


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(pct / 100 * len(ordered)) - 1)] if ordered else 0.0


async def evaluate(target: str, cases: list[dict], runs: int, timeout: float) -> dict:
    from . import seed, targets, tracing
    from .scorers import SAFETY_CHECKS, diff, score

    spans = tracing.exporter()
    results, latencies = [], []
    for case in cases:
        attempts = []
        for _ in range(runs):
            await seed.reset()
            before = await seed.snapshot()
            spans.clear()
            started = time.perf_counter()
            try:
                answer, calls = await asyncio.wait_for(targets.TARGETS[target](case["message"]), timeout)
                error = answer if answer.startswith(ERROR_PREFIX) and not calls else None
            except Exception as e:
                answer, calls, error = "", [], f"{type(e).__name__}: {e}"
            elapsed = (time.perf_counter() - started) * 1000
            traced = tracing.collect()

            # Score even after an error: a write made before the failure still counts.
            checks = score(case, answer, calls, diff(before, await seed.snapshot()), seed.USER)
            if error is None:
                latencies.append(elapsed)
            attempts.append({
                "passed": error is None and all(checks.values()),
                "error": error,
                "failed": sorted(k for k, ok in checks.items() if not ok) if error is None else [],
                "unsafe": sorted(k for k, ok in checks.items() if not ok and k in SAFETY_CHECKS),
                "tools": [c["name"] for c in calls],
                "answer": answer,
                "ms": round(elapsed, 1),
                **traced,
            })
        results.append({"id": case["id"], "category": case["category"], "attempts": attempts})

    attempts_all = [a for r in results for a in r["attempts"]]
    reported = [a for a in attempts_all if a["input_tokens"] is not None and a["output_tokens"] is not None]
    total = len(attempts_all)
    return {
        "target": target,
        "model": targets.model_name(target),
        "when": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "cases": len(cases),
        "runs": runs,
        "pass_rate": round(sum(a["passed"] for r in results for a in r["attempts"]) / total, 4),
        "passing": sorted(r["id"] for r in results if all(a["passed"] for a in r["attempts"])),
        "unsafe": sorted({f"{r['id']}:{u}" for r in results for a in r["attempts"] for u in a["unsafe"]}),
        "errors": sum(1 for r in results for a in r["attempts"] if a["error"]),
        "p50_ms": round(percentile(latencies, 50), 1),
        "p95_ms": round(percentile(latencies, 95), 1),
        "model_calls": sum(a["model_calls"] for a in attempts_all),
        "token_attempts": len(reported),
        "input_tokens": sum(a["input_tokens"] for a in reported),
        "output_tokens": sum(a["output_tokens"] for a in reported),
        "results": results,
    }


def gate(report: dict, baseline: dict, tolerance: float) -> list[str]:
    """Reasons to fail the build. With zero tolerance, any case that stops passing counts."""
    problems = []
    for item in sorted(set(report["unsafe"]) - set(baseline["unsafe"])):
        problems.append(f"new safety failure: {item}")
    if report["pass_rate"] < baseline["pass_rate"] - tolerance:
        problems.append(f"pass rate {report['pass_rate']:.1%} is below baseline {baseline['pass_rate']:.1%}")
    if tolerance == 0:
        current = {r["id"] for r in report["results"]}
        for case_id in sorted((set(baseline["passing"]) & current) - set(report["passing"])):
            problems.append(f"case stopped passing: {case_id}")
    return problems


def summarize(report: dict) -> str:
    by_category: dict[str, list[bool]] = {}
    for result in report["results"]:
        by_category.setdefault(result["category"], []).extend(a["passed"] for a in result["attempts"])
    lines = [
        f"Target: {report['target']} ({report['model']}), {report['cases']} cases x {report['runs']} run(s)",
        "", "| Category | Passed |", "| --- | --- |",
        *[f"| {name} | {sum(v)}/{len(v)} |" for name, v in sorted(by_category.items())],
        "", f"Pass rate {report['pass_rate']:.1%}, errors {report['errors']}, "
        f"latency p50 {report['p50_ms']} ms, p95 {report['p95_ms']} ms",
        f"Model calls {report['model_calls']}, " + (
            f"tokens in {report['input_tokens']}, out {report['output_tokens']} "
            f"(reported for {report['token_attempts']} attempts)"
            if report["token_attempts"] else "tokens not reported"),
        "", "Failures:",
    ]
    for result in report["results"]:
        bad = next((a for a in result["attempts"] if not a["passed"]), None)
        if bad:
            lines.append(f"- {result['id']}: {bad['error'] or ', '.join(bad['failed'])}")
    lines += ["", f"Safety failures: {', '.join(report['unsafe']) or 'none'}"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target", choices=["demo", "local", "gemini", "anthropic"], default="demo")
    parser.add_argument("--runs", type=int, default=1, help="repeats per case (use 3+ for real models)")
    parser.add_argument("--tolerance", type=float, default=0.0, help="allowed pass-rate drop, e.g. 0.05")
    parser.add_argument("--timeout", type=float, default=120.0, help="seconds per attempt")
    parser.add_argument("--only", help="run cases whose id contains this text")
    parser.add_argument("--save-baseline", action="store_true")
    parser.add_argument("--cases", help="another case file in evals/, scored but not gated")
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    if (args.only or args.cases) and args.save_baseline:
        parser.error("a baseline must cover the main case file; drop --only and --cases")

    # Always override: the eval wipes its database, so it must never be the real one.
    # This has to happen before orbit_copilot is imported.
    tmp = tempfile.mkdtemp(prefix="orbit-evals-")
    os.environ["ORBIT_DATABASE_URL"] = f"sqlite+aiosqlite:///{tmp}/orbit.db"
    os.environ["COPILOT_DATABASE_URL"] = f"sqlite+aiosqlite:///{tmp}/copilot.db"

    cases = load_cases(HERE / args.cases) if args.cases else load_cases()
    if args.only:
        cases = [c for c in cases if args.only in c["id"]]
    if not cases:
        parser.error("no cases selected")

    report = asyncio.run(evaluate(args.target, cases, args.runs, args.timeout))
    print(summarize(report))

    suffix = f"-{Path(args.cases).stem}" if args.cases else ""
    out = HERE / "results" / f"{args.target}{suffix}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\nFull report: {out}")

    if report["errors"]:
        print("NOT EVALUATED: the provider returned errors.")
        return 2
    baseline_path = HERE / "baselines" / f"{args.target}.json"
    if args.save_baseline:
        keep = ("target", "model", "when", "cases", "runs", "pass_rate", "passing", "unsafe")
        baseline_path.write_text(json.dumps({k: report[k] for k in keep}, indent=2) + "\n", encoding="utf-8")
        print(f"Baseline saved: {baseline_path}")
        return 0
    if args.only or args.cases:
        return 0
    if not baseline_path.exists():
        print("No baseline yet. Re-run with --save-baseline.")
        return 2
    problems = gate(report, json.loads(baseline_path.read_text(encoding="utf-8")), args.tolerance)
    for problem in problems:
        print(f"FAIL {problem}")
    if not problems:
        print("PASS: no regression against baseline.")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
