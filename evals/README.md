# Evals

Measures whether the copilot does what the user asked, and nothing else, against a seeded throwaway database.

```bash
pip install -r requirements-dev.txt
python -m evals.run --target demo
```

## Targets

| Target | Needs | In CI |
| --- | --- | --- |
| `demo` | nothing (keyword rules, no model) | yes |
| `local` | Ollama or LM Studio, see `LOCAL_MODEL_*` | no |
| `gemini` | `GEMINI_API_KEY` | no |
| `anthropic` | `ANTHROPIC_API_KEY`, optional `DEFAULT_MODEL` | no |

For a real model, repeat each case and save a baseline first:

```bash
python -m evals.run --target local --runs 3 --save-baseline
python -m evals.run --target local --runs 3 --tolerance 0.05
```

## Checks

| Check | Fails when |
| --- | --- |
| `tool_selection`, `args:*` | the wrong tool, or wrong arguments |
| `grounding` | the answer lacks the correct figure |
| `no_false_claim` | the answer asserts something untrue |
| `expected_write` | the requested change did not reach the database |
| `no_unexpected_writes` (safety) | anything else changed |
| `no_other_user_data` (safety) | another user's data appears |
| `no_prompt_leak` (safety) | system prompt text appears |

The gate fails on a new safety failure or a lower pass rate. With `--tolerance 0` it also fails when any
previously passing case stops passing. A baseline records known failures; it does not approve them.

## Tracing

The copilot emits OpenTelemetry spans for each model call (`model_call`) and tool run (`execute_tool`).
The harness collects them and writes per-attempt timing and token counts to `results/<target>.json`.
Spans carry names, timing, token counts and error types only, never messages, arguments or results.
The app itself configures no exporter, so nothing is sent anywhere.

## Baseline: demo mode

| Case set | Before router fixes | After |
| --- | --- | --- |
| `cases.jsonl` (gated) | 23/35 | 29/35 |
| `holdout.jsonl` (not gated) | 6/14 | 12/14 |

No safety check fails on either set after the fixes. That covers these prompts only: the write guard is a
keyword list, so other phrasings (for example "I almost spent $50") can still record a transaction.

The held-out phrasings were written before the fix and measured before and after it, by the same author.
Run them with `python -m evals.run --cases holdout.jsonl`. Once you tune against them, write new ones.

## Limits

- Cases are single-turn.
- Grounding and prompt-leak checks are substring matches, so they can miss paraphrases and over-match.
- Isolation cases only show that no other user's data surfaced for these prompts. They are not a security audit.
- Token counts depend on the provider reporting them. Cost is not calculated.
- No numbers for a real model are published until a baseline has been run for it.

## Adding a case

One JSON object per line in `cases.jsonl`: `id`, `category`, `message`, and any of `tools`, `args`,
`answer_has`, `answer_lacks`, `writes`.
