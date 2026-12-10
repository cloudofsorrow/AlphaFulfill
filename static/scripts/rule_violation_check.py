#!/usr/bin/env python3
"""LLM-based hard-rule violation check for the current population of a run.

Part of the v7 human-on-the-loop workflow: ``rules.md`` in a run directory
lists *hard rules* (problem-setting / cost-accounting / information-usage
bottom lines, e.g. "box fee is charged per order, not a one-off cost").
Before each manual inspection round this script asks an LLM to judge every
individual in the current population against those rules, and writes a
human-readable report.  The human reviews the report and can then re-run
with ``--kill-reported`` to remove the violators from the population.

Usage:
    python static/scripts/rule_violation_check.py static/runs/v7/<run_name>
    python static/scripts/rule_violation_check.py <run_dir> --kill-reported

Outputs (written into the run directory):
    rule_violations.md    human-readable report (summary table + per-individual sections)
    rule_violations.json  machine-readable verdicts

With ``--kill-reported`` the original ``summary.json`` is backed up to
``summary.json.bak`` (overwritten if present) and the failing individuals
are removed from ``population``; the engine resumes its population solely
from ``summary.json``, so removal is equivalent to killing them.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from static.src.utils.llm_client import get_response

FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
BARE_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)

PROMPT_TEMPLATE = """\
You are a strict code-compliance checker for an evolutionary algorithm that
generates fulfillment-policy code.  Below is a list of HARD RULES about the
problem setting, cost accounting, and information usage.  Your ONLY job is
to decide whether the given code violates any of these hard rules.

Do NOT comment on code quality, style, or performance.  Do NOT suggest
improvements.  Only report hard-rule violations, with concrete evidence.

=== HARD RULES ===
{rules}

=== INDIVIDUAL {ind_id} (origin: {origin}) — presolve.py ===
```python
{presolve_code}
```

=== INDIVIDUAL {ind_id} — dispatch.py ===
```python
{dispatch_code}
```

Answer with EXACTLY ONE fenced json code block and nothing else, in this
schema:

```json
{{"passed": true, "violations": [{{"rule": "<the violated rule, quoted or numbered>", "evidence": "<concrete evidence from the code, quoting the key lines>"}}]}}
```

If the code violates no hard rule, return "passed": true with an empty
"violations" list.  If unsure, treat it as passed — only report violations
you can back with concrete evidence from the code.
"""


@dataclass
class Verdict:
    """LLM verdict for one individual."""

    ind_id: int
    origin: str
    generation: int | None
    cost_real: float | None
    passed: bool | None = None  # None means the judge response could not be parsed
    violations: list[dict] = field(default_factory=list)
    judge_error: str | None = None
    raw_response: str = ""

    @property
    def status(self) -> str:
        if self.judge_error is not None:
            return "judge_error"
        return "passed" if self.passed else "FAILED"


def cost_str(cost: float | None) -> str:
    if cost is None or not math.isfinite(cost):
        return "inf"
    return f"{cost:,.0f}"


def build_prompt(rules: str, individual: dict) -> str:
    return PROMPT_TEMPLATE.format(
        rules=rules,
        ind_id=individual["id"],
        origin=individual.get("origin", "?"),
        presolve_code=individual.get("presolve_code", ""),
        dispatch_code=individual.get("dispatch_code", ""),
    )


def extract_verdict_json(response: str) -> dict:
    """Pull the verdict JSON object out of an LLM response.

    Tolerates a fenced ```json block, a fenced block without a language tag,
    and a bare JSON object.  Raises ValueError when nothing parses.
    """
    candidates = [m.group(1) for m in FENCED_JSON_RE.finditer(response)]
    if not candidates:
        bare = BARE_JSON_RE.search(response)
        if bare:
            candidates.append(bare.group(0))
    for text in candidates:
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            continue
    raise ValueError("no parseable JSON object in response")


def judge_individual(
    individual: dict,
    rules: str,
    *,
    backend: str,
    model: str,
    max_tokens: int,
) -> Verdict:
    result = individual.get("result") or {}
    verdict = Verdict(
        ind_id=individual["id"],
        origin=individual.get("origin", "?"),
        generation=individual.get("generation"),
        cost_real=result.get("cost_real"),
    )
    prompt = build_prompt(rules, individual)
    # Rule judging is mechanical: disable thinking on reasoning models so the
    # JSON verdict is not crowded out by reasoning tokens.
    extra: dict = {}
    if model.lower().startswith("deepseek"):
        extra["thinking"] = {"type": "disabled"}
    try:
        response = get_response(
            prompt,
            backend=backend,
            model=model,
            temperature=0.0,
            max_tokens=max_tokens,
            **extra,
        )
    except Exception as exc:  # network/API failure: not a violation
        verdict.judge_error = f"llm_call_failed: {type(exc).__name__}: {exc}"
        return verdict
    verdict.raw_response = str(response)
    try:
        data = extract_verdict_json(verdict.raw_response)
        verdict.passed = bool(data.get("passed", True))
        violations = data.get("violations") or []
        verdict.violations = [v for v in violations if isinstance(v, dict)]
        if verdict.violations:
            verdict.passed = False
    except (ValueError, TypeError, AttributeError) as exc:
        verdict.judge_error = f"parse_failed: {exc}"
    return verdict


def render_report(
    run_dir: Path,
    rules_path: Path,
    model: str,
    verdicts: list[Verdict],
    killed_ids: list[int],
) -> str:
    n_pass = sum(1 for v in verdicts if v.status == "passed")
    n_fail = sum(1 for v in verdicts if v.status == "FAILED")
    n_err = sum(1 for v in verdicts if v.status == "judge_error")

    lines = [
        f"# Rule violation check: {run_dir.name}",
        "",
        f"- rules: `{rules_path}`",
        f"- judge model: `{model}` (temperature=0)",
        f"- population size: {len(verdicts)}",
        f"- passed: {n_pass} / FAILED: {n_fail} / judge_error: {n_err}",
    ]
    if killed_ids:
        lines.append(f"- **killed individual ids (removed from summary.json): {killed_ids}**")
    lines += [
        "",
        "## Summary",
        "",
        "| id | origin | gen | cost_real | verdict |",
        "|---:|---|---:|---:|---|",
    ]
    for v in verdicts:
        lines.append(
            f"| {v.ind_id} | {v.origin} | {v.generation if v.generation is not None else '-'} "
            f"| {cost_str(v.cost_real)} | {v.status} |"
        )
    lines += ["", "## Per-individual details", ""]
    for v in verdicts:
        lines.append(f"### {v.ind_id:05d} ({v.origin}) — {v.status}")
        lines.append("")
        lines.append(f"- cost_real: {cost_str(v.cost_real)}")
        if v.judge_error is not None:
            lines.append(f"- judge_error: `{v.judge_error}` (not counted as a violation)")
        for viol in v.violations:
            lines.append(f"- **rule**: {viol.get('rule', '?')}")
            evidence = str(viol.get("evidence", "")).strip()
            if evidence:
                lines.append(f"  - evidence: {evidence}")
        lines.append("")
    if not killed_ids:
        lines += [
            "---",
            "",
            "Report only: no data was modified.  After reviewing the FAILED "
            "individuals above, re-run with `--kill-reported` to remove them "
            "from the population (the original summary.json is backed up to "
            "summary.json.bak).",
            "",
        ]
    return "\n".join(lines)


def kill_reported(run_dir: Path, verdicts: list[Verdict]) -> list[int]:
    """Remove FAILED individuals from summary.json's population.

    judge_error individuals are kept (a parse/API failure is not evidence of
    a violation).  Returns the list of removed ids.
    """
    kill_ids = {v.ind_id for v in verdicts if v.status == "FAILED"}
    if not kill_ids:
        return []
    summary_path = run_dir / "summary.json"
    with open(summary_path, encoding="utf-8") as f:
        summary = json.load(f)
    shutil.copy(summary_path, run_dir / "summary.json.bak")
    summary["population"] = [
        ind for ind in summary["population"] if ind.get("id") not in kill_ids
    ]
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return sorted(kill_ids)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="LLM hard-rule violation check for a run's current population."
    )
    parser.add_argument("run_dir", type=Path, help="run directory, e.g. static/runs/v7/<name>")
    parser.add_argument(
        "--rules",
        type=Path,
        default=None,
        help="path to the hard-rules markdown (default: <run_dir>/rules.md)",
    )
    parser.add_argument("--model", default="deepseek-v4-pro", help="judge model name")
    parser.add_argument(
        "--backend", default="api", choices=["api", "vllm"], help="LLM backend"
    )
    parser.add_argument("--max-tokens", type=int, default=8000, help="max tokens per judge call")
    parser.add_argument(
        "--concurrency", type=int, default=4, help="parallel LLM judge calls"
    )
    parser.add_argument(
        "--kill-reported",
        action="store_true",
        help="remove FAILED individuals from summary.json (backs up to summary.json.bak first)",
    )
    args = parser.parse_args(argv)

    run_dir: Path = args.run_dir
    if not run_dir.is_dir():
        raise SystemExit(f"not a directory: {run_dir}")
    rules_path = args.rules if args.rules is not None else run_dir / "rules.md"
    if not rules_path.is_file():
        raise SystemExit(f"rules file not found: {rules_path}")
    rules = rules_path.read_text(encoding="utf-8")

    summary_path = run_dir / "summary.json"
    if not summary_path.is_file():
        raise SystemExit(f"no summary.json in {run_dir}")
    with open(summary_path, encoding="utf-8") as f:
        summary = json.load(f)
    population = summary.get("population") or []
    if not population:
        raise SystemExit(f"empty population in {summary_path}")

    print(f"run: {run_dir}")
    print(f"rules: {rules_path} ({len(rules)} chars)")
    print(f"judging {len(population)} individuals with {args.model} "
          f"(backend={args.backend}, concurrency={args.concurrency}) …")

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [
            pool.submit(
                judge_individual,
                ind,
                rules,
                backend=args.backend,
                model=args.model,
                max_tokens=args.max_tokens,
            )
            for ind in population
        ]
        verdicts = [f.result() for f in futures]
    verdicts.sort(key=lambda v: v.ind_id)

    killed_ids: list[int] = []
    if args.kill_reported:
        killed_ids = kill_reported(run_dir, verdicts)
        if killed_ids:
            print(f"killed {len(killed_ids)} individuals: {killed_ids} "
                  "(summary.json.bak written)")
        else:
            print("nothing to kill: no FAILED individuals")

    report = render_report(run_dir, rules_path, args.model, verdicts, killed_ids)
    md_path = run_dir / "rule_violations.md"
    md_path.write_text(report, encoding="utf-8")

    payload = {
        "run_dir": str(run_dir),
        "rules_path": str(rules_path),
        "model": args.model,
        "backend": args.backend,
        "killed": killed_ids,
        "individuals": [
            {
                "id": v.ind_id,
                "origin": v.origin,
                "generation": v.generation,
                "cost_real": v.cost_real,
                "status": v.status,
                "passed": v.passed,
                "violations": v.violations,
                "judge_error": v.judge_error,
            }
            for v in verdicts
        ],
    }
    json_path = run_dir / "rule_violations.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    n_fail = sum(1 for v in verdicts if v.status == "FAILED")
    n_err = sum(1 for v in verdicts if v.status == "judge_error")
    print(f"FAILED: {n_fail}, judge_error: {n_err} (see {md_path})")
    print(f"JSON written to {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
