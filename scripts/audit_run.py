"""Summarize one V7 run without mistaking a baseline fallback for a new policy.

Reads only run artifacts; does not call an API or modify a run directory.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def audit(run_dir: Path) -> dict:
    summary_path = run_dir / "summary.json"
    if not summary_path.is_file() and not (run_dir / "manifest.json").is_file():
        raise FileNotFoundError(f"missing {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    log_path = run_dir / "llm_log.json"
    calls = json.loads(log_path.read_text(encoding="utf-8")) if log_path.is_file() else []
    if not isinstance(calls, list):
        raise ValueError(f"expected a list in {log_path}")

    evaluated = []
    for path in sorted((run_dir / "individuals").glob("*/result.json")):
        item = json.loads(path.read_text(encoding="utf-8"))
        if item.get("origin") == "baseline":
            continue
        result = item.get("result") or {}
        cost = result.get("cost_real")
        if isinstance(cost, (int, float)) and math.isfinite(cost) and not result.get("error"):
            evaluated.append({
                "id": item.get("id"),
                "origin": item.get("origin"),
                "cost_real": cost,
                "usage_passed": bool(result.get("usage_passed")),
            })

    population = summary.get("population") or []
    survivors = [
        {"id": item.get("id"), "origin": item.get("origin")}
        for item in population if item.get("origin") != "baseline"
    ]
    llm_errors = [
        {"call_id": item.get("call_id"), "phase": item.get("phase"), "error": item.get("error")}
        for item in calls if item.get("error")
    ]
    generation_transport = list((run_dir / "llm_raw").glob("*/transport.jsonl"))
    checker_transport = list((run_dir / "checker_calls").glob("*/*/transport.jsonl"))
    http_attempts = 0
    tokens = {}
    unknown_usage = 0
    for path in generation_transport + checker_transport:
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        http_attempts += sum(r["type"] == "http_started" for r in records)
        known = 0
        for record in records:
            usage = record.get("usage") or {}
            if usage:
                known += 1
            for key, value in usage.items():
                if isinstance(value, (float, int)):
                    tokens[key] = tokens.get(key, 0) + value
        unknown_usage += max(0, sum(r["type"] == "http_started" for r in records) - known)
    raw_calls = [json.loads(p.read_text(encoding="utf-8")) for p in (run_dir / "llm_raw").glob("*/meta.json")]
    return {
        "accounting": {"generation_reservations": len(raw_calls),
                       "checker_batches": len(list((run_dir / "checker_calls").glob("*/*/meta.json"))),
                       "http_attempts": http_attempts, "reported_usage": tokens,
                       "http_attempts_without_reported_usage": unknown_usage,
                       "billing": "provider-reported tokens only; unreported usage/currency costs remain unknown"},
        "incomplete_generation_calls": [r["call_id"] for r in raw_calls if r.get("status") == "reserved"],
        "run_dir": str(run_dir.resolve()),
        "model": (summary.get("config") or {}).get("model"),
        "api_calls": summary.get("api_calls"),
        "logged_llm_calls": len(calls),
        "llm_errors": llm_errors,
        "generated_evaluated_count": len(evaluated),
        "generated_evaluated": evaluated,
        "accepted_generated_count": len(survivors),
        "accepted_generated": survivors,
        "validation_records": len(summary.get("validation_history") or []),
        "presolve_verdicts": len(summary.get("presolve_history") or []),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--require-generated-eval", action="store_true")
    parser.add_argument("--require-accepted", action="store_true")
    parser.add_argument("--out", type=Path, help="optional JSON report path")
    args = parser.parse_args()

    report = audit(args.run_dir)
    rendered = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    print(rendered, end="")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    if args.require_generated_eval and not report["generated_evaluated_count"]:
        return 1
    if args.require_accepted and not report["accepted_generated_count"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
