#!/usr/bin/env python3
"""Extract descriptive expert-guidance statistics from a V7 run directory."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

HUMAN_MARKER = "HUMAN-ON-THE-LOOP SUGGESTIONS"
CONSISTENCY_MARKER = "CONSISTENCY-FIX REQUESTS (automated checker)"
EXPERT = "expert"
ORDINARY = "ordinary"
CONSISTENCY = "consistency_only"
GENERATION_RE = re.compile(r"^=== v7 generation (\d+)/\d+ ===\s*$", re.MULTILINE)
EVAL_RE = re.compile(
    r"eval #(\d+) attempt=0 cost=([\d,]+(?:\.\d+)?|inf) usage=(True|False|None)"
)
PARENT_COST_RE = re.compile(r"CURRENT (?:PAIR )?PERFORMANCE\s+cost_real=([^\n]+)")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def digest(code: str) -> str:
    return hashlib.sha256(code.strip().encode("utf-8")).hexdigest()[:16]


def finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def parse_logged_cost(text: str) -> float | None:
    text = text.strip().replace(",", "")
    if text == "inf":
        return math.inf
    try:
        return finite_float(float(text))
    except ValueError:
        return None


def guidance_from_prompt(prompt: str) -> str:
    if HUMAN_MARKER in prompt:
        return EXPERT
    if CONSISTENCY_MARKER in prompt:
        return CONSISTENCY
    return ORDINARY


def guidance_from_origin(origin: str) -> str | None:
    if origin.startswith("human_tag_"):
        return EXPERT
    if origin.startswith("consistency_fix_"):
        return CONSISTENCY
    if origin in {"presolve_mutation", "dispatch_only_mutation"}:
        return ORDINARY
    return None


def load_individuals(run_dir: Path) -> dict[int, dict[str, Any]]:
    individuals = {}
    for result_path in (run_dir / "individuals").glob("*/result.json"):
        record = read_json(result_path)
        result = record.get("result") or {}
        record["_cost"] = finite_float(result.get("cost_real"))
        record["_presolve_digest"] = digest(result.get("presolve_code") or "")
        record["_dispatch_digest"] = digest(result.get("dispatch_code") or "")
        individuals[int(record["id"])] = record
    return individuals


def load_calls(run_dir: Path, phase: str) -> list[dict[str, Any]]:
    calls = []
    for meta_path in (run_dir / "llm_raw").glob(f"*_{phase}/meta.json"):
        meta = read_json(meta_path)
        call_dir = meta_path.parent
        prompt = (call_dir / "prompt.txt").read_text(encoding="utf-8")
        extraction_paths = list(
            (run_dir / "extracted").glob(f"{int(meta['call_id']):04d}_{phase}_*.json")
        )
        extraction = read_json(extraction_paths[0]) if len(extraction_paths) == 1 else None
        code = None
        if extraction and extraction.get("ok") and extraction.get("code_path"):
            code = (run_dir / "extracted" / extraction["code_path"]).read_text(encoding="utf-8")
        parent_match = PARENT_COST_RE.search(prompt)
        calls.append(
            {
                "call_id": int(meta["call_id"]),
                "generation": int(meta["iteration"]),
                "phase": phase,
                "group": guidance_from_prompt(prompt),
                "parent_cost_prompt": (
                    parse_logged_cost(parent_match.group(1)) if parent_match else None
                ),
                "extraction_ok": bool(extraction and extraction.get("ok")),
                "code": code,
                "code_digest": digest(code) if code is not None else None,
            }
        )
    return sorted(calls, key=lambda call: call["call_id"])


def load_direct_dispatch_evaluations(run_dir: Path) -> dict[int, dict[int, float | None]]:
    log_path = run_dir / "evolve.log"
    if not log_path.is_file():
        return {}
    text = log_path.read_text(encoding="utf-8")
    markers = list(GENERATION_RE.finditer(text))
    evaluations: dict[int, dict[int, float | None]] = collections.defaultdict(dict)
    for index, marker in enumerate(markers):
        end = markers[index + 1].start() if index + 1 < len(markers) else len(text)
        generation = int(marker.group(1))
        for match in EVAL_RE.finditer(text[marker.end() : end]):
            individual_id = int(match.group(1))
            evaluations[generation][individual_id] = parse_logged_cost(match.group(2))
    return dict(evaluations)


def exact_parent_cost(
    child: dict[str, Any] | None, individuals: dict[int, dict[str, Any]]
) -> float | None:
    if not child:
        return None
    parent_ids = list(child.get("parent_ids") or [])
    if len(parent_ids) != 1:
        return None
    parent = individuals.get(int(parent_ids[0]))
    return parent.get("_cost") if parent else None


def matching_child_for_history(
    history: dict[str, Any], individuals: dict[int, dict[str, Any]]
) -> dict[str, Any] | None:
    for attempt in history.get("attempts") or []:
        individual_id = attempt.get("individual_id")
        child = individuals.get(int(individual_id)) if individual_id is not None else None
        if (
            child
            and child.get("generation") == history.get("generation")
            and child.get("_presolve_digest") == history.get("presolve_digest")
        ):
            return child
    return None


def build_presolve_records(
    calls: list[dict[str, Any]],
    histories: list[dict[str, Any]],
    individuals: dict[int, dict[str, Any]],
    completed_generation: int,
    tolerance: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    history_by_key = {}
    for history in histories:
        key = (int(history["generation"]), history["presolve_digest"])
        if key in history_by_key:
            raise ValueError(f"duplicate presolve history key: {key}")
        history_by_key[key] = history

    records = []
    warnings = []
    for call in calls:
        if call["generation"] > completed_generation:
            continue
        history = history_by_key.get((call["generation"], call["code_digest"]))
        child = matching_child_for_history(history, individuals) if history else None
        parent_cost = exact_parent_cost(child, individuals)
        parent_source = "individual_record" if parent_cost is not None else "prompt_rounded"
        if parent_cost is None:
            parent_cost = call["parent_cost_prompt"]
        best_cost = finite_float(history.get("best_cost")) if history else None
        success = None
        outcome = "missing_outcome"
        if not call["extraction_ok"]:
            success = False
            outcome = "extraction_failed"
        elif history:
            outcome = "evaluated_block"
            if parent_cost is not None:
                success = best_cost is not None and best_cost < parent_cost - tolerance
        if call["extraction_ok"] and history is None:
            warnings.append(
                f"P call {call['call_id']} (g{call['generation']}) has no completed block"
            )
        records.append(
            {
                **{key: call[key] for key in ("call_id", "generation", "group")},
                "success": success,
                "outcome": outcome,
                "best_cost": best_cost,
                "parent_cost": parent_cost,
                "parent_cost_source": parent_source,
                "history_digest": history.get("presolve_digest") if history else None,
            }
        )

    block_records = []
    for history in histories:
        generation = int(history["generation"])
        group = guidance_from_origin(str(history.get("origin") or ""))
        if generation < 1 or generation > completed_generation or group is None:
            continue
        block_records.append(
            {
                "generation": generation,
                "group": group,
                "success": bool(history.get("learnable")),
                "presolve_digest": history["presolve_digest"],
                "threshold": history.get("threshold"),
                "best_random_gap": history.get("best_random_gap"),
            }
        )
    return records, block_records, warnings


def build_dispatch_records(
    calls: list[dict[str, Any]],
    individuals: dict[int, dict[str, Any]],
    log_evaluations: dict[int, dict[int, float | None]],
    completed_generation: int,
    tolerance: float,
) -> tuple[list[dict[str, Any]], int, list[str]]:
    child_by_code: dict[tuple[int, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for child in individuals.values():
        if child.get("origin") in {
            "dispatch_only_mutation",
            "human_tag_dispatch_mutation",
            "consistency_fix_dispatch_mutation",
        }:
            child_by_code[(int(child["generation"]), child["_dispatch_digest"])].append(child)

    log_id_by_call: dict[int, int] = {}
    warnings = []
    calls_by_generation: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    for call in calls:
        if call["generation"] <= completed_generation and call["extraction_ok"]:
            calls_by_generation[call["generation"]].append(call)
    for generation, generation_calls in calls_by_generation.items():
        generation_evals = log_evaluations.get(generation, {})
        if len(generation_calls) != len(generation_evals):
            warnings.append(
                f"D g{generation}: {len(generation_calls)} extracted calls but "
                f"{len(generation_evals)} attempt-0 evaluations"
            )
            continue
        ordered_ids = sorted(generation_evals)
        for call, individual_id in zip(generation_calls, ordered_ids, strict=True):
            log_id_by_call[call["call_id"]] = individual_id

    records = []
    recovered = 0
    for call in calls:
        if call["generation"] > completed_generation:
            continue
        matches = (
            child_by_code.get((call["generation"], call["code_digest"]), [])
            if call["code_digest"]
            else []
        )
        if len(matches) > 1:
            warnings.append(f"D call {call['call_id']} has ambiguous individual matches")
        child = matches[0] if len(matches) == 1 else None
        log_id = log_id_by_call.get(call["call_id"])
        log_cost = log_evaluations.get(call["generation"], {}).get(log_id)
        cost = child.get("_cost") if child else log_cost
        outcome_source = "individual_record" if child else "evolve_log"
        if child is None and log_id is not None:
            recovered += 1
        parent_cost = exact_parent_cost(child, individuals)
        parent_source = "individual_record" if parent_cost is not None else "prompt_rounded"
        if parent_cost is None:
            parent_cost = call["parent_cost_prompt"]
        success = None
        outcome = "missing_outcome"
        if not call["extraction_ok"]:
            success = False
            outcome = "extraction_failed"
        elif child is not None or log_id is not None:
            outcome = "evaluated"
            if parent_cost is not None:
                success = cost is not None and cost < parent_cost - tolerance
        records.append(
            {
                **{key: call[key] for key in ("call_id", "generation", "group")},
                "success": success,
                "outcome": outcome,
                "cost": cost,
                "parent_cost": parent_cost,
                "parent_cost_source": parent_source,
                "individual_id": child.get("id") if child else log_id,
                "outcome_source": outcome_source,
            }
        )
    return records, recovered, warnings


def rate(records: list[dict[str, Any]], group: str) -> dict[str, Any]:
    selected = [record for record in records if record["group"] == group and record["success"] is not None]
    numerator = sum(bool(record["success"]) for record in selected)
    denominator = len(selected)
    return {
        "numerator": numerator,
        "denominator": denominator,
        "probability": numerator / denominator if denominator else None,
    }


def comparison(records: list[dict[str, Any]]) -> dict[str, Any]:
    expert = rate(records, EXPERT)
    ordinary = rate(records, ORDINARY)
    probabilities = [expert["probability"], ordinary["probability"]]
    return {
        "E": expert,
        "not_E": ordinary,
        "difference": (
            probabilities[0] - probabilities[1] if all(value is not None for value in probabilities) else None
        ),
    }


def actual_selection(records: list[dict[str, Any]]) -> dict[str, Any]:
    counts = collections.Counter(record["group"] for record in records)
    denominator = sum(counts.values())
    return {
        "numerator": counts[EXPERT],
        "denominator": denominator,
        "probability": counts[EXPERT] / denominator if denominator else None,
        "ordinary_n": counts[ORDINARY],
        "consistency_only_n": counts[CONSISTENCY],
    }


def generation_breakdown(
    p_records: list[dict[str, Any]],
    d_records: list[dict[str, Any]],
    q_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    generations = sorted(
        {record["generation"] for record in [*p_records, *d_records, *q_records]}
    )
    return [
        {
            "generation": generation,
            "p": comparison([r for r in p_records if r["generation"] == generation]),
            "r": comparison([r for r in d_records if r["generation"] == generation]),
            "q": comparison([r for r in q_records if r["generation"] == generation]),
            "mu_E_presolve": actual_selection(
                [r for r in p_records if r["generation"] == generation]
            ),
            "mu_E_dispatch": actual_selection(
                [r for r in d_records if r["generation"] == generation]
            ),
        }
        for generation in generations
    ]


def extract(run_dir: Path, completed_generation: int | None = None) -> dict[str, Any]:
    summary = read_json(run_dir / "summary.json")
    if completed_generation is None:
        completed_generation = int(summary.get("iteration", 0))
    tolerance = float((summary.get("config") or {}).get("early_stop_tol", 0.0))
    individuals = load_individuals(run_dir)
    histories = read_json(run_dir / "presolve_history.json")
    p_calls = load_calls(run_dir, "presolve_mutate")
    d_calls = load_calls(run_dir, "dispatch_mutate")
    p_records, q_records, p_warnings = build_presolve_records(
        p_calls, histories, individuals, completed_generation, tolerance
    )
    d_records, recovered_d, d_warnings = build_dispatch_records(
        d_calls,
        individuals,
        load_direct_dispatch_evaluations(run_dir),
        completed_generation,
        tolerance,
    )

    overwritten = []
    for history in histories:
        if (
            int(history["generation"]) >= 1
            and int(history["generation"]) <= completed_generation
            and matching_child_for_history(history, individuals) is None
        ):
            overwritten.append(
                {
                    "generation": int(history["generation"]),
                    "presolve_digest": history["presolve_digest"],
                }
            )

    pending_calls = [
        {"phase": call["phase"], "call_id": call["call_id"], "generation": call["generation"]}
        for call in [*p_calls, *d_calls]
        if call["generation"] > completed_generation
    ]
    q_thresholds = sorted(
        {float(record["threshold"]) for record in q_records if record["threshold"] is not None}
    )
    p = comparison(p_records)
    r = comparison(d_records)
    q = comparison(q_records)
    result = {
        "run_dir": str(run_dir),
        "scope": {
            "completed_generation": completed_generation,
            "improvement_tolerance": tolerance,
            "contrast": "direct human-tag mutations versus ordinary mutations; consistency-only excluded",
            "p_unit": "completed P mutation calls; extraction failures count as unsuccessful",
            "r_unit": "direct D-only mutation calls; extraction failures count as unsuccessful",
            "q_unit": "P blocks with a completed adaptation and learnability verdict",
            "success_p_r": "finite evaluated cost strictly below the reference parent cost",
            "success_q_s": "stored learnable verdict using the recorded fixed-block threshold",
            "s_definition": "same as q: fixed-target direction hit rate",
            "q_thresholds": q_thresholds,
        },
        "success_rates": {"p": p, "r": r, "q": q},
        "direction_hit_rate": {"definition": "s=q", "E": q["E"], "not_E": q["not_E"], "difference": q["difference"]},
        "sampling": {
            "presolve": {
                "mu_E": actual_selection(p_records),
                "mu_0": None,
                "delta_mu": None,
            },
            "dispatch": {
                "mu_E": actual_selection(d_records),
                "mu_0": None,
                "delta_mu": None,
            },
            "reason_mu_0_unavailable": (
                "The run does not preserve complete per-generation parent snapshots and "
                "counterfactual tournament-selection probabilities."
            ),
            "mu_E_denominator": "all completed direct calls, including consistency-only calls",
        },
        "integrity": {
            "generation_stats_n": len(summary.get("generation_stats") or []),
            "individual_records_n": len(individuals),
            "presolve_history_blocks_n": len(histories),
            "p_records_n": len(p_records),
            "d_records_n": len(d_records),
            "q_records_n": len(q_records),
            "p_extraction_failures_n": sum(r["outcome"] == "extraction_failed" for r in p_records),
            "d_extraction_failures_n": sum(r["outcome"] == "extraction_failed" for r in d_records),
            "p_missing_outcomes_n": sum(r["success"] is None for r in p_records),
            "d_missing_outcomes_n": sum(r["success"] is None for r in d_records),
            "d_outcomes_recovered_from_log_n": recovered_d,
            "history_blocks_without_matching_individual": overwritten,
            "pending_calls_after_completed_generation": pending_calls,
            "warnings": [*p_warnings, *d_warnings],
        },
        "by_generation": generation_breakdown(p_records, d_records, q_records),
        "interpretation": [
            "E and not-E are within-run descriptive groups, not a no-expert counterfactual.",
            "Human tags alter both parent allocation and generation prompts; conditional rates include both effects.",
        ],
    }
    return result


def format_rate(value: dict[str, Any]) -> str:
    probability = value["probability"]
    probability_text = "NA" if probability is None else f"{100 * probability:.2f}%"
    return f"{value['numerator']}/{value['denominator']} ({probability_text})"


def format_difference(value: float | None) -> str:
    return "NA" if value is None else f"{100 * value:+.2f} pp"


def render_markdown(result: dict[str, Any]) -> str:
    scope = result["scope"]
    rates = result["success_rates"]
    lines = [
        "# Evolve T4 expert-guidance statistics",
        "",
        f"Run: `{result['run_dir']}`; completed generations: 0–{scope['completed_generation']}.",
        "",
        "E means a direct human-tag mutation. The ordinary group excludes initialization and consistency-only mutations. p/r require finite cost strictly below the reference parent; q/s use the stored learnability verdict.",
        "",
        "| Metric | E successes/attempts | Ordinary successes/attempts | Difference |",
        "|---|---:|---:|---:|",
    ]
    for name in ("p", "r", "q"):
        item = rates[name]
        lines.append(
            f"| {name} | {format_rate(item['E'])} | {format_rate(item['not_E'])} | {format_difference(item['difference'])} |"
        )
    hit = result["direction_hit_rate"]
    lines.append(
        f"| s (= q) | {format_rate(hit['E'])} | {format_rate(hit['not_E'])} | {format_difference(hit['difference'])} |"
    )
    lines.extend(
        [
            "",
            "Actual expert selection share (mu_E); mu_0 and delta_mu are not recoverable from this run.",
            "",
            "| Branch | Expert calls / all direct calls | mu_E |",
            "|---|---:|---:|",
        ]
    )
    for branch, label in (("presolve", "P"), ("dispatch", "D-only")):
        value = result["sampling"][branch]["mu_E"]
        lines.append(f"| {label} | {value['numerator']}/{value['denominator']} | {100 * value['probability']:.2f}% |")
    integrity = result["integrity"]
    lines.extend(
        [
            "",
            "Data notes:",
            f"- P extraction failures counted as p failures: {integrity['p_extraction_failures_n']}; D extraction failures: {integrity['d_extraction_failures_n']}.",
            f"- D outcomes recovered from evolve.log after individual files were overwritten: {integrity['d_outcomes_recovered_from_log_n']}.",
            f"- P history blocks without matching surviving individual files: {len(integrity['history_blocks_without_matching_individual'])}.",
            f"- Later incomplete direct calls excluded: {len(integrity['pending_calls_after_completed_generation'])}.",
            "- These are descriptive within-run contrasts, not causal estimates; expert tags also modify prompts.",
        ]
    )
    if integrity["warnings"]:
        lines.append(f"- Warnings: {len(integrity['warnings'])}; inspect JSON for details.")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--completed-generation", type=int)
    parser.add_argument("--json", dest="json_path", type=Path, help="also write full JSON results")
    args = parser.parse_args()
    result = extract(args.run_dir, args.completed_generation)
    print(render_markdown(result), end="")
    if args.json_path:
        args.json_path.parent.mkdir(parents=True, exist_ok=True)
        args.json_path.write_text(
            json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
