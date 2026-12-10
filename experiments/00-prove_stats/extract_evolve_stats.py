#!/usr/bin/env python3
"""Extract T2/T3 search statistics from AlphaFulfill managed runs.

This reads run archives only.  Test-set retention and cost summaries can be
added later with the files emitted by ``evaluate_candidates.py``.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUNS = ROOT / "results/02-design/R-two-stage-search"
DEFAULT_OUT = Path(__file__).resolve().parent / "output"


def read(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def number(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def run_dirs(root: Path):
    for summary in sorted(root.rglob("summary.json")):
        d = summary.parent
        if (d / "manifest.json").is_file():
            yield d


def label_arm(path: Path, manifest: dict) -> str:
    raw = str(manifest.get("arguments", {}).get("arm", "")).lower()
    return "whole-policy" if "free-policy" in raw or "whole" in raw else "two-stage"


def config_signature(manifest: dict, summary: dict) -> str:
    args = manifest.get("arguments", {}) or {}
    cfg = summary.get("config", {}) or {}
    keys = ("train_instances_dir", "n_instances", "pop_size", "n_presolve_init",
            "min_presolve_methods", "presolve_offspring", "dispatch_offspring",
            "dispatch_adapt_batch_size", "elite_size", "max_iters", "max_api_calls",
            "temperature", "max_tokens", "reasoning_effort", "thinking_budget", "eval_seeds",
            "presolve_dispatch_context")
    return json.dumps({k: args.get(k, cfg.get(k)) for k in keys}, sort_keys=True, separators=(",", ":"))


def candidate_info(run_dir: Path):
    out = {}
    for f in sorted((run_dir / "individuals").glob("*/result.json")):
        d = read(f, {}) or {}
        result = d.get("result") or d
        ident = d.get("id")
        if ident is None:
            continue
        cost = number(result.get("cost_real", result.get("cost")))
        out[int(ident)] = {
            "id": int(ident), "generation": d.get("generation"),
            "origin": d.get("origin"), "parent_ids": d.get("parent_ids", []),
            "dispatch_attempt": d.get("dispatch_attempt"), "train_cost": cost,
            "error": result.get("error"),
            "source_call_ids_by_code": d.get("source_call_ids_by_code", {}),
            "code_provenance": d.get("code_provenance", {}),
        }
    return out


def extract_one(run_dir: Path, threshold: float | None):
    manifest = read(run_dir / "manifest.json", {}) or {}
    summary = read(run_dir / "summary.json", {}) or {}
    status = read(run_dir / "status.json", {}) or {}
    args = manifest.get("arguments", {})
    config = summary.get("config", {})
    model = args.get("model") or config.get("model") or "unknown"
    arm = label_arm(run_dir, manifest)
    signature = config_signature(manifest, summary)
    people = candidate_info(run_dir)
    errors = {i for i, x in people.items() if x["error"] or x["train_cost"] is None}

    # Count actual request records, preserving failed/empty calls in the denominator.
    call_rows = []
    for meta_path in (run_dir / "llm_raw").glob("*/meta.json"):
        m = read(meta_path, {}) or {}
        try:
            cid = int(m["call_id"])
        except (KeyError, TypeError, ValueError):
            continue
        call_rows.append({"call_id": cid, "phase": m.get("phase", ""),
                          "status": m.get("status", ""), "iteration": m.get("iteration")})
    call_rows.sort(key=lambda x: x["call_id"])
    call_by_id = {x["call_id"]: x for x in call_rows}

    # r: each dispatch mutation request is an attempt, including failed requests.
    r_calls = [c for c in call_rows if c["phase"] == "dispatch_mutate"]
    r_success = set()
    for ident, p in people.items():
        if p["origin"] != "dispatch_only_mutation" or p["train_cost"] is None:
            continue
        src = p["source_call_ids_by_code"].get("dispatch", [])
        call_id = src[0] if src else (p.get("code_provenance", {}).get("dispatch") or {}).get("call_id")
        parents = [people.get(int(i)) for i in p["parent_ids"]]
        parent_costs = [x["train_cost"] for x in parents if x and x["train_cost"] is not None]
        if call_id is not None and parent_costs and p["train_cost"] < min(parent_costs):
            r_success.add(int(call_id))

    # p and q: a presolve proposal is one history block; its adapted dispatches
    # are compared with the recorded parent (baseline for initialization).
    histories = summary.get("presolve_history", []) or []
    p_attempts = p_success = q_blocks = q_success = 0
    block_rows = []
    for block_index, h in enumerate(histories):
        attempts = h.get("attempts") or []
        ids = [int(a["individual_id"]) for a in attempts if a.get("individual_id") is not None]
        candidates = [people[i] for i in ids if i in people]
        origin = str(h.get("origin", ""))
        parent_costs = []
        for c in candidates:
            for pid in c["parent_ids"]:
                par = people.get(int(pid))
                if par and par["train_cost"] is not None:
                    parent_costs.append(par["train_cost"])
        if not parent_costs and (origin.startswith("init_") or h.get("parent_digest") is None):
            baseline = people.get(1)
            if baseline and baseline["train_cost"] is not None:
                parent_costs = [baseline["train_cost"]]
        parent = min(parent_costs) if parent_costs else None
        attempt_costs = [people[i]["train_cost"] for i in ids
                         if i in people and people[i]["train_cost"] is not None]
        n = max(len(attempts), len(ids))
        improved = bool(parent is not None and any(c < parent for c in attempt_costs))
        p_attempts += 1
        p_success += int(improved)
        q_blocks += 1
        block_good = bool(threshold is not None and any(c <= threshold for c in attempt_costs))
        q_success += int(block_good)
        linked_call_ids=set()
        for c in candidates:
            for stage_ids in (c.get("source_call_ids_by_code") or {}).values():
                linked_call_ids.update(int(x) for x in (stage_ids or []))
            for provenance in (c.get("code_provenance") or {}).values():
                if provenance and provenance.get("call_id") is not None:
                    linked_call_ids.add(int(provenance["call_id"]))
        block_rows.append({"run_dir": str(run_dir), "model": model, "arm": arm,
                           "block_index": block_index, "generation": h.get("generation"),
                           "origin": origin, "candidate_ids": ids,
                           "linked_api_call_ids": sorted(linked_call_ids),
                           "linked_api_call_count_lower_bound": len(linked_call_ids),
                           "parent_train_cost": parent, "candidate_costs": attempt_costs,
                           "improved_vs_parent": improved,
                           "good_threshold": threshold, "good_block": block_good,
                           "dispatch_adapt_attempts": n})

    # Whole-policy one-call success; successful generated/evaluated candidate
    # is linked to its producing source call ID. Failed calls remain denominator.
    whole_phases = {"whole_init", "whole_mutate"}
    whole_calls = [c for c in call_rows if c["phase"] in whole_phases]
    whole_success_ids = set()
    for p in people.values():
        if p["train_cost"] is None:
            continue
        ids = p["source_call_ids_by_code"].get("dispatch", [])
        prov = p.get("code_provenance", {}).get("dispatch") or {}
        if not ids and prov.get("call_id") is not None:
            ids = [prov["call_id"]]
        for cid in ids:
            if threshold is not None and p["train_cost"] <= threshold:
                whole_success_ids.add(int(cid))

    return {
        "run_dir": str(run_dir), "run_name": run_dir.name, "model": model, "arm": arm,
        "prompt_arm": args.get("arm") or manifest.get("metadata", {}).get("arm"),
        "config_signature": signature,
        "status": status.get("state", "unknown"),
        "replicate_id": args.get("run_name") or run_dir.name,
        "train_instance_count": args.get("n_instances"),
        "api_calls_manifest": summary.get("api_calls"),
        "api_calls_archived": len(call_rows),
        "p_numerator": p_success, "p_denominator": p_attempts,
        "p_rate": p_success / p_attempts if p_attempts else None,
        "r_numerator": len(r_success), "r_denominator": len(r_calls),
        "r_rate": len(r_success) / len(r_calls) if r_calls else None,
        "q_searchblock_numerator": q_success, "q_searchblock_denominator": q_blocks,
        "q_searchblock_rate": q_success / q_blocks if q_blocks and threshold is not None else None,
        "q_searchblock_threshold": threshold,
        "retention_rate": None, "retention_numerator": None, "retention_denominator": 0,
        "retention_status": "requires per-generation held-out costs and retained/discarded membership",
        "whole_q_numerator": len(whole_success_ids), "whole_q_denominator": len(whole_calls),
        "whole_q_rate": len(whole_success_ids) / len(whole_calls) if whole_calls and threshold is not None else None,
        "whole_q_threshold": threshold,
        "whole_api_calls": len(whole_calls),
        "two_stage_api_calls": len(call_rows),
        "call_rows": call_rows, "people": people, "blocks": block_rows,
        "early_stopping": summary.get("early_stopping"),
    }


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        path.write_text("", encoding="utf-8"); return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--good-cost-threshold", type=float, default=None,
                    help="uniform target cost; required to compute threshold-based q/Q")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    runs = [extract_one(d, args.good_cost_threshold) for d in run_dirs(args.runs_dir)]
    scalar_keys = [k for k, v in runs[0].items() if k not in {"call_rows", "people", "blocks", "early_stopping"}] if runs else []
    write_csv(args.out_dir / "run_metrics.csv", [{k: r.get(k) for k in scalar_keys} for r in runs])
    write_csv(args.out_dir / "presolve_blocks.csv", [b for r in runs for b in r["blocks"]])
    calls = []
    for r in runs:
        calls.extend({"run_dir": r["run_dir"], "model": r["model"], "arm": r["arm"], **c}
                     for c in r["call_rows"])
    write_csv(args.out_dir / "api_calls.csv", calls)
    candidate_rows = []
    for r in runs:
        for p in r["people"].values():
            candidate_rows.append({"run_dir": r["run_dir"], "model": r["model"],
                                   "arm": r["arm"], "prompt_arm": r["prompt_arm"],
                                   "config_signature": r["config_signature"],
                                   "status": r["status"], **p})
    write_csv(args.out_dir / "candidate_roster.csv", candidate_rows)
    # Group only by exact model and arm label. Trajectories, not within-run
    # offspring, are the denominator for fixed-budget discovery probabilities.
    grouped = defaultdict(list)
    for r in runs:
        grouped[(r["model"], r["arm"], r["prompt_arm"], r["config_signature"])].append(r)
    aggregate = []
    for (model, arm, prompt_arm, signature), group in sorted(grouped.items(),key=lambda x:tuple(str(y) for y in x[0])):
        aggregate.append({"model": model, "arm": arm, "prompt_arm": prompt_arm, "config_signature": signature, "trajectory_count": len(group),
                          "p_success_blocks": sum(r["p_numerator"] for r in group),
                          "p_total_blocks": sum(r["p_denominator"] for r in group),
                          "p_rate": (sum(r["p_numerator"] for r in group) / sum(r["p_denominator"] for r in group)) if sum(r["p_denominator"] for r in group) else None,
                          "r_success_calls": sum(r["r_numerator"] for r in group),
                          "r_total_calls": sum(r["r_denominator"] for r in group),
                          "r_rate": (sum(r["r_numerator"] for r in group) / sum(r["r_denominator"] for r in group)) if sum(r["r_denominator"] for r in group) else None,
                          "q_success_blocks": sum(r["q_searchblock_numerator"] for r in group),
                          "q_total_blocks": sum(r["q_searchblock_denominator"] for r in group),
                          "q_rate": (sum(r["q_searchblock_numerator"] for r in group) / sum(r["q_searchblock_denominator"] for r in group)) if args.good_cost_threshold is not None and sum(r["q_searchblock_denominator"] for r in group) else None,
                          "whole_q_success_calls": sum(r["whole_q_numerator"] for r in group),
                          "whole_q_total_calls": sum(r["whole_q_denominator"] for r in group),
                          "whole_q_rate": (sum(r["whole_q_numerator"] for r in group) / sum(r["whole_q_denominator"] for r in group)) if args.good_cost_threshold is not None and sum(r["whole_q_denominator"] for r in group) else None,
                          "retention_success_rounds": None, "retention_total_rounds": 0,
                          "retention_rate": None})
    write_csv(args.out_dir / "arm_metrics.csv", aggregate)
    (args.out_dir / "candidate_roster.json").write_text(json.dumps(candidate_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"runs={len(runs)} candidates={len(candidate_rows)} output={args.out_dir}")


if __name__ == "__main__":
    main()
