"""Append a structured review decision while preserving checkpoint history."""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiment_store import (EventLog, RunLock, atomic_json, commit_checkpoint,
    inventory, latest_checkpoint, read_json, utc_now, verify_run, seal_artifacts)
from static.scripts.add_human_tag import upsert_human_tag
from static.src.utils.human_tags import HumanTagIndex, write_individual_tags


def record_review(run_dir: Path, ids: list[int], *, reviewer: str, decision: str,
                  tag_id: str = "", scope: str = "both", title: str = "",
                  instruction: str = "", rationale: str = "", elapsed_seconds: float | None = None) -> dict:
    root = run_dir.resolve()
    if decision not in {"tag", "no_action"}:
        raise ValueError("decision must be tag or no_action")
    if decision == "tag" and (not tag_id or not instruction.strip()):
        raise ValueError("tag decisions require tag_id and instruction")
    with RunLock(root):
        verification = verify_run(root)
        if not verification["ok"]:
            raise ValueError(f"run integrity verification failed: {verification['errors']}")
        summary, path = latest_checkpoint(root)
        population = summary["population"]
        target = set(ids)
        if not target or target - {i["id"] for i in population}:
            raise ValueError("review IDs must name current population members")
        event = {"generation": summary["iteration"], "candidate_ids": sorted(target),
                 "reviewer": reviewer, "decision": decision, "tag_id": tag_id,
                 "scope": scope, "title": title, "instruction": instruction,
                 "rationale": rationale, "elapsed_seconds": elapsed_seconds,
                 "checkpoint": str(path.relative_to(root)), "recorded_at": utc_now()}
        # A scheduled review begins a new post-intervention patience window.
        # Apply the same reset to tag and no-action decisions so paired arms
        # receive identical early-stopping treatment.
        previous_stop = copy.deepcopy(summary.get("early_stopping", {}))
        validation = summary.get("validation_history") or []
        if validation:
            anchor_cost = validation[-1].get("cost")
        else:
            result = population[0].get("result") or {}
            anchor_cost = result.get("cost_real")
        summary["early_stopping"] = {
            **previous_stop,
            "best_cost": anchor_cost,
            "best_objectives": {},
            "iterations_without_improvement": 0,
        }
        event["early_stopping_reset"] = {
            "previous": previous_stop,
            "anchor_cost": anchor_cost,
            "iterations_without_improvement": 0,
        }
        # Materialize the exact tag update before logging the decision. A crash
        # between the event and checkpoint can then be recovered without creating
        # different tag timestamps or losing an authorized review.
        for ind in population:
            if ind["id"] in target and decision == "tag":
                ind["human_tags"] = upsert_human_tag(ind.get("human_tags"), tag_id=tag_id,
                    scope=scope, title=title, instruction=instruction, rationale=rationale, source=reviewer)
        event["tag_updates"] = {str(ind["id"]): copy.deepcopy(ind["human_tags"])
                                for ind in population if ind["id"] in target and decision == "tag"}
        recorded = EventLog(root).append("human_review", **event)
        summary.setdefault("human_review_rounds", []).append({**event,
            "event_seq": recorded["seq"], "event_sha256": recorded["sha256"]})
        for ind in population:
            if str(ind["id"]) in event["tag_updates"]:
                directory = root / "individuals" / f"{ind['id']:05d}"
                write_individual_tags(directory, ind["human_tags"])
                meta = read_json(directory / "result.json")
                meta["human_tags"] = copy.deepcopy(ind["human_tags"])
                atomic_json(directory / "result.json", meta)
        commit_checkpoint(root, summary)
        HumanTagIndex.from_population(root, population).save()
        seal_artifacts(root)
        return event


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--candidate-id", type=int, nargs="+", required=True)
    parser.add_argument("--reviewer", required=True)
    parser.add_argument("--decision", choices=["tag", "no_action"], required=True)
    parser.add_argument("--tag-id", default="")
    parser.add_argument("--scope", choices=["presolve", "dispatch", "both"], default="both")
    parser.add_argument("--title", default="")
    parser.add_argument("--instruction", default="")
    parser.add_argument("--rationale", default="")
    parser.add_argument("--elapsed-seconds", type=float)
    args = parser.parse_args(argv)
    result = record_review(args.run_dir, args.candidate_id, reviewer=args.reviewer,
        decision=args.decision, tag_id=args.tag_id, scope=args.scope, title=args.title,
        instruction=args.instruction, rationale=args.rationale, elapsed_seconds=args.elapsed_seconds)
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
