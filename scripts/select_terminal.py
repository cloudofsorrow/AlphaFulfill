"""Select one policy per run using only an explicitly supplied validation panel."""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiment_store import (ManagedRun, RunLock, append_jsonl, assert_disjoint,
    atomic_json, capture_console, latest_checkpoint, panel_fingerprint, read_json,
    sha256, snapshot_panel, text_hash, verify_events, verify_run)
from static.src.evolve_v7.evaluator import PresolveCache, evaluate_pair
from static.src.evolve_v7.run_eoh_v7 import _load_instances_from_dir
from static.src.evolve_free.policy import evaluate_policy


def candidate_pool(root: Path, pool: str = "generation_bests_final") -> tuple[list[dict], dict]:
    allowed = {"generation_bests_final", "last3", "survivors", "final"}
    if pool not in allowed:
        raise ValueError(f"pool must be one of {sorted(allowed)}")
    summary, checkpoint = latest_checkpoint(root)
    candidates = {}
    contributing = []
    if pool in {"generation_bests_final", "last3", "survivors"} and (root / "checkpoints").is_dir():
        commits = [e["payload"] for e in verify_events(root)
                   if e["type"] == "checkpoint_committed" and e["payload"].get("phase") == "generation_complete"]
        # A generation can have several commits (resume, human review).  Its
        # last completed population is the sole source for that generation.
        by_generation = {commit["iteration"]: commit for commit in commits}
        if pool == "last3":
            # A generation can have several commits (resume, human review).
            # Use its last completed population, then take three distinct generations.
            commits = [by_generation[g] for g in sorted(by_generation)[-3:]]
        elif pool == "generation_bests_final":
            commits = [by_generation[g] for g in sorted(by_generation)]
        for commit in commits:
            path = root / commit["path"]
            if sha256(path) != commit["sha256"]:
                raise ValueError(f"checkpoint changed: {path}")
            contributing.append({"iteration": commit["iteration"], "path": commit["path"],
                                 "sha256": commit["sha256"]})
            population = read_json(path)["population"]
            if pool == "generation_bests_final":
                viable = [ind for ind in population
                          if isinstance((ind.get("result") or {}).get("cost_real"), (int, float))
                          and math.isfinite(ind["result"]["cost_real"])
                          and not ind["result"].get("error")]
                if viable:
                    # Tie-breaking is fixed so that the historical pool is
                    # reproducible from immutable checkpoints.
                    best = min(viable, key=lambda ind: (ind["result"]["cost_real"], ind["id"]))
                    candidates[best["id"]] = best
            else:
                for ind in population:
                    candidates[ind["id"]] = ind
        if pool == "generation_bests_final":
            # Keep every survivor from the final completed population, even
            # when it was never a generation-best individual.
            for ind in summary["population"]:
                candidates[ind["id"]] = ind
    else:
        candidates = {i["id"]: i for i in summary["population"]}
        contributing.append({"iteration": summary["iteration"],
                             "path": str(checkpoint.relative_to(root)), "sha256": sha256(checkpoint)})
    valid = []
    for ind in sorted(candidates.values(), key=lambda row: row["id"]):
        result = ind.get("result") or {}
        cost = result.get("cost_real")
        if isinstance(cost, (int, float)) and math.isfinite(cost) and not result.get("error"):
            valid.append(ind)
    return valid, {"path": str(checkpoint.relative_to(root)), "sha256": sha256(checkpoint),
                   "pool": pool, "generations": sorted({c["iteration"] for c in contributing}),
                   "population_checkpoints": contributing}


def select_runs(run_dirs: list[Path], val_dir: Path, seeds: list[int], out: Path,
                *, pool: str = "generation_bests_final", timeout: float = 300.0,
                external_validation: bool = False) -> dict:
    allowed = {"generation_bests_final", "last3", "survivors", "final"}
    if timeout <= 0 or pool not in allowed:
        raise ValueError("timeout must be positive and pool must be valid")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("provide a nonempty list of distinct simulation seeds")
    roots = [p.resolve() for p in run_dirs]
    if len(roots) != len(set(roots)):
        raise ValueError("duplicate run directories")
    out = out.resolve()
    artifacts = out.with_suffix(".artifacts")
    if out.exists() or artifacts.exists():
        raise FileExistsError(f"selection output already exists: {out} / {artifacts}")
    artifacts.mkdir(parents=True)
    with RunLock(artifacts):
        store = ManagedRun(artifacts)
        arguments = {"run_dirs": [str(p) for p in roots], "val_dir": str(val_dir.resolve()),
                     "seeds": seeds, "pool": pool, "timeout": timeout,
                     "external_validation": external_validation,
                     "selection_rule": "minimum arithmetic mean cost over all instance/seed pairs; tie: smallest individual ID"}
        store.initialize(arguments, kind="terminal_selection")
        store.start(arguments)
        try:
            with capture_console(store.attempt / "console.log"):
                panels = {"validation": snapshot_panel(val_dir, artifacts / "inputs" / "validation")}
                atomic_json(artifacts / "inputs.json", {"panels": panels}, exclusive=True)
                store.events.append("inputs_snapshotted", sha256=sha256(artifacts / "inputs.json"), panels=panels)
                instances = _load_instances_from_dir(artifacts / "inputs" / "validation")
                results = []
                for run_index, root in enumerate(roots):
                    # Snapshot the eligible policies while the search is stopped.
                    with RunLock(root):
                        managed = (root / "manifest.json").is_file()
                        if managed:
                            report = verify_run(root)
                            if not report["ok"]:
                                raise ValueError(f"source run failed verification: {report['errors']}")
                            if read_json(root / "status.json")["state"] != "completed":
                                raise ValueError(f"source search is not completed: {root}")
                            run_id = read_json(root / "manifest.json")["run_id"]
                            search_mode = read_json(root / "manifest.json").get("metadata", {}).get("search_mode", "v7")
                            source_validation = root / "inputs" / "validation"
                            if source_validation.is_dir():
                                if panel_fingerprint(source_validation) != panels["validation"]:
                                    raise ValueError(f"validation panel differs from source search: {root}")
                            elif not external_validation:
                                raise ValueError(f"source run has no validation panel: {root}; "
                                                 "pass --external-validation only for an explicitly approved panel")
                            assert_disjoint(root / "inputs" / "train", artifacts / "inputs" / "validation")
                        else:
                            run_id = f"legacy_{run_index:03d}_{text_hash(str(root))[:12]}"
                            search_mode = "v7"
                        candidates, checkpoint = candidate_pool(root, pool)
                        source = {"run_dir": str(root), "run_id": run_id,
                                  "managed": managed, "search_mode": search_mode, "checkpoint": checkpoint,
                                  "manifest_sha256": sha256(root / "manifest.json") if managed else None}
                        copied = artifacts / "candidates" / run_id
                        copied.mkdir(parents=True)
                        for ind in candidates:
                            directory = copied / f"{ind['id']:05d}"
                            directory.mkdir()
                            (directory / "presolve.py").write_text(ind["presolve_code"], encoding="utf-8")
                            (directory / "dispatch.py").write_text(ind["dispatch_code"], encoding="utf-8")
                            atomic_json(directory / "source.json", {**source, "individual": ind}, exclusive=True)
                    store.events.append("selection_candidates_locked", source=source,
                                        candidate_ids=[i["id"] for i in candidates])
                    cache = PresolveCache(artifacts / "cache" / run_id)
                    scores = []
                    for ind in candidates:
                        directory = copied / f"{ind['id']:05d}"
                        values = []
                        failures = []
                        for index, instance in enumerate(instances):
                            for seed in seeds:
                                try:
                                    if search_mode == "free_policy":
                                        result = evaluate_policy(ind["dispatch_code"], [instance], [seed],
                                            name=f"terminal_{ind['id']}", timeout_seconds=timeout,
                                            trace_path=directory / "evaluations.jsonl")
                                    else:
                                        result = evaluate_pair(ind["presolve_code"], ind["dispatch_code"],
                                            [instance], [seed], name=f"terminal_{ind['id']}", cache=cache,
                                            run_counterfactuals=False, timeout_seconds=timeout,
                                            trace_path=directory / "evaluations.jsonl")
                                except Exception as exc:
                                    failure = {"instance_index": index, "seed": seed,
                                               "error": f"{type(exc).__name__}: {exc}"}
                                    failures.append(failure)
                                    append_jsonl(artifacts / "seed_results.jsonl", {
                                        "run_id": run_id, "individual_id": ind["id"],
                                        **failure, "cost": None})
                                    continue
                                cost = result.cost_real
                                error = result.error or ("nonfinite validation cost" if not math.isfinite(cost) else None)
                                row = {"run_id": run_id, "individual_id": ind["id"],
                                       "instance_index": index, "instance": instance.meta.get("name", str(index)),
                                       "seed": seed, "cost": cost, "error": error,
                                       "metrics": {k: v for k, v in asdict(result).items()
                                                   if k not in {"presolve_code", "dispatch_code"}}}
                                append_jsonl(artifacts / "seed_results.jsonl", row)
                                if error:
                                    failures.append({"instance_index": index, "seed": seed, "error": error})
                                else:
                                    values.append(cost)
                        score = {"individual_id": ind["id"], "origin": ind["origin"],
                                 "valid": not failures and len(values) == len(instances) * len(seeds),
                                 "mean_validation_cost": statistics.fmean(values) if values and not failures else None,
                                 "failures": failures,
                                 "presolve_sha256": sha256(directory / "presolve.py"),
                                 "dispatch_sha256": sha256(directory / "dispatch.py"),
                                 "policy_dir": str(directory)}
                        scores.append(score)
                        atomic_json(directory / "validation.json", score, exclusive=True)
                        store.events.append("terminal_candidate_evaluated", run_id=run_id, **score)
                        print(f"{run_id} individual={ind['id']} mean={score['mean_validation_cost']} failures={len(failures)}", flush=True)
                    eligible = [s for s in scores if s["valid"]]
                    winner = min(eligible, key=lambda s: (s["mean_validation_cost"], s["individual_id"])) if eligible else None
                    results.append({**source, "selected_id": winner["individual_id"] if winner else None,
                                    "selected": winner, "candidates": scores,
                                    "failure_reason": None if winner else "no candidate passed every validation evaluation"})
                report = {"schema_version": 1, "selection_id": read_json(artifacts / "manifest.json")["run_id"],
                          "rule": arguments["selection_rule"], "pool": pool, "seeds": seeds,
                          "validation_panel": panels["validation"], "external_validation": external_validation,
                          "artifacts_dir": str(artifacts),
                          "runs": results, "ok": bool(results) and all(r["selected_id"] is not None for r in results)}
                atomic_json(out, report, exclusive=True)
                store.events.append("selection_locked", path=str(out), sha256=sha256(out))
            store.finish("completed" if report["ok"] else "failed")
            return report
        except BaseException as exc:
            store.finish("failed", error=f"{type(exc).__name__}: {exc}")
            raise


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--val-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pool", choices=["generation_bests_final", "last3", "survivors", "final"],
                        default="generation_bests_final",
                        help="generation_bests_final (default): training-best individual from every completed "
                             "generation plus the final complete population; last3: final three generations; "
                             "survivors: all historical survivors; final: final population")
    parser.add_argument("--external-validation", action="store_true",
                        help="allow an explicitly supplied, train-disjoint panel when the source has no validation panel")
    parser.add_argument("--timeout-seconds", type=float, default=300.0)
    args = parser.parse_args(argv)
    report = select_runs(args.run_dirs, args.val_dir, args.seeds, args.out,
                         pool=args.pool, timeout=args.timeout_seconds,
                         external_validation=args.external_validation)
    print(f"selection locked: {args.out}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
