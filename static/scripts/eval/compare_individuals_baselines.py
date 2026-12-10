#!/usr/bin/env python3
"""Fair, reusable comparison of arbitrary v7 individuals and paper baselines.

For every algorithm-instance pair the program performs offline construction
exactly once, then evaluates the same seed list.  ``presolve_sec`` includes LP
solving, policy preprocessing, and (for evolved code) compilation.  Only the
dispatcher call is counted as online time.  DLP computation is a common metric
bound and is excluded from timings unless an algorithm itself needs that LP.

Examples
--------
python static/scripts/eval/compare_individuals_baselines.py \
  --run-dir results/01-capability/R-backbone-portability/<run-name> \
  --individual-ids <id> --suite test=static/data/test_instances \
  --seeds 111 202 303 --out-dir results/01-capability/R-operational-value/<comparison-name>

Multiple suites can be supplied as ``LABEL=DIR``.  The output directory gets
seed-level, instance-level, aggregate CSV files and a compact Markdown table.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, asdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiment_store import (ManagedRun, RunLock, atomic_json, append_jsonl, capture_console,
    read_json, sha256, snapshot_panel, verify_events, verify_run)

from static.scripts.eval.compare_vs_dpfc import DEFAULT_SEEDS  # noqa: E402
from static.scripts.eval.eval_algorithm import _dlp_costs  # noqa: E402
from static.src.base_algorithm.benchmark import (  # noqa: E402
    BASELINE_NAMES,
    prepare_baseline,
)
from static.src.base_algorithm.jasin_sinha.simulator import simulate  # noqa: E402
from static.src.evolve_v7.interface import make_dispatcher, run_presolve  # noqa: E402
from static.src.scenarios.jasin_sinha import Instance  # noqa: E402


DEFAULT_SUITE = REPO_ROOT / "static/data/test_instances"


@dataclass(frozen=True)
class AlgorithmJob:
    label: str
    kind: str
    payload: str | None = None


@dataclass(frozen=True)
class SeedResult:
    suite: str
    instance: str
    algorithm: str
    seed: int
    cost: float
    dlp_cost: float
    regret_vs_dlp: float
    n_arrivals: int
    n_units: int
    n_split_orders: int
    n_fictitious_units: int
    n_boxes: int
    split_order_rate: float
    fictitious_unit_rate: float
    boxes_per_order: float
    dispatch_sec: float
    dispatch_ms_per_order: float
    presolve_sec: float


def _parse_suite(value: str) -> tuple[str, Path]:
    if "=" in value:
        label, raw = value.split("=", 1)
    else:
        raw = value
        label = Path(raw).name
    path = Path(raw).expanduser().resolve()
    if not label or not path.is_dir():
        raise argparse.ArgumentTypeError(f"invalid suite {value!r}")
    return label, path


def _discover(suite: tuple[str, Path]) -> list[tuple[str, Path, Instance]]:
    label, base = suite
    found = []
    for sub in sorted(base.iterdir()):
        if not sub.is_dir() or not (sub / "meta.json").is_file():
            continue
        try:
            inst = Instance.load(sub)
        except Exception as exc:
            raise ValueError(f"invalid instance {sub}: {exc}") from exc
        name = str(inst.meta.get("name", sub.name))
        found.append((label, sub, inst))
    if not found:
        raise SystemExit(f"no valid instances under {base}")
    return found


def _load_individual_job(run_dir: Path, individual_id: int) -> AlgorithmJob:
    sub = run_dir / "individuals" / f"{individual_id:05d}"
    if not sub.is_dir():
        raise SystemExit(f"missing individual directory: {sub}")
    payload = json.dumps(
        {
            "presolve": (sub / "presolve.py").read_text(encoding="utf-8"),
            "dispatch": (sub / "dispatch.py").read_text(encoding="utf-8"),
        }
    )
    mode = read_json(run_dir/'manifest.json').get('metadata', {}).get('search_mode') if (run_dir/'manifest.json').is_file() else None
    kind = 'free_policy' if mode == 'free_policy' else 'individual'
    prefix = 'free' if kind == 'free_policy' else 'v7'
    return AlgorithmJob(f"{prefix}_{individual_id:05d}", kind, payload)


def _worker(task: tuple) -> list[SeedResult]:
    suite, inst_dir, dlp_cost, job, seeds, amil_nu, max_artifact_bytes = task
    inst = Instance.load(inst_dir)
    name = str(inst.meta.get("name", Path(inst_dir).name))

    offline_start = time.perf_counter()
    if job.kind == "baseline":
        dispatcher = prepare_baseline(job.label, inst, amil_nu=amil_nu).dispatcher
    elif job.kind == 'free_policy':
        # A fresh program namespace is created for every seed below, so state
        # cannot leak across independent simulation streams.
        dispatcher = None
    else:
        code = json.loads(job.payload)
        pre = run_presolve(
            code["presolve"], inst, max_artifact_bytes=max_artifact_bytes
        )
        if not pre.ok:
            raise RuntimeError(f"{job.label} presolve failed on {name}: {pre.error}")
        dispatcher = make_dispatcher(code["dispatch"], inst, pre.artifact)
    presolve_sec = time.perf_counter() - offline_start

    rows = []
    for seed in seeds:
        if job.kind == 'free_policy':
            from static.src.evolve_v7.interface import compile_dispatch, normalize_assignment
            start = time.perf_counter()
            fn = compile_dispatch(json.loads(job.payload)['dispatch'], inst)
            presolve_sec = time.perf_counter()-start
            def dispatcher(q, j, S, rng, t):
                return normalize_assignment(fn(q, j, S, rng, None, t, int(inst.T)), inst, q)
        dispatch_sec = 0.0

        def timed(q, j, S, rng, t):
            nonlocal dispatch_sec
            start = time.perf_counter()
            out = dispatcher(q, j, S, rng, t)
            dispatch_sec += time.perf_counter() - start
            return out

        sim = simulate(
            inst,
            timed,
            policy_name=job.label,
            seed=seed,
            pass_period=True,
        )
        per_order = 1000.0 * dispatch_sec / max(sim.n_arrivals, 1)
        rows.append(
            SeedResult(
                suite=suite,
                instance=name,
                algorithm=job.label,
                seed=int(seed),
                cost=float(sim.total_cost),
                dlp_cost=float(dlp_cost),
                regret_vs_dlp=float(sim.total_cost / dlp_cost),
                n_arrivals=int(sim.n_arrivals),
                n_units=int(sim.n_units),
                n_split_orders=int(sim.n_split_orders),
                n_fictitious_units=int(sim.n_fictitious_units),
                n_boxes=int(sim.n_boxes),
                split_order_rate=sim.n_split_orders / max(sim.n_arrivals, 1),
                fictitious_unit_rate=sim.n_fictitious_units / max(sim.n_units, 1),
                boxes_per_order=sim.n_boxes / max(sim.n_arrivals, 1),
                dispatch_sec=dispatch_sec,
                dispatch_ms_per_order=per_order,
                presolve_sec=presolve_sec,
            )
        )
    return rows


def _mean(values):
    return statistics.fmean(values) if values else math.nan


def _summaries(rows: list[SeedResult]) -> tuple[list[dict], list[dict], list[dict]]:
    grouped: dict[tuple[str, str, str], list[SeedResult]] = {}
    for row in rows:
        grouped.setdefault((row.suite, row.instance, row.algorithm), []).append(row)

    per_instance = []
    for (suite, instance, algorithm), group in sorted(grouped.items()):
        regrets = [x.regret_vs_dlp for x in group]
        per_instance.append(
            {
                "suite": suite,
                "instance": instance,
                "algorithm": algorithm,
                "n_seeds": len(group),
                "mean_cost": _mean([x.cost for x in group]),
                "mean_regret_vs_dlp": _mean(regrets),
                "std_regret_vs_dlp": statistics.stdev(regrets) if len(regrets) > 1 else 0.0,
                "split_order_rate": _mean([x.split_order_rate for x in group]),
                "fictitious_unit_rate": _mean([x.fictitious_unit_rate for x in group]),
                "boxes_per_order": _mean([x.boxes_per_order for x in group]),
                "dispatch_ms_per_order": _mean([x.dispatch_ms_per_order for x in group]),
                "presolve_sec": group[0].presolve_sec,
            }
        )

    by_suite_algo: dict[tuple[str, str], list[dict]] = {}
    for row in per_instance:
        by_suite_algo.setdefault((row["suite"], row["algorithm"]), []).append(row)
    suite_summary = []
    for (suite, algorithm), group in sorted(by_suite_algo.items()):
        suite_summary.append(
            {
                "suite": suite,
                "algorithm": algorithm,
                "n_instances": len(group),
                "mean_regret_vs_dlp": _mean([x["mean_regret_vs_dlp"] for x in group]),
                "split_order_rate": _mean([x["split_order_rate"] for x in group]),
                "fictitious_unit_rate": _mean([x["fictitious_unit_rate"] for x in group]),
                "boxes_per_order": _mean([x["boxes_per_order"] for x in group]),
                "dispatch_ms_per_order": _mean([x["dispatch_ms_per_order"] for x in group]),
                "presolve_sec_per_instance": _mean([x["presolve_sec"] for x in group]),
            }
        )

    by_algo: dict[str, list[dict]] = {}
    for row in per_instance:
        by_algo.setdefault(row["algorithm"], []).append(row)
    aggregate = []
    for algorithm, group in sorted(by_algo.items()):
        aggregate.append(
            {
                "algorithm": algorithm,
                "n_instances": len(group),
                "mean_regret_vs_dlp": _mean([x["mean_regret_vs_dlp"] for x in group]),
                "split_order_rate": _mean([x["split_order_rate"] for x in group]),
                "fictitious_unit_rate": _mean([x["fictitious_unit_rate"] for x in group]),
                "boxes_per_order": _mean([x["boxes_per_order"] for x in group]),
                "dispatch_ms_per_order": _mean([x["dispatch_ms_per_order"] for x in group]),
                "presolve_sec_per_instance": _mean([x["presolve_sec"] for x in group]),
            }
        )
    return per_instance, suite_summary, aggregate


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown(path: Path, suite_summary: list[dict], aggregate: list[dict], args) -> None:
    lines = [
        "# Comprehensive fulfillment comparison",
        "",
        f"Seeds: {', '.join(map(str, args.seeds))}",
        "",
        "Offline time includes all instance-dependent LP/preprocessing and policy "
        "construction. Online time includes dispatcher calls only. DLP bound solving "
        "is excluded unless it is part of the evaluated policy.",
        "",
    ]
    suites = list(dict.fromkeys(row["suite"] for row in suite_summary))
    sections = [(suite, [r for r in suite_summary if r["suite"] == suite])
                for suite in suites]
    sections.append(("all suites", aggregate))
    for title, table in sections:
        lines += [
            f"## {title}", "",
            "| algorithm | instances | regret vs DLP | split % | fictitious unit % | boxes/order | dispatch ms/order | presolve s/instance |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in table:
            lines.append(
                f"| {row['algorithm']} | {row['n_instances']} | "
                f"{row['mean_regret_vs_dlp']:.6f} | "
                f"{100 * row['split_order_rate']:.2f} | "
                f"{100 * row['fictitious_unit_rate']:.2f} | "
                f"{row['boxes_per_order']:.4f} | "
                f"{row['dispatch_ms_per_order']:.6f} | "
                f"{row['presolve_sec_per_instance']:.6f} |"
            )
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--individual-ids", type=int, nargs="*", default=[])
    parser.add_argument("--selection", type=Path, help="locked JSON produced by scripts/select_terminal.py")
    parser.add_argument(
        "--baselines", nargs="*", choices=BASELINE_NAMES, default=list(BASELINE_NAMES)
    )
    parser.add_argument(
        "--suite", action="append", type=_parse_suite, required=True,
        help="LABEL=DIR; repeat for multiple test settings",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--processes", type=int, default=1,
                        help="use 1 for least noisy runtime measurements")
    parser.add_argument("--amil-nu", type=float, default=0.0)
    parser.add_argument("--max-artifact-bytes", type=int, default=64_000_000)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if not 0.0 <= args.amil_nu <= 1.0:
        parser.error("--amil-nu must be in [0,1]")
    if args.selection and args.individual_ids:
        parser.error("use either --selection or --individual-ids")
    if args.processes < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("processes must be positive and seeds must be distinct")
    if args.individual_ids and args.run_dir is None:
        parser.error("--run-dir is required when --individual-ids are supplied")
    out = args.out_dir.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error(f"output directory is not empty: {out}; choose a new comparison name")
    with RunLock(out):
        store = ManagedRun(out)
        store.initialize(vars(args), kind="policy_comparison")
        store.start(vars(args))
        try:
            with capture_console(store.attempt / "console.log"):
                code = _compare(args, out, store)
            store.finish("completed" if code == 0 else "failed")
            return code
        except BaseException as exc:
            store.finish("failed", error=f"{type(exc).__name__}: {exc}")
            raise


def _compare(args, out: Path, store: ManagedRun) -> int:
    suites = []
    panels = {}
    for label, source in args.suite:
        if label in panels or Path(label).name != label or label in {".", ".."}:
            raise ValueError(f"invalid or duplicate suite label: {label!r}")
        dest = out / "inputs" / label
        panels[label] = snapshot_panel(source, dest)
        suites.append((label, dest))
    atomic_json(out / "inputs.json", {"panels": panels}, exclusive=True)
    store.events.append("inputs_snapshotted", sha256=sha256(out / "inputs.json"), panels=panels)

    instances = []
    dlp_by_path: dict[tuple[str, str], float] = {}
    for suite in suites:
        discovered = _discover(suite)
        names = [str(inst.meta.get("name", path.name)) for _, path, inst in discovered]
        if len(names) != len(set(names)):
            raise SystemExit(f"duplicate instance names inside suite {suite[0]!r}")
        suite_dlp = _dlp_costs([item[2] for item in discovered])
        for label, path, inst in discovered:
            name = str(inst.meta.get("name", path.name))
            dlp_by_path[(label, str(path.resolve()))] = suite_dlp[name]
        instances.extend(discovered)

    jobs = [AlgorithmJob(name, "baseline") for name in args.baselines]
    if args.individual_ids:
        jobs += [_load_individual_job(args.run_dir.resolve(), i) for i in args.individual_ids]
    if args.selection:
        selection = read_json(args.selection)
        selection_root = Path(selection["artifacts_dir"])
        check = verify_run(selection_root)
        if not check["ok"]:
            raise ValueError(f"selection artifacts failed verification: {check['errors']}")
        locked = [e for e in verify_events(selection_root) if e["type"] == "selection_locked"]
        if not locked or locked[-1]["payload"]["sha256"] != sha256(args.selection):
            raise ValueError("selection JSON differs from its locked checksum")
        if not selection.get("ok"):
            raise ValueError("selection has failed runs; resolve them before comparison")
        for run in selection["runs"]:
            chosen = run["selected"]
            directory = Path(chosen["policy_dir"])
            for stage in ("presolve", "dispatch"):
                if sha256(directory / f"{stage}.py") != chosen[f"{stage}_sha256"]:
                    raise ValueError(f"selected policy changed: {directory}")
            payload = json.dumps({stage: (directory / f"{stage}.py").read_text(encoding="utf-8")
                                  for stage in ("presolve", "dispatch")})
            kind = 'free_policy' if run.get('policy_kind') == 'free_policy' else 'individual'
            jobs.append(AlgorithmJob(f"selected_{run['run_id']}_{run['selected_id']:05d}", kind, payload))
        atomic_json(out / "selection.json", selection, exclusive=True)
        store.events.append("terminal_selection_loaded", sha256=sha256(args.selection))
    if not jobs:
        raise ValueError("select at least one baseline or individual")
    atomic_json(out / "policies.json", [asdict(job) for job in jobs], exclusive=True)
    store.events.append("comparison_policies_locked", sha256=sha256(out / "policies.json"))

    tasks = []
    for suite, path, inst in instances:
        for job in jobs:
            tasks.append((suite, path, dlp_by_path[(suite, str(path.resolve()))], job, args.seeds,
                          args.amil_nu, args.max_artifact_bytes))

    rows: list[SeedResult] = []
    failures = []
    with ProcessPoolExecutor(max_workers=args.processes) as pool:
        futures = {pool.submit(_worker, task): task for task in tasks}
        for idx, future in enumerate(as_completed(futures), 1):
            task = futures[future]
            try:
                result = future.result()
                rows.extend(result)
                for row in result:
                    append_jsonl(out / "seed_results.jsonl", asdict(row))
                print(f"[{idx}/{len(tasks)}] {task[3].label} @ {Path(task[1]).name}", flush=True)
                store.events.append("comparison_task_completed", algorithm=task[3].label,
                                    suite=task[0], instance=Path(task[1]).name, n_seeds=len(result))
            except Exception as exc:
                failure = {"algorithm": task[3].label, "suite": task[0], "instance": Path(task[1]).name,
                           "seeds": task[4], "error": f"{type(exc).__name__}: {exc}"}
                failures.append(failure)
                append_jsonl(out / "failures.jsonl", failure)
                store.events.append("comparison_task_failed", **failure)

    rows.sort(key=lambda x: (x.suite, x.instance, x.algorithm, x.seed))
    per_instance, suite_summary, aggregate = _summaries(rows)
    out.mkdir(parents=True, exist_ok=True)
    _write_csv(out / "seed_results.csv", [asdict(x) for x in rows])
    _write_csv(out / "instance_summary.csv", per_instance)
    _write_csv(out / "suite_summary.csv", suite_summary)
    _write_csv(out / "aggregate_summary.csv", aggregate)
    _write_markdown(out / "comparison.md", suite_summary, aggregate, args)
    atomic_json(out / "coverage.json", {"expected_tasks": len(tasks), "failed_tasks": len(failures),
        "expected_seed_results": len(tasks) * len(args.seeds), "actual_seed_results": len(rows),
        "failures": failures, "ok": not failures and len(rows) == len(tasks) * len(args.seeds)})
    print(f"wrote {out}; failed_tasks={len(failures)}")
    return 1 if failures or len(rows) != len(tasks) * len(args.seeds) else 0


if __name__ == "__main__":
    raise SystemExit(main())
