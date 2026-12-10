"""Deploy static-track algorithms (v7 evolved individuals + paper baselines)
on dynamic instances under frozen / represolve deployment.

- ``frozen``: the algorithm's offline step runs once at t=0; nothing is
  recomputed while demand drifts.
- ``represolve``: the offline step re-runs every ``segment_len`` periods on
  the latest view (current inventory + estimated demand + remaining
  horizon). Algorithm code is never modified.

Simplest baseline run (gauntlet_100x1000, seeds 0-4):

    python scripts/run_dynamic.py run_v7_dynamic --algorithms base:dpfc

Common overrides:

    # pick instances / algorithms / modes
    python scripts/run_dynamic.py run_v7_dynamic --instances hetero_100,gauntlet_100x1000 \
        --algorithms v7dir:<individual-dir> base:dpfc base:myopic_js --modes frozen,represolve

    # any v7 individual directory works too
    python scripts/run_dynamic.py run_v7_dynamic --algorithms v7dir:<individual-dir>

    # update frequency: fix the segment length, or give an update-point count
    python scripts/run_v7_dynamic.py --segment-len 500
    python scripts/run_v7_dynamic.py --n-update-points 50

Results go to ``runs/v7_dynamic/<timestamp>/report.json`` (override with
--output-dir).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evolve_2sevolve.adaptation_runner import (
    ADAPTATION_MODES,
    print_adaptation_report,
    run_adaptation_experiment,
)
from src.evolve_2sevolve.experiment import DEFAULT_INSTANCES_DIR
from src.scenarios.benchmark import (
    TIERS, DEFAULT_CHANGE_SEEDS, benchmark_recipe, instance_record,
    iter_benchmark_instances, resolve_base_names,
)

DEFAULT_BASE_DIR = Path(__file__).resolve().parents[2] / "static/data/instances/basic_set"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])

    data = parser.add_argument_group("data")
    data.add_argument("--benchmark", action="store_true",
                      help="Generate the four mixed-demand tiers from static bases at runtime.")
    data.add_argument("--base-instances-dir", type=Path, default=DEFAULT_BASE_DIR)
    data.add_argument("--base-instances", type=str, default=None,
                      help="Comma-separated static base names; benchmark default: basic_081 through basic_100.")
    data.add_argument("--tiers", nargs="+", choices=TIERS, default=list(TIERS))
    data.add_argument("--change-seeds", type=int, nargs="+", default=list(DEFAULT_CHANGE_SEEDS),
                      help="Demand-trajectory seeds, independent of --order-seeds (default: 0 1 2 3 4).")
    data.add_argument("--plan-only", action="store_true",
                      help="Generate/hash the benchmark and write its manifest without evaluating policies.")
    data.add_argument(
        "--instances-dir",
        type=Path,
        default=DEFAULT_INSTANCES_DIR,
        help="directory holding dynamic instances (default: %(default)s)",
    )
    data.add_argument(
        "--instances",
        type=str,
        default=None,
        help="comma-separated instance names (default: %(default)s)",
    )
    data.add_argument(
        "--seeds", "--order-seeds",
        type=int,
        nargs="+",
        default=None,
        help="Order-arrival seeds: benchmark default 0; saved-instance default 0 1 2 3 4.",
    )

    algos = parser.add_argument_group("algorithms")
    algos.add_argument(
        "--algorithms",
        type=str,
        nargs="+",
        default=None,
        help=(
            "algorithms to deploy: v7:<id> (requires STANDARD_V7_RUN_DIR), "
            "base:<name> (paper baseline), v7dir:<path> (any individual dir), "
            "or bare registry names; pass at least one explicitly."
        ),
    )

    dep = parser.add_argument_group("deployment")
    dep.add_argument(
        "--modes",
        type=str,
        default="frozen,represolve",
        help=f"comma-separated subset of {ADAPTATION_MODES} (default: %(default)s)",
    )
    dep.add_argument(
        "--segment-len",
        type=int,
        default=None,
        help="periods between updates (default: inferred from instance meta)",
    )
    dep.add_argument(
        "--n-update-points",
        type=int,
        default=None,
        help="alternative to --segment-len: number of update points",
    )
    dep.add_argument(
        "--estimate-window",
        type=int,
        default=1000,
        help="demand-estimation window in periods (default: %(default)s)",
    )
    dep.add_argument(
        "--estimator",
        type=str,
        default=None,
        choices=["window", "blend"],
        help=(
            "demand estimator: benchmark default 'blend', saved-instance default 'window'; "
            "'blend' = windowed empirical blended with a decaying initial-prior "
            "weight (see --prior-strength)"
        ),
    )
    dep.add_argument(
        "--prior-strength",
        type=float,
        default=50.0,
        help="initial-prior weight for --estimator blend (default: %(default)s)",
    )
    dep.add_argument(
        "--presolve-timeout",
        type=float,
        default=10.0,
        help="per-update offline-step wall-clock limit in seconds (default: %(default)s)",
    )
    dep.add_argument(
        "--solver-threads",
        type=int,
        default=None,
        help="threads for LP solves (benchmark default 1; saved-instance default 0 = solver default)",
    )

    out = parser.add_argument_group("output")
    out.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="default: runs/v7_dynamic/<timestamp>",
    )
    args = parser.parse_args(argv)
    if args.plan_only and not args.benchmark:
        parser.error("--plan-only requires --benchmark")
    if not args.plan_only and not args.algorithms:
        parser.error("--algorithms is required unless --plan-only is used")
    if args.benchmark and args.instances is not None:
        parser.error("use --base-instances with --benchmark, not --instances")
    if args.segment_len is not None and args.n_update_points is not None:
        parser.error("--segment-len and --n-update-points are mutually exclusive")
    if args.segment_len is not None and args.segment_len < 1:
        parser.error("--segment-len must be positive")
    if args.n_update_points is not None and args.n_update_points < 1:
        parser.error("--n-update-points must be positive")
    for label, values in (("change", args.change_seeds), ("order", args.seeds)):
        if values is not None and (len(values) != len(set(values)) or any(s < 0 for s in values)):
            parser.error(f"{label} seeds must be unique and nonnegative")
    if len(args.tiers) != len(set(args.tiers)):
        parser.error("--tiers must be unique")
    if args.seeds is None:
        args.seeds = [0] if args.benchmark else [0, 1, 2, 3, 4]
    if args.estimator is None:
        args.estimator = "blend" if args.benchmark else "window"
    if args.solver_threads is None:
        args.solver_threads = 1 if args.benchmark else 0
    if args.benchmark:
        if args.segment_len is None and args.n_update_points is None:
            args.segment_len = 500
    else:
        args.instances = args.instances or "gauntlet_100x1000"
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    algorithms = [a.strip() for tok in (args.algorithms or []) for a in tok.split(",") if a.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    output_dir = args.output_dir
    if output_dir is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path("runs") / "v7_dynamic" / ts

    stream = None
    if args.benchmark:
        base_names = resolve_base_names(
            args.base_instances_dir,
            [n.strip() for n in args.base_instances.split(",")] if args.base_instances else None,
        )
        stream = iter_benchmark_instances(args.base_instances_dir, base_names=base_names,
                                          tiers=args.tiers, change_seeds=args.change_seeds)
        if args.plan_only:
            records = [instance_record(name, dyn) for name, dyn in stream]
            manifest = {"recipe": benchmark_recipe(), "base_names": base_names,
                        "change_seeds": args.change_seeds, "order_seeds": args.seeds,
                        "instances": records, "n_instances": len(records),
                        "n_runs_per_algorithm_mode": len(records) * len(args.seeds)}
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / "benchmark_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            print(f"Generated {len(records)} trajectories from {len(base_names)} bases; "
                  f"{manifest['n_runs_per_algorithm_mode']} runs per algorithm/mode. "
                  "Only the recipe and trajectory hashes/events were saved, not demand arrays.")
            return

    report = run_adaptation_experiment(
        args.base_instances_dir if args.benchmark else args.instances_dir,
        instances=args.instances,
        algorithms=algorithms,
        modes=modes,
        seeds=args.seeds,
        segment_len=args.segment_len,
        n_update_points=args.n_update_points,
        estimate_window=args.estimate_window,
        estimator=args.estimator,
        prior_strength=args.prior_strength,
        presolve_timeout=args.presolve_timeout,
        solver_threads=args.solver_threads,
        output_dir=output_dir,
        instance_stream=stream,
        arrival_stream="continuous" if args.benchmark else "segmented",
    )
    print_adaptation_report(report)


if __name__ == "__main__":
    main()
