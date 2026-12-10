"""Run the deployment-time online-evolution experiment.

One script covers the whole experiment: it deploys a presolve/dispatch
population on dynamic instances under the non-evolving baselines (``frozen``,
``represolve``) and under ``online_evolve`` (LLM mutates the population at
segment boundaries), then writes a paired-comparison report (total cost +
per-segment cost curves) to the output directory.

Simplest run (all defaults: dlp population, gauntlet_100x1000, seed 101):

    python scripts/run_online_evolve.py

Common overrides:

    # quick smoke: one instance, one seed, tiny LLM budget
    python scripts/run_online_evolve.py --instances hetero_100 --seeds 101 --max-api-calls 5

    # pick the model / backend used for online mutation
    python scripts/run_online_evolve.py --model deepseek-v4-pro --backend api

    # baselines only (no LLM calls at all)
    python scripts/run_online_evolve.py --modes frozen,represolve

    # deploy a population evolved offline (2sevolve run directory)
    python scripts/run_online_evolve.py --run-dir runs/2sevolve/<run_name>

Results are saved to ``runs/online_evolve/<timestamp>/report.json`` (override
with --output-dir).  Visualize with:

    python scripts/visualize/visualize_results.py --run-dir runs/online_evolve/<timestamp>
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evolve_2sevolve.deployment import FROZEN, ONLINE_EVOLVE, REPRESOLVE, RESELECT
from src.evolve_2sevolve.experiment import (
    BUILTIN_PAIRS,
    DEFAULT_INSTANCES_DIR,
    infer_n_update_points,
    load_instances,
    resolve_population,
    run_experiment,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])

    data = parser.add_argument_group("data")
    data.add_argument("--instances-dir", type=Path, default=DEFAULT_INSTANCES_DIR)
    data.add_argument(
        "--instances",
        type=str,
        default="gauntlet_100x1000",
        help="Comma-separated instance names (default: gauntlet_100x1000).",
    )
    data.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Order-arrival seeds (default: instance seed_order, fallback 101).",
    )

    pop = parser.add_argument_group("population")
    pop.add_argument(
        "--pair",
        type=str,
        default="dlp",
        help="Comma-separated built-in pairs forming the initial population "
        f"({', '.join(sorted(BUILTIN_PAIRS))}); ignored if --run-dir is given.",
    )
    pop.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="2sevolve run directory; its population (sorted by cost) is deployed.",
    )
    pop.add_argument(
        "--pop-cap",
        type=int,
        default=10,
        help="Maximum population size taken from --run-dir (best first).",
    )

    dep = parser.add_argument_group("deployment")
    dep.add_argument(
        "--modes",
        type=str,
        default=f"{FROZEN},{REPRESOLVE},{ONLINE_EVOLVE}",
        help=f"Comma-separated subset of {FROZEN},{REPRESOLVE},{RESELECT},{ONLINE_EVOLVE}.",
    )
    dep.add_argument("--baseline-mode", type=str, default=FROZEN)
    dep.add_argument(
        "--segment-len",
        type=int,
        default=None,
        help="Update interval in periods (default: derived from --n-update-points).",
    )
    dep.add_argument(
        "--n-update-points",
        type=int,
        default=None,
        help="Number of update points over the horizon "
        "(default: inferred from instance metadata, usually base_T).",
    )
    dep.add_argument(
        "--proxy-horizon",
        type=int,
        default=None,
        help="Candidate-selection proxy horizon (default: min(remaining, 5*segment_len)).",
    )
    dep.add_argument("--n-selection-seeds", type=int, default=3)
    dep.add_argument("--selection-margin", type=float, default=0.03)
    dep.add_argument(
        "--presolve-timeout",
        type=float,
        default=10.0,
        help="Per-call wall-clock budget (s) for presolve / candidate evaluation.",
    )
    dep.add_argument(
        "--presolve-max-failures",
        type=int,
        default=2,
        help="Pairs failing presolve this many times are taken out of rotation (0 disables).",
    )

    onl = parser.add_argument_group("online evolution")
    onl.add_argument("--gate", choices=["off", "always", "simple_gate"], default="always")
    onl.add_argument("--evolve-interval", type=int, default=1)
    onl.add_argument("--min-period", type=int, default=1)
    onl.add_argument("--min-arrivals-window", type=int, default=50)
    onl.add_argument("--lam-l1-threshold", type=float, default=0.20)
    onl.add_argument(
        "--max-api-calls",
        type=int,
        default=500,
        help="Total LLM mutation budget for the whole deployment run.",
    )
    onl.add_argument("--candidates-per-trigger", type=int, default=1)
    onl.add_argument("--accept-margin", type=float, default=0.001)
    onl.add_argument("--anchor-tolerance", type=float, default=0.01)
    onl.add_argument("--safety-anchor-index", type=int, default=0)
    onl.add_argument("--max-online-population", type=int, default=500)
    onl.add_argument("--online-reselect", action="store_true", default=True)
    onl.add_argument("--no-online-reselect", dest="online_reselect", action="store_false")

    llm = parser.add_argument_group("LLM (online mutation)")
    llm.add_argument("--backend", choices=["api", "vllm"], default="api")
    llm.add_argument(
        "--model",
        type=str,
        default="deepseek-v4-pro",
        help="Model for online mutation. Names starting with 'deepseek' use the "
        "DeepSeek endpoint from static/src/config.py; others use the relay API.",
    )
    llm.add_argument("--temperature", type=float, default=0.9)
    llm.add_argument("--max-tokens", type=int, default=40000)
    llm.add_argument("--llm-timeout", type=float, default=600.0)
    llm.add_argument("--max-helpers", type=int, default=5)

    out = parser.add_argument_group("output")
    out.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Default: runs/online_evolve/<timestamp>.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    instances = load_instances(args.instances_dir, args.instances)
    population = resolve_population(args.pair, args.run_dir, args.pop_cap)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    n_update_points = args.n_update_points
    if args.segment_len is None and n_update_points is None:
        n_update_points = infer_n_update_points(args.instances_dir, args.instances)

    out_dir = args.output_dir
    if out_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = Path("runs") / "online_evolve" / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"population={[p.name for p in population]} modes={modes}")
    print(f"instances={[name for name, _ in instances]}")
    if ONLINE_EVOLVE in modes:
        print(
            f"online_evolve: model={args.model} backend={args.backend} "
            f"max_api_calls={args.max_api_calls} gate={args.gate}"
        )

    run_experiment(
        instances,
        population,
        modes,
        baseline_mode=args.baseline_mode,
        seeds=args.seeds,
        segment_len=args.segment_len,
        n_update_points=n_update_points,
        output_dir=out_dir,
        proxy_horizon=args.proxy_horizon,
        n_selection_seeds=args.n_selection_seeds,
        selection_margin=args.selection_margin,
        presolve_timeout_seconds=args.presolve_timeout,
        presolve_max_failures=args.presolve_max_failures,
        online_evolve_gate=args.gate,
        online_evolve_interval=args.evolve_interval,
        online_min_period=args.min_period,
        online_min_arrivals_window=args.min_arrivals_window,
        online_lam_l1_threshold=args.lam_l1_threshold,
        online_max_api_calls=args.max_api_calls,
        online_candidates_per_trigger=args.candidates_per_trigger,
        online_accept_margin=args.accept_margin,
        online_anchor_tolerance=args.anchor_tolerance,
        online_reselect=args.online_reselect,
        safety_anchor_index=args.safety_anchor_index,
        max_online_population=args.max_online_population,
        online_backend=args.backend,
        online_model=args.model,
        online_temperature=args.temperature,
        online_max_tokens=args.max_tokens,
        online_llm_timeout_seconds=args.llm_timeout,
        online_max_helpers=args.max_helpers,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
