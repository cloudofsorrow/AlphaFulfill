#!/usr/bin/env python3
"""Unified command for the v7-679 E1--E4 paper experiments.

Examples:
    python experiments/run_v7_679_paper.py generate --experiment E1
    python experiments/run_v7_679_paper.py generate --experiment all

The run/report phases are intentionally wired through the same entry point;
their implementations are added after the fixed instances and result schema
have passed validation.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.v7_679_paper.config import INSTANCE_SEEDS  # noqa: E402
from experiments.v7_679_paper.instances import generate  # noqa: E402
from experiments.v7_679_paper import e1, e2, e3, e4  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("generate", "run", "report", "all"):
        child = sub.add_parser(command)
        child.add_argument(
            "--experiment",
            choices=("all", "E1", "E2", "E3", "E4"),
            default="all",
        )
        child.add_argument(
            "--instance-seeds", type=int, nargs="+", default=list(INSTANCE_SEEDS)
        )
        child.add_argument("--arrival-seeds", type=int, nargs="+")
        child.add_argument("--algorithms", nargs="+")
        child.add_argument("--scenario-filter")
        child.add_argument("--shocks", nargs="+")
        child.add_argument("--processes", type=int, default=1)
        child.add_argument("--timeout-sec", type=float, default=300.0)
        child.add_argument("--resume", action="store_true")
        child.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "generate":
        result = generate(args.experiment, tuple(args.instance_seeds))
        print(json.dumps({k: len(v) for k, v in result.items()}, indent=2))
        return 0
    experiments = ("E1", "E2", "E3", "E4") if args.experiment == "all" else (args.experiment,)
    if args.command in {"run", "all"}:
        for experiment in experiments:
            if experiment == "E1":
                e1.run(
                    algorithms=tuple(args.algorithms) if args.algorithms else e1.E1_ALGORITHMS,
                    arrival_seeds=tuple(args.arrival_seeds) if args.arrival_seeds else e1.ARRIVAL_SEEDS,
                    resume=args.resume, dry_run=args.dry_run,
                )
            elif experiment == "E2":
                e2.run(
                    algorithms=tuple(args.algorithms) if args.algorithms else e2.DEFAULT_ALGORITHMS,
                    arrival_seeds=tuple(args.arrival_seeds) if args.arrival_seeds else e2.ARRIVAL_SEEDS,
                    scenario_filter=args.scenario_filter,
                    processes=args.processes,
                    resume=args.resume, dry_run=args.dry_run,
                )
            elif experiment == "E3":
                e3.run(
                    arrival_seeds=tuple(args.arrival_seeds) if args.arrival_seeds else e3.ARRIVAL_SEEDS,
                    resume=args.resume, dry_run=args.dry_run,
                )
            else:
                e4.run(
                    algorithms=tuple(args.algorithms) if args.algorithms else e4.DEFAULT_ALGORITHMS,
                    arrival_seeds=tuple(args.arrival_seeds) if args.arrival_seeds else e4.ARRIVAL_SEEDS,
                    shocks=tuple(args.shocks) if args.shocks else e4.SHOCKS,
                    processes=args.processes,
                    resume=args.resume, dry_run=args.dry_run,
                )
    if args.command in {"report", "all"}:
        for experiment in experiments:
            if experiment == "E1":
                e1.report()
            elif experiment == "E2":
                e2.report(args.scenario_filter)
            elif experiment == "E3":
                e3.report()
            else:
                e4.report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
