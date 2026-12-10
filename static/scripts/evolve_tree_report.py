#!/usr/bin/env python3
"""One-click survivor-tree report for a v7 run.

Chains the three reporting steps with the intermediate JSONs living in a
temp directory that is deleted afterwards — nothing but the PNG (and the
optional lineage markdown) lands in ``report/``:

1. ``evolve_survivors_replay.py``  — rebuild end-of-generation populations
   (aborts if the replay does not validate against summary.json).
2. ``eval_test_regret.py``         — post-hoc regret on the held-out test set
   (basic_081-100, seed 111; DLP / presolve caches under
   ``static/.cache/test_eval/``).
3. ``evolve_tree_viz.py``          — survivor lineage tree + regret curves.
4. ``evolve_lineage_report.py``    — lineage / diversity markdown
   (skip with ``--no-lineage``).

Usage:
    .venv/bin/python static/scripts/evolve_tree_report.py static/runs/v7/<run>
    .venv/bin/python static/scripts/evolve_tree_report.py static/runs/v7/<run> \
        --gen-start 5 --no-lineage --concurrency 8
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = Path(__file__).resolve().parent


def run(cmd: list[str]) -> None:
    print(f"+ {' '.join(str(c) for c in cmd)}", flush=True)
    subprocess.run([str(c) for c in cmd], check=True, cwd=REPO_ROOT)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--out", type=Path, default=None,
                        help="PNG output path (default report/evolve_tree-<run>.png)")
    parser.add_argument("--gen-start", type=int, default=0,
                        help="only plot this generation onward (older survivors "
                             "fold into the first column)")
    parser.add_argument("--lineage", dest="lineage", action="store_true", default=True,
                        help="also write report/lineage-<run>.md (default)")
    parser.add_argument("--no-lineage", dest="lineage", action="store_false")
    parser.add_argument("--concurrency", type=int, default=4,
                        help="test-set evaluation concurrency")
    args = parser.parse_args(argv)

    run_dir: Path = args.run_dir
    if not (run_dir / "summary.json").is_file():
        raise SystemExit(f"not a run directory (no summary.json): {run_dir}")
    name = run_dir.name

    out = args.out
    if out is None:
        suffix = f"_gen{args.gen_start}plus" if args.gen_start else ""
        out = REPO_ROOT / "report" / f"evolve_tree-{name}{suffix}.png"

    with tempfile.TemporaryDirectory(prefix="evolve_tree_report_") as tmp:
        survivors = Path(tmp) / "survivors.json"
        test_regret = Path(tmp) / "test_regret.json"
        run([sys.executable, SCRIPTS / "evolve_survivors_replay.py", run_dir,
             "--json", survivors])
        run([sys.executable, SCRIPTS / "eval_test_regret.py", run_dir,
             "--survivors", survivors, "--out", test_regret,
             "--concurrency", args.concurrency])
        viz_cmd = [sys.executable, SCRIPTS / "evolve_tree_viz.py", run_dir,
                   "--survivors", survivors, "--test-regret", test_regret,
                   "--out", out]
        if args.gen_start:
            viz_cmd += ["--gen-start", args.gen_start]
        run(viz_cmd)

    if args.lineage:
        run([sys.executable, SCRIPTS / "evolve_lineage_report.py", run_dir,
             "--out", REPO_ROOT / "report" / f"lineage-{name}.md"])

    print(f"done: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
