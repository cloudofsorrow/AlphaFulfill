"""Safely close a managed run after an operator has stopped its process."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiment_store import ManagedRun, RunLock, read_json, recover_journal_tail


def mark_interrupted(run_dir: Path, reason: str) -> None:
    run_dir = run_dir.resolve()
    with RunLock(run_dir):
        recover_journal_tail(run_dir)
        status = read_json(run_dir / "status.json")
        if status.get("state") != "running":
            raise ValueError(f"run is not running: {status.get('state')!r}")
        store = ManagedRun(run_dir)
        store.events.append("operator_interrupted", reason=reason,
                            previous_attempt_id=status.get("attempt_id"))
        store.finish("interrupted", error=reason)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--reason", required=True)
    args = parser.parse_args(argv)
    mark_interrupted(args.run_dir, args.reason)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
