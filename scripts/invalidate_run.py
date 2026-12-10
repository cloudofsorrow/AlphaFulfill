"""Append an explicit failure state to a completed run that produced no valid experiment."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiment_store import ManagedRun, RunLock, read_json


def invalidate(run_dir: Path, reason: str) -> None:
    root = run_dir.resolve()
    with RunLock(root):
        previous = read_json(root / 'status.json')
        if previous.get('state') not in {'completed', 'failed', 'interrupted'}:
            raise ValueError(f"run must be stopped before invalidation: {previous.get('state')!r}")
        store = ManagedRun(root)
        store.start({'operation': 'invalidate_run', 'reason': reason}, resume=True)
        store.events.append('run_invalidated', reason=reason, previous_status=previous)
        store.finish('failed', error=reason, invalidated=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--reason', required=True)
    args = parser.parse_args(argv)
    invalidate(args.run_dir, args.reason)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
