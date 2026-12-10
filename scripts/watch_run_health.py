"""Write a small, periodic health record for one managed experiment run."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))

from experiment_store import atomic_json, read_json, utc_now


def _pid_alive(pid: int | None) -> bool | None:
    if not pid:
        return None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def observe(run_dir: Path, out_dir: Path, *, stale_seconds: int, min_free_gib: float) -> dict:
    run_dir, out_dir = run_dir.resolve(), out_dir.resolve()
    status = read_json(run_dir / "status.json")
    attempt_id = status.get("attempt_id")
    started = run_dir / "attempts" / str(attempt_id) / "started.json"
    pid = read_json(started).get("pid") if started.is_file() else None
    files = [p for p in run_dir.rglob("*") if p.is_file()]
    newest = max((p.stat().st_mtime for p in files), default=0.0)
    age = round(time.time() - newest) if newest else None
    disk = shutil.disk_usage(run_dir)
    free_gib = round(disk.free / 1024**3, 2)
    state = status.get("state")
    alive = _pid_alive(pid) if state == "running" else None
    normal = state == "completed" or (
        state == "running"
        and alive is True
        and age is not None
        and age <= stale_seconds
        and free_gib >= min_free_gib
    )
    record = {
        "at": utc_now(), "run_dir": str(run_dir), "state": state,
        "attempt_id": attempt_id, "pid": pid, "process_alive": alive,
        "seconds_since_last_write": age, "filesystem_free_gib": free_gib,
        "min_free_gib": min_free_gib,
        "health": "normal" if normal else "needs_check",
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(out_dir / "health_latest.json", record)
    with (out_dir / "health.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps(record, ensure_ascii=False), flush=True)
    return record


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--interval-seconds", type=int, default=10_800)
    parser.add_argument("--stale-seconds", type=int, default=10_800)
    parser.add_argument("--min-free-gib", type=float, default=8.0)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args(argv)
    if args.interval_seconds < 1 or args.stale_seconds < 1 or args.min_free_gib < 0:
        raise SystemExit("health thresholds must be positive")
    while True:
        row = observe(args.run_dir, args.out_dir, stale_seconds=args.stale_seconds,
                      min_free_gib=args.min_free_gib)
        if not args.watch or row["state"] != "running":
            return 0
        time.sleep(args.interval_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
