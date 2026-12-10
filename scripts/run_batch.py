"""Execute an immutable JSON job plan with isolated run directories and bounded workers.

Plan shape: {"jobs": [{"id": "model-rep1", "args": ["--model", "...", ...]}]}.
Arguments are passed directly to Python, never to a shell. Each job keeps the
existing V7 search parameters and uses its own managed result directory.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import signal
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiment_store import (ManagedRun, RunLock, atomic_json, capture_console,
    read_json, sha256, verify_run)
from static.src.evolve_v7.run_eoh_v7 import parse_args


def validate_plan(plan: dict) -> list[dict]:
    jobs = plan.get("jobs")
    if not isinstance(jobs, list) or not jobs:
        raise ValueError("plan must contain a nonempty jobs list")
    identifiers = set()
    for job in jobs:
        identifier = job.get("id", "")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,100}", identifier) or identifier in identifiers:
            raise ValueError(f"invalid or duplicate job ID: {identifier!r}")
        identifiers.add(identifier)
        args = job.get("args")
        if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
            raise ValueError(f"job {identifier}: args must be a list of strings")
        if any(a.split("=", 1)[0] in {"--resume", "--output-dir"} for a in args):
            raise ValueError("batch controls --resume and --output-dir")
        runner = job.get("runner", "v7")
        if runner == "free_policy":
            from scripts.run_free_policy import parse_args as parse_free
            parse_free(args)
        elif runner == "v7":
            parse_args(args)
        else:
            raise ValueError(f"unsupported batch runner: {runner}")
    return jobs


def run_batch(plan: dict, out: Path, *, workers: int = 1, resume: bool = False) -> dict:
    jobs = validate_plan(plan)
    if workers < 1:
        raise ValueError("workers must be positive")
    out = out.resolve()
    if not resume and out.exists() and any(out.iterdir()):
        raise FileExistsError(f"batch directory is not empty: {out}")
    active = {}
    lock = threading.Lock()
    cancel = threading.Event()
    with RunLock(out):
        store = ManagedRun(out)
        if resume:
            if read_json(out / "plan.json") != plan:
                raise ValueError("resume plan differs from the recorded batch plan")
            errors = verify_run(out)["errors"]
            if errors:
                raise ValueError(f"batch artifacts failed verification: {errors}")
        else:
            store.initialize({"workers": workers}, kind="batch")
            atomic_json(out / "plan.json", plan, exclusive=True)
            store.events.append("batch_plan_locked", sha256=sha256(out / "plan.json"))
        store.start({"workers": workers}, resume=resume)

        def execute(job):
            identifier = job["id"]
            directory = out / "runs" / identifier
            if (directory / "status.json").is_file():
                status = read_json(directory / "status.json")
                if status["state"] == "completed":
                    report = verify_run(directory)
                    if not report["ok"]:
                        raise ValueError(f"completed job {identifier} failed verification: {report['errors']}")
                    store.events.append("batch_job_reused", job_id=identifier)
                    return {"id": identifier, "returncode": 0, "reused": True, "run_dir": str(directory)}
            entrypoint = "run_free_policy.py" if job.get("runner") == "free_policy" else "run_v7.py"
            argv = [sys.executable, str(ROOT / "scripts" / entrypoint), *job["args"], "--output-dir", str(directory)]
            if resume and (directory / "manifest.json").is_file():
                argv.append("--resume")
            if cancel.is_set():
                return {"id": identifier, "returncode": -1, "cancelled": True, "run_dir": str(directory)}
            log = store.attempt / f"{identifier}.log"
            store.events.append("batch_job_started", job_id=identifier, argv=argv, log=str(log.relative_to(out)))
            with log.open("w", encoding="utf-8") as stream:
                with lock:
                    if cancel.is_set():
                        return {"id": identifier, "returncode": -1, "cancelled": True, "run_dir": str(directory)}
                    process = subprocess.Popen(argv, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                    active[identifier] = process
                try:
                    code = process.wait()
                finally:
                    with lock:
                        active.pop(identifier, None)
            result = {"id": identifier, "returncode": code, "reused": False, "run_dir": str(directory)}
            store.events.append("batch_job_finished", **result)
            return result

        results = []
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
                futures = {executor.submit(execute, job): job for job in jobs}
                try:
                    for future in concurrent.futures.as_completed(futures):
                        try:
                            row = future.result()
                        except Exception as exc:
                            row = {"id": futures[future]["id"], "returncode": -1, "error": str(exc)}
                            store.events.append("batch_job_failed", **row)
                        results.append(row)
                        atomic_json(out / "batch_results.json", sorted(results, key=lambda r: r["id"]))
                        print(f"batch {row['id']}: exit={row['returncode']}", flush=True)
                except BaseException:
                    cancel.set()
                    with lock:
                        for process in active.values():
                            os.killpg(process.pid, signal.SIGTERM)
                    raise
            report = {"ok": all(r["returncode"] == 0 for r in results), "jobs": results}
            store.finish("completed" if report["ok"] else "failed", job_count=len(results))
            return report
        except BaseException as exc:
            store.finish("interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=str(exc))
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    plan = read_json(args.plan)
    if args.dry_run:
        print(json.dumps(validate_plan(plan), ensure_ascii=False, indent=2))
        return 0
    report = run_batch(plan, args.out_dir, workers=args.workers, resume=args.resume)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
