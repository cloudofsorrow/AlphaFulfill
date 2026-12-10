"""List experiments, verify their artifacts, and trace an individual's ancestry."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiment_store import atomic_json, latest_checkpoint, read_json, verify_events, verify_run


def trace_individual(root: Path, individual_id: int) -> dict:
    root = root.resolve()
    events = verify_events(root)
    nodes = {}

    def visit(identifier):
        if str(identifier) in nodes:
            return
        directory = root / "individuals" / f"{identifier:05d}"
        if not (directory / "result.json").is_file():
            nodes[str(identifier)] = {"id": identifier, "error": "individual record is missing"}
            return
        record = read_json(directory / "result.json")
        ids = {v["call_id"] for v in record.get("code_provenance", {}).values() if v.get("call_id") is not None}
        calls = []
        for meta in sorted((root / "llm_raw").glob("*/meta.json")):
            call = read_json(meta)
            if call["call_id"] in ids:
                calls.append({**call, "artifact_dir": str(meta.parent.relative_to(root))})
        nodes[str(identifier)] = {
            **record, "directory": str(directory), "generation_calls": calls,
            "population_membership": [{"iteration": e["payload"]["iteration"], "checkpoint": e["payload"]["path"]}
                for e in events if e["type"] == "checkpoint_committed"
                and e["payload"].get("phase") == "generation_complete"
                and identifier in e["payload"]["population_ids"]],
            "events": [{"seq": e["seq"], "time": e["time"], "attempt_id": e.get("attempt_id"),
                        "type": e["type"], "payload": e["payload"]}
                       for e in events if (
                           (e["type"] == "individual_saved" and e["payload"]["id"] == identifier)
                           or (e["type"] == "human_review" and identifier in e["payload"]["candidate_ids"])
                           or (e["type"] == "validation_evaluated" and e["payload"]["individual_id"] == identifier)
                           or (e["type"] == "presolve_verdict" and any(a.get("individual_id") == identifier
                               for a in e["payload"].get("attempts", []))))]}
        for parent in record.get("parent_ids", []):
            visit(parent)
    visit(individual_id)
    return {"run_dir": str(root), "run_id": read_json(root / "manifest.json")["run_id"],
            "individual_id": individual_id, "parent_run": read_json(root / "parent.json") if (root / "parent.json").exists() else None,
            "ancestry": nodes}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    listing = sub.add_parser("list")
    listing.add_argument("--root", type=Path, action="append")
    for name in ("verify", "trace"):
        item = sub.add_parser(name)
        item.add_argument("run_dir", type=Path)
        item.add_argument("--out", type=Path)
        if name == "verify":
            item.add_argument("--check-current-code", action="store_true")
        else:
            item.add_argument("--individual-id", type=int, required=True)
    args = parser.parse_args(argv)
    if args.command == "list":
        report = []
        for base in args.root or [ROOT / "runs/pilot", ROOT / "results"]:
            for path in sorted(base.rglob("manifest.json")):
                manifest = read_json(path)
                if "run_id" not in manifest:
                    continue
                status = read_json(path.parent / "status.json") if (path.parent / "status.json").exists() else {"state": "initializing"}
                report.append({"run_id": manifest["run_id"], "kind": manifest["kind"],
                               "created_at": manifest["created_at"], **manifest["metadata"],
                               "state": status["state"], "path": str(path.parent)})
    elif args.command == "verify":
        report = verify_run(args.run_dir, check_current_code=args.check_current_code)
    else:
        report = trace_individual(args.run_dir, args.individual_id)
    if getattr(args, "out", None):
        atomic_json(args.out, report, exclusive=True)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if isinstance(report, dict) and report.get("ok") is False else 0


if __name__ == "__main__":
    raise SystemExit(main())
