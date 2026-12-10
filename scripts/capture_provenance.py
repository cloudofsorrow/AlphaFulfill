"""Freeze code, environment and panel fingerprints for an existing V7 run.

Never reads or records API credentials. Run after the V7 command has completed.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CODE_FILES = (
    "solver_backend.py",
    "static/src/base_algorithm/jasin_sinha/dlp.py",
    "static/src/base_algorithm/amil_makhdoumi_wei/method_lp.py",
    "static/src/evolve_v7/run_eoh_v7.py",
    "static/src/evolve_v7/eoh/evolution.py",
    "static/src/evolve_v7/prompts.py",
    "static/src/evolve_v7/evaluator.py",
    "static/src/utils/llm_client.py",
    "scripts/run_v7.py",
)
PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "requests", "coptpy", "openai")


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _panel(path: Path) -> dict:
    if not path.is_dir():
        raise FileNotFoundError(f"panel directory not found: {path}")
    rows = []
    for sub in sorted(path.iterdir()):
        if not sub.is_dir() or not (sub / "meta.json").is_file():
            continue
        arrays = sub / "arrays.npz"
        if not arrays.is_file():
            raise FileNotFoundError(f"instance missing arrays.npz: {sub}")
        rows.append({
            "name": sub.name,
            "meta_sha256": _hash(sub / "meta.json"),
            "arrays_sha256": _hash(arrays),
        })
    if not rows:
        raise ValueError(f"no instances with meta.json and arrays.npz under {path}")
    return {"path": str(path.resolve()), "n_instances": len(rows), "instances": rows}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--train-dir", type=Path)
    parser.add_argument("--val-dir", type=Path)
    parser.add_argument("--test-dir", type=Path)
    parser.add_argument("--out", type=Path, help="default: RUN_DIR/provenance.json")
    args = parser.parse_args()
    if (args.run_dir / "manifest.json").is_file():
        import sys
        sys.path.insert(0, str(ROOT))
        from experiment_store import (RunLock, EventLog, atomic_json, inventory,
            read_json, verify_run, utc_now, seal_artifacts)
        root = args.run_dir.resolve()
        out = args.out or root / "provenance.json"
        with RunLock(root):
            check = verify_run(root)
            if not check["ok"]:
                parser.error(f"run failed verification: {check['errors']}")
            inputs = read_json(root / "inputs.json")
            for supplied, label in ((args.train_dir, "train_source"), (args.val_dir, "validation_source")):
                if supplied is not None and str(supplied.resolve()) != inputs.get(label):
                    parser.error(f"supplied data path differs from launch: {label}")
            report = {"manifest": read_json(root / "manifest.json"),
                      "inputs": inputs,
                      "environment": read_json(root / "provenance/environment.json"),
                      "source_archive": str(root / "provenance/source.tar.gz")}
            if args.test_dir:
                report["terminal_test_panel"] = _panel(args.test_dir)
            atomic_json(out, report, exclusive=True)
            EventLog(root).append("provenance_exported", path=str(out.resolve()), sha256=_hash(out))
            seal_artifacts(root)
        print(f"wrote {out}")
        return 0
    if args.train_dir is None:
        parser.error("legacy runs require --train-dir")
    summary = args.run_dir / "summary.json"
    if not summary.is_file():
        parser.error(f"missing completed run summary: {summary}")
    out = args.out or args.run_dir / "provenance.json"
    if out.exists():
        parser.error(f"refusing to overwrite existing provenance: {out}")

    inputs_path = args.run_dir / "inputs.json"
    if inputs_path.is_file():
        inputs = json.loads(inputs_path.read_text(encoding="utf-8"))
        recorded_train = inputs.get("train_source")
        if recorded_train != str(args.train_dir.resolve()):
            parser.error(
                f"--train-dir does not match run inputs.json ({recorded_train}); "
                "in-memory generated instances cannot be fingerprinted after the run"
            )
        recorded_val = inputs.get("validation_source")
        actual_val = str(args.val_dir.resolve()) if args.val_dir is not None else None
        if recorded_val != actual_val:
            parser.error(f"--val-dir does not match run inputs.json ({recorded_val})")
        for name, recorded_hash in (inputs.get("code_sha256") or {}).items():
            if _hash(ROOT / name) != recorded_hash:
                parser.error(f"code changed since run launch: {name}")
        recorded_rules = inputs.get("initial_rules_sha256")
        rules_file = args.run_dir / "rules.md"
        if recorded_rules and _hash(rules_file) != recorded_rules:
            parser.error("rules.md changed since run launch")

    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    run = json.loads(summary.read_text(encoding="utf-8"))
    report = {
        "run_dir": str(args.run_dir.resolve()),
        "model": (run.get("config") or {}).get("model"),
        "lp_solver": json.loads(inputs_path.read_text(encoding="utf-8")).get("lp_solver") if inputs_path.is_file() else None,
        "python": platform.python_version(),
        "packages": versions,
        "code_sha256": {name: _hash(ROOT / name) for name in CODE_FILES},
        "rules_sha256": _hash(args.run_dir / "rules.md") if (args.run_dir / "rules.md").is_file() else None,
        "panels": {"train": _panel(args.train_dir)},
    }
    if args.val_dir is not None:
        report["panels"]["validation"] = _panel(args.val_dir)
    if args.test_dir is not None:
        report["panels"]["test"] = _panel(args.test_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
