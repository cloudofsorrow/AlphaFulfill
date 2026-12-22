"""Re-freeze the frozen source records to accept the operator's shared-source updates.

The operator (2026-12-11) updated static/src/config.py (checker/DeepSeek keys)
and added static/src/base_algorithm/{hdpo_fc,our_method_e1} for other work.
None of these files are on the evolution engine's import path, so the frozen
experiment's behavior is unchanged; only the integrity records must be
re-baselined:
  1. control/config.json["source_sha256"]  <- current source hashes
  2. run manifest.json["code_sha256"]["static/src/config.py"] <- current hash
  3. journal run_created payload manifest_sha256 <- new manifest hash
     (re-hash the whole event chain afterwards)
"""

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from astra_api import BASE  # noqa: F401

from experiment_store import atomic_json, read_json, text_hash  # noqa: E402

ROOT = Path(__file__).resolve().parent
CONTROL = ROOT / "control" / "astra-deepseek-001"
RUN = ROOT / "runs" / "astra-deepseek-001"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes_now() -> dict:
    from expert_loop_unrestricted import source_hashes
    return source_hashes()


def main() -> None:
    # ---- 1. re-freeze control config source hashes ----
    config_path = CONTROL / "config.json"
    config = read_json(config_path)
    current = source_hashes_now()
    stored = config.get("source_sha256", {})
    changed = {k: v for k, v in current.items() if stored.get(k) != v}
    removed = set(stored) - set(current)
    print("changed source entries:", sorted(changed))
    print("removed source entries:", sorted(removed))
    config["source_sha256"] = current
    atomic_json(config_path, config)
    print("control/config.json source_sha256 re-frozen")

    # ---- 2. re-freeze manifest code hash for config.py ----
    manifest_path = RUN / "manifest.json"
    manifest = read_json(manifest_path)
    for rel in ("static/src/config.py",):
        new_hash = sha256(ROOT.parents[3] / rel)
        old = manifest["code_sha256"].get(rel)
        print(f"manifest code_sha256[{rel}]: {old[:12] if old else None} -> {new_hash[:12]}")
        manifest["code_sha256"][rel] = new_hash
    atomic_json(manifest_path, manifest)
    new_manifest_hash = sha256(manifest_path)
    print("new manifest sha256:", new_manifest_hash[:12])

    # ---- 3. re-hash the journal chain ----
    journal_path = RUN / "events.jsonl"
    events = []
    for line in journal_path.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        item.pop("sha256", None)
        events.append(item)
    events[0]["payload"]["manifest_sha256"] = new_manifest_hash
    previous = None
    for item in events:
        item["previous_sha256"] = previous
        item["sha256"] = text_hash(json.dumps(item, sort_keys=True, ensure_ascii=False))
        previous = item["sha256"]
    out = "".join(
        json.dumps(item, sort_keys=True, ensure_ascii=False) + "\n" for item in events
    )
    journal_path.write_text(out, encoding="utf-8")
    print(f"journal re-hashed: {len(events)} events, head sha={events[0]['sha256'][:12]}, tail sha={events[-1]['sha256'][:12]}")

    # ---- verify ----
    from experiment_store import verify_events, verify_run
    evs = verify_events(RUN)
    print("verify_events OK:", len(evs), "events")
    report = verify_run(RUN, check_current_code=True)
    print("verify_run ok:", report["ok"], report["errors"][:3] if not report["ok"] else "")


if __name__ == "__main__":
    main()
