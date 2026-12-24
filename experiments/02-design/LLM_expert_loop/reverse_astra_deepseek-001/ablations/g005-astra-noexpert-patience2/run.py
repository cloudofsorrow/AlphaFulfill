"""One unguided Astra stage from the pre-review g005 population."""

import argparse
import json
from pathlib import Path
import socket
import sys

HERE = Path(__file__).resolve().parent
SESSION = HERE.parents[1]
sys.path.insert(0, str(SESSION))

from run_experiment import ReverseSession, clone_branch, read_settings
from evolve import execute_stage, stage_settings
from experiment_store import ROOT, RunLock, atomic_json, latest_checkpoint, read_json, sha256, source_files, verify_run

SOURCE = SESSION / "runs/astra-evolution-001-g005"
RUN = HERE / "run"
PLAN = HERE / "plan.json"


def initialize():
    with RunLock(HERE):
        if PLAN.exists():
            return
        session = ReverseSession("astra-deepseek-001", base=SESSION)
        frozen = session.config()
        for directory, entries in ((SESSION, frozen["reverse_sources"]),
                                   (SESSION.parent, frozen["decision_sources"])):
            if any(sha256(directory / name) != digest for name, digest in entries.items()):
                raise ValueError("the frozen Astra execution code changed")
        plan = session.plan
        source = read_json(SOURCE / "parent.json")
        original = Path(source["run_dir"]) / source["checkpoint"]["path"]
        if source["generation"] != 5 or sha256(original) != source["checkpoint"]["sha256"]:
            raise ValueError("the known pre-review g005 anchor no longer matches")
        before = read_json(original)
        if before["human_review_rounds"] or any(i.get("human_tags") for i in before["population"]):
            raise ValueError("g005 source already has expert feedback")
        plan.update(
            name="g005 Astra no-expert control with patience=2",
            stage_ends=[5, 11],
            phases=[plan["phases"][0], dict(plan["phases"][1], early_stop_patience=2)],
            review_generations=[],
            review_target_policies={},
            review_goals={},
            ablation=dict(guidance=False, fork_generation=5, source_checkpoint=str(original),
                          source_checkpoint_sha256=sha256(original)),
        )
        recorded = read_json(SOURCE / "manifest.json")["code_sha256"]
        current = {str(path.relative_to(ROOT)): sha256(path) for path in source_files()}
        differences = {path for path in recorded.keys() | current.keys()
                       if recorded.get(path) != current.get(path)}
        additions = {path for path in current.keys() - recorded.keys()
                     if path.startswith(("static/src/base_algorithm/hdpo_fc/",
                                         "static/src/base_algorithm/our_method_e1/"))}
        unexpected = differences - additions - {"static/src/config.py"}
        if unexpected:
            raise ValueError(f"unmatched implementation changes: {sorted(unexpected)}")
        clone_branch(SOURCE, 5, RUN, code_policy="record-current" if differences else "strict")
        copied, _ = latest_checkpoint(RUN)
        for name in ("population", "runtime_state", "api_calls", "budget_api_calls", "human_review_rounds"):
            if copied[name] != before[name]:
                raise ValueError(f"g005 anchor {name} changed during cloning")
        atomic_json(PLAN, plan, exclusive=True)


def start():
    with RunLock(HERE):
        plan = read_json(PLAN)
        phase = plan["phases"][-1]
        checkpoint, _ = latest_checkpoint(RUN)
        status = read_json(RUN / "status.json")
        if status["state"] == "completed" and status.get("phase_target") == phase["until_generation"]:
            print(json.dumps(status, ensure_ascii=False, indent=2))
            return
        if checkpoint["human_review_rounds"] or any(i.get("human_tags") for i in checkpoint["population"]):
            raise ValueError("expert tags found in the unguided control")
        if checkpoint["iteration"] == 5 and not verify_run(RUN, check_current_code=True)["ok"]:
            raise ValueError("g005 control failed integrity verification")
        settings = read_settings()
        try:
            with socket.socket():
                pass
        except PermissionError:
            raise RuntimeError("this execution environment blocks network sockets; Astra has not been called") from None
        print(f"Starting unguided Astra from g{checkpoint['iteration']:03d} to g011 with patience=2",
              flush=True)
        execute_stage(RUN, plan, phase, settings, control=True)
        print(json.dumps(read_json(RUN / "status.json"), ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["init", "status", "start"])
    args = parser.parse_args()
    if args.action == "init":
        initialize()
    elif args.action == "start":
        start()
    else:
        plan = read_json(PLAN)
        checkpoint, _ = latest_checkpoint(RUN)
        _, cfg = stage_settings(plan, plan["phases"][-1], checkpoint, RUN)
        print(json.dumps(dict(
            run=str(RUN), status=read_json(RUN / "status.json")["state"],
            completed_generation=checkpoint["iteration"], target_generation=cfg.max_iters,
            patience=cfg.early_stop_patience, objectives=cfg.select_objectives,
            ordinary_calls_inherited=read_json(RUN / "parent_evidence/checkpoint.json")["budget_api_calls"],
            expert_guidance=False,
        ), indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(str(exc))
