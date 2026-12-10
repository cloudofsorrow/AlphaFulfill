#!/usr/bin/env python3
"""Exercise the real V7 runner/checkpoints with synthetic LLM replies, no network.

This is a plumbing demonstration, not DeepSeek generation or an Astra review.
The learnability verdict is bypassed for deterministic fixture policies only.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack
import json
from pathlib import Path
import socket
import sys
import threading
from unittest.mock import patch
import uuid

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from expert_loop import Session, ROOT, atomic_json, read_json, latest_checkpoint, RunLock, utc_now, verify_run


@contextmanager
def offline_models():
    from static.src.config import CONFIG
    from static.src.evolve_v7.baselines import SIMPLE_PRESOLVE, SCORE_DISPATCH
    from static.src.evolve_v7.eoh import evolution
    from static.src.utils.llm_client import LLMResponse
    counter = 0
    lock = threading.Lock()
    prompts = []

    def response(prompt, **kwargs):
        nonlocal counter
        with lock:
            counter += 1
            count = counter
            prompts.append(prompt)
        if "FIXED PRESOLVE" in prompt:
            code = "# DISPATCH_STRATEGY: deterministic offline baseline fixture\n" + SCORE_DISPATCH
        else:
            code = ("# PRESOLVE_PURPOSE: offline baseline information fixture\n"
                    "# ARTIFACT_DATA_SCHEMA: same as SIMPLE_PRESOLVE\n" + SIMPLE_PRESOLVE)
        code += f"\n# OFFLINE synthetic response {count}; not a model result\n"
        return LLMResponse(content="```python\n" + code + "\n```", reasoning_content="OFFLINE fixture",
                           finish_reason="stop", usage={}, raw={"offline": True})

    def checker(population, **kwargs):
        return [dict(individual_id=i.id, parse_ok=True, presolve_consistent=True,
                     dispatch_consistent=True, presolve_issues=[], dispatch_issues=[],
                     human_tag_verdicts=[], consistency_tag_verdicts=[]) for i in population]

    def denied(*args, **kwargs):
        raise AssertionError("Network access is forbidden in offline rehearsal")

    with ExitStack() as stack:
        stack.enter_context(patch.object(socket.socket, "connect", denied))
        stack.enter_context(patch.object(socket, "create_connection", denied))
        stack.enter_context(patch.object(evolution, "get_response", response))
        stack.enter_context(patch.object(evolution, "check_population", checker))
        stack.enter_context(patch.object(evolution._PresolveLearnability, "is_learnable", return_value=True))
        stack.enter_context(patch.object(CONFIG.deepseek, "url", "https://offline.invalid/v1"))
        stack.enter_context(patch.object(CONFIG.deepseek, "api_key", "OFFLINE-NO-CREDENTIAL"))
        yield prompts


def initialize(session_id, base):
    from static.src.scenarios.jasin_sinha import make_instance
    base = Path(base).resolve()
    training = base / "fixtures" / session_id / "training"
    if training.exists():
        raise FileExistsError("offline fixture exists; use a fresh session ID")
    training.mkdir(parents=True)
    tiny = make_instance(n_regions=2, n_facilities=2, n_items=3,
                         n_order_types=3, max_order_size=2, T=20, theta=1, seed=88001)
    tiny.save(training, name="tiny_OFFLINE")
    plan = read_json(HERE / "templates/pilot.json")
    plan["name"] = "OFFLINE synthetic plumbing walkthrough"
    args = plan["runner_args"]
    args[args.index("--train-instances-dir") + 1] = str(training)
    args[args.index("--min-presolve-methods") + 1] = "0"
    args[args.index("--evaluation-timeout-seconds") + 1] = "30"
    template = training.parent / "offline-plan.json"
    atomic_json(template, plan)
    session = Session(session_id, base=base)
    session.init(template)
    state = session.state()
    state["offline"] = True
    session.save(state)
    return session


def stage(session):
    from static.src.evolve_v7.run_eoh_v7 import main as run_main
    preview = session.advance()
    with RunLock(session.control):
        state = session.state()
        state.update(state="running", attempt="offline-" + uuid.uuid4().hex,
                     target_generation=preview["target_generation"], started_at=utc_now())
        session.save(state)
    with offline_models() as prompts:
        code = run_main(preview["argv"][2:])
    with RunLock(session.control):
        session.finish_stage(code)
    return prompts


def feedback_for(session, decision="tag"):
    folder = session.workspace / "rounds" / "g00002"
    feedback = read_json(folder / "feedback.json")
    ids = read_json(folder / "packet/index.json")["candidate_ids"]
    feedback.update(decision=decision, rationale="OFFLINE interface exercise, not an Astra judgment.", tags=[])
    if decision == "tag":
        feedback["tags"] = [dict(id="offline-scarcity", candidate_ids=ids, scope="dispatch",
            title="OFFLINE example: inventory opportunity cost",
            instruction="Explore conserving scarce stock when comparing shipment alternatives.",
            rationale="Synthetic example only; no measured improvement is claimed."),
            dict(id="offline-schema", candidate_ids=ids, scope="presolve",
            title="OFFLINE example: document information consumption",
            instruction="Keep the artifact schema explicit and explain how dispatch consumes it.",
            rationale="Exercise multi-tag atomic submission and inherited feedback prompts.")]
    atomic_json(folder / "feedback.json", feedback)
    (folder / "review.md").write_text("# OFFLINE demonstration\n\nSynthetic feedback exercises the interface only. No Astra model was invoked.\n")
    return folder / "feedback.json"


def rehearse(session_id, base):
    session = initialize(session_id, base)
    stage(session)
    assert session.state()["state"] == "awaiting_review"
    before, _ = latest_checkpoint(session.run)
    feedback = feedback_for(session)
    receipt = session.submit(feedback)
    assert session.submit(feedback) == receipt
    reviewed, _ = latest_checkpoint(session.run)
    assert len(reviewed["human_review_rounds"]) == 1
    assert all(len(i["human_tags"]) == 2 for i in reviewed["population"])
    prompts = stage(session)
    final, _ = latest_checkpoint(session.run)
    assert final["iteration"] == 3 and final["api_calls"] > before["api_calls"]
    assert any("offline-scarcity" in p for p in prompts)
    assert verify_run(session.run)["ok"]
    assert session.state()["state"] == "finished"
    report = dict(offline=True, real_api_calls=0, astra_invoked=False,
        real_v7_runner=True, real_simulator=True, real_checkpoint_resume=True,
        synthetic_llm=True, synthetic_checker=True, learnability_gate_bypassed=True,
        generations=[2, 3], feedback_tags=2, review_events=1,
        idempotent_submit=True, feedback_seen_in_next_generation=True,
        run_integrity_verified=True, workspace=str(session.workspace))
    atomic_json(session.workspace / "OFFLINE_REPORT.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", default="offline-walkthrough-001")
    parser.add_argument("--base", type=Path, default=HERE)
    args = parser.parse_args()
    print(json.dumps(rehearse(args.session, args.base), ensure_ascii=False, indent=2))
