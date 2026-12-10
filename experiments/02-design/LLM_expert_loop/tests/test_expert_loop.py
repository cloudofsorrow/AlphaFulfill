"""Offline contract tests: real V7 plumbing, no provider requests."""
import copy
from pathlib import Path
import sys

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import expert_loop as loop
import offline_rehearsal as rehearsal


@pytest.fixture
def session(tmp_path):
    return rehearsal.initialize("test-session", tmp_path)


@pytest.fixture
def reviewing(session):
    rehearsal.stage(session)
    return session


def test_init_preview_and_duplicate_do_not_launch(session, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("preview must not spawn any subprocess")
    monkeypatch.setattr(loop.subprocess, "Popen", forbidden)
    preview = session.advance()
    assert preview["execute"] is False
    assert preview["target_generation"] == 2
    assert preview["argv"][preview["argv"].index("--model") + 1] == "deepseek-v4-pro"
    assert not session.run.exists()
    assert session.state()["executed"] is False
    with pytest.raises(FileExistsError):
        session.init(HERE / "templates/pilot.json")
    with pytest.raises(ValueError, match="invalid session"):
        loop.Session("../escape")
    with pytest.raises(ValueError, match="offline rehearsal"):
        session.advance(execute=True)


def test_real_runner_review_and_resume(tmp_path):
    report = rehearsal.rehearse("end-to-end", tmp_path)
    assert report["real_api_calls"] == 0
    assert report["feedback_seen_in_next_generation"]
    assert report["idempotent_submit"]
    assert report["generations"] == [2, 3]


def test_export_has_all_population_training_metrics_and_logs(reviewing):
    folder = reviewing.workspace / "rounds/g00002/packet"
    index = loop.read_json(folder / "index.json")
    population = loop.read_json(folder / "population.json")
    assert len(population) >= 2
    assert set(index["candidate_ids"]) == {i["id"] for i in population}
    assert len(list((folder / "population").iterdir())) == len(population)
    assert list((folder / "training").rglob("arrays.npz"))
    summary = loop.read_json(folder / "training_summary.json")
    assert summary[0]["arrays"]["S"]["shape"]
    assert (folder / "evolve.log").is_file()
    assert list((folder / "logs/llm_raw").rglob("prompt.txt"))
    assert (folder / "history/consistency_history.json").is_file()
    assert all(i["result"]["cost_real"] >= 0 for i in population)
    assert not list(folder.rglob("config.py"))
    with pytest.raises(ValueError, match="cannot advance"):
        reviewing.advance()


@pytest.mark.parametrize("target", ["packet", "individual", "extra", "hidden", "symlink"])
def test_tampering_is_rejected(reviewing, target):
    feedback = rehearsal.feedback_for(reviewing)
    if target == "packet":
        path = next((reviewing.workspace / "rounds/g00002/packet/population").glob("*/presolve.py"))
        path.chmod(0o644)  # same-owner permissions are not a security boundary
        path.write_text(path.read_text() + "\n# tampered\n")
    elif target == "individual":
        path = next((reviewing.run / "individuals").glob("*/dispatch.py"))
        path.write_text(path.read_text() + "\n# tampered\n")
    elif target == "symlink":
        (reviewing.run / "injected-link").symlink_to("summary.json")
    else:
        (reviewing.run / (".hidden" if target == "hidden" else "unexpected.txt")).write_text("tampered")
    with pytest.raises(ValueError, match="changed|symlink"):
        reviewing.submit(feedback)
    assert reviewing.state()["state"] == "integrity_failed"
    assert not (reviewing.workspace / "rounds/g00002/receipt.json").exists()


@pytest.mark.parametrize("problem", ["stale", "unknown", "too_many", "extra_field"])
def test_invalid_feedback_is_rejected_without_writes(reviewing, problem):
    path = rehearsal.feedback_for(reviewing)
    payload = loop.read_json(path)
    if problem == "stale":
        payload["checkpoint_sha256"] = "0" * 64
    elif problem == "unknown":
        payload["tags"][0]["candidate_ids"] = [999999]
    elif problem == "too_many":
        payload["tags"].append(copy.deepcopy(payload["tags"][0]))
    else:
        payload["source_code"] = "do not accept source patches"
    loop.atomic_json(path, payload)
    before = loop.tree_hashes(reviewing.run)
    with pytest.raises(ValueError):
        reviewing.submit(path)
    assert before == loop.tree_hashes(reviewing.run)


def test_blocked_no_action_and_fake_receipt(reviewing):
    folder = reviewing.workspace / "rounds/g00002"
    # The initialized placeholder is blocked, never silently interpreted as no_action.
    assert reviewing.submit(folder / "feedback.json")["committed"] is False
    assert reviewing.state()["state"] == "awaiting_review"
    path = rehearsal.feedback_for(reviewing, "no_action")
    loop.atomic_json(folder / "receipt.json", {"committed": True, "feedback_sha256": loop.sha256(path)})
    receipt = reviewing.submit(path)
    assert receipt["committed"]
    checkpoint, _ = loop.latest_checkpoint(reviewing.run)
    assert checkpoint["human_review_rounds"][-1]["decision"] == "no_action"
    assert checkpoint["early_stopping"]["iterations_without_improvement"] == 0
    assert all(not i["human_tags"] for i in checkpoint["population"])


def test_interrupted_commit_recovers_once(reviewing, monkeypatch):
    path = rehearsal.feedback_for(reviewing)
    original = loop.commit_checkpoint
    def crash(*args, **kwargs):
        raise RuntimeError("simulated crash after event and tag projection writes")
    monkeypatch.setattr(loop, "commit_checkpoint", crash)
    with pytest.raises(RuntimeError, match="simulated crash"):
        reviewing.submit(path)
    monkeypatch.setattr(loop, "commit_checkpoint", original)
    receipt = reviewing.submit(path)
    assert receipt["committed"]
    events = [e for e in loop.verify_events(reviewing.run) if e["type"] == "human_review"]
    assert len(events) == 1
    checkpoint, _ = loop.latest_checkpoint(reviewing.run)
    assert len(checkpoint["human_review_rounds"]) == 1
    assert loop.verify_run(reviewing.run)["ok"]


def test_receipt_committed_before_state_update_recovers(reviewing, monkeypatch):
    path = rehearsal.feedback_for(reviewing)
    original = reviewing.save
    monkeypatch.setattr(reviewing, "save", lambda *_: (_ for _ in ()).throw(RuntimeError("state crash")))
    with pytest.raises(RuntimeError, match="state crash"):
        reviewing.submit(path)
    monkeypatch.setattr(reviewing, "save", original)
    assert reviewing.submit(path)["committed"]
    assert reviewing.state()["state"] == "ready"
    assert reviewing.state()["stage_index"] == 1


def test_failure_wait_and_retry_keeps_same_budget(session):
    state = session.state()
    state.update(state="running", attempt="fake-failure")
    session.save(state)
    (session.control / "runner-worker-fake-failure.log").write_text("HTTP 402 payment failed")
    session.finish_stage(1)
    assert session.state()["state"] == "waiting_external"
    assert (session.workspace / "incidents/fake-failure/logs").is_dir()
    with pytest.raises(ValueError, match="--retry"):
        session.advance()
    preview = session.advance(retry=True)
    assert preview["argv"][preview["argv"].index("--max-api-calls") + 1] == "20"
    assert not session.run.exists()


def test_lost_worker_and_redaction(session, monkeypatch):
    state = session.state()
    state.update(state="running", attempt="lost", worker_pid=123456789)
    session.save(state)
    assert session.status()["state"] == "interrupted"
    monkeypatch.setenv("LLM_DEEPSEEK_API_KEY", "secret-without-prefix")
    text = loop.redact('API_KEY="secret-without-prefix" Authorization: Bearer abc123 sk-othersecret')
    assert "secret-without-prefix" not in text and "abc123" not in text and "sk-othersecret" not in text
    (session.control / "runner-worker-lost.log").write_text("TOKEN=secret-without-prefix\ntraceback complete\n")
    session.logs()
    public = (session.workspace / "runtime/runner-worker-lost.log").read_text()
    assert "secret-without-prefix" not in public and "traceback complete" in public


def test_lost_worker_after_stage_completion_finalizes_existing_packet(reviewing):
    before = loop.tree_hashes(reviewing.run)
    state = reviewing.state()
    state.update(state="running", worker_pid=123456789, runner_pid=None)
    reviewing.save(state)
    assert reviewing.status()["state"] == "awaiting_review"
    assert loop.tree_hashes(reviewing.run) == before


def test_retry_preview_is_read_only_and_execute_recovers_partial_journal(reviewing, monkeypatch):
    state = reviewing.state()
    state.update(state="interrupted", offline=False)
    reviewing.save(state)
    journal = reviewing.run / "events.jsonl"
    with journal.open("ab") as stream:
        stream.write(b'{"partial":')
    before = journal.read_bytes()
    reviewing.advance(retry=True)
    assert journal.read_bytes() == before
    class Worker:
        pid = 123456789
    monkeypatch.setattr(loop.subprocess, "Popen", lambda *a, **k: Worker())
    reviewing.advance(retry=True, execute=True)
    assert journal.read_bytes().endswith(b"\n")
    assert list((reviewing.run / "recovery").glob("journal-tail-*.bin"))
    assert loop.verify_events(reviewing.run)


def test_worker_timeout_terminates_only_its_child(session, monkeypatch):
    state = session.state()
    state.update(state="launching", attempt="timeout", command=["fake-runner"])
    session.save(state)
    class Process:
        pid = 987654321
        returncode = None
        def poll(self):
            return self.returncode
        def wait(self, timeout=None):
            self.returncode = -15
            return self.returncode
    process = Process()
    calls = []
    monkeypatch.setattr(loop.subprocess, "Popen", lambda *a, **k: process)
    times = iter([0, 20000])
    monkeypatch.setattr(loop.time, "monotonic", lambda: next(times))
    monkeypatch.setattr(loop.os, "killpg", lambda pid, sig: calls.append((pid, sig)))
    with rehearsal.offline_models():
        session.worker("timeout")
    assert calls == [(process.pid, loop.signal.SIGTERM)]
    assert session.state()["stop_reason"] == "stage_timeout"
    assert (session.workspace / "incidents/timeout/incident.json").exists()


def test_real_background_worker_with_offline_runner(session, tmp_path):
    import subprocess
    driver = tmp_path / "offline_driver.py"
    driver.write_text(
        "import sys\n"
        f"sys.path.insert(0, {str(HERE)!r})\n"
        "from offline_rehearsal import offline_models\n"
        "from static.src.evolve_v7.run_eoh_v7 import main\n"
        "with offline_models():\n"
        "    code = main(sys.argv[1:])\n"
        "raise SystemExit(code)\n")
    command = session.advance()["argv"]
    command[1] = str(driver)
    state = session.state()
    state.update(state="launching", attempt="background-offline", command=command)
    session.save(state)
    with (tmp_path / "worker.log").open("w") as output:
        import os
        environment = dict(os.environ, LLM_DEEPSEEK_API_KEY="OFFLINE-NO-CREDENTIAL",
                           LLM_DEEPSEEK_URL="https://offline.invalid/v1")
        worker = subprocess.Popen([sys.executable, str(HERE / "expert_loop.py"),
            "--base", str(session.base), "--session", session.id,
            "_worker", "--attempt", "background-offline"], stdout=output, stderr=subprocess.STDOUT, env=environment)
        assert worker.wait(timeout=60) == 0, (tmp_path / "worker.log").read_text()
    assert session.state()["state"] == "awaiting_review"
    assert session.state()["returncode"] == 0
    assert (session.workspace / "runtime/run/evolve.log").exists()


def test_run_ending_short_of_target_is_not_review(reviewing):
    # Reclassify an existing complete generation as a shorter-than-requested run.
    state = reviewing.state()
    state.update(stage_index=1, state="running")
    reviewing.save(state)
    result = reviewing.finish_stage(0)
    assert result["state"] == "early_stop"
    assert not (reviewing.workspace / "rounds/g00003").exists()


def test_partial_generation_failure_does_not_stop_evolution(session, monkeypatch):
    from static.src.evolve_v7.eoh import evolution
    from static.src.evolve_v7.run_eoh_v7 import main
    from static.src.utils.llm_client import EmptyResponseError
    preview = session.advance()
    state = session.state()
    state.update(state="running", attempt="offline-partial-failure")
    session.save(state)
    with rehearsal.offline_models():
        original = evolution.get_response
        calls = 0
        def sometimes_empty(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 3:  # after successful initialization, fail one mutation
                raise EmptyResponseError("OFFLINE empty final content after retry exhaustion")
            return original(*args, **kwargs)
        with monkeypatch.context() as patch:
            patch.setattr(evolution, "get_response", sometimes_empty)
            assert main(preview["argv"][2:]) == 0
    session.finish_stage(0)
    checkpoint, _ = loop.latest_checkpoint(session.run)
    assert checkpoint["iteration"] == 2
    assert checkpoint["config"]["max_tokens"] == 80000
    assert session.state()["state"] == "awaiting_review"
    assert any(record.get("status") == "failed" for record in loop.read_json(session.run / "llm_log.json"))
