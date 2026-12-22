"""Contract tests for the real wrapper and a small offline V7 run."""

import json
import socket
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import astra_api
import run_experiment as experiment
from evolve import execute_stage
from experiment_store import atomic_json, latest_checkpoint, read_json, verify_run


SETTINGS = astra_api.Settings("https://api.openai.com/v1", "gpt-6-astra", ("offline-one", "offline-two"))


class Stream:
    def __enter__(self):
        return iter([SimpleNamespace(type="response.completed", response=SimpleNamespace(
            output_text="ASTRA_OK", usage=None, id="fixture", status="completed", model=SETTINGS.model))])

    def __exit__(self, *exc):
        pass


@pytest.mark.parametrize("key_count", [2, 3])
@pytest.mark.parametrize("failure_mode", ["fallback", "permanent", "transient"])
def test_official_request_and_key_fallback(key_count, failure_mode):
    keys = (*SETTINGS.keys, "offline-three")[:key_count]
    settings = replace(SETTINGS, keys=keys)
    calls = []

    class Unauthorized(RuntimeError):
        status_code = 401

    def factory(**client):
        class Fake:
            def __init__(self):
                self.responses = SimpleNamespace(create=self.create)

            def create(self, **request):
                calls.append((client["api_key"], request))
                if failure_mode == "permanent":
                    raise Unauthorized("mock secret which must not appear in errors")
                if client["api_key"] != keys[-1] or failure_mode == "transient":
                    raise RuntimeError("mock secret which must not appear in errors")
                return Stream()

            def close(self):
                pass

        assert client["timeout"].read == 2400
        assert client["max_retries"] == 0
        return Fake()

    with astra_api.AstraClient(settings, factory=factory) as client:
        if failure_mode != "fallback":
            with pytest.raises(astra_api.AstraUnavailable, match="ASTRA_ALL_KEYS_FAILED") as captured:
                client.generate("test", model=SETTINGS.model)
            assert "mock secret" not in str(captured.value)
            with pytest.raises(astra_api.AstraUnavailable):
                client.generate("cannot be sent after all keys failed", model=SETTINGS.model)
        else:
            assert client.generate("test", model=SETTINGS.model).content == "ASTRA_OK"
            assert client.generate("again", model=SETTINGS.model).content == "ASTRA_OK"
    expected = {
        "fallback": [*keys, keys[-1]],
        "permanent": list(keys),
        "transient": [*keys, *keys],
    }
    assert [key for key, _ in calls] == expected[failure_mode]
    assert calls[0][1] == dict(model=SETTINGS.model, input="test", stream=True, store=False, reasoning={"effort": "high"})


def test_settings_accept_third_key(tmp_path):
    config = tmp_path / "astra_api.local.json"
    config.write_text(json.dumps(dict(base_url=SETTINGS.base_url, model=SETTINGS.model,
                                      api_keys=[*SETTINGS.keys, " offline-three "])))
    assert astra_api.read_settings(config).keys == (*SETTINGS.keys, "offline-three")


def test_installed_sdk_decodes_responses_stream():
    def respond(request):
        assert request.url.path == "/v1/responses"
        assert "max_output_tokens" not in json.loads(request.content)
        event = dict(type="response.completed", response=dict(
            id="resp_fixture", model=SETTINGS.model, status="completed", output=[
                dict(type="message", status="completed", role="assistant", id="msg_fixture",
                     content=[dict(type="output_text", text="ASTRA_OK", annotations=[])])],
            usage=dict(input_tokens=3, output_tokens=4, total_tokens=7),
        ))
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"},
                              text=f"event: response.completed\ndata: {json.dumps(event)}\n\n")

    def factory(**kwargs):
        return OpenAI(http_client=httpx.Client(transport=httpx.MockTransport(respond)), **kwargs)

    with astra_api.AstraClient(SETTINGS, factory=factory) as client:
        reply = client.generate("fixture", model=SETTINGS.model)
    assert reply.content == "ASTRA_OK"
    assert (reply.usage["prompt_tokens"], reply.usage["completion_tokens"], reply.usage["total_tokens"]) == (3, 4, 7)


def test_native_mainline_and_controls(tmp_path, monkeypatch):
    import decision_engine
    import evolve
    from static.src.evolve_v7.baselines import SCORE_DISPATCH
    from static.src.utils.llm_client import LLMResponse

    def deny(*args, **kwargs):
        raise AssertionError("synthetic integration test must stay offline")

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(experiment, "read_settings", lambda **kwargs: SETTINGS)
    monkeypatch.setattr(evolve.CONFIG.api, "url", "https://checker.invalid/v1")
    monkeypatch.setattr(evolve.CONFIG.api, "api_key", "OFFLINE-CHECKER")
    monkeypatch.setattr(decision_engine, "check_population", lambda population, **kwargs: [])
    monkeypatch.setattr(experiment, "RULES", experiment.BASE / "control/astra-deepseek-001/rules.md")
    real_plan = experiment.plan_for(SETTINGS)
    args = real_plan["runner_args"]
    training = experiment.LEGACY / "fixtures/offline-walkthrough-001/training"
    for flag, value in {
        "--train-instances-dir": str(training), "--pop-size": "3", "--n-presolve-init": "0",
        "--min-presolve-methods": "0", "--presolve-offspring": "0", "--dispatch-offspring": "1",
        "--llm-concurrency": "2", "--eval-concurrency": "1",
    }.items():
        args[args.index(flag) + 1] = value
    args.remove("--dlp")
    args.remove("--usage-gate")
    monkeypatch.setattr(experiment, "plan_for", lambda settings: real_plan)

    count = 0

    class FixtureClient:
        failure = None

        def __init__(self, settings, **kwargs):
            assert settings == SETTINGS

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def generate(self, prompt, **kwargs):
            nonlocal count
            count += 1
            code = "# DISPATCH_STRATEGY: synthetic test dispatch\n" + SCORE_DISPATCH + f"\n# Fixture {count}"
            return LLMResponse(f"```python\n{code}\n```", "", "stop", {}, {"offline": True})

    session = experiment.ReverseSession(experiment.MAIN, base=tmp_path / "experiment")
    session.init()
    for phase in session.plan["phases"]:
        generation = phase["until_generation"]
        assert session.advance()["target_generation"] == generation
        checkpoint = execute_stage(session.run, session.plan, phase, SETTINGS,
                                   training=session.control / "training", rules=session.control / "rules.md",
                                   client_type=FixtureClient)
        state = session.finish_stage(0)
        if generation == 19:
            assert state["state"] in {"finished", "early_stop"}
            break
        assert state["state"] == "awaiting_review"
        branch = session.base / "runs" / experiment.fork_id(generation)
        fork, _ = latest_checkpoint(branch)
        assert fork["runtime_state"] == checkpoint["runtime_state"]
        assert fork["api_calls"] == checkpoint["api_calls"]
        assert fork["budget_api_calls"] == checkpoint["budget_api_calls"]
        assert all(not candidate["human_tags"] for candidate in fork["population"])
        for original, clone in zip(checkpoint["population"], fork["population"], strict=True):
            assert all(original[key] == clone[key] for key in ("id", "presolve_code", "dispatch_code", "result"))
        folder = session.workspace / "rounds" / f"g{generation:05d}"
        assert experiment.GOALS[generation] in (folder / "packet" / "STAGE_GOAL.md").read_text()
        feedback = read_json(folder / "feedback.json")
        tags = []
        if generation == 5:
            tags = [dict(id="fixture-tag", candidate_ids=[checkpoint["population"][0]["id"]], scope="dispatch",
                         title="Fixture", instruction="Use the fixture dispatch.", rationale="Synthetic evidence.")]
        feedback.update(decision="tag" if tags else "no_action", tags=tags, rationale="Offline fixture review.")
        atomic_json(folder / "feedback.json", feedback)
        receipt = session.submit(folder / "feedback.json")
        assert receipt["committed"] and receipt["code_and_metrics_unchanged"]
        assert session.submit(folder / "feedback.json") == receipt
        applied, _ = latest_checkpoint(session.run)
        assert applied["human_review_rounds"][-1]["reviewer"].startswith("DeepSeek")

    real_stage = execute_stage
    monkeypatch.setattr(experiment, "execute_stage",
                        lambda *args, **kwargs: real_stage(*args, **kwargs, client_type=FixtureClient))
    endings = experiment.controls(session, None, execute=True)
    assert experiment.controls(session, None, execute=True) == endings
    for g in (5, 11, 15):
        branch = session.base / "runs" / experiment.fork_id(g)
        final, _ = latest_checkpoint(branch)
        assert all(not candidate["human_tags"] for candidate in final["population"])
        assert verify_run(branch)["ok"]
    assert verify_run(session.run)["ok"]
