"""Run one frozen Astra stage, reusing the v3 evolution engine."""

from __future__ import annotations

import copy
import shutil
from dataclasses import fields
from pathlib import Path
from tempfile import TemporaryDirectory

from astra_api import AstraClient
import decision_engine
from experiment_store import (
    EventLog, ManagedRun, RunLock, atomic_json, capture_console, latest_checkpoint,
    panel_fingerprint, read_json, recover_journal_tail, sha256, verify_events,
)
from formal_loop_decision import public_endpoint
from solver_backend import solver_name
from static.src.config import CONFIG
from static.src.evolve_v7.run_eoh_v7 import (
    _apply_evolution_seed, _compute_dlp_costs, _load_instances_from_dir, parse_args,
)


class AstraEngine(decision_engine.BoundedChannelEoHEngine):
    def __init__(self, cfg, instances, client):
        super().__init__(cfg, instances)
        self.client = client

    def _try_llm(self, *args, **kwargs):
        if self.client.failure:
            return None
        result = super()._try_llm(*args, **kwargs)
        if self.client.failure:
            with self._api_lock:
                self._fatal_llm_error = self.client.failure
        return result


def stage_settings(plan, phase, checkpoint, run):
    options = vars(parse_args(plan["runner_args"]))
    fields_by_name = {field.name for field in fields(decision_engine.V4EoHConfig)}
    values = {k: v for k, v in options.items() if k in fields_by_name}
    values.update(checkpoint["config"] if checkpoint else {})
    values.update(
        max_iters=phase["until_generation"], checkpoint_dir=run, rules_path=run / "rules.md",
        checker_model=phase["checker_model"], select_objectives=tuple(phase["select_objectives"]),
        select_tol=phase["select_tol"], early_stop_patience=phase["early_stop_patience"],
        max_api_calls=phase["max_api_calls"], max_tokens=None, verbose=True,
        dlp_regret_enabled=options["dlp"], consistency_checker_enabled=not options["disable_consistency_checker"],
        checker_repair_enabled=options["checker_repair"],
    )
    return options, decision_engine.V4EoHConfig(**values)


def prepare_run(store, plan, options, training, rules, endpoints):
    run = store.root
    if not (run / "manifest.json").exists():
        arguments = dict(options, output_dir=str(run), max_iters=plan["stage_ends"][0],
                         max_tokens=None, astra_transport=plan["astra_transport"])
        store.initialize(arguments, metadata={"experiment": options["experiment"], "arm": "deepseek-expert"})
    (run / "inputs").mkdir(exist_ok=True)
    train = run / "inputs" / "train"
    if not train.exists():
        with TemporaryDirectory(dir=run / "inputs") as tmp:
            staging = Path(tmp) / "train"
            shutil.copytree(training, staging)
            staging.rename(train)
    if not (run / "rules.md").exists():
        shutil.copyfile(rules, run / "rules.md")
    if not (run / "inputs.json").exists():
        atomic_json(run / "inputs.json", dict(
            train_source=str(training), validation_source=None, lp_solver=solver_name(),
            endpoints=endpoints, eval_seeds=options["eval_seeds"],
            panels={"train": panel_fingerprint(train)},
            initial_rules_sha256=sha256(rules),
            code_sha256=read_json(run / "manifest.json")["code_sha256"],
        ), exclusive=True)
    if not any(event["type"] == "inputs_snapshotted" for event in verify_events(run)):
        store.events.append("inputs_snapshotted", sha256=sha256(run / "inputs.json"),
                            panels=read_json(run / "inputs.json")["panels"])


def execute_stage(run, plan, phase, settings, *, training=None, rules=None, control=False, client_type=AstraClient):
    target = phase["until_generation"]
    prior = plan["stage_ends"][plan["stage_ends"].index(target) - 1] if target != plan["stage_ends"][0] else 0
    if (settings.base_url, settings.model) != (plan["astra_transport"]["base_url"], plan["generator_model"]):
        raise ValueError("Astra endpoint/model differs from the frozen plan")
    if not CONFIG.api.url or not CONFIG.api.api_key:
        raise ValueError("existing gpt-6.1-sol checker route is missing")
    endpoints = {"main": settings.base_url, "checker": public_endpoint(CONFIG.api.url)}
    with RunLock(run):
        if (run / "events.jsonl").exists():
            recover_journal_tail(run)
        store = ManagedRun(run)
        try:
            checkpoint, anchor = latest_checkpoint(run)
        except FileNotFoundError:
            checkpoint, anchor = None, None
        options, cfg = stage_settings(plan, phase, checkpoint, run)
        if checkpoint is None:
            if control or prior:
                raise ValueError("continuation requires a completed checkpoint")
            prepare_run(store, plan, options, training, rules, endpoints)
            _apply_evolution_seed(options["evolution_seed"])
        else:
            if not prior <= checkpoint["iteration"] <= target:
                raise ValueError("checkpoint does not belong to the current phase")
            if not control and prior and not any(r["generation"] == prior for r in checkpoint["human_review_rounds"]):
                raise ValueError("submit the previous DeepSeek review before evolving")
        store.verify_inputs_and_code()
        if read_json(run / "inputs.json")["endpoints"] != endpoints:
            raise ValueError("generator or checker endpoint changed since initialization")
        arguments = dict(read_json(run / "manifest.json")["arguments"], output_dir=str(run),
                         max_iters=target, max_api_calls=cfg.max_api_calls, max_tokens=None)
        store.start(arguments, resume=checkpoint is not None)
        try:
            store.events.append("scheduled_phase_applied", generation=prior, target_generation=target,
                                endpoints=endpoints, phase=phase, control=control,
                                source_checkpoint=sha256(anchor) if anchor else None)
            with capture_console(store.attempt / "console.log"):
                instances = _load_instances_from_dir(run / "inputs" / "train")
                with client_type(settings, timeout=plan["astra_transport"]["read_timeout_seconds"],
                                 effort=plan["astra_transport"]["reasoning_effort"]) as client:
                    engine = AstraEngine(cfg, instances, client)
                    engine.resume()
                    if engine.budget_api_calls > cfg.max_api_calls:
                        raise ValueError("scheduled ordinary budget is below already charged calls")
                    if control and engine.iteration == prior:
                        engine.best_stop_cost = min(i.result.cost_real for i in engine.population)
                        engine.best_stop_objectives = {}
                        engine.iters_without_improvement = 0
                        store.events.append("control_phase_reset", generation=prior, target_generation=target)
                    if cfg.dlp_regret_enabled and not engine.dlp_costs:
                        engine.dlp_costs = _compute_dlp_costs(instances)
                    # The archived engine has no transport parameter. Scope the
                    # injection to this worker; the checker uses its own client.
                    original = decision_engine.get_response
                    decision_engine.get_response = client.generate
                    try:
                        if engine.iteration < target or not engine.population:
                            engine.run()
                        engine._raise_if_fatal_llm_error()
                    finally:
                        decision_engine.get_response = original
            final, _ = latest_checkpoint(run)
            stop = "stage_limit"
            if final["iteration"] < target:
                stop = "api_budget" if final["budget_api_calls"] >= cfg.max_api_calls else "early_stop"
            store.finish("completed", generation=final["iteration"], phase_target=target, stop_reason=stop)
            return final
        except BaseException as exc:
            store.finish("interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=str(exc))
            raise
