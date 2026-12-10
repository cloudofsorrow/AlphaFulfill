#!/usr/bin/env python3
"""Staged V7 expert workspaces. Preview by default; no API use during init/export.

The trusted control directory is separate from the expert workspace. This is
tamper detection and reproducible orchestration, NOT an OS security sandbox.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
import uuid

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from experiment_store import (EventLog, ManagedRun, RunLock, atomic_json,
    commit_checkpoint, latest_checkpoint, read_json, seal_artifacts, sha256,
    source_files, utc_now, verify_events, verify_run, recover_journal_tail)

SESSION_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")


def tree_hashes(root: Path, *, skip=()) -> dict:
    """Exact set and bytes, including dotfiles. Never follow links or devices."""
    found = {}
    if not root.exists():
        return found
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if relative in skip:
            continue
        if path.is_symlink():
            raise ValueError(f"symlink forbidden: {relative}")
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError(f"nonregular file forbidden: {relative}")
        found[relative] = sha256(path)
    return found


def source_hashes() -> dict:
    files = {str(p.relative_to(ROOT)): sha256(p) for p in source_files()}
    for name in ("expert_loop_unrestricted.py", "templates/AGENTS.md", "templates/pilot.json"):
        path = HERE / name
        files[str(path.relative_to(ROOT))] = sha256(path)
    return files


def process_alive(pid):
    if not pid:
        return False
    try:
        os.kill(pid, 0)
        stat = Path(f"/proc/{pid}/stat")
        return not stat.exists() or stat.read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except ProcessLookupError:
        return False


def assert_equal(label, before, after):
    if before != after:
        changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
        raise ValueError(f"{label} changed: {changed[:15]}")


def redact(text: str) -> str:
    # Keep full diagnostic text, but never publish credentials from the runner.
    for key, value in os.environ.items():
        if any(word in key.upper() for word in ("KEY", "TOKEN", "PASSWORD", "SECRET")) and len(value) >= 6:
            text = text.replace(value, "[REDACTED]")
    text = re.sub(r"sk-[A-Za-z0-9_-]+", "[REDACTED]", text)
    text = re.sub(r"(?i)(bearer\s+)[^\s\"',}]+", r"\1[REDACTED]", text)
    text = re.sub(r'(?i)((?:api[_-]?key|authorization|password|access_token)[\"\x27]?\s*[:=]\s*[\"\x27]?)[^\s\"\x27,}]+',
                  r'\1[REDACTED]', text)
    return text


def copy_text(source, target):
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"invalid source file: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name("." + target.name + "." + uuid.uuid4().hex)
    try:
        temporary.write_text(redact(source.read_text(errors="replace")), encoding="utf-8")
        temporary.chmod(0o444)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def validate_plan(plan):
    if plan.get("schema_version") != 1:
        raise ValueError("unsupported plan schema")
    stages = plan.get("stage_ends", [])
    if not stages or any(type(g) is not int or g < 1 for g in stages) or stages != sorted(set(stages)):
        raise ValueError("stage_ends must be strictly increasing positive generations")
    if plan.get("review_generations") != stages[:-1]:
        raise ValueError("every nonfinal stage requires one review; final stage has none")
    if "max_tags_per_review" not in plan or plan["max_tags_per_review"] is not None:
        raise ValueError("unrestricted reviews require max_tags_per_review=null")
    for name in ("stage_timeout_seconds", "stall_notice_seconds"):
        if type(plan.get(name)) is not int or plan[name] <= 0:
            raise ValueError(f"positive integer required: {name}")
    args = plan.get("runner_args")
    if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
        raise ValueError("runner_args must be a string list")
    flags = [a.split("=", 1)[0] for a in args if a.startswith("--")]
    if len(flags) != len(set(flags)) or any("=" in a for a in args if a.startswith("--")):
        raise ValueError("use unique flags with separate value tokens")
    # Parse using the real runner; do not maintain a divergent CLI schema.
    from static.src.evolve_v7.run_eoh_v7 import parse_args
    reserved = {"--resume", "--output-dir", "--max-iters", "--smoke", "--llm-smoke",
                "--rules", "--val-instances-dir", "--dlp-baseline", "--dlp"}
    if plan.get('workflow') == 'formal_phased_expert':
        reserved.discard('--dlp')
    if any(a.split("=", 1)[0] in reserved for a in args):
        raise ValueError("runner_args override session-managed or held-out options")
    parsed = parse_args(args)
    if parsed.backend != "api" or parsed.model != plan.get("generator_model"):
        raise ValueError("generator model/backend mismatch")
    if parsed.max_api_calls < 1 or parsed.train_instances_dir is None:
        raise ValueError("explicit training panel and positive API budget required")
    train = Path(parsed.train_instances_dir)
    train = train if train.is_absolute() else ROOT / train
    if not train.is_dir():
        raise ValueError("training panel does not exist")
    return parsed, train.resolve()


class Session:
    def __init__(self, session_id, *, base=HERE):
        if not SESSION_RE.fullmatch(session_id):
            raise ValueError("invalid session ID")
        self.id = session_id
        self.base = Path(base).resolve()
        self.control = self.base / "control" / session_id
        self.workspace = self.base / "sessions" / session_id
        self.run = self.base / "runs" / session_id

    def config(self):
        cfg = read_json(self.control / "config.json")
        if sha256(self.control / "plan.json") != cfg["plan_sha256"]:
            raise ValueError("trusted plan changed")
        return cfg

    @property
    def plan(self):
        self.config()
        return read_json(self.control / "plan.json")

    def state(self):
        return read_json(self.control / "state.json")

    def save(self, state):
        state["updated_at"] = utc_now()
        atomic_json(self.control / "state.json", state)
        public = {k: v for k, v in state.items() if k not in {"command"}}
        atomic_json(self.workspace / "status.json", public)

    def status(self):
        with RunLock(self.control):
            state = self.state()
            if state["state"] in {"launching", "running"} and not process_alive(state.get("worker_pid")):
                if process_alive(state.get("runner_pid")):
                    state["warning"] = "worker missing but runner is still alive; do not restart or kill unrelated processes"
                else:
                    # Runner may have finished successfully just before the worker
                    # disappeared. Finalize the existing checkpoint, don't run the
                    # completed stage again or change its packet anchor.
                    if (self.run / "status.json").is_file() and read_json(self.run / "status.json")["state"] == "completed":
                        try:
                            checkpoint, _ = latest_checkpoint(self.run)
                            if checkpoint["iteration"] == self.plan["stage_ends"][state["stage_index"]]:
                                self.check_fixed()
                                return self.finish_stage(0)
                        except (ValueError, OSError) as exc:
                            state.update(state="integrity_failed", error=redact(str(exc)))
                            self.save(state)
                            self.incident(state)
                            return state
                    state.update(state="interrupted", stop_reason="worker_lost")
                    self.save(state)
                    self.incident(state)
            return state

    def init(self, template):
        plan = read_json(template)
        if plan.get('workflow') == 'formal_phased_expert' and type(self) is Session:
            raise ValueError('formal staged plans require formal_loop.py')
        _, train = validate_plan(plan)
        tree_hashes(train)
        if any(p.exists() for p in (self.control, self.workspace, self.run)):
            raise FileExistsError("session ID already exists; no files overwritten")
        self.control.mkdir(parents=True)
        for name in ("rounds", "runtime", "notes", "incidents"):
            (self.workspace / name).mkdir(parents=True, exist_ok=True)
        atomic_json(self.control / "plan.json", plan, exclusive=True)
        atomic_json(self.workspace / "plan.json", plan, exclusive=True)
        shutil.copyfile(HERE / "templates/AGENTS.md", self.workspace / "AGENTS.md")
        interpreter = sys.executable
        # shlex.quote is used for executable instructions, including paths with spaces.
        import shlex
        command = " ".join(shlex.quote(x) for x in (interpreter, str(HERE / "expert_loop_unrestricted.py"), "--session", self.id))
        (self.workspace / "RUNBOOK.md").write_text(
            "# 本次实验操作指南\n\n创建时未启动实验；当前阶段以 status 命令输出为准。\n\n"
            f"包装器：`{command}`\n\n"
            f"```bash\n{command} status\n{command} advance\n{command} logs\n```\n\n"
            "advance 默认预览；真实启动需另行授权后加 --execute。后台进程会运行到下一节点；"
            "用 status/logs 检查，不根据聊天记忆推进。\n\n"
            "节点就绪后，阅读 rounds/gXXXXX/packet 全部材料，填写同级 feedback.json 和 review.md。"
            f"提交：`{command} submit --feedback <feedback.json>`。提交后再次 advance 预览。\n\n"
            f"暂停：`{command} pause --reason <原因>`。故障后恢复预览：`{command} advance --retry`。"
            "只有显式 --retry --execute 才真正恢复；不重置预算。\n\n"
            "真实运行使用现有 CONFIG / LLM_* 环境变量，不将密钥写入工作台。"
            "CLI 不负责选择 Astra；由操作者在 Codex 选择。日志与模型身份不盲化。\n",
            encoding="utf-8")
        # Freeze training inputs now; never derive the first run from a mutable original panel.
        shutil.copytree(train, self.control / "training")
        training_hashes = tree_hashes(self.control / "training")
        if not any(k.endswith("arrays.npz") for k in training_hashes):
            raise ValueError("training panel contains no arrays.npz")
        cfg = dict(schema_version=1, session_id=self.id, created_at=utc_now(), python=interpreter,
                   plan_sha256=sha256(self.control / "plan.json"), source_sha256=source_hashes(),
                   training_sha256=training_hashes,
                   instructions_sha256={n: sha256(self.workspace / n) for n in ("AGENTS.md", "RUNBOOK.md", "plan.json")},
                   security="hash-audited local workspace; OS read/write isolation NOT enforced")
        atomic_json(self.control / "config.json", cfg, exclusive=True)
        for name in cfg["instructions_sha256"]:
            (self.workspace / name).chmod(0o444)
        self.save(dict(schema_version=1, session_id=self.id, state="ready", stage_index=0,
                       generation=0, executed=False, offline=False))
        return self.state()

    def check_fixed(self):
        cfg = self.config()
        assert_equal("source", cfg["source_sha256"], source_hashes())
        assert_equal("training", cfg["training_sha256"], tree_hashes(self.control / "training"))
        assert_equal("workspace instructions", cfg["instructions_sha256"],
                     {n: sha256(self.workspace / n) for n in cfg["instructions_sha256"]})

    def command(self, target):
        cfg = self.config()
        prefix = [cfg["python"], str(ROOT / "scripts/run_v7.py")]
        if (self.run / "manifest.json").exists():
            return prefix + ["--resume", "--output-dir", str(self.run), "--max-iters", str(target)]
        args = list(self.plan["runner_args"])
        i = args.index("--train-instances-dir")
        args[i + 1] = str(self.control / "training")
        return prefix + args + ["--max-iters", str(target), "--output-dir", str(self.run)]

    def advance(self, *, execute=False, retry=False):
        with RunLock(self.control):
            if self.plan.get('workflow') == 'formal_phased_expert' and type(self) is Session:
                raise ValueError('use formal_loop.py to preserve scheduled checker/selection changes')
            self.check_fixed()
            state = self.state()
            if state["state"] not in {"ready", "failed", "interrupted", "waiting_external"}:
                raise ValueError(f"cannot advance from {state['state']}")
            if state["state"] != "ready" and not retry:
                raise ValueError("incident requires explicit --retry after diagnosis")
            if state["state"] != "ready" and process_alive(state.get("runner_pid")):
                raise ValueError("previous runner still alive; refusing a duplicate run")
            if execute and state.get("offline"):
                raise ValueError("offline rehearsal sessions cannot launch real runs")
            target = self.plan["stage_ends"][state["stage_index"]]
            command = self.command(target)
            if (self.run / "manifest.json").exists():
                # Interrupted working files may not match the old seal. The runner
                # handles rollback, but immutable inputs/code/checkpoints must verify.
                if state["state"] == "ready":
                    report = verify_run(self.run, check_current_code=True)
                    if not report["ok"]:
                        raise ValueError(f"run verification failed: {report['errors']}")
                elif execute:
                    # SIGKILL can leave a partial final journal line. Only an
                    # explicitly authorized retry may archive/recover that tail.
                    with RunLock(self.run):
                        recover_journal_tail(self.run)
                        ManagedRun(self.run).verify_inputs_and_code()
            preview = dict(execute=execute, target_generation=target, argv=command,
                           api_configuration="existing CONFIG and inherited LLM_*; not displayed")
            if retry:
                preview["recovery"] = "journal tail recovery and immutable input checks occur on --execute; budget is retained"
            if not execute:
                return preview
            attempt = uuid.uuid4().hex
            state.update(state="launching", attempt=attempt, target_generation=target, executed=True,
                         command=command, pause_requested=False, started_at=utc_now())
            self.save(state)
            log = self.control / f"worker-{attempt}.log"
            try:
                with log.open("ab") as output:
                    process = subprocess.Popen([self.config()["python"], str(HERE / "expert_loop_unrestricted.py"),
                        "--base", str(self.base), "--session", self.id, "_worker", "--attempt", attempt],
                        cwd=ROOT, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
                state["worker_pid"] = process.pid
                self.save(state)
            except BaseException:
                state.update(state="failed", stop_reason="worker_launch_failed")
                self.save(state)
                raise
            return {**preview, "attempt": attempt, "worker_pid": process.pid}

    def logs(self):
        """Refresh a detached, sanitized log view; never copy it back to the run."""
        runtime = self.workspace / "runtime"
        for source in self.control.glob("*worker*.log"):
            copy_text(source, runtime / source.name)
        sources = [self.run / "evolve.log", *self.run.glob("attempts/*/console.log")]
        for directory in ("llm_raw", "checker_calls", "consistency"):
            sources.extend((self.run / directory).rglob("*"))
        for source in sources:
            if source.is_file() and source.suffix in {".json", ".jsonl", ".txt", ".log"}:
                copy_text(source, runtime / "run" / source.relative_to(self.run))
        atomic_json(runtime / "index.json", dict(updated_at=utc_now(),
            note="Full available text logs, sanitized, generator identity visible; no credentials/environment dump.",
            files=sorted(tree_hashes(runtime, skip={"index.json"}))))
        (runtime / "index.json").chmod(0o444)
        return dict(runtime=str(runtime), state=self.state())

    def pause(self, reason):
        with RunLock(self.control):
            state = self.state()
            if state["state"] not in {"launching", "running"}:
                raise ValueError("no active stage to pause")
            state.update(pause_requested=True, pause_reason=reason)
            self.save(state)
        return state

    def worker(self, attempt):
        with RunLock(self.control / "execution"):
            with RunLock(self.control):
                state = self.state()
                if state["state"] != "launching" or state["attempt"] != attempt:
                    raise ValueError("stale worker")
                self.check_fixed()
                state["state"] = "running"
                self.save(state)
            started = time.monotonic()
            output_path = self.control / f"runner-worker-{attempt}.log"
            process = None
            stop = None
            try:
                # A missing route must fail before the managed runner creates a
                # manifest without input snapshots (which it cannot yet resume).
                from static.src.config import CONFIG
                plan_args = self.plan["runner_args"]
                from static.src.evolve_v7.run_eoh_v7 import parse_args
                options = parse_args(plan_args)
                models = [options.model]
                if not options.disable_consistency_checker:
                    models.append(options.checker_model)
                for model in models:
                    route = CONFIG.deepseek if model.lower().startswith("deepseek") else CONFIG.api
                    if not route.url or not route.api_key:
                        raise ValueError("Existing API route is missing URL/key; restore CONFIG/LLM_* outside the workspace before retrying")
                with output_path.open("ab") as output:
                    process = subprocess.Popen(state["command"], cwd=ROOT, stdout=output,
                        stderr=subprocess.STDOUT, start_new_session=True)
                    while process.poll() is None:
                        with RunLock(self.control):
                            live = self.state()
                            elapsed = time.monotonic() - started
                            if live.get("pause_requested"):
                                stop = "operator_pause"
                            elif elapsed > self.plan["stage_timeout_seconds"]:
                                stop = "stage_timeout"
                            live.update(runner_pid=process.pid, elapsed_seconds=round(elapsed, 1), heartbeat=utc_now())
                            activity = max([output_path.stat().st_mtime,
                                *[p.stat().st_mtime for p in self.run.rglob("*") if p.is_file()]])
                            live["seconds_since_file_activity"] = round(time.time() - activity, 1)
                            live["stall_notice"] = live["seconds_since_file_activity"] > self.plan["stall_notice_seconds"]
                            self.save(live)
                        self.logs()
                        if stop:
                            os.killpg(process.pid, signal.SIGTERM)
                            try:
                                process.wait(timeout=10)
                            except subprocess.TimeoutExpired:
                                os.killpg(process.pid, signal.SIGKILL)
                                process.wait()
                            break
                        time.sleep(2)
                returncode = process.wait()
                with RunLock(self.control):
                    return self.finish_stage(returncode, stop)
            except BaseException as exc:
                if process is not None and process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                with RunLock(self.control):
                    state = self.state()
                    state.update(state="failed", stop_reason="wrapper_error", error=redact(str(exc)))
                    self.save(state)
                    self.incident(state)
                raise

    def incident(self, state):
        directory = self.workspace / "incidents" / state.get("attempt", uuid.uuid4().hex)
        directory.mkdir(parents=True, exist_ok=True)
        self.logs()
        atomic_json(directory / "incident.json", {k: v for k, v in state.items() if k != "command"})
        # A snapshot remains even after subsequent retries update runtime/.
        snapshot = directory / "logs"
        if not snapshot.exists():
            shutil.copytree(self.workspace / "runtime", snapshot)

    def finish_stage(self, returncode, stop=None):
        state = self.state()
        state.update(returncode=returncode, finished_at=utc_now())
        if returncode or stop:
            state.update(state="interrupted" if stop == "operator_pause" else "failed",
                         stop_reason=stop or "runner_failure")
            text = "\n".join(p.read_text(errors="replace") for p in self.control.glob("*worker*.log"))
            if not stop and re.search(r"HTTP\s*(401|402|403)|insufficient.*(?:balance|quota)|payment.failed|authentication.*failed", text, re.I):
                state.update(state="waiting_external", stop_reason="api_auth_or_balance",
                             recovery="Restore original credentials/balance externally, then advance --retry; never reset budget.")
            self.save(state)
            self.incident(state)
            return state
        report = verify_run(self.run, check_current_code=True)
        if not report["ok"]:
            raise ValueError(f"run verification failed: {report['errors']}")
        checkpoint, _ = latest_checkpoint(self.run)
        target = self.plan["stage_ends"][state["stage_index"]]
        state.update(generation=checkpoint["iteration"], api_calls=checkpoint["api_calls"])
        if checkpoint["iteration"] < target:
            reason = "api_budget" if checkpoint["api_calls"] >= checkpoint["config"]["max_api_calls"] else "early_stop"
            state.update(state=reason, stop_reason=reason)
        elif checkpoint["iteration"] != target:
            raise ValueError("runner passed the frozen stage boundary")
        elif target in self.plan["review_generations"]:
            self.export_packet(checkpoint)
            state.update(state="awaiting_review", stop_reason="stage_limit")
        else:
            self.export_packet(checkpoint, final=True)
            state.update(state="finished", stop_reason="final_stage_limit")
        self.save(state)
        self.logs()
        return state

    def export_packet(self, checkpoint, *, final=False):
        """Called only after runner exit. Full current population, no future files."""
        with RunLock(self.run):
            generation = checkpoint["iteration"]
            _, committed = latest_checkpoint(self.run)
            if read_json(committed) != checkpoint:
                raise ValueError("checkpoint changed before export")
            folder = self.workspace / "rounds" / f"g{generation:05d}"
            destination = folder / "packet"
            if destination.exists():
                guard = read_json(self.control / f"guard-g{generation:05d}.json")
                assert_equal("existing packet", guard["packet"], tree_hashes(destination))
                assert_equal("existing run", guard["run"], tree_hashes(self.run, skip={".run.lock"}))
                return destination
            folder.mkdir(parents=True, exist_ok=True)
            staging = folder / (".packet-" + uuid.uuid4().hex)
            staging.mkdir()
            try:
                population = checkpoint["population"]
                for individual in population:
                    target = staging / "population" / f"{individual['id']:05d}"
                    target.mkdir(parents=True)
                    for stage in ("presolve", "dispatch"):
                        (target / f"{stage}.py").write_text(individual[f"{stage}_code"], encoding="utf-8")
                    atomic_json(target / "individual.json", individual)
                    evaluations = self.run / "individuals" / f"{individual['id']:05d}" / "evaluations.jsonl"
                    if evaluations.exists():
                        copy_text(evaluations, target / "evaluations.jsonl")
                    else:
                        (target / "EVALUATIONS_MISSING.txt").write_text("No trace saved; cached or historical evaluation. No reevaluation performed.\n")
                # Snapshot payload, not later mutable summary/presolve-history files.
                for name in ("generation_stats", "presolve_history", "consistency_history", "human_review_rounds", "validation_history"):
                    atomic_json(staging / "history" / f"{name}.json", checkpoint.get(name, []))
                atomic_json(staging / "population.json", population)
                for name in ("evolve.log", "rules.md"):
                    if (self.run / name).exists():
                        copy_text(self.run / name, staging / name)
                for name, relative in {"environment_spec.py": "static/src/evolve_v7/env_spec.py",
                    "simulator.py": "static/src/base_algorithm/jasin_sinha/simulator.py",
                    "instance_schema.py": "static/src/scenarios/jasin_sinha.py"}.items():
                    copy_text(ROOT / relative, staging / "task" / name)
                (staging / "task" / "EVALUATION.md").write_text(
                    "Fitness is negative mean total fulfillment cost over training instances/seeds.\n"
                    "Random/shuffled artifact costs diagnose information use; learnability uses (random-real)/real.\n"
                    "Runtime metrics are saved means; trace absence/cache hits are not new evaluations.\n"
                    "No extra evaluation is permitted during expert review. Baseline is trusted; checker is advisory.\n")
                tree_hashes(self.run / "inputs/train")  # reject links before copying
                shutil.copytree(self.run / "inputs/train", staging / "training")
                import numpy as np
                training_summary = []
                for arrays in sorted((staging / "training").glob("*/arrays.npz")):
                    fields = {}
                    with np.load(arrays, allow_pickle=False) as values:
                        for key in values.files:
                            value = values[key]
                            finite = value[np.isfinite(value)]
                            fields[key] = dict(shape=list(value.shape), dtype=str(value.dtype),
                                finite_min=float(finite.min()) if finite.size else None,
                                finite_max=float(finite.max()) if finite.size else None,
                                nonfinite_count=int(value.size - finite.size),
                                first_values=[float(x) if np.isfinite(x) else str(x) for x in value.ravel()[:8]])
                    training_summary.append(dict(instance=arrays.parent.name, arrays=fields,
                        metadata=read_json(arrays.parent / "meta.json")))
                atomic_json(staging / "training_summary.json", training_summary)
                for relative in ("attempts", "llm_raw", "checker_calls", "consistency"):
                    for source in (self.run / relative).rglob("*"):
                        if source.is_file() and source.suffix in {".log", ".json", ".jsonl", ".txt"}:
                            copy_text(source, staging / "logs" / source.relative_to(self.run))
                atomic_json(staging / "index.json", dict(schema_version=1,
                    run_id=read_json(self.run / "manifest.json")["run_id"], generation=generation,
                    checkpoint_sha256=sha256(committed), candidate_ids=[i["id"] for i in population],
                    api_calls=checkpoint["api_calls"], final=final, offline=self.state().get("offline", False),
                    visibility="entire current population, all training inputs, history and available logs through this stage; not blinded",
                    evaluation_note="available traces only; cached results may lack per-instance trace"))
                staging.rename(destination)
                for path in destination.rglob("*"):
                    if path.is_file():
                        path.chmod(0o444)
            except BaseException:
                shutil.rmtree(staging, ignore_errors=True)
                raise
            guard = dict(generation=generation, packet=tree_hashes(destination),
                         run=tree_hashes(self.run, skip={".run.lock"}), checkpoint_sha256=sha256(committed),
                         source=source_hashes(), metadata={str(i["id"]): read_json(
                             self.run / "individuals" / f"{i['id']:05d}" / "result.json") for i in population})
            atomic_json(self.control / f"guard-g{generation:05d}.json", guard, exclusive=True)
            if not final:
                index = read_json(destination / "index.json")
                atomic_json(folder / "feedback.json", dict(schema_version=1,
                    review_id=f"{self.id}-g{generation:05d}", generation=generation,
                    checkpoint_sha256=index["checkpoint_sha256"], decision="blocked", tags=[],
                    rationale="Replace this placeholder after reading the packet."), exclusive=True)
                (folder / "review.md").write_text("# Expert review\n\nPending; no expert judgment has been made.\n")
            return destination

    def validate_feedback(self, feedback, index):
        allowed = {"schema_version", "review_id", "generation", "checkpoint_sha256", "decision", "tags", "rationale"}
        if set(feedback) != allowed or feedback["schema_version"] != 1:
            raise ValueError("feedback fields/schema mismatch")
        if feedback["generation"] != index["generation"] or feedback["checkpoint_sha256"] != index["checkpoint_sha256"]:
            raise ValueError("stale review generation/checkpoint")
        if feedback["review_id"] != f"{self.id}-g{index['generation']:05d}":
            raise ValueError("unexpected review_id")
        if feedback["decision"] not in {"tag", "no_action", "blocked"}:
            raise ValueError("invalid decision")
        if not isinstance(feedback["rationale"], str) or not feedback["rationale"].strip():
            raise ValueError("rationale required")
        tags = feedback["tags"]
        if not isinstance(tags, list):
            raise ValueError("invalid tags list")
        if bool(tags) != (feedback["decision"] == "tag"):
            raise ValueError("only tag decisions require nonempty tags")
        tag_ids = set()
        for tag in tags:
            if set(tag) != {"id", "candidate_ids", "scope", "title", "instruction", "rationale"}:
                raise ValueError("tag fields mismatch")
            if not isinstance(tag["id"], str) or not SESSION_RE.fullmatch(tag["id"]) or tag["id"] in tag_ids:
                raise ValueError("tag IDs must be valid and unique")
            tag_ids.add(tag["id"])
            ids = tag["candidate_ids"]
            if (not isinstance(ids, list) or not ids or any(type(i) is not int for i in ids)
                    or len(ids) != len(set(ids)) or set(ids) - set(index["candidate_ids"])):
                raise ValueError("candidate IDs must uniquely name current population members")
            if tag["scope"] not in {"presolve", "dispatch", "both"}:
                raise ValueError("invalid tag scope")
            if any(not isinstance(tag[k], str) or not tag[k].strip() for k in ("title", "instruction", "rationale")):
                raise ValueError("tag text required")

    def submit(self, path):
        if self.plan.get('workflow') == 'formal_phased_expert' and type(self) is Session:
            raise ValueError('use formal_loop.py for formal review target validation')
        if Path(path).is_symlink():
            raise ValueError("feedback cannot be a symlink")
        path = Path(path).resolve()
        with RunLock(self.control):
            self.check_fixed()
            state = self.state()
            generation = state.get("review_generation", state["generation"])
            folder = self.workspace / "rounds" / f"g{generation:05d}"
            if path != (folder / "feedback.json").resolve() or path.is_symlink():
                raise ValueError("submit the current round's feedback.json")
            feedback = read_json(path)
            digest = sha256(path)
            receipt_path = self.control / f"receipt-g{generation:05d}.json"
            if receipt_path.exists():
                receipt = read_json(receipt_path)
                if digest == receipt["feedback_sha256"]:
                    # Receipt may have committed immediately before a worker crash.
                    if state["state"] == "awaiting_review":
                        state.update(state="ready", stage_index=state["stage_index"] + 1,
                                     review_generation=generation, last_review_id=feedback["review_id"])
                        self.save(state)
                    return receipt
                raise ValueError("review already committed with different feedback")
            if state["state"] != "awaiting_review":
                raise ValueError(f"not awaiting review: {state['state']}")
            index = read_json(folder / "packet/index.json")
            self.validate_feedback(feedback, index)
            guard = read_json(self.control / f"guard-g{generation:05d}.json")
            with RunLock(self.run):
                try:
                    assert_equal("packet", guard["packet"], tree_hashes(folder / "packet"))
                    assert_equal("source", guard["source"], source_hashes())
                    pending_path = self.control / f"pending-g{generation:05d}.json"
                    if not pending_path.exists():
                        assert_equal("run during review", guard["run"], tree_hashes(self.run, skip={".run.lock"}))
                    else:
                        # Recover only our own interrupted tag transaction; code,
                        # inputs, rules, old checkpoints and metrics stay immutable.
                        pending = read_json(pending_path)
                        if pending["feedback_sha256"] != digest:
                            raise ValueError("pending transaction has different feedback")
                        self.check_immutable(guard)
                except ValueError as exc:
                    state.update(state="integrity_failed", error=str(exc))
                    self.save(state)
                    raise
                if feedback["decision"] == "blocked":
                    return dict(state="blocked", committed=False, rationale=feedback["rationale"])
                if not pending_path.exists():
                    atomic_json(pending_path, dict(feedback_sha256=digest, feedback=feedback), exclusive=True)
                receipt = self.commit_feedback(feedback, digest, guard)
                atomic_json(receipt_path, receipt, exclusive=True)
                atomic_json(folder / "receipt.json", receipt)
                (folder / "receipt.json").chmod(0o444)
                state.update(state="ready", stage_index=state["stage_index"] + 1,
                             review_generation=generation, last_review_id=feedback["review_id"])
                self.save(state)
                return receipt

    def check_immutable(self, guard):
        # Everything except the explicitly written projections/event suffix is frozen.
        mutable = {"summary.json", "events.jsonl", "artifacts.json", "human_tags.json"}
        current = tree_hashes(self.run, skip={".run.lock"})
        for name in current.keys() - guard["run"].keys():
            if not re.fullmatch(r"checkpoints/\d+\.json", name):
                raise ValueError(f"unexpected new run file: {name}")
        for name, digest in guard["run"].items():
            if name in mutable or re.fullmatch(r"individuals/\d+/(result|human_tags)\.json", name):
                continue
            if current.get(name) != digest:
                raise ValueError(f"immutable run file changed: {name}")
        # Existing result metadata may change only in human_tags.
        original, _ = self.anchor(guard)
        for ind in original["population"]:
            path = self.run / "individuals" / f"{ind['id']:05d}" / "result.json"
            metadata = read_json(path)
            before = copy.deepcopy(guard["metadata"][str(ind["id"])])
            before.pop("human_tags", None)
            after = copy.deepcopy(metadata)
            after.pop("human_tags", None)
            if before != after:
                raise ValueError("individual metadata changed beyond human_tags")
            if metadata["code_sha256"] != {"presolve": hashlib.sha256(ind["presolve_code"].encode()).hexdigest(),
                                           "dispatch": hashlib.sha256(ind["dispatch_code"].encode()).hexdigest()}:
                raise ValueError("individual code hashes changed")
            if metadata["result"] != ind["result"]:
                raise ValueError("individual metrics changed")

    def anchor(self, guard):
        for path in (self.run / "checkpoints").glob("*.json"):
            if sha256(path) == guard["checkpoint_sha256"]:
                return read_json(path), path
        raise ValueError("review anchor checkpoint missing")

    def commit_feedback(self, feedback, digest, guard):
        """One event + one checkpoint for the whole review; replayable after a crash."""
        from static.scripts.add_human_tag import upsert_human_tag
        from static.src.utils.human_tags import HumanTagIndex, write_individual_tags
        original, anchor = self.anchor(guard)
        state = copy.deepcopy(original)
        reviewer = f"{'OFFLINE fixture' if self.state().get('offline') else 'Astra Expert'}/{self.id}"
        events = verify_events(self.run)
        previous = next((e for e in events if e["type"] == "human_review"
                         and e["payload"].get("review_id") == feedback["review_id"]), None)
        if previous is None:
            for tag in feedback["tags"]:
                for ind in state["population"]:
                    if ind["id"] in tag["candidate_ids"]:
                        ind["human_tags"] = upsert_human_tag(ind.get("human_tags"), tag_id=tag["id"],
                            scope=tag["scope"], title=tag["title"], instruction=tag["instruction"],
                            rationale=tag["rationale"], source=reviewer)
            updates = {str(i["id"]): i.get("human_tags", []) for i in state["population"]}
            cost = state["validation_history"][-1]["cost"] if state.get("validation_history") else min(
                i["result"]["cost_real"] for i in state["population"])
            previous = EventLog(self.run).append("human_review", review_id=feedback["review_id"],
                generation=state["iteration"], decision=feedback["decision"], reviewer=reviewer,
                candidate_ids=[i["id"] for i in state["population"]], tag_updates=updates,
                feedback_sha256=digest, checkpoint=str(anchor.relative_to(self.run)),
                packet_sha256=hashlib.sha256(json.dumps(guard["packet"], sort_keys=True).encode()).hexdigest(),
                early_stopping_reset=dict(previous=state.get("early_stopping", {}), anchor_cost=cost,
                                          iterations_without_improvement=0), recorded_at=utc_now())
        if previous["payload"]["feedback_sha256"] != digest:
            raise ValueError("existing review event differs from feedback")
        event = previous["payload"]
        for ind in state["population"]:
            ind["human_tags"] = event["tag_updates"][str(ind["id"])]
        state["early_stopping"].update(best_cost=event["early_stopping_reset"]["anchor_cost"],
                                       best_objectives={}, iterations_without_improvement=0)
        state.setdefault("human_review_rounds", []).append({**event, "event_seq": previous["seq"], "event_sha256": previous["sha256"]})
        latest, committed = latest_checkpoint(self.run)
        applied = any(r.get("review_id") == feedback["review_id"] for r in latest.get("human_review_rounds", []))
        if not applied:
            for ind in state["population"]:
                directory = self.run / "individuals" / f"{ind['id']:05d}"
                write_individual_tags(directory, ind["human_tags"])
                metadata = read_json(directory / "result.json")
                metadata["human_tags"] = ind["human_tags"]
                atomic_json(directory / "result.json", metadata)
            committed = commit_checkpoint(self.run, state)
        HumanTagIndex.from_population(self.run, state["population"]).save()
        self.check_immutable(guard)
        seal_artifacts(self.run)
        report = verify_run(self.run)
        if not report["ok"]:
            raise ValueError(f"post-review verification failed: {report['errors']}")
        return dict(schema_version=1, review_id=feedback["review_id"], committed=True,
            feedback_sha256=digest, checkpoint_sha256=sha256(committed), generation=state["iteration"],
            code_and_metrics_unchanged=True, committed_at=utc_now(), offline=self.state().get("offline", False))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True)
    parser.add_argument("--base", type=Path, default=HERE, help=argparse.SUPPRESS)
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init")
    init.add_argument("--plan", type=Path, default=HERE / "templates/pilot.json")
    commands.add_parser("status")
    commands.add_parser("logs")
    advance = commands.add_parser("advance")
    advance.add_argument("--execute", action="store_true")
    advance.add_argument("--retry", action="store_true")
    submit = commands.add_parser("submit")
    submit.add_argument("--feedback", type=Path, required=True)
    pause = commands.add_parser("pause")
    pause.add_argument("--reason", required=True)
    worker = commands.add_parser("_worker", help=argparse.SUPPRESS)
    worker.add_argument("--attempt", required=True)
    args = parser.parse_args(argv)
    session = Session(args.session, base=args.base)
    if args.command != "init" and not (session.control / "config.json").is_file():
        raise ValueError("session not initialized")
    if args.command == "init":
        result = session.init(args.plan)
    elif args.command == "status":
        result = session.status()
    elif args.command == "advance":
        result = session.advance(execute=args.execute, retry=args.retry)
    elif args.command == "submit":
        result = session.submit(args.feedback)
    elif args.command == "logs":
        result = session.logs()
    elif args.command == "pause":
        result = session.pause(args.reason)
    else:
        result = session.worker(args.attempt)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, RuntimeError) as exc:
        print(json.dumps({"error": redact(str(exc))}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(1)
