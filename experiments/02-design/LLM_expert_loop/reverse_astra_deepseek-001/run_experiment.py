"""Launch the guided Astra mainline and the three unguided continuations."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory

from astra_api import BASE, EFFORT, READ_TIMEOUT, TEMPLATE, read_settings

LEGACY = BASE.parent
sys.path.insert(0, str(LEGACY))

from evolve import execute_stage
from expert_loop_unrestricted import Session, process_alive, redact
from experiment_store import (
    EventLog, ManagedRun, RunLock, atomic_json, commit_checkpoint, latest_checkpoint,
    read_json, recover_journal_tail, seal_artifacts, sha256, utc_now, verify_events, verify_run,
)
from formal_loop_decision import FormalSession
from scripts.clone_branch import clone_branch
from static.scripts.add_human_tag import upsert_human_tag
from static.src.utils.human_tags import HumanTag, HumanTagIndex, timestamp, write_individual_tags

COPY_NAME = re.fullmatch(r"reverse_astra_deepseek-(\d{3,})", BASE.name)
REPLICATE = COPY_NAME[1] if COPY_NAME else "001"
MAIN = f"astra-deepseek-{REPLICATE}"
RULES = LEGACY / "runs/human-astra-high-001-g005/rules.md"
REVIEWER = "DeepSeek V4 Pro via DSH"
GOALS = {
    5: "主目标是降低履约 cost。依据当前代码和训练证据判断最值得尝试的改动。",
    11: "主目标仍是降低履约 cost。结合当前种群、历史进展和已尝试方向，独立决定下一段要改什么。",
    15: "尽量维持现有 cost，同时缩短 P/D 运行时间并简化代码。优先保留有效决策逻辑，说明成本与时间的取舍。选择容差 0.5% 是引擎设置。",
}


def plan_for(settings):
    plan = read_json(LEGACY / "templates/formal_human_decision.json")
    plan.update(name="Astra with DeepSeek V4 Pro expert", generator_model=settings.model,
                expert_model=REVIEWER, stage_timeout_seconds=86400, stall_notice_seconds=3600,
                reference="Native guided mainline plus three pre-review unguided continuations",
                astra_transport={"base_url": settings.base_url, "endpoint": "/responses",
                                 "reasoning_effort": EFFORT, "read_timeout_seconds": READ_TIMEOUT,
                                 "max_output_tokens": None},
                review_goals={str(g): goal for g, goal in GOALS.items()},
                rules_sha256=sha256(RULES))
    args = plan["runner_args"]
    for flag, value in (("--model", settings.model), ("--arm", "deepseek-expert"),
                        ("--replicate", REPLICATE),
                        ("--experiment", "02-design/reverse_astra_deepseek")):
        args[args.index(flag) + 1] = value
    for flag in ("--max-tokens", "--thinking-budget"):
        index = args.index(flag)
        del args[index:index + 2]
    return plan


def fork_id(generation):
    return f"astra-evolution-{REPLICATE}-g{generation:03d}"


def prepare_control(source, destination, generation, anchor):
    expected = sha256(anchor)
    checkpoint = read_json(anchor)
    if not (destination / "parent.json").exists():
        clone_branch(source, generation, destination,
                     max_api_calls=max(checkpoint["api_calls"], checkpoint["config"]["max_api_calls"]))
    with RunLock(destination):
        parent = read_json(destination / "parent.json")
        if parent["checkpoint"]["sha256"] != expected:
            raise ValueError("control must use this exact pre-review checkpoint")
        events = verify_events(destination)
        if any(event["type"] == "control_fork_ready" for event in events):
            report = verify_run(destination)
            if not report["ok"]:
                raise ValueError(f"control integrity failed: {report['errors']}")
            return
        initial, _ = latest_checkpoint(destination)
        removed = 0
        for individual in initial["population"]:
            removed += len(individual.get("human_tags", []))
            individual["human_tags"] = []
            folder = destination / "individuals" / f'{individual["id"]:05d}'
            record = read_json(folder / "result.json")
            record["human_tags"] = []
            atomic_json(folder / "result.json", record)
            write_individual_tags(folder, [])
        HumanTagIndex.from_population(destination, initial["population"]).save()
        initial["config"]["max_api_calls"] = checkpoint["config"]["max_api_calls"]
        child = commit_checkpoint(destination, initial)
        EventLog(destination).append("control_fork_ready", generation=generation, parent_sha256=expected,
                                     control_sha256=sha256(child), removed_tags=removed,
                                     policy="keep earlier evolved code; clear expert tags before continuation")
        seal_artifacts(destination)


class ReverseSession(FormalSession):
    def init(self):
        plan = plan_for(read_settings(require_keys=False))
        with TemporaryDirectory() as tmp:
            template = Path(tmp) / "plan.json"
            atomic_json(template, plan)
            state = super().init(template)
        (self.control / "rules.md").write_bytes(RULES.read_bytes())
        (self.control / "rules.md").chmod(0o444)
        config = self.config()
        config["reverse_sources"] = {name: sha256(BASE / name) for name in
                                     ("run_experiment.py", "evolve.py", "astra_api.py")}
        launch = shlex.join([config["python"], str(Path(__file__))])
        files = {
            "AGENTS.md": (
                "# DeepSeek V4 Pro 专家工作台\n\n"
                "先读 RUNBOOK.md、expert_prompt.md、EXPERT_GUIDE.md 和冻结 plan.json。"
                "所有正式动作通过 RUNBOOK 命令。审核范围为当前 packet 及本分支已完成历史。"
                "反馈、review.md 和局部副本实验写当前轮目录。所有文件修改限于本实验副本。"
                "母本、共享 V7 源码和 API 配置由操作者维护。"
                "控制分支由操作者单独启动。收到主线授权后，自主推进至结束。\n"
            ),
            "RUNBOOK.md": self.runbook(launch),
            "expert_prompt.md": (
                "# DeepSeek V4 Pro 专家审核\n\n"
                + "\n\n".join(f"**g{g:03d}** {goal}" for g, goal in GOALS.items()) + "\n\n"
                "每次先读当前 packet/STAGE_GOAL.md 和 DECISION_BRIEF.md。看完整可用种群资料，追踪 P → Artifact → D，"
                "自行判断具体改法，允许用 analysis 跑训练副本反例、对照和消融。"
                "每条标签给当前候选、scope、文件或函数、明确可实施的修改和证据。可新增或用 tag_actions/revise，"
                "由 checker 结案。没有可靠改动时提交带理由的 no_action。专家通过反馈影响变异。\n"
            ),
            "EXPERT_GUIDE.md": (LEGACY / "templates/expert_prompts/v3-expert-guide.md").read_text().replace(
                "通过 Codex 检索", "通过 DSH 可用的检索工具查询"),
        }
        for name, contents in files.items():
            path = self.workspace / name
            path.chmod(0o644)
            path.write_text(contents)
            path.chmod(0o444)
            config["instructions_sha256"][name] = sha256(path)
        atomic_json(self.control / "config.json", config)
        self.check_fixed()
        return state

    @staticmethod
    def runbook(command):
        return f"""# DeepSeek 专家主线运行指南

进入本目录启动 DSH，按本目录指令推进已授权的主线。首次从 g000 启动，随后只在 g005、g011、g015 审核。
目标与操作均来自本次冻结计划。Astra 单请求读取超时 2400 秒，运行中以 status 查看心跳。

```bash
{command} status
{command} advance
{command} advance --execute
{command} logs
```

出现 awaiting_review 时，读取当前 rounds/gXXXXX/packet/STAGE_GOAL.md、DECISION_BRIEF.md 和候选资料。
需要时把副本脚本写入本轮 analysis_tmp/scripts。写 review.md 和 feedback.json 并提交。

```bash
{command} analysis rounds/gXXXXX/analysis_tmp/scripts/probe.py
{command} submit rounds/gXXXXX/feedback.json
{command} advance --execute
```

将 gXXXXX 替换为状态对应的目录名。确认回执 committed=true、code_and_metrics_unchanged=true。
运行异常时先看 logs。恢复使用 `advance --retry --execute`，暂停使用 `pause <原因>`。
所有已配置的 Astra Key 都失败时记为 waiting_external，更新本地配置后沿用已用预算恢复。
状态为 finished、early_stop 或 api_budget 时，保存已有训练结果、标签落实、用量和结束原因到 RESULTS.md。
"""

    def check_fixed(self):
        super().check_fixed()
        for name, digest in self.config().get("reverse_sources", {}).items():
            if sha256(BASE / name) != digest:
                raise ValueError(f"frozen experiment source changed: {name}")
        if "reverse_sources" in self.config() and sha256(self.control / "rules.md") != self.plan["rules_sha256"]:
            raise ValueError("frozen rules changed")

    def command(self, target):
        return [self.config()["python"], "-u", str(Path(__file__)), "_stage", str(target)]

    def advance(self, *, execute=False, retry=False):
        if not execute or self.state()["state"] == "awaiting_review":
            preview = super().advance(execute=execute, retry=retry)
            preview["api_configuration"] = dict(
                self.plan["astra_transport"], key_slots=len(read_settings(require_keys=False).keys))
            return preview
        # Reuse the original preview/integrity guards and recheck state before launch.
        preview = super().advance(execute=False, retry=retry)
        settings = read_settings()
        with RunLock(self.control):
            state = self.state()
            if (state["state"] not in {"ready", "failed", "interrupted", "waiting_external"}
                    or state["state"] != "ready" and not retry
                    or process_alive(state.get("runner_pid")) and state["state"] != "ready"):
                raise ValueError("stage state changed before launch")
            target = self.phase()["until_generation"]
            if target != preview["target_generation"]:
                raise ValueError("stage target changed before launch")
            attempt = uuid.uuid4().hex
            state.update(state="launching", attempt=attempt, target_generation=target, executed=True,
                         command=self.command(target), pause_requested=False, started_at=utc_now(), runner_pid=None)
            self.save(state)
            try:
                with (self.control / f"worker-{attempt}.log").open("ab") as output:
                    process = subprocess.Popen(
                        [self.config()["python"], "-u", str(Path(__file__)), "_worker", attempt],
                        cwd=BASE, stdout=output, stderr=subprocess.STDOUT, start_new_session=True,
                    )
            except OSError:
                state.update(state="failed", stop_reason="worker_launch_failed")
                self.save(state)
                raise
            state["worker_pid"] = process.pid
            self.save(state)
            return {**preview, "api_configuration": dict(self.plan["astra_transport"], key_slots=len(settings.keys)),
                    "execute": True,
                    "attempt": attempt, "worker_pid": process.pid}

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
            stop = None
            log = self.control / f"runner-worker-{attempt}.log"
            try:
                with log.open("ab") as output:
                    process = subprocess.Popen(state["command"], stdout=output, stderr=subprocess.STDOUT,
                                               start_new_session=True)
                    try:
                        while process.poll() is None:
                            with RunLock(self.control):
                                state = self.state()
                                elapsed = round(time.monotonic() - started, 1)
                                state.update(runner_pid=process.pid, elapsed_seconds=elapsed, heartbeat=utc_now(),
                                             stall_notice=time.time() - log.stat().st_mtime > self.plan["stall_notice_seconds"])
                                self.save(state)
                                if state.get("pause_requested"):
                                    stop = "operator_pause"
                                elif elapsed > self.plan["stage_timeout_seconds"]:
                                    stop = "stage_timeout"
                            if stop:
                                stop_process(process)
                                break
                            try:
                                process.wait(timeout=10)
                            except subprocess.TimeoutExpired:
                                pass
                    finally:
                        if process.poll() is None:
                            stop_process(process)
                with RunLock(self.control):
                    return self.finish_stage(process.wait(), stop)
            except Exception as exc:
                with RunLock(self.control):
                    state = self.state()
                    state.update(state="failed", stop_reason="wrapper_error", error=redact(str(exc)))
                    self.save(state)
                raise

    def finish_stage(self, returncode, stop=None):
        if returncode or stop:
            state = self.state()
            log = self.control / f'runner-worker-{state["attempt"]}.log'
            log_text = log.read_text(errors="replace") if log.is_file() else ""
            state.update(state="interrupted" if stop == "operator_pause" else "failed",
                         stop_reason=stop or "runner_failure", returncode=returncode,
                         finished_at=utc_now(), runner_pid=None)
            if not stop and "ASTRA_ALL_KEYS_FAILED" in log_text:
                state.update(state="waiting_external", stop_reason="astra_all_keys_failed")
            self.save(state)
            self.incident(state)
            return state
        checkpoint, anchor = latest_checkpoint(self.run)
        generation = checkpoint["iteration"]
        if generation == self.phase()["until_generation"] and generation in self.plan["review_generations"]:
            prepare_control(self.run, self.base / "runs" / fork_id(generation), generation, anchor)
        return super().finish_stage(returncode, stop)

    def add_decision_materials(self, packet, checkpoint, *, final=False):
        super().add_decision_materials(packet, checkpoint, final=final)
        brief = packet / "DECISION_BRIEF.md"
        brief.chmod(0o644)
        goal = self.plan["review_goals"].get(str(checkpoint["iteration"]), "终点材料，无进一步审核。")
        brief.write_text(brief.read_text().replace(
            "主目标降低 cost；同 cost 再减少运行时间。g015 后保留 patience=2，实际可能提前结束。", goal))
        (packet / "STAGE_GOAL.md").write_text(f'# g{checkpoint["iteration"]:03d} 本轮目标\n\n{goal}\n')
        brief.chmod(0o444)
        (packet / "STAGE_GOAL.md").chmod(0o444)

    def commit_feedback(self, feedback, digest, guard):
        checkpoint, anchor = self.anchor(guard)
        previous = any(event["type"] == "human_review" and
                       event["payload"]["review_id"] == feedback["review_id"] for event in verify_events(self.run))
        if not previous:
            reviewer = f"{REVIEWER}/{self.id}"
            candidates = {ind["id"]: ind for ind in checkpoint["population"]}
            for change in feedback.get("tag_actions", []):
                for identifier in change["candidate_ids"]:
                    tags = candidates[identifier]["human_tags"]
                    index = next(i for i, value in enumerate(tags) if value["id"] == change["tag_id"])
                    tag = HumanTag.from_dict(tags[index])
                    before = {key: getattr(tag, key) for key in ("scope", "title", "instruction", "rationale", "status")}
                    for key in ("scope", "title", "instruction", "rationale"):
                        if key in change:
                            setattr(tag, key, change[key])
                    tag.status = "open"
                    tag.deactivated_at = tag.deactivated_by = tag.deactivation_reason = None
                    tag.history.append(dict(event="expert_revise", at=timestamp(), by=reviewer,
                                            review_id=feedback["review_id"], previous=before))
                    tags[index] = tag.to_dict()
            for tag in feedback["tags"]:
                for identifier in tag["candidate_ids"]:
                    candidate = candidates[identifier]
                    candidate["human_tags"] = upsert_human_tag(candidate.get("human_tags"), tag_id=tag["id"],
                        scope=tag["scope"], title=tag["title"], instruction=tag["instruction"],
                        rationale=tag["rationale"], source=reviewer)
            EventLog(self.run).append("human_review", review_id=feedback["review_id"],
                generation=checkpoint["iteration"], decision=feedback["decision"], reviewer=reviewer,
                candidate_ids=sorted(candidates),
                tag_updates={str(i): item.get("human_tags", []) for i, item in candidates.items()},
                tag_actions=feedback.get("tag_actions", []), feedback_sha256=digest,
                checkpoint=str(anchor.relative_to(self.run)),
                packet_sha256=hashlib.sha256(json.dumps(guard["packet"], sort_keys=True).encode()).hexdigest(),
                early_stopping_reset=dict(previous=checkpoint["early_stopping"],
                    anchor_cost=min(i["result"]["cost_real"] for i in candidates.values()),
                    iterations_without_improvement=0), recorded_at=utc_now())
        return Session.commit_feedback(self, feedback, digest, guard)


def stop_process(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=10)
    except ProcessLookupError:
        process.wait()
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def controls(session, generation, *, execute=False):
    session.check_fixed()
    plan = session.plan
    generations = [generation] if generation is not None else plan["review_generations"]
    branches = {g: session.base / "runs" / fork_id(g) for g in generations}
    if execute:
        for g, branch in branches.items():
            if not (branch / "parent.json").is_file() or not any(
                event["type"] == "control_fork_ready" for event in verify_events(branch)
            ):
                raise ValueError(f"guided mainline has not sealed the g{g:03d} control anchor")
    result = {}
    settings = read_settings() if execute else None
    for g, branch in branches.items():
        phases = [phase for phase in plan["phases"] if phase["until_generation"] > g]
        if not (branch / "parent.json").is_file():
            result[g] = {"run": str(branch), "state": "waiting_for_anchor"}
            continue
        work = session.base / "control" / fork_id(g)
        if execute:
            with RunLock(work):
                for phase in phases:
                    checkpoint, _ = latest_checkpoint(branch)
                    status = read_json(branch / "status.json")
                    target = phase["until_generation"]
                    if status.get("stop_reason") in {"early_stop", "api_budget"}:
                        break
                    if checkpoint["iteration"] < target or status["state"] in {"failed", "interrupted", "running"}:
                        if checkpoint["iteration"] > target:
                            continue
                        execute_stage(branch, plan, phase, settings, control=True)
                result[g] = read_json(branch / "status.json")
        else:
            result[g] = {"run": str(branch), "phases": phases, "status": read_json(branch / "status.json")}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("init", "status", "logs"):
        commands.add_parser(name)
    advance = commands.add_parser("advance")
    advance.add_argument("--execute", action="store_true")
    advance.add_argument("--retry", action="store_true")
    commands.add_parser("analysis").add_argument("script", type=Path)
    commands.add_parser("submit").add_argument("feedback", type=Path)
    commands.add_parser("pause").add_argument("reason")
    branches = commands.add_parser("controls")
    branches.add_argument("--execute", action="store_true")
    branches.add_argument("--generation", type=int, choices=GOALS)
    commands.add_parser("_stage").add_argument("target", type=int)
    commands.add_parser("_worker").add_argument("attempt")
    args = parser.parse_args()
    if BASE == TEMPLATE:
        raise ValueError(f"this is the template; create a numbered copy with {TEMPLATE / 'make_copy.py'}")
    if not COPY_NAME:
        raise ValueError("run the experiment from a numbered copy created by make_copy.py")
    session = ReverseSession(MAIN, base=BASE)
    action = args.command
    if action == "_stage":
        session.check_fixed()
        phase = session.phase()
        if session.state()["state"] != "running" or phase["until_generation"] != args.target:
            raise ValueError("stage requires the active worker and its frozen target")
        execute_stage(session.run, session.plan, phase, read_settings(),
                      training=session.control / "training", rules=session.control / "rules.md")
        return
    if action == "_worker":
        result = session.worker(args.attempt)
    elif action == "advance":
        result = session.advance(execute=args.execute, retry=args.retry)
    elif action == "analysis":
        result = session.analysis(args.script)
    elif action == "submit":
        result = session.submit(args.feedback)
    elif action == "pause":
        result = session.pause(args.reason)
    elif action == "controls":
        result = controls(session, args.generation, execute=args.execute)
    else:
        result = getattr(session, action)()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as exc:
        print(redact(str(exc)), file=sys.stderr)
        raise SystemExit(1) from None
