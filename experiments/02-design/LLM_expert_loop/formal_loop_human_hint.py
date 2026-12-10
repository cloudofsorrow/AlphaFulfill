#!/usr/bin/env python3
"""V3 evolution unchanged; one human macro-hypothesis at branch entry only."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
import json
import subprocess
import sys
import uuid

from formal_loop_decision import (FormalSession as DecisionSession, HERE, ROOT,
    PROMPT_VERSIONS, DEFAULT_PROMPT_VERSION)
from expert_loop_unrestricted import (Session, RunLock, atomic_json, read_json,
    sha256, latest_checkpoint, recover_journal_tail, verify_run, redact, process_alive, ManagedRun)
from experiment_store import utc_now


def hint_spec(generation):
    if generation not in (5, 11, 15):
        raise ValueError('human hints exist only for g005/g011/g015')
    return dict(protocol='one-shot-human-idea-v1', generation=generation,
        hint_id=f'human-idea-g{generation:03d}', coverage='all_current_individuals',
        later_reviews='no_new_human_hint')


class FormalSession(DecisionSession):
    def check_fixed(self):
        super().check_fixed()
        if getattr(self, '_hint_initializing', False):
            return
        cfg = self.config()
        if self.plan.get('initial_human_hint') != hint_spec(self.plan['branch_generation']):
            raise ValueError('human hint protocol differs from branch boundary')
        if cfg.get('human_hint_sha256') != sha256(self.control / 'human_hint.md'):
            raise ValueError('frozen human hint changed')
        if 'formal_loop_human_hint.py' not in cfg['decision_sources']:
            raise ValueError('human hint controller was not frozen')

    def init(self, template, *, prompt_version=DEFAULT_PROMPT_VERSION):
        plan = read_json(template)
        expected = hint_spec(plan.get('branch_generation'))
        if plan.get('initial_human_hint') != expected:
            raise ValueError('declare the one-shot human hint in the plan')
        text = (HERE / 'templates/human_hints' / f'g{expected["generation"]:03d}.md').read_text()
        self._hint_initializing = True
        try:
            super().init(template, prompt_version=prompt_version)
        finally:
            self._hint_initializing = False
        (self.control / 'human_hint.md').write_text(text)
        (self.control / 'human_hint.md').chmod(0o444)
        agent = self.workspace / 'AGENTS.md'
        agent.chmod(0o644)
        agent.write_text(agent.read_text() + '\n## 首次人工整体意见\n\n'
            '本分支首次审核额外读取当前 packet/HUMAN_HINT.md。它是依据历史较优个体评阅提炼的研究视角，'
            '不是已验证适用于每个个体的结论或固定答案。按该视角逐个检查完整当前种群，形成具体标签，'
            '并在 feedback.json 的 population_review 中记录每个个体的发现与标签对应关系；无适用问题可不打标并说明理由。'
            '保持原 expert_prompt.md 的成本目标、实验探索权限与决策职责。\n'
            '后续审核没有新的人工意见，恢复原 v3 流程；不得查阅其他节点的人工意见模板或未来 human 结果。'
            '首次意见及其标签可作为既有历史继续参考，不要求遗忘，也不自动删除未解决标签。\n')
        guide = self.workspace / 'EXPERT_GUIDE.md'
        guide.chmod(0o644)
        guide.write_text(guide.read_text() + '\n## 仅起点首次审核：从人工整体意见到逐个体决策\n\n'
            '- 阅读本轮 packet/HUMAN_HINT.md；它是分析起点，不是将同一标签无差别贴给全种群的指令。\n'
            '- 逐个阅读当前种群的 P/D 与 Artifact 信息，结合训练表现，必要时做副本验证。'
            '相似谱系可共享证据，但每个个体都须给出适用性判断。\n'
            '- 首次 feedback.json 增加 population_review，每个当前 ID 恰好一条：\n\n'
            '```json\n{"candidate_id": 123, "finding": "dispatch() 的……存在……，依据……；或不打标的理由", '
            '"tag_ids": ["具体标签ID"]}\n```\n\n'
            'tag_ids 必须与本次 tags/tag_actions 中实际指向该个体的 ID 一致；没有新增/修订标签则填 []，'
            '并在 finding 中明确不打标理由。finding 简短、具体到代码位置或证据，不提交无关思考过程。'
            '每个 tag 仍只解决一个明确问题，多人共享问题可以用一条 tag 的 candidate_ids 覆盖多个个体。\n'
            '后续审核不需要 population_review，不提供新的 HUMAN_HINT.md，沿用原来的反馈格式与决策流程。\n')
        runbook = self.workspace / 'RUNBOOK.md'
        runbook.chmod(0o644)
        runbook.write_text(runbook.read_text().replace(str(HERE / 'formal_loop_decision.py'), str(Path(__file__)))
            + '\n本任务为一次人工整体意见辅助的 Astra 实验：仅起点审核读取 packet/HUMAN_HINT.md，'
              '首次反馈须含完整 population_review，后续恢复通常反馈格式。详细格式见 EXPERT_GUIDE.md。\n')
        cfg = self.config()
        for name in ('AGENTS.md', 'EXPERT_GUIDE.md', 'RUNBOOK.md'):
            path = self.workspace / name
            path.chmod(0o444)
            cfg['instructions_sha256'][name] = sha256(path)
        cfg.update(human_hint_sha256=sha256(self.control / 'human_hint.md'),
            human_hint_protocol=expected, formal_loop_sha256=sha256(Path(__file__)),
            initializer_sha256=sha256(HERE / 'create_human_branches.py'))
        cfg['decision_sources']['formal_loop_human_hint.py'] = sha256(Path(__file__))
        atomic_json(self.control / 'config.json', cfg)
        self.check_fixed()
        return self.state()

    def command(self, target):
        return [self.config()['python'], str(Path(__file__)), '--base', str(self.base),
                '--session', self.id, '_run-stage', '--target', str(target)]

    def add_decision_materials(self, packet, checkpoint, *, final=False):
        super().add_decision_materials(packet, checkpoint, final=final)
        first = checkpoint['iteration'] == self.plan['branch_generation'] and not final
        brief = packet / 'DECISION_BRIEF.md'
        brief.chmod(0o644)
        if first:
            target = packet / 'HUMAN_HINT.md'
            target.write_bytes((self.control / 'human_hint.md').read_bytes())
            target.chmod(0o444)
            note = ('\n本轮额外输入：HUMAN_HINT.md 中的人类专家整体视角。'
                    '请据此逐个检查当前种群，形成具体修改标签；首次反馈包含完整 population_review。'
                    '细节见 EXPERT_GUIDE.md。本分支后续审核不会获得新的人工意见。\n')
        else:
            note = '\n本轮无新增人工意见，按原 v3 专家协议独立决策；无需 population_review。\n'
        brief.write_text(brief.read_text() + note)
        brief.chmod(0o444)
        index_path = packet / 'index.json'
        index = read_json(index_path)
        index['human_hint'] = dict(provided=first, generation=self.plan['branch_generation'],
            sha256=self.config()['human_hint_sha256'] if first else None,
            coverage_required=first)
        atomic_json(index_path, index)
        index_path.chmod(0o444)

    def export_packet(self, checkpoint, *, final=False):
        folder = self.workspace / 'rounds' / f'g{checkpoint["iteration"]:05d}'
        existed = (folder / 'packet').exists()
        packet = super().export_packet(checkpoint, final=final)
        if not existed and not final and checkpoint['iteration'] == self.plan['branch_generation']:
            path = folder / 'feedback.json'
            feedback = read_json(path)
            feedback['population_review'] = [dict(candidate_id=i['id'], finding='', tag_ids=[])
                                             for i in checkpoint['population']]
            atomic_json(path, feedback)
        return packet

    def validate_feedback(self, feedback, index):
        payload = copy.deepcopy(feedback)
        coverage = payload.pop('population_review', None)
        super().validate_feedback(payload, index)
        first = index['generation'] == self.plan['branch_generation']
        if not first:
            if coverage is not None:
                raise ValueError('population_review is only used at the initial human-hint review')
            return
        if payload['decision'] == 'blocked':
            return  # allow an actual incident report before analysis is complete
        ids = index['candidate_ids']
        if not isinstance(coverage, list) or len(coverage) != len(ids):
            raise ValueError('population_review must cover every current individual exactly once')
        expected = {i: set() for i in ids}
        for tag in payload['tags']:
            for i in tag['candidate_ids']:
                expected[i].add(tag['id'])
        for action in payload.get('tag_actions', []):
            for i in action['candidate_ids']:
                expected[i].add(action['tag_id'])
        seen = set()
        for row in coverage:
            if not isinstance(row, dict) or set(row) != {'candidate_id', 'finding', 'tag_ids'}:
                raise ValueError('invalid population_review fields')
            i = row['candidate_id']
            if type(i) is not int or i not in expected or i in seen:
                raise ValueError('population_review contains an absent or duplicate individual')
            seen.add(i)
            if not isinstance(row['finding'], str) or not row['finding'].strip():
                raise ValueError('each individual needs a finding or a reason for no tag')
            tags = row['tag_ids']
            if (not isinstance(tags, list) or any(not isinstance(t, str) for t in tags)
                    or len(set(tags)) != len(tags) or set(tags) != expected[i]):
                raise ValueError('population_review tag_ids must match submitted tags/actions for this individual')

    def _advance(self, *, execute=False, retry=False):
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
                    process = subprocess.Popen([self.config()["python"], str(Path(__file__)),
                        "--base", str(self.base), "--session", self.id, "_worker", "--attempt", attempt],
                        cwd=ROOT, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
                state["worker_pid"] = process.pid
                self.save(state)
            except BaseException:
                state.update(state="failed", stop_reason="worker_launch_failed")
                self.save(state)
                raise
            return {**preview, "attempt": attempt, "worker_pid": process.pid}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', required=True)
    parser.add_argument('--base', type=Path, default=HERE, help=argparse.SUPPRESS)
    commands = parser.add_subparsers(dest='command', required=True)
    init = commands.add_parser('init')
    init.add_argument('--plan', type=Path, required=True)
    init.add_argument('--prompt-version', choices=PROMPT_VERSIONS, default=DEFAULT_PROMPT_VERSION)
    fork = commands.add_parser('import-human')
    fork.add_argument('--source-run', type=Path, required=True)
    fork.add_argument('--generation', type=int, required=True)
    fork.add_argument('--plan', type=Path, required=True)
    fork.add_argument('--prompt-version', choices=PROMPT_VERSIONS, default=DEFAULT_PROMPT_VERSION)
    commands.add_parser('status')
    commands.add_parser('logs')
    advance = commands.add_parser('advance')
    advance.add_argument('--execute', action='store_true')
    advance.add_argument('--retry', action='store_true')
    submit = commands.add_parser('submit')
    submit.add_argument('--feedback', type=Path, required=True)
    analysis = commands.add_parser('analysis', help='Run an audited local review test')
    analysis.add_argument('--script', type=Path, required=True)
    analysis.add_argument('--timeout-seconds', type=int, default=600)
    pause = commands.add_parser('pause')
    pause.add_argument('--reason', required=True)
    worker = commands.add_parser('_worker', help=argparse.SUPPRESS)
    worker.add_argument('--attempt', required=True)
    run = commands.add_parser('_run-stage', help=argparse.SUPPRESS)
    run.add_argument('--target', type=int, required=True)
    args = parser.parse_args(argv)
    session = FormalSession(args.session, base=args.base)
    if args.command == 'init':
        result = session.init(args.plan, prompt_version=args.prompt_version)
    elif args.command == 'import-human':
        result = session.import_human(args.source_run, args.generation, args.plan)
    elif args.command == 'status':
        result = session.status()
    elif args.command == 'logs':
        result = session.logs()
    elif args.command == 'advance':
        result = session.advance(execute=args.execute, retry=args.retry)
    elif args.command == 'submit':
        result = session.submit(args.feedback)
    elif args.command == 'analysis':
        result = session.analysis(args.script, timeout_seconds=args.timeout_seconds)
    elif args.command == 'pause':
        result = session.pause(args.reason)
    elif args.command == '_worker':
        result = session.worker(args.attempt)
    else:
        return session.run_stage(args.target)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, OSError, RuntimeError) as exc:
        print(json.dumps({'error': redact(str(exc))}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(1)
