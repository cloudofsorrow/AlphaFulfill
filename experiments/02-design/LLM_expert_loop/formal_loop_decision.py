#!/usr/bin/env python3
"""V3 cost-decision loop: audited human-path import and extra expert mutations.

Legacy controllers/engines remain frozen. This entry point defaults to v3;
formal_loop_versioned.py retains the archived v1/v2 protocols.
"""
from __future__ import annotations

import argparse
import copy
import re
from dataclasses import fields
import json
import hashlib
import shutil
from pathlib import Path
import sys
import subprocess
import uuid
import tempfile
from urllib.parse import urlsplit, urlunsplit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from expert_loop_unrestricted import (Session, ROOT, RunLock, ManagedRun, atomic_json, read_json,
    sha256, latest_checkpoint, recover_journal_tail, verify_run, redact, validate_plan, process_alive)
from experiment_store import EventLog, utc_now

PROMPT_VERSIONS = {'v3-cost-decisions': {'file': 'v3-cost-decisions.md', 'analysis': True}}
DEFAULT_PROMPT_VERSION = 'v3-cost-decisions'


def public_endpoint(url):
    value = urlsplit(url)
    return urlunsplit((value.scheme, value.netloc.rsplit('@', 1)[-1], value.path, '', ''))


def validate_formal(plan):
    options, _ = validate_plan(plan)
    if plan.get('workflow') != 'formal_phased_expert':
        raise ValueError('not a formal phased Expert plan')
    phases = plan.get('phases', [])
    if [p.get('until_generation') for p in phases] != plan['stage_ends']:
        raise ValueError('phase schedule must exactly cover stage_ends')
    for phase in phases:
        if set(phase) != {'until_generation', 'checker_model', 'select_objectives', 'select_tol',
                          'max_api_calls', 'early_stop_patience'}:
            raise ValueError('phase may only change the predeclared runtime settings')
        if not phase['checker_model']:
            raise ValueError('checker model required')
        objectives = phase['select_objectives']
        if (not isinstance(objectives, list) or not objectives or len(set(objectives)) != len(objectives)
                or set(objectives) - {'cost', 'dispatch_time', 'presolve_time'} or 'cost' not in objectives):
            raise ValueError('invalid selection objectives')
        if not isinstance(phase['select_tol'], (float, int)) or not 0 <= phase['select_tol'] < 1:
            raise ValueError('invalid Pareto tolerance')
        if len(objectives) > 1 and phase['select_tol'] <= 0:
            raise ValueError('multi-objective selection requires a positive select_tol')
        if type(phase['max_api_calls']) is not int or phase['max_api_calls'] < 1:
            raise ValueError('positive cumulative generator budget required')
        if phase['early_stop_patience'] is not None and (type(phase['early_stop_patience']) is not int or phase['early_stop_patience'] < 1):
            raise ValueError('early_stop_patience must be positive or null')
    initial = phases[0]
    if (options.checker_model != initial['checker_model']
            or options.select_objectives.split(',') != initial['select_objectives']
            or options.select_tol != initial['select_tol']
            or options.max_api_calls != initial['max_api_calls']
            or (None if options.disable_early_stopping else options.early_stop_patience) != initial['early_stop_patience']):
        raise ValueError('initial runner arguments differ from first phase')
    policies = plan.get('review_target_policies', {})
    if set(policies) != {str(g) for g in plan['review_generations']}:
        raise ValueError('review target policy required for each review')
    if set(policies.values()) - {'any'}:
        raise ValueError('unrestricted wrapper requires any target policy at every review')
    if plan.get('expert_feedback_policy') not in {'independent', 'historical_replay', 'pending'}:
        raise ValueError('expert feedback policy required')
    if plan['expert_feedback_policy'] == 'pending' and not plan.get('unresolved_parameters'):
        raise ValueError('pending feedback policy must be declared unresolved')
    return options


class FormalSession(Session):
    def check_fixed(self):
        super().check_fixed()
        cfg = self.config()
        for name, digest in cfg['decision_sources'].items():
            if sha256(HERE / name) != digest:
                raise ValueError(f'frozen decision source changed: {name}')
        validate_formal(self.plan)
        if self.plan['expert_protocol']['tag_scheduling'] != 'additional_scoped_expert_mutations':
            raise ValueError('unexpected mutation policy')
        if any(p['checker_model'] != 'gpt-6.1-sol' for p in self.plan['phases']):
            raise ValueError('checker must be gpt-6.1-sol')

    def init(self, template, *, prompt_version=DEFAULT_PROMPT_VERSION):
        if prompt_version != DEFAULT_PROMPT_VERSION:
            raise ValueError('use the legacy versioned wrapper for older prompts')
        plan = read_json(template)
        validate_formal(plan)
        super().init(template)
        cfg = self.config()
        agent = self.workspace / 'AGENTS.md'
        text = agent.read_text()
        start = text.index('## 算法审核\n')
        end = text.index('\n## ', start + 1)
        text = text[:start] + ('## 专家决策\n\n'
            '必须阅读 expert_prompt.md、EXPERT_GUIDE.md 和本轮 packet/DECISION_BRIEF.md，按 v3 协议作决策。\n'
            '允许在 analysis_tmp 对副本作实验；只能通过标签影响正式个体，不改 packet/runtime/run。\n'
            '禁止撤回/关闭标签；新增或 revise 均可，只有逐代 checker 能结案。\n') + text[end:]
        text = text.replace('常规输出只写 rounds/gXXXXX/feedback.json、review.md、notes/、incidents 中的诊断笔记',
            '常规输出写 rounds/gXXXXX/feedback.json、review.md、analysis_tmp/、notes/、incidents 中的诊断笔记')
        text = text.replace('本实验 generator/checker 为 deepseek-v4-pro',
            '本实验 generator 为 deepseek-v4-pro、checker 为 gpt-6.1-sol')
        text = text.replace('默认 pilot 是累计第 2 代审核、累计第 3 代结束',
            '本分支从 human 历史节点开始审核；全局 g005/g011/g015 三个决策点，g018 不审核，目标 g019；g015 后保留 patience=2')
        text += ('\n普通调用每代 4×(1+4)+4=24；额外专家调用每代最多为 5×P标签个体数+D标签个体数。'
            'both 同时计入两类；相同个体相同 scope 多个标签合入一个 prompt。估时须包含这些额外任务。'
            '全局 LLM 并发 12（每个分支独立上限），先 P、再 D、再适配，各内部并行。'
            '专家请求不扣普通 API 预算不等于免费，实际调用/重试和 token 仍记账。\n')
        agent.chmod(0o644)
        agent.write_text(text)
        for dest, source in [('expert_prompt.md', 'v3-cost-decisions.md'), ('EXPERT_GUIDE.md', 'v3-expert-guide.md')]:
            shutil.copyfile(HERE / 'templates/expert_prompts' / source, self.workspace / dest)
        import shlex
        command = ' '.join(shlex.quote(str(x)) for x in (cfg['python'], Path(__file__), '--base', self.base, '--session', self.id))
        runbook = self.workspace / 'RUNBOOK.md'
        runbook.chmod(0o644)
        runbook.write_text(
            '# 本分支运行指南\n\n'
            '在 Codex 选择 Astra，推理强度 high。包装器不替你选择对话模型。先阅读 AGENTS.md、expert_prompt.md、EXPERT_GUIDE.md。\n\n'
            f'```bash\n{command} status\n{command} advance\n{command} logs\n```\n\n'
            '初始化后状态为 awaiting_review：先做当前节点专家决策，再提交，不能先跳过审核。advance 此时仅预览提交后的下一阶段，禁止 execute。\n\n'
            f'```bash\n{command} analysis --script rounds/gXXXXX/analysis_tmp/scripts/probe.py --timeout-seconds 600\n'
            f'{command} submit --feedback rounds/gXXXXX/feedback.json\n'
            f'{command} advance\n{command} advance --execute\n```\n\n'
            '真实启动须用户授权；授权后自行完成后续阶段。局部失败不暂停；余额/鉴权问题等待外部恢复。'
            f'故障恢复用 `{command} advance --retry --execute`；暂停用 `{command} pause --reason 原因`。\n\n'
            '分析脚本仅在当前 analysis_tmp 内执行，单次最多 600 秒，数量不限；完整性前后检查，不是操作系统沙箱。'
            '资料和接口清单见 EXPERT_GUIDE.md。标签修改使用 tag_actions/revise；不支持 withdraw。\n'
            '自动阶段和 patience 以 plan.json 为准：g015 后 patience=2，可能在 g019 前按计划早停。'
            'API 上限只约束普通生成调用，专家额外请求计入 api_calls、不计 budget_api_calls；传输重试与 checker 日志另有明细。\n')
        for name in ('AGENTS.md', 'RUNBOOK.md', 'expert_prompt.md', 'EXPERT_GUIDE.md'):
            path = self.workspace / name
            path.chmod(0o444)
            cfg['instructions_sha256'][name] = sha256(path)
        cfg.update(formal_loop_sha256=sha256(Path(__file__)), cost_engine_sha256=sha256(HERE / 'decision_engine.py'),
            expert_protocol_sha256=sha256(self.workspace / 'expert_prompt.md'), prompt_version=prompt_version,
            expert_analysis_sha256=sha256(HERE / 'expert_analysis.py'))
        cfg['decision_sources'] = {name: sha256(HERE / name) for name in (
            'formal_loop_decision.py', 'decision_engine.py', 'human_branch_import.py',
            'expert_analysis.py', 'compare_test_populations.py')}
        atomic_json(self.control / 'config.json', cfg)
        self.check_fixed()
        return self.state()

    def export_packet(self, checkpoint, *, final=False):
        from expert_loop_unrestricted import tree_hashes
        generation = checkpoint['iteration']
        folder = self.workspace / 'rounds' / f'g{generation:05d}'
        existed = (folder / 'packet').exists()
        packet = super().export_packet(checkpoint, final=final)
        if not PROMPT_VERSIONS[self.config()['prompt_version']]['analysis']:
            return packet
        if not existed:
            # Replace the inherited pilot-only prohibition before this new
            # cost-protocol packet is presented to the expert.
            evaluation = packet / 'task/EVALUATION.md'
            evaluation.chmod(0o644)
            evaluation.write_text(evaluation.read_text().replace(
                'No extra evaluation is permitted during expert review.',
                'Separate local tests of copied candidates are permitted via analysis; '
                'they never replace the official evolution evaluations.'))
            evaluation.chmod(0o444)
            self.add_decision_materials(packet, checkpoint, final=final)
            guard_path = self.control / f'guard-g{generation:05d}.json'
            guard = read_json(guard_path)
            guard['packet'] = tree_hashes(packet)
            atomic_json(guard_path, guard)
        analysis = folder / 'analysis_tmp'
        for name in ('scripts', 'cases', 'copies', 'results'):
            (analysis / name).mkdir(parents=True, exist_ok=True)
        readme = analysis / 'README.md'
        if not readme.exists():
            readme.write_text('本轮专家验证区。复制候选到 copies，脚本放 scripts，反例放 cases。'
                '通过 RUNBOOK 的 analysis 命令执行；结果自动写 results。'
                '不得修改原始 packet/run 或回写正式评估。标签应引用关键证据并具体说明代码改法。\n')
        return packet

    def add_decision_materials(self, packet, checkpoint, *, final=False):
        from expert_loop_unrestricted import copy_text
        from static.src.utils.human_tags import active_tags
        generation = checkpoint['iteration']
        reviews = self.plan['review_generations']
        next_end = next((g for g in self.plan['stage_ends'] if g > generation), generation)
        start = self.plan.get('branch_generation', reviews[0])
        remaining = [g for g in reviews if g >= generation]
        ordinal = reviews.index(generation) + 1 if generation in reviews else None
        lines = ['# 本轮成本决策上下文', '',
            f'- 已完成：g000 初始化及 g001–g{generation:03d}，共 {generation} 代演化。',
            f'- 本分支接手于 g{start:03d}；全局决策节点：' + '、'.join(f'g{g:03d}' for g in reviews) + '。',
            f'- 当前为全局第 {ordinal}/{len(reviews)} 次决策；含本次还剩 {len(remaining)} 次。' if ordinal else '- 最终结果，无进一步审核。',
            f'- 本次意见服务 g{generation+1:03d}–g{next_end:03d}，计划 {next_end-generation} 代；未解决标签随后继续继承，直到 checker 结案。' if not final else '- 计划已结束。',
            '- 主目标降低 cost；同 cost 再减少运行时间。g015 后保留 patience=2，实际可能提前结束。',
            f'- 累计逻辑生成调用 {checkpoint["api_calls"]}；扣普通预算 {checkpoint.get("budget_api_calls", checkpoint["api_calls"])}；差额为额外专家任务（含继承账本）。',
            '', '## 逐代训练最低 cost（当前代种群，不是累计最优，也不是测试集）', '']
        previous = None
        for stat in checkpoint['generation_stats']:
            value = stat['cost_min']
            delta = '' if previous is None else f'；较上一代 {value-previous:+.6f}'
            lines.append(f'- g{stat["iteration"]:03d}: {value:.6f}{delta}')
            previous = value
        p = sum(any(t.get('scope', 'both') in ('presolve', 'both') for t in active_tags(i.get('human_tags'))) for i in checkpoint['population'])
        d = sum(any(t.get('scope', 'both') in ('dispatch', 'both') for t in active_tags(i.get('human_tags'))) for i in checkpoint['population'])
        lines += ['', f'当前 active 标签覆盖 P={p}、D={d} 个个体；按现有标签每代名义额外调用 {5*p+d} 次，普通调用另有 24 次。提交新标签后须重新估时。',
                  '这些是尝试数，失败/适配门槛/预算会影响完成数；不保证成本降低。详见 EXPERT_GUIDE.md。']
        (packet / 'DECISION_BRIEF.md').write_text('\n'.join(lines) + '\n')
        for file in (self.run / 'historical/populations').glob('*.json'):
            copy_text(file, packet / 'history/populations' / file.name)
        seen = set()
        for path in sorted((self.run / 'checkpoints').glob('*.json')):
            value = read_json(path)
            g = value['iteration']
            if g in seen or g > generation or value.get('checkpoint_phase') != 'generation_complete':
                continue
            seen.add(g)
            dest = packet / 'history/populations' / f'g{g:05d}.json'
            if not dest.exists():
                atomic_json(dest, dict(generation=g, population=value['population']))
        for meta in (self.run / 'individuals').glob('*/result.json'):
            if read_json(meta)['generation'] > generation:
                continue
            for file in meta.parent.iterdir():
                if file.is_file() and file.suffix in {'.json', '.jsonl', '.py'}:
                    copy_text(file, packet / 'history/individuals' / meta.parent.name / file.name)
        for name in ('evaluator.py', 'interface.py', 'code_extractor.py', 'types.py'):
            copy_text(ROOT / 'static/src/evolve_v7' / name, packet / 'task' / name)
        notes = self.run / 'historical/IMPORT_NOTES.md'
        if notes.exists():
            copy_text(notes, packet / 'IMPORT_NOTES.md')
        for file in packet.rglob('*'):
            if file.is_file():
                file.chmod(0o444)

    def analysis(self, script, *, timeout_seconds=600):
        self.check_fixed()
        if not PROMPT_VERSIONS[self.config()['prompt_version']]['analysis']:
            raise ValueError('v1-basic does not permit executing candidate tests')
        from expert_analysis import run_analysis
        return run_analysis(self, script, timeout_seconds=timeout_seconds)

    def import_human(self, source, generation, template):
        from human_branch_import import import_human
        return import_human(self, source, generation, template)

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

    def phase(self):
        return self.plan['phases'][self.state()['stage_index']]

    def command(self, target):
        return [self.config()['python'], str(Path(__file__)), '--base', str(self.base),
                '--session', self.id, '_run-stage', '--target', str(target)]

    def advance(self, *, execute=False, retry=False):
        if self.state()['state'] == 'awaiting_review':
            self.check_fixed()
            if execute:
                raise ValueError('submit the current expert review before execute')
            phase = self.plan['phases'][self.state()['stage_index'] + 1]
            return dict(execute=False, requires_review=True, target_generation=phase['until_generation'],
                        argv=self.command(phase['until_generation']), phase_configuration=phase)
        if execute and self.plan.get('unresolved_parameters'):
            raise ValueError('formal parameters still unresolved: ' + ', '.join(self.plan['unresolved_parameters']))
        result = self._advance(execute=execute, retry=retry)
        result['phase_configuration'] = self.phase()
        result['unresolved_parameters'] = self.plan.get('unresolved_parameters', [])
        return result

    def validate_feedback(self, feedback, index):
        payload = copy.deepcopy(feedback)
        actions = payload.pop('tag_actions', [])
        if not isinstance(actions, list):
            raise ValueError('tag_actions must be a list')
        if payload.get('decision') != 'tag' and actions:
            raise ValueError('tag actions require decision=tag')
        if payload.get('decision') == 'tag' and not payload.get('tags') and actions:
            payload['decision'] = 'no_action'  # Validate the ordinary fields first.
        super().validate_feedback(payload, index)
        folder = self.workspace / 'rounds' / f"g{index['generation']:05d}" / 'packet'
        population = {i['id']: i for i in read_json(folder / 'population.json')}
        for tag in feedback['tags']:
            if any(any(t['id'] == tag['id'] for t in population[i].get('human_tags', []))
                   for i in tag['candidate_ids']):
                raise ValueError('use tag_actions/revise for an existing tag ID; preserve its version history')
        touched = {(identifier, tag['id']) for tag in feedback['tags'] for identifier in tag['candidate_ids']}
        for action in actions:
            required = {'action', 'tag_id', 'candidate_ids', 'rationale'}
            allowed = required | {'instruction', 'scope', 'title'}
            if not isinstance(action, dict) or not required <= set(action) or set(action) - allowed:
                raise ValueError('invalid tag action fields')
            if action['action'] != 'revise':
                raise ValueError('only revise is allowed; only checker may close a tag')
            if not isinstance(action['tag_id'], str) or not action['tag_id'].strip():
                raise ValueError('tag action ID required')
            if not isinstance(action['rationale'], str) or not action['rationale'].strip():
                raise ValueError('tag action rationale required')
            ids = action['candidate_ids']
            if not isinstance(ids, list) or not ids or any(type(i) is not int for i in ids) or len(ids) != len(set(ids)):
                raise ValueError('tag action requires unique current candidate IDs')
            if action['action'] == 'revise' and (not isinstance(action.get('instruction'), str) or not action['instruction'].strip()):
                raise ValueError('revised instruction required')
            if 'title' in action and (not isinstance(action['title'], str) or not action['title'].strip()):
                raise ValueError('revision title must be nonempty text')
            if 'scope' in action and action['scope'] not in {'presolve', 'dispatch', 'both'}:
                raise ValueError('invalid revision scope')
            for identifier in ids:
                if identifier not in population or not any(t['id'] == action['tag_id'] for t in population[identifier].get('human_tags', [])):
                    raise ValueError('tag action refers to an absent current individual/tag')
                if (identifier, action['tag_id']) in touched:
                    raise ValueError('overlapping tag actions or new tags')
                touched.add((identifier, action['tag_id']))

    def commit_feedback(self, feedback, digest, guard):
        """Reuse the atomic ledger, materializing explicit revisions before commit."""
        from static.scripts.add_human_tag import upsert_human_tag
        from static.src.utils.human_tags import HumanTag, timestamp
        from experiment_store import verify_events
        original, anchor = self.anchor(guard)
        previous = next((e for e in verify_events(self.run) if e['type'] == 'human_review'
            and e['payload'].get('review_id') == feedback['review_id']), None)
        if previous is None:
            population = copy.deepcopy(original['population'])
            reviewer = f"{'OFFLINE fixture' if self.state().get('offline') else 'Astra Expert'}/{self.id}"
            by_id = {i['id']: i for i in population}
            for action in feedback.get('tag_actions', []):
                for identifier in action['candidate_ids']:
                    ind = by_id[identifier]
                    for index, payload in enumerate(ind.get('human_tags', [])):
                        if payload['id'] != action['tag_id']:
                            continue
                        tag = HumanTag.from_dict(payload)
                        before = {key: getattr(tag, key) for key in ('scope', 'title', 'instruction', 'rationale', 'status')}
                        if action['action'] != 'revise':
                            raise ValueError('only checker may close tags')
                        tag.instruction = action['instruction']
                        tag.rationale = action['rationale']
                        tag.scope = action.get('scope', tag.scope)
                        tag.title = action.get('title', tag.title)
                        tag.status = 'open'
                        tag.deactivated_at = tag.deactivated_by = tag.deactivation_reason = None
                        tag.history.append(dict(event='expert_' + action['action'], at=timestamp(),
                            by=reviewer, review_id=feedback['review_id'], previous=before))
                        ind['human_tags'][index] = tag.to_dict()
            for tag in feedback['tags']:
                for identifier in tag['candidate_ids']:
                    ind = by_id[identifier]
                    ind['human_tags'] = upsert_human_tag(ind.get('human_tags'), tag_id=tag['id'],
                        scope=tag['scope'], title=tag['title'], instruction=tag['instruction'],
                        rationale=tag['rationale'], source=reviewer)
            cost = original['validation_history'][-1]['cost'] if original.get('validation_history') else min(
                i['result']['cost_real'] for i in population)
            EventLog(self.run).append('human_review', review_id=feedback['review_id'],
                generation=original['iteration'], decision=feedback['decision'], reviewer=reviewer,
                candidate_ids=sorted(by_id), tag_updates={str(i['id']): i.get('human_tags', []) for i in population},
                tag_actions=feedback.get('tag_actions', []), feedback_sha256=digest,
                checkpoint=str(anchor.relative_to(self.run)),
                packet_sha256=hashlib.sha256(json.dumps(guard['packet'], sort_keys=True).encode()).hexdigest(),
                early_stopping_reset=dict(previous=original.get('early_stopping', {}), anchor_cost=cost,
                                          iterations_without_improvement=0), recorded_at=__import__('experiment_store').utc_now())
        return super().commit_feedback(feedback, digest, guard)

    def submit(self, path):
        with RunLock(self.control / 'analysis-execution'):
            return self._submit_after_analysis(path)

    def _submit_after_analysis(self, path):
        # The pilot wrapper has one review only. For multiple reviews the
        # current generation, rather than the previous receipt's generation,
        # identifies the active packet.
        with RunLock(self.control):
            state = self.state()
            if state['state'] == 'awaiting_review':
                state['review_generation'] = state['generation']
                self.save(state)
        return super().submit(path)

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
        state.update(generation=checkpoint["iteration"], api_calls=checkpoint["api_calls"], budget_api_calls=checkpoint.get("budget_api_calls", checkpoint["api_calls"]))
        if checkpoint["iteration"] < target:
            reason = "api_budget" if checkpoint.get("budget_api_calls", checkpoint["api_calls"]) >= checkpoint["config"]["max_api_calls"] else "early_stop"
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

    def run_stage(self, target):
        """Called by the existing worker, never by an expert editing run records."""
        self.check_fixed()
        if self.state()['state'] != 'running':
            raise ValueError('stage execution requires a running wrapper task')
        phase = self.phase()
        if target != phase['until_generation']:
            raise ValueError('target differs from frozen schedule')
        if self.plan.get('unresolved_parameters'):
            raise ValueError('formal parameters unresolved')
        from static.src.evolve_v7.run_eoh_v7 import _load_instances_from_dir
        if not (self.run / 'manifest.json').exists():
            raise ValueError('import-human must initialize the historical branch first')
        from decision_engine import V4EoHConfig
        from decision_engine import BoundedChannelEoHEngine
        from static.src.config import CONFIG
        from experiment_store import capture_console
        with RunLock(self.run):
            recover_journal_tail(self.run)
            store = ManagedRun(self.run)
            store.verify_inputs_and_code()
            checkpoint, path = latest_checkpoint(self.run)
            prior_bound = 0 if self.state()['stage_index'] == 0 else self.plan['stage_ends'][self.state()['stage_index'] - 1]
            if checkpoint['iteration'] < prior_bound or checkpoint['iteration'] > target:
                raise ValueError('checkpoint does not belong to this stage')
            if self.state()['stage_index'] > 0 and not any(
                    r['generation'] == prior_bound for r in checkpoint.get('human_review_rounds', [])):
                raise ValueError('previous stage expert review is missing')
            values = copy.deepcopy(checkpoint['config'])
            original = {k: values.get(k) for k in ('checker_model', 'select_objectives', 'select_tol', 'max_iters', 'max_api_calls', 'early_stop_patience')}
            spent = checkpoint.get('budget_api_calls', checkpoint['api_calls'])
            for directory in (self.run / 'llm_raw').iterdir():
                prefix = directory.name.split('_', 1)[0]
                if directory.is_dir() and prefix.isdigit() and int(prefix) > checkpoint['api_calls']:
                    record = directory / 'reservation.json'
                    if not record.exists():
                        record = directory / 'meta.json'
                    spent += int(read_json(record).get('budget_charged', True)) if record.exists() else 1
            if phase['max_api_calls'] < spent:
                raise ValueError('scheduled ordinary budget below charged calls')
            values.update(max_iters=target, checker_model=phase['checker_model'],
                          select_objectives=tuple(phase['select_objectives']), select_tol=phase['select_tol'],
                          max_api_calls=phase['max_api_calls'], early_stop_patience=phase['early_stop_patience'])
            values['checkpoint_dir'] = self.run
            values['rules_path'] = self.run / 'rules.md'
            known = {f.name for f in fields(V4EoHConfig)}
            if set(values) - known:
                raise ValueError('unsupported checkpoint config fields')
            cfg = V4EoHConfig(**values)
            endpoints = {}
            for label, model in (('main', cfg.model), ('checker', cfg.checker_model)):
                route = CONFIG.deepseek if model.lower().startswith('deepseek') else CONFIG.api
                if not route.url or not route.api_key:
                    raise ValueError(f'{label} API URL/key missing; restore configured credentials externally')
                endpoints[label] = public_endpoint(route.url)
            if endpoints['main'] != read_json(self.run / 'inputs.json')['endpoints']['main']:
                raise ValueError('generator endpoint changed since launch')
            manifest = read_json(self.run / 'manifest.json')
            arguments = {**manifest['arguments'], 'max_iters': target, 'checker_model': cfg.checker_model,
                'select_objectives': ','.join(cfg.select_objectives), 'select_tol': cfg.select_tol,
                'max_api_calls': cfg.max_api_calls, 'disable_early_stopping': cfg.early_stop_patience is None,
                'early_stop_patience': cfg.early_stop_patience}
            store.start(arguments, resume=True)
            try:
                store.events.append('scheduled_phase_applied', generation=checkpoint['iteration'],
                    target_generation=target, source_checkpoint=str(path.relative_to(self.run)),
                    plan_sha256=self.config()['plan_sha256'], previous=original, phase=phase,
                    formal_loop_sha256=self.config()['formal_loop_sha256'],
                    cost_engine_sha256=self.config()['cost_engine_sha256'],
                    expert_protocol_sha256=self.config()['expert_protocol_sha256'],
                    endpoints=endpoints, generator_budget=cfg.max_api_calls,
                    source='frozen formal Expert phase schedule')
                with capture_console(store.attempt / 'console.log'):
                    engine = BoundedChannelEoHEngine(cfg, _load_instances_from_dir(self.run / 'inputs/train'))
                    engine.resume()
                    if cfg.dlp_regret_enabled and not engine.dlp_costs:
                        from static.src.evolve_v7.run_eoh_v7 import _compute_dlp_costs
                        engine.dlp_costs = _compute_dlp_costs(engine.train_instances)
                    engine.run()
                    engine._raise_if_fatal_llm_error()
                store.finish('completed')
                return 0
            except BaseException as exc:
                import traceback
                with (store.attempt / 'console.log').open('a') as stream:
                    traceback.print_exc(file=stream)
                store.finish('interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed', error=redact(str(exc)))
                raise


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
