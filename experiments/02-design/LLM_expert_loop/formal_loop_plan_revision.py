#!/usr/bin/env python3
"""Formal staged Expert loop with a predeclared checker/selection schedule.

Versioned unrestricted-target wrapper; the original formal wrapper is preserved.
The existing pilot wrapper and evolution engine are unchanged. First launch uses
the native V7 runner. Later stages verify its immutable records, restore its
checkpoint and apply ONLY the settings declared in the frozen phase schedule.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import fields
import json
import hashlib
import shutil
from pathlib import Path
import sys
from urllib.parse import urlsplit, urlunsplit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from expert_loop_unrestricted import (Session, ROOT, RunLock, ManagedRun, atomic_json, read_json,
    sha256, latest_checkpoint, recover_journal_tail, verify_run, redact, validate_plan)
from experiment_store import EventLog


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
        if cfg.get('formal_loop_sha256') != sha256(Path(__file__)):
            raise ValueError('formal wrapper source changed')
        validate_formal(self.plan)

    def init(self, template):
        plan = read_json(template)
        validate_formal(plan)
        result = super().init(template)
        cfg = self.config()
        agent = self.workspace / 'AGENTS.md'
        agent.chmod(0o644)
        text = agent.read_text().replace("根据任务语义提出至多 plan.json 允许数量的结构化标签", "根据任务语义提出结构化标签，每次审核不设标签数量上限")
        text = text.replace('本实验 generator/checker 为 deepseek-v4-pro，生成输出上限 80000 token；使用既有 DeepSeek 专用配置',
            '本实验 generator 为 deepseek-v4-pro，checker 按 plan.json 的 phases 切换，生成输出上限 80000 token；使用各模型既有配置')
        text += ('\n## 正式多阶段实验\n\n'
            '- 只使用本目录 RUNBOOK 指定的 formal_loop_plan_revision.py 包装器；不使用 pilot 的 expert_loop.py 入口。\n'
            '- 自动段末为 g005/g011/g015/g018/g019，前四个节点审核，g019 完成。具体以冻结计划为准。\n'
            '- checker 在第一次审核提交后切换至 gpt-5.5；g015 审核提交后启用 cost、dispatch_time、presolve_time 多目标选择，容差 0.005。累计调用预算和 early-stop patience 也按冻结阶段表切换，不由专家自由改参数。\n'
            '- 审阅完整当前种群。每个审核节点均可自主选择当前种群中任意一个、多个或全部个体添加标签，不限制目标，不设标签数量上限，也不强制覆盖全种群。候选关联理由必须写清。\n'
            '- Astra 按当前材料独立提出专家意见，不照抄历史人工标签，不把历史修复方向当作已发现的代码缺陷。运行监督与 pilot 一致，局部生成失败继续；小规模工程故障按上文自主修复、验证并断点恢复，不手改进化个体。\n'
            '- 全局建议仍只占普通 offspring 槽；一代只有 4 个 P 和 4 个 D 槽，不能宣称 12 个被标记候选会在下一代全部被修改。\n'
            '- 如计划包含 unresolved_parameters，只能检查/预览并报告缺失参数，不能开始正式付费运行。\n')
        agent.write_text(text)
        agent.chmod(0o444)
        runbook = self.workspace / 'RUNBOOK.md'
        runbook.chmod(0o644)
        runbook.write_text(runbook.read_text().replace(str(HERE / 'expert_loop_unrestricted.py'), str(HERE / 'formal_loop_plan_revision.py'))
            + '\n正式阶段切换由冻结 phases 控制。模型并发上限 12，全局共享；三个生成阶段依次执行。'
              '首段正常 30+5×24=150 次 generator 调用，全程约 486 次，失败/补充可能改变数量。\n')
        runbook.chmod(0o444)
        cfg['instructions_sha256']['AGENTS.md'] = sha256(agent)
        cfg['instructions_sha256']['RUNBOOK.md'] = sha256(runbook)
        cfg['formal_loop_sha256'] = sha256(Path(__file__))
        atomic_json(self.control / 'config.json', cfg)
        state = self.state()
        state['configuration_complete'] = not bool(plan.get('unresolved_parameters'))
        self.save(state)
        self.check_fixed()
        return self.state()

    def fork_review(self, source_id, generation, template):
        """Create an audited branch at a saved pre-review checkpoint; no model calls.

        The parent remains the archive. Only files authenticated by the review
        guard enter the branch; mutable views are rebuilt from that checkpoint.
        Paid calls discarded by branching remain reserved against the budget.
        """
        from formal_loop import FormalSession as HistoricalSession
        from expert_loop_unrestricted import tree_hashes, assert_equal
        from experiment_store import seal_artifacts, verify_events
        from static.src.utils.human_tags import HumanTagIndex, write_individual_tags
        from static.src.utils.consistency_tags import (ConsistencyTagIndex,
            write_individual_consistency_tags)
        source = HistoricalSession(source_id, base=self.base)
        source.check_fixed()
        if source.state()['state'] not in {'early_stop', 'completed', 'awaiting_review'}:
            raise ValueError('source must be stopped before branching')
        report = verify_run(source.run, check_current_code=True)
        if not report['ok']:
            raise ValueError(f'parent integrity failed: {report["errors"]}')
        plan = read_json(template)
        validate_formal(plan)
        changed = {k for k in set(plan) | set(source.plan) if plan.get(k) != source.plan.get(k)}
        if changed - {'name', 'max_tags_per_review', 'review_target_policies'}:
            raise ValueError('fork may change only tag count and target policies')
        if generation != plan['review_generations'][0]:
            raise ValueError('this migration supports the first pre-review checkpoint only')
        guard = read_json(source.control / f'guard-g{generation:05d}.json')
        packet = source.workspace / 'rounds' / f'g{generation:05d}' / 'packet'
        assert_equal('source packet', guard['packet'], tree_hashes(packet))
        checkpoint, anchor = source.anchor(guard)
        if (checkpoint['iteration'] != generation or checkpoint.get('human_review_rounds')
                or checkpoint['checkpoint_phase'] != 'generation_complete'):
            raise ValueError('expected complete checkpoint before first human review')
        # Locate and authenticate the exact old event prefix, without changing it.
        prefix = bytearray()
        digest = hashlib.sha256()
        for line in (source.run / 'events.jsonl').read_bytes().splitlines(keepends=True):
            prefix.extend(line)
            digest.update(line)
            if digest.hexdigest() == guard['run']['events.jsonl']:
                break
        else:
            raise ValueError('authenticated pre-review journal prefix unavailable')
        rebuilt = {'artifacts.json', 'events.jsonl', 'summary.json', 'status.json',
                   'evolve.log', 'llm_log.json', 'presolve_history.json',
                   'human_tags.json', 'consistency_tags.json'}
        for ind in checkpoint['population']:
            for name in ('result.json', 'human_tags.json', 'consistency_tags.json'):
                rebuilt.add(f'individuals/{ind["id"]:05d}/{name}')
        # Every other artifact, especially caches/code/evaluations, must be exact.
        copied = {}
        for relative, expected in guard['run'].items():
            if relative in rebuilt:
                continue
            path = source.run / relative
            if not path.is_file() or sha256(path) != expected:
                raise ValueError(f'pre-review artifact unavailable: {relative}')
            copied[relative] = expected
        spent = max(source.state().get('api_calls', 0), checkpoint['api_calls'],
                    *[int(p.name.split('_', 1)[0]) for p in (source.run / 'llm_raw').iterdir()
                      if p.name.split('_', 1)[0].isdigit()])
        self.init(template)
        self.run.mkdir()
        for relative in copied:
            destination = self.run / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source.run / relative, destination)
        (self.run / 'events.jsonl').write_bytes(prefix)
        verify_events(self.run)
        # Original checkpoint bytes and manifest stay unchanged, never rehashed
        # to excuse modifications. The branch identity is an appended event.
        shutil.copy2(anchor, self.run / 'summary.json')
        shutil.copy2(packet / 'evolve.log', self.run / 'evolve.log')
        atomic_json(self.run / 'presolve_history.json', checkpoint['presolve_history'])
        atomic_json(self.run / 'llm_log.json', [read_json(p) for p in sorted(
            (self.run / 'llm_raw').glob('*/meta.json'))])
        for ind in checkpoint['population']:
            directory = self.run / 'individuals' / f'{ind["id"]:05d}'
            atomic_json(directory / 'result.json', guard['metadata'][str(ind['id'])])
            write_individual_tags(directory, ind.get('human_tags', []))
            write_individual_consistency_tags(directory, ind.get('consistency_tags', []))
        HumanTagIndex.from_population(self.run, checkpoint['population']).save()
        ConsistencyTagIndex.from_population(self.run, checkpoint['population']).save()
        reservation = self.run / 'llm_raw' / f'{spent:04d}_archived_parent_budget'
        reservation.mkdir(exist_ok=False)
        atomic_json(reservation / 'reservation.json', dict(
            source_session=source_id, through_call=spent,
            checkpoint_calls=checkpoint['api_calls'],
            reason='Preserve paid parent calls; no discarded candidate content imported'))
        provenance = dict(source_session=source_id, source_run=str(source.run),
            branch_session=self.id, generation=generation,
            checkpoint_sha256=sha256(anchor), source_guard_sha256=sha256(
                source.control / f'guard-g{generation:05d}.json'),
            original_journal_prefix_sha256=hashlib.sha256(prefix).hexdigest(),
            inherited_checkpoint_calls=checkpoint['api_calls'], reserved_paid_calls=spent,
            discarded_parent_calls=spent-checkpoint['api_calls'],
            copied_artifact_sha256=copied, rebuilt_views=sorted(rebuilt),
            policy_changes={k: dict(before=source.plan.get(k), after=plan.get(k)) for k in sorted(changed)},
            authorization='User requested re-review at g005 without tag target/count limits, discard later evolution and continue')
        atomic_json(self.run / 'review_fork.json', provenance, exclusive=True)
        EventLog(self.run).append('review_branch_created', **provenance)
        atomic_json(self.run / 'status.json', dict(state='ready', reason='pre-review branch'))
        seal_artifacts(self.run)
        report = verify_run(self.run, check_current_code=True)
        if not report['ok']:
            raise ValueError(f'branch verification failed: {report["errors"]}')
        state = self.state()
        state.update(state='awaiting_review', generation=generation, review_generation=generation,
                     stage_index=0, executed=True, api_calls=spent,
                     stop_reason='authorized_review_branch', source_session=source_id)
        self.save(state)
        self.export_packet(checkpoint)
        atomic_json(self.workspace / 'notes' / 'review-fork.json', provenance)
        source.check_fixed()
        self.check_fixed()
        return self.state()

    def disable_early_stop_through_15(self, *, execute=False):
        """User-authorized plan revision, with prior frozen bytes archived intact."""
        from formal_loop_unrestricted import FormalSession as PreviousSession
        from expert_loop_unrestricted import process_alive
        from experiment_store import utc_now
        prior = PreviousSession(self.id, base=self.base)
        with RunLock(self.control / 'execution'), RunLock(self.control), RunLock(self.run):
            prior.check_fixed()
            state = prior.state()
            if state['state'] != 'interrupted' or state.get('stop_reason') != 'operator_pause':
                raise ValueError('explicitly paused session required')
            if process_alive(state.get('runner_pid')):
                raise ValueError('runner has not stopped')
            ManagedRun(self.run).verify_inputs_and_code()
            old = prior.plan
            new = copy.deepcopy(old)
            for phase in new['phases']:
                if phase['until_generation'] <= 15:
                    phase['early_stop_patience'] = None
            args = new['runner_args']
            if '--early-stop-patience' in args:
                i = args.index('--early-stop-patience')
                del args[i:i+2]
            if '--disable-early-stopping' not in args:
                args.append('--disable-early-stopping')
            validate_formal(new)
            checkpoint, path = latest_checkpoint(self.run)
            reserved = [int(p.name.split('_', 1)[0]) for p in (self.run / 'llm_raw').iterdir()
                        if p.name.split('_', 1)[0].isdigit()]
            preview = dict(execute=execute, generation=checkpoint['iteration'],
                source_checkpoint=str(path), checkpoint_sha256=sha256(path),
                spent_calls=max([checkpoint['api_calls'], *reserved]),
                previous_phases=old['phases'], revised_phases=new['phases'],
                other_parameters_unchanged=True)
            if not execute:
                return preview
            directory = self.control / 'plan_revisions' / 'no-early-stop-through-g015'
            directory.mkdir(parents=True, exist_ok=False)
            files = {'control-plan.json': self.control / 'plan.json',
                     'control-config.json': self.control / 'config.json',
                     'workspace-plan.json': self.workspace / 'plan.json',
                     'AGENTS.md': self.workspace / 'AGENTS.md',
                     'RUNBOOK.md': self.workspace / 'RUNBOOK.md'}
            for name, source in files.items():
                shutil.copy2(source, directory / name)
            cfg = copy.deepcopy(prior.config())
            old_config_digest = sha256(self.control / 'config.json')
            record = dict(schema_version=1, created_at=utc_now(),
                authorization='User explicitly requested pause and removal of patience until after generation 15',
                old_config_sha256=old_config_digest, old_plan_sha256=cfg['plan_sha256'],
                old_formal_wrapper_sha256=cfg['formal_loop_sha256'],
                checkpoint=str(path.relative_to(self.run)), checkpoint_sha256=sha256(path),
                spent_calls=preview['spent_calls'],
                archived_files={name: sha256(directory / name) for name in files},
                previous_phases=old['phases'], revised_phases=new['phases'])
            atomic_json(directory / 'prepared.json', record, exclusive=True)
            atomic_json(self.control / 'plan.json', new)
            atomic_json(self.workspace / 'plan.json', new)
            agent = self.workspace / 'AGENTS.md'
            text = agent.read_text().replace('formal_loop_unrestricted.py', 'formal_loop_plan_revision.py')
            text += ('\n## 用户授权的早停计划修订\n\n'
                     '- g001–g015 禁用 patience 早停；g015 审核后才按原计划启用 patience=2。\n'
                     '- 本修订只改变早停时点；调用预算、模型、训练输入、审核节点和选择策略保持原计划。\n')
            agent.chmod(0o644)
            agent.write_text(text)
            book = self.workspace / 'RUNBOOK.md'
            book.chmod(0o644)
            book.write_text(book.read_text().replace('formal_loop_unrestricted.py', 'formal_loop_plan_revision.py')
                + '\n用户授权修订：g015结束前禁用早停；之后按阶段表使用patience=2。历史计划与校验记录已归档。\n')
            cfg['plan_sha256'] = sha256(self.control / 'plan.json')
            cfg['formal_loop_sha256'] = sha256(Path(__file__))
            for name in ('AGENTS.md', 'RUNBOOK.md', 'plan.json'):
                file = self.workspace / name
                cfg['instructions_sha256'][name] = sha256(file)
                file.chmod(0o444)
            cfg.setdefault('plan_revisions', []).append(dict(
                archive=str(directory.relative_to(self.control)),
                previous_config_sha256=old_config_digest,
                prepared_sha256=sha256(directory / 'prepared.json')))
            atomic_json(self.control / 'config.json', cfg)
            record.update(new_plan_sha256=cfg['plan_sha256'],
                new_config_sha256=sha256(self.control / 'config.json'),
                new_formal_wrapper_sha256=cfg['formal_loop_sha256'])
            self.check_fixed()
            if sha256(path) != record['checkpoint_sha256']:
                raise ValueError('checkpoint changed during plan revision')
            EventLog(self.run).append('authorized_plan_revision', **record)
            atomic_json(directory / 'committed.json', record, exclusive=True)
            atomic_json(self.workspace / 'incidents' / 'no-early-stop-through-g015.json', record)
            return {**preview, 'committed': True, 'revision_archive': str(directory)}

    def phase(self):
        return self.plan['phases'][self.state()['stage_index']]

    def command(self, target):
        return [self.config()['python'], str(Path(__file__)), '--base', str(self.base),
                '--session', self.id, '_run-stage', '--target', str(target)]

    def advance(self, *, execute=False, retry=False):
        if execute and self.plan.get('unresolved_parameters'):
            raise ValueError('formal parameters still unresolved: ' + ', '.join(self.plan['unresolved_parameters']))
        result = super().advance(execute=execute, retry=retry)
        result['phase_configuration'] = self.phase()
        result['unresolved_parameters'] = self.plan.get('unresolved_parameters', [])
        return result

    def validate_feedback(self, feedback, index):
        super().validate_feedback(feedback, index)
        if feedback['decision'] != 'tag':
            return
        # Membership, nonempty unique IDs and scope are checked
        # by Session.validate_feedback. No stage-specific target restriction.

    def submit(self, path):
        # The pilot wrapper has one review only. For multiple reviews the
        # current generation, rather than the previous receipt's generation,
        # identifies the active packet.
        with RunLock(self.control):
            state = self.state()
            if state['state'] == 'awaiting_review':
                state['review_generation'] = state['generation']
                self.save(state)
        return super().submit(path)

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
        from static.src.evolve_v7.run_eoh_v7 import main as native_main, _load_instances_from_dir
        if not (self.run / 'manifest.json').exists():
            # Preserve the native first-launch provenance, input and API checks.
            command = Session.command(self, target)
            code = native_main(command[2:])
            EventLog(self.run).append('formal_plan_attached', plan_sha256=self.config()['plan_sha256'],
                formal_loop_sha256=self.config()['formal_loop_sha256'], phase=phase)
            return code
        from static.src.evolve_v7.eoh.evolution import BoundedChannelEoHEngine, V4EoHConfig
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
            reserved = [int(p.name.split('_', 1)[0]) for p in (self.run / 'llm_raw').iterdir()
                        if p.is_dir() and p.name.split('_', 1)[0].isdigit()]
            spent = max([checkpoint['api_calls'], *reserved])
            if phase['max_api_calls'] < spent:
                raise ValueError('scheduled budget is below already reserved calls; refusing to reset accounting')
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
                    endpoints=endpoints, generator_budget=cfg.max_api_calls,
                    source='frozen formal Expert phase schedule')
                with capture_console(store.attempt / 'console.log'):
                    engine = BoundedChannelEoHEngine(cfg, _load_instances_from_dir(self.run / 'inputs/train'))
                    engine.resume()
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
    fork = commands.add_parser('fork-review')
    fork.add_argument('--source-session', required=True)
    fork.add_argument('--generation', type=int, required=True)
    fork.add_argument('--plan', type=Path, required=True)
    amend = commands.add_parser('disable-early-stop-through-15')
    amend.add_argument('--execute', action='store_true')
    commands.add_parser('status')
    commands.add_parser('logs')
    advance = commands.add_parser('advance')
    advance.add_argument('--execute', action='store_true')
    advance.add_argument('--retry', action='store_true')
    submit = commands.add_parser('submit')
    submit.add_argument('--feedback', type=Path, required=True)
    pause = commands.add_parser('pause')
    pause.add_argument('--reason', required=True)
    run = commands.add_parser('_run-stage', help=argparse.SUPPRESS)
    run.add_argument('--target', type=int, required=True)
    args = parser.parse_args(argv)
    session = FormalSession(args.session, base=args.base)
    if args.command == 'init':
        result = session.init(args.plan)
    elif args.command == 'fork-review':
        result = session.fork_review(args.source_session, args.generation, args.plan)
    elif args.command == 'disable-early-stop-through-15':
        result = session.disable_early_stop_through_15(execute=args.execute)
    elif args.command == 'status':
        result = session.status()
    elif args.command == 'logs':
        result = session.logs()
    elif args.command == 'advance':
        result = session.advance(execute=args.execute, retry=args.retry)
    elif args.command == 'submit':
        result = session.submit(args.feedback)
    elif args.command == 'pause':
        result = session.pause(args.reason)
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
