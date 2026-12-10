"""Import a legacy Human run at a completed, PRE-intervention boundary.

A reconstruction, not an authenticated original checkpoint. Never load legacy
pickle caches or later decisions. All subsequent state uses the managed ledger.
"""
from __future__ import annotations

import copy
from dataclasses import fields
import json
from pathlib import Path
import random
import re
import shutil

import numpy as np

from expert_loop_unrestricted import (ROOT, atomic_json, read_json, sha256,
    tree_hashes, copy_text, validate_plan)
from experiment_store import ManagedRun, snapshot_panel, seal_artifacts, verify_run
from compare_test_populations import load_populations, pair_codes


HUMAN_INTRODUCED = {
    'human_alg2_shadow_cap_decode_scale': 5,
    'human_guided_268_rate_horizon_decode': 11,
    'human_simplify_runtime': 15,
    'human_worst_cost_box_fee': 18,
}


def boundary_log(source, generation):
    """End at the checker completion and same-attempt post-checker entries."""
    lines = (source / 'evolve.log').read_text().splitlines(keepends=True)
    index = next((i for i, line in enumerate(lines)
                  if re.search(rf'consistency check gen {generation}:', line)), None)
    if index is None:
        raise ValueError(f'no completed checker boundary for generation {generation}')
    # Do not include a later resume (which can already carry the human review).
    end = index + 1
    while end < len(lines) and 'Resumed from checkpoint' not in lines[end] and '=== v7 generation' not in lines[end]:
        # Historical logs have a timestamp-only line immediately before headers.
        if re.match(r'^\[[^]]+\]\s*$', lines[end]):
            break
        end += 1
    cutoff = re.match(r'^\[([^]]+)\]', lines[index]).group(1).replace(' ', 'T')
    return ''.join(lines[:end]), cutoff


def tags_at(tags, generation, cutoff, *, human):
    """Undo future deactivations/refreshes; omit human decisions at this node."""
    result = []
    for original in tags:
        tag = copy.deepcopy(original)
        if human:
            if tag['id'] not in HUMAN_INTRODUCED:
                raise ValueError(f'unknown historical human tag: {tag["id"]}')
            if HUMAN_INTRODUCED[tag['id']] >= generation:
                continue
        history = [h for h in tag.get('history', []) if h.get('at', '') <= cutoff]
        if not human:
            created = [h for h in history if h.get('event') == 'created']
            if not created:
                continue  # no evidence that this checker issue existed yet
            issues = [h['issues'] for h in history if h.get('issues')]
            if issues:
                tag['instruction'] = '\n'.join('- ' + x for x in issues[-1])
        tag['history'] = history
        if tag.get('deactivated_at') and tag['deactivated_at'] > cutoff:
            tag.update(status='open', deactivated_at=None, deactivated_by=None, deactivation_reason=None)
        result.append(tag)
    return result


def rules_at(prompt):
    start = prompt.index('# V7 Hard Rule List')
    markers = ('\nHUMAN-ON-THE-LOOP SUGGESTIONS', '\nCONSISTENCY-FIX REQUESTS',
               '\nPRESOLVE CONTRACT', '\nDISPATCH CONTRACT')
    ends = [prompt.index(marker, start) for marker in markers if marker in prompt[start:]]
    if not ends:
        raise ValueError('cannot isolate historical rules from generation prompt')
    return prompt[start:min(ends)].strip() + '\n'


def historical_data(source, generation):
    source = Path(source).resolve()
    if generation not in (5, 11, 15):
        raise ValueError('supported human branch nodes are 5, 11, 15')
    snapshots = load_populations(source, generation)
    if set(snapshots) != set(range(generation + 1)):
        raise ValueError('incomplete historical populations')
    summary = read_json(source / 'summary.json')
    log, cutoff = boundary_log(source, generation)
    calls = [(read_json(p), p) for p in (source / 'llm_raw').glob('*/meta.json')]
    calls = sorted(((r, p) for r, p in calls if r['iteration'] <= generation), key=lambda v: v[0]['call_id'])
    current = [(r, p) for r, p in calls if r['iteration'] == generation]
    if not current:
        raise ValueError('missing generation raw prompts')
    rules = rules_at((current[0][1].parent / 'prompt.txt').read_text())
    if any(rules_at((p.parent / 'prompt.txt').read_text()) != rules for _, p in current):
        raise ValueError('rules changed inside source boundary generation')
    individuals = {}
    for path in sorted((source / 'individuals').glob('*/result.json')):
        raw = read_json(path)
        if raw['generation'] > generation:
            continue
        codes = pair_codes(raw)
        for stage, code in codes.items():
            if not code or (path.parent / f'{stage}.py').read_text() != code:
                raise ValueError(f'code source mismatch: {path.parent}/{stage}')
        item = {key: copy.deepcopy(raw.get(key, default)) for key, default in (
            ('id', None), ('origin', 'historical'), ('generation', 0), ('parent_ids', []),
            ('dispatch_attempt', 0), ('result', None))}
        item.update({stage + '_code': code for stage, code in codes.items()})
        # Separate tag files may be newer than result.json. Rewind them to the
        # boundary instead of accidentally importing a later human decision.
        for label in ('human_tags', 'consistency_tags'):
            tagfile = path.parent / f'{label}.json'
            tags = read_json(tagfile)['tags'] if tagfile.exists() else raw.get(label, [])
            item[label] = tags_at(tags, generation, cutoff, human=label == 'human_tags')
        item['review_metadata'] = {'historical_import': True, 'source_id': item['id']}
        individuals[item['id']] = item
    return dict(source=source, summary=summary, snapshots=snapshots, cutoff=cutoff,
                calls=calls, rules=rules, log=log, individuals=individuals)


def import_human(session, source, generation, template):
    from decision_engine import BoundedChannelEoHEngine, V4EoHConfig, _result_from_dict
    from static.src.evolve_v7.types import PairIndividual
    from static.src.config import CONFIG
    from formal_loop_decision import public_endpoint
    data = historical_data(source, generation)  # validate everything before init
    source = data['source']
    plan = read_json(template)
    options, training = validate_plan(plan)
    if generation not in plan['review_generations']:
        raise ValueError('source must be a planned expert review point')
    if plan.get('branch_generation') != generation:
        raise ValueError('plan branch_generation mismatch')
    session.init(template)
    store = ManagedRun(session.run)
    store.initialize(vars(options), kind='human_path_expert_branch', metadata={
        'source_generation': generation, 'reconstruction': True, 'session': session.id})
    from formal_loop_decision import HERE
    for name in [*session.config()['decision_sources'], 'expert_loop_unrestricted.py']:
        target = session.run / 'provenance/expert_sources' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(HERE / name, target)
    for name in ('expert_prompt.md', 'EXPERT_GUIDE.md'):
        shutil.copyfile(session.workspace / name, session.run / 'provenance/expert_sources' / name)
    (session.run / 'rules.md').write_text(data['rules'])
    panels = {'train': snapshot_panel(session.control / 'training', session.run / 'inputs/train')}
    inputs = dict(panels=panels, eval_seeds=options.eval_seeds,
        initial_rules_sha256=sha256(session.run / 'rules.md'),
        endpoints={'main': public_endpoint(CONFIG.deepseek.url), 'checker': public_endpoint(CONFIG.api.url)},
        train_source=str(training), validation_source=None,
        code_sha256=read_json(session.run / 'manifest.json')['code_sha256'])
    atomic_json(session.run / 'inputs.json', inputs)
    store.events.append('inputs_snapshotted', sha256=sha256(session.run / 'inputs.json'), panels=panels)

    known = {f.name for f in fields(V4EoHConfig)}
    values = {key: value for key, value in vars(options).items() if key in known}
    phase = plan['phases'][plan['stage_ends'].index(generation)]
    values.update(max_iters=generation, max_api_calls=phase['max_api_calls'],
        checkpoint_dir=session.run, rules_path=session.run / 'rules.md',
        select_objectives=('cost',), early_stop_patience=None,
        dlp_regret_enabled=options.dlp, consistency_checker_enabled=True,
        checker_repair_enabled=options.checker_repair, verbose=False)
    engine = BoundedChannelEoHEngine(V4EoHConfig(**values), [])
    engine.iteration = generation
    engine.api_calls = max(r['call_id'] for r, _ in data['calls'])
    engine.budget_api_calls = engine.api_calls  # inherited historical calls charged
    engine.ids._next = max(data['individuals'])
    # Native caches/random snapshots were not archived. Start independent RNGs.
    random.seed(options.evolution_seed)
    np.random.seed(options.evolution_seed % (2**32))
    history = session.run / 'historical'
    for g, snapshot in data['snapshots'].items():
        # Historical population snapshots expose their own pre-review tags only.
        _, cutoff = boundary_log(source, g)
        members = []
        for raw in snapshot['population']:
            member = copy.deepcopy(data['individuals'][raw['id']])
            member['human_tags'] = tags_at(member['human_tags'], g, cutoff, human=True)
            member['consistency_tags'] = tags_at(member['consistency_tags'], g, cutoff, human=False)
            members.append(member)
        atomic_json(history / 'populations' / f'g{g:05d}.json', dict(generation=g, population=members))
    for identifier, item in data['individuals'].items():
        directory = session.run / 'individuals' / f'{identifier:05d}'
        atomic_json(directory / 'result.json', item)
        for stage in ('presolve', 'dispatch'):
            (directory / f'{stage}.py').write_text(item[stage + '_code'])
    for raw in data['snapshots'][generation]['population']:
        item = data['individuals'][raw['id']]
        engine.population.append(PairIndividual(id=item['id'], origin=item['origin'],
            generation=item['generation'], parent_ids=tuple(item['parent_ids']),
            dispatch_attempt=item['dispatch_attempt'], presolve_code=item['presolve_code'],
            dispatch_code=item['dispatch_code'], result=_result_from_dict(item['result']),
            human_tags=item['human_tags'], consistency_tags=item['consistency_tags'],
            review_metadata=item['review_metadata']))
    engine.generation_stats = [s for s in data['summary']['generation_stats'] if s['iteration'] <= generation]
    engine.presolve_history = [s for s in data['summary']['presolve_history'] if s['generation'] <= generation]
    engine.validation_history = [s for s in data['summary'].get('validation_history', []) if s.get('iteration', s.get('generation', 99999)) <= generation]
    for g in range(generation + 1):
        entry = read_json(source / 'consistency' / f'gen_{g:03d}.json')
        engine.consistency_history.append(entry)
        atomic_json(session.run / 'consistency' / f'gen_{g:03d}.json', entry)
    for record, path in data['calls']:
        dest = session.run / 'llm_raw' / path.parent.name
        for file in path.parent.iterdir():
            if file.is_file() and file.suffix in ('.txt', '.json', '.jsonl'):
                copy_text(file, dest / file.name)
        engine.llm_log.append(record)
    (session.run / 'evolve.log').write_text(data['log'])
    engine._prime_early_stop()
    engine._checkpoint_phase = 'generation_complete'
    for individual in engine.population:
        engine._save_individual(individual)
    engine._save_checkpoint()
    notes = ('# Human 分支重建说明\n\n'
        f'从 human 完成 g{generation:03d} 后、该节点人工介入前分叉。历史截止 {data["cutoff"]}。\n\n'
        '- 历史包没有原生 checkpoint、随机数状态、完整逐实例轨迹或可认证的缓存快照。这里根据 consistency 的逐代成员、源码和训练指标重建，不声称逐位恢复原历史运行。\n'
        '- 当前成员与原逐代规模、成本极值交叉核验，源码与 result 内嵌源码逐字核验。只继承此前标签；本节点及未来人工标签不导入，未来关闭记录被回退。\n'
        '- rules 从当前代真实生成 prompt 提取并冻结，不导入未来规则。后续仅通过专家标签干预，自动阶段的选择策略按 plan 切换。\n'
        '- 初始化/此前代数不会重跑。沿用历史真实调用编号；budget_api_calls 起始等于历史累计调用，之后专家额外调用另记。随机状态用冻结 evolution_seed 新建，缓存不导入。\n'
        '- 训练集来自当前 basic_20 冻结副本；历史包没有原输入快照，不能证明与历史字节一致。保留既有训练指标，不在初始化时重评或调用 API。\n')
    (history / 'IMPORT_NOTES.md').write_text(notes)
    provenance = dict(source_run=str(source), generation=generation, cutoff=data['cutoff'],
        source_summary_sha256=sha256(source / 'summary.json'),
        source_membership={str(g): {'sha256': s['sha256'], 'ids': [i['id'] for i in s['population']]}
                           for g, s in data['snapshots'].items()},
        inherited_api_calls=engine.api_calls, reconstructed_checkpoint=True,
        original_random_state_available=False, historical_input_snapshot_available=False,
        source_code_sha256={str(path.relative_to(source)): sha256(path)
            for i in data['individuals'] for path in (source / 'individuals' / f'{i:05d}').glob('*.py')})
    atomic_json(session.run / 'review_fork.json', provenance)
    store.events.append('historical_branch_reconstructed', **provenance)
    atomic_json(session.run / 'status.json', {'state': 'ready', 'reason': 'pre-review historical branch'})
    seal_artifacts(session.run)
    report = verify_run(session.run, check_current_code=True)
    if not report['ok']:
        raise ValueError(report['errors'])
    state = session.state()
    state.update(state='awaiting_review', generation=generation, review_generation=generation,
        stage_index=plan['stage_ends'].index(generation), executed=False,
        api_calls=engine.api_calls, budget_api_calls=engine.budget_api_calls,
        stop_reason='human_path_pre_review_branch', prompt_version='v3-cost-decisions')
    session.save(state)
    session.export_packet(read_json(session.run / 'summary.json'))
    atomic_json(session.workspace / 'notes/import-provenance.json', provenance)
    session.check_fixed()
    return state
