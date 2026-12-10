"""Offline tests for extra scoped mutation, accounting/recovery and human forks."""
import copy
from dataclasses import asdict
from pathlib import Path
import sys
import threading
import time
from unittest.mock import patch

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import expert_loop_unrestricted as storage
import decision_engine as module
from decision_engine import BoundedChannelEoHEngine as Engine, V4EoHConfig
from formal_loop_decision import FormalSession
from human_branch_import import historical_data, tags_at
from static.src.evolve_v7.types import PairIndividual, PairEvalResult
from static.src.evolve_v7.baselines import SIMPLE_PRESOLVE, SCORE_DISPATCH
from static.src.utils.llm_client import LLMResponse
from experiment_store import verify_events, seal_artifacts


def tag(scope='both', id='cost-fix'):
    return dict(id=id, scope=scope, status='open', instruction='Replace this cost expression.', rationale='cost evidence')


def individual(i, scope=None):
    return PairIndividual(id=i, presolve_code=SIMPLE_PRESOLVE, dispatch_code=SCORE_DISPATCH,
        result=PairEvalResult(presolve_code=SIMPLE_PRESOLVE, dispatch_code=SCORE_DISPATCH,
            name='fixture', cost_real=10+i, n_arrivals=1, n_split_orders=0,
            n_fictitious_units=0, avg_boxes_per_order=1), human_tags=[tag(scope)] if scope else [])


def test_every_tagged_parent_extra_scoped_and_ordinary_intact(tmp_path):
    engine = Engine(V4EoHConfig(checkpoint_dir=tmp_path, max_api_calls=100, presolve_offspring=4,
        dispatch_offspring=4, dispatch_adapt_batch_size=4, llm_concurrency=12, verbose=False), [])
    population = [individual(i, 'both' if i < 6 else 'dispatch') for i in range(1, 13)]
    seen = []
    lock = threading.Lock()
    def p_mut(parent):
        with lock:
            seen.append(('p', parent.id, module._DIRECTED.get()))
        return 'new P'
    def d_mut(code, parent, **kw):
        with lock:
            seen.append(('d', parent.id, module._DIRECTED.get()))
        return 'new D'
    def adapt(code, parent, origin, **kw):
        with lock:
            seen.append(('adapt', parent.id, module._DIRECTED.get()))
        # Nested executor must inherit the exemption as well.
        assert all(engine._run_parallel([(module._DIRECTED.get, ())]*4, 4)) == module._DIRECTED.get()
    with patch.object(engine, '_mutate_presolve', p_mut), patch.object(engine, '_mutate_dispatch', d_mut), \
         patch.object(engine, '_adapt_dispatch_for_presolve', adapt), patch.object(engine, '_evaluate_specs', return_value=[]):
        engine._generate_generation_offspring(population)
    assert {i for kind, i, free in seen if kind == 'p' and free} == set(range(1, 6))
    assert {i for kind, i, free in seen if kind == 'd' and free} == set(range(1, 13))
    assert sum(kind == 'p' and not free for kind, _, free in seen) == 4
    assert sum(kind == 'd' and not free for kind, _, free in seen) == 4
    assert sum(kind == 'adapt' and free for kind, _, free in seen) == 5


def test_call_accounting_concurrency_failure_and_resume(tmp_path):
    cfg = V4EoHConfig(checkpoint_dir=tmp_path, max_api_calls=2, llm_concurrency=12, verbose=False)
    engine = Engine(cfg, [])
    active = peak = 0
    lock = threading.Lock()
    def response(prompt, **kwargs):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(.03)
        with lock:
            active -= 1
        if prompt == 'failed':
            raise RuntimeError('temporary request failure')
        return LLMResponse(content='code', reasoning_content='', finish_reason='stop', usage={}, raw={})
    engine._checkpoint_phase = 'generation_complete'
    engine._save_checkpoint()
    with patch.object(module, 'get_response', response):
        engine._llm('ordinary', phase='ordinary')
        engine._run_parallel([(lambda: engine._directed_call(engine._try_llm, 'free', phase='tagged'), ())]*25, 25)
        engine._directed_call(engine._try_llm, 'failed', phase='tagged_failed')
        engine._llm('ordinary', phase='ordinary')
        assert engine._try_llm('blocked', phase='ordinary') is None
    assert engine.api_calls == 28 and engine.budget_api_calls == 2
    assert 2 <= peak <= 12
    # Crash before saving: replay reservations, not just the old checkpoint.
    resumed = Engine(cfg, [])
    resumed.resume()
    assert (resumed.api_calls, resumed.budget_api_calls) == (28, 2)
    records = [storage.read_json(p) for p in tmp_path.glob('llm_raw/*/reservation.json')]
    assert sum(r['budget_charged'] for r in records) == 2
    assert sum(not r['budget_charged'] for r in records) == 26


def test_scope_in_prompt_and_checker_only_closure(tmp_path):
    engine = Engine(V4EoHConfig(checkpoint_dir=tmp_path, checker_model='gpt-6.1-sol', verbose=False), [])
    parent = individual(1)
    parent.human_tags = [tag('dispatch', 'D-only'), tag('presolve', 'P-only')]
    prompts = []
    with patch.object(engine, '_try_llm', side_effect=lambda prompt, **kw: prompts.append(prompt)):
        engine._mutate_presolve(parent)
        engine._mutate_dispatch(parent.presolve_code, parent)
    assert 'P-only' in prompts[0] and 'D-only' not in prompts[0]
    assert 'D-only' in prompts[1] and 'P-only' not in prompts[1]
    engine.population = [parent]
    engine._apply_checker_tag_deactivations([dict(individual_id=1, parse_ok=False,
        human_tag_verdicts=[dict(tag_id='D-only', deactivate=True)])])
    assert parent.human_tags[0]['status'] == 'open'
    engine._apply_checker_tag_deactivations([dict(individual_id=1, parse_ok=True,
        human_tag_verdicts=[dict(tag_id='D-only', deactivate=True, reason='resolved')])])
    assert parent.human_tags[0]['status'] == 'deactivated'
    assert parent.human_tags[1]['status'] == 'open'


@pytest.fixture
def fixture_source(tmp_path):
    from static.src.scenarios.jasin_sinha import make_instance
    from static.src.evolve_v7.evaluator import evaluate_pair
    training = tmp_path / 'training'
    tiny = make_instance(n_regions=2, n_facilities=2, n_items=3, n_order_types=3,
        max_order_size=2, T=20, theta=1, seed=88001)
    tiny.save(training, name='tiny')
    result = evaluate_pair(SIMPLE_PRESOLVE, SCORE_DISPATCH, [tiny], seeds=[111], usage_gate=False)
    source = tmp_path / 'legacy'
    code_p = '# fixture purpose\n' + SIMPLE_PRESOLVE
    result.presolve_code = code_p
    raw = dict(id=1, generation=0, origin='historical_fixture', parent_ids=[], dispatch_attempt=0,
        presolve_code=code_p, dispatch_code=SCORE_DISPATCH, result=asdict(result), human_tags=[], consistency_tags=[])
    directory = source / 'individuals/00001'
    storage.atomic_json(directory / 'result.json', raw)
    (directory / 'presolve.py').write_text(code_p)
    (directory / 'dispatch.py').write_text(SCORE_DISPATCH)
    stats, logs = [], []
    for g in range(6):
        stats.append(dict(iteration=g, population_size=1, cost_min=result.cost_real, cost_max=result.cost_real))
        storage.atomic_json(source / 'consistency' / f'gen_{g:03d}.json', dict(iteration=g,
            checker_model='historical', records=[dict(individual_id=1, parse_ok=True,
            presolve_consistent=True, dispatch_consistent=True)]))
        call = source / 'llm_raw' / f'{g+1:04d}_fixture'
        storage.atomic_json(call / 'meta.json', dict(iteration=g, call_id=g+1))
        (call / 'prompt.txt').write_text('# V7 Hard Rule List\nNo future information.\n\nPRESOLVE CONTRACT\nfixture')
        logs += [f'[2026-08-24 10:0{g}:00] === v7 generation {g}/5 ===\n',
                 f'[2026-08-24 10:0{g}:10] consistency check gen {g}: fixture\n']
    (source / 'evolve.log').write_text(''.join(logs))
    storage.atomic_json(source / 'summary.json', dict(generation_stats=stats, presolve_history=[]))
    plan = storage.read_json(HERE / 'templates/formal_human_decision.json')
    plan.update(stage_ends=[5,6,7], review_generations=[5,6], branch_generation=5,
                review_target_policies={'5':'any','6':'any'})
    plan['phases'] = plan['phases'][:3]
    for g, phase in zip(plan['stage_ends'], plan['phases']):
        phase.update(until_generation=g, max_api_calls=100, early_stop_patience=None)
    args = plan['runner_args']
    for flag, value in {'--train-instances-dir':str(training), '--max-api-calls':'100',
        '--pop-size':'3', '--min-presolve-methods':'0', '--presolve-offspring':'1',
        '--dispatch-offspring':'1', '--dispatch-adapt-batch-size':'1'}.items():
        args[args.index(flag)+1] = value
    args.remove('--dlp')
    args.remove('--usage-gate')
    template = tmp_path / 'plan.json'
    storage.atomic_json(template, plan)
    return source, template


def test_import_submit_advance_next_packet_revision_and_finish(tmp_path, fixture_source):
    import offline_rehearsal as rehearsal
    from static.src.evolve_v7.eoh import evolution as native
    from static.src.config import CONFIG
    source, template = fixture_source
    session = FormalSession('fixture', base=tmp_path / 'sessions_root')
    with rehearsal.offline_models(), patch.object(CONFIG.api, 'url', 'https://generic.offline.invalid/v1'), patch.object(CONFIG.api, 'api_key', 'OFFLINE'):
        session.import_human(source, 5, template)
        assert session.status()['state'] == 'awaiting_review'
        assert session.advance()['target_generation'] == 6
        with pytest.raises(ValueError, match='submit'):
            session.advance(execute=True)
        assert 'g005:' in (session.workspace / 'rounds/g00005/packet/DECISION_BRIEF.md').read_text()
        for g in (5,6):
            path = session.workspace / f'rounds/g{g:05d}/feedback.json'
            feedback = storage.read_json(path)
            packet = path.parent / 'packet'
            ids = storage.read_json(packet / 'index.json')['candidate_ids']
            feedback.update(decision='tag', rationale='offline decision', tags=[dict(id=f'cost-{g}',
                candidate_ids=ids, scope='dispatch', title='Cost', instruction='dispatch(): improve total order cost.', rationale='fixture')])
            storage.atomic_json(path, feedback)
            bad = copy.deepcopy(feedback)
            bad['tag_actions'] = [dict(action='withdraw', tag_id='cost-5', candidate_ids=ids[:1], rationale='test')]
            with pytest.raises(ValueError, match='only revise'):
                session.validate_feedback(bad, storage.read_json(packet / 'index.json'))
            if g == 6:
                feedback['tag_actions'] = [dict(action='revise', tag_id='cost-5', candidate_ids=ids,
                    instruction='Change the previous cost mechanism.', rationale='new evidence')]
                storage.atomic_json(path, feedback)
            receipt = session.submit(path)
            assert receipt['committed'] and session.submit(path) == receipt
            target = session.advance()['target_generation']
            state = session.state()
            state.update(state='running', offline=True, attempt=f'offline-{g}')
            session.save(state)
            with patch.object(module, 'get_response', native.get_response), \
                 patch.object(module, 'check_population', native.check_population), \
                 patch.object(module._PresolveLearnability, 'is_learnable', return_value=True):
                assert session.run_stage(target) == 0
            session.finish_stage(0)
        assert session.state()['state'] == 'finished'
        checkpoint, _ = storage.latest_checkpoint(session.run)
        assert checkpoint['api_calls'] > checkpoint['budget_api_calls']
        assert 'EXPERT_GUIDE.md' in (session.workspace / 'AGENTS.md').read_text()
        events = verify_events(session.run)
        assert len([e for e in events if e['type']=='expert_mutation_schedule']) == 2


@pytest.mark.parametrize('g,size,calls', [(5,10,155),(11,12,404),(15,10,614)])
def test_actual_human_boundary_has_no_future_tags(g, size, calls):
    from compare_test_populations import HUMAN
    from human_branch_import import HUMAN_INTRODUCED
    data = historical_data(HUMAN, g)
    assert len(data['snapshots'][g]['population']) == size
    assert max(r['call_id'] for r, _ in data['calls']) == calls
    for individual in data['individuals'].values():
        assert individual['generation'] <= g
        for tag_ in individual['human_tags']:
            assert HUMAN_INTRODUCED[tag_['id']] < g
            assert all(h.get('at','') <= data['cutoff'] for h in tag_['history'])
    if g == 15:
        tags = data['individuals'][435]['human_tags']
        assert next(t for t in tags if t['id']=='human_guided_268_rate_horizon_decode')['status'] == 'open'
