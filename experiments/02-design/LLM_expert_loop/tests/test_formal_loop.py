"""Five staged runs and four expert reviews, using local model fixtures only."""
import copy
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import expert_loop as loop
import offline_rehearsal as rehearsal
from formal_loop import FormalSession, validate_formal


@pytest.fixture
def formal(tmp_path):
    from static.src.scenarios.jasin_sinha import make_instance
    training = tmp_path / 'tiny-panel'
    tiny = make_instance(n_regions=2, n_facilities=2, n_items=3, n_order_types=3,
                         max_order_size=2, T=20, theta=1, seed=88001)
    tiny.save(training, name='tiny')
    plan = loop.read_json(HERE / 'templates/formal.json')
    plan['stage_ends'] = [1, 2, 3, 4, 5]
    plan['review_generations'] = [1, 2, 3, 4]
    plan['review_target_policies'] = {'1': 'best', '2': 'related', '3': 'all', '4': 'all_plus_related'}
    for phase, target, budget in zip(plan['phases'], plan['stage_ends'], [30, 60, 100, 90, 110]):
        phase['until_generation'] = target
        phase['max_api_calls'] = budget
    plan['expert_feedback_policy'] = 'independent'
    plan['unresolved_parameters'] = []
    args = loop.read_json(HERE / 'templates/pilot.json')['runner_args']
    args[args.index('--train-instances-dir') + 1] = str(training)
    args[args.index('--min-presolve-methods') + 1] = '0'
    args[args.index('--max-api-calls') + 1] = '30'
    args[args.index('--evaluation-timeout-seconds') + 1] = '30'
    args.remove('--disable-early-stopping')
    args.extend(['--early-stop-patience', '3', '--early-stop-min-iters', '3'])
    plan['runner_args'] = args
    path = tmp_path / 'formal-plan.json'
    loop.atomic_json(path, plan)
    session = FormalSession('formal-offline', base=tmp_path)
    session.init(path)
    state = session.state()
    state['offline'] = True
    session.save(state)
    return session


def run_one(session):
    from static.src.config import CONFIG
    target = session.advance()['target_generation']
    state = session.state()
    state.update(state='running', attempt=f'offline-{target}')
    session.save(state)
    with rehearsal.offline_models(), patch.object(CONFIG.api, 'url', 'https://generic.offline.invalid/v1'), patch.object(CONFIG.api, 'api_key', 'OFFLINE-KEY'):
        code = session.run_stage(target)
    session.finish_stage(code)
    return loop.latest_checkpoint(session.run)[0]


def feedback(session, decision='tag'):
    generation = session.state()['generation']
    folder = session.workspace / 'rounds' / f'g{generation:05d}'
    path = folder / 'feedback.json'
    payload = loop.read_json(path)
    population = loop.read_json(folder / 'packet/population.json')
    policy = session.plan['review_target_policies'][str(generation)]
    ids = [min(population, key=lambda i: (i['result']['cost_real'], i['id']))['id']] if policy == 'best' else [i['id'] for i in population]
    payload.update(decision=decision, rationale='Offline fixture review', tags=[])
    if decision == 'tag':
        payload['tags'] = [dict(id=f'fixture-{generation}', candidate_ids=ids, scope='both',
            title='Fixture guidance', instruction='Keep the artifact contract explicit.', rationale='Fixture evidence.')]
    loop.atomic_json(path, payload)
    return path


def test_four_reviews_and_scheduled_changes_restore_the_same_run(formal):
    populations = []
    api_calls = []
    for index, target in enumerate([1, 2, 3, 4, 5]):
        checkpoint = run_one(formal)
        populations.append([i['id'] for i in checkpoint['population']])
        api_calls.append(checkpoint['api_calls'])
        cfg = checkpoint['config']
        assert cfg['max_api_calls'] == [30, 60, 100, 90, 110][index]
        assert cfg['early_stop_patience'] == [3, 3, None, 2, 2][index]
        assert cfg['model'] == 'deepseek-v4-pro'
        assert cfg['checker_model'] == ('deepseek-v4-pro' if index == 0 else 'gpt-5.5')
        assert cfg['select_objectives'] == (['cost'] if index < 3 else ['cost', 'dispatch_time', 'presolve_time'])
        if target < 5:
            path = feedback(formal)
            receipt = formal.submit(path)
            assert formal.submit(path) == receipt
        else:
            assert formal.state()['state'] == 'finished'
    events = loop.verify_events(formal.run)
    assert len([e for e in events if e['type'] == 'human_review']) == 4
    assert len([e for e in events if e['type'] == 'scheduled_phase_applied']) == 4
    assert api_calls == sorted(set(api_calls))
    assert loop.verify_run(formal.run)['ok']


def test_target_policy_rejects_nonbest_at_first_review(formal):
    checkpoint = run_one(formal)
    path = feedback(formal)
    payload = loop.read_json(path)
    best = payload['tags'][0]['candidate_ids'][0]
    other = next(i['id'] for i in checkpoint['population'] if i['id'] != best)
    payload['tags'][0]['candidate_ids'] = [other]
    loop.atomic_json(path, payload)
    with pytest.raises(ValueError, match='lowest-cost'):
        formal.submit(path)


def test_unresolved_formal_parameters_block_paid_launch(formal, monkeypatch):
    plan = formal.plan
    plan['unresolved_parameters'] = ['select_tol']
    monkeypatch.setattr(type(formal), 'plan', property(lambda self: plan))
    with pytest.raises(ValueError, match='unresolved'):
        formal.advance(execute=True)


def test_generic_pilot_entrypoint_cannot_skip_formal_phase_schedule(formal):
    generic = loop.Session(formal.id, base=formal.base)
    with pytest.raises(ValueError, match='formal_loop.py'):
        generic.advance(execute=True)


def test_scheduled_budget_cannot_drop_below_spent_calls(formal, monkeypatch):
    run_one(formal)
    formal.submit(feedback(formal))
    plan = formal.plan
    plan['phases'][1]['max_api_calls'] = 1
    monkeypatch.setattr(type(formal), 'plan', property(lambda self: plan))
    state = formal.state()
    state.update(state='running', attempt='offline-invalid-budget')
    formal.save(state)
    with pytest.raises(ValueError, match='below already reserved'):
        formal.run_stage(2)


def test_schedule_validation_rejects_silent_objective_noop():
    plan = loop.read_json(HERE / 'templates/formal.json')
    plan['phases'][3]['select_tol'] = 0
    with pytest.raises(ValueError, match='positive select_tol'):
        validate_formal(plan)
