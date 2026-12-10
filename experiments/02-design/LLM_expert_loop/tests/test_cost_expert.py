"""Cost-focused review, revisable labels, fair priority and authenticated forks."""
import copy
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import expert_loop_unrestricted as store
import offline_rehearsal as rehearsal
from formal_loop_unrestricted import FormalSession as OriginalSession
from formal_loop_cost import FormalSession as CostSession
from cost_priority_engine import CostPriorityEngine


@pytest.fixture
def plans(tmp_path):
    from static.src.scenarios.jasin_sinha import make_instance
    training = tmp_path / 'training'
    tiny = make_instance(n_regions=2, n_facilities=2, n_items=3, n_order_types=3,
                         max_order_size=2, T=20, theta=1, seed=88001)
    tiny.save(training, name='tiny')
    new = store.read_json(HERE / 'templates/formal_cost.json')
    new['stage_ends'] = [1, 2, 3]
    new['review_generations'] = [1, 2]
    new['review_target_policies'] = {'1': 'any', '2': 'any'}
    new['phases'] = new['phases'][:3]
    for index, phase in enumerate(new['phases']):
        phase.update(until_generation=index+1, max_api_calls=30, early_stop_patience=None)
    args = store.read_json(HERE / 'templates/pilot.json')['runner_args']
    args[args.index('--train-instances-dir')+1] = str(training)
    args[args.index('--min-presolve-methods')+1] = '0'
    args[args.index('--max-api-calls')+1] = '30'
    new['runner_args'] = args
    old = copy.deepcopy(new)
    old.pop('expert_protocol')
    old['name'] = 'original fixture'
    old_file, new_file = tmp_path / 'old.json', tmp_path / 'new.json'
    store.atomic_json(old_file, old)
    store.atomic_json(new_file, new)
    return old_file, new_file, tiny


def run_one(session, *, prior_fork=False):
    from static.src.config import CONFIG
    from experiment_store import seal_artifacts
    target = session.advance()['target_generation']
    state = session.state()
    state.update(state='running', attempt=f'offline-{target}', offline=True)
    session.save(state)
    with rehearsal.offline_models(), patch.object(CONFIG.api, 'url', 'https://generic.offline.invalid/v1'), patch.object(CONFIG.api, 'api_key', 'OFFLINE-KEY'):
        assert session.run_stage(target) == 0
    if prior_fork:
        store.atomic_json(session.run / 'review_fork.json', {'fixture_ancestry': True})
        seal_artifacts(session.run)
    session.finish_stage(0)


def feedback(session):
    generation = session.state()['generation']
    folder = session.workspace / 'rounds' / f'g{generation:05d}'
    path = folder / 'feedback.json'
    payload = store.read_json(path)
    ids = store.read_json(folder / 'packet/index.json')['candidate_ids']
    payload.update(decision='tag', rationale='Offline cost hypothesis', tags=[dict(id='cost-hypothesis',
        candidate_ids=ids, scope='presolve', title='Cost mechanism',
        instruction='Preserve exact order costs and inspect inventory opportunity values.', rationale='Fixture evidence')])
    store.atomic_json(path, payload)
    return path, ids


def test_generated_protocol_and_audited_local_analysis(tmp_path, plans, monkeypatch):
    _, plan, _ = plans
    session = CostSession('analysis-offline', base=tmp_path)
    session.init(plan)
    instructions = (session.workspace / 'AGENTS.md').read_text()
    assert '不执行候选、不额外调用模型或跑评估' not in instructions
    for phrase in ('公开论文', '完整阅读', '最小 diff', '标签数量和文本长度均不限'):
        assert phrase in instructions
    run_one(session)
    folder = session.workspace / 'rounds/g00001'
    assert 'No extra evaluation is permitted' not in (folder / 'packet/task/EVALUATION.md').read_text()
    analysis = folder / 'analysis_tmp'
    assert all((analysis / name).is_dir() for name in ('scripts', 'cases', 'copies', 'results'))
    before = store.tree_hashes(session.run)
    script = analysis / 'scripts/probe.py'
    script.write_text('import os, socket\n'
        'assert "DEEPSEEK_API_KEY" not in os.environ\n'
        'try:\n    socket.create_connection(("example.com",443))\n'
        'except PermissionError:\n    print("network blocked")\n'
        'else:\n    raise AssertionError("network allowed")\n'
        'print("local numerical check:", 2+2)\n')
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'PRIVATE_TEST_CREDENTIAL')
    result = session.analysis(script)
    assert result['status'] == 'completed'
    assert 'local numerical check: 4' in Path(result['output']).read_text()
    assert 'PRIVATE_TEST_CREDENTIAL' not in Path(result['output']).read_text()
    assert store.tree_hashes(session.run) == before
    assert session.state()['state'] == 'awaiting_review'
    assert list((session.control / 'expert_analysis/g00001').glob('*/script.py'))
    # A successful review still submits against the original checkpoint/hash.
    path, ids = feedback(session)
    payload = store.read_json(path)
    detailed = 'dispatch.py, dispatch(): replace the marginal-cost expression.\n' + ('x = c0 - ci + b0\n' * 2000)
    payload['tags'][0]['instruction'] = detailed
    store.atomic_json(path, payload)
    session.submit(path)
    checkpoint, _ = store.latest_checkpoint(session.run)
    assert checkpoint['population'][0]['human_tags'][0]['instruction'] == detailed
    with pytest.raises(ValueError, match='only while awaiting review'):
        session.analysis(script)


@pytest.mark.parametrize('script_text,timeout,status', [
    ('raise ValueError("counterexample failed")\n', 10, 'failed'),
    ('import time\ntime.sleep(10)\n', 1, 'timeout'),
])
def test_local_analysis_failure_does_not_pause_evolution(tmp_path, plans, script_text, timeout, status):
    _, plan, _ = plans
    session = CostSession('analysis-failure', base=tmp_path)
    session.init(plan)
    run_one(session)
    script = session.workspace / 'rounds/g00001/analysis_tmp/scripts/failure.py'
    script.write_text(script_text)
    result = session.analysis(script, timeout_seconds=timeout)
    assert result['status'] == status
    assert session.state()['state'] == 'awaiting_review'
    with pytest.raises(ValueError, match='inside the current analysis_tmp'):
        session.analysis(HERE / 'expert_analysis.py')


def test_analysis_detects_protected_packet_changes(tmp_path, plans):
    _, plan, _ = plans
    session = CostSession('analysis-integrity', base=tmp_path)
    session.init(plan)
    run_one(session)
    folder = session.workspace / 'rounds/g00001'
    target = folder / 'packet/task/EVALUATION.md'
    script = folder / 'analysis_tmp/scripts/bad_write.py'
    script.write_text(f'from pathlib import Path\np = Path({str(target)!r})\n'
                      'p.chmod(0o644)\np.write_text("unauthorized change")\n')
    result = session.analysis(script)
    assert result['status'] == 'integrity_failed'
    assert session.state()['state'] == 'integrity_failed'
    assert 'review packet' in result['integrity_error']


def test_revision_withdrawal_and_resume_keep_history(tmp_path, plans):
    _, plan, _ = plans
    session = CostSession('cost-offline', base=tmp_path)
    session.init(plan)
    run_one(session)
    path, _ = feedback(session)
    session.submit(path)
    run_one(session)
    path, ids = feedback(session)
    payload = store.read_json(path)
    payload['tags'] = []
    payload['tag_actions'] = [dict(action='revise', tag_id='cost-hypothesis', candidate_ids=[ids[0]],
        instruction='Revised cost hypothesis based on the failed prior attempt.', rationale='New evidence'),
        dict(action='withdraw', tag_id='cost-hypothesis', candidate_ids=[ids[1]], rationale='Prior direction not supported')]
    store.atomic_json(path, payload)
    receipt = session.submit(path)
    assert session.submit(path) == receipt
    checkpoint, _ = store.latest_checkpoint(session.run)
    by_id = {i['id']:i for i in checkpoint['population']}
    revised = by_id[ids[0]]['human_tags'][0]
    withdrawn = by_id[ids[1]]['human_tags'][0]
    assert revised['status'] == 'open' and 'Revised cost' in revised['instruction']
    assert revised['history'][-1]['event'] == 'expert_revise'
    assert withdrawn['status'] == 'deactivated'
    assert withdrawn['history'][-1]['event'] == 'expert_withdraw'
    run_one(session)
    assert session.state()['state'] == 'finished'
    events = store.verify_events(session.run)
    assert len([e for e in events if e['type']=='human_review']) == 2
    assert any(e['type']=='expert_priority_slots' for e in events)
    assert store.verify_run(session.run)['ok']


def test_live_parent_fork_uses_only_authenticated_pre_review_snapshot(tmp_path, plans):
    old_plan, new_plan, _ = plans
    parent = OriginalSession('old-live', base=tmp_path)
    parent.init(old_plan)
    run_one(parent, prior_fork=True)
    anchor = store.read_json(parent.workspace / 'rounds/g00001/packet/index.json')['checkpoint_sha256']
    # Model a live parent's uncommitted later generation. Neither content nor
    # mutable summary can be imported into the new expert's earlier packet.
    (parent.run / 'summary.json').write_text('{"uncommitted_future":true}')
    directory = parent.run / 'llm_raw/0006_future'
    directory.mkdir()
    (directory / 'prompt.txt').write_text('FUTURE_RESULT_MUST_NOT_LEAK')
    state = parent.state()
    state['state'] = 'running'
    parent.save(state)
    before = store.tree_hashes(parent.run)
    child = CostSession('new-cost', base=tmp_path)
    child.fork_review(parent.id, 1, new_plan)
    assert store.tree_hashes(parent.run) == before
    assert child.state()['state'] == 'awaiting_review'
    assert child.state()['api_calls'] == 6
    assert store.verify_run(child.run, check_current_code=True)['ok']
    assert store.read_json(child.workspace/'rounds/g00001/packet/index.json')['checkpoint_sha256'] == anchor
    assert not any('FUTURE_RESULT_MUST_NOT_LEAK' in p.read_text() for p in (child.workspace/'rounds/g00001/packet').rglob('*.txt'))
    assert (child.run/'parent_evidence/previous_review_fork.json').is_file()


def test_tag_priority_rotates_and_survives_checkpoint_resume(tmp_path, plans):
    from static.src.evolve_v7.eoh.evolution import V4EoHConfig
    from static.src.evolve_v7.baselines import SIMPLE_PRESOLVE, SCORE_DISPATCH
    from static.src.evolve_v7.types import PairIndividual, PairEvalResult
    _, _, tiny = plans
    cfg = V4EoHConfig(checkpoint_dir=tmp_path/'priority-run', pop_size=12,
        presolve_offspring=4, dispatch_offspring=4, dispatch_adapt_batch_size=4,
        max_api_calls=100, consistency_checker_enabled=False, verbose=False)
    engine = CostPriorityEngine(cfg, [tiny])
    individuals = []
    for identifier in range(1, 12):
        group = (identifier-1)//3
        code = SIMPLE_PRESOLVE + f'\n# family {group}\n'
        result = PairEvalResult(code, SCORE_DISPATCH, 'fixture', 100.+identifier, 1, 0, 0, 1.)
        individuals.append(PairIndividual(identifier, code, SCORE_DISPATCH, result,
            human_tags=[dict(id='tag', instruction='cost improvement')]))
    cheap = PairIndividual(99, SIMPLE_PRESOLVE, SCORE_DISPATCH,
        PairEvalResult(SIMPLE_PRESOLVE,SCORE_DISPATCH,'untagged',1.,1,0,0,1.))
    engine.population = individuals + [cheap]
    covered = set()
    for generation in range(6, 10):
        engine.iteration = generation
        queue = engine._active_tagged_parents(engine.population)
        chosen = queue[:4]
        assert cheap not in chosen
        assert len({i.presolve_code for i in chosen}) == 4
        covered.update(i.id for i in chosen)
    assert covered == set(range(1,12))
    engine._checkpoint_phase = 'generation_complete'
    engine._save_checkpoint()
    recovered = CostPriorityEngine(cfg, [tiny])
    assert recovered.resume()
    assert {i.id:i.review_metadata for i in recovered.population} == {i.id:i.review_metadata for i in engine.population}


def test_invalid_revision_target_is_rejected(tmp_path, plans):
    _, plan, _ = plans
    session = CostSession('invalid-revision', base=tmp_path)
    session.init(plan)
    run_one(session)
    path, ids = feedback(session)
    payload = store.read_json(path)
    payload['tags'] = []
    payload['tag_actions'] = [dict(action='withdraw', tag_id='absent', candidate_ids=[ids[0]], rationale='Fixture')]
    store.atomic_json(path,payload)
    with pytest.raises(ValueError, match='absent current'):
        session.submit(path)
