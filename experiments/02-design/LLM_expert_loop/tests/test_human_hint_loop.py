"""One-shot hint exposure, full-population coverage, and subsequent normal loop."""
import copy
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'tests'))
from test_decision_loop import fixture_source
import expert_loop_unrestricted as storage
import decision_engine as engine_module
import formal_loop_human_hint as hint_module
from formal_loop_human_hint import FormalSession, hint_spec
from formal_loop_decision import FormalSession as PlainSession
from experiment_store import verify_run


def prepare(tmp_path, fixture_source):
    source, path = fixture_source
    plan = storage.read_json(path)
    plan['initial_human_hint'] = hint_spec(5)
    storage.atomic_json(path, plan)
    session = FormalSession('hint-fixture', base=tmp_path / 'hint-root')
    session.import_human(source, 5, path)
    return session


def test_one_shot_hint_review_and_later_plain_flow(tmp_path, fixture_source):
    import offline_rehearsal as rehearsal
    from static.src.evolve_v7.eoh import evolution as native
    from static.src.config import CONFIG
    with rehearsal.offline_models(), patch.object(CONFIG.api, 'url', 'https://generic.offline.invalid/v1'), patch.object(CONFIG.api, 'api_key', 'OFFLINE'):
        session = prepare(tmp_path, fixture_source)
        assert (session.workspace / 'expert_prompt.md').read_bytes() == (HERE / 'templates/expert_prompts/v3-cost-decisions.md').read_bytes()
        assert str(HERE / 'formal_loop_human_hint.py') in (session.workspace / 'RUNBOOK.md').read_text()
        assert 'g011.md' not in (session.workspace / 'EXPERT_GUIDE.md').read_text()
        for g in (5, 6):
            folder = session.workspace / f'rounds/g{g:05d}'
            packet = folder / 'packet'
            index = storage.read_json(packet / 'index.json')
            assert index['human_hint']['provided'] == (g == 5)
            assert (packet / 'HUMAN_HINT.md').exists() == (g == 5)
            if g == 5:
                assert (packet / 'HUMAN_HINT.md').read_bytes() == (HERE / 'templates/human_hints/g005.md').read_bytes()
            path = folder / 'feedback.json'
            feedback = storage.read_json(path)
            feedback.update(decision='tag', rationale='offline evidence', tags=[dict(
                id=f'cost-{g}', candidate_ids=index['candidate_ids'], scope='dispatch', title='Cost',
                instruction='dispatch(): change the order cost comparison.', rationale='offline test')])
            if g == 5:
                bad = copy.deepcopy(feedback)
                bad.pop('population_review')
                with pytest.raises(ValueError, match='every current individual'):
                    session.validate_feedback(bad, index)
                with pytest.raises(ValueError, match='finding'):
                    session.validate_feedback(feedback, index)
                feedback['population_review'] = [dict(candidate_id=i,
                    finding='dispatch(): this cost comparison needs the proposed edit.', tag_ids=[f'cost-{g}'])
                    for i in index['candidate_ids']]
                bad = copy.deepcopy(feedback)
                bad['population_review'][0]['tag_ids'] = ['wrong-id']
                with pytest.raises(ValueError, match='tag_ids'):
                    session.validate_feedback(bad, index)
            else:
                assert 'population_review' not in feedback
            storage.atomic_json(path, feedback)
            receipt = session.submit(path)
            assert session.submit(path) == receipt
            assert receipt['committed']
            if g == 5:
                state = session.state()
                with patch.object(hint_module.subprocess, 'Popen', return_value=SimpleNamespace(pid=123456)) as popen:
                    session.advance(execute=True)
                assert popen.call_args.args[0][1] == str(HERE / 'formal_loop_human_hint.py')
                assert '_worker' in popen.call_args.args[0]
                session.save(state)
            target = session.advance()['target_generation']
            assert session.command(target)[1] == str(HERE / 'formal_loop_human_hint.py')
            state = session.state()
            state.update(state='running', offline=True, attempt=f'offline-{g}')
            session.save(state)
            with patch.object(engine_module, 'get_response', native.get_response), \
                 patch.object(engine_module, 'check_population', native.check_population), \
                 patch.object(engine_module._PresolveLearnability, 'is_learnable', return_value=True):
                assert session.run_stage(target) == 0
            session.finish_stage(0)
        assert session.state()['state'] == 'finished'
        assert not (session.workspace / 'rounds/g00007/packet/HUMAN_HINT.md').exists()
        assert verify_run(session.run, check_current_code=True)['ok']
        # The one historical opinion persists, but no later opinions are supplied.
        assert len(list(session.workspace.glob('rounds/*/packet/HUMAN_HINT.md'))) == 1


def test_hint_integrity_and_no_tag_allowed_with_evidence(tmp_path, fixture_source):
    session = prepare(tmp_path, fixture_source)
    folder = session.workspace / 'rounds/g00005'
    index = storage.read_json(folder / 'packet/index.json')
    feedback = storage.read_json(folder / 'feedback.json')
    feedback.update(decision='no_action', rationale='The hypothesis does not apply to these codes.')
    for row in feedback['population_review']:
        row['finding'] = 'P and D use the same scale here; no defect found, no tag warranted.'
    session.validate_feedback(feedback, index)
    frozen = session.control / 'human_hint.md'
    frozen.chmod(0o644)
    frozen.write_text('tampered')
    with pytest.raises(ValueError, match='human hint changed'):
        session.check_fixed()


def test_generator_option_is_opt_in(tmp_path, fixture_source):
    import create_human_branches as generator
    source, _ = fixture_source
    ordinary = generator.create_branches(tmp_path/'plain', source, 'plain', [5], dry_run=True)
    assisted = generator.create_branches(tmp_path/'hint', source, 'hint', [5], dry_run=True, initial_human_hint=True)
    assert ordinary[0]['initial_human_hint'] is False
    assert assisted[0]['initial_human_hint'] is True
    assert not (tmp_path/'plain').exists() and not (tmp_path/'hint').exists()
