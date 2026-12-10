"""Target-policy checks only: no candidate execution or model requests."""
import copy
import json
from pathlib import Path
import sys

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from formal_loop_unrestricted import FormalSession, validate_formal


class ReviewSession(FormalSession):
    @property
    def plan(self):
        return json.loads((HERE / 'templates/formal-unrestricted.json').read_text())


def payload(generation, ids):
    return dict(schema_version=1, review_id=f'policy-test-g{generation:05d}',
                generation=generation, checkpoint_sha256='fixture', decision='tag',
                tags=[dict(id='guidance', candidate_ids=ids, scope='presolve',
                           title='Guidance', instruction='Evidence-based improvement',
                           rationale='Relevant code')], rationale='Review evidence')


@pytest.mark.parametrize('generation', [5, 11, 15, 18])
@pytest.mark.parametrize('ids', [[7], [9], [7, 11], [7, 9, 11]])
def test_any_current_subset_at_every_node(generation, ids, tmp_path):
    session = ReviewSession('policy-test', base=tmp_path)
    session.validate_feedback(payload(generation, ids), {'candidate_ids': [7, 9, 11],
                              'generation': generation, 'checkpoint_sha256': 'fixture'})


@pytest.mark.parametrize('ids', [[], [7, 7], [99]])
def test_invalid_targets_still_rejected(ids, tmp_path):
    session = ReviewSession('policy-test', base=tmp_path)
    with pytest.raises(ValueError, match='candidate IDs'):
        session.validate_feedback(payload(5, ids), {'candidate_ids': [7, 9, 11],
                                  'generation': 5, 'checkpoint_sha256': 'fixture'})


@pytest.mark.parametrize('generation', [5, 11, 15, 18])
@pytest.mark.parametrize('count', [3, 100])
def test_no_tag_limit(generation, count, tmp_path):
    session = ReviewSession('policy-test', base=tmp_path)
    data = payload(generation, [7])
    data['tags'] = [dict(data['tags'][0], id=f'tag-{i}') for i in range(count)]
    session.validate_feedback(data, {'candidate_ids': [7, 9, 11],
                              'generation': generation, 'checkpoint_sha256': 'fixture'})


def test_new_plan_and_frozen_session_integrity():
    plan = json.loads((HERE / 'templates/formal-unrestricted.json').read_text())
    validate_formal(plan)
    restricted = copy.deepcopy(plan)
    restricted['review_target_policies']['5'] = 'best'
    with pytest.raises(ValueError, match='requires any'):
        validate_formal(restricted)
    from formal_loop import FormalSession as HistoricalSession
    HistoricalSession('deepseek-astra-formal-001').check_fixed()


def test_initialized_workspace_and_preview_use_unrestricted_wrapper(tmp_path):
    session = FormalSession('unrestricted-preview', base=tmp_path)
    session.init(HERE / 'templates/formal-unrestricted.json')
    session.check_fixed()
    instructions = (session.workspace / 'AGENTS.md').read_text()
    assert '任意一个、多个或全部个体' in instructions
    assert '目标范围依次' not in instructions
    assert '不设标签数量上限' in instructions
    assert session.plan['max_tags_per_review'] is None
    runbook = (session.workspace / 'RUNBOOK.md').read_text()
    assert 'formal_loop_unrestricted.py' in runbook
    preview = session.advance()
    assert preview['execute'] is False
    assert preview['target_generation'] == 5
    assert Path(preview['argv'][1]).name == 'formal_loop_unrestricted.py'
    assert not session.run.exists()
