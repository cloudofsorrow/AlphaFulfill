"""Cost winner selection and truthful fork anchors; no model calls."""
from pathlib import Path
import sys

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from compare_human_branch_tree import aggregate, check_fork_membership
from plot_human_branch_tree import validate_anchors


def member(method, generation, identifier):
    return dict(method=method, generation=generation, candidate_id=identifier,
                code_key=str(identifier), job_key=str(identifier), train_cost=1000)


def result(cost, regret, complete=True):
    return dict(complete=complete, mean_cost=cost if complete else None,
                mean_regret=regret if complete else None, tests=[], error=None if complete else 'failed')


def test_select_by_mean_cost_not_regret_or_cumulative_incumbent(tmp_path):
    specs = [dict(method='human',kind='human',fork_generation=0)]
    members = [member('human',5,1), member('human',5,2), member('human',5,3), member('human',6,4)]
    results = {'1':result(110,1.001), '2':result(100,1.01), '3':result(1,1,False), '4':result(120,1.02)}
    rows = aggregate(tmp_path,members,results,specs)
    assert rows[0]['best_candidate_id']==2  # regret would have selected 1
    assert rows[0]['best_mean_cost']==100 and rows[0]['failed_candidates']==1
    assert rows[1]['best_mean_cost']==120  # do not carry the old minimum forward


def test_pending_point_is_not_presented_as_completed(tmp_path):
    specs=[dict(method='human',kind='human',fork_generation=0)]
    rows=aggregate(tmp_path,[member('human',5,1),member('human',5,2)],{'1':result(100,1.1)},specs)
    assert rows[0]['status']=='pending' and rows[0]['pending_candidates']==1


def test_fork_must_have_exact_same_members_and_cost():
    specs=[dict(method='human'),dict(method='astra',fork_generation=5)]
    members=[member('human',5,1),member('astra',5,1)]
    check_fork_membership(members,specs)
    members[1]['code_key']='different'
    with pytest.raises(ValueError,match='does not start'):
        check_fork_membership(members,specs)
    rows=[dict(method=k,generation=5,status='ok',best_mean_cost=100) for k in ('human','astra')]
    validate_anchors(rows,specs)
    rows[1]['best_mean_cost']=99
    with pytest.raises(ValueError,match='must equal'):
        validate_anchors(rows,specs)
