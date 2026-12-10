"""Survivor-only membership, ten-test aggregation, and native replay."""
from pathlib import Path
import math
import statistics
import sys

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import compare_test_populations as comparison
from experiment_store import atomic_json, read_json


def individual(identifier, cost, origin='mutation'):
    return dict(id=identifier,generation=0,origin=origin,
                presolve_code='P'+str(identifier),dispatch_code='D'+str(identifier),
                result=dict(cost_real=cost))


def test_old_checker_population_is_not_all_generated_individuals(tmp_path):
    baseline=individual(1,120,'baseline')
    survivor=individual(3,100)
    rejected=individual(2,90)  # Never a survivor, even though its cost is lower.
    for i in [baseline,survivor,rejected]:
        atomic_json(tmp_path/f'individuals/{i["id"]:05d}/result.json',i)
    atomic_json(tmp_path/'summary.json',dict(generation_stats=[dict(iteration=0,
        population_size=2,cost_min=100,cost_max=120)]))
    atomic_json(tmp_path/'consistency/gen_000.json',dict(iteration=0,
        records=[dict(individual_id=3)]))
    snapshots=comparison.load_populations(tmp_path,0)
    assert {i['id'] for i in snapshots[0]['population']}=={1,3}
    # An inconsistent member count/extreme must fail rather than guess.
    atomic_json(tmp_path/'summary.json',dict(generation_stats=[dict(iteration=0,
        population_size=2,cost_min=90,cost_max=120)]))
    with pytest.raises(ValueError):
        comparison.load_populations(tmp_path,0)


def test_completed_checkpoints_only_and_generation_limit(tmp_path):
    stat=dict(iteration=0,population_size=1,cost_min=100,cost_max=100)
    for number,g,phase in [(1,0,'working'),(2,0,'generation_complete'),(3,1,'generation_complete')]:
        atomic_json(tmp_path/f'checkpoints/{number:08d}.json',dict(iteration=g,
            checkpoint_phase=phase,population=[individual(number,100)],
            generation_stats=[dict(stat,iteration=g)]))
    snapshots=comparison.load_populations(tmp_path,0)
    assert list(snapshots)==[0]
    assert snapshots[0]['population'][0]['id']==2


def test_historical_failed_survivor_is_preserved(tmp_path):
    good=individual(1,100)
    failed=individual(2,math.inf)
    for item in [good,failed]:
        atomic_json(tmp_path/f'individuals/{item["id"]:05d}/result.json',item)
    atomic_json(tmp_path/'summary.json',dict(generation_stats=[dict(iteration=16,
        population_size=2,cost_min=100,cost_max=100)]))
    atomic_json(tmp_path/'consistency/gen_016.json',dict(iteration=16,
        records=[dict(individual_id=1),dict(individual_id=2)]))
    snapshots=comparison.load_populations(tmp_path,19)
    assert {i['id'] for i in snapshots[16]['population']}=={1,2}


def test_select_one_candidate_by_mean_not_winner_per_seed(tmp_path):
    members=[dict(method='arm',generation=0,candidate_id=i,code_key=str(i),job_key=str(i),train_cost=1)
             for i in [1,2,3]]
    results={
        '1':dict(complete=True,mean_regret=5,mean_cost=5,tests=[dict(regret=1),dict(regret=9)]),
        '2':dict(complete=True,mean_regret=4,mean_cost=4,tests=[dict(regret=4),dict(regret=4)]),
        # A candidate with a low partial mean must not win.
        '3':dict(complete=False,mean_regret=None,mean_cost=None,error='failed',tests=[dict(regret=.5)]),
    }
    points=comparison.export_results(tmp_path,members,results,['arm'],1)
    assert points[0]['best_candidate_id']==2
    assert points[0]['best_mean_regret']==4
    assert points[0]['failed_candidates']==1
    assert points[1]['status']=='missing_generation'


def test_native_replay_uses_equal_weight_mean_of_test_ratios(tmp_path):
    from static.src.scenarios.jasin_sinha import make_instance
    from static.src.evolve_v7.baselines import SIMPLE_PRESOLVE,SCORE_DISPATCH
    panel=[]
    for seed in [88001,88002]:
        inst=make_instance(n_regions=2,n_facilities=2,n_items=3,n_order_types=3,
                          max_order_size=2,T=20,theta=1,seed=seed)
        folder=tmp_path/f'case{seed}'
        inst.save(folder.parent,name=folder.name)
        panel.append(str(folder))
    (tmp_path/'cache').mkdir()
    job=dict(key='fixture',code_key='fixture',output=str(tmp_path),
        codes=dict(presolve=SIMPLE_PRESOLVE,dispatch=SCORE_DISPATCH),
        protocol=dict(panel=panel,seeds=[111,222],timeout_seconds=20))
    result=comparison.evaluate_job(job,[100,200])
    assert result['complete'],result['error']
    assert len(result['tests'])==4
    expected=statistics.mean(r['cost']/r['dlp'] for r in result['tests'])
    assert math.isclose(result['mean_regret'],expected,rel_tol=1e-12)
    assert read_json(tmp_path/'cache/fixture.json')['mean_regret']==expected
    ratio_of_means=statistics.mean(r['cost'] for r in result['tests'])/150
    assert not math.isclose(expected,ratio_of_means,rel_tol=1e-6)
