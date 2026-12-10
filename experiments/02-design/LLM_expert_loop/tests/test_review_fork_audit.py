"""Read-only regression checks of the authorized g005 fork; no candidate execution."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from formal_loop import FormalSession as ParentSession
from formal_loop_plan_revision import FormalSession
from expert_loop_unrestricted import sha256


def test_fork_retains_exact_pre_review_checkpoint_and_excludes_old_feedback():
    parent = ParentSession('deepseek-astra-formal-001')
    branch = FormalSession('deepseek-astra-formal-001-r005')
    parent.check_fixed()
    branch.check_fixed()
    a = parent.run / 'checkpoints/00000012.json'
    b = branch.run / 'checkpoints/00000012.json'
    assert a.read_bytes() == b.read_bytes()
    checkpoint = json.loads(b.read_text())
    assert checkpoint['iteration'] == 5
    assert not checkpoint['human_review_rounds']
    assert all(not x.get('human_tags') for x in checkpoint['population'])
    packet = branch.workspace / 'rounds/g00005/packet'
    assert json.loads((packet / 'population.json').read_text()) == checkpoint['population']
    assert json.loads((packet / 'index.json').read_text())['checkpoint_sha256'] == sha256(a)
    assert not list((packet / 'logs/checker_calls').glob('gen_0000[678]'))
    provenance = json.loads((branch.run / 'review_fork.json').read_text())
    assert provenance['reserved_paid_calls'] == 223
    assert provenance['discarded_parent_calls'] == 73
    for name in provenance['copied_artifact_sha256']:
        if name.startswith('llm_raw/'):
            assert int(name.split('/')[1].split('_')[0]) <= 150


def test_committed_new_review_covers_population_with_unlimited_policy():
    branch = FormalSession('deepseek-astra-formal-001-r005')
    parent = ParentSession('deepseek-astra-formal-001')
    allowed = {'name', 'max_tags_per_review', 'review_target_policies', 'phases', 'runner_args'}
    assert {k for k in branch.plan if branch.plan[k] != parent.plan[k]} <= allowed
    assert branch.plan['max_tags_per_review'] is None
    feedback = json.loads((branch.workspace / 'rounds/g00005/feedback.json').read_text())
    assert len(feedback['tags']) == 5
    assert sum(len(t['candidate_ids']) for t in feedback['tags']) == 32
    receipt = json.loads((branch.control / 'receipt-g00005.json').read_text())
    assert receipt['committed'] and receipt['code_and_metrics_unchanged']
    checkpoint = json.loads((branch.run / 'checkpoints/00000013.json').read_text())
    original = json.loads((branch.run / 'checkpoints/00000012.json').read_text())
    for old, new in zip(original['population'], checkpoint['population']):
        assert old['id'] == new['id']
        assert new['human_tags']
        assert old['presolve_code'] == new['presolve_code']
        assert old['dispatch_code'] == new['dispatch_code']
        assert old['result'] == new['result']
