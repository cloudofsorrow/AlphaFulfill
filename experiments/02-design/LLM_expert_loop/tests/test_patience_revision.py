"""Read-only validation of the explicit user-authorized plan revision."""
from pathlib import Path
import json
import sys
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from formal_loop_plan_revision import FormalSession, validate_formal
from experiment_store import sha256

def test_patience_revision_preserves_original_evidence_and_other_parameters():
    session = FormalSession('deepseek-astra-formal-001-r005')
    session.check_fixed()
    archive = session.control / 'plan_revisions/no-early-stop-through-g015'
    record = json.loads((archive / 'committed.json').read_text())
    for name, digest in record['archived_files'].items():
        assert sha256(archive / name) == digest
    assert sha256(session.run / record['checkpoint']) == record['checkpoint_sha256']
    old = json.loads((archive / 'control-plan.json').read_text())
    new = session.plan
    validate_formal(new)
    assert [p['early_stop_patience'] for p in new['phases']] == [None, None, None, 2, 2]
    assert {k:v for k,v in old.items() if k not in {'phases','runner_args'}} == {k:v for k,v in new.items() if k not in {'phases','runner_args'}}
    for a,b in zip(old['phases'], new['phases']):
        assert {k:v for k,v in a.items() if k!='early_stop_patience'} == {k:v for k,v in b.items() if k!='early_stop_patience'}
    args = old['runner_args'].copy()
    i = args.index('--early-stop-patience')
    del args[i:i+2]
    args.append('--disable-early-stopping')
    assert new['runner_args'] == args
    assert session.phase()['early_stop_patience'] is None
    assert Path(session.command(11)[1]).name == 'formal_loop_plan_revision.py'
    assert record['spent_calls'] == 275
