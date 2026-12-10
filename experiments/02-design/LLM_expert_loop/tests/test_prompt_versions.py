"""Selectable review instructions with frozen per-session provenance."""
from pathlib import Path
import sys
from unittest.mock import Mock, patch

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from formal_loop_versioned import FormalSession, main
from test_cost_expert import plans, run_one, feedback, OriginalSession
import expert_loop_unrestricted as store


@pytest.mark.parametrize('version', [None, 'v1-basic', 'v2-om-deep'])
def test_prompt_selection_and_review_cycle(tmp_path, plans, version):
    _, plan, _ = plans
    session = FormalSession('version-fixture', base=tmp_path)
    kwargs = {} if version is None else {'prompt_version': version}
    session.init(plan, **kwargs)
    expected = version or 'v2-om-deep'
    assert session.config()['prompt_version'] == expected
    assert session.plan['expert_protocol']['prompt_version'] == expected
    assert session.state()['prompt_version'] == expected
    text = (session.workspace / 'expert_prompt.md').read_text()
    assert text in (session.workspace / 'AGENTS.md').read_text()
    runbook = (session.workspace / 'RUNBOOK.md').read_text()
    assert 'formal_loop_versioned.py' in runbook
    assert 'formal_loop_cost.py' not in runbook
    run_one(session)
    if expected == 'v1-basic':
        assert '不执行候选' in text
        assert '先找 cost 停滞' not in text
        assert '## 专家局部验证' not in runbook
        assert not (session.workspace / 'rounds/g00001/analysis_tmp').exists()
        with pytest.raises(ValueError, match='does not permit'):
            session.analysis('probe.py')
    else:
        assert '先找 cost 停滞' in text
        script = session.workspace / 'rounds/g00001/analysis_tmp/scripts/probe.py'
        script.write_text('print("local probe")\n')
        assert session.analysis(script)['status'] == 'completed'
    path, _ = feedback(session)
    session.submit(path)
    assert session.advance()['target_generation'] == 2
    session.check_fixed()


@pytest.mark.parametrize('version', ['v1-basic', 'v2-om-deep'])
def test_fork_cli_selects_version(tmp_path, plans, version, capsys):
    old_plan, new_plan, _ = plans
    parent = OriginalSession('original', base=tmp_path)
    parent.init(old_plan)
    run_one(parent)
    before = store.tree_hashes(parent.run)
    assert main(['--base', str(tmp_path), '--session', 'selected', 'fork-review',
                 '--source-session', parent.id, '--generation', '1', '--plan', str(new_plan),
                 '--prompt-version', version]) == 0
    child = FormalSession('selected', base=tmp_path)
    assert child.state()['state'] == 'awaiting_review'
    assert child.config()['prompt_version'] == version
    assert store.read_json(child.run / 'review_fork.json')['prompt_version'] == version
    child.check_fixed()
    assert store.tree_hashes(parent.run) == before
    assert child.state()['api_calls'] == parent.state()['api_calls']


def test_unknown_version_rejected_before_creating_workspace(tmp_path, plans):
    _, plan, _ = plans
    session = FormalSession('invalid-version', base=tmp_path)
    with pytest.raises(ValueError, match='unknown expert prompt version'):
        session.init(plan, prompt_version='unknown')
    assert not session.workspace.exists()


def test_modified_prompt_snapshot_rejected(tmp_path, plans):
    _, plan, _ = plans
    session = FormalSession('prompt-integrity', base=tmp_path)
    session.init(plan)
    snapshot = session.workspace / 'expert_prompt.md'
    snapshot.chmod(0o644)
    snapshot.write_text('unexpected prompt replacement')
    with pytest.raises(ValueError):
        session.check_fixed()


def test_worker_uses_versioned_controller(tmp_path, plans):
    _, plan, _ = plans
    session = FormalSession('worker-version', base=tmp_path)
    session.init(plan, prompt_version='v1-basic')
    # No process or model request is launched. Verify the production detached
    # worker uses this controller so finish_stage exports the selected packet.
    with patch('formal_loop_versioned.subprocess.Popen', return_value=Mock(pid=123456)) as launch:
        session.advance(execute=True)
    command = launch.call_args.args[0]
    assert command[1] == str(HERE / 'formal_loop_versioned.py')
    assert '_worker' in command
    with patch.object(FormalSession, 'worker', autospec=True, return_value={'mocked': True}) as worker:
        assert main(['--base', str(tmp_path), '--session', session.id, '_worker', '--attempt', 'fixture']) == 0
    selected_session = worker.call_args.args[0]
    assert selected_session.config()['prompt_version'] == 'v1-basic'
