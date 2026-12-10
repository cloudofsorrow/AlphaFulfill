"""Explicit execution of a prepared replay plan. Dry-run is the default."""
from __future__ import annotations
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiment_store import (RunLock, ManagedRun, atomic_json, read_json, sha256,
    utc_now, verify_run, latest_checkpoint, recover_journal_tail)


def run(root, *, execute=False):
    root = root.resolve()
    if read_json(root/'preparation_state.json')['state'] != 'ready':
        raise ValueError('replay preparation did not complete')
    plan = read_json(root/'plan.json')
    if sha256(root/'spec.json') != plan['spec_sha256']:
        raise ValueError('feedback specification changed')
    for arm in plan['arms']:
        run_dir = Path(arm['run_dir'])
        state = read_json(run_dir/'status.json')['state']
        with RunLock(run_dir):
            if state in {'ready', 'completed', 'failed', 'interrupted'}:
                report = verify_run(run_dir)
                if not report['ok']:
                    raise ValueError(f'branch verification failed: {report["errors"]}')
            else:
                # A killed process may leave the PREVIOUS seal plus new working
                # files. Never validate that seal as if it described a stopped
                # attempt; validate immutable identity, inputs and commits.
                if execute:
                    recover_journal_tail(run_dir)
                ManagedRun(run_dir).verify_inputs_and_code()
                latest_checkpoint(run_dir)
        if sha256(run_dir/'feedback_change.json') != arm['feedback_sha256']:
            raise ValueError('branch artifacts changed')
        print(' '.join(arm['argv']), flush=True)
    if not execute:
        return 0
    with RunLock(root/'execution_lock'):
        history = read_json(root/'execution.json') if (root/'execution.json').exists() else []
        for arm in plan['arms']:
            status = read_json(Path(arm['run_dir'])/'status.json')['state']
            if status == 'completed':
                continue
            entry = dict(arm=arm['name'], started_at=utc_now())
            history.append(entry)
            atomic_json(root/'execution.json', history)
            with (root/(arm['name']+'.log')).open('a') as stream:
                code = subprocess.call(arm['argv'], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
            entry.update(returncode=code, finished_at=utc_now())
            atomic_json(root/'execution.json', history)
            if code:
                return code
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('comparison', type=Path)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    return run(args.comparison, execute=args.execute)


if __name__ == '__main__':
    raise SystemExit(main())
