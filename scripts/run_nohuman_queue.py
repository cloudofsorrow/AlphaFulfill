"""Run a prepared immutable per-model queue, or record its health every 3 hours."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiment_store import atomic_json, read_json, utc_now, RunLock


def observe(control):
    launch = read_json(control / 'launch.json')
    try:
        state = read_json(control / 'queue_state.json')
    except FileNotFoundError:
        state = {'state': 'starting'}
    row = dict(at=utc_now(), state=state['state'], model=state.get('model'))
    if state['state'] == 'running':
        try:
            os.kill(state['pid'], 0)
            alive = True
        except ProcessLookupError:
            alive = False
        files = [p for p in Path(state['output']).rglob('*') if p.is_file()]
        newest = max((p.stat().st_mtime for p in files), default=0)
        row.update(process_alive=alive, seconds_since_last_write=round(time.time()-newest),
                   health='normal' if alive and time.time()-newest < 10800 else 'needs_check')
        statuses = sorted(Path(state['output']).glob('runs/*/status.json'))
        row['runs'] = {p.parent.name: read_json(p).get('state') for p in statuses}
    else:
        row['health'] = 'normal' if state['state'] in {'completed', 'starting'} else 'needs_check'
    atomic_json(control / 'health_latest.json', row)
    with (control / 'health.jsonl').open('a') as f:
        f.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(json.dumps(row, ensure_ascii=False), flush=True)
    return state['state'] in {'completed', 'failed'}


def run(control):
    launch = read_json(control / 'launch.json')
    with RunLock(control / 'queue_lock'):
        if (control / 'queue_state.json').exists():
            raise RuntimeError('Queue already started; inspect state before creating a new launch.')
        for entry in launch['models']:
            model = entry['model']
            subprocess.run(['tmux', 'rename-window', '-t', launch['session'] + ':0', entry['slug']], check=True)
            log = control / (entry['slug'] + '.log')
            argv = [sys.executable, '-u', str(ROOT / 'scripts/run_batch.py'), entry['plan'],
                    '--out-dir', entry['output'], '--workers', '1']
            print(f'{utc_now()} START {model}', flush=True)
            with log.open('x') as stream:
                process = subprocess.Popen(argv, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
                atomic_json(control / 'queue_state.json', dict(state='running', model=model,
                            pid=process.pid, output=entry['output'], started_at=utc_now()))
                code = process.wait()
            atomic_json(control / (entry['slug'] + '.exit.json'), dict(model=model, returncode=code, at=utc_now()))
            print(f'{utc_now()} FINISH {model} exit={code}', flush=True)
            if code:
                atomic_json(control / 'queue_state.json', dict(state='failed', model=model, returncode=code, at=utc_now()))
                return code
        atomic_json(control / 'queue_state.json', dict(state='completed', at=utc_now()))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('control', type=Path)
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    if args.watch:
        while True:
            if observe(args.control):
                return 0
            time.sleep(10800)
    return run(args.control)


if __name__ == '__main__':
    raise SystemExit(main())
