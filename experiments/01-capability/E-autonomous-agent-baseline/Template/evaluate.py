"""Evaluate a policy against the copied training panel and preserve an audit trail."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'environment'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def worker(candidate, paths, seed, result_dir):
    from static.src.base_algorithm.jasin_sinha.simulator import simulate
    from static.src.evolve_v7.code_extractor import _extract_and_validate
    from static.src.evolve_v7.interface import compile_dispatch, normalize_assignment
    from static.src.scenarios.jasin_sinha import Instance

    code = candidate.read_text(encoding='utf-8')
    validated, error = _extract_and_validate(code, required_name='dispatch',
        required_args=['q', 'j', 'S', 'rng', 'artifact', 't', 'T'],
        required_markers=[], max_helpers=None, allowed_imports=None)
    if validated is None:
        raise ValueError(error)
    rows = []
    for path in paths:
        inst = Instance.load(path)
        start = time.monotonic()
        fn = compile_dispatch(code, inst)
        def dispatcher(q, j, S, rng, t):
            return normalize_assignment(fn(q, j, S, rng, None, t, int(inst.T)), inst, q)
        result = simulate(inst, dispatcher, policy_name='candidate', seed=seed, pass_period=True)
        rows.append({'instance': path.name, 'seed': seed, 'cost': float(result.total_cost),
                     'elapsed_seconds': round(time.monotonic() - start, 3),
                     'arrivals': int(result.n_arrivals), 'boxes': int(result.n_boxes),
                     'split_orders': int(result.n_split_orders),
                     'fictitious_units': int(result.n_fictitious_units)})
        write_json(result_dir / 'instances.json', rows)
    write_json(result_dir / 'worker_result.json', {'mean_cost': sum(r['cost'] for r in rows) / len(rows)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('policy', type=Path)
    parser.add_argument('--label', default='candidate')
    parser.add_argument('--limit', type=int, default=20, help='debug only: use first N training instances')
    parser.add_argument('--timeout', type=float, default=600, help='total candidate timeout in seconds')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--result-dir', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 1 <= args.limit <= 20 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error('limit must be 1..20 and timeout must be positive')
    paths = sorted((ROOT / 'data/train').glob('basic_*'))[:args.limit]
    if len(paths) != args.limit:
        raise SystemExit('training panel is incomplete')
    if args.worker:
        worker(args.policy, paths, 111, args.result_dir)
        return
    policy = args.policy.resolve(strict=True)
    if not policy.is_file():
        raise SystemExit('policy must be a file')
    label = re.sub(r'[^a-zA-Z0-9_-]+', '-', args.label).strip('-')[:48] or 'candidate'
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '-' + uuid.uuid4().hex[:8] + '-' + label
    out = ROOT / 'exploration/evaluations' / run_id
    out.mkdir(parents=True, exist_ok=False)
    snapshot = out / 'policy.py'
    snapshot.write_bytes(policy.read_bytes())
    inputs = [{'instance': p.name, 'arrays_sha256': digest(p / 'arrays.npz'),
               'metadata_sha256': digest(p / 'meta.json')} for p in paths]
    meta = {'evaluation_id': run_id, 'status': 'running', 'label': args.label,
            'policy_sha256': digest(snapshot), 'seed': 111, 'timeout_seconds': args.timeout,
            'panel': 'basic_20' if args.limit == 20 else 'partial_debug', 'inputs': inputs,
            'started_at_utc': datetime.now(timezone.utc).isoformat()}
    write_json(out / 'result.json', meta)
    start = time.monotonic()
    argv = [sys.executable, str(ROOT / 'evaluate.py'), str(snapshot), '--worker',
            '--result-dir', str(out), '--limit', str(args.limit), '--timeout', str(args.timeout)]
    with (out / 'worker.log').open('w') as log:
        proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, cwd=ROOT)
        try:
            returncode = proc.wait(timeout=args.timeout)
            meta['status'] = 'completed' if returncode == 0 else 'failed'
            meta['returncode'] = returncode
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            meta['status'] = 'timeout'
    result_file = out / 'worker_result.json'
    if meta['status'] == 'completed' and result_file.exists():
        meta.update(json.loads(result_file.read_text()))
    meta['elapsed_seconds'] = round(time.monotonic() - start, 3)
    meta['finished_at_utc'] = datetime.now(timezone.utc).isoformat()
    write_json(out / 'result.json', meta)
    print(json.dumps({k: meta.get(k) for k in ('evaluation_id', 'status', 'panel', 'mean_cost', 'elapsed_seconds')}, ensure_ascii=False))
    print('Records:', out.relative_to(ROOT))
    if meta['status'] != 'completed':
        print('Details:', (out / 'worker.log').relative_to(ROOT), file=sys.stderr)
        raise SystemExit(1)


if __name__ == '__main__':
    main()
