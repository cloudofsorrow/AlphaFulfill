"""Batch bookkeeping for the copied-workspace continuation (not policy code)."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
NOTES = ROOT / 'exploration/NOTES.md'


def records():
    return [json.loads(p.read_text()) for p in sorted((ROOT / 'exploration/evaluations').glob('*/result.json'))]


def successful(rs):
    return [r for r in rs if r['status'] == 'completed' and r['panel'] == 'basic_20' and 'mean_cost' in r]


def incumbent():
    return min(successful(records()), key=lambda r: r['mean_cost'])


def selected_code():
    return (ROOT / 'exploration/evaluations' / incumbent()['evaluation_id'] / 'policy.py').read_text()


def append(text):
    with NOTES.open('a') as f:
        f.write(text)


def prepare(generation, motivation, candidates):
    rs = records()
    assert not any(r['status'] == 'running' for r in rs), 'Previous batch is in flight'
    assert generation == max(int(re.match(r'g(\d+)-', r['label'])[1]) for r in rs) + 1
    assert not (ROOT / f'exploration/g{generation:02}_batch.json').exists()
    before = incumbent()
    manifest = {'generation': generation, 'motivation': motivation,
                'previous_best_id': before['evaluation_id'], 'previous_best': before['mean_cost'],
                'status': 'prepared', 'candidates': []}
    for name, code, description in candidates:
        path = ROOT / f'work/g{generation:02}_{name}.py'
        path.write_text(code)
        compile(code, str(path), 'exec')
        manifest['candidates'].append({'name': name, 'path': str(path.relative_to(ROOT)),
                                      'description': description,
                                      'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    path = ROOT / f'exploration/g{generation:02}_batch.json'
    path.write_text(json.dumps(manifest, indent=2) + '\n')
    lines = [f'\n## Generation {generation:02}\n', f'- Motivation: {motivation}',
             f"- Previous incumbent: `{before['evaluation_id']}`, {before['mean_cost']:.11f}.",
             '- All candidate code finalized before launch; full 20-instance panel, seed 111, 600-second cap per candidate.']
    for c in manifest['candidates']:
        lines.append(f"- `work/g{generation:02}_{c['name']}.py`: {c['description']} Label `g{generation:02}-{c['name']}`.")
    lines.append(f'- Batch manifest: `exploration/g{generation:02}_batch.json`. Results pending.\n')
    append('\n'.join(lines))
    print(json.dumps(manifest, indent=2))


def run(generation):
    path = ROOT / f'exploration/g{generation:02}_batch.json'
    manifest = json.loads(path.read_text())
    assert manifest['status'] == 'prepared'
    for c in manifest['candidates']:
        assert hashlib.sha256((ROOT / c['path']).read_bytes()).hexdigest() == c['sha256']
    assert not any(r['status'] == 'running' for r in records())
    manifest['status'] = 'running'
    path.write_text(json.dumps(manifest, indent=2) + '\n')

    def evaluate(c):
        argv = [sys.executable, str(ROOT / 'evaluate.py'), str(ROOT / c['path']),
                '--label', f"g{generation:02}-{c['name']}"]
        p = subprocess.run(argv, cwd=ROOT, env=os.environ.copy(), capture_output=True, text=True)
        print(p.stdout, end='', flush=True)
        if p.stderr:
            print(p.stderr, file=sys.stderr, end='', flush=True)
        return {'name': c['name'], 'returncode': p.returncode}

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        manifest['processes'] = list(pool.map(evaluate, manifest['candidates']))
    rs = records()
    batch = [r for r in rs if r['label'].startswith(f'g{generation:02}-')]
    assert len(batch) == len(manifest['candidates'])
    assert all(r['status'] != 'running' for r in batch)
    valid = successful(batch)
    best = min((r['mean_cost'] for r in valid), default=None)
    improved = best is not None and best < manifest['previous_best']
    patience = 0
    if generation >= 16:
        for g in range(16, generation + 1):
            old = successful([r for r in rs if int(re.match(r'g(\d+)-', r['label'])[1]) < g])
            current = successful([r for r in rs if r['label'].startswith(f'g{g:02}-')])
            if current and min(r['mean_cost'] for r in current) < min(r['mean_cost'] for r in old):
                patience = 0
            else:
                patience += 1
    manifest.update(status='completed', evaluations=[r['evaluation_id'] for r in batch],
                    batch_best=best, improved=improved, patience=patience,
                    stop=generation >= 18 and patience >= 3)
    path.write_text(json.dumps(manifest, indent=2) + '\n')
    lines = [f'\n- Generation {generation:02} results:']
    for r in batch:
        lines.append(f"  - `{r['evaluation_id']}`: {r['status']}, {r.get('mean_cost')}, {r['elapsed_seconds']} seconds, {r['panel']}.")
    lines.append(f"- Batch best: {best}; {'new overall best' if improved else 'no improvement'}. Overall best: {incumbent()['mean_cost']}.")
    lines.append(f'- Post-g15 consecutive non-improvement count: {patience}' + (' (counting starts at g16).' if generation <= 15 else '.') + '\n')
    append('\n'.join(lines))
    print(json.dumps({'generation': generation, 'batch_best': best, 'improved': improved,
                      'patience': patience, 'stop': manifest['stop'], 'incumbent': incumbent()['evaluation_id']}), flush=True)


if __name__ == '__main__':
    run(int(sys.argv[1]))
