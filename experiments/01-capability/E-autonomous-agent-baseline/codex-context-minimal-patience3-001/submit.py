import json
import sys
from evaluate import ROOT, digest

def eligible(meta):
    return (meta['status'] == 'completed' and meta['panel'] == 'basic_20'
            and meta['seed'] == 111 and meta['timeout_seconds'] == 600)

if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('Usage: python submit.py EVALUATION_ID')
    records = []
    for path in (ROOT / 'exploration/evaluations').glob('*/result.json'):
        meta = json.loads(path.read_text())
        if eligible(meta):
            records.append((meta, path.with_name('policy.py')))
    for meta, policy in records:
        if meta['evaluation_id'] != sys.argv[1]:
            continue
        if digest(policy) != meta['policy_sha256']:
            raise SystemExit('Snapshot hash mismatch')
        (ROOT / 'final/policy.py').write_bytes(policy.read_bytes())
        (ROOT / 'final/evaluation_id.txt').write_text(sys.argv[1] + '\n')
        print('Saved', sys.argv[1])
        break
    else:
        raise SystemExit('No eligible full-panel result for that ID')
