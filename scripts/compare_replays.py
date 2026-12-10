"""Export aligned training trajectories of a prepared replay comparison."""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiment_store import atomic_json, read_json, verify_events, sha256, utc_now


def trajectory(root, start):
    complete = {}
    for event in verify_events(root):
        if event['type'] != 'checkpoint_committed':
            continue
        c = event['payload']
        if c['phase'] != 'generation_complete' or c['iteration'] < start:
            continue
        path = root/c['path']
        if sha256(path) != c['sha256']:
            raise ValueError('checkpoint digest changed')
        state = read_json(path)
        valid = [i for i in state['population'] if i.get('result') and isinstance(i['result'].get('cost_real'), (int, float))
                 and math.isfinite(i['result']['cost_real'])]
        if not valid:
            raise ValueError('complete generation has no finite population member')
        best = min(valid, key=lambda i: (i['result']['cost_real'], i['id']))
        complete[c['iteration']] = dict(generation=c['iteration'],
            best_training_cost=best['result']['cost_real'], best_id=best['id'],
            api_calls=state['api_calls'], checkpoint=c['path'], checkpoint_sha256=c['sha256'])
    return complete


def compare(root):
    root = root.resolve()
    plan = read_json(root/'plan.json')
    rows, data, code = [], {}, None
    for arm in plan['arms']:
        run = Path(arm['run_dir'])
        parent = read_json(run/'parent.json')
        if parent['checkpoint']['sha256'] != plan['anchor_checkpoint']['sha256']:
            raise ValueError('arms do not share the same exact anchor')
        current_code = read_json(run/'manifest.json')['code_sha256']
        if code is not None and current_code != code:
            raise ValueError('arms were prepared under different source revisions')
        code = current_code
        data[arm['name']] = trajectory(run, plan['generation'])
    reference = data[plan['reference_arm']]
    for arm in plan['arms']:
        name = arm['name']
        for generation, row in sorted(data[name].items()):
            baseline = reference.get(generation)
            rows.append(dict(arm=name, **row, continuation_generations=generation-plan['generation'],
                additional_api_calls=row['api_calls']-data[name][plan['generation']]['api_calls'],
                reference_cost=baseline['best_training_cost'] if baseline else None,
                cost_delta_vs_reference=row['best_training_cost']-baseline['best_training_cost'] if baseline else None))
    with (root/'trajectories.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ['arm', 'generation'])
        writer.writeheader(); writer.writerows(rows)
    report = dict(created_at=utc_now(), generation=plan['generation'],
        source_run=plan['source_run'], anchor_checkpoint=plan['anchor_checkpoint'],
        reference_arm=plan['reference_arm'], metric='training mean cost; lower is better',
        note='No held-out data read. Align by generation; API-call usage is reported separately. Pending arms are not outcomes.',
        statuses={a['name']:read_json(Path(a['run_dir'])/'status.json')['state'] for a in plan['arms']}, rows=rows)
    atomic_json(root/'comparison.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('comparison', type=Path)
    args = parser.parse_args()
    report = compare(args.comparison)
    print(f'Wrote {len(report["rows"])} generation rows; no simulation or model call.')


if __name__ == '__main__':
    main()
