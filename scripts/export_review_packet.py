"""Export only a selected generation's review material, without later results."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiment_store import RunLock, atomic_json, read_json, sha256, verify_events, verify_run


def export(source, generation, out, *, blind_id):
    source, out = source.resolve(), out.resolve()
    if source == out or source in out.parents or out in source.parents:
        raise ValueError('review export must be separate from the source run')
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('review output must be new or empty')
    with RunLock(source):
        if not verify_run(source)['ok']:
            raise ValueError('source verification failed')
        commits = [e['payload'] for e in verify_events(source) if e['type']=='checkpoint_committed'
                   and e['payload']['phase']=='generation_complete' and e['payload']['iteration']==generation]
        if not commits:
            raise ValueError('no completed checkpoint at requested generation')
        chosen = commits[-1]
        if sha256(source/chosen['path']) != chosen['sha256']:
            raise ValueError('checkpoint checksum mismatch')
        state = read_json(source/chosen['path'])
        population = sorted(state['population'], key=lambda i: (i['result']['cost_real'], i['id']))
        current_audit = next((h for h in reversed(state.get('consistency_history', [])) if h['iteration']==generation), {})
        records = {r.get('individual_id', r.get('id')):r for r in current_audit.get('records', [])}
        selected = list(population[:3])
        flagged = [i for i in population[3:] if any(records.get(i['id'], {}).get(k) is False
                   for k in ('presolve_consistent', 'dispatch_consistent', 'consistent'))]
        selected += flagged[:2]
        packet = out/'packet'
        packet.mkdir(parents=True)
        for ind in selected:
            folder = packet/'candidates'/f'{ind["id"]:05d}'
            folder.mkdir(parents=True)
            for stage in ('presolve', 'dispatch'):
                (folder/(stage+'.py')).write_text(ind[stage+'_code'])
            # No backend/model names, response IDs, LLM prompts or later views.
            safe_audit = {k:v for k,v in records.get(ind['id'], {}).items() if k in {
                'presolve_consistent', 'dispatch_consistent', 'consistent', 'issues',
                'presolve_issues', 'dispatch_issues', 'static_flags'}}
            atomic_json(folder/'review.json', dict(individual_id=ind['id'],
                generation=generation, training_cost=ind['result']['cost_real'],
                human_tags=ind.get('human_tags', []), checker=safe_audit))
        atomic_json(packet/'index.json', dict(blind_id=blind_id, generation=generation,
            candidate_ids=[i['id'] for i in selected],
            instructions='Review only this packet. At most two feedback tags, at most 30 minutes. No future results.'))
        atomic_json(out/'source.private.json', dict(source_run=str(source),
            run_id=read_json(source/'manifest.json')['run_id'], checkpoint=chosen,
            note='Keep outside the reviewer-visible mount; distribute only packet/.'))
    return packet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, required=True)
    parser.add_argument('--generation', type=int, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--blind-id', required=True)
    args = parser.parse_args()
    print(export(args.source_run, args.generation, args.out_dir, blind_id=args.blind_id))


if __name__ == '__main__':
    main()
