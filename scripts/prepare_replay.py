"""Prepare paired continuation arms from one committed generation; never run them."""
from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiment_store import (RunLock, EventLog, atomic_json, latest_checkpoint,
    commit_checkpoint, read_json, sha256, verify_run, seal_artifacts, utc_now)
from scripts.clone_branch import clone_branch
from static.src.utils.human_tags import HumanTagIndex, normalize_tags, write_individual_tags


def replay_runner(search_mode):
    """Return the immutable-run-compatible continuation entrypoint."""
    if search_mode == 'free_policy':
        return 'free_policy', ROOT/'scripts/run_free_policy.py'
    if search_mode is None:
        return 'v7', ROOT/'scripts/run_v7.py'
    raise ValueError(f'unsupported search mode for feedback replay: {search_mode}')


def validate_spec(spec, population):
    if spec.get('schema_version') != 1 or not isinstance(spec.get('arms'), list) or len(spec['arms']) < 2:
        raise ValueError('a replay comparison requires schema_version=1 and at least two arms')
    ids = {ind['id'] for ind in population}
    names = set()
    for arm in spec['arms']:
        name = arm.get('name', '')
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,80}', name) or name in names:
            raise ValueError('invalid or duplicate arm name')
        names.add(name)
        if arm.get('decision') not in {'keep', 'replace'}:
            raise ValueError('arm decision must be keep or replace')
        targets = arm.get('targets', [])
        if not isinstance(targets, list) or (arm['decision']=='keep' and targets):
            raise ValueError('keep arms cannot replace tags')
        if arm['decision']=='replace' and not targets:
            raise ValueError('replace arms require explicit targets (an empty tags list clears a target)')
        seen = set()
        for target in targets:
            identifier = target.get('individual_id')
            if type(identifier) is not int or identifier not in ids or identifier in seen:
                raise ValueError('target IDs must uniquely name population members at the selected checkpoint')
            seen.add(identifier)
            tags = target.get('tags')
            if not isinstance(tags, list):
                raise ValueError('tags must be a complete replacement list')
            tag_ids = set()
            for tag in tags:
                if not isinstance(tag, dict) or not tag.get('id') or tag['id'] in tag_ids:
                    raise ValueError('tags need unique nonempty IDs')
                tag_ids.add(tag['id'])
                if tag.get('scope', 'both') not in {'presolve', 'dispatch', 'both'}:
                    raise ValueError('invalid feedback scope')
                if not str(tag.get('instruction', '')).strip():
                    raise ValueError('feedback instruction is required')
                if tag.get('status', 'open') not in {'open', 'active'}:
                    raise ValueError('replacement feedback must be active or open')
    if spec.get('reference_arm') not in names:
        raise ValueError('reference_arm must name an arm in this comparison')


def apply_arm(root, arm, reviewer):
    """An append-only human_review with complete before/after tag payloads."""
    with RunLock(root):
        if read_json(root/'status.json')['state'] != 'ready':
            raise ValueError('feedback replacement is only allowed on a fresh, ready branch')
        integrity = verify_run(root)
        if not integrity['ok']:
            raise ValueError(f'branch verification failed: {integrity["errors"]}')
        state, checkpoint = latest_checkpoint(root)
        before = {str(i['id']): copy.deepcopy(i.get('human_tags', [])) for i in state['population']}
        by_id = {i['id']:i for i in state['population']}
        when = utc_now()
        for target in arm.get('targets', []):
            tags = copy.deepcopy(target['tags'])
            for tag in tags:
                tag.setdefault('source', reviewer)
                tag.setdefault('created_at', when)
            by_id[target['individual_id']]['human_tags'] = normalize_tags(tags)
        updates = {str(t['individual_id']):copy.deepcopy(by_id[t['individual_id']]['human_tags'])
                   for t in arm.get('targets', [])}
        previous = copy.deepcopy(state.get('early_stopping', {}))
        history = state.get('validation_history') or []
        anchor = history[-1]['cost'] if history else min(i['result']['cost_real'] for i in state['population'] if i.get('result'))
        state['early_stopping'] = dict(best_cost=anchor, best_objectives={}, iterations_without_improvement=0)
        payload = dict(generation=state['iteration'], reviewer=reviewer,
            decision='no_action' if arm['decision']=='keep' else 'replace',
            candidate_ids=sorted(by_id), checkpoint=str(checkpoint.relative_to(root)),
            arm=arm['name'], recorded_at=when, tag_updates=updates,
            before_tags=before, after_tags={str(i['id']):copy.deepcopy(i.get('human_tags', [])) for i in state['population']},
            early_stopping_reset=dict(previous=previous, anchor_cost=anchor, iterations_without_improvement=0))
        event = EventLog(root).append('human_review', **payload)
        state.setdefault('human_review_rounds', []).append(dict(**payload, event_seq=event['seq'], event_sha256=event['sha256']))
        atomic_json(root/'feedback_change.json', payload, exclusive=True)
        for identifier in updates:
            directory = root/'individuals'/f'{int(identifier):05d}'
            write_individual_tags(directory, updates[identifier])
            meta = read_json(directory/'result.json')
            meta['human_tags'] = updates[identifier]
            atomic_json(directory/'result.json', meta)
        commit_checkpoint(root, state)
        HumanTagIndex.from_population(root, state['population']).save()
        seal_artifacts(root)


def prepare(source, generation, destination, spec, *, code_policy='record-current',
            max_iters=None, max_api_calls=None):
    source, destination = source.resolve(), destination.resolve()
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError('comparison must live outside its parent run')
    # Read and validate before making any branch. clone_branch repeats integrity
    # verification under the parent's exclusive lock for each copy.
    from experiment_store import verify_events
    commits = [e['payload'] for e in verify_events(source) if e['type']=='checkpoint_committed'
               and e['payload']['phase']=='generation_complete' and e['payload']['iteration']==generation]
    if not commits:
        raise ValueError('specified generation has no complete checkpoint')
    anchor = commits[-1]
    state = read_json(source/anchor['path'])
    validate_spec(spec, state['population'])
    parent_manifest = read_json(source/'manifest.json')
    search_mode = parent_manifest.get('metadata', {}).get('search_mode')
    runner, entrypoint = replay_runner(search_mode)
    until = state['config']['max_iters'] if max_iters is None else max_iters
    calls = state['config']['max_api_calls'] if max_api_calls is None else max_api_calls
    if until <= generation or calls <= state['api_calls']:
        raise ValueError('continuation needs a later generation and remaining total API budget; limits are not reset')
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError('comparison output must be new or empty')
    destination.mkdir(parents=True, exist_ok=True)
    atomic_json(destination/'spec.json', spec, exclusive=True)
    plan = dict(schema_version=1, created_at=utc_now(), source_run=str(source),
        source_run_id=parent_manifest['run_id'], generation=generation,
        anchor_checkpoint=anchor, spec_sha256=sha256(destination/'spec.json'),
        code_policy=code_policy, reference_arm=spec['reference_arm'], arms=[])
    atomic_json(destination/'preparation_state.json', dict(state='preparing'))
    try:
        for arm in spec['arms']:
            branch = destination/'branches'/arm['name']
            clone_branch(source, generation, branch, code_policy=code_policy,
                         max_iters=until, max_api_calls=calls)
            parent = read_json(branch/'parent.json')
            if parent['checkpoint']['sha256'] != anchor['sha256']:
                raise ValueError('parent checkpoint changed during preparation')
            apply_arm(branch, arm, spec.get('reviewer', 'replay-spec'))
            plan['arms'].append(dict(name=arm['name'], run_dir=str(branch),
                run_id=read_json(branch/'manifest.json')['run_id'],
                feedback_sha256=sha256(branch/'feedback_change.json'),
                runner=runner,
                argv=[sys.executable, str(entrypoint), '--resume', '--output-dir', str(branch)]))
        # The executable source, data, population, counters and stopping reset
        # must match across all arms; only feedback may differ.
        manifests = [read_json(Path(a['run_dir'])/'manifest.json') for a in plan['arms']]
        if any(m['code_sha256'] != manifests[0]['code_sha256'] for m in manifests):
            raise ValueError('source changed while preparing arms; do not launch this incomplete comparison')
        atomic_json(destination/'plan.json', plan, exclusive=True)
        atomic_json(destination/'preparation_state.json', dict(state='ready', at=utc_now()))
    except BaseException as exc:
        atomic_json(destination/'preparation_state.json', dict(state='failed', error=str(exc), at=utc_now()))
        raise
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, required=True)
    parser.add_argument('--generation', type=int, required=True)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--code-policy', choices=['strict', 'record-current'], default='record-current')
    parser.add_argument('--max-iters', type=int)
    parser.add_argument('--max-api-calls', type=int)
    args = parser.parse_args()
    plan = prepare(args.source_run, args.generation, args.out_dir,
        read_json(args.spec), code_policy=args.code_policy, max_iters=args.max_iters, max_api_calls=args.max_api_calls)
    print(f'Prepared {len(plan["arms"])} arms from completed generation {args.generation}; no experiment launched.')


if __name__ == '__main__':
    main()
