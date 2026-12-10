"""Stage an allowlisted task/data bundle, WITHOUT starting a harness or sandbox."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiment_store import atomic_json, inventory, snapshot_panel, utc_now
from static.src.evolve_free.policy import CONTRACT, RULES
from static.src.evolve_v7.prompts import PROBLEM_DESCRIPTION

REFERENCES = {
    'instance_schema.py': 'static/src/scenarios/jasin_sinha.py',
    'simulator.py': 'static/src/base_algorithm/jasin_sinha/simulator.py',
    'environment_spec.py': 'static/src/evolve_v7/env_spec.py',
}


def prepare(out, train, *, seeds=(111,), max_evaluations=200):
    out, train = out.resolve(), train.resolve()
    if out == train or train in out.parents or out in train.parents:
        raise ValueError('workspace and source panel must be separate')
    if not seeds or len(set(seeds)) != len(seeds) or max_evaluations < 1:
        raise ValueError('distinct nonempty seeds and positive evaluation budget required')
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('harness workspace must be new or empty')
    out.mkdir(parents=True, exist_ok=True)
    (out/'task/reference').mkdir(parents=True)
    for target, source in REFERENCES.items():
        shutil.copyfile(ROOT/source, out/'task/reference'/target)
    panel = snapshot_panel(train, out/'inputs/train')
    (out/'task/TASK.md').write_text(
        '# Fulfillment policy engineering task\n\n' + PROBLEM_DESCRIPTION + '\n' + CONTRACT + '\n' + RULES +
        '\nYou may repeatedly design, submit, evaluate and improve complete policies. '
        'Use only the mounted training data and the trusted evaluation service. '
        'Submit one complete Python module at /work/submissions/<candidate-id>.py. '
        'Keep notes and source under /work. Do not access held-out data, other methods, '
        'credentials, hidden arrival streams, or evaluator internals. '
        'Declare a final candidate before the run ends.\n')
    protocol = dict(policy_interface='dispatch(q,j,S,rng,artifact,t,T) -> dict[item,facility]',
        artifact=None, eval_seeds=list(seeds), fitness='mean cost over every training instance and seed',
        max_candidate_evaluations=max_evaluations, timeout_seconds=300,
        failed_or_invalid_submissions_consume_evaluation_quota=True,
        each_seed_has_fresh_policy_namespace=True,
        no_test_access=True, no_human_feedback=True,
        llm_budget='Must be configured and enforced by the chosen harness/gateway before any run.')
    atomic_json(out/'task/evaluation_protocol.json', protocol, exclusive=True)
    (out/'agent/submissions').mkdir(parents=True)
    (out/'agent/notes').mkdir()
    (out/'trusted/evaluations').mkdir(parents=True)
    (out/'trusted/transcripts').mkdir()
    files = inventory(out/'task')
    manifest = dict(schema_version=1, created_at=utc_now(), state='prepared_not_executed',
        sandbox_status='NOT_ENFORCED: this command only stages files',
        training_panel=panel, source_train_dir=str(train), task_files_sha256=files,
        protocol=protocol, final_submission=None)
    atomic_json(out/'trusted/manifest.json', manifest, exclusive=True)
    atomic_json(out/'sandbox-plan.json', dict(
        status='design_only', mounts=[
            dict(source=str(out/'task'), target='/task', access='read-only'),
            dict(source=str(out/'inputs/train'), target='/task/data/train', access='read-only'),
            dict(source=str(out/'agent'), target='/work', access='read-write')],
        excluded_paths=['project root', 'results', 'runs', 'config.py', 'test panels', 'trusted'],
        policy_worker_network='none', drop_capabilities=True, read_only_rootfs=True,
        resources='CPU/memory/PIDs/wall-time limits must be set in the execution profile',
        model_access='external credential-holding gateway; only its narrow API is reachable by the agent',
        evaluation_access='host service accepts a candidate-relative path + hash; owns quota reservation and metrics',
        before_execution=['Select harness/model/image and token/time budgets',
            'Enforce mount/network/resource restrictions with a container or VM',
            'Use isolated generated-code workers; Python lint and timeout are not security isolation',
            'Capture every agent/tool/model/evaluation call via trusted host services']), exclusive=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--train-dir', type=Path, default=ROOT/'static/data/instances/basic_20')
    parser.add_argument('--eval-seeds', type=int, nargs='+', default=[111])
    parser.add_argument('--max-evaluations', type=int, default=200)
    args = parser.parse_args()
    prepare(args.out_dir, args.train_dir, seeds=args.eval_seeds, max_evaluations=args.max_evaluations)
    print(f'Staged task bundle only: {args.out_dir}; no agent, API, simulator or sandbox started.')


if __name__ == '__main__':
    main()
