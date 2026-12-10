"""Managed free-program ablation. Uses a separate engine, not a V7 mode patch."""
from __future__ import annotations

import argparse
import dataclasses
import shutil
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiment_store import (ManagedRun, RunLock, atomic_json, snapshot_panel,
                              read_json, sha256, recover_journal_tail, verify_events)
from solver_backend import solver_name
from static.src.config import CONFIG
from static.src.evolve_v7.run_eoh_v7 import (parse_args as parse_common, _resolve_output_dir,
                                               _load_instances_from_dir, _apply_evolution_seed)
from static.src.evolve_free.engine import FreePolicyConfig, FreePolicyEngine
from static.src.evolve_free.policy import RULES


def parse_args(argv=None):
    extra = argparse.ArgumentParser(add_help=False)
    extra.add_argument('--initial-candidates', type=int, default=12)
    extra.add_argument('--whole-offspring', type=int, default=8)
    free, remaining = extra.parse_known_args(argv)
    args = parse_common(remaining)
    provided = {t.split('=', 1)[0] for t in remaining if t.startswith('--')}
    if '--experiment' not in provided:
        args.experiment = '02-design/R-two-stage-search'
    if '--arm' not in provided:
        args.arm = 'free-policy-no-human-v1'
    args.initial_candidates = free.initial_candidates
    args.whole_offspring = free.whole_offspring
    if args.val_instances_dir:
        raise ValueError('This ablation uses the agreed train-only protocol')
    if args.usage_gate or args.dlp_baseline or args.checker_repair:
        raise ValueError('usage gate, DLP-specific baseline and checker repair are not free-policy operators')
    if args.initial_candidates < 0 or args.whole_offspring < 1:
        raise ValueError('invalid whole-policy candidate counts')
    return args


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)
    if args.resume:
        if not args.output_dir:
            raise ValueError('resume requires --output-dir')
        original = read_json(Path(args.output_dir)/'manifest.json')['arguments']
        supplied = {t.split('=', 1)[0].removeprefix('--').replace('-', '_') for t in argv if t.startswith('--')}
        supplied |= {k.removeprefix('no_') for k in list(supplied)}
        with RunLock(Path(args.output_dir)):
            prior = [e['payload']['arguments'] for e in verify_events(Path(args.output_dir)) if e['type']=='attempt_started']
        for key, value in original.items():
            if key in {'resume', 'output_dir'}:
                continue
            if key in {'max_iters', 'max_api_calls'}:
                floor = max([value, *[p.get(key, value) for p in prior]])
                if key not in supplied:
                    setattr(args, key, floor)
                elif getattr(args, key) < floor:
                    raise ValueError('resume cannot decrease budget')
            else:
                if key in supplied and getattr(args, key) != value:
                    raise ValueError(f'resume cannot change {key}')
                setattr(args, key, value)
    else:
        args.min_presolve_methods = args.n_presolve_init = 0
        args.presolve_offspring = args.dispatch_offspring = 0
        args.reasoning_effort = args.reasoning_effort or ('low' if args.model.lower().startswith('gpt-5.5') else 'high')
        args.stream = False if args.stream is None else args.stream
        args.llm_max_retries = args.llm_max_retries or 10
        args.lp_solver = solver_name(args.lp_solver)
        if args.smoke:
            args.initial_candidates = args.max_iters = args.max_api_calls = 0
            args.disable_consistency_checker = True
        if args.llm_smoke:
            raise ValueError('Use a separately budgeted pilot; V7 llm-smoke does not describe this arm')
    if not args.train_instances_dir or args.max_iters < 0 or args.max_api_calls < 0:
        raise ValueError('explicit training data and nonnegative budgets are required')
    root = _resolve_output_dir(args)
    with RunLock(root):
        store = ManagedRun(root)
        if args.resume:
            recover_journal_tail(root)
            store.verify_inputs_and_code()
        else:
            _apply_evolution_seed(args.evolution_seed)
            store.initialize(vars(args), metadata=dict(search_mode='free_policy',
                experiment=args.experiment, arm=args.arm, replicate=args.replicate,
                comparison='ablation of the full OR search-design bundle'))
        store.start(vars(args), resume=args.resume)
        try:
            from experiment_store import capture_console
            with capture_console(store.attempt/'console.log'):
                execute(args, root, store)
            store.finish('completed')
        except BaseException as exc:
            with (store.attempt/'console.log').open('a') as f:
                traceback.print_exc(file=f)
            store.finish('interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                         error=f'{type(exc).__name__}: {exc}')
            raise
    return 0


def execute(args, root, store):
    from urllib.parse import urlsplit, urlunsplit
    def endpoint(model):
        route = CONFIG.deepseek if model.lower().startswith('deepseek') else CONFIG.api
        if not args.smoke and not (route.url and route.api_key):
            raise ValueError('API configuration is missing')
        u = urlsplit(route.url)
        return urlunsplit((u.scheme, u.netloc.rsplit('@', 1)[-1], u.path, '', ''))
    endpoints = dict(main=endpoint(args.model))
    if not args.disable_consistency_checker:
        endpoints['checker'] = endpoint(args.checker_model)
    if args.resume:
        if read_json(root/'inputs.json')['endpoints'] != endpoints:
            raise ValueError('resume cannot change endpoints')
    else:
        panel = snapshot_panel(Path(args.train_instances_dir), root/'inputs/train')
        if args.rules:
            shutil.copyfile(args.rules, root/'rules.md')
        else:
            (root/'rules.md').write_text(RULES)
        atomic_json(root/'inputs.json', dict(panels=dict(train=panel), endpoints=endpoints,
            train_source=str(Path(args.train_instances_dir).resolve()), validation_source=None,
            eval_seeds=args.eval_seeds, initial_rules_sha256=sha256(root/'rules.md'),
            code_sha256=read_json(root/'manifest.json')['code_sha256'],
            policy_interface='free-policy-v1', lp_solver=args.lp_solver), exclusive=True)
        store.events.append('inputs_snapshotted', sha256=sha256(root/'inputs.json'), panels=dict(train=panel))
    values = {f.name: getattr(args, f.name) for f in dataclasses.fields(FreePolicyConfig) if hasattr(args, f.name)}
    values.update(checkpoint_dir=root, rules_path=root/'rules.md',
        early_stop_patience=None if args.disable_early_stopping else args.early_stop_patience,
        consistency_checker_enabled=not args.disable_consistency_checker,
        dlp_regret_enabled=args.dlp,
        select_objectives=tuple(args.select_objectives.split(',')))
    cfg = FreePolicyConfig(**values)
    if set(cfg.select_objectives) - {'cost', 'dispatch_time', 'presolve_time'}:
        raise ValueError('unknown selection objective')
    instances = _load_instances_from_dir(root/'inputs/train')
    from static.src.evolve_v7.run_eoh_v7 import _compute_dlp_costs
    engine = FreePolicyEngine(cfg, instances, dlp_costs=_compute_dlp_costs(instances) if args.dlp else None)
    print(f'free-policy output={root} model={cfg.model} initial={cfg.initial_candidates} offspring={cfg.whole_offspring}')
    if args.resume:
        engine.resume()
    best = engine.run()
    print(f'best training mean cost={best.result.cost_real}')


if __name__ == '__main__':
    raise SystemExit(main())
