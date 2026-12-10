"""Create a separately identified run from a completed generation checkpoint.

The source run is read under its lock and never modified. Budgets, population
management, cached evaluations and the existing RNG states are retained.
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiment_store import (ManagedRun, RunLock, atomic_json, commit_checkpoint,
    inventory, read_json, sha256, verify_events, verify_run, environment_record, panel_fingerprint, source_files)


def clone_branch(source: Path, generation: int, destination: Path, *,
                 code_policy: str = "strict", max_iters: int | None = None,
                 max_api_calls: int | None = None,
                 evaluation_timeout_seconds: float | None = None,
                 stream: bool | None = None, llm_concurrency: int | None = None,
                 eval_concurrency: int | None = None, adapt_concurrency: int | None = None,
                 include_later_llm_calls: bool = False) -> Path:
    source, destination = source.resolve(), destination.resolve()
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError("source and destination must be separate run directories")
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"branch directory is not empty: {destination}")
    if generation < 0 or code_policy not in {"strict", "record-current"}:
        raise ValueError("invalid generation or code policy")
    with RunLock(source):
        report = verify_run(source)
        if not report["ok"]:
            raise ValueError(f"source failed verification: {report['errors']}")
        manifest = read_json(source / "manifest.json")
        events = verify_events(source)
        if code_policy == "strict":
            ManagedRun(source).verify_inputs_and_code()
        else:
            # Data and numerical environment still have to match. Only the
            # executable-source migration is permitted, and is recorded below.
            recorded_env = read_json(source / "provenance/environment.json")
            current_env = environment_record()
            if recorded_env["python"].split()[0] != current_env["python"].split()[0]:
                raise ValueError("Python version differs from the parent")
            for package in ("numpy", "scipy", "pandas", "coptpy", "requests", "scikit-learn", "cvxpy", "openai"):
                if recorded_env["packages"].get(package) != current_env["packages"].get(package):
                    raise ValueError(f"package differs from parent: {package}")
            inputs = read_json(source / "inputs.json")
            for label, recorded in inputs["panels"].items():
                if panel_fingerprint(source / "inputs" / label) != recorded:
                    raise ValueError(f"parent input snapshot changed: {label}")
            if inputs.get("initial_rules_sha256") != sha256(source / "rules.md"):
                raise ValueError("parent rules changed")
        commit_events = [e for e in events
                   if e["type"] == "checkpoint_committed"
                   and e["payload"]["phase"] == "generation_complete"
                   and e["payload"]["iteration"] == generation]
        if not commit_events:
            raise ValueError(f"no completed checkpoint at generation {generation}")
        selected_event = commit_events[-1]
        chosen = selected_event["payload"]
        state = copy.deepcopy(read_json(source / chosen["path"]))
        if sha256(source / chosen["path"]) != chosen["sha256"]:
            raise ValueError("selected checkpoint changed")
        arguments = copy.deepcopy(manifest["arguments"])
        arguments.update(output_dir=str(destination), resume=False,
                         max_iters=state["config"]["max_iters"] if max_iters is None else max_iters,
                         max_api_calls=state["config"]["max_api_calls"] if max_api_calls is None else max_api_calls)
        if evaluation_timeout_seconds is not None:
            if evaluation_timeout_seconds <= 0:
                raise ValueError('evaluation timeout must be positive')
            arguments['evaluation_timeout_seconds'] = float(evaluation_timeout_seconds)
        for name, value in (("stream", stream), ("llm_concurrency", llm_concurrency),
                            ("eval_concurrency", eval_concurrency), ("adapt_concurrency", adapt_concurrency)):
            if value is not None:
                if name != 'stream' and value < 1:
                    raise ValueError(f'{name} must be positive')
                arguments[name] = value
        source_calls = [int(p.name.split('_', 1)[0]) for p in (source / 'llm_raw').iterdir()
                        if p.is_dir() and p.name.split('_', 1)[0].isdigit()]
        call_limit = max([state['api_calls'], *source_calls]) if include_later_llm_calls else state['api_calls']
        if arguments['max_api_calls'] < call_limit:
            raise ValueError('branch API budget cannot be below already reserved calls')
        if arguments['max_iters'] < generation or arguments['max_api_calls'] < state['api_calls']:
            raise ValueError('branch limits cannot precede its checkpoint or spent calls')
        current_code = {str(p.relative_to(ROOT)):sha256(p) for p in source_files()}
        code_delta = {name: {"parent_sha256": manifest['code_sha256'].get(name),
                            "branch_sha256": current_code.get(name)}
                      for name in sorted(set(manifest['code_sha256']) | set(current_code))
                      if manifest['code_sha256'].get(name) != current_code.get(name)}
        parent = {"run_id": manifest["run_id"], "run_dir": str(source),
                  "manifest_sha256": sha256(source / "manifest.json"),
                  "checkpoint": chosen, "generation": generation,
                  "checkpoint_event_seq": selected_event['seq'],
                  "code_policy": code_policy, "code_delta": code_delta,
                  "source_inputs_sha256": sha256(source/'inputs.json'),
                  "included_llm_calls_through": call_limit,
                  "runtime_overrides": {k: arguments[k] for k, v in
                      (("stream", stream), ("llm_concurrency", llm_concurrency),
                       ("eval_concurrency", eval_concurrency), ("adapt_concurrency", adapt_concurrency)) if v is not None}}
        with RunLock(destination):
            store = ManagedRun(destination)
            store.initialize(arguments, metadata={**manifest["metadata"], "parent": parent})
            store.start({"operation": "clone_branch", "parent": parent})
            try:
                for name in ("inputs",):
                    if (source / name).is_dir():
                        shutil.copytree(source / name, destination / name)
                for relative, expected in state["runtime_state"].get("presolve_cache_sha256", {}).items():
                    if sha256(source / relative) != expected:
                        raise ValueError(f"source checkpoint cache changed: {relative}")
                    target = destination / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source / relative, target)
                for name in ("inputs.json", "rules.md"):
                    shutil.copyfile(source / name, destination / name)
                input_record = read_json(destination/'inputs.json')
                input_record['code_sha256'] = read_json(destination/'manifest.json')['code_sha256']
                atomic_json(destination/'inputs.json', input_record)
                limit = state["runtime_state"]["ids_next"]
                for directory in (source / "individuals").iterdir():
                    if directory.is_dir() and directory.name.isdigit() and int(directory.name) <= limit:
                        shutil.copytree(directory, destination / "individuals" / directory.name)
                for directory in (source / "llm_raw").iterdir():
                    if directory.is_dir() and int(directory.name.split("_", 1)[0]) <= call_limit:
                        shutil.copytree(directory, destination / "llm_raw" / directory.name)
                (destination / "individuals").mkdir(exist_ok=True)
                (destination / "llm_raw").mkdir(exist_ok=True)
                # Do not copy later-generation diagnostic views into a branch.
                # Keep only the immutable event prefix and selected checkpoint.
                evidence = destination/'parent_evidence'
                evidence.mkdir()
                shutil.copyfile(source/chosen['path'], evidence/'checkpoint.json')
                shutil.copyfile(source/'manifest.json', evidence/'manifest.json')
                with (evidence/'events.jsonl').open('x') as stream:
                    for line in (source/'events.jsonl').read_text().splitlines():
                        event = json.loads(line)
                        if event['seq'] <= selected_event['seq']:
                            stream.write(line+'\n')
                population_ids = {ind['id'] for ind in state['population']}
                for directory in (destination/'individuals').glob('*'):
                    if directory.is_dir() and int(directory.name) not in population_ids:
                        # Historical code/evaluation evidence is immutable;
                        # mutable later tag views are not checkpoint evidence.
                        for name in ('human_tags.json', 'consistency_tags.json'):
                            if (directory/name).exists():
                                (directory/name).unlink()
                        meta_path = directory/'result.json'
                        if meta_path.exists():
                            meta = read_json(meta_path)
                            meta['human_tags'] = []
                            meta['consistency_tags'] = []
                            meta['ancestral_view_only'] = True
                            atomic_json(meta_path, meta)
                # Population metadata must reflect the selected generation,
                # rather than later tag updates in the source run's views.
                for ind in state["population"]:
                    directory = destination / "individuals" / f"{ind['id']:05d}"
                    meta = read_json(directory / "result.json")
                    meta.update({k: v for k, v in ind.items() if k not in {"presolve_code", "dispatch_code"}})
                    atomic_json(directory / "result.json", meta)
                    from static.src.utils.human_tags import write_individual_tags
                    from static.src.utils.consistency_tags import write_individual_consistency_tags
                    write_individual_tags(directory, ind.get("human_tags", []))
                    write_individual_consistency_tags(directory, ind.get("consistency_tags", []))
                atomic_json(destination / "parent.json", parent, exclusive=True)
                store.events.append("inputs_snapshotted", sha256=sha256(destination / "inputs.json"),
                                    panels=read_json(destination / "inputs.json")["panels"])
                state["config"]["checkpoint_dir"] = str(destination)
                state["config"]["rules_path"] = str(destination / "rules.md")
                state['config']['max_iters'] = arguments['max_iters']
                state['config']['max_api_calls'] = arguments['max_api_calls']
                state['config']['evaluation_timeout_seconds'] = arguments['evaluation_timeout_seconds']
                for name in ('stream', 'llm_concurrency', 'eval_concurrency', 'adapt_concurrency'):
                    state['config'][name] = arguments[name]
                commit_checkpoint(destination, state)
                store.events.append("run_branched", parent=parent)
                store.finish("ready", parent=parent)
            except BaseException as exc:
                store.finish("failed", error=str(exc))
                raise
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--generation", type=int, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--code-policy", choices=["strict", "record-current"], default="strict")
    parser.add_argument("--evaluation-timeout-seconds", type=float, default=None,
                        help="Optional positive timeout override recorded in the new branch")
    parser.add_argument('--stream', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--llm-concurrency', type=int)
    parser.add_argument('--eval-concurrency', type=int)
    parser.add_argument('--adapt-concurrency', type=int)
    parser.add_argument('--include-later-llm-calls', action='store_true',
                        help='Carry forward all API calls reserved after the selected checkpoint')
    args = parser.parse_args(argv)
    print(clone_branch(args.source_run, args.generation, args.destination,
                       code_policy=args.code_policy,
                       evaluation_timeout_seconds=args.evaluation_timeout_seconds,
                       stream=args.stream, llm_concurrency=args.llm_concurrency,
                       eval_concurrency=args.eval_concurrency, adapt_concurrency=args.adapt_concurrency,
                       include_later_llm_calls=args.include_later_llm_calls))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
