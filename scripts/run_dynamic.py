"""Run a copied dynamic entry point with portable package paths.

Examples:
    python scripts/run_dynamic.py generate_dynamic_instances --help
    python scripts/run_dynamic.py run_v7_dynamic --help
"""

from __future__ import annotations

import os
import runpy
import sys
import uuid
import shutil
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ALLOWED = {
    "generate_dynamic_instances",
    "run_online_evolve",
    "run_step_change_smoke",
    "run_v7_dynamic",
}


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] not in ALLOWED:
        print("usage: run_dynamic.py <" + "|".join(sorted(ALLOWED)) + "> [arguments]", file=sys.stderr)
        return 2
    name = sys.argv[1]
    script = ROOT / "dynamic" / "scripts" / f"{name}.py"
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "dynamic"))
    if name in {"run_v7_dynamic", "run_online_evolve"}:
        namespace = runpy.run_path(str(script))
        return _managed_dynamic(name, namespace, sys.argv[2:])
    sys.argv = [str(script), *sys.argv[2:]]
    runpy.run_path(str(script), run_name="__main__")
    return 0


def _managed_dynamic(name, namespace, argv):
    from experiment_store import (ManagedRun, RunLock, atomic_json, capture_console,
        sha256, snapshot_panel)
    from src.evolve_2sevolve.experiment import load_instances
    args = namespace["parse_args"](argv)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:8]
    out = (args.output_dir or ROOT / "runs/pilot/04-boundary/R-dynamic-transfer" / name / timestamp).resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"output directory is not empty: {out}")
    with RunLock(out):
        store = ManagedRun(out)
        store.initialize(vars(args), kind=name)
        store.start(vars(args))
        restore = None
        try:
            with capture_console(store.attempt / "console.log"):
                recipe = None
                if name == "run_v7_dynamic" and args.benchmark:
                    from src.scenarios.benchmark import benchmark_recipe, resolve_base_names
                    selected = resolve_base_names(
                        args.base_instances_dir,
                        [n.strip() for n in args.base_instances.split(",")] if args.base_instances else None,
                    )
                    dest = out / "inputs/static_bases"
                    panels = {"static_bases": snapshot_panel(args.base_instances_dir, dest, names=set(selected))}
                    recipe = {**benchmark_recipe(), "base_names": selected, "tiers": args.tiers,
                              "change_seeds": args.change_seeds, "order_seeds": args.seeds}
                    runtime = [*argv, "--output-dir", str(out), "--base-instances-dir", str(dest)]
                else:
                    loaded = load_instances(args.instances_dir, args.instances)
                    dest = out / "inputs/dynamic"
                    panels = {"dynamic": snapshot_panel(args.instances_dir, dest, names={n for n, _ in loaded})}
                    runtime = [*argv, "--output-dir", str(out), "--instances-dir", str(dest)]
                policy_sources = []
                if name == "run_v7_dynamic":
                    from src.evolve_2sevolve import algorithm_adapters as adapters
                    original = adapters.resolve_algorithm
                    frozen = {}
                    for token in (args.algorithms or []):
                        for query in token.split(","):
                            query = query.strip()
                            if not query:
                                continue
                            spec = original(query)
                            if spec.kind == "v7_individual":
                                directory = out / "policies" / str(len(frozen))
                                directory.mkdir(parents=True)
                                for file in ("presolve.py", "dispatch.py"):
                                    shutil.copyfile(Path(spec.ref) / file, directory / file)
                                policy_sources.append({"query": query, "original": asdict(spec), "snapshot": str(directory)})
                                spec = replace(spec, ref=str(directory))
                            frozen[query] = spec
                    adapters.resolve_algorithm = lambda query: frozen[query]
                    restore = lambda: setattr(adapters, "resolve_algorithm", original)
                elif args.run_dir:
                    source = out / "inputs/initial_population"
                    source.mkdir(parents=True)
                    shutil.copyfile(args.run_dir / "summary.json", source / "summary.json")
                    policy_sources.append({"run_dir": str(args.run_dir.resolve()), "summary_sha256": sha256(source / "summary.json")})
                    runtime += ["--run-dir", str(source)]
                input_record = {"panels": panels, "policy_sources": policy_sources}
                if recipe is not None:
                    input_record["benchmark_recipe"] = recipe
                atomic_json(out / "inputs.json", input_record, exclusive=True)
                store.events.append("inputs_snapshotted", sha256=sha256(out / "inputs.json"), panels=panels)
                result = namespace["main"](runtime)
            store.finish("completed" if result in (None, 0) else "failed")
            return result or 0
        except BaseException as exc:
            store.finish("interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=str(exc))
            raise
        finally:
            if restore:
                restore()


if __name__ == "__main__":
    raise SystemExit(main())

