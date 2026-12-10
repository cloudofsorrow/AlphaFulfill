"""Runner for v7 bounded-channel presolve/dispatch evolution (t-aware dispatch + v4-style guided presolve prompt)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import sys
import traceback
import uuid
from urllib.parse import urlsplit, urlunsplit
from datetime import datetime
from pathlib import Path

import numpy as np

from static.src.config import CONFIG
from static.src.evolve_v7.baselines import (
    DLP_PRESOLVE,
    DLP_ROUNDING_DISPATCH,
    SCORE_DISPATCH,
    SIMPLE_PRESOLVE,
)
from static.src.evolve_v7.eoh.evolution import BoundedChannelEoHEngine, V4EoHConfig
from static.src.scenarios.jasin_sinha import Instance, make_instance
from solver_backend import solver_name
from experiment_store import (ManagedRun, RunLock, atomic_json, capture_console,
    snapshot_panel, assert_disjoint, read_json, sha256, utc_now, inventory, recover_journal_tail, verify_events)


def _load_instances_from_dir(instance_dir: Path) -> list[Instance]:
    instances: list[Instance] = []
    for subdir in sorted(instance_dir.iterdir()):
        if not subdir.is_dir():
            continue
        if not (subdir / "meta.json").exists():
            continue
        instances.append(Instance.load(subdir))
    if not instances:
        raise ValueError(f"No instances found in {instance_dir}")
    return instances


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run v7 bounded-channel EoH")
    parser.add_argument("--train-instances-dir", type=str, default=None)
    parser.add_argument("--val-instances-dir", type=str, default=None)
    parser.add_argument("--n-instances", type=int, default=2)
    parser.add_argument("--n-regions", type=int, default=4)
    parser.add_argument("--n-facilities", type=int, default=3)
    parser.add_argument("--n-items", type=int, default=6)
    parser.add_argument("--theta", type=int, default=5)
    parser.add_argument("--seed-start", type=int, default=4000)
    parser.add_argument(
        "--evolution-seed",
        type=int,
        default=None,
        help="Seed for evolutionary parent selection and other search randomness; "
             "does not change the training panel or evaluation seeds.",
    )
    parser.add_argument("--pop-size", type=int, default=6)
    parser.add_argument(
        "--n-presolve-init",
        type=int,
        default=4,
        help="Number of single-solution LLM presolve initialization calls",
    )
    parser.add_argument(
        "--min-presolve-methods",
        type=int,
        default=None,
        help="Minimum number of distinct presolve methods to maintain in the population "
        "(default: n-presolve-init; 0 disables diversity enforcement)",
    )
    parser.add_argument(
        "--presolve-init-guidance",
        choices=["guided", "free"],
        default="guided",
        help="Init prompt version: 'guided' assigns each init call one direction "
        "from the OR idea list (rotating); 'free' gives no method guidance at all",
    )
    parser.add_argument("--max-iters", type=int, default=5)
    parser.add_argument("--max-api-calls", type=int, default=30)
    parser.add_argument(
        "--min-random-info-gain",
        type=float,
        default=0.005,
        help="Minimum relative random-gap required to keep a presolve (initial threshold)",
    )
    parser.add_argument(
        "--random-info-gain-growth",
        type=float,
        default=0.001,
        help="How much the required random-gap threshold grows per adaptation attempt",
    )
    parser.add_argument(
        "--presolve-offspring",
        type=int,
        default=4,
        help="Number of independent presolve mutations per generation",
    )
    parser.add_argument(
        "--dispatch-offspring",
        "--dispatch-iters",
        dest="dispatch_offspring",
        type=int,
        default=4,
        help="Number of fixed-presolve dispatch-only mutations per generation",
    )
    parser.add_argument(
        "--dispatch-adapt-batch-size",
        type=int,
        default=4,
        help="Number of independent dispatch adapters generated/evaluated in one "
        "parallel batch for each new presolve (this batch IS the whole adaptation)",
    )
    parser.add_argument(
        "--adapt-concurrency",
        type=int,
        default=4,
        help="Number of presolve groups adapted concurrently (v6+)",
    )
    parser.add_argument("--llm-concurrency", type=int, default=8)
    parser.add_argument("--eval-concurrency", type=int, default=4)
    parser.add_argument("--elite-size", type=int, default=2)
    parser.add_argument(
        "--select-objectives",
        type=str,
        default="cost",
        help="Comma-separated survivor-selection objectives (any of: cost, "
        "dispatch_time, presolve_time). Default 'cost' = legacy single-objective. "
        "With extra objectives and --select-tol > 0, survivors after elite "
        "protection are filled by fuzzy Pareto fronts: cost may regress within "
        "tol when secondary objectives clearly improve.",
    )
    parser.add_argument(
        "--select-tol",
        type=float,
        default=0.0,
        help="Fuzzy dominance tolerance for multi-objective selection (0 = off)",
    )
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=[101])
    parser.add_argument("--evaluation-timeout-seconds", type=float, default=600.0,
                        help="Hard wall-clock limit for one complete individual evaluation (default: 600 s)")
    parser.add_argument("--early-stop-patience", type=int, default=3)
    parser.add_argument("--early-stop-min-iters", type=int, default=3)
    parser.add_argument("--early-stop-tol", type=float, default=1e-6)
    parser.add_argument(
        "--early-stop-relative-tol",
        type=float,
        default=0.0,
        help="Minimum relative validation-cost reduction counted as an improvement "
             "(0 keeps the legacy absolute-only rule)",
    )
    parser.add_argument("--disable-early-stopping", action="store_true")
    parser.add_argument("--dlp", action="store_true", help="Compute optional DLP regret diagnostics")
    parser.add_argument(
        "--lp-solver", choices=["copt"], default=None,
        help="LP backend: COPT (the only supported backend)",
    )
    parser.add_argument(
        "--dlp-baseline",
        action="store_true",
        help="Use the optional trusted DLP pair as the initial baseline",
    )
    parser.add_argument("--backend", choices=["api", "vllm"], default="api")
    parser.add_argument("--model", type=str, default="deepseek-v4-pro")
    parser.add_argument(
        "--checker-model",
        type=str,
        default="gpt-6.1-sol",
        help="Independent model for the post-generation consistency checker "
        "(temperature 0; does not consume the evolution API-call budget)",
    )
    parser.add_argument(
        "--disable-consistency-checker",
        action="store_true",
        help="Skip the per-generation intent-vs-implementation consistency check",
    )
    parser.add_argument(
        "--checker-batch-size",
        type=int,
        default=16,
        help="Max individuals per consistency-check request; multiple batches run concurrently "
             "(capped at 16)",
    )
    parser.add_argument(
        "--checker-repair",
        action="store_true",
        help="Enable the repair stage for inconsistent individuals (reserved; not implemented yet)",
    )
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--max-tokens", type=int, default=80000)
    parser.add_argument("--llm-timeout-seconds", type=float, default=600.0)
    parser.add_argument(
        "--llm-max-retries",
        type=int,
        default=None,
        help="HTTP/empty-stream attempts per LLM call (default: 10; --llm-smoke: 5)",
    )
    parser.add_argument(
        "--reasoning-effort", choices=["low", "medium", "high", "max"], default=None,
        help="Reasoning level (default: low for gpt-5.5, high for other models)",
    )
    parser.add_argument(
        "--thinking-budget",
        type=int,
        default=16000,
        help="Enable Anthropic extended thinking for Claude models with this token budget (0 to disable)",
    )
    parser.add_argument(
        "--stream",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Stream LLM requests (default: on for gpt-5.5/DeepSeek; off otherwise)",
    )
    parser.add_argument(
        "--max-helpers", type=int, default=None,
        help="Optional cap on top-level helper functions/classes; omitted disables the cap.",
    )
    parser.add_argument("--usage-gate", action="store_true")
    parser.add_argument(
        "--presolve-dispatch-context",
        choices=["none", "contract", "code"],
        default="contract",
        help="Dispatch-stage visibility in presolve prompts: 'none' = metrics only, "
        "'contract' = dispatch behavior summary (default), "
        "'code' = summary plus the currently paired dispatch code",
    )
    parser.add_argument("--run-name", type=str, default="v7_bounded_channel")
    parser.add_argument(
        "--rules",
        type=str,
        default=None,
        help="Hard-rule list injected into every generation prompt. Default: the "
        "run's own <run_dir>/rules.md, copied from rules_base.md on first run",
    )
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--run-kind", choices=["pilot", "formal"], default="pilot")
    parser.add_argument("--experiment", default="01-capability/R-backbone-portability")
    parser.add_argument("--arm", default="v7")
    parser.add_argument("--replicate", default="001")
    parser.add_argument("--resume", action="store_true", help="Resume from the latest checkpoint in --output-dir if available")
    parser.add_argument("--smoke", action="store_true", help="Run baseline-only smoke test without LLM calls")
    parser.add_argument("--llm-smoke", action="store_true", help="Run a tiny API-backed LLM smoke test")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)
    if args.resume:
        if not args.output_dir:
            raise SystemExit("--resume requires --output-dir")
        manifest_path = Path(args.output_dir).resolve() / "manifest.json"
        if not manifest_path.is_file():
            raise SystemExit("legacy run: inspect/export it; managed resume requires manifest.json")
        original = read_json(manifest_path)["arguments"]
        with RunLock(manifest_path.parent):
            recover_journal_tail(manifest_path.parent)
            previous_arguments = [event["payload"]["arguments"] for event in verify_events(manifest_path.parent)
                                  if event["type"] == "attempt_started"]
        supplied = {token.split("=", 1)[0].removeprefix("--").replace("-", "_")
                    for token in argv if token.startswith("--")}
        supplied |= {name.removeprefix("no_") for name in list(supplied)}
        if "dispatch_iters" in supplied:
            supplied.add("dispatch_offspring")
        allowed = {"resume", "output_dir", "max_iters", "max_api_calls"}
        for name, value in original.items():
            if name in allowed:
                if name in {"max_iters", "max_api_calls"}:
                    limit = max([value, *[a.get(name, value) for a in previous_arguments]])
                    if name not in supplied:
                        setattr(args, name, limit)
                    elif getattr(args, name) < limit:
                        raise SystemExit(f"--{name.replace('_', '-')} cannot decrease on resume")
                continue
            if name in supplied and getattr(args, name) != value:
                raise SystemExit(f"resume cannot change {name}; original value: {value!r}")
            setattr(args, name, value)
    checkpoint_dir = _resolve_output_dir(args)
    with RunLock(checkpoint_dir):
        store = ManagedRun(checkpoint_dir)
        if args.resume:
            recover_journal_tail(checkpoint_dir)
            store.verify_inputs_and_code()
        else:
            _apply_evolution_seed(args.evolution_seed)
            # Resolve runtime defaults before recording the effective invocation.
            if args.reasoning_effort is None:
                args.reasoning_effort = "low" if args.model.lower().startswith("gpt-5.5") else "high"
            if args.stream is None:
                args.stream = args.model.lower().startswith(("gpt-5.5", "deepseek"))
            if args.llm_max_retries is None:
                args.llm_max_retries = 5 if args.llm_smoke else 10
            if args.smoke:
                args.max_api_calls = 0
                args.n_presolve_init = 0
                args.max_iters = 0
                args.dispatch_adapt_batch_size = 1
                args.eval_seeds = [101]
                args.disable_consistency_checker = True
            elif args.llm_smoke:
                args.n_presolve_init = 1
                args.max_iters = 0
                args.max_api_calls = min(args.max_api_calls, 2)
                args.dispatch_adapt_batch_size = 1
                args.eval_seeds = [101]
                args.disable_consistency_checker = True
            if args.min_presolve_methods is None:
                args.min_presolve_methods = args.n_presolve_init
            args.lp_solver = solver_name(args.lp_solver)
            store.initialize(dict(vars(args)), metadata={"experiment": args.experiment,
                "arm": args.arm, "replicate": args.replicate, "run_kind": args.run_kind})
        store.start(vars(args), resume=args.resume)
        try:
            with capture_console(store.attempt / "console.log"):
                result = _execute(args, checkpoint_dir, store)
            from scripts.audit_run import audit
            atomic_json(checkpoint_dir / "audit.json", audit(checkpoint_dir))
            store.finish("completed")
            return result
        except BaseException as exc:
            with (store.attempt / "console.log").open("a", encoding="utf-8") as stream:
                traceback.print_exc(file=stream)
            from scripts.audit_run import audit
            try:
                atomic_json(checkpoint_dir / "audit.json", audit(checkpoint_dir))
            except Exception:
                pass
            store.finish("interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                         error=f"{type(exc).__name__}: {exc}")
            raise


def _execute(args: argparse.Namespace, checkpoint_dir: Path, store: ManagedRun) -> int:
    if args.max_iters < 0 or args.max_api_calls < 0 or args.pop_size < 1:
        raise ValueError("iteration/call budgets must be nonnegative; population size must be positive")
    if args.early_stop_patience is not None and args.early_stop_patience < 1:
        raise ValueError("--early-stop-patience must be positive")
    if args.early_stop_min_iters < 0 or args.early_stop_tol < 0 or args.early_stop_relative_tol < 0:
        raise ValueError("early-stop iteration and tolerance values must be nonnegative")
    if len(args.eval_seeds) != len(set(args.eval_seeds)):
        raise ValueError("evaluation seeds must be distinct")
    if args.run_kind == "formal" and not args.train_instances_dir:
        raise ValueError("formal runs require an explicit training panel directory")
    os.environ["FULFILLMENT_LP_SOLVER"] = solver_name(args.lp_solver)
    if args.reasoning_effort is None:
        args.reasoning_effort = "low" if args.model.lower().startswith("gpt-5.5") else "high"
    if args.stream is None:
        args.stream = args.model.lower().startswith(("gpt-5.5", "deepseek"))

    if args.smoke:
        args.max_api_calls = 0
        args.n_presolve_init = 0
        args.max_iters = 0
        args.dispatch_adapt_batch_size = 1
        args.eval_seeds = [101]
        args.disable_consistency_checker = True  # smoke must not call any LLM

    if args.llm_smoke:
        args.n_presolve_init = 1
        args.max_iters = 0
        args.max_api_calls = min(args.max_api_calls, 2)
        args.dispatch_adapt_batch_size = 1
        args.eval_seeds = [101]
        args.disable_consistency_checker = True  # keep the smoke path minimal

    if args.llm_max_retries is None:
        args.llm_max_retries = 5 if args.llm_smoke else 10
    if args.llm_max_retries < 1:
        raise SystemExit("--llm-max-retries must be at least 1")

    if not args.smoke and args.backend == "api":
        for label, model in (("main", args.model), ("checker", args.checker_model)):
            if label == "checker" and args.disable_consistency_checker:
                continue
            if not model:
                raise SystemExit(f"{label} model is empty; pass --model / --checker-model")
            route = CONFIG.deepseek if model.lower().startswith("deepseek") else CONFIG.api
            route_name = "deepseek" if model.lower().startswith("deepseek") else "api"
            if not route.url or not route.api_key:
                raise SystemExit(
                    f"{label} model {model!r} uses CONFIG.{route_name}, but its URL/key is missing; "
                    "check standard/static/src/config.py or matching LLM_* environment variables"
                )

    # Default diversity target matches the number of initial presolves.
    if args.min_presolve_methods is None:
        args.min_presolve_methods = args.n_presolve_init

    rules_path = _resolve_rules_path(args, checkpoint_dir)
    def endpoint_for(model):
        if args.backend == "vllm":
            url = CONFIG.vllm.base_url or "http://localhost:8000/v1"
        else:
            route = CONFIG.deepseek if model.lower().startswith("deepseek") else CONFIG.api
            url = route.url
        parsed = urlsplit(url)
        return urlunsplit((parsed.scheme, parsed.netloc.rsplit("@", 1)[-1], parsed.path, "", ""))
    endpoints = {"main": endpoint_for(args.model)}
    if not args.disable_consistency_checker:
        endpoints["checker"] = endpoint_for(args.checker_model)
    if args.resume and not args.smoke:
        recorded = read_json(checkpoint_dir / "inputs.json").get("endpoints")
        if recorded != endpoints:
            raise ValueError("API endpoints differ from launch; restore the original routing for resume")
    if not args.resume:
        input_root = checkpoint_dir / "inputs"
        input_root.mkdir()
        panels = {"train": snapshot_panel(
            Path(args.train_instances_dir) if args.train_instances_dir else None,
            input_root / "train", _load_training_instances(args))}
        if args.val_instances_dir:
            panels["validation"] = snapshot_panel(Path(args.val_instances_dir), input_root / "validation")
            assert_disjoint(input_root / "train", input_root / "validation")
        input_record = {
            "lp_solver": solver_name(), "endpoints": endpoints,
            "train_source": str(Path(args.train_instances_dir).resolve()) if args.train_instances_dir else "generated_in_memory",
            "validation_source": str(Path(args.val_instances_dir).resolve()) if args.val_instances_dir else None,
            "eval_seeds": args.eval_seeds, "panels": panels,
            "code_sha256": read_json(checkpoint_dir / "manifest.json")["code_sha256"],
            "initial_rules_sha256": sha256(rules_path) if rules_path else None,
        }
        atomic_json(checkpoint_dir / "inputs.json", input_record, exclusive=True)
        store.events.append("inputs_snapshotted", sha256=sha256(checkpoint_dir / "inputs.json"), panels=panels)
    instances = _load_instances_from_dir(checkpoint_dir / "inputs" / "train")
    validation_dir = checkpoint_dir / "inputs" / "validation"
    val_instances = _load_instances_from_dir(validation_dir) if validation_dir.is_dir() else []
    dlp_costs = _compute_dlp_costs(instances) if args.dlp else {}
    val_dlp_costs = _compute_dlp_costs(val_instances) if args.dlp else {}
    cfg = V4EoHConfig(
        pop_size=args.pop_size,
        n_presolve_init=args.n_presolve_init,
        min_presolve_methods=args.min_presolve_methods,
        presolve_init_guidance=args.presolve_init_guidance,
        max_iters=args.max_iters,
        max_api_calls=args.max_api_calls,
        dispatch_adapt_batch_size=args.dispatch_adapt_batch_size,
        adapt_concurrency=args.adapt_concurrency,
        min_random_info_gain=args.min_random_info_gain,
        random_info_gain_growth=args.random_info_gain_growth,
        presolve_offspring=args.presolve_offspring,
        dispatch_offspring=args.dispatch_offspring,
        llm_concurrency=args.llm_concurrency,
        eval_concurrency=args.eval_concurrency,
        elite_size=args.elite_size,
        select_objectives=tuple(
            name.strip() for name in args.select_objectives.split(",") if name.strip()
        ),
        select_tol=args.select_tol,
        eval_seeds=args.eval_seeds,
        evaluation_timeout_seconds=args.evaluation_timeout_seconds,
        early_stop_patience=None if args.disable_early_stopping else args.early_stop_patience,
        early_stop_min_iters=args.early_stop_min_iters,
        early_stop_tol=args.early_stop_tol,
        early_stop_relative_tol=args.early_stop_relative_tol,
        backend=args.backend,
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        llm_timeout_seconds=args.llm_timeout_seconds,
        llm_max_retries=args.llm_max_retries,
        reasoning_effort=args.reasoning_effort,
        thinking_budget=args.thinking_budget,
        stream=args.stream,
        max_helpers=args.max_helpers,
        usage_gate=args.usage_gate,
        dlp_regret_enabled=args.dlp,
        presolve_dispatch_context=args.presolve_dispatch_context,
        consistency_checker_enabled=not args.disable_consistency_checker,
        checker_model=args.checker_model,
        checker_batch_size=args.checker_batch_size,
        checker_repair_enabled=args.checker_repair,
        rules_path=rules_path,
        baseline_name="dlp" if args.dlp_baseline else "simple_non_dlp",
        baseline_presolve_code=DLP_PRESOLVE if args.dlp_baseline else SIMPLE_PRESOLVE,
        baseline_dispatch_code=DLP_ROUNDING_DISPATCH if args.dlp_baseline else SCORE_DISPATCH,
        checkpoint_dir=checkpoint_dir,
        verbose=True,
    )
    known_objectives = {"cost", "dispatch_time", "presolve_time"}
    unknown_objectives = set(cfg.select_objectives) - known_objectives
    if unknown_objectives:
        raise SystemExit(f"unknown --select-objectives: {sorted(unknown_objectives)}")
    print(f"v7 output: {checkpoint_dir}")
    print(f"LLM backend={cfg.backend} model={cfg.model} max_api_calls={cfg.max_api_calls}")
    print(
        f"train_instances={len(instances)} val_instances={len(val_instances)} "
        f"eval_seeds={cfg.eval_seeds}"
    )
    print(f"initial_baseline={'dlp' if args.dlp_baseline else 'simple_non_dlp'}")
    print(f"dlp_regret={'enabled' if args.dlp else 'disabled'}")
    print(
        f"presolve_init={cfg.n_presolve_init} "
        f"min_presolve_methods={cfg.min_presolve_methods}"
    )
    print(
        f"parallelism=llm:{cfg.llm_concurrency} eval:{cfg.eval_concurrency} "
        f"adapt_batch:{cfg.dispatch_adapt_batch_size} adapt_groups:{cfg.adapt_concurrency} "
        f"offspring=presolve:{cfg.presolve_offspring} dispatch:{cfg.dispatch_offspring}"
    )

    engine = BoundedChannelEoHEngine(
        cfg,
        instances,
        val_instances=val_instances,
        dlp_costs=dlp_costs,
        val_dlp_costs=val_dlp_costs,
    )
    if args.resume:
        engine.resume()
    best = engine.run()
    print("\n=== BEST V7 PAIR ===")
    print(f"cost_real={best.result.cost_real:,.2f}")
    print(f"usage_passed={best.result.usage_passed}")
    print(f"IG_random={best.result.ig_random}")
    print(f"IG_shuffled={best.result.ig_shuffled}")
    print(f"regret={best.result.regret}")
    return 0


def _apply_evolution_seed(seed: int | None) -> None:
    """Seed only the evolution process; simulator evaluation seeds stay fixed."""
    if seed is None:
        return
    if seed < 0:
        raise ValueError("--evolution-seed must be nonnegative")
    random.seed(seed)
    np.random.seed(seed)


def _load_training_instances(args: argparse.Namespace) -> list[Instance]:
    if args.train_instances_dir:
        return _load_instances_from_dir(Path(args.train_instances_dir))
    return [
        make_instance(
            n_regions=args.n_regions,
            n_facilities=args.n_facilities,
            n_items=args.n_items,
            theta=args.theta,
            seed=args.seed_start + i,
        )
        for i in range(args.n_instances)
    ]


def _resolve_output_dir(args: argparse.Namespace) -> Path:
    if args.resume and not args.output_dir:
        raise SystemExit("--resume requires the exact existing --output-dir")
    if args.output_dir:
        out = Path(args.output_dir)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
        root = Path(__file__).resolve().parents[3]
        experiment = Path(args.experiment)
        if experiment.is_absolute() or ".." in experiment.parts:
            raise SystemExit("--experiment must be a relative experiment identifier")
        base = root / ("results" if args.run_kind == "formal" else "runs/pilot")
        out = base / experiment / _sanitize_name(args.arm) / _sanitize_name(args.model) / f"{_sanitize_name(args.replicate)}_{timestamp}"
    if args.resume:
        if not (out / "manifest.json").is_file():
            raise SystemExit(f"--resume requires an existing managed run in {out}")
    elif out.exists() and any(out.iterdir()):
        raise SystemExit(f"output directory is not empty: {out}; choose a new run name or use --resume")
    out.mkdir(parents=True, exist_ok=True)
    return out.resolve()


def _resolve_rules_path(args: argparse.Namespace, checkpoint_dir: Path) -> Path | None:
    """Each run keeps its own evolving copy of the hard-rule list.

    Explicit --rules wins; on resume the run's existing rules.md is kept;
    otherwise rules_base.md is copied into the run directory on first run.
    """
    run_rules = checkpoint_dir / "rules.md"
    if args.rules and not args.resume:
        shutil.copyfile(Path(args.rules), run_rules)
        return run_rules
    if run_rules.exists():
        return run_rules
    base = Path(__file__).resolve().parent / "rules_base.md"
    if not base.exists():
        return None
    shutil.copyfile(base, run_rules)
    return run_rules


def _sanitize_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in value)[:80]


def _compute_dlp_costs(instances: list[Instance]) -> dict[int, float]:
    from static.src.base_algorithm.jasin_sinha.dlp import solve_dlp

    costs: dict[int, float] = {}
    for index, inst in enumerate(instances):
        try:
            costs[index] = float(solve_dlp(inst, output_flag=0).optimal_cost)
        except Exception as exc:
            print(f"DLP failed for instance {index}: {exc}")
    return costs


if __name__ == "__main__":
    raise SystemExit(main())
