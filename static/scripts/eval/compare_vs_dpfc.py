#!/usr/bin/env python3
"""Compare paper baselines and evolved policies on the test_instances suite.

Algorithms:

- ``dpfc``: the paper's DPFC policy (``policies.make_dpfc`` on the DLP
  solution).
- ``amil``: Amil--Makhdoumi--Wei's method LP + acceptance policy. The default
  is nu=0, their best i.i.d. numerical setting; ``--amil-nu 1`` reproduces the
  theoretical Magician setting without adding another displayed algorithm.
- ``ma``: Ma (2023)'s item-facility DLP + DILATE correlated rounding.
- ``v4_405``: individual 00405 from the v4 run
  (``static/runs/v4/deepseek-v4-pro_20260628_165110``), 5-arg dispatch via
  the v4 interface.
- ``v7_best``: individual 00405 from the v7 run
  (``.../deepseek-v4-pro_20260824_095349_guided_g012-g016_checker-gpt-5.5``),
  7-arg dispatch via the v7 interface.
- ``v7_human``: the human-revised variant of v7_best
  (``static/runs/human_added_algorithm/v7_405_revised``), v7 interface.

Part 1: per-instance mean cost and regret (cost / DLP) over the given seeds
-> ``report/regret_vs_dpfc_test_instances.csv``.

Part 2: the full ``eval_algorithm`` metric set for all six algorithms
(v4_405's 5-arg dispatch is adapted to the v7 signature) on ONE instance
(default test_balanced_10r_5f_20i_s2001; --skip-metrics to skip), written to
``report/metrics_test_instances_<instance>.csv``.  DPFC is wrapped as a presolve/dispatch pair whose dispatch computes
the DLP partitions once at import (``inst`` is in the dispatch namespace) —
the per-order rng consumption is identical to ``make_dpfc``, so trajectories
match exactly.

Usage:
    .venv/bin/python static/scripts/eval/compare_vs_dpfc.py \
        [--seeds ...] [--skip-instances ...] [--processes 8] \
        [--amil-nu 0] \
        [--metrics-instance test_balanced_10r_5f_20i_s2001] [--skip-metrics] \
        [--out report/regret_vs_dpfc_test_instances.csv]
"""

from __future__ import annotations

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from static.src.scenarios.jasin_sinha import Instance  # noqa: E402
from static.scripts.eval.eval_algorithm import (  # noqa: E402
    CACHE_ROOT,
    _dlp_costs,
    _load_individual,
    _resolve_instances,
    evaluate_codes,
)

DEFAULT_V7_RUN = REPO_ROOT / "static/runs/v7/deepseek-v4-pro_20260824_095349_guided_g012-g016_checker-gpt-5.5"
DEFAULT_V4_RUN = REPO_ROOT / "static/runs/v4/deepseek-v4-pro_20260628_165110"
DEFAULT_REVISED_DIR = REPO_ROOT / "static/runs/human_added_algorithm/v7_405_revised"
DEFAULT_INSTANCES_DIR = REPO_ROOT / "static/data/test_instances"
# 50 scattered seeds (rng 20260828, sampled from 0..9999 without replacement)
DEFAULT_SEEDS = [
    147, 440, 505, 548, 576, 786, 853, 973, 1306, 1323,
    1353, 1681, 1823, 2013, 2170, 2857, 3573, 3683, 3874, 4522,
    4697, 4848, 4911, 4936, 5309, 5407, 5488, 5508, 5512, 5726,
    6078, 6094, 6102, 6824, 6827, 7071, 7259, 7311, 7533, 7549,
    8388, 8586, 8743, 8777, 8783, 8854, 9515, 9672, 9871, 9957,
]
DEFAULT_METRICS_INSTANCE = "test_balanced_10r_5f_20i_s2001"

ALGOS = ["dpfc", "amil", "ma", "v4_405", "v7_best", "v7_human"]

# DPFC as a v7 presolve/dispatch pair (for the metric set).  The partitions
# are computed once at dispatch-import time; per order it draws exactly one
# rng.random() like policies.make_dpfc, so results are bit-identical.
DPFC_PRESOLVE_CODE = '''\
def presolve(inst):
    return Artifact(id="dpfc_none", description="DPFC: no artifact; DLP "
                    "partitions are computed at dispatch import time",
                    form="empty", data={})
'''

DPFC_DISPATCH_CODE = '''\
import numpy as np
from static.src.base_algorithm.jasin_sinha.dlp import solve_dlp
from static.src.base_algorithm.jasin_sinha.policies import _dpfc_exact_precompute

_PARTITIONS = _dpfc_exact_precompute(solve_dlp(inst, output_flag=0))
_ORDER_TYPES = inst.order_types


def dispatch(q, j, S, rng, artifact, t, T):
    u = float(rng.random())
    out = {}
    item_parts = _PARTITIONS.get((q, j), {})
    for i in _ORDER_TYPES[q]:
        if i not in item_parts:
            out[i] = 0
            continue
        bps, facs = item_parts[i]
        idx = int(np.searchsorted(bps, u, side="right") - 1)
        if idx < 0:
            idx = 0
        elif idx >= len(facs):
            idx = len(facs) - 1
        k = int(facs[idx])
        if k != 0 and S[k, i] <= 0:
            k = 0
        out[i] = k
    return out
'''

AMIL_PRESOLVE_CODE = '''\
from static.src.base_algorithm.amil_makhdoumi_wei import solve_method_lp


def presolve(inst):
    solution = solve_method_lp(inst, output_flag=0)
    return Artifact(id="amil_method_lp", description="Amil method-LP solution",
                    form="MethodLPSolution", data={"solution": solution})
'''

AMIL_DISPATCH_CODE = '''\
import threading
from static.src.base_algorithm.amil_makhdoumi_wei import make_amil_policy

_AMIL_NU = 0.0
_POLICY = None
_POLICY_LOCK = threading.Lock()


def dispatch(q, j, S, rng, artifact, t, T):
    global _POLICY
    if _POLICY is None:
        with _POLICY_LOCK:
            if _POLICY is None:
                _POLICY = make_amil_policy(artifact_data(artifact)["solution"],
                                           conservative_prob=_AMIL_NU)
    return _POLICY(q, j, S, rng, t)
'''

MA_PRESOLVE_CODE = '''\
from static.src.base_algorithm.jasin_sinha.dlp import solve_dlp


def presolve(inst):
    solution = solve_dlp(inst, output_flag=0)
    return Artifact(id="ma_item_dlp", description="Ma item-facility DLP marginals",
                    form="ndarray", data={"pi": solution.pi})
'''

MA_DISPATCH_CODE = '''\
from static.src.base_algorithm.ma import dilate_round


def dispatch(q, j, S, rng, artifact, t, T):
    items = inst.order_types[q]
    pi = artifact_data(artifact)["pi"]
    facilities = dilate_round(pi[q, :, list(items), j].T, rng)
    return {i: (int(facilities[n]) if int(facilities[n]) == 0 or
                S[int(facilities[n]), i] > 0 else 0)
            for n, i in enumerate(items)}
'''


def _run_algo_instance(task: tuple) -> tuple[str, str, list[float]]:
    """Worker: simulate one (algorithm, instance) over all seeds."""
    algo, inst_dir, seeds, dispatch_code, artifact = task
    from static.src.base_algorithm.jasin_sinha.dlp import solve_dlp
    from static.src.base_algorithm.jasin_sinha.policies import make_dpfc
    from static.src.base_algorithm.jasin_sinha.simulator import simulate
    from static.src.base_algorithm.amil_makhdoumi_wei import make_amil_policy, solve_method_lp
    from static.src.base_algorithm.ma import make_ma_policy
    from static.src.evolve_v4.interface import make_dispatcher as make_dispatcher_v4
    from static.src.evolve_v7.interface import make_dispatcher as make_dispatcher_v7

    inst = Instance.load(Path(inst_dir))
    if algo == "dpfc":
        dispatcher = make_dpfc(solve_dlp(inst, output_flag=0))
        pass_period = False
    elif algo == "amil":
        dispatcher = make_amil_policy(
            solve_method_lp(inst, output_flag=0), conservative_prob=float(artifact)
        )
        pass_period = True
    elif algo == "ma":
        dispatcher = make_ma_policy(solve_dlp(inst, output_flag=0))
        pass_period = True
    elif algo in ("v7_best", "v7_human"):
        dispatcher = make_dispatcher_v7(dispatch_code, inst, artifact)
        pass_period = True
    elif algo == "v4_405":
        dispatcher = make_dispatcher_v4(dispatch_code, inst, artifact)
        pass_period = False
    else:
        raise ValueError(algo)
    costs = [
        simulate(inst, dispatcher, policy_name=algo, seed=s, pass_period=pass_period).total_cost
        for s in seeds
    ]
    return algo, str(inst.meta.get("name", Path(inst_dir).name)), costs


def _print_metrics_block(label: str, metrics: dict) -> None:
    print(f"\n== {label} ==")
    r = metrics["regret_vs_dlp"]
    print(f"  C/C_DLP (regret)              : {r:.4f}" if r is not None else "  C/C_DLP: n/a")
    print(f"  split order rate              : {metrics['split_order_rate']:.4f}")
    print(f"  packages per order            : {metrics['packages_per_order']:.4f}")
    print(f"  multi-item consolidation rate : {metrics['multi_item_consolidation_rate']:.4f}")
    sizes = metrics["split_rate_by_order_size"]
    by_size = "  ".join(f"{s}: {v['split_rate']:.3f} (n={v['n_orders']})" for s, v in sizes.items())
    print(f"  split rate by order size      : {by_size}")
    sp = metrics["spillover"]
    print(f"  spillover unit rate           : {sp['unit_rate']:.4f}")
    print(f"  spillover premium / order     : {sp['premium_per_order']:.2f}")
    rt = metrics["runtime"]
    print(f"  dispatch runtime / order      : {rt['dispatch_ms_per_order']:.3f} ms")
    print(f"  presolve runtime / instance   : {rt['presolve_sec_per_instance']:.2f} s")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v7-run", type=Path, default=DEFAULT_V7_RUN)
    parser.add_argument("--v7-id", type=int, default=405)
    parser.add_argument("--v4-run", type=Path, default=DEFAULT_V4_RUN)
    parser.add_argument("--v4-id", type=int, default=405)
    parser.add_argument("--revised-dir", type=Path, default=DEFAULT_REVISED_DIR,
                        help="directory with presolve.py + dispatch.py of the "
                             "human-revised variant (v7 interface) = v7_human")
    parser.add_argument("--instances-dir", type=Path, default=DEFAULT_INSTANCES_DIR)
    parser.add_argument("--skip-instances", type=str, nargs="*", default=[],
                        help="instance names to exclude")
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--processes", type=int, default=8)
    parser.add_argument("--amil-nu", type=float, default=0.0,
                        help="Amil conservative parameter nu in [0,1]; default 0 "
                             "matches the paper's best i.i.d. numerical setting")
    parser.add_argument("--metrics-instance", type=str, default=DEFAULT_METRICS_INSTANCE,
                        help="the single instance used for the part-2 metric set")
    parser.add_argument("--skip-metrics", action="store_true",
                        help="only write the regret CSV, skip the metric set")
    parser.add_argument("--out", type=Path,
                        default=REPO_ROOT / "report/regret_vs_dpfc_test_instances.csv")
    args = parser.parse_args(argv)
    if not 0.0 <= args.amil_nu <= 1.0:
        parser.error("--amil-nu must be in [0, 1]")

    instances = [i for i in _resolve_instances(instances_dir=args.instances_dir)
                 if str(i.meta.get("name")) not in set(args.skip_instances)]
    inst_names = [str(i.meta.get("name")) for i in instances]
    dlp_by_name = _dlp_costs(instances)
    print(f"instances: {len(inst_names)}; seeds: {args.seeds} "
          f"({len(args.seeds)}); Amil nu={args.amil_nu}", flush=True)

    # ---- presolve once per (algo, instance), in the parent ----
    best_pre, best_dis, _ = _load_individual(args.v7_run, args.v7_id)   # v7_best
    v4_pre, v4_dis, _ = _load_individual(args.v4_run, args.v4_id)       # v4_405
    hum_pre = (args.revised_dir / "presolve.py").read_text(encoding="utf-8")   # v7_human
    hum_dis = (args.revised_dir / "dispatch.py").read_text(encoding="utf-8")

    from static.src.evolve_v4.artifacts import DEFAULT_MAX_ARTIFACT_BYTES as V4_MAX_ARTIFACT
    from static.src.evolve_v4.interface import run_presolve as run_presolve_v4
    from static.src.evolve_v7.evaluator import PresolveCache

    best_cache = PresolveCache(CACHE_ROOT / args.v7_run.name / "presolve_cache")
    hum_cache = PresolveCache(CACHE_ROOT / "v7_human" / "presolve_cache")
    artifacts: dict[tuple[str, str], object] = {}
    for inst, name in zip(instances, inst_names):
        res = best_cache.get_or_compute(best_pre, inst)
        if not res.ok:
            raise SystemExit(f"v7_best presolve failed on {name}: {res.error}")
        artifacts[("v7_best", name)] = res.artifact
        res4 = run_presolve_v4(v4_pre, inst, max_artifact_bytes=V4_MAX_ARTIFACT)
        if not res4.ok:
            raise SystemExit(f"v4 presolve failed on {name}: {res4.error}")
        artifacts[("v4_405", name)] = res4.artifact
        res_h = hum_cache.get_or_compute(hum_pre, inst)
        if not res_h.ok:
            raise SystemExit(f"v7_human presolve failed on {name}: {res_h.error}")
        artifacts[("v7_human", name)] = res_h.artifact
        print(f"  presolve done: {name}", flush=True)

    # ---- part 1: costs over all seeds, parallel over (algo, instance) ----
    tasks = []
    for inst, name in zip(instances, inst_names):
        inst_dir = str(args.instances_dir / name)
        tasks.append(("dpfc", inst_dir, args.seeds, None, None))
        tasks.append(("amil", inst_dir, args.seeds, None, args.amil_nu))
        tasks.append(("ma", inst_dir, args.seeds, None, None))
        tasks.append(("v4_405", inst_dir, args.seeds, v4_dis, artifacts[("v4_405", name)]))
        tasks.append(("v7_best", inst_dir, args.seeds, best_dis, artifacts[("v7_best", name)]))
        tasks.append(("v7_human", inst_dir, args.seeds, hum_dis, artifacts[("v7_human", name)]))

    costs: dict[tuple[str, str], list[float]] = {}
    with ProcessPoolExecutor(max_workers=args.processes) as pool:
        futures = {pool.submit(_run_algo_instance, t): t for t in tasks}
        for n, fut in enumerate(as_completed(futures), 1):
            algo, name, c = fut.result()
            costs[(algo, name)] = c
            print(f"  [{n}/{len(tasks)}] {algo} @ {name}: "
                  f"mean cost {sum(c) / len(c):,.2f}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = ["instance", "dlp_cost"]
        for algo in ALGOS:
            header += [f"{algo}_cost", f"{algo}_regret"]
        writer.writerow(header)
        for name in inst_names:
            row = [name, round(dlp_by_name[name], 4)]
            for algo in ALGOS:
                cs = costs[(algo, name)]
                dlp = dlp_by_name[name]
                mean_cost = sum(cs) / len(cs)
                regret = sum(c / dlp for c in cs) / len(cs)
                row += [round(mean_cost, 4), round(regret, 6)]
            writer.writerow(row)
    print(f"wrote {args.out}", flush=True)

    # per-instance regret summary to stdout
    print(f"\n{'instance':<42}" + "".join(f"{a:>16}" for a in ALGOS))
    for name in inst_names:
        regs = []
        for algo in ALGOS:
            cs, dlp = costs[(algo, name)], dlp_by_name[name]
            regs.append(sum(c / dlp for c in cs) / len(cs))
        print(f"{name:<42}" + "".join(f"{r:>16.4f}" for r in regs))

    if args.skip_metrics:
        return 0

    # ---- part 2: full metric set on ONE instance, all six algorithms ----
    metrics_instances = [i for i in instances
                         if str(i.meta.get("name")) == args.metrics_instance]
    if not metrics_instances:
        raise SystemExit(f"metrics instance {args.metrics_instance!r} not among "
                         f"the selected instances")
    print("\n" + "=" * 60)
    print(f"metric set on {args.metrics_instance} ({len(args.seeds)} seeds)")

    # v4_405 has a 5-arg dispatch; adapt it to the v7 signature (t, T unused).
    v4_adapter_dis = v4_dis.replace("def dispatch(", "def _v4_dispatch(", 1) + (
        "\n\ndef dispatch(q, j, S, rng, artifact, t, T):\n"
        "    return _v4_dispatch(q, j, S, rng, artifact)\n")

    metric_rows: dict[str, dict] = {}
    amil_dispatch_code = AMIL_DISPATCH_CODE.replace(
        "_AMIL_NU = 0.0", f"_AMIL_NU = {args.amil_nu!r}", 1
    )
    jobs = [
        ("v7_best", best_pre, best_dis, CACHE_ROOT / args.v7_run.name / "presolve_cache"),
        ("v7_human", hum_pre, hum_dis, CACHE_ROOT / "v7_human" / "presolve_cache"),
        ("v4_405", v4_pre, v4_adapter_dis, CACHE_ROOT / "v4_405" / "presolve_cache"),
        ("dpfc", DPFC_PRESOLVE_CODE, DPFC_DISPATCH_CODE, CACHE_ROOT / "dpfc_pair" / "presolve_cache"),
        ("amil", AMIL_PRESOLVE_CODE, amil_dispatch_code, CACHE_ROOT / "amil_pair" / "presolve_cache"),
        ("ma", MA_PRESOLVE_CODE, MA_DISPATCH_CODE, CACHE_ROOT / "ma_pair" / "presolve_cache"),
    ]
    for label, pre, dis, cache_dir in jobs:
        metrics = evaluate_codes(pre, dis, instances=metrics_instances,
                                 seeds=args.seeds, concurrency=4, cache_dir=cache_dir,
                                 max_artifact_bytes=64_000_000)
        metric_rows[label] = metrics
        _print_metrics_block(label, metrics)

    # metrics table -> CSV (one row per algorithm; split-by-size flattened)
    metrics_csv = args.out.with_name(
        f"metrics_{args.out.stem.replace('regret_vs_dpfc_', '')}_{args.metrics_instance}.csv")
    size_keys = sorted({s for m in metric_rows.values()
                        for s in m["split_rate_by_order_size"]})
    cols = (["algorithm", "regret_vs_dlp", "split_order_rate", "packages_per_order",
             "multi_item_consolidation_rate"]
            + [f"split_rate_size_{s}" for s in size_keys]
            + ["spillover_unit_rate", "spillover_premium_per_order",
               "dispatch_ms_per_order", "presolve_sec_per_instance"])
    with open(metrics_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for label, m in metric_rows.items():
            row = {
                "algorithm": label,
                "regret_vs_dlp": m["regret_vs_dlp"],
                "split_order_rate": m["split_order_rate"],
                "packages_per_order": m["packages_per_order"],
                "multi_item_consolidation_rate": m["multi_item_consolidation_rate"],
                "spillover_unit_rate": m["spillover"]["unit_rate"],
                "spillover_premium_per_order": m["spillover"]["premium_per_order"],
                "dispatch_ms_per_order": m["runtime"]["dispatch_ms_per_order"],
                "presolve_sec_per_instance": m["runtime"]["presolve_sec_per_instance"],
            }
            for s in size_keys:
                v = m["split_rate_by_order_size"].get(s)
                row[f"split_rate_size_{s}"] = v["split_rate"] if v else ""
            writer.writerow({k: (round(v, 6) if isinstance(v, float) else v)
                             for k, v in row.items()})
    print(f"wrote {metrics_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
