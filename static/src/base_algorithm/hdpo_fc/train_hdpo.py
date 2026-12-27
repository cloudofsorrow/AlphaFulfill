"""HDPO training for multi-item fulfillment: backprop through differentiable sim.

Each update rolls a batch of full T-period episodes (lazy instance pool or
fixed seeds) through DiffSim, sums the differentiable total cost, and takes an
Adam step on the GNN parameters. The box-fee gate tau is annealed linearly
from --tau-start to --tau-end over the first --tau-anneal-frac fraction of
training; the anneal progress is measured in *periods* (total_steps /
--total-steps), not gradient steps, so the schedule is aligned with the
step budget regardless of the stepping mode.

Stepping modes (how optimizer steps are taken within one update):
  - tbptt_window = 0          : full-trajectory BPTT, one step per update.
  - tbptt_window > 0          : per-window backward with the state detached at
                                window boundaries, gradients accumulated over
                                the whole episode, one step per update.
  - tbptt_window > 0 and
    --step-per-window         : per-window backward + immediate optimizer
                                step (batch-mean window loss), giving
                                T / window gradient steps per update. Validation runs the integer-decoded policy through the official
``simulator.simulate`` on held-out instances 92012/92013/92014 (arrival seeds
147/505/973) and reports regret vs the DLP bound; the best checkpoint by val
regret is kept.

Example (smoke):
    python -m static.src.base_algorithm.hdpo_fc.train_hdpo \
        --train-seeds 93000 --total-steps 200000 --batch 8 \
        --out static/data/models/hdpo_fc/smoke
"""

from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import torch

from static.src.base_algorithm.hdpo_fc.diffsim import DiffSim, make_episode_batch
from static.src.base_algorithm.hdpo_fc.model_gnn import HDPOGNN, InstanceTensors
from static.src.base_algorithm.hdpo_fc.policy_hdpo import make_hdpo_policy
from static.src.base_algorithm.jasin_sinha.dlp import solve_dlp
from static.src.base_algorithm.jasin_sinha.policies import make_dpfc, make_myopic
from static.src.base_algorithm.jasin_sinha.simulator import simulate
from static.src.scenarios.jasin_sinha import make_instance


def build_instance(seed: int, horizon: int = 10_000):
    """Standalone synthetic data for the legacy trainer and unit tests only."""
    return make_instance(seed=seed, T=horizon, theta=1)


VAL_INSTANCE_SEEDS = (92012, 92013, 92014)


def _peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def _grads_finite(model: HDPOGNN) -> bool:
    """False if any gradient is inf/NaN.

    Sentinel against the poisoning chain observed in run_h2: an inf gradient
    makes clip_grad_norm_ scale by 1/inf, and inf*0 = NaN is then written into
    the parameters by Adam, after which every forward is NaN and the val
    regret pins at a degenerate constant. Non-finite grads must be dropped
    (zero_grad + skip the step), never clipped-and-stepped.
    """
    return all(
        bool(torch.isfinite(p.grad).all())
        for p in model.parameters()
        if p.grad is not None
    )


def _make_ckpt(model: HDPOGNN, args) -> dict:
    return {
        "model_state_dict": model.state_dict(),
        "hidden": args.hidden,
        "depth": args.depth,
        "mp_rounds": args.mp_rounds,
        "cost_normalization": "common",
        "hyperparams": {
            "lr": args.lr,
            "lr_final": args.lr_final,
            "lr_anneal_frac": args.lr_anneal_frac,
            "batch": args.batch,
            "tau_start": args.tau_start,
            "tau_end": args.tau_end,
            "tau_anneal_frac": args.tau_anneal_frac,
            "tbptt_window": args.tbptt_window,
            "step_per_window": bool(args.step_per_window),
            "grad_clip": args.grad_clip,
            "total_steps": args.total_steps,
        },
    }


def _tau_at(args, progress: float) -> float:
    frac = min(progress / max(args.tau_anneal_frac, 1e-9), 1.0)
    return args.tau_start + (args.tau_end - args.tau_start) * frac


def _lr_at(args, progress: float) -> float:
    """Linear learning-rate schedule measured in simulated periods."""
    frac = min(progress / max(args.lr_anneal_frac, 1e-9), 1.0)
    return args.lr + (args.lr_final - args.lr) * frac


def _sample_train_seeds(args, rng: np.random.Generator, batch: int) -> list[int]:
    if args.train_pool_size > 0:
        return [
            args.train_seed_base + int(rng.integers(args.train_pool_size))
            for _ in range(batch)
        ]
    seeds = list(args.train_seeds)
    return [seeds[int(rng.integers(len(seeds)))] for _ in range(batch)]


def _validate(model, args, val_insts, val_dlp, val_arrival_seeds) -> tuple[float, list[float]]:
    per_instance = []
    for vi, dlp_cost in zip(val_insts, val_dlp):
        pol = make_hdpo_policy(vi, model=model)
        costs = []
        for s in val_arrival_seeds:
            res = simulate(
                vi, pol, policy_name="hdpo_val", seed=0,
                arrival_seed=int(s), policy_seed=int(s), pass_period=True,
            )
            costs.append(float(res.total_cost))
        per_instance.append(float(np.mean(costs)) / dlp_cost)
    return float(np.mean(per_instance)), per_instance


def train(args) -> dict:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device
    # Per-window stepping only makes sense with a finite TBPTT window.
    args.step_per_window = bool(args.step_per_window and args.tbptt_window > 0)
    if getattr(args, "lr_final", None) is None:
        args.lr_final = args.lr
    if not hasattr(args, "lr_anneal_frac"):
        args.lr_anneal_frac = 1.0
    if not hasattr(args, "val_instance_seeds"):
        args.val_instance_seeds = list(VAL_INSTANCE_SEEDS)

    torch.manual_seed(args.seed)
    episode_rng = np.random.default_rng(args.seed + 1)

    sizing_inst = build_instance(args.train_seed_base)
    probe = InstanceTensors(sizing_inst, device)
    model = HDPOGNN(
        probe.fc_feat_dim, probe.item_feat_dim,
        hidden=args.hidden, depth=args.depth, mp_rounds=args.mp_rounds,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    log_f = open(out_dir / "training_log.jsonl", "w", encoding="utf-8")
    t_start = time.perf_counter()

    # --- validation setup: held-out instances + reference policies ---
    val_insts: list = []
    val_dlp: list[float] = []
    val_ref: dict = {}
    if args.val_every > 0:
        val_insts = [build_instance(s) for s in args.val_instance_seeds]
        val_sols = [solve_dlp(vi, output_flag=0) for vi in val_insts]
        val_dlp = [float(sol.optimal_cost) for sol in val_sols]
        for vi, dlp_sol, dlp_cost in zip(val_insts, val_sols, val_dlp):
            refs = {"dpfc": make_dpfc(dlp_sol), "myopic": make_myopic(vi)}
            for ref_name, ref_pol in refs.items():
                costs = []
                for s in args.val_arrival_seeds:
                    res = simulate(
                        vi,
                        lambda q, j, S, rng, t, p=ref_pol: p(q, j, S, rng),
                        policy_name=ref_name, seed=0,
                        arrival_seed=int(s), policy_seed=int(s), pass_period=True,
                    )
                    costs.append(float(res.total_cost))
                val_ref.setdefault(ref_name, []).append(float(np.mean(costs)) / dlp_cost)
        for ref_name, vals in val_ref.items():
            print(f"[val reference] {ref_name} mean regret vs DLP = {np.mean(vals):.4f}", flush=True)

    best_val_regret = float("inf")
    total_steps = 0
    grad_steps = 0
    nan_skips = 0
    update = 0
    last_metrics: dict = {}

    while total_steps < args.total_steps:
        seeds = _sample_train_seeds(args, episode_rng, args.batch)
        instances = [build_instance(s) for s in seeds]
        sim: DiffSim = make_episode_batch(instances, device=device, rng=episode_rng)
        T = sim.batch.T
        progress = total_steps / max(args.total_steps, 1)
        tau = _tau_at(args, progress)
        learning_rate = _lr_at(args, progress)
        for group in opt.param_groups:
            group["lr"] = learning_rate

        model.train()
        opt.zero_grad()
        grad_norm = torch.zeros(1)
        first_window_cost = None
        episode_ok = True
        if args.tbptt_window > 0:
            tot = np.zeros(args.batch, dtype=np.float64)
            t0 = 0
            while t0 < T:
                t1 = min(t0 + args.tbptt_window, T)
                sim.detach_state()
                seg_cost = sim.run(model, t0, t1, tau)
                # NB: S[0, :] is +inf by design (fictitious infinite stock);
                # only real-FC rows are checked.
                if not torch.isfinite(seg_cost).all() or not torch.isfinite(sim.S[:, 1:]).all():
                    # Non-finite forward: the state is poisoned; abandon the
                    # rest of this episode batch rather than backprop NaN.
                    nan_skips += 1
                    episode_ok = False
                    break
                if t0 == 0:
                    first_window_cost = float(seg_cost.mean().detach())
                seg_cost.mean().backward()
                if not _grads_finite(model):
                    # Drop the poisoned grads; never clip-and-step inf/NaN.
                    opt.zero_grad()
                    nan_skips += 1
                elif args.step_per_window:
                    # One optimizer step per window position: batch-averaged
                    # window loss, state detached at the boundary.
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    opt.step()
                    opt.zero_grad()
                    grad_steps += 1
                tot += seg_cost.detach().cpu().numpy()
                t0 = t1
            mean_cost = float(tot.mean()) if episode_ok else float("nan")
        else:
            cost = sim.run(model, 0, T, tau)
            loss = cost.mean()
            if not torch.isfinite(loss) or not torch.isfinite(sim.S[:, 1:]).all():
                nan_skips += 1
                episode_ok = False
                mean_cost = float("nan")
            else:
                loss.backward()
                mean_cost = float(loss.item())

        if not args.step_per_window and episode_ok:
            if not _grads_finite(model):
                opt.zero_grad()
                nan_skips += 1
            else:
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                opt.step()
                grad_steps += 1

        total_steps += T * args.batch
        update += 1
        last_metrics = {
            "type": "train",
            "update": update,
            "total_steps": total_steps,
            "grad_steps": grad_steps,
            "nan_skips": nan_skips,
            "mean_cost": mean_cost,
            "tau": tau,
            "learning_rate": learning_rate,
            "grad_norm": float(grad_norm),
            "train_seeds": [int(s) for s in seeds],
            "peak_rss_mb": _peak_rss_mb(),
            "wallclock_sec": time.perf_counter() - t_start,
        }
        if first_window_cost is not None:
            last_metrics["first_window_cost"] = first_window_cost
        log_f.write(json.dumps(last_metrics) + "\n")
        log_f.flush()
        print(
            f"update {update:4d} | steps {total_steps:>10,} | cost {mean_cost:12,.1f} | "
            f"tau {tau:.3f} | gnorm {float(grad_norm):8.3f} | rss {_peak_rss_mb():7.0f} MB",
            flush=True,
        )

        if args.val_every > 0 and update % args.val_every == 0:
            model.eval()
            val_regret, per_instance = _validate(
                model, args, val_insts, val_dlp, args.val_arrival_seeds
            )
            val_row = {
                "type": "val",
                "update": update,
                "total_steps": total_steps,
                "val_regret_vs_dlp": val_regret,
                "per_instance": [round(x, 5) for x in per_instance],
                "wallclock_sec": time.perf_counter() - t_start,
            }
            log_f.write(json.dumps(val_row) + "\n")
            log_f.flush()
            marker = ""
            if val_regret < best_val_regret:
                best_val_regret = val_regret
                torch.save(_make_ckpt(model, args), out_dir / "checkpoint_best.pt")
                marker = "  <- best"
            print(f"  [val] update {update:4d} regret={val_regret:.4f}{marker}", flush=True)

    log_f.close()
    wallclock = time.perf_counter() - t_start
    torch.save(_make_ckpt(model, args), out_dir / "checkpoint.pt")

    manifest = {
        "algo": "hdpo_fc",
        "train_pool_size": int(args.train_pool_size),
        "train_seed_base": int(args.train_seed_base),
        "train_seeds": [int(s) for s in args.train_seeds],
        "test_seeds": [int(s) for s in args.test_seeds],
        "val_instance_seeds": [int(s) for s in args.val_instance_seeds],
        "val_arrival_seeds": [int(s) for s in args.val_arrival_seeds],
        "hidden": args.hidden,
        "depth": args.depth,
        "mp_rounds": args.mp_rounds,
        "hyperparams": _make_ckpt(model, args)["hyperparams"],
        "total_steps": total_steps,
        "n_updates": update,
        "grad_steps": grad_steps,
        "nan_skips": nan_skips,
        "wallclock_sec": wallclock,
        "final_metrics": last_metrics,
        "val_reference_regret": {k: float(np.mean(v)) for k, v in val_ref.items()},
        "best_val_regret_vs_dlp": best_val_regret if np.isfinite(best_val_regret) else None,
        "peak_rss_mb": _peak_rss_mb(),
    }
    (out_dir / "training_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="HDPO training for multi-item fulfillment")
    parser.add_argument("--train-pool-size", type=int, default=10_000,
                        help=">0: lazily build a fresh instance per episode from "
                             "[train-seed-base, train-seed-base + pool-size)")
    parser.add_argument("--train-seed-base", type=int, default=93_000)
    parser.add_argument("--train-seeds", type=int, nargs="+", default=[],
                        help="fixed instance pool (used when --train-pool-size 0)")
    parser.add_argument("--test-seeds", type=int, nargs="+",
                        default=list(range(92002, 92012)))
    parser.add_argument("--total-episodes", type=int, default=0,
                        help="alternative to --total-steps; converted via batch * T")
    parser.add_argument("--total-steps", type=int, default=10_000_000)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lr-final", type=float, default=None,
                        help="final LR for linear schedule; default keeps LR constant")
    parser.add_argument("--lr-anneal-frac", type=float, default=1.0,
                        help="fraction of period budget over which LR anneals")
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--mp-rounds", type=int, default=2)
    parser.add_argument("--tau-start", type=float, default=0.5)
    parser.add_argument("--tau-end", type=float, default=0.05)
    parser.add_argument("--tau-anneal-frac", type=float, default=1.0,
                        help="fraction of training over which tau anneals linearly")
    parser.add_argument("--tbptt-window", type=int, default=0,
                        help="0 = full-trajectory BPTT; >0 detaches state every N periods")
    parser.add_argument("--step-per-window", action="store_true",
                        help="with --tbptt-window > 0: backward + optimizer step at every "
                             "window (batch-mean window loss) instead of accumulating "
                             "gradients to one step per episode")
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--val-every", type=int, default=10)
    parser.add_argument("--val-instance-seeds", type=int, nargs="+",
                        default=list(VAL_INSTANCE_SEEDS))
    parser.add_argument("--val-arrival-seeds", type=int, nargs="+", default=[147, 505, 973])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", default="static/data/models/hdpo_fc/run")
    args = parser.parse_args()

    if args.total_episodes > 0:
        args.total_steps = args.total_episodes * args.batch * 10_000
    if args.train_pool_size <= 0 and not args.train_seeds:
        args.train_seeds = [args.train_seed_base]

    manifest = train(args)
    print(
        f"\nTraining done in {manifest['wallclock_sec']:.1f}s "
        f"({manifest['n_updates']} updates, {manifest['total_steps']:,} steps, "
        f"{manifest['grad_steps']:,} grad steps, "
        f"peak RSS {manifest['peak_rss_mb']:.0f} MB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
