"""Smoke test: compare static-initial DLP artifact vs per-epoch dynamic DLP."""

from __future__ import annotations

import sys
from pathlib import Path

# Add the project root (parent of this script) to the path so that
# `src.*` imports work when the script is run directly.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.base_algorithm.jasin_sinha.dlp import solve_dlp
from src.base_algorithm.jasin_sinha.simulator import simulate_dynamic_with_artifacts
from src.evolve_2sevolve.baselines import DLP_ROUNDING_DISPATCH
from src.evolve_2sevolve.interface import make_dynamic_dispatcher_with_artifacts
from src.evolve_2sevolve.types import Artifact
from src.scenarios.dynamic_instance import make_step_change_instance


def build_static_artifact(dyn_inst):
    """One DLP artifact computed from the initial demand snapshot."""
    view = dyn_inst.view(0, dyn_inst.initial.S.copy())
    sol = solve_dlp(view, output_flag=0)
    return Artifact(
        id="dlp_targets_static",
        description="Static initial DLP targets",
        form="dict with pi, rho, optimal_cost",
        data={"pi": sol.pi, "rho": sol.rho, "optimal_cost": sol.optimal_cost},
    )


def build_dynamic_artifacts(dyn_inst, epoch):
    """Per-epoch DLP artifacts using current inventory at each epoch start."""
    from src.base_algorithm.jasin_sinha.simulator import simulate_epoch

    T = dyn_inst.T
    artifacts = {}
    S = dyn_inst.initial.S.copy()
    # Use a no-op placeholder dispatch during artifact collection; we only need
    # the inventory trajectory here, not realistic allocations.
    dispatch_fn = make_dynamic_dispatcher_with_artifacts(
        DLP_ROUNDING_DISPATCH, dyn_inst, artifacts, epoch=epoch
    )

    for k, epoch_start in enumerate(range(0, T, epoch)):
        epoch_end = min(epoch_start + epoch, T)
        view = dyn_inst.view(epoch_start, S)
        sol = solve_dlp(view, output_flag=0)
        artifacts[epoch_start] = Artifact(
            id=f"dlp_targets_epoch_{k}",
            description=f"Dynamic DLP targets for epoch {k}",
            form="dict with pi, rho, optimal_cost",
            data={"pi": sol.pi, "rho": sol.rho, "optimal_cost": sol.optimal_cost},
        )
        epoch_result, S = simulate_epoch(
            dyn_inst,
            dispatch_fn,
            artifacts[epoch_start],
            epoch_start=epoch_start,
            epoch_end=epoch_end,
            S_start=S,
            epoch_index=k,
            seed=101 + k,
            policy_name=f"build_dynamic_epoch_{k}",
        )

    return artifacts


def main():
    dyn = make_step_change_instance(
        seed=3001,
        n_regions=4,
        n_facilities=3,
        n_items=6,
        theta=5,
        T=1000,
        change_at=500,
        lam_scale=1.5,
    )
    epoch = 200

    static_artifact = build_static_artifact(dyn)
    static_dispatch = make_dynamic_dispatcher_with_artifacts(
        DLP_ROUNDING_DISPATCH, dyn, {0: static_artifact}, epoch=epoch
    )
    static_res = simulate_dynamic_with_artifacts(
        dyn,
        static_dispatch,
        {0: static_artifact},
        epoch=epoch,
        seed=101,
        policy_name="static_dlp",
    )

    dynamic_artifacts = build_dynamic_artifacts(dyn, epoch)
    dynamic_dispatch = make_dynamic_dispatcher_with_artifacts(
        DLP_ROUNDING_DISPATCH, dyn, dynamic_artifacts, epoch=epoch
    )
    dynamic_res = simulate_dynamic_with_artifacts(
        dyn,
        dynamic_dispatch,
        dynamic_artifacts,
        epoch=epoch,
        seed=101,
        policy_name="dynamic_dlp",
    )

    print(f"Static  DLP cost={static_res.total_cost:,.2f}")
    print(f"Dynamic DLP cost={dynamic_res.total_cost:,.2f}")
    print(f"Improvement={static_res.total_cost - dynamic_res.total_cost:,.2f}")
    print(f"Static  epoch costs={static_res.epoch_costs}")
    print(f"Dynamic epoch costs={dynamic_res.epoch_costs}")


if __name__ == "__main__":
    raise SystemExit(main())
