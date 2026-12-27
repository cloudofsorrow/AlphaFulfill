"""Differentiable episode simulator for HDPO fulfillment training.

Replays pre-sampled arrival streams (drawn with the official simulator's
``_draw_arrival_stream``) while keeping the inventory state S as a float
(B, K, I) tensor inside the autograd graph. Per period with an arrival:

  1. forward the GNN -> per-(item, FC) logits,
  2. ``soft_allocation`` -> feasible fractional assignment x (sum_k x=1,
     x[k,i] <= S[k,i]; see model_gnn.soft_allocation),
  3. S[k,i] -= x[k,i] for real FCs (k=0 is never decremented),
  4. cost_t = sum_{i,k} x[k,i] * c[k,i,j]
             + sum_k b[k,j] * gate(u_k),   u_k = sum_i x[k,i],

where gate(u) = 1 - exp(-u / tau) is a smooth surrogate of the 1[u>0] box-fee
indicator. tau follows a flat-then-steep schedule (linear tau_start ->
tau_end) controlled by the trainer; as tau -> 0 the soft cost approaches the
true integer cost of the (rounded) assignment.

A whole batch of episodes (possibly on different instances) is advanced in
lockstep: every tensor carries a leading batch dim B, so B episodes are
simulated in parallel with no Python per-episode loop.

Truncated BPTT: the trainer calls ``run`` segment by segment and detaches
``sim.S`` at segment boundaries (tbptt_window > 0), bounding the autograd
graph to one window. tbptt_window = 0 means a single full-horizon graph.
"""

from __future__ import annotations

import numpy as np
import torch

from static.src.base_algorithm.jasin_sinha.simulator import _draw_arrival_stream
from static.src.base_algorithm.hdpo_fc.model_gnn import (
    EpisodeBatch,
    InstanceTensors,
    build_period_features,
    soft_allocation,
)


def gate(u: torch.Tensor, tau: float) -> torch.Tensor:
    """Smooth 1[u>0]: 1 - exp(-u/tau). tau floored so d/dtau stays finite."""
    tau = tau.clamp_min(1e-4) if torch.is_tensor(tau) else max(float(tau), 1e-4)
    return 1.0 - torch.exp(-u / tau)


class DiffSim:
    """Holds a batch of episodes (constants + arrival streams) and the state."""

    def __init__(self, consts: list[InstanceTensors], streams: list[np.ndarray]):
        self.batch = EpisodeBatch.from_instances(consts, streams)
        self.S = self.batch.S0.clone()          # (B, K, I) float32
        self.t = 0

    def reset(self) -> None:
        self.S = self.batch.S0.clone()
        self.t = 0

    def detach_state(self) -> None:
        self.S = self.S.detach()

    def run(self, model, t0: int, t1: int, tau: float) -> torch.Tensor:
        """Advance periods [t0, t1); returns per-episode segment cost (B,)."""
        eb = self.batch
        B, K, I = self.S.shape
        cost = torch.zeros(B, device=self.S.device)
        for t in range(t0, t1):
            valid = eb.valid[:, t]              # (B,)
            if not valid.is_cuda and not bool(valid.any()):
                continue
            feats = build_period_features(eb, self.S, t, min_stock=0.0)
            logits = model(
                feats["fc_feats"], feats["item_feats"],
                feats["edge_feats"], feats["row_valid"],
            )
            x = soft_allocation(logits, feats["feasible"], feats["caps"])
            x = x * valid.view(B, 1, 1)

            # variable cost
            var = (x * feats["c_pair"]).sum(dim=(1, 2))                 # (B,)
            # fixed cost: one smoothed box fee per used FC
            u = x.sum(dim=1)                                            # (B,K)
            fixed = (gate(u, tau) * feats["b_pair"]).sum(dim=-1)        # (B,)
            cost = cost + var + fixed

            # inventory update: S[k, i_n] -= x[n, k] for real FCs
            x_perm = x.permute(0, 2, 1)                                 # (B,K,N)
            idx = feats["item_ids"].unsqueeze(1).expand(B, K, eb.N)     # (B,K,N)
            delta = torch.zeros_like(self.S).scatter_add(2, idx, x_perm)
            self.S = torch.cat([self.S[:, :1], self.S[:, 1:] - delta[:, 1:]], dim=1)
        self.t = t1
        return cost


def make_episode_batch(
    instances: list,
    arrival_seeds: list[int] | None = None,
    arrival_streams: list[np.ndarray] | None = None,
    device: str = "cpu",
    rng: np.random.Generator | None = None,
) -> DiffSim:
    """Build a DiffSim from instances + per-episode arrival seeds or streams."""
    consts = [InstanceTensors(inst, device) for inst in instances]
    if arrival_streams is None:
        rng = rng or np.random.default_rng()
        arrival_streams = []
        for bi, inst in enumerate(instances):
            ep_rng = np.random.default_rng(arrival_seeds[bi]) if arrival_seeds else rng
            arrival_streams.append(_draw_arrival_stream(inst, inst.T, ep_rng))
    return DiffSim(consts, arrival_streams)
