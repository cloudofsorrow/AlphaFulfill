"""HDPO (Alvo et al., arXiv:2306.11246) ported to multi-item order fulfillment.

The policy network is a bipartite GNN over {FC nodes} x {item nodes of the
current order}, in the spirit of the L38 supply-network GNN but specialised to
the Jasin & Sinha fulfillment problem:

  - FC nodes (K, incl. fictitious k=0): per-SKU stock ratio S[k,:]/S0 clipped
    to [0,1], box fee b[k,j]/b_max, distance d[k,j]/d_max, is-fictitious flag,
    plus the same global features as ppo_fc.model_order.FEAT_GLOBAL.
  - item nodes (padded to max_order_size, row_valid marks real rows): item
    demand rate lam_item[i]/lam_item_max plus the same globals.
  - edges (i, k): c[k,i,j]/c_max, b[k,j]/b_max, in-stock flag S[k,i]>0,
    coverage S[k,i]/E[remaining demand of i] clipped to [0,2] and halved.

Message passing (mp_rounds rounds): item->FC messages are summed over items
with 1/sqrt(deg) normalisation, FC->item messages are summed over FCs with
1/sqrt(K); node updates are residual MLPs. The readout is an edge MLP giving
one scalar logit per (item, FC) pair.

Differentiable feasibility layer (`soft_allocation`): per-item masked softmax
(mask FCs with S[k,i]<=0; k=0 always available) gives x[k,i] in [0,1] with
sum_k x[k,i]=1. Stock caps x[k,i] <= S[k,i] are then enforced by a
water-filling correction: 2-3 rounds of "clamp to cap + redistribute the
excess proportionally to the remaining room of unsaturated feasible FCs",
followed by an exact final dump of any residual excess onto k=0 (whose cap of
2.0 per item is never binding since each item allocates exactly one unit, and
keeps the redistribution denominator >= 1 even in the stock-out regime).
All operations are differentiable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FEAT_GLOBAL = 10  # same globals as ppo_fc.model_order.FEAT_GLOBAL
FEAT_EDGE = 4     # c, b, in-stock, coverage

# Numerical-stability knobs (see build_period_features). Module-level so
# ablations can sweep them; defaults are the post-run_h2 hardened values.
COVERAGE_EXP_REM_FLOOR = 1.0   # coverage demand floor, in units of demand
FICT_CAP = 2.0                 # k=0 water-filling cap; any value >= 1 is non-binding


# ---------------------------------------------------------------------------
# Instance constants (single instance) and episode batching
# ---------------------------------------------------------------------------
class InstanceTensors:
    """Torch constants for one instance; normalization matches OrderFeatureContext."""

    def __init__(self, inst, device: str | torch.device = "cpu",
                 cost_normalization: str = "common"):
        self.inst = inst
        self.device = torch.device(device)
        self.K = inst.n_facilities
        self.I = inst.n_items
        self.J = inst.n_regions
        self.Q = inst.n_order_types
        self.T = float(inst.T)

        S0 = np.asarray(inst.S, dtype=np.float64)
        inv_norm = np.where(np.isfinite(S0) & (S0 > 0), S0, 1.0)
        c = np.asarray(inst.c, dtype=np.float64)
        b = np.asarray(inst.b, dtype=np.float64)
        d = np.asarray(inst.d, dtype=np.float64)

        c_real, b_real, d_real = c[1:], b[1:], d[1:]
        self.c_max = max(float(c_real.max()), 1e-9)
        self.b_max = max(float(b_real.max()), 1e-9)
        # A single scale is essential: scaling c and b independently changes
        # the fixed/variable trade-off and therefore changes the policy being
        # optimized. Include the fictitious FC because it is part of the true
        # simulator objective.
        self.cost_scale = max(float(c.max()), float(b.max()), 1e-9)
        self.d_max = max(float(d_real.max()), 1e-9)
        if cost_normalization == "legacy_separate":
            self.c_mean = float(c_real.mean())
            self.c_std = float(c_real.std())
            self.b_mean = float(b_real.mean())
            c_scaled = c / self.c_max
            b_scaled = b / self.b_max
        elif cost_normalization == "common":
            self.c_mean = float(c_real.mean()) / self.cost_scale
            self.c_std = float(c_real.std()) / self.cost_scale
            self.b_mean = float(b_real.mean()) / self.cost_scale
            c_scaled = c / self.cost_scale
            b_scaled = b / self.cost_scale
        else:
            raise ValueError(f"unknown cost_normalization={cost_normalization!r}")

        lam = np.asarray(inst.lam, dtype=np.float64)
        self.lam_j = lam.sum(axis=0)
        self.lam_q = lam.sum(axis=1)
        lam_item = np.zeros(self.I, dtype=np.float64)
        for qi, items in enumerate(inst.order_types):
            for i in items:
                lam_item[i] += self.lam_q[qi]
        self.lam_item = lam_item
        self.lam_item_max = max(float(lam_item.max()), 1e-12)

        total_lam = float(lam.sum())
        order_lens = np.array([len(q) for q in inst.order_types], dtype=np.float64)
        avg_order_len = float((order_lens * self.lam_q).sum() / max(total_lam, 1e-12))
        exp_units = inst.T * total_lam * max(avg_order_len, 1e-12)
        self.stock_ratio = float(
            np.where(np.isfinite(S0[1:]), S0[1:], 0.0).sum() / max(exp_units, 1e-12)
        )

        self.max_order_size = int(order_lens.max())
        self.lam0 = float(inst.lam0)

        items_of_q = np.zeros((self.Q, self.max_order_size), dtype=np.int64)
        order_len = np.zeros(self.Q, dtype=np.int64)
        basket_demand = np.zeros(self.Q, dtype=np.float64)
        for qi, items in enumerate(inst.order_types):
            items_of_q[qi, : len(items)] = items
            order_len[qi] = len(items)
            basket_demand[qi] = sum(self.lam_item[i] for i in items)

        dev = self.device
        self.t_S0 = torch.tensor(S0, dtype=torch.float32, device=dev)
        self.t_inv_norm = torch.tensor(inv_norm, dtype=torch.float32, device=dev)
        self.t_c = torch.tensor(c_scaled, dtype=torch.float32, device=dev)             # (K,I,J)
        self.t_b = torch.tensor(b_scaled, dtype=torch.float32, device=dev)             # (K,J)
        self.t_d = torch.tensor(d / self.d_max, dtype=torch.float32, device=dev)      # (K,J)
        self.t_lam_item = torch.tensor(
            lam_item / self.lam_item_max, dtype=torch.float32, device=dev
        )                                                                           # (I,)
        self.t_lam_item_raw = torch.tensor(lam_item, dtype=torch.float32, device=dev)
        self.t_lam_j = torch.tensor(self.lam_j, dtype=torch.float32, device=dev)      # (J,)
        self.t_lam_q = torch.tensor(self.lam_q, dtype=torch.float32, device=dev)      # (Q,)
        self.t_items_of_q = torch.tensor(items_of_q, dtype=torch.long, device=dev)
        self.t_order_len = torch.tensor(order_len, dtype=torch.long, device=dev)
        self.t_basket_demand = torch.tensor(
            basket_demand / (self.lam_item_max * self.I), dtype=torch.float32, device=dev
        )
        is_fict = np.zeros(self.K, dtype=np.float32)
        is_fict[0] = 1.0
        self.t_is_fict = torch.tensor(is_fict, device=dev)                            # (K,)

    @property
    def fc_feat_dim(self) -> int:
        return self.I + 3 + FEAT_GLOBAL

    @property
    def item_feat_dim(self) -> int:
        return 1 + FEAT_GLOBAL


@dataclass
class EpisodeBatch:
    """Batched pre-sampled arrival streams + stacked instance constants.

    Index tensors have a leading batch dim B (one row per episode). Periods
    without an arrival carry valid=False and are skipped by the simulator.
    """

    B: int
    T: int
    N: int
    q_idx: torch.Tensor       # (B, T) long
    j_idx: torch.Tensor       # (B, T) long
    valid: torch.Tensor       # (B, T) bool
    item_ids: torch.Tensor    # (B, T, N) long
    row_valid: torch.Tensor   # (B, T, N) bool
    order_len: torch.Tensor   # (B, T) float
    lam_q_t: torch.Tensor     # (B, T) float
    lam_j_t: torch.Tensor     # (B, T) float
    basket_t: torch.Tensor    # (B, T) float
    # stacked instance constants (leading B dim)
    S0: torch.Tensor          # (B, K, I)
    inv_norm: torch.Tensor    # (B, K, I)
    c: torch.Tensor           # (B, K, I, J) normalized
    b: torch.Tensor           # (B, K, J) normalized
    d: torch.Tensor           # (B, K, J) normalized
    lam_item: torch.Tensor    # (B, I) normalized
    lam_item_raw: torch.Tensor  # (B, I)
    lam_j: torch.Tensor       # (B, J)
    lam_q: torch.Tensor       # (B, Q)
    items_of_q: torch.Tensor  # (B, Q, N)
    order_len_q: torch.Tensor # (B, Q)
    basket_q: torch.Tensor    # (B, Q)
    is_fict: torch.Tensor     # (B, K)
    lam0: torch.Tensor        # (B,)
    c_mean: torch.Tensor      # (B,)
    c_std: torch.Tensor       # (B,)
    b_mean: torch.Tensor      # (B,)
    stock_ratio: torch.Tensor # (B,)
    horizon: torch.Tensor     # (B,) float T of each episode

    @classmethod
    def from_instances(cls, consts: list[InstanceTensors], streams: list[np.ndarray]):
        """Stack per-episode constants and pre-expand per-period order data."""
        dev = consts[0].device
        B = len(consts)
        T = int(streams[0].shape[0])
        N = max(c.max_order_size for c in consts)
        arange_n = np.arange(N)

        q_idx = np.zeros((B, T), dtype=np.int64)
        j_idx = np.zeros((B, T), dtype=np.int64)
        valid = np.zeros((B, T), dtype=bool)
        item_ids = np.zeros((B, T, N), dtype=np.int64)
        row_valid = np.zeros((B, T, N), dtype=bool)
        order_len = np.zeros((B, T), dtype=np.float32)

        for bi, (c, stream) in enumerate(zip(consts, streams)):
            ev = np.asarray(stream, dtype=np.int64)
            has = ev >= 0
            valid[bi] = has
            q, j = np.divmod(np.where(has, ev, 0), c.J)
            q_idx[bi], j_idx[bi] = q, j
            iq = c.t_items_of_q.cpu().numpy()           # (Q, n_q)
            n_q = iq.shape[1]
            item_ids[bi, :, :n_q] = iq[q]
            row_valid[bi, :, :n_q] = arange_n[None, :n_q] < c.t_order_len.cpu().numpy()[q][:, None]
            order_len[bi] = c.t_order_len.cpu().numpy()[q].astype(np.float32)
            item_ids[bi] *= row_valid[bi]               # pad rows -> item 0 (masked anyway)

        t = lambda a, dt: torch.tensor(a, dtype=dt, device=dev)  # noqa: E731
        lam_q_t = t(np.stack([c.t_lam_q.cpu().numpy()[q_idx[i]] for i, c in enumerate(consts)]), torch.float32)
        lam_j_t = t(np.stack([c.t_lam_j.cpu().numpy()[j_idx[i]] for i, c in enumerate(consts)]), torch.float32)
        basket_t = t(np.stack([c.t_basket_demand.cpu().numpy()[q_idx[i]] for i, c in enumerate(consts)]), torch.float32)

        def stack(attr):
            return torch.stack([getattr(c, attr) for c in consts])

        def scalar(attr):
            return t(np.array([getattr(c, attr) for c in consts], dtype=np.float32), torch.float32)

        return cls(
            B=B, T=T, N=N,
            q_idx=t(q_idx, torch.long), j_idx=t(j_idx, torch.long),
            valid=t(valid, torch.bool),
            item_ids=t(item_ids, torch.long), row_valid=t(row_valid, torch.bool),
            order_len=t(order_len, torch.float32),
            lam_q_t=lam_q_t, lam_j_t=lam_j_t, basket_t=basket_t,
            S0=stack("t_S0"), inv_norm=stack("t_inv_norm"),
            c=stack("t_c"), b=stack("t_b"), d=stack("t_d"),
            lam_item=stack("t_lam_item"), lam_item_raw=stack("t_lam_item_raw"),
            lam_j=stack("t_lam_j"), lam_q=stack("t_lam_q"),
            items_of_q=torch.stack([F.pad(c.t_items_of_q, (0, N - c.max_order_size)) for c in consts]), order_len_q=stack("t_order_len"),
            basket_q=stack("t_basket_demand"), is_fict=stack("t_is_fict"),
            lam0=scalar("lam0"), c_mean=scalar("c_mean"), c_std=scalar("c_std"),
            b_mean=scalar("b_mean"), stock_ratio=scalar("stock_ratio"),
            horizon=t(np.full(B, float(T), dtype=np.float32), torch.float32),
        )


# ---------------------------------------------------------------------------
# Per-period feature construction (batched, torch-only so it is differentiable)
# ---------------------------------------------------------------------------
def build_period_features(
    eb: EpisodeBatch, S: torch.Tensor, t: int, min_stock: float = 0.0
) -> dict[str, torch.Tensor]:
    """Build node/edge features for period t for all B episodes.

    S: (B, K, I) current stock. min_stock: feasibility threshold for the
    soft-allocation mask (0.0 in training, 1.0 for integer decoding).
    Returns fc_feats (B,K,Ff), item_feats (B,N,Fi), edge_feats (B,N,K,Fe),
    row_valid (B,N), caps (B,N,K), feasible (B,N,K), c_pair (B,N,K),
    b_pair (B,K), item_ids (B,N).
    """
    B, K, I = S.shape
    N = eb.N
    dev = S.device

    q = eb.q_idx[:, t]                     # (B,)
    j = eb.j_idx[:, t]                     # (B,)
    item_ids = eb.item_ids[:, t]           # (B, N)
    row_valid = eb.row_valid[:, t]         # (B, N)

    # Graph replay uses a fixed-size slice with a device-side period offset.
    offset = getattr(eb, "period_offset", None)
    time_frac = (torch.full((B,), t / max(float(eb.T), 1.0), device=dev)
                 if offset is None else ((offset + t) / eb.T).expand(B))
    remaining = max(float(eb.T - t), 0.0) if offset is None else eb.T - t - offset
    # --- globals (B, G) ---
    g = torch.stack(
        [
            time_frac,
            eb.order_len[:, t] / eb.order_len_q.amax(dim=1),
            eb.lam_j_t[:, t],
            eb.lam_q_t[:, t],
            eb.lam0,
            eb.c_mean,
            eb.c_std,
            eb.b_mean,
            eb.stock_ratio,
            eb.basket_t[:, t],
        ],
        dim=-1,
    )                                       # (B, FEAT_GLOBAL)

    # --- FC node features (B, K, I+3+G) ---
    stock_ratio = (S / eb.inv_norm).clamp(0.0, 1.0)              # (B,K,I)
    b_pair = eb.b.gather(2, j.view(B, 1, 1).expand(B, K, 1)).squeeze(-1)   # (B,K)
    d_pair = eb.d.gather(2, j.view(B, 1, 1).expand(B, K, 1)).squeeze(-1)   # (B,K)
    fc_feats = torch.cat(
        [
            stock_ratio,
            b_pair.unsqueeze(-1),
            d_pair.unsqueeze(-1),
            eb.is_fict.unsqueeze(-1),
            g.unsqueeze(1).expand(B, K, FEAT_GLOBAL),
        ],
        dim=-1,
    )

    # --- item node features (B, N, 1+G) ---
    lam_i = eb.lam_item.gather(1, item_ids)                      # (B,N)
    item_feats = torch.cat(
        [lam_i.unsqueeze(-1), g.unsqueeze(1).expand(B, N, FEAT_GLOBAL)], dim=-1
    )
    item_feats = item_feats * row_valid.unsqueeze(-1)

    # --- edge features (B, N, K, 4) ---
    c_p = eb.c.permute(0, 2, 3, 1)                               # (B,I,J,K)
    c_pair = c_p[torch.arange(B, device=dev).unsqueeze(1), item_ids, j.unsqueeze(1)]
    S_ki = S.gather(2, item_ids.unsqueeze(1).expand(B, K, N)).permute(0, 2, 1)  # (B,N,K)
    # Coverage denominator floored at 1.0 (unit of demand), not 1e-9: the
    # feature is in the autograd graph, and a near-zero floor gives d/dS
    # slopes up to 1e9 for rare items late in the horizon, which destabilises
    # BPTT. With the floor the slope is bounded by 2.
    exp_rem = (eb.lam_item_raw.gather(1, item_ids) * remaining).clamp(min=COVERAGE_EXP_REM_FLOOR)
    coverage = (S_ki / exp_rem.unsqueeze(-1)).clamp(0.0, 2.0) / 2.0
    instock = (S_ki > 0.0).float()
    edge_feats = torch.stack(
        [c_pair, b_pair.unsqueeze(1).expand(B, N, K), instock, coverage], dim=-1
    )
    edge_feats = edge_feats * row_valid.view(B, N, 1, 1)

    # k=0 (fictitious): always presentable, infinite stock. Its cap is 2.0,
    # not 1.0: any cap >= 1 is non-binding (each item allocates exactly one
    # unit), and cap 2 guarantees the water-filling redistribution denominator
    # is >= 1 even when every real FC is depleted and x[0] ~ 1 — with cap 1.0
    # the denominator can fall below 1e-9, hitting the clamp and killing all
    # gradients precisely in the stock-out regime the policy must learn in.
    # Real-FC caps are relu'd so float drift can never produce negative caps.
    feasible = torch.cat(
        [
            torch.ones(B, N, 1, dtype=torch.bool, device=dev),
            S_ki[:, :, 1:] > min_stock,
        ],
        dim=-1,
    ) & row_valid.unsqueeze(-1)
    caps = torch.cat(
        [torch.full((B, N, 1), FICT_CAP, device=dev), F.relu(S_ki[:, :, 1:])], dim=-1
    )
    return {
        "fc_feats": fc_feats,
        "item_feats": item_feats,
        "edge_feats": edge_feats,
        "row_valid": row_valid,
        "caps": caps,
        "feasible": feasible,
        "c_pair": c_pair,
        "b_pair": b_pair,
        "item_ids": item_ids,
    }


# ---------------------------------------------------------------------------
# Differentiable feasibility layer
# ---------------------------------------------------------------------------
def soft_allocation(
    logits: torch.Tensor,
    feasible: torch.Tensor,
    caps: torch.Tensor,
    n_iter: int = 3,
) -> torch.Tensor:
    """Masked softmax + water-filling cap enforcement.

    logits/feasible/caps: (B, N, K). Returns x (B, N, K) with
      sum_k x[b,n,k] = 1 on valid rows (0 on invalid rows),
      0 <= x <= caps, x = 0 on infeasible (i,k).
    The final exact residual dump lands on k=0, whose cap (2.0, see
    build_period_features) is never binding because each item allocates
    exactly one unit in total. Logits go through a soft clamp 50*tanh(l/50)
    first: bounded like a hard clamp, but with sech^2 gradients that stay
    nonzero (0.42 at |l|=50) — a hard clamp at +/-50 was observed to turn an
    extreme-logit excursion into a permanent zero-gradient trap.
    """
    logits = 50.0 * torch.tanh(logits / 50.0)
    x = torch.softmax(logits.masked_fill(~feasible, -1e9), dim=-1)
    x = x * feasible
    for _ in range(n_iter):
        over = F.relu(x - caps)
        excess = over.sum(dim=-1, keepdim=True)
        x = x - over
        room = F.relu(caps - x) * feasible
        denom = room.sum(dim=-1, keepdim=True).clamp(min=1e-9)
        x = x + excess * (room / denom)
    over = F.relu(x - caps)
    x = x - over
    x = torch.cat([x[..., :1] + over.sum(dim=-1, keepdim=True), x[..., 1:]], dim=-1)
    return x


# ---------------------------------------------------------------------------
# GNN policy network
# ---------------------------------------------------------------------------
def _mlp(in_dim: int, hidden: int, out_dim: int, depth: int) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Linear(in_dim, hidden), nn.ReLU()]
    for _ in range(depth - 1):
        layers += [nn.Linear(hidden, hidden), nn.ReLU()]
    layers.append(nn.Linear(hidden, out_dim))
    return nn.Sequential(*layers)


class HDPOGNN(nn.Module):
    """Bipartite item<->FC message-passing network with edge-logit readout."""

    def __init__(
        self,
        fc_feat_dim: int,
        item_feat_dim: int,
        edge_feat_dim: int = FEAT_EDGE,
        hidden: int = 128,
        depth: int = 2,
        mp_rounds: int = 2,
        pool_stock: bool = False,
    ):
        super().__init__()
        self.hidden = hidden
        self.mp_rounds = mp_rounds
        self.pool_stock = pool_stock
        if pool_stock:
            fc_feat_dim = 1 + 3 + FEAT_GLOBAL
        self.fc_in = _mlp(fc_feat_dim, hidden, hidden, depth)
        self.item_in = _mlp(item_feat_dim, hidden, hidden, depth)
        self.msg_i2f = _mlp(2 * hidden + edge_feat_dim, hidden, hidden, depth)
        self.msg_f2i = _mlp(2 * hidden + edge_feat_dim, hidden, hidden, depth)
        self.upd_fc = _mlp(2 * hidden, hidden, hidden, depth)
        self.upd_item = _mlp(2 * hidden, hidden, hidden, depth)
        self.readout = _mlp(2 * hidden + edge_feat_dim, hidden, 1, depth)

    def forward(
        self,
        fc_feats: torch.Tensor,     # (B, K, Ff)
        item_feats: torch.Tensor,   # (B, N, Fi)
        edge_feats: torch.Tensor,   # (B, N, K, Fe)
        row_valid: torch.Tensor,    # (B, N) bool
    ) -> torch.Tensor:
        """Returns per-(item, FC) logits (B, N, K)."""
        B, K, _ = fc_feats.shape
        N = item_feats.shape[1]
        H = self.hidden

        if self.pool_stock:
            # Variable SKU counts, with per-order stock still on the edges.
            split = fc_feats.shape[-1] - (3 + FEAT_GLOBAL)
            fc_feats = torch.cat([fc_feats[..., :split].mean(-1, keepdim=True),
                                  fc_feats[..., split:]], dim=-1)
        h_fc = self.fc_in(fc_feats)                                  # (B,K,H)
        h_item = self.item_in(item_feats) * row_valid.unsqueeze(-1)  # (B,N,H)
        deg = row_valid.sum(dim=-1).clamp(min=1).sqrt()              # (B,)

        for _ in range(self.mp_rounds):
            hi = h_item.unsqueeze(2).expand(B, N, K, H)
            hf = h_fc.unsqueeze(1).expand(B, N, K, H)
            pair = torch.cat([hi, hf, edge_feats], dim=-1)           # (B,N,K,2H+Fe)

            # item -> FC: sum over items, 1/sqrt(deg) normalisation
            m = self.msg_i2f(pair) * row_valid.view(B, N, 1, 1)
            agg_fc = m.sum(dim=1) / deg.view(B, 1, 1)                # (B,K,H)
            h_fc = h_fc + self.upd_fc(torch.cat([h_fc, agg_fc], dim=-1))

            # FC -> item: sum over FCs, 1/sqrt(K) normalisation
            hf2 = h_fc.unsqueeze(1).expand(B, N, K, H)
            pair2 = torch.cat([hi, hf2, edge_feats], dim=-1)
            m2 = self.msg_f2i(pair2) * row_valid.view(B, N, 1, 1)
            agg_item = m2.sum(dim=2) / math.sqrt(K)                  # (B,N,H)
            h_item = h_item + self.upd_item(torch.cat([h_item, agg_item], dim=-1))
            h_item = h_item * row_valid.unsqueeze(-1)

        hi = h_item.unsqueeze(2).expand(B, N, K, H)
        hf = h_fc.unsqueeze(1).expand(B, N, K, H)
        logits = self.readout(torch.cat([hi, hf, edge_feats], dim=-1)).squeeze(-1)
        return logits
