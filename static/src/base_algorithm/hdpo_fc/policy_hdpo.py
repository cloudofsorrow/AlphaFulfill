"""Test-time HDPO dispatcher: integer argmax decoding through the official sim.

Same network forward as training, but each item is assigned to a single FC:
per-item argmax over logits masked to FCs with S[k,i] >= 1 (k=0 always
available). The returned {item: k} map matches the official
``simulator.simulate(..., pass_period=True)`` dispatcher contract, mirroring
ppo_fc.train_order._live_argmax_policy.
"""

from __future__ import annotations

import numpy as np
import torch

from static.src.base_algorithm.hdpo_fc.model_gnn import (
    EpisodeBatch,
    HDPOGNN,
    InstanceTensors,
    build_period_features,
)


def make_hdpo_policy(
    inst,
    checkpoint_path: str | None = None,
    model: HDPOGNN | None = None,
    device: str = "cpu",
):
    """Return dispatch(q, j, S, rng, t) -> {item: k}."""
    cost_normalization = "common"
    if model is None:
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
        cost_normalization = ckpt.get("cost_normalization", "legacy_separate")
        probe = InstanceTensors(inst, device, cost_normalization=cost_normalization)
        model = HDPOGNN(
            probe.fc_feat_dim,
            probe.item_feat_dim,
            hidden=ckpt["hidden"],
            depth=ckpt.get("depth", 2),
            mp_rounds=ckpt.get("mp_rounds", 2),
            pool_stock=ckpt.get("pool_stock", False),
        )
        model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    model.eval()

    const = InstanceTensors(inst, device, cost_normalization=cost_normalization)
    dummy_stream = np.zeros(int(inst.T), dtype=np.int64)  # placeholders; filled per call
    eb = EpisodeBatch.from_instances([const], [dummy_stream])

    @torch.no_grad()
    def dispatch(q: int, j: int, S: np.ndarray, rng: np.random.Generator, t: int = 0) -> dict[int, int]:
        # Patch period-t fields of the singleton episode batch for (q, j).
        tt = min(int(t), eb.T - 1)
        eb.q_idx[0, tt] = q
        eb.j_idx[0, tt] = j
        eb.valid[0, tt] = True
        eb.item_ids[0, tt] = const.t_items_of_q[q]
        n = int(const.t_order_len[q])
        eb.row_valid[0, tt] = False
        eb.row_valid[0, tt, :n] = True
        eb.order_len[0, tt] = float(n)
        eb.lam_q_t[0, tt] = const.t_lam_q[q]
        eb.lam_j_t[0, tt] = const.t_lam_j[j]
        eb.basket_t[0, tt] = const.t_basket_demand[q]

        S_t = torch.tensor(S, dtype=torch.float32, device=device).unsqueeze(0)
        feats = build_period_features(eb, S_t, tt, min_stock=1.0 - 1e-6)
        logits = model(
            feats["fc_feats"], feats["item_feats"],
            feats["edge_feats"], feats["row_valid"],
        )
        logits = logits.masked_fill(~feats["feasible"], -1e9)
        out = {}
        for pos, i in enumerate(inst.order_types[q]):
            out[i] = int(logits[0, pos].argmax().item())
        return out

    return dispatch
