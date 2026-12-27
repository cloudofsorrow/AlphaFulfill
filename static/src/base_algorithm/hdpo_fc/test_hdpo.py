"""Correctness tests for the HDPO fulfillment port (hdpo_fc).

Covers: water-filling feasibility of the differentiable allocation layer,
integer-decoded policy through the official simulator, end-to-end
differentiability of the simulated total cost, and the tau -> 0 limit of the
box-fee gate against the true integer cost.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from static.src.base_algorithm.hdpo_fc.diffsim import DiffSim, gate, make_episode_batch
from static.src.base_algorithm.hdpo_fc.model_gnn import (
    HDPOGNN,
    InstanceTensors,
    soft_allocation,
)
from static.src.base_algorithm.hdpo_fc.policy_hdpo import make_hdpo_policy
from static.src.base_algorithm.jasin_sinha.simulator import simulate
from static.src.base_algorithm.hdpo_fc.train_hdpo import build_instance


def _small_inst(seed: int = 93000, horizon: int = 300):
    return build_instance(seed, horizon=horizon)


def _small_model(inst, seed: int = 0) -> HDPOGNN:
    torch.manual_seed(seed)
    probe = InstanceTensors(inst)
    return HDPOGNN(probe.fc_feat_dim, probe.item_feat_dim, hidden=32, depth=2, mp_rounds=2)


# ---------------------------------------------------------------------------
def test_soft_allocation_feasibility():
    """x must be a feasible fractional assignment under random stock/caps."""
    torch.manual_seed(0)
    B, N, K = 16, 5, 6
    for _ in range(20):
        logits = torch.randn(B, N, K) * 3.0
        # random fractional stock incl. exact zeros; k=0 always feasible, cap 1
        stock = torch.rand(B, N, K) * 2.0
        stock[torch.rand(B, N, K) < 0.3] = 0.0
        feasible = torch.cat(
            [torch.ones(B, N, 1, dtype=torch.bool), stock[..., 1:] > 0], dim=-1
        )
        caps = torch.cat([torch.ones(B, N, 1), stock[..., 1:]], dim=-1)
        row_valid = torch.rand(B, N) < 0.8
        row_valid[:, 0] = True  # at least one valid row per batch element
        feasible &= row_valid.unsqueeze(-1)

        x = soft_allocation(logits, feasible, caps, n_iter=3)

        sums = x.sum(dim=-1)
        assert torch.allclose(sums[row_valid], torch.ones_like(sums[row_valid]), atol=1e-5)
        assert torch.all(x[~row_valid] == 0)
        assert torch.all(x <= caps + 1e-6), (x - caps).max()
        assert torch.all(x[~feasible] == 0)
        assert torch.all(x >= 0)


def test_soft_allocation_stockout_goes_fictitious():
    """An item with no real stock anywhere must be fully routed to k=0."""
    B, N, K = 1, 1, 6
    logits = torch.zeros(B, N, K)
    feasible = torch.zeros(B, N, K, dtype=torch.bool)
    feasible[..., 0] = True
    caps = torch.cat([torch.ones(B, N, 1), torch.zeros(B, N, K - 1)], dim=-1)
    x = soft_allocation(logits, feasible, caps)
    assert float(x[0, 0, 0]) == 1.0
    assert float(x[0, 0, 1:].sum()) == 0.0


# ---------------------------------------------------------------------------
def test_integer_policy_through_official_simulator():
    """Argmax-decoded HDPO policy must run a full official episode."""
    inst = _small_inst(horizon=500)
    model = _small_model(inst)
    pol = make_hdpo_policy(inst, model=model)
    res = simulate(
        inst, pol, policy_name="hdpo_test", seed=0,
        arrival_seed=147, policy_seed=147, pass_period=True, T=500,
    )
    assert res.horizon == 500
    assert res.total_cost > 0
    assert np.all(res.final_inventory[1:] >= 0)


# ---------------------------------------------------------------------------
def test_differentiable_total_cost():
    """Total simulated cost must backprop non-zero gradients to the GNN."""
    inst = _small_inst(horizon=200)
    model = _small_model(inst)
    sim = make_episode_batch([inst, inst], arrival_seeds=[11, 22])
    cost = sim.run(model, 0, sim.batch.T, tau=0.1)
    loss = cost.mean()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads, "no parameter received a gradient"
    total_norm = sum(float(g.abs().sum()) for g in grads)
    assert total_norm > 0


def test_cost_normalization_preserves_fixed_variable_ratio():
    """HDPO must use one common scale for c and b, not alter the objective."""
    inst = _small_inst(horizon=200)
    const = InstanceTensors(inst)
    k, i, j = 1, 0, 0
    raw_ratio = float(inst.b[k, j] / inst.c[k, i, j])
    scaled_ratio = float(const.t_b[k, j] / const.t_c[k, i, j])
    assert scaled_ratio == pytest.approx(raw_ratio, rel=1e-6)


def test_tbptt_matches_full_rollout_cost():
    """TBPTT segmenting must not change the forward cost (only the graph)."""
    inst = _small_inst(horizon=200)
    model = _small_model(inst)
    sim_full = make_episode_batch([inst], arrival_seeds=[7])
    c_full = sim_full.run(model, 0, sim_full.batch.T, tau=0.2)

    model.zero_grad()
    sim_seg = make_episode_batch([inst], arrival_seeds=[7])
    tot = 0.0
    t0 = 0
    while t0 < sim_seg.batch.T:
        t1 = min(t0 + 50, sim_seg.batch.T)
        sim_seg.detach_state()
        seg = sim_seg.run(model, t0, t1, tau=0.2)
        tot = tot + float(seg.sum().detach())
        t0 = t1
    assert abs(tot - float(c_full.sum())) < 1e-5 * float(c_full.sum())


# ---------------------------------------------------------------------------
def test_gate_tau_limit_approaches_integer_cost():
    """With tau tiny, the soft episode cost must approach the hard-indicator cost."""
    inst = _small_inst(horizon=300)
    model = _small_model(inst)
    tau = 1e-4

    sim = make_episode_batch([inst], arrival_seeds=[3])
    eb = sim.batch
    soft_total = torch.zeros(1)
    hard_total = torch.zeros(1)
    for t in range(eb.T):
        if not bool(eb.valid[0, t]):
            continue
        from static.src.base_algorithm.hdpo_fc.model_gnn import build_period_features

        feats = build_period_features(eb, sim.S, t, min_stock=0.0)
        logits = model(
            feats["fc_feats"], feats["item_feats"], feats["edge_feats"], feats["row_valid"]
        )
        x = soft_allocation(logits, feats["feasible"], feats["caps"])
        var = (x * feats["c_pair"]).sum(dim=(1, 2))
        u = x.sum(dim=1)
        soft_total = soft_total + var + (gate(u, tau) * feats["b_pair"]).sum(dim=-1)
        hard_total = hard_total + var + ((u > 1e-9).float() * feats["b_pair"]).sum(dim=-1)
        x_perm = x.permute(0, 2, 1)
        idx = feats["item_ids"].unsqueeze(1).expand(1, sim.S.shape[1], eb.N)
        delta = torch.zeros_like(sim.S).scatter_add(2, idx, x_perm)
        sim.S = torch.cat([sim.S[:, :1], sim.S[:, 1:] - delta[:, 1:]], dim=1)

    soft_v, hard_v = float(soft_total), float(hard_total)
    rel = abs(hard_v - soft_v) / hard_v
    print(f"\ntau=1e-4: soft={soft_v:,.2f} hard={hard_v:,.2f} rel diff={rel:.2e}")
    assert rel < 0.01


def test_gate_behavior_limits():
    u = torch.tensor([0.0, 0.5, 1.0, 3.0])
    g_small = gate(u, 1e-4)
    assert float(g_small[0]) == 0.0
    assert torch.all(g_small[1:] > 0.9999)
    g_large = gate(u, 10.0)
    assert torch.all(g_large < u / 10.0 + 1e-6)  # 1-exp(-x) <= x


# ---------------------------------------------------------------------------
def _train_args(out_dir, *, step_per_window: bool, total_steps: int = 40_000,
                window: int = 500, batch: int = 2, seed: int = 0):
    import argparse

    return argparse.Namespace(
        train_pool_size=0, train_seed_base=93000, train_seeds=[93000],
        test_seeds=[92002], total_episodes=0, total_steps=total_steps,
        batch=batch, lr=1e-3, lr_final=1e-3, lr_anneal_frac=1.0,
        hidden=32, depth=2, mp_rounds=2,
        tau_start=0.5, tau_end=0.05, tau_anneal_frac=1.0,
        tbptt_window=window, step_per_window=step_per_window, grad_clip=1.0,
        val_every=0, val_instance_seeds=[92012], val_arrival_seeds=[147],
        seed=seed, device="cpu",
        out=str(out_dir),
    )


def test_step_per_window_training(tmp_path):
    """--step-per-window: one optimizer step per TBPTT window position."""
    import json
    import math

    from static.src.base_algorithm.hdpo_fc.train_hdpo import train

    batch, window = 2, 500
    m_on = train(_train_args(tmp_path / "on", step_per_window=True))
    m_off = train(_train_args(tmp_path / "off", step_per_window=False))

    T = 10_000  # build_instance default horizon
    n_updates = m_on["n_updates"]
    # (a) gradient-step count: updates x windows-per-episode vs 1 per update
    assert m_on["grad_steps"] == n_updates * math.ceil(T / window)
    assert m_on["grad_steps"] >= 20
    assert m_off["grad_steps"] == n_updates

    # (b) finite costs, no NaN
    for m in (m_on, m_off):
        assert math.isfinite(m["final_metrics"]["mean_cost"])
        assert math.isfinite(m["final_metrics"]["grad_norm"])

    # (c) same seed -> identical first-window forward cost in both modes
    def first_window_cost(out_dir):
        rows = [
            json.loads(line)
            for line in (out_dir / "training_log.jsonl").read_text().splitlines()
            if json.loads(line)["type"] == "train"
        ]
        return rows[0]["first_window_cost"]

    assert first_window_cost(tmp_path / "on") == first_window_cost(tmp_path / "off")


# ---------------------------------------------------------------------------
# run_h2 divergence regression tests (NaN poisoning chain + gradient spikes)
# ---------------------------------------------------------------------------
def test_forward_backward_finite_extreme_states():
    """Stock-out / fractional-stock / end-of-horizon states must stay finite."""
    from static.src.base_algorithm.hdpo_fc.model_gnn import (
        EpisodeBatch,
        build_period_features,
    )

    inst = _small_inst(horizon=300)
    model = _small_model(inst)
    const = InstanceTensors(inst)
    stream = np.zeros(inst.T, dtype=np.int64)
    eb = EpisodeBatch.from_instances([const], [stream])

    for fill in (0.0, 1e-13, 0.5):
        S = const.t_S0.clone().unsqueeze(0)
        S[0, 1:, :] = fill
        S.requires_grad_(True)
        feats = build_period_features(eb, S, inst.T - 1, min_stock=0.0)
        logits = model(
            feats["fc_feats"], feats["item_feats"], feats["edge_feats"], feats["row_valid"]
        )
        x = soft_allocation(logits, feats["feasible"], feats["caps"])
        assert torch.isfinite(x).all()
        loss = (x * feats["c_pair"]).sum()
        g = torch.autograd.grad(loss, S)[0]
        assert torch.isfinite(g).all()


def test_soft_allocation_extreme_logits():
    """Huge and infinite logits must not produce non-finite allocations."""
    B, N, K = 4, 3, 6
    logits = torch.randn(B, N, K) * 1e6
    logits[0, 0, 0] = float("inf")
    logits[1, 0, 1] = float("-inf")
    feasible = torch.ones(B, N, K, dtype=torch.bool)
    caps = torch.rand(B, N, K) * 0.4
    caps[..., 0] = 2.0
    x = soft_allocation(logits, feasible, caps)
    assert torch.isfinite(x).all()
    assert torch.all(x <= caps + 1e-6)
    assert torch.allclose(x.sum(dim=-1), torch.ones(B, N), atol=1e-5)


def test_waterfilling_gradients_flow_at_depletion():
    """Near stock-out the water-filling Jacobian must be finite; and in the
    redistribution-active regime it must be nonzero (cap0 = 2.0 keeps the
    redistribution denominator >= 1; with cap0 = 1.0 the 1e-9 clamp bound and
    zeroed all gradients there)."""
    feasible = torch.ones(1, 1, 3, dtype=torch.bool)

    # extreme depletion: finite + feasible
    logits = torch.tensor([[[10.0, 30.0, 30.0]]], requires_grad=True)
    caps = torch.tensor([[[2.0, 1e-13, 1e-13]]])
    x = soft_allocation(logits, feasible, caps)
    assert torch.isfinite(x).all()
    assert torch.all(x <= caps + 1e-6)
    assert abs(float(x.sum()) - 1.0) < 1e-5

    # redistribution-active (two FCs with room): nonzero Jacobian through the
    # water-filling path. NB with k=0 as the ONLY FC with room, x0 = 1 - sum
    # of real caps identically, so a single-room construction is degenerate.
    logits = torch.tensor([[[0.0, 3.0, 0.0]]], requires_grad=True)
    caps = torch.tensor([[[2.0, 0.5, 0.5]]])
    x = soft_allocation(logits, feasible, caps)
    g = torch.autograd.grad(x[0, 0, 0], logits, retain_graph=True)[0]
    assert torch.isfinite(g).all()
    assert float(g.abs().max()) > 1e-6


def test_coverage_slope_bounded():
    """d(coverage)/dS <= 1/(2*floor) with the 1.0-unit demand floor."""
    from static.src.base_algorithm.hdpo_fc.model_gnn import (
        EpisodeBatch,
        build_period_features,
    )

    inst = _small_inst(horizon=300)
    const = InstanceTensors(inst)
    stream = np.zeros(inst.T, dtype=np.int64)
    eb = EpisodeBatch.from_instances([const], [stream])
    S = const.t_S0.clone().unsqueeze(0)
    S[0, 1:, :] = 0.3
    S.requires_grad_(True)
    feats = build_period_features(eb, S, inst.T - 1, min_stock=0.0)
    coverage = feats["edge_feats"][..., 3]
    g = torch.autograd.grad(coverage.sum(), S)[0]
    assert torch.isfinite(g).all()
    assert float(g.abs().max()) <= 0.5 + 1e-6


def test_grad_sentinel_blocks_inf_grads():
    """The training-loop sentinel must reject inf grads before clip/step."""
    from static.src.base_algorithm.hdpo_fc.train_hdpo import _grads_finite

    model = torch.nn.Linear(3, 3)
    before = [p.detach().clone() for p in model.parameters()]
    model.weight.grad = torch.full_like(model.weight, float("inf"))
    model.bias.grad = torch.zeros_like(model.bias)
    assert not _grads_finite(model)

    # mimic the loop: drop poisoned grads, skip the step
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    if not _grads_finite(model):
        opt.zero_grad()
    else:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    for p, b in zip(model.parameters(), before):
        assert torch.isfinite(p).all()
        assert torch.equal(p, b)

    # finite-but-huge grads still get clipped and stepped safely
    loss = (model(torch.ones(3)) * 1e8).sum()
    loss.backward()
    assert _grads_finite(model)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_pooled_policy_mixed_baskets_and_window_offset():
    """Batch padding and CUDA replay offsets must preserve single-episode scores."""
    from pathlib import Path
    from static.src.scenarios.jasin_sinha import Instance
    from static.src.base_algorithm.hdpo_fc.model_gnn import build_period_features

    data = Path(__file__).resolve().parents[3] / "data/instances/basic_20"
    instances = [Instance.load(data / f"basic_{i:03d}") for i in (1, 7)]
    model = HDPOGNN(33, 11, hidden=16, pool_stock=True)
    batch = make_episode_batch(instances, arrival_seeds=[111, 111]).batch
    t = 6001
    def scores(eb, period):
        x = build_period_features(eb, eb.S0, period)
        return model(x["fc_feats"], x["item_feats"], x["edge_feats"], x["row_valid"])
    baseline = scores(batch, t)
    for i, inst in enumerate(instances):
        single = make_episode_batch([inst], arrival_seeds=[111]).batch
        torch.testing.assert_close(scores(single, t)[0], baseline[i, :single.N])
    for name in ("q_idx", "j_idx", "valid", "item_ids", "row_valid", "order_len",
                 "lam_q_t", "lam_j_t", "basket_t"):
        setattr(batch, name, getattr(batch, name)[:, t:t+1])
    batch.period_offset = torch.tensor(float(t))
    torch.testing.assert_close(scores(batch, 0), baseline)
