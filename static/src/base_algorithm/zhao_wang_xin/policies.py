"""Zhao, Wang & Xin (2025) Myopic policy, adapted to the general network.

Paper: "Multi-item Online Order Fulfillment in a Two-Layer Network",
Operations Research (2025).  The paper studies a two-layer RDC--FDC
network: one FDC with finite inventory, one RDC with infinite inventory,
homogeneous fixed costs f_F / f_R per order and homogeneous variable
costs c_F / c_R per unit.  Their Myopic policy fulfills each incoming
order at the lowest immediate cost given current FDC inventory; in that
homogeneous two-DC setting the cost comparison reduces to closed-form
order-size thresholds alpha* (all items in stock at the FDC) and beta*
(partial stockout), with ties broken toward the FDC before stockout and
toward the RDC during stockout.

Adaptation to the general Jasin--Sinha network used in this repository:

- the fictitious facility k=0 plays the role of the RDC: infinite
  inventory, inflated variable cost, and its own per-order fixed cost
  b[0, j] (the simulator charges it whenever the dummy is used);
- the real facilities k=1..K-1 play the role of the FDC layer: finite
  stock S[k, i], heterogeneous variable costs c[k, i, j] and per-order
  fixed (box) costs b[k, j].

With heterogeneous facility-dependent costs the alpha*/beta* closed
forms no longer exist, so the policy is implemented in its original
definition: per-order exact minimization of the immediate cost

    min_sigma  sum_i c[sigma(i), i, j] + sum_{k in used(sigma)} b[k, j]
    s.t.       sigma(i) = 0  or  S[sigma(i), i] > 0.

Specialized to one real facility with homogeneous costs this is exactly
Zhao et al.'s Myopic: the two threshold rules are the closed form of
this comparison in that case (including the no-split observations).

Exactness: given the set U of real facilities used by an order, every
item independently takes its cheapest feasible option in U ∪ {0}, so
enumerating all subsets U of real facilities yields the exact optimum.
Per-order cost is O(2^(K-1) * K * |order|): trivial for the canonical
K=6 network, but exponential in K for larger ones.

The policy is deterministic and forecast-free; it does no offline
optimization (offline_solve_sec = 0).
"""

from __future__ import annotations

from typing import Callable

import numpy as np


Dispatcher = Callable[[int, int, np.ndarray, np.random.Generator], dict[int, int]]


def _make_subset_myopic_policy(inst, max_real_per_order: int | None) -> Dispatcher:
    """Per-order minimization of immediate fulfillment cost.

    ``max_real_per_order=None`` enumerates all subsets of real facilities
    (exact optimum).  ``max_real_per_order=1`` restricts each order to at
    most one real facility plus the dummy, i.e. each order is handled
    inside a single (FDC=k, RDC=dummy) two-layer pair as in the original
    paper's network structure; the best pair wins.
    """
    K = inst.n_facilities
    n_real = K - 1
    c = np.asarray(inst.c, dtype=float)
    b = np.asarray(inst.b, dtype=float)
    order_types = inst.order_types

    # Subsets of real facilities as boolean rows, shape (n_subsets, n_real).
    n_subsets = 1 << n_real
    subset_mask = (
        (np.arange(n_subsets)[:, None] >> np.arange(n_real)[None, :]) & 1
    ).astype(bool)
    if max_real_per_order is not None:
        keep = subset_mask.sum(axis=1) <= max_real_per_order
        subset_mask = subset_mask[keep]
    real_index = np.arange(n_real)

    def dispatch(q: int, j: int, S: np.ndarray, rng: np.random.Generator) -> dict[int, int]:
        items = order_types[q]
        var = c[:, list(items), j]                                # (K, n)
        avail = S[1:, :][:, list(items)] > 0                      # (n_real, n)
        real_cost = np.where(avail, var[1:], np.inf)              # (n_real, n)
        dummy_cost = var[0]                                       # (n,)

        # cand[s, r, i]: variable cost of item i at real facility r under subset s.
        cand = np.where(subset_mask[:, :, None], real_cost[None], np.inf)
        v_real = cand.min(axis=1)                                 # (NS, n)
        arg_real = cand.argmin(axis=1)                            # (NS, n)
        # Prefer the dummy on exact variable-cost ties (fee-favourable).
        use_dummy = dummy_cost[None] <= v_real                    # (NS, n)
        v = np.where(use_dummy, dummy_cost[None], v_real)

        one_hot = arg_real[:, None, :] == real_index[None, :, None]
        used_real = (one_hot & ~use_dummy[:, None, :]).any(axis=2)   # (NS, n_real)
        used_any_dummy = use_dummy.any(axis=1)                         # (NS,)

        total = v.sum(axis=1) + used_real @ b[1:, j] + used_any_dummy * b[0, j]
        best = int(np.argmin(total))

        return {
            i: 0 if use_dummy[best, col] else int(arg_real[best, col]) + 1
            for col, i in enumerate(items)
        }

    return dispatch


def make_zhao_myopic_policy(inst) -> Dispatcher:
    """Exact per-order myopic: any subset of real facilities may be used."""
    return _make_subset_myopic_policy(inst, max_real_per_order=None)


def make_zhao_myopic_pair_policy(inst) -> Dispatcher:
    """Pair-restricted myopic: each order uses at most one real FC + dummy.

    Every real facility k is treated as the FDC of a virtual two-layer
    (FDC=k, RDC=dummy) pair; the order is fulfilled inside the cheapest
    pair, mirroring the single RDC--FDC network of the original paper.
    Per-order cost is O(K * |order|) instead of O(2^(K-1) * K * |order|),
    so this variant scales to large facility counts.
    """
    return _make_subset_myopic_policy(inst, max_real_per_order=1)
