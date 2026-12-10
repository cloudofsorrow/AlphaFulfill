"""Fulfillment policies for Jasin & Sinha (2015) §4.

Three policies share the same call signature:
    dispatcher(q, j, S, rng) -> dict[item -> facility]
where S is the current (mutable) inventory matrix (K, I).

Stock-out fallback: if the policy targets a real facility (k≥1) without stock,
we redirect that item to the fictitious facility (k=0). The fictitious facility
has infinite inventory and inflated cost.

Implemented:
  - make_ipfc:  IPFC (§4.1) — independent Bernoulli per item.
  - make_dpfc:  DPFC (§4.2) — shared U with line-partition for correlation.
  - make_myopic: Greedy myopic — solves a small subset enumeration per arrival.
  - make_fictitious_only: degenerate sanity check baseline.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from .dlp import DLPSolution


Dispatcher = Callable[[int, int, np.ndarray, np.random.Generator], dict[int, int]]


# ---------------------------------------------------------------------------
# IPFC (§4.1): per-item independent Bernoulli
# ---------------------------------------------------------------------------
def make_ipfc(sol: DLPSolution) -> Dispatcher:
    inst = sol.instance
    K = inst.n_facilities
    order_types = inst.order_types
    pi = sol.pi  # (Q, K, I, J)

    def dispatch(q: int, j: int, S: np.ndarray, rng: np.random.Generator) -> dict[int, int]:
        out: dict[int, int] = {}
        for i in order_types[q]:
            probs = pi[q, :, i, j]
            s = probs.sum()
            if s <= 0:
                # No allowed facility per LP — send to fictitious
                out[i] = 0
                continue
            probs = probs / s  # numerical safety
            k = int(rng.choice(K, p=probs))
            if k != 0 and S[k, i] <= 0:
                k = 0  # stock-out fallback
            out[i] = k
        return out

    return dispatch


# ---------------------------------------------------------------------------
# DPFC (§4.2): exact three-step construction from the paper.
#
# Step 1 — DECOMPOSE: for each facility k, decompose column vector u_k into
#          layers \tilde{u}_k^m (m=n..1) where each layer has exactly m equal
#          nonzero entries or is zero.
# Step 2 — Compute M_k^m = max_i \tilde{u}_{ki}^m, then L_k and H_{k,m} to form
#          the base partition \tilde{J}_{km} = [H_{k,m-1}, H_{k,m}).
# Step 3 — For each item i, map assigned intervals to facilities and reallocate
#          unassigned intervals so that total measure for facility k equals u_{ki}.
#
# Dispatch: draw a single U ~ U[0,1]; every item in the order uses the same U
#           and looks up its own precomputed partition.
# ---------------------------------------------------------------------------

def _dpfc_exact_precompute(
    sol: DLPSolution,
) -> dict[tuple[int, int], dict[int, tuple[np.ndarray, np.ndarray]]]:
    """Precompute exact DPFC line partitions per paper §4.2.

    Returns {(q, j): {item_i: (breakpoints, facilities)}}
    breakpoints[0]=0, breakpoints[-1]=1, and facilities[r] is the facility
    for the half-open interval [breakpoints[r], breakpoints[r+1]).
    """
    inst = sol.instance
    Q, K = inst.n_order_types, inst.n_facilities
    result: dict[tuple[int, int], dict[int, tuple[np.ndarray, np.ndarray]]] = {}

    for q in range(Q):
        items = inst.order_types[q]  # list of item indices in this order type
        n = len(items)
        if n == 0:
            continue

        for j in range(inst.n_regions):
            # Extract u[k, idx] = pi[q, k, item, j]  (idx = 0..n-1 within this q)
            u = np.zeros((K, n), dtype=float)
            for idx, i in enumerate(items):
                u[:, idx] = sol.pi[q, :, i, j]

            # ------------------------------------------------------------------
            # Step 1: DECOMPOSE  (paper pseudocode, m counts backwards n..1)
            # tilde_u[k, m, idx] = \tilde{u}_{k, item_idx}^m   (m = 1..n)
            # ------------------------------------------------------------------
            tilde_u = np.zeros((K, n + 1, n), dtype=float)
            for k in range(K):
                v = u[k, :].copy()
                for m in range(n, 0, -1):
                    nonzero_mask = v > 1e-15
                    r = int(np.count_nonzero(nonzero_mask))
                    if r < m:
                        tilde_u[k, m, :] = 0.0
                    else:
                        min_nonzero = float(np.min(v[nonzero_mask]))
                        tilde_u[k, m, nonzero_mask] = min_nonzero
                        v = v - tilde_u[k, m, :]

            # ------------------------------------------------------------------
            # Step 2: compute M_k^m, L_k, H_{k,m}
            # ------------------------------------------------------------------
            M = np.zeros((K, n + 1), dtype=float)  # M[k, m]
            for k in range(K):
                for m in range(1, n + 1):
                    M[k, m] = float(np.max(tilde_u[k, m, :]))

            # L_k  (L[0] = 0, L[K] = 1)
            L = np.zeros(K + 1, dtype=float)
            for k in range(1, K + 1):
                L[k] = L[k - 1] + sum((m / n) * M[k - 1, m] for m in range(1, n + 1))

            # H_{k,m}  (H[k, 0] = L_{k-1})
            H = np.zeros((K, n + 1), dtype=float)
            for k in range(K):
                H[k, 0] = L[k]
                for m in range(1, n + 1):
                    H[k, m] = H[k, m - 1] + (m / n) * M[k, m]

            # ------------------------------------------------------------------
            # Step 3: construct line partition for each item
            # ------------------------------------------------------------------
            item_partitions: dict[int, tuple[np.ndarray, np.ndarray]] = {}

            for idx, i in enumerate(items):
                # 3.1 — collect assigned / unassigned base intervals
                assigned: list[tuple[float, float, int]] = []      # (start, end, fac)
                unassigned: list[tuple[float, float]] = []         # (start, end)

                for k in range(K):
                    for m in range(1, n + 1):
                        start, end = float(H[k, m - 1]), float(H[k, m])
                        if end - start < 1e-15:
                            continue
                        if tilde_u[k, m, idx] > 1e-15:
                            assigned.append((start, end, k))
                        else:
                            unassigned.append((start, end))

                # 3.2-3.4 — deficits that must be covered from unassigned pool
                deficits: dict[tuple[int, int], float] = {}
                for k in range(K):
                    for m in range(1, n + 1):
                        if tilde_u[k, m, idx] > 1e-15:
                            needed = float(tilde_u[k, m, idx])          # = M[k,m]
                            have = (m / n) * M[k, m]                    # |\tilde{J}_{km}|
                            deficit = needed - have
                            if deficit > 1e-12:
                                deficits[(k, m)] = deficit

                # Sanity: unassigned measure == total deficit
                total_unassigned = sum(end - start for start, end in unassigned)
                total_deficit = sum(deficits.values())
                assert abs(total_unassigned - total_deficit) < 1e-9, (
                    f"DPFC precompute mismatch @ q={q},j={j},i={i}: "
                    f"unassigned={total_unassigned:.6f} deficit={total_deficit:.6f}"
                )

                # Greedy reallocation of unassigned intervals
                allocated: list[tuple[float, float, int]] = []
                unassigned_sorted = sorted(unassigned, key=lambda x: x[0])
                for start, end in unassigned_sorted:
                    pos, remaining = start, end - start
                    while remaining > 1e-12:
                        found = False
                        for (k, m), deficit in list(deficits.items()):
                            if deficit > 1e-12:
                                take = min(deficit, remaining)
                                allocated.append((pos, pos + take, k))
                                deficits[(k, m)] -= take
                                pos += take
                                remaining -= take
                                found = True
                                break
                        if not found:
                            break

                # Merge adjacent intervals with same facility
                all_intervals = sorted(assigned + allocated, key=lambda x: x[0])
                merged: list[list[float | int]] = []
                for s, e, fac in all_intervals:
                    if not merged:
                        merged.append([s, e, fac])
                    else:
                        last = merged[-1]
                        if last[2] == fac and abs(float(last[1]) - s) < 1e-12:
                            last[1] = e
                        else:
                            merged.append([s, e, fac])

                breakpoints = np.array([float(interval[0]) for interval in merged] + [1.0])
                facilities = np.array([int(interval[2]) for interval in merged], dtype=int)
                item_partitions[i] = (breakpoints, facilities)

            result[(q, j)] = item_partitions

    return result


def make_dpfc(sol: DLPSolution) -> Dispatcher:
    inst = sol.instance
    order_types = inst.order_types
    partitions = _dpfc_exact_precompute(sol)

    def dispatch(q: int, j: int, S: np.ndarray, rng: np.random.Generator) -> dict[int, int]:
        u = float(rng.random())
        out: dict[int, int] = {}
        item_parts = partitions.get((q, j), {})
        for i in order_types[q]:
            if i not in item_parts:
                out[i] = 0
                continue
            bps, facs = item_parts[i]
            if len(facs) == 0:
                # The (re)solve gave this item zero probability mass (e.g. the
                # estimated demand for (q, j) was exactly 0) but the arrival
                # happened anyway: fall back to the fictitious facility.
                out[i] = 0
                continue
            # Find interval containing u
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

    return dispatch


# ---------------------------------------------------------------------------
# Myopic: §5.1 — "simply sends each item in an order from the nearest facility
# that stocks it".  Per-item independent greedy: no consolidation awareness.
# ---------------------------------------------------------------------------
def make_myopic(inst) -> Dispatcher:
    """Paper's myopic: each item → nearest (cheapest c) facility with stock."""
    K = inst.n_facilities
    c = inst.c
    order_types = inst.order_types

    def dispatch(q: int, j: int, S: np.ndarray, rng: np.random.Generator) -> dict[int, int]:
        items = order_types[q]
        out: dict[int, int] = {}
        for i in items:
            best_k = 0          # fallback to fictitious
            best_c = float("inf")
            for k in range(1, K):   # real facilities only; skip fictitious
                if S[k, i] > 0 and c[k, i, j] < best_c:
                    best_c = c[k, i, j]
                    best_k = k
            out[i] = best_k
        return out

    return dispatch


# ---------------------------------------------------------------------------
# Trivial baseline: route everything to fictitious facility 0.
# Used for instance sanity checks and upper-bound reference.
# ---------------------------------------------------------------------------
def make_fictitious_only(inst) -> Dispatcher:
    order_types = inst.order_types

    def dispatch(q: int, j: int, S: np.ndarray, rng: np.random.Generator) -> dict[int, int]:
        return {i: 0 for i in order_types[q]}

    return dispatch
