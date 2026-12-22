# PRESOLVE_PURPOSE: Provide expected per-period target rates by real facility and item,
# computed from a fast no-stock deterministic order-type assignment over the post-arrival
# remaining horizon (rate_horizon = max(1, T-1)). Dispatch decodes these rates into
# inventory scarcity penalties using the same local opportunity-cost cap stored in the artifact.
#
# The cap uses the corrected worst-case fallback penalty, per human audit:
#   local_cap[k, i] = max(0, max_j(c[0,i,j] - c[k,i,j] + b[0,j]))
# It deliberately does NOT subtract b[k,j].
#
# ARTIFACT_DATA_SCHEMA:
# {
#   "preferred_rate": (K, I) float32 array, K=inst.n_facilities, I=number of items.
#                     preferred_rate[0, :] is always zero.
#   "local_cap":      (K, I) float32 array. local_cap[0, :] is always zero.
#                     local_cap[k, i] = max(0, max_j(c[0,i,j] - c[k,i,j] + b[0,j])).
#   "rate_horizon": int, the number of future periods used to encode preferred_rate (max(1, T-1)).
#   "item_ids": (I,) int32 array.
#   "facility_ids": (K,) int32 array.
# }
#
# DISPATCH DECODE FORMULA (must be matched):
#   future_periods = max(0, T - t - 1)
#   target = preferred_rate[k, i] * future_periods
#   penalty = local_cap[k, i] * max(0, 1 - S[k, i] / target)   when target > 0, else 0.

import numpy as np


def _as_3d(inst):
    """Return c (K,I,J) and b (K,J) arrays from instance data."""
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    if c.ndim == 2:
        c = c[:, :, None]
    if b.ndim == 1:
        b = b[:, None]

    return c, b


def _compute_local_cap(inst):
    """Per-item worst-case saving from using a real facility instead of fallback.

    Cap formula: c[0,i,j] - c[k,i,j] + b[0,j], floored at zero.
    The fallback box fee b[0,j] is included in full; b[k,j] is never subtracted.
    """
    c, b = _as_3d(inst)
    K, I, _J = c.shape
    cap = np.zeros((K, I), dtype=np.float64)

    if K <= 1:
        return cap

    b0 = b[0:1, :]  # (1, J)

    for k in range(1, K):
        gap = c[0] - c[k] + b0  # (I, J)
        cap[k, :] = np.maximum(np.max(gap, axis=1), 0.0)

    cap[0, :] = 0.0
    return cap


def _best_flow_assignment(c, b, items, j, K):
    """Return a near-optimal order-level facility assignment for one order type.

    This exactly charges box fees for the deterministic flow order rather than
    using a fractional facility-opening relaxation. It is cheap per order type
    and ignores capacity because the resulting usage is a demand-rate target,
    not a capacity-feasible plan.
    """
    m = len(items)
    if m == 0:
        return np.zeros(0, dtype=np.int64)

    item_idx = np.asarray(items, dtype=np.int64)
    starts = []

    # Per-item best variable cost, ignoring fixed box fee.
    starts.append(np.argmin(c[:, item_idx, j], axis=0).astype(np.int64))

    # Per-item best with equal box-fee share.
    share_b = b[:, j] / max(1, m)
    starts.append(np.argmin(c[:, item_idx, j] + share_b[:, None], axis=0).astype(np.int64))

    # Single-facility consolidation candidates.
    for k in range(K):
        starts.append(np.full(m, k, dtype=np.int64))

    def local_search(assign_in):
        assign = assign_in.copy()
        counts = np.zeros(K, dtype=np.int64)
        for k in assign:
            counts[k] += 1

        total = float(np.sum(c[assign, item_idx, j]))
        total += float(np.sum(b[:, j] * (counts > 0)))

        for _ in range(4):
            improved = False

            for col, item in enumerate(items):
                a = int(assign[col])

                for cand in range(K):
                    if cand == a:
                        continue

                    delta_item = float(c[cand, item, j] - c[a, item, j])
                    delta_box = 0.0

                    if counts[a] == 1:
                        delta_box -= float(b[a, j])
                    if counts[cand] == 0:
                        delta_box += float(b[cand, j])

                    if delta_item + delta_box < -1e-12:
                        counts[a] -= 1
                        counts[cand] += 1
                        assign[col] = cand
                        total += delta_item + delta_box
                        improved = True

            if not improved:
                break

        return assign, total

    best_assign = None
    best_total = np.inf

    for start in starts:
        assign, total = local_search(start)
        if total < best_total - 1e-12:
            best_total = total
            best_assign = assign.copy()

    return best_assign


def _compute_preferred_rate(flow_orders, K, I, H, c, b):
    """Convert no-stock deterministic order-type assignment to expected per-period usage."""
    usage = np.zeros((K, I), dtype=np.float64)

    for _q, items, j, d in flow_orders:
        if d <= 1e-12:
            continue

        assign = _best_flow_assignment(c, b, items, j, K)

        for col, item in enumerate(items):
            k = int(assign[col])
            if k > 0:
                usage[k, item] += d

    return usage / H


def presolve(inst):
    c, b = _as_3d(inst)
    K, I, J = c.shape

    S = np.asarray(inst.S, dtype=np.float64)
    if S.shape != (K, I):
        K, I = S.shape

    lam = np.asarray(inst.lam, dtype=np.float64)
    if lam.ndim != 2:
        raise ValueError("inst.lam must be a 2D array")

    T_int = int(inst.T)
    rate_horizon = max(1, T_int - 1)

    local_cap = _compute_local_cap(inst)

    zero_data = {
        "preferred_rate": np.zeros((K, I), dtype=np.float32),
        "local_cap": local_cap.astype(np.float32),
        "rate_horizon": rate_horizon,
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    if T_int <= 1:
        return Artifact(
            id="no_stock_order_rates",
            description=(
                "Zero preferred rates because there are no future periods after the "
                "current arrival. Dispatch will assign using current costs only."
            ),
            form=(
                "Top-level keys: preferred_rate (K,I float32), local_cap (K,I float32), "
                "rate_horizon int, item_ids (I,), facility_ids (K,)."
            ),
            data=zero_data,
        )

    H = float(rate_horizon)

    flow_orders = []
    for q, items_tuple in enumerate(inst.order_types):
        items = list(items_tuple)
        if not items:
            continue
        for j in range(J):
            d = float(lam[q, j]) * H
            if d > 1e-12:
                flow_orders.append((q, items, j, d))

    if not flow_orders:
        return Artifact(
            id="no_stock_order_rates",
            description=(
                "Zero preferred rates because there are no positive expected future arrivals. "
                "Dispatch will assign using current costs only."
            ),
            form=(
                "Top-level keys: preferred_rate (K,I float32), local_cap (K,I float32), "
                "rate_horizon int, item_ids (I,), facility_ids (K,)."
            ),
            data=zero_data,
        )

    preferred_rate = _compute_preferred_rate(flow_orders, K, I, H, c, b)
    preferred_rate[0, :] = 0.0

    data = {
        "preferred_rate": preferred_rate.astype(np.float32),
        "local_cap": local_cap.astype(np.float32),
        "rate_horizon": rate_horizon,
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="no_stock_order_rates",
        description=(
            "Expected per-period target rates by real facility/item from a fast no-stock "
            "deterministic order-type assignment over the future horizon after the current "
            "arrival (T-1 periods). Dispatch decodes each rate into a scarcity penalty using "
            "the same corrected local opportunity-cost cap stored in the artifact."
        ),
        form=(
            "Artifact.data has keys: preferred_rate (float32 array shape (K,I)); "
            "local_cap (float32 array shape (K,I)); rate_horizon (int, max(1,T-1)); "
            "item_ids (int32 array shape (I,)); facility_ids (int32 array shape (K,)). "
            "preferred_rate[0,:] and local_cap[0,:] are zero. "
            "Dispatch decodes: future=max(0,T-t-1); "
            "target=preferred_rate[k,i]*future; "
            "penalty=local_cap[k,i]*max(0,1-S[k,i]/target) if target>0 else 0; "
            "local_cap[k,i]=max(0,max_j(c[0,i,j]-c[k,i,j]+b[0,j]))."
        ),
        data=data,
    )