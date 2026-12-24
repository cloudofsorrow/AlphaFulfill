# DISPATCH_STRATEGY:
# Decode the fixed presolve Artifact using the same remaining-future convention that
# presolve used: future = max(0, min(rate_horizon - t, T - t - 1)).
# If future == 0 (or T <= 1), all real-facility opportunity penalties are zero.
# If future > 0, the scarcity penalty for real facility-item pair (k,i) is
#   penalty = shadow_cap * max(0, 1 - S[k,i] / (preferred_rate[k,i] * future))
# and is clipped to [0, shadow_cap].
# For the current order we add these penalties to real facility variable costs,
# then make an order-level assignment minimizing current-order cost:
#   sum_i adjusted_c[assigned_k, i, j] + sum_{used k} b[k, j].
# Small cases are solved exactly by DP over used facilities; larger cases use a
# multi-start local search that explicitly consolidates facilities to save box fees.
import numpy as np


def _extract_artifact(artifact, K, I):
    """Return validated artifact fields, or None if absent/corrupt/schema-mismatched."""
    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return None

    try:
        preferred_rate = data.get("preferred_rate")
        if not isinstance(preferred_rate, np.ndarray):
            preferred_rate = np.asarray(preferred_rate, dtype=np.float64)
        else:
            preferred_rate = np.array(preferred_rate, dtype=np.float64, copy=True)

        if preferred_rate.shape != (K, I):
            return None

        shadow_cap = float(data.get("shadow_cap", 0.0))
        if not np.isfinite(shadow_cap) or shadow_cap < 0.0:
            return None

        rate_horizon = int(data.get("rate_horizon", 0))

        item_ids = data.get("item_ids")
        facility_ids = data.get("facility_ids")

        if item_ids is not None:
            if tuple(np.asarray(item_ids).ravel()) != tuple(range(I)):
                return None

        if facility_ids is not None:
            if tuple(np.asarray(facility_ids).ravel()) != tuple(range(K)):
                return None

        preferred_rate = np.where(np.isfinite(preferred_rate), preferred_rate, 0.0)
        preferred_rate[0, :] = 0.0

        return {
            "preferred_rate": preferred_rate,
            "shadow_cap": shadow_cap,
            "rate_horizon": rate_horizon,
        }
    except Exception:
        return None


def _compute_penalties(S, preferred_rate, shadow_cap, future, K, I):
    """Return real-facility scarcity penalties. Zero when future <= 0 or T <= 1."""
    penalty = np.zeros((K, I), dtype=np.float64)

    if future <= 0 or shadow_cap <= 0.0 or K <= 1:
        return penalty

    S_real = np.asarray(S, dtype=np.float64)[1:, :]
    rate_real = np.asarray(preferred_rate, dtype=np.float64)[1:, :]

    with np.errstate(divide="ignore", invalid="ignore"):
        denom = rate_real * float(future)
        ratio = np.ones_like(denom)
        ok = denom > 1e-12
        ratio[ok] = S_real[ok] / denom[ok]

        pen = shadow_cap * np.clip(1.0 - ratio, 0.0, None)

    pen = np.where(S_real <= 1e-12, shadow_cap, pen)
    pen = np.clip(pen, 0.0, shadow_cap)
    penalty[1:, :] = pen
    return penalty


def _build_costs(items, j, S, penalty, c, K):
    """Adjusted per-item costs for the current order, respecting live inventory."""
    m = len(items)
    item_cost = np.full((K, m), np.inf, dtype=np.float64)
    S_float = np.asarray(S, dtype=np.float64)

    for idx, item in enumerate(items):
        item_cost[0, idx] = float(c[0, item, j])
        for k in range(1, K):
            if S_float[k, item] > 1e-12:
                item_cost[k, idx] = float(c[k, item, j]) + float(penalty[k, item])

    return item_cost


def _solve_order_alloc(items, j, item_cost, box, K):
    """Order-level assignment minimizing adjusted item cost plus per-facility box fees."""
    m = len(items)
    if m == 0:
        return {}

    R = K - 1
    if R == 0:
        return {item: 0 for item in items}

    def exact_dp():
        fallback_bit = 1 << R
        dp = {0: (0.0, ())}

        for idx in range(m):
            ndp = {}
            for state, (cost, assign_tuple) in dp.items():
                for k in range(K):
                    val = item_cost[k, idx]
                    if not np.isfinite(val):
                        continue

                    if k == 0:
                        bit = fallback_bit
                        add_box = box[0] if not (state & bit) else 0.0
                    else:
                        bit = 1 << (k - 1)
                        add_box = box[k] if not (state & bit) else 0.0

                    ns = state | bit
                    nc = cost + val + add_box

                    old = ndp.get(ns)
                    if old is None or nc < old[0] - 1e-12:
                        ndp[ns] = (nc, assign_tuple + (k,))

            dp = ndp
            if not dp:
                break

        if not dp:
            return {item: 0 for item in items}

        best_state = min(dp, key=lambda s: dp[s][0])
        best_assign = dp[best_state][1]
        return {item: int(k) for item, k in zip(items, best_assign)}

    # Use exact DP only when the state count is bounded.
    est_exact_ops = (1 << (R + 1)) * (K + 1) * m
    if est_exact_ops <= 2_000_000:
        return exact_dp()

    def total(assign):
        used = set(assign)
        cost = 0.0
        for i, k in enumerate(assign):
            cost += item_cost[k, i]
        for k in used:
            cost += box[k]
        return cost

    def improve(assign):
        current_cost = total(assign)
        improved = True
        passes = 0

        while improved and passes < 20:
            improved = False
            passes += 1

            # Single-item moves
            for i in range(m):
                old_k = assign[i]
                old_val = item_cost[old_k, i]
                old_count = sum(1 for kk in assign if kk == old_k)
                old_box_share = box[old_k] if old_count == 1 else 0.0
                base = current_cost - old_val - old_box_share

                for k in range(K):
                    if k == old_k:
                        continue
                    val = item_cost[k, i]
                    if not np.isfinite(val):
                        continue

                    add_box = box[k] if k not in assign else 0.0
                    nc = base + val + add_box

                    if nc < current_cost - 1e-12:
                        old_assign_i = assign[i]
                        assign[i] = k
                        new_cost = total(assign)
                        if new_cost < current_cost - 1e-12:
                            current_cost = new_cost
                            improved = True
                            break
                        assign[i] = old_assign_i

                if improved:
                    break

            if improved:
                continue

            # Close or merge a used real facility
            used = set(assign)
            for old_k in list(used):
                if old_k == 0:
                    continue

                # Close old_k and send its items to fallback
                temp = assign[:]
                for i in range(m):
                    if temp[i] == old_k:
                        temp[i] = 0
                new_cost = total(temp)
                if new_cost < current_cost - 1e-12:
                    assign = temp
                    current_cost = new_cost
                    improved = True
                    break

                # Merge old_k into another facility
                for new_k in range(K):
                    if new_k == old_k:
                        continue
                    temp = assign[:]
                    for i in range(m):
                        if assign[i] == old_k:
                            temp[i] = new_k if np.isfinite(item_cost[new_k, i]) else 0
                    new_cost = total(temp)
                    if new_cost < current_cost - 1e-12:
                        assign = temp
                        current_cost = new_cost
                        improved = True
                        break

                if improved:
                    break

        return assign

    # Initial candidates
    candidates = []

    # All fallback
    candidates.append([0] * m)

    # Independent per-item variable-cost minimizer
    independent = [0] * m
    for i in range(m):
        best_k = 0
        best_val = item_cost[0, i]
        for k in range(1, K):
            val = item_cost[k, i]
            if np.isfinite(val) and val < best_val - 1e-12:
                best_val = val
                best_k = k
        independent[i] = best_k
    candidates.append(independent)

    # Greedy incremental order, original order and real-saving order
    def greedy(order):
        assign = [0] * m
        used = set()
        for idx in order:
            best_k = 0
            best_total = item_cost[0, idx] + (box[0] if 0 not in used else 0.0)
            for k in range(1, K):
                val = item_cost[k, idx]
                if not np.isfinite(val):
                    continue
                add_box = box[k] if k not in used else 0.0
                cand = val + add_box
                if cand < best_total - 1e-12:
                    best_total = cand
                    best_k = k
            assign[idx] = best_k
            used.add(best_k)
        return assign

    order_gap = []
    for idx in range(m):
        real_vals = [item_cost[k, idx] for k in range(1, K) if np.isfinite(item_cost[k, idx])]
        best_real = min(real_vals) if real_vals else np.inf
        order_gap.append((best_real - item_cost[0, idx], idx))
    order_gap = [idx for _, idx in sorted(order_gap)]

    candidates.append(greedy(list(range(m))))
    candidates.append(greedy(order_gap))

    # One-facility consolidation candidates for facilities with low adjusted item cost
    scores = []
    for k in range(1, K):
        s = 0.0
        feasible = True
        for i in range(m):
            val = item_cost[k, i]
            if not np.isfinite(val):
                feasible = False
                break
            s += val
        if feasible:
            scores.append((s, k))
    scores.sort()
    for _, k in scores[:15]:
        candidates.append([k if np.isfinite(item_cost[k, i]) else 0 for i in range(m)])

    best_assign = None
    best_cost = np.inf
    for cand in candidates:
        improved = improve(cand[:])
        c = total(improved)
        if c < best_cost - 1e-12:
            best_cost = c
            best_assign = improved

    if best_assign is None:
        best_assign = [0] * m

    return {item: int(k) for item, k in zip(items, best_assign)}


def dispatch(q, j, S, rng, artifact, t, T):
    """Public order-level dispatch interface."""
    S_arr = np.asarray(S, dtype=np.float64)
    K, I = S_arr.shape

    items = list(inst.order_types[q])

    c = np.asarray(inst.c, dtype=np.float64)
    b_arr = np.asarray(inst.b, dtype=np.float64)
    if b_arr.ndim == 1:
        box = b_arr.copy()
    else:
        box = b_arr[:, j].copy()

    artifact_info = _extract_artifact(artifact, K, I)

    if artifact_info is None:
        preferred_rate = np.zeros((K, I), dtype=np.float64)
        shadow_cap = 0.0
        rate_horizon = 0
    else:
        preferred_rate = artifact_info["preferred_rate"]
        shadow_cap = artifact_info["shadow_cap"]
        rate_horizon = artifact_info["rate_horizon"]

    future = 0
    if T > 1 and artifact_info is not None:
        future = max(0, min(rate_horizon - int(t), int(T) - int(t) - 1))

    penalty = _compute_penalties(S_arr, preferred_rate, shadow_cap, future, K, I)
    item_cost = _build_costs(items, j, S_arr, penalty, c, K)

    return _solve_order_alloc(items, j, item_cost, box, K)