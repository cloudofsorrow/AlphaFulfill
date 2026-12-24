# DISPATCH_STRATEGY: Decode the Artifact's preferred_rate into per-unit scarcity penalties
# via penalty = shadow_cap * max(0, 1 - S / (preferred_rate * future_periods)), with
# future_periods = max(0, T - t - 1) so terminal periods have zero scarcity penalty.
# Then choose an order-level allocation minimizing item variable costs plus per-used-facility
# box fees plus decoded scarcity penalties, using exact subset enumeration for small facility
# counts and a bounded add/drop/swap local search for larger instances. Missing/corrupt
# artifacts fall back to zero penalties but still use order-level box-aware optimization.

import numpy as np


def _parse_artifact(artifact, K, I):
    """Return (preferred_rate, shadow_cap) or None if the artifact is unusable."""
    if artifact is None:
        return None

    if isinstance(artifact, dict):
        data = artifact
    elif hasattr(artifact, "data"):
        data = artifact.data
    else:
        try:
            data = artifact_data(artifact, None)
        except Exception:
            data = None

    if not isinstance(data, dict):
        return None

    try:
        preferred_rate = data.get("preferred_rate")
        shadow_cap = data.get("shadow_cap")
        if preferred_rate is None or shadow_cap is None:
            return None

        preferred_rate = np.array(preferred_rate, dtype=np.float64, copy=True)
        shadow_cap = float(shadow_cap)

        if preferred_rate.shape != (K, I):
            return None
        if not np.isfinite(preferred_rate).all():
            preferred_rate = np.nan_to_num(preferred_rate, nan=0.0, posinf=0.0, neginf=0.0)
        if not np.isfinite(shadow_cap) or shadow_cap < 0.0:
            return None

        # Artifact contract: fallback row is always zero.
        preferred_rate[0, :] = 0.0
        return preferred_rate, max(shadow_cap, 0.0)
    except Exception:
        return None


def _compute_penalties(preferred_rate, shadow_cap, S, t, T):
    """Decode the artifact's preferred_rate into real-facility scarcity penalties."""
    K = S.shape[0]
    penalty = np.zeros_like(S, dtype=np.float64)
    if K <= 1:
        return penalty

    future_periods = max(0, T - t - 1)
    if future_periods <= 0:
        return penalty

    target = preferred_rate[1:, :] * future_periods
    stock = S[1:, :].astype(np.float64)

    valid = target > 1e-12
    ratio = np.ones_like(target)
    np.divide(stock, target, out=ratio, where=valid)

    real_penalty = np.where(
        valid,
        shadow_cap * np.maximum(0.0, 1.0 - ratio),
        0.0,
    )
    real_penalty = np.clip(real_penalty, 0.0, shadow_cap)

    penalty[1:, :] = real_penalty
    return penalty


def _evaluate_used_facilities(used_facilities, items, j, S, c, b, penalty):
    """Cost a full order assignment given a set of facilities that may be used.

    Returns (cost, assignment) or (None, None) if infeasible.
    """
    if not used_facilities:
        return None, None

    assignment = {}
    total_cost = 0.0

    for i in items:
        i = int(i)
        best_k = None
        best_val = float("inf")

        for k in used_facilities:
            k = int(k)
            if k != 0 and S[k, i] <= 0:
                continue

            val = float(c[k, i, j])
            if k != 0:
                val += float(penalty[k, i])

            # Deterministic tie-break: prefer a real facility over fallback.
            if val < best_val - 1e-12 or (
                val <= best_val + 1e-12 and k != 0 and best_k == 0
            ):
                best_val = val
                best_k = k

        if best_k is None:
            return None, None

        assignment[i] = best_k
        total_cost += best_val

    # Box fees are charged once per facility actually used by this order.
    actual_used = set(assignment.values())
    for k in actual_used:
        total_cost += float(b[int(k), j])

    return total_cost, assignment


def _choose_assignment(items, j, S, c, b, penalty):
    """Choose an order-level assignment minimizing actual costs plus decoded penalties."""
    items = [int(i) for i in items]
    if not items:
        return {}

    K = int(S.shape[0])

    # All candidate facilities: fallback plus any real facility that can serve at least one item.
    cand = [0]
    for k in range(1, K):
        if any(S[k, i] > 0 for i in items):
            cand.append(k)

    # Exact enumeration for small and moderate candidate sets.
    exact_work = (1 << len(cand)) * len(items)
    if len(cand) <= 14 and exact_work <= 250000:
        best_cost = None
        best_assign = None
        n = len(cand)
        for mask in range(1, 1 << n):
            used = {cand[idx] for idx in range(n) if (mask >> idx) & 1}
            cost, assign = _evaluate_used_facilities(used, items, j, S, c, b, penalty)
            if cost is None:
                continue
            if best_cost is None or cost < best_cost - 1e-12:
                best_cost = cost
                best_assign = assign
        if best_assign is not None:
            return best_assign

    # Build starts and, for large K, a bounded search candidate set.
    singles = []
    for k in cand:
        if k == 0:
            continue
        cost, _ = _evaluate_used_facilities({k}, items, j, S, c, b, penalty)
        if cost is not None:
            singles.append((cost, int(k)))
    singles.sort(key=lambda x: x[0])

    if len(cand) <= 40:
        search_cand = list(cand)
    else:
        search_cand = [0]
        for _, k in singles[:25]:
            search_cand.append(k)

        # Add facilities that are cheap for individual items, even if not best as a single facility.
        for i in items:
            item_candidates = []
            for k in cand:
                if k == 0:
                    continue
                val = float(c[k, i, j]) + float(penalty[k, i])
                item_candidates.append((val, int(k)))
            item_candidates.sort(key=lambda x: x[0])
            for _, k in item_candidates[:3]:
                search_cand.append(k)

        search_cand = list(dict.fromkeys(search_cand))

    def _local_search(start_used):
        """Add/drop/swap local search from a starting facility set."""
        used = set(start_used)
        cur_cost, cur_assign = _evaluate_used_facilities(used, items, j, S, c, b, penalty)
        if cur_cost is None:
            return None, None

        while True:
            best_used = used
            best_cost = cur_cost
            best_assign = cur_assign

            # Add one facility.
            for k in search_cand:
                if k in used:
                    continue
                nu = used | {k}
                cost, assign = _evaluate_used_facilities(nu, items, j, S, c, b, penalty)
                if cost is not None and cost < best_cost - 1e-12:
                    best_used = nu
                    best_cost = cost
                    best_assign = assign

            # Remove one facility.
            for k in used:
                if len(used) <= 1:
                    continue
                nu = used - {k}
                cost, assign = _evaluate_used_facilities(nu, items, j, S, c, b, penalty)
                if cost is not None and cost < best_cost - 1e-12:
                    best_used = nu
                    best_cost = cost
                    best_assign = assign

            # Swap one used facility with one unused facility.
            for k_add in search_cand:
                if k_add in used:
                    continue
                for k_rem in used:
                    nu = used - {k_rem} | {k_add}
                    cost, assign = _evaluate_used_facilities(nu, items, j, S, c, b, penalty)
                    if cost is not None and cost < best_cost - 1e-12:
                        best_used = nu
                        best_cost = cost
                        best_assign = assign

            if best_used != used:
                used = best_used
                cur_cost = best_cost
                cur_assign = best_assign
            else:
                break

        return cur_cost, cur_assign

    starts = [{0}]
    for _, k in singles[:8]:
        starts.append({k})

    # Add a few promising two-facility starts to help split assignments.
    top_singles = [k for _, k in singles[:10]]
    pair_starts = []
    for a_idx in range(len(top_singles)):
        for b_idx in range(a_idx + 1, len(top_singles)):
            used = {top_singles[a_idx], top_singles[b_idx]}
            cost, _ = _evaluate_used_facilities(used, items, j, S, c, b, penalty)
            if cost is not None:
                pair_starts.append((cost, used))
    pair_starts.sort(key=lambda x: x[0])
    for _, used in pair_starts[:5]:
        starts.append(set(used))

    global_best_cost = None
    global_best_assign = None
    seen_starts = set()
    for start in starts:
        fs = frozenset(start)
        if fs in seen_starts:
            continue
        seen_starts.add(fs)

        cost, assign = _local_search(start)
        if cost is not None and (global_best_cost is None or cost < global_best_cost - 1e-12):
            global_best_cost = cost
            global_best_assign = assign

    if global_best_assign is not None:
        return global_best_assign

    # Should never happen because {0} is feasible, but keep a defensive fallback.
    return {i: 0 for i in items}


def dispatch(q, j, S, rng, artifact, t, T):
    """Return a complete order-level facility assignment for order (q, j)."""

    items = [int(i) for i in inst.order_types[q]]
    if not items:
        return {}

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S_np = np.asarray(S, dtype=np.float64)
    K, I = S_np.shape

    parsed = _parse_artifact(artifact, K, I)
    if parsed is None:
        preferred_rate = np.zeros((K, I), dtype=np.float64)
        shadow_cap = 0.0
    else:
        preferred_rate, shadow_cap = parsed

    penalty = _compute_penalties(preferred_rate, shadow_cap, S_np, t, T)

    allocation = _choose_assignment(items, j, S_np, c, b, penalty)

    return {int(i): int(k) for i, k in allocation.items()}