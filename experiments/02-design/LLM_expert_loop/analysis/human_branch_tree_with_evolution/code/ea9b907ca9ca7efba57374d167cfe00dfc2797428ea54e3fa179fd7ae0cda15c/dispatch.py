# DISPATCH_STRATEGY: Decode preferred_rate using the artifact's stored rate_horizon as
# future = max(1, rate_horizon - t). Convert each real facility/item pair into an
# effective cost: variable cost + shadow_cap * max(0, 1 - stock/target). Then choose
# a box-aware order-level assignment by a bounded facility-location local search that
# starts from promising initial candidates and improves via single-item moves and
# facility merges. Box fees are charged exactly once per used facility in every cost
# evaluation. Falls back to raw stock-aware costs only if the artifact is malformed.

import numpy as np


def _validate_artifact(inst, data):
    if not isinstance(data, dict):
        return None

    K = inst.n_facilities
    I = inst.S.shape[1]

    try:
        pref = np.asarray(data.get("preferred_rate"), dtype=np.float64)
        if pref.shape != (K, I):
            return None
        pref = np.nan_to_num(pref, nan=0.0, posinf=0.0, neginf=0.0)

        shadow_cap = float(data.get("shadow_cap"))
        if not np.isfinite(shadow_cap) or shadow_cap <= 0.0:
            return None

        rate_horizon = int(data.get("rate_horizon"))
        if rate_horizon < 0:
            return None
    except Exception:
        return None

    item_ids = data.get("item_ids")
    if item_ids is not None:
        try:
            item_ids_arr = np.asarray(item_ids, dtype=np.int64)
            if item_ids_arr.shape != (I,) or not np.array_equal(
                item_ids_arr, np.arange(I, dtype=np.int64)
            ):
                return None
        except Exception:
            return None

    facility_ids = data.get("facility_ids")
    if facility_ids is not None:
        try:
            facility_ids_arr = np.asarray(facility_ids, dtype=np.int64)
            if facility_ids_arr.shape != (K,) or not np.array_equal(
                facility_ids_arr, np.arange(K, dtype=np.int64)
            ):
                return None
        except Exception:
            return None

    return {
        "preferred_rate": pref,
        "shadow_cap": shadow_cap,
        "rate_horizon": max(1, rate_horizon),
    }


def _effective_cost_matrix(inst, q, j, S, pref, shadow_cap, future):
    items = list(inst.order_types[q])
    K = inst.n_facilities
    n = len(items)
    C = np.full((K, n), np.inf, dtype=np.float64)

    for k in range(K):
        for idx, item in enumerate(items):
            if k > 0:
                stock = float(S[k, item])
                if stock < 1.0:
                    continue

                target = float(pref[k, item]) * future
                if target <= 0.0:
                    pen = 0.0
                else:
                    ratio = stock / target
                    pen = shadow_cap * max(0.0, 1.0 - ratio)

                C[k, idx] = float(inst.c[k, item, j]) + pen
            else:
                C[k, idx] = float(inst.c[k, item, j])

    return C


def _raw_cost_matrix(inst, q, j, S):
    items = list(inst.order_types[q])
    K = inst.n_facilities
    n = len(items)
    C = np.full((K, n), np.inf, dtype=np.float64)

    for k in range(K):
        for idx, item in enumerate(items):
            if k > 0:
                if float(S[k, item]) < 1.0:
                    continue
            C[k, idx] = float(inst.c[k, item, j])

    return C


def _compute_cost(assign, C, B):
    total = 0.0
    used = set()

    for i, f in enumerate(assign):
        total += C[f, i]
        used.add(int(f))

    for f in used:
        total += B[f]

    return total


def _local_search(C, B):
    K, n = C.shape

    # Initial candidates
    candidates = []

    assign0 = [0] * n
    candidates.append((assign0, _compute_cost(assign0, C, B)))

    # Per-item greedy including box fee when each item is considered alone.
    assign1 = []
    for i in range(n):
        best_f = 0
        best_val = C[0, i] + B[0]
        for f in range(1, K):
            cf = C[f, i]
            if np.isfinite(cf):
                val = cf + B[f]
                if val < best_val - 1e-12:
                    best_val = val
                    best_f = f
        assign1.append(best_f)
    candidates.append((assign1, _compute_cost(assign1, C, B)))

    # All items to a single real facility, if feasible and plausibly useful.
    for f in range(1, K):
        all_finite = True
        any_cheaper_than_fallback = False
        for i in range(n):
            cf = C[f, i]
            if not np.isfinite(cf):
                all_finite = False
                break
            if cf < C[0, i]:
                any_cheaper_than_fallback = True

        if all_finite and (B[f] < B[0] or any_cheaper_than_fallback):
            assign_f = [f] * n
            candidates.append((assign_f, _compute_cost(assign_f, C, B)))

    assign, cost = min(candidates, key=lambda x: x[1])

    cand_per_item = []
    for i in range(n):
        cand = [0] if np.isfinite(C[0, i]) else []
        for f in range(1, K):
            if np.isfinite(C[f, i]):
                cand.append(f)
        cand_per_item.append(cand)

    max_steps = 30
    steps = 0

    while steps < max_steps:
        steps += 1
        improved = False

        # Single-item moves.
        for i in range(n):
            old_f = assign[i]
            for new_f in cand_per_item[i]:
                if new_f == old_f:
                    continue

                new_assign = assign.copy()
                new_assign[i] = new_f
                new_cost = _compute_cost(new_assign, C, B)

                if new_cost < cost - 1e-12:
                    assign = new_assign
                    cost = new_cost
                    improved = True
                    break

            if improved:
                break

        if improved:
            continue

        # Merge all items from one used facility into another facility.
        used = {int(f) for f in assign}
        for source_f in list(used):
            indices = [i for i, f in enumerate(assign) if int(f) == source_f]
            if not indices:
                continue

            for target_f in range(K):
                if target_f == source_f:
                    continue

                ok = True
                for i in indices:
                    if not np.isfinite(C[target_f, i]):
                        ok = False
                        break
                if not ok:
                    continue

                new_assign = assign.copy()
                for i in indices:
                    new_assign[i] = target_f

                new_cost = _compute_cost(new_assign, C, B)
                if new_cost < cost - 1e-12:
                    assign = new_assign
                    cost = new_cost
                    improved = True
                    break

            if improved:
                break

        if improved:
            continue

        break

    return assign


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    K = inst.n_facilities
    B = np.asarray(inst.b, dtype=np.float64)[:, j]

    data = artifact_data(artifact, default=None)
    art_info = _validate_artifact(inst, data)

    if art_info is not None:
        future = max(1, int(art_info["rate_horizon"]) - int(t))
        C = _effective_cost_matrix(
            inst,
            q,
            j,
            S,
            art_info["preferred_rate"],
            art_info["shadow_cap"],
            future,
        )
    else:
        C = _raw_cost_matrix(inst, q, j, S)

    assign = _local_search(C, B)

    return {int(item): int(fac) for item, fac in zip(items, assign)}