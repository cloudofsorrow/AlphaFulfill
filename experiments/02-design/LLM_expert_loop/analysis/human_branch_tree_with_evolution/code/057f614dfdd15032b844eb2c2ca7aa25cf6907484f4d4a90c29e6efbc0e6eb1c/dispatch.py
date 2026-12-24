# DISPATCH_STRATEGY:
# Decode the presolve artifact into per-facility-item opportunity penalties for the
# remaining future periods. For every arriving order, solve an order-level
# facility-assignment problem: immediate item variable cost + immediate per-order
# box fee + decoded future scarcity penalty. Exact assignment is used for small
# order/candidate spaces; otherwise a greedy construction followed by single-move
# local improvement is used. The artifact is the primary signal in normal operation.

import numpy as np

MAX_EXACT_PRODUCT = 200000
MAX_EXACT_ITEMS = 16


def _prepare_artifact(inst, artifact):
    raw = artifact_data(artifact, default=None)
    if not isinstance(raw, dict):
        return None

    try:
        pr = np.asarray(raw.get("preferred_rate"), dtype=np.float64)
        cap = float(raw.get("shadow_cap"))
        horizon = int(raw.get("rate_horizon"))
        item_ids = np.asarray(raw.get("item_ids"), dtype=np.int64).ravel()
        fac_ids = np.asarray(raw.get("facility_ids"), dtype=np.int64).ravel()
    except Exception:
        return None

    S0 = np.asarray(inst.S, dtype=np.float64)
    K, I = S0.shape

    if pr.shape != (K, I):
        return None
    if item_ids.shape != (I,) or fac_ids.shape != (K,):
        return None
    if not np.array_equal(item_ids, np.arange(I, dtype=np.int64)):
        return None
    if not np.array_equal(fac_ids, np.arange(K, dtype=np.int64)):
        return None

    if not np.all(np.isfinite(pr)):
        pr = np.nan_to_num(pr, nan=0.0, posinf=0.0, neginf=0.0)
    pr = np.maximum(pr, 0.0)

    if not np.isfinite(cap) or cap <= 0.0:
        cap = 1e-6
    horizon = max(1, horizon)

    return pr, cap, horizon


def _compute_penalties(inst, S, pr, cap, future):
    K, I = S.shape
    penalties = np.zeros((K, I), dtype=np.float64)

    if future <= 0.0 or cap <= 0.0:
        return penalties

    rate_real = pr[1:, :]
    stock_real = S[1:, :]
    target = rate_real * float(future)

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.divide(
            stock_real,
            target,
            out=np.zeros_like(stock_real),
            where=target > 1e-12,
        )

    short = 1.0 - ratio
    penal = cap * np.clip(short, 0.0, 1.0)
    penal[target <= 1e-12] = 0.0
    penalties[1:, :] = np.where(target > 1e-12, penal, 0.0)

    return penalties


def _cost_for_assignment(inst, items, assign_list, c, b, penalties, j):
    used = set()
    total = 0.0
    for item, k in zip(items, assign_list):
        total += c[k, item, j] + penalties[k, item]
        if k not in used:
            total += b[k, j]
            used.add(k)
    return total


def _solve_assignment(inst, items, cands, c, b, penalties, j):
    n = len(items)

    product = 1
    for opts in cands:
        product *= len(opts)

    if n <= MAX_EXACT_ITEMS and product <= MAX_EXACT_PRODUCT:
        best_list = None
        best_cost = np.inf
        used = set()
        cur = []

        def rec(idx, cost):
            nonlocal best_list, best_cost
            if idx == n:
                if cost < best_cost:
                    best_cost = cost
                    best_list = cur.copy()
                return

            item = items[idx]
            for k in cands[idx]:
                inc = c[k, item, j] + penalties[k, item]
                if k in used:
                    cur.append(k)
                    rec(idx + 1, cost + inc)
                    cur.pop()
                else:
                    used.add(k)
                    cur.append(k)
                    rec(idx + 1, cost + inc + b[k, j])
                    cur.pop()
                    used.remove(k)

        rec(0, 0.0)

        if best_list is None:
            best_list = [0] * n
        return {item: k for item, k in zip(items, best_list)}

    # Greedy construction followed by single-move local improvement.
    best_list = []
    used = set()
    for idx, item in enumerate(items):
        best_k = 0
        best_inc = np.inf
        for k in cands[idx]:
            inc = c[k, item, j] + penalties[k, item]
            if k not in used:
                inc += b[k, j]
            if inc < best_inc - 1e-12:
                best_inc = inc
                best_k = k
        best_list.append(best_k)
        used.add(best_k)

    best_cost = _cost_for_assignment(inst, items, best_list, c, b, penalties, j)

    improved = True
    while improved:
        improved = False
        for idx, item in enumerate(items):
            old_k = best_list[idx]
            for k in cands[idx]:
                if k == old_k:
                    continue
                trial = best_list.copy()
                trial[idx] = k
                trial_cost = _cost_for_assignment(
                    inst, items, trial, c, b, penalties, j
                )
                if trial_cost < best_cost - 1e-12:
                    best_list = trial
                    best_cost = trial_cost
                    improved = True
                    break
            if improved:
                break

    return {item: k for item, k in zip(items, best_list)}


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    S_arr = np.asarray(S, dtype=np.float64)
    K, I = S_arr.shape

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    prepared = _prepare_artifact(inst, artifact)
    if prepared is None:
        penalties = np.zeros((K, I), dtype=np.float64)
    else:
        preferred_rate, shadow_cap, rate_horizon = prepared

        # Future periods exclude the current order. The artifact's
        # rate_horizon convention is max(1, T-1); min() also protects
        # against a corrupted/stale horizon value.
        future_periods = max(
            0, min(int(T) - int(t) - 1, int(rate_horizon) - int(t))
        )
        penalties = _compute_penalties(
            inst, S_arr, preferred_rate, shadow_cap, future_periods
        )

    cands = []
    for item in items:
        opts = [0]
        for k in range(1, K):
            if S_arr[k, item] > 1e-12:
                opts.append(k)
        opts.sort(key=lambda k: c[k, item, j] + penalties[k, item])
        cands.append(opts)

    return _solve_assignment(inst, items, cands, c, b, penalties, j)