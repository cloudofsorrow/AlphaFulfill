# DISPATCH_STRATEGY:
# For each arriving order, build per-facility/item costs as
#   c[k,i,j] + scarcity_penalty
# where scarcity_penalty = shadow_cap * max(0, 1 - S[k,i] / target)
# and target = preferred_rate[k,i] * max(1, rate_horizon - t).
# Then choose an order-level assignment minimizing sum(item costs) plus
# the per-order box fee b[k,j] once for every facility actually used.
# Exact subset enumeration is used when candidate facilities are small;
# otherwise a local-search fixed-charge assignment heuristic is used.

import numpy as np


def _load_artifact(inst, artifact, t, T):
    """Return preferred_rate, shadow_cap, rate_horizon from the artifact.

    The returned rate_horizon is the stored value from presolve. The caller
    must convert it to a future-horizon by max(1, rate_horizon - t), which is
    exactly the convention used by the fixed presolve.
    """
    K, I = inst.S.shape
    shadow = 0.0
    rate_horizon = max(1, int(T) - 1)
    pr = np.zeros((K, I), dtype=np.float64)

    data = artifact_data(artifact, default=None)
    if data is None or not isinstance(data, dict):
        return pr, shadow, rate_horizon

    raw_shadow = data.get("shadow_cap")
    if raw_shadow is not None:
        try:
            shadow = float(np.maximum(0.0, float(raw_shadow)))
        except Exception:
            shadow = 0.0

    raw_horizon = data.get("rate_horizon")
    if raw_horizon is not None:
        try:
            rate_horizon = int(raw_horizon)
            if rate_horizon < 1:
                rate_horizon = max(1, int(T) - 1)
        except Exception:
            rate_horizon = max(1, int(T) - 1)

    raw_pr = data.get("preferred_rate")
    if raw_pr is None:
        return pr, shadow, rate_horizon

    try:
        arr = np.asarray(raw_pr, dtype=np.float64)
    except Exception:
        return pr, shadow, rate_horizon

    if arr.ndim != 2:
        return pr, shadow, rate_horizon

    if arr.shape == (K, I):
        pr = arr.copy()
    elif arr.shape == (I, K) and K != I:
        pr = arr.T.copy()
    else:
        return pr, shadow, rate_horizon

    pr = np.nan_to_num(pr, nan=0.0, posinf=0.0, neginf=0.0)
    pr = np.clip(pr, 0.0, None)
    pr[0, :] = 0.0

    # Respect schema identifiers by mapping non-canonical ids when possible.
    item_ids = data.get("item_ids")
    if item_ids is not None:
        try:
            ids = np.asarray(item_ids, dtype=np.int64).reshape(-1)
            if ids.shape[0] == I:
                if not np.array_equal(ids, np.arange(I)):
                    new_pr = np.zeros_like(pr)
                    for col, iid in enumerate(ids):
                        iid = int(iid)
                        if 0 <= iid < I:
                            new_pr[:, iid] = pr[:, col]
                    pr = new_pr
            else:
                pr = np.zeros((K, I), dtype=np.float64)
        except Exception:
            pr = np.zeros((K, I), dtype=np.float64)

    fac_ids = data.get("facility_ids")
    if fac_ids is not None:
        try:
            ids = np.asarray(fac_ids, dtype=np.int64).reshape(-1)
            if ids.shape[0] == K:
                if not np.array_equal(ids, np.arange(K)):
                    new_pr = np.zeros_like(pr)
                    for row, fid in enumerate(ids):
                        fid = int(fid)
                        if 0 <= fid < K:
                            new_pr[fid, :] = pr[row, :]
                    pr = new_pr
            else:
                pr = np.zeros((K, I), dtype=np.float64)
        except Exception:
            pr = np.zeros((K, I), dtype=np.float64)

    pr = np.nan_to_num(pr, nan=0.0, posinf=0.0, neginf=0.0)
    pr = np.clip(pr, 0.0, None)
    pr[0, :] = 0.0
    return pr, shadow, rate_horizon


def _build_order_costs(inst, q, j, S, pr, shadow, future_horizon):
    """Build item-level costs inclusive of scarcity penalty and candidate facilities."""
    items = list(inst.order_types[q])
    K, I = S.shape

    cand_facs = [0]
    for k in range(1, K):
        # Only include real facilities that have stock for at least one current item.
        if any(S[k, item] > 0 for item in items):
            cand_facs.append(k)

    item_costs = []
    for cidx, k in enumerate(cand_facs):
        row = []
        for item in items:
            if k == 0:
                cost = float(inst.c[0, item, j])
            else:
                stock = float(S[k, item])
                if stock <= 0.0:
                    row.append(np.inf)
                    continue

                penalty = 0.0
                if shadow > 0.0:
                    rate = float(pr[k, item])
                    if rate > 1e-12:
                        target = rate * future_horizon
                        if target <= 1e-12:
                            penalty = shadow
                        else:
                            penalty = shadow * max(0.0, 1.0 - stock / target)

                cost = float(inst.c[k, item, j]) + penalty
            row.append(cost)
        item_costs.append(row)

    box_fees = [float(inst.b[k, j]) for k in cand_facs]
    return items, cand_facs, item_costs, box_fees


def _eval_selection(selected, items, cand_facs, item_costs, box_fees):
    """Evaluate a set of allowed candidate facilities.

    Items are assigned independently to the cheapest allowed candidate in the
    set; box fees are then charged once for each facility actually used.
    """
    m = len(items)
    assign_fac = [0] * m
    used_cidx = set()
    total_item = 0.0

    for p in range(m):
        best_c = None
        best_v = np.inf
        for c in selected:
            v = item_costs[c][p]
            if v < best_v - 1e-12:
                best_v = v
                best_c = c

        if best_c is None or not np.isfinite(best_v):
            return np.inf, None

        assign_fac[p] = cand_facs[best_c]
        used_cidx.add(best_c)
        total_item += best_v

    total = total_item + sum(box_fees[c] for c in used_cidx)
    return total, assign_fac


def _solve_exact(items, cand_facs, item_costs, box_fees):
    """Exact order-level optimization over all subsets of candidate facilities."""
    L = len(cand_facs)
    m = len(items)
    best_total = np.inf
    best_assign = None

    for mask in range(1, 1 << L):
        selected = []
        mm = mask
        while mm:
            lsb = mm & -mm
            c = lsb.bit_length() - 1
            selected.append(c)
            mm ^= lsb

        total, assign = _eval_selection(
            selected, items, cand_facs, item_costs, box_fees
        )
        if assign is not None and total < best_total - 1e-12:
            best_total = total
            best_assign = assign

    if best_assign is None:
        return [0] * m
    return best_assign


def _solve_heuristic(items, cand_facs, item_costs, box_fees):
    """Local-search heuristic for larger fixed-charge assignment problems."""
    L = len(cand_facs)
    m = len(items)
    best_total = np.inf
    best_assign = None

    def local_search(selected):
        current = set(selected)
        cur_total, cur_assign = _eval_selection(
            current, items, cand_facs, item_costs, box_fees
        )
        if cur_assign is None:
            return np.inf, None, current

        improved = True
        while improved:
            improved = False

            # Add the facility that gives the greatest improvement.
            best_add_c = None
            best_add_total = cur_total
            for c in range(1, L):
                if c in current:
                    continue
                trial = current | {c}
                total, assign = _eval_selection(
                    trial, items, cand_facs, item_costs, box_fees
                )
                if assign is not None and total < best_add_total - 1e-12:
                    best_add_c = c
                    best_add_total = total

            if best_add_c is not None:
                current.add(best_add_c)
                cur_total, cur_assign = _eval_selection(
                    current, items, cand_facs, item_costs, box_fees
                )
                improved = True
                continue

            # Try removing one facility.
            for c in list(current):
                if c == 0:
                    continue
                trial = current - {c}
                total, assign = _eval_selection(
                    trial, items, cand_facs, item_costs, box_fees
                )
                if assign is not None and total < cur_total - 1e-12:
                    current.remove(c)
                    cur_total, cur_assign = total, assign
                    improved = True
                    break

        return cur_total, cur_assign, current

    starts = [
        {0},
        set(range(L)),
    ]

    best_per_item = {0}
    for p in range(m):
        best_c = None
        best_cost = np.inf
        for c in range(L):
            v = item_costs[c][p]
            if v < best_cost - 1e-12:
                best_cost = v
                best_c = c
        if best_c is not None:
            best_per_item.add(best_c)
    starts.append(best_per_item)

    for start in starts:
        total, assign, _ = local_search(start)
        if assign is not None and total < best_total - 1e-12:
            best_total = total
            best_assign = assign

    if best_assign is None:
        return [0] * m
    return best_assign


def dispatch(q, j, S, rng, artifact, t, T):
    """Return an order-level allocation for order type q to region j."""
    items = list(inst.order_types[q])
    if len(items) == 0:
        return {}

    pr, shadow, stored_rate_horizon = _load_artifact(inst, artifact, t, T)
    future_horizon = max(1, int(stored_rate_horizon) - int(t))

    items, cand_facs, item_costs, box_fees = _build_order_costs(
        inst, q, j, S, pr, shadow, future_horizon
    )

    L = len(cand_facs)
    m = len(items)
    use_exact = (L <= 17 and (1 << L) * m * L <= 8_000_000)

    if use_exact:
        facs = _solve_exact(items, cand_facs, item_costs, box_fees)
    else:
        facs = _solve_heuristic(items, cand_facs, item_costs, box_fees)

    return {int(item): int(fac) for item, fac in zip(items, facs)}