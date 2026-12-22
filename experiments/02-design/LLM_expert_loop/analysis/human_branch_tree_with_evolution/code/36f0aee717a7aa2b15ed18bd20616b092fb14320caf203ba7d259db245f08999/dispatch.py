# DISPATCH_STRATEGY:
# Decode the fixed presolve artifact to obtain per-real-facility-item preferred
# rates and shadow caps. Compute a target-stock threshold for each real
# facility-item using future = max(1, rate_horizon - t), where rate_horizon is
# taken directly from the artifact. The implied shortage penalty is:
#   penalty[k,i] = shadow_cap[r,i] * max(0, 1 - S[k,i] / (preferred_rate[r,i] * future))
# Dispatch then chooses an order-level allocation minimizing immediate
# variable cost + box fee per used facility + shortage penalty for consumed
# real inventory. Exact enumeration is used for small candidate sets; otherwise
# a greedy/local-search order-level method is used.

import itertools
import numpy as np

MAX_EXACT_COMBOS = 12000
MAX_CANDIDATES_PER_ITEM = 7


def _decode_artifact(artifact, K, I):
    """Return usable artifact arrays, or None if malformed/missing."""
    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return None

    try:
        pre = np.asarray(data.get("preferred_rate"), dtype=np.float64)
        cap = np.asarray(data.get("shadow_cap"), dtype=np.float64)
        fids = np.asarray(data.get("facility_ids"), dtype=np.int32)
        rate_horizon = int(data.get("rate_horizon"))
    except Exception:
        return None

    if pre.ndim != 2 or cap.ndim != 2:
        return None

    R, I_pre = pre.shape
    if cap.shape != (R, I_pre):
        return None
    if I_pre != I or fids.shape != (R,) or rate_horizon <= 0:
        return None
    if not (np.all(np.isfinite(pre)) and np.all(np.isfinite(cap))):
        return None

    pre = np.clip(pre, 0.0, None)
    cap = np.clip(cap, 0.0, None)

    row_for_fid = -np.ones(K, dtype=np.int64)
    for r, fid in enumerate(fids):
        fid = int(fid)
        if 1 <= fid < K:
            row_for_fid[fid] = r

    return {
        "pre": pre,
        "cap": cap,
        "row_for_fid": row_for_fid,
        "rate_horizon": rate_horizon,
    }


def _penalty_table(inst, S, decoded, future):
    """Compute per-real-facility-item shortage penalties from artifact."""
    K, I = S.shape
    penalty = np.zeros((K, I), dtype=np.float64)

    pre = decoded["pre"]
    cap = decoded["cap"]
    row_for_fid = decoded["row_for_fid"]

    for k in range(1, K):
        r = row_for_fid[k]
        if r < 0:
            continue
        for i in range(I):
            target = float(pre[r, i]) * float(future)
            if target <= 1e-12:
                continue
            stock = float(S[k, i])
            if not np.isfinite(stock):
                continue
            ratio = min(1.0, max(0.0, 1.0 - stock / target))
            if ratio > 0.0:
                penalty[k, i] = float(cap[r, i]) * ratio

    return penalty


def _candidate_lists(inst, j, items, S, penalty):
    """Top real candidates per item, plus facility 0 fallback."""
    K, I = S.shape
    n_items = max(1, len(items))
    box_denom = float(n_items)

    lists = []
    for i in items:
        cands = [0]
        scored = []
        for k in range(1, K):
            stock = S[k, i]
            if np.isfinite(stock) and stock > 0:
                shared_box_estimate = float(inst.b[k, j]) / box_denom
                score = float(inst.c[k, i, j]) + float(penalty[k, i]) + shared_box_estimate
                scored.append((score, k))

        scored.sort(key=lambda x: x[0])
        for _, k in scored[:MAX_CANDIDATES_PER_ITEM]:
            cands.append(int(k))
        lists.append(cands)

    return lists


def _eval_assignment(inst, j, assign, penalty):
    """Evaluate an assignment including variable, penalty, and per-facility box fees."""
    used = set()
    total = 0.0
    for i, k in assign.items():
        k = int(k)
        total += float(inst.c[k, i, j])
        if k > 0:
            total += float(penalty[k, i])
        used.add(k)

    for k in used:
        total += float(inst.b[k, j])

    return total


def _best_assignment(inst, j, items, S, penalty, rng):
    cand_lists = _candidate_lists(inst, j, items, S, penalty)

    # Exact enumeration when the candidate set is small enough.
    product = 1
    for cl in cand_lists:
        product *= len(cl)
        if product > MAX_EXACT_COMBOS:
            product = -1
            break

    if product >= 0 and product <= MAX_EXACT_COMBOS:
        best_assign = None
        best_cost = np.inf
        for combo in itertools.product(*cand_lists):
            assign = {items[idx]: int(combo[idx]) for idx in range(len(items))}
            cost = _eval_assignment(inst, j, assign, penalty)
            if cost < best_cost - 1e-12:
                best_cost = cost
                best_assign = assign
        return best_assign

    # Heuristic order-level local search for larger candidate sets.
    cand_map = {items[idx]: cand_lists[idx] for idx in range(len(items))}

    order_variants = [list(items), list(reversed(items))]
    for _ in range(2):
        perm = list(items)
        rng.shuffle(perm)
        order_variants.append(perm)

    best_assign = None
    best_cost = np.inf

    for order in order_variants:
        assign = {}
        used = set()
        for i in order:
            best_k = 0
            best_inc = np.inf
            for k in cand_map[i]:
                inc = float(inst.c[k, i, j]) + (float(penalty[k, i]) if k > 0 else 0.0)
                if k not in used:
                    inc += float(inst.b[k, j])

                if inc < best_inc - 1e-12 or (
                    abs(inc - best_inc) <= 1e-12 and best_k == 0 and k > 0
                ):
                    best_inc = inc
                    best_k = k

            assign[i] = int(best_k)
            used.add(int(best_k))

        cost = _eval_assignment(inst, j, assign, penalty)
        if cost < best_cost - 1e-12:
            best_cost = cost
            best_assign = assign

    if best_assign is None:
        best_assign = {i: 0 for i in items}
        best_cost = _eval_assignment(inst, j, best_assign, penalty)

    # Coordinate descent over order items using candidate facilities.
    for _ in range(2):
        changed = True
        while changed:
            changed = False
            idxs = list(range(len(items)))
            rng.shuffle(idxs)

            for idx in idxs:
                i = items[idx]
                current = best_assign[i]
                for k in cand_map[i]:
                    if k == current:
                        continue
                    trial = dict(best_assign)
                    trial[i] = k
                    trial_cost = _eval_assignment(inst, j, trial, penalty)
                    if trial_cost < best_cost - 1e-12:
                        best_assign = trial
                        best_cost = trial_cost
                        changed = True

    return best_assign


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    S = np.asarray(S)
    K, I = S.shape

    decoded = _decode_artifact(artifact, K, I)

    if decoded is not None:
        future = float(max(1, decoded["rate_horizon"] - int(t)))
        penalty = _penalty_table(inst, S, decoded, future)
    else:
        # Graceful fallback for missing/corrupt artifact: immediate order-level
        # costs only, still using current inventory and order-level box fees.
        penalty = np.zeros((K, I), dtype=np.float64)

    return _best_assignment(inst, j, items, S, penalty, rng)