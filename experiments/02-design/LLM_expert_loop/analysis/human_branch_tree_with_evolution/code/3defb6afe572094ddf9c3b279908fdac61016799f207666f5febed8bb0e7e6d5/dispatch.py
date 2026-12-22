# DISPATCH_STRATEGY:
# Convert the presolve preferred_rate into per-unit future-shortage penalties using the
# stored shadow_cap. For real facility k and item i the decoded penalty is
#   shadow_cap * max(0, 1 - S[k,i] / (preferred_rate[k,i] * max(0, T-t-1)))
# when future demand target exists, otherwise zero. This penalty is added to real-facility
# variable cost. Then a single-order assignment is solved exactly for small K with a
# facility-subset DP that shares per-facility box fees; larger K uses a greedy + local-search
# order-level assignment. This reserves scarce real inventory while jointly exploiting box-fee sharing.

import numpy as np


def _fallback_shadow_cap(inst):
    """Fallback cap only when artifact is missing or corrupted."""
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    K = c.shape[0]
    if K <= 1:
        return 1e-6

    c_saving = np.maximum(0.0, c[0:1, :, :] - c[1:, :, :])
    box_saving = np.maximum(0.0, b[0:1, :] - b[1:, :])[:, None, :]
    savings = c_saving + box_saving
    cap = float(np.max(savings)) if savings.size else 0.0
    return max(cap, 1e-6)


def _decode_lambda(preferred_rate, S, shadow_cap, remaining_periods):
    """Decode presolve preferred_rate into per-unit future-shortage penalties."""
    K, I = S.shape
    lam = np.zeros((K, I), dtype=np.float64)

    if K <= 1 or remaining_periods <= 0:
        return lam

    pref = preferred_rate[1:, :]
    stock = S[1:, :]
    target = pref * remaining_periods
    cap = max(float(shadow_cap), 0.0)

    ratio = np.ones_like(target, dtype=np.float64)
    ok = target > 1e-12
    ratio[ok] = stock[ok] / target[ok]

    shortage = np.clip(1.0 - ratio, 0.0, 1.0)
    shortage[~ok] = 0.0

    lam[1:, :] = cap * shortage
    return lam


def _build_adj(inst, items, j, S, lam):
    """Adjusted variable cost per facility per item for the current order."""
    K = S.shape[0]
    n = len(items)
    adj = [[0.0] * n for _ in range(K)]

    for k in range(K):
        for idx, item in enumerate(items):
            base = float(inst.c[k][item][j])
            if k == 0:
                adj[k][idx] = base
            else:
                if S[k, item] > 0:
                    adj[k][idx] = base + float(lam[k, item])
                else:
                    adj[k][idx] = float("inf")

    return adj


def _exact_assignment(items, K, adj, box):
    """Exact order-level assignment by facility-subset DP for small K."""
    n = len(items)
    limit = 1 << K

    best_cost = float("inf")
    best_fallback_items = n + 1
    best_choices = None

    for mask in range(1, limit):
        if mask.bit_count() > n:
            continue

        choices = []
        used_mask = 0
        total = 0.0
        feasible = True

        for idx, item in enumerate(items):
            best_k = -1
            best_c = float("inf")
            m = mask
            while m:
                lsb = m & -m
                k = lsb.bit_length() - 1
                val = adj[k][idx]

                if val < best_c - 1e-12 or (
                    val <= best_c + 1e-12 and best_k == 0 and k > 0
                ):
                    best_c = val
                    best_k = k
                m ^= lsb

            if best_k < 0 or not np.isfinite(best_c):
                feasible = False
                break

            choices.append((idx, best_k, best_c))
            used_mask |= 1 << best_k
            total += best_c

        if not feasible:
            continue

        m = used_mask
        while m:
            lsb = m & -m
            k = lsb.bit_length() - 1
            total += box[k]
            m ^= lsb

        fallback_items = sum(1 for _, k, _ in choices if k == 0)

        if total < best_cost - 1e-12 or (
            abs(total - best_cost) <= 1e-12 and fallback_items < best_fallback_items
        ):
            best_cost = total
            best_fallback_items = fallback_items
            best_choices = choices

    if best_choices is None:
        return {item: 0 for item in items}

    assign = {}
    for idx, k, _ in best_choices:
        assign[items[idx]] = k
    return assign


def _heuristic_assignment(items, K, adj, box):
    """Greedy + local-search order-level assignment for larger K."""
    n = len(items)

    candidates = []
    for idx in range(n):
        lst = [k for k in range(K) if np.isfinite(adj[k][idx])]
        if not lst:
            lst = [0]
        lst.sort(key=lambda k: (adj[k][idx], 0 if k > 0 else 1))
        candidates.append(lst)

    def total_cost(assign):
        used = set(assign.values())
        total = sum(box[k] for k in used)
        for idx, item in enumerate(items):
            total += adj[assign[item]][idx]
        return total

    order = sorted(
        range(n),
        key=lambda idx: (len(candidates[idx]), adj[candidates[idx][0]][idx]),
    )

    assign = {}
    used = set()

    for idx in order:
        item = items[idx]
        best_k = -1
        best_add = float("inf")
        for k in candidates[idx]:
            add = adj[k][idx] + (box[k] if k not in used else 0.0)
            if add < best_add - 1e-12 or (
                add <= best_add + 1e-12 and best_k == 0 and k > 0
            ):
                best_add = add
                best_k = k
        if best_k < 0:
            best_k = 0
        assign[item] = best_k
        used.add(best_k)

    current = total_cost(assign)

    for _ in range(6):
        improved = False

        for idx, item in enumerate(items):
            old = assign[item]
            for k in candidates[idx]:
                if k == old:
                    continue
                new_assign = assign.copy()
                new_assign[item] = k
                new_total = total_cost(new_assign)
                if new_total < current - 1e-12:
                    assign = new_assign
                    current = new_total
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        for old_k in list(set(assign.values())):
            for new_k in range(K):
                if new_k == old_k:
                    continue

                new_assign = assign.copy()
                feasible = True
                for idx, item in enumerate(items):
                    if new_assign[item] == old_k:
                        if new_k not in candidates[idx]:
                            feasible = False
                            break
                        new_assign[item] = new_k

                if not feasible:
                    continue

                new_total = total_cost(new_assign)
                if new_total < current - 1e-12:
                    assign = new_assign
                    current = new_total
                    improved = True
                    break
            if improved:
                break

        if not improved:
            break

    return assign


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    K = inst.n_facilities
    S_np = np.asarray(S, dtype=np.float64)
    I = S_np.shape[1]

    # Primary signal: fixed presolve Artifact
    data = artifact_data(artifact, default=None)

    pref_data = data.get("preferred_rate") if isinstance(data, dict) else None
    shadow_value = data.get("shadow_cap") if isinstance(data, dict) else None

    if pref_data is None:
        preferred_rate = np.zeros((K, I), dtype=np.float64)
    else:
        preferred_rate = np.asarray(pref_data, dtype=np.float64)
        if preferred_rate.shape != (K, I):
            preferred_rate = np.zeros((K, I), dtype=np.float64)
        else:
            preferred_rate = np.where(
                np.isfinite(preferred_rate) & (preferred_rate >= 0.0),
                preferred_rate,
                0.0,
            )

    if isinstance(shadow_value, (int, float, np.integer, np.floating)) and np.isfinite(shadow_value) and shadow_value > 0:
        shadow_cap = float(shadow_value)
    else:
        shadow_cap = _fallback_shadow_cap(inst)

    remaining_periods = max(0, int(T) - int(t) - 1)

    lam = _decode_lambda(preferred_rate, S_np, shadow_cap, remaining_periods)
    adj = _build_adj(inst, items, j, S_np, lam)
    box = [float(inst.b[k][j]) for k in range(K)]

    if K <= 12 and (1 << K) * len(items) <= 150000:
        allocation = _exact_assignment(items, K, adj, box)
    else:
        allocation = _heuristic_assignment(items, K, adj, box)

    return allocation