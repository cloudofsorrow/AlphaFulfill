# DISPATCH_STRATEGY: Decode the presolve Artifact into a per-unit scarcity penalty for
# real inventory. For the current order, build adjusted item costs c[k,i,j]+penalty
# (except at the final period, where future_periods=0 so penalty is exactly 0), then
# choose an order-level assignment that minimizes adjusted variable costs plus the
# once-per-used-facility box fees. Small candidate spaces are solved exactly by
# enumeration; larger spaces use a local search with item moves, full-facility merges,
# and partial subset transfers, always respecting current live stock S and never
# mutating it.
import itertools
import numpy as np


def _prepare_decision(inst, S, q, j, t, T, artifact):
    """Build item costs, penalty matrix, and candidate facility lists for an order."""
    items = list(inst.order_types[q])
    S_arr = np.asarray(S, dtype=np.float64)
    K, I = S_arr.shape

    preferred_rate = np.zeros((K, I), dtype=np.float64)
    shadow_cap = 0.0

    raw = artifact_data(artifact, None)
    if isinstance(raw, dict):
        pr = raw.get("preferred_rate")
        if pr is not None:
            arr = np.asarray(pr, dtype=np.float64)
            if arr.shape == (K, I):
                preferred_rate = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
                preferred_rate = np.maximum(preferred_rate, 0.0)
                preferred_rate[0, :] = 0.0

        sc = raw.get("shadow_cap")
        if isinstance(sc, (int, float, np.integer, np.floating)):
            sc_f = float(sc)
            if np.isfinite(sc_f) and sc_f > 0.0:
                shadow_cap = sc_f
        elif isinstance(sc, np.ndarray) and sc.size == 1:
            sc_f = float(np.asarray(sc).reshape(-1)[0])
            if np.isfinite(sc_f) and sc_f > 0.0:
                shadow_cap = sc_f

    # At t >= T-1 there are no future order arrivals, so opportunity cost is zero.
    future_periods = max(0, int(T) - int(t) - 1)

    penalty = np.zeros((K, I), dtype=np.float64)
    if future_periods > 0 and shadow_cap > 0.0:
        target = preferred_rate[1:, :] * future_periods
        stock_real = S_arr[1:, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(target > 1e-12, stock_real / np.maximum(target, 1e-12), np.inf)
            short = 1.0 - ratio
            pen = shadow_cap * np.maximum(0.0, short)
            pen = np.where(target > 1e-12, pen, 0.0)
        penalty[1:, :] = np.clip(pen, 0.0, shadow_cap)

    m = len(items)
    item_cost = []
    for idx, i in enumerate(items):
        costs = [float("inf")] * K
        costs[0] = float(inst.c[0, i, j])
        for k in range(1, K):
            if S_arr[k, i] > 0:
                costs[k] = float(inst.c[k, i, j]) + float(penalty[k, i])
        item_cost.append(costs)

    # Candidate lists are used mostly by exact enumeration. They are truncated for
    # speed but local search also scans all facilities for merge/subset moves.
    cand_lists = []
    max_cand = 30
    for idx, i in enumerate(items):
        entries = []
        for k in range(1, K):
            if S_arr[k, i] <= 0:
                continue
            can_serve = 0
            for it in items:
                if S_arr[k, it] > 0:
                    can_serve += 1
            score = item_cost[idx][k] + float(inst.b[k, j]) / max(1, can_serve)
            entries.append((score, k))
        entries.sort(key=lambda x: x[0])
        cand = [0]
        cand.extend(k for _, k in entries[:max_cand])
        cand_lists.append(cand)

    idx_by_item = {item: idx for idx, item in enumerate(items)}
    return items, item_cost, cand_lists, idx_by_item, K


def _assignment_cost(assign, item_cost, b, j, idx_by_item):
    """Cost of a complete assignment for the current order."""
    used = set(assign.values())
    cost = float(sum(b[k, j] for k in used))
    for item, k in assign.items():
        idx = idx_by_item[item]
        cost += float(item_cost[idx][k])
    return cost


def _optimize_exact(items, cand_lists, item_cost, b, j, idx_by_item, max_product=60000):
    """Exactly enumerate assignments when the candidate product is small."""
    product = 1
    for cl in cand_lists:
        product *= len(cl)
        if product > max_product:
            return None, None

    best_assign = None
    best_cost = float("inf")

    for combo in itertools.product(*cand_lists):
        assign = {items[idx]: k for idx, k in enumerate(combo)}
        cost = _assignment_cost(assign, item_cost, b, j, idx_by_item)
        if cost < best_cost - 1e-9:
            best_cost = cost
            best_assign = assign

    return best_assign, best_cost


def _optimize_local(initial, items, cand_lists, item_cost, b, j, idx_by_item, S, max_passes=3):
    """Order-level local search: item moves, full-facility merges, and partial splits."""
    current = dict(initial)
    current_cost = _assignment_cost(current, item_cost, b, j, idx_by_item)
    K = S.shape[0]
    m = len(items)

    used_counts = {}
    for k in current.values():
        used_counts[k] = used_counts.get(k, 0) + 1

    move_cands = [set(cand_lists[idx]) for idx in range(m)]

    for _pass in range(max_passes):
        changed = False

        # Let every item consider moving to any currently used facility.
        for idx in range(m):
            move_cands[idx].update(current.values())

        # Single-item best moves.
        for idx, item in enumerate(items):
            old_k = current[item]
            old_count = used_counts.get(old_k, 0)
            best_delta = 0.0
            best_new_k = None

            for new_k in move_cands[idx]:
                if new_k == old_k:
                    continue
                if new_k != 0 and S[new_k, item] <= 0:
                    continue

                new_count = used_counts.get(new_k, 0)
                delta = item_cost[idx][new_k] - item_cost[idx][old_k]
                if old_count == 1:
                    delta -= b[old_k, j]
                if new_count == 0:
                    delta += b[new_k, j]

                if delta < best_delta - 1e-9:
                    best_delta = delta
                    best_new_k = new_k

            if best_new_k is not None:
                current[item] = best_new_k
                current_cost += best_delta
                used_counts[old_k] -= 1
                if used_counts[old_k] == 0:
                    del used_counts[old_k]
                used_counts[best_new_k] = used_counts.get(best_new_k, 0) + 1
                changed = True

        # Best merge or partial-subset transfer between facilities.
        snapshot = list(used_counts.keys())
        best_delta = 0.0
        best_recipe = None

        # Move all items from old_k to new_k.
        for old_k in snapshot:
            if old_k not in used_counts:
                continue
            old_items = [it for it, k in current.items() if k == old_k]
            if not old_items:
                continue

            for new_k in range(K):
                if new_k == old_k:
                    continue
                if new_k != 0:
                    feasible = True
                    for it in old_items:
                        if S[new_k, it] <= 0:
                            feasible = False
                            break
                    if not feasible:
                        continue

                new_count = used_counts.get(new_k, 0)
                delta = -b[old_k, j]
                if new_count == 0:
                    delta += b[new_k, j]

                for it in old_items:
                    idx_i = idx_by_item[it]
                    delta += item_cost[idx_i][new_k] - item_cost[idx_i][old_k]

                if delta < best_delta - 1e-9:
                    best_delta = delta
                    best_recipe = ("merge", old_k, new_k, old_items)

        # Move a strict subset of old_k's items to a previously unused new_k.
        for old_k in snapshot:
            if old_k not in used_counts:
                continue
            old_items = [it for it, k in current.items() if k == old_k]
            if len(old_items) <= 1:
                continue

            for new_k in range(K):
                if new_k == old_k or new_k in used_counts:
                    continue

                chosen = []
                sum_delta = 0.0
                for it in old_items:
                    if new_k != 0 and S[new_k, it] <= 0:
                        continue
                    idx_i = idx_by_item[it]
                    delta_var = item_cost[idx_i][new_k] - item_cost[idx_i][old_k]
                    if delta_var < -1e-9:
                        chosen.append(it)
                        sum_delta += delta_var

                if len(chosen) == 0 or len(chosen) == len(old_items):
                    continue

                delta = sum_delta + b[new_k, j]
                if delta < best_delta - 1e-9:
                    best_delta = delta
                    best_recipe = ("partial", old_k, new_k, chosen)

        if best_recipe is not None:
            kind, old_k, new_k, moved_items = best_recipe
            current_cost += best_delta

            if kind == "merge":
                for it in moved_items:
                    current[it] = new_k
                del used_counts[old_k]
                used_counts[new_k] = used_counts.get(new_k, 0) + len(moved_items)
            else:
                for it in moved_items:
                    current[it] = new_k
                used_counts[old_k] -= len(moved_items)
                if used_counts[old_k] == 0:
                    del used_counts[old_k]
                used_counts[new_k] = used_counts.get(new_k, 0) + len(moved_items)

            changed = True

        if not changed:
            break

    return current, current_cost


def dispatch(q, j, S, rng, artifact, t, T):
    items, item_cost, cand_lists, idx_by_item, K = _prepare_decision(
        inst, S, q, j, t, T, artifact
    )

    if not items:
        return {}

    # Myopic independent assignment, used as one starting point for local search.
    myopic = {}
    for idx, item in enumerate(items):
        best_k = 0
        best_v = item_cost[idx][0]
        for k in range(1, K):
            if S[k, item] > 0 and item_cost[idx][k] < best_v - 1e-9:
                best_v = item_cost[idx][k]
                best_k = k
        myopic[item] = best_k

    # Best assignment using exactly one facility for the whole order.
    single_assign = None
    single_cost = float("inf")
    for k in range(K):
        if k != 0:
            feasible = True
            for item in items:
                if S[k, item] <= 0:
                    feasible = False
                    break
            if not feasible:
                continue

        assign = {item: k for item in items}
        cost = float(inst.b[k, j])
        for idx, item in enumerate(items):
            cost += item_cost[idx][k]

        if cost < single_cost - 1e-9:
            single_cost = cost
            single_assign = assign

    # Exact enumeration when the candidate space is small.
    exact_assign, _ = _optimize_exact(items, cand_lists, item_cost, inst.b, j, idx_by_item)
    if exact_assign is not None:
        return exact_assign

    # Otherwise use order-level local search from both starts.
    best_assign = None
    best_cost = float("inf")

    for init in [myopic, single_assign]:
        if init is None:
            continue
        assign, cost = _optimize_local(
            init, items, cand_lists, item_cost, inst.b, j, idx_by_item, S
        )
        if cost < best_cost - 1e-9:
            best_cost = cost
            best_assign = assign

    if best_assign is None:
        return myopic
    return best_assign