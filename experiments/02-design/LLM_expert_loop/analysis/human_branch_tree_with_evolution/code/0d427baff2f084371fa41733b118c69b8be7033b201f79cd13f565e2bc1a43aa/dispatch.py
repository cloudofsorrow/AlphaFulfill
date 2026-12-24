# DISPATCH_STRATEGY: Decode the presolve Artifact into a per-unit scarcity penalty for
# real inventory. For the current order, build adjusted item costs c[k,i,j]+penalty
# (except at the final period, where future_periods=0 so penalty is exactly 0), then
# choose an order-level assignment minimizing adjusted variable costs plus the
# once-per-used-facility box fees. Orders with at most 10 items are solved exactly as
# a set-partition facility-location problem; larger orders use local search with item
# moves, full-facility merges, and partial subset transfers, always respecting current
# live stock S and never mutating it.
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


def _build_subset_costs(items, item_cost, b, j, idx_by_item):
    """For every non-empty subset of items, store the best single-facility cost."""
    m = len(items)
    K = len(item_cost[0])

    active = [0]
    for k in range(1, K):
        for idx in range(m):
            if np.isfinite(item_cost[idx][k]):
                active.append(k)
                break

    size = 1 << m
    subset_cost = [float("inf")] * size
    best_fac = [-1] * size

    mask_items = [[] for _ in range(size)]
    for mask in range(1, size):
        for idx in range(m):
            if mask & (1 << idx):
                mask_items[mask].append(idx)

    for mask in range(1, size):
        idxs = mask_items[mask]
        for k in active:
            feasible = True
            total = 0.0
            for idx in idxs:
                v = item_cost[idx][k]
                if not np.isfinite(v):
                    feasible = False
                    break
                total += v
            if not feasible:
                continue
            total += float(b[k, j])
            if total < subset_cost[mask] - 1e-12:
                subset_cost[mask] = total
                best_fac[mask] = k

    return subset_cost, best_fac


def _optimize_partition_exact(items, item_cost, b, j, idx_by_item):
    """Exact order-level UFL by enumerating set partitions for small orders."""
    m = len(items)
    if m == 0:
        return {}, 0.0
    if m > 10:
        return None, None

    subset_cost, best_fac = _build_subset_costs(items, item_cost, b, j, idx_by_item)
    full_mask = (1 << m) - 1
    if not np.isfinite(subset_cost[full_mask]):
        return None, None

    best_assign = {}
    best_cost = subset_cost[full_mask]
    k_full = best_fac[full_mask]
    for idx, item in enumerate(items):
        best_assign[item] = k_full

    blocks = []

    def dfs(idx):
        nonlocal best_assign, best_cost
        if idx == m:
            cost = sum(subset_cost[mask] for mask in blocks)
            if cost < best_cost - 1e-12:
                best_cost = cost
                assign = {}
                for mask in blocks:
                    k = best_fac[mask]
                    for ii in range(m):
                        if mask & (1 << ii):
                            assign[items[ii]] = k
                best_assign = assign
            return

        # Put current item into an existing block.
        for bi in range(len(blocks)):
            old_mask = blocks[bi]
            blocks[bi] = old_mask | (1 << idx)
            dfs(idx + 1)
            blocks[bi] = old_mask

        # Start a new block with the current item.
        blocks.append(1 << idx)
        dfs(idx + 1)
        blocks.pop()

    dfs(0)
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

    move_cands = []
    for idx, item in enumerate(items):
        cand = set(cand_lists[idx])
        for k in range(1, K):
            if S[k, item] > 0:
                cand.add(k)
        cand.add(0)
        move_cands.append(cand)

    for _pass in range(max_passes):
        changed = False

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
                if not np.isfinite(item_cost[idx][new_k]):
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
                feasible = True
                if new_k != 0:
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
                    if not np.isfinite(item_cost[idx_i][new_k]):
                        feasible = False
                        break
                    delta += item_cost[idx_i][new_k] - item_cost[idx_i][old_k]

                if not feasible:
                    continue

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
                    if not np.isfinite(item_cost[idx_i][new_k]):
                        continue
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

    # Exact order-level optimization for small orders.
    if len(items) <= 10:
        assign, _ = _optimize_partition_exact(items, item_cost, inst.b, j, idx_by_item)
        if assign is not None:
            return assign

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
        feasible = True
        if k != 0:
            for item in items:
                if S[k, item] <= 0:
                    feasible = False
                    break
        if not feasible:
            continue

        assign = {item: k for item in items}
        cost = float(inst.b[k, j])
        for idx, item in enumerate(items):
            if not np.isfinite(item_cost[idx][k]):
                feasible = False
                break
            cost += item_cost[idx][k]

        if not feasible:
            continue

        if cost < single_cost - 1e-9:
            single_cost = cost
            single_assign = assign

    fallback_assign = {item: 0 for item in items}

    best_assign = None
    best_cost = float("inf")

    for init in [myopic, single_assign, fallback_assign]:
        if init is None:
            continue
        assign, cost = _optimize_local(
            init, items, cand_lists, item_cost, inst.b, j, idx_by_item, S
        )
        if cost < best_cost - 1e-9:
            best_cost = cost
            best_assign = assign

    if best_assign is None:
        return fallback_assign
    return best_assign