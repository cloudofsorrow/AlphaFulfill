# DISPATCH_STRATEGY: Decode the presolve Artifact into a per-unit scarcity penalty for
# real inventory. For the current order, build adjusted item costs c[k,i,j]+penalty
# (terminal period t >= T-1 has zero penalty). Then choose an order-level assignment
# minimizing adjusted variable costs plus once-per-used-facility box fees. Small orders
# are solved exactly by subset dynamic programming; larger orders use an improved local
# search with item moves, whole-facility merges, partial subset transfers, and pair swaps.
import numpy as np

DP_MAX_ITEMS = 12
DP_WORK_LIMIT = 1_500_000


def _prepare_decision(inst, S, q, j, t, T, artifact):
    """Build adjusted item costs and penalty matrix for the current order."""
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

    # Terminal period: no future order arrivals, so no inventory opportunity cost.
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

    item_cost = []
    for i in items:
        costs = [float("inf")] * K
        costs[0] = float(inst.c[0, i, j])
        for k in range(1, K):
            if S_arr[k, i] > 0:
                costs[k] = float(inst.c[k, i, j]) + float(penalty[k, i])
        item_cost.append(costs)

    idx_by_item = {item: idx for idx, item in enumerate(items)}
    return items, item_cost, idx_by_item, K


def _assignment_cost(assign, item_cost, b, j, idx_by_item):
    """Cost of a complete assignment for the current order."""
    used = set(assign.values())
    cost = float(sum(b[k, j] for k in used))
    for item, k in assign.items():
        idx = idx_by_item[item]
        cost += float(item_cost[idx][k])
    return cost


def _optimize_exact_dp(items, item_cost, b, j, idx_by_item, K):
    """Exact order-level assignment via subset partition DP.

    This is used only for small orders. It considers every facility and every
    subset of items, so it is more complete than candidate-list enumeration.
    """
    m = len(items)
    full = (1 << m) - 1

    bits_of = [[] for _ in range(1 << m)]
    for mask in range(1, 1 << m):
        bits = []
        x = mask
        idx = 0
        while x:
            if x & 1:
                bits.append(idx)
            x >>= 1
            idx += 1
        bits_of[mask] = bits

    single_cost = np.full(1 << m, np.inf, dtype=np.float64)
    best_fac = np.zeros(1 << m, dtype=np.int32)

    for mask in range(1, 1 << m):
        bits = bits_of[mask]
        best_c = np.inf
        best_k = 0
        for k in range(K):
            total = float(b[k, j])
            ok = True
            for idx in bits:
                c = item_cost[idx][k]
                if not np.isfinite(c):
                    ok = False
                    break
                total += float(c)
            if ok and total < best_c:
                best_c = total
                best_k = k
        single_cost[mask] = best_c
        best_fac[mask] = best_k

    dp = np.full(1 << m, np.inf, dtype=np.float64)
    dp[0] = 0.0
    best_sub = np.zeros(1 << m, dtype=np.int32)

    for mask in range(1, 1 << m):
        sub = mask
        best = np.inf
        while sub:
            cand = dp[mask ^ sub] + single_cost[sub]
            if cand < best - 1e-9:
                best = cand
                best_sub[mask] = sub
            sub = (sub - 1) & mask
        dp[mask] = best

    assign = {}
    mask = full
    while mask:
        sub = int(best_sub[mask])
        if sub == 0:
            # Numerical safety fallback: assign remaining items to facility 0.
            sub = mask
            best_fac[sub] = 0
        k = int(best_fac[sub])
        for idx in bits_of[sub]:
            assign[items[idx]] = k
        mask ^= sub

    return assign, float(dp[full])


def _optimize_local(initial, items, item_cost, b, j, idx_by_item, S, max_passes=4):
    """Improved order-level local search for larger orders."""
    current = dict(initial)
    current_cost = _assignment_cost(current, item_cost, b, j, idx_by_item)
    K = S.shape[0]
    m = len(items)

    used_counts = {}
    for k in current.values():
        used_counts[k] = used_counts.get(k, 0) + 1

    for _pass in range(max_passes):
        changed = False

        # Single-item best moves, scanning all facilities.
        for idx, item in enumerate(items):
            old_k = current[item]
            old_count = used_counts.get(old_k, 0)
            best_delta = 0.0
            best_new_k = None

            for new_k in range(K):
                if new_k == old_k:
                    continue
                if new_k != 0 and S[new_k, item] <= 0:
                    continue

                new_count = used_counts.get(new_k, 0)
                delta = item_cost[idx][new_k] - item_cost[idx][old_k]
                if old_count == 1:
                    delta -= float(b[old_k, j])
                if new_count == 0:
                    delta += float(b[new_k, j])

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

        # Move all items from one used facility to another facility.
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
                delta = -float(b[old_k, j])
                if new_count == 0:
                    delta += float(b[new_k, j])

                for it in old_items:
                    idx_i = idx_by_item[it]
                    delta += item_cost[idx_i][new_k] - item_cost[idx_i][old_k]

                if delta < best_delta - 1e-9:
                    best_delta = delta
                    best_recipe = ("merge", old_k, new_k, old_items)

            # Move a strict subset of items from a used facility to a new facility.
            if len(old_items) > 1:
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

                    if not chosen or len(chosen) == len(old_items):
                        continue

                    delta = sum_delta + float(b[new_k, j])
                    if delta < best_delta - 1e-9:
                        best_delta = delta
                        best_recipe = ("partial", old_k, new_k, chosen)

        # Pair swaps between two used facilities. Box fees are unchanged by a swap.
        best_swap = None
        best_swap_delta = 0.0
        used_list = list(used_counts.keys())
        if len(used_list) >= 2:
            fac_items = {k: [] for k in used_list}
            for it, k in current.items():
                fac_items[k].append(it)

            for a_idx in range(len(used_list)):
                ka = used_list[a_idx]
                for b_idx in range(a_idx + 1, len(used_list)):
                    kb = used_list[b_idx]
                    for it_a in fac_items[ka]:
                        if kb != 0 and S[kb, it_a] <= 0:
                            continue
                        idx_a = idx_by_item[it_a]
                        for it_b in fac_items[kb]:
                            if ka != 0 and S[ka, it_b] <= 0:
                                continue
                            idx_b = idx_by_item[it_b]
                            delta = (
                                item_cost[idx_a][kb]
                                - item_cost[idx_a][ka]
                                + item_cost[idx_b][ka]
                                - item_cost[idx_b][kb]
                            )
                            if delta < best_swap_delta - 1e-9:
                                best_swap_delta = delta
                                best_swap = (it_a, ka, it_b, kb)

        if best_swap is not None and best_swap_delta < best_delta - 1e-9:
            best_delta = best_swap_delta
            best_recipe = ("swap", best_swap[0], best_swap[1], best_swap[2], best_swap[3])

        if best_recipe is not None:
            kind = best_recipe[0]
            if kind == "merge":
                _, old_k, new_k, moved_items = best_recipe
                for it in moved_items:
                    current[it] = new_k
                del used_counts[old_k]
                used_counts[new_k] = used_counts.get(new_k, 0) + len(moved_items)
            elif kind == "partial":
                _, old_k, new_k, moved_items = best_recipe
                for it in moved_items:
                    current[it] = new_k
                used_counts[old_k] -= len(moved_items)
                if used_counts[old_k] == 0:
                    del used_counts[old_k]
                used_counts[new_k] = used_counts.get(new_k, 0) + len(moved_items)
            elif kind == "swap":
                _, it_a, ka, it_b, kb = best_recipe
                current[it_a] = kb
                current[it_b] = ka
                # Used facility set and counts are unchanged for a swap.
            current_cost += best_delta
            changed = True

        if not changed:
            break

    return current, current_cost


def dispatch(q, j, S, rng, artifact, t, T):
    items, item_cost, idx_by_item, K = _prepare_decision(inst, S, q, j, t, T, artifact)

    if not items:
        return {}

    m = len(items)
    dp_work = (1 << m) * K + (3 ** m)

    # Exact subset DP for small orders. This is stronger than candidate-list
    # enumeration and still bounded per order.
    if m <= DP_MAX_ITEMS and dp_work <= DP_WORK_LIMIT:
        exact_assign, _ = _optimize_exact_dp(items, item_cost, inst.b, j, idx_by_item, K)
        if exact_assign is not None:
            return exact_assign

    # Starting assignment 1: independent item-by-item best variable cost.
    myopic = {}
    for idx, item in enumerate(items):
        best_k = 0
        best_v = item_cost[idx][0]
        for k in range(1, K):
            if S[k, item] > 0 and item_cost[idx][k] < best_v - 1e-9:
                best_v = item_cost[idx][k]
                best_k = k
        myopic[item] = best_k

    # Starting assignment 2: greedy order-aware construction including box fees.
    greedy = {}
    used = set()
    for idx, item in enumerate(items):
        best_k = 0
        best_extra = float("inf")
        for k in range(K):
            if k != 0 and S[k, item] <= 0:
                continue
            extra = item_cost[idx][k] + (float(inst.b[k, j]) if k not in used else 0.0)
            if extra < best_extra - 1e-9:
                best_extra = extra
                best_k = k
        greedy[item] = best_k
        used.add(best_k)

    # Starting assignment 3: best single facility for the whole order.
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

    best_assign = None
    best_cost = float("inf")

    for init in [myopic, greedy, single_assign]:
        if init is None:
            continue
        assign, cost = _optimize_local(init, items, item_cost, inst.b, j, idx_by_item, S)
        if cost < best_cost - 1e-9:
            best_cost = cost
            best_assign = assign

    if best_assign is None:
        return myopic
    return best_assign