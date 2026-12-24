# DISPATCH_STRATEGY:
# Use the artifact's preferred_rate and scarcity_price as the primary scarcity signal.
# For each real facility-item we compute a protected target
#   target = min(preferred_rate[k,i] * remaining, remaining)
# because at most one unit of an item can arrive per period. When live stock is
# below this target we add a scarcity penalty
#   scarcity_price[k,i] * (shortage/target)^1.5.
# The exponent softens moderate shortages while leaving severe shortages close
# to the full per-resource price. Order-level box fees are then handled exactly
# by subset enumeration or local search. Tie-breaking prefers facilities with
# more remaining stock and, when costs tie, fewer opened facilities.

def _extract_artifact_signal(artifact, K, I):
    """Return (preferred_rate, scarcity_price) float64 arrays, or (None, None)."""
    data = artifact_data(artifact, None)
    if data is None or not isinstance(data, dict):
        return None, None

    pref_raw = data.get("preferred_rate")
    price_raw = data.get("scarcity_price")
    if pref_raw is None or price_raw is None:
        return None, None

    if not isinstance(pref_raw, (np.ndarray, list, tuple)) or not isinstance(price_raw, (np.ndarray, list, tuple)):
        return None, None

    try:
        pref = np.asarray(pref_raw, dtype=np.float64)
        price = np.asarray(price_raw, dtype=np.float64)
    except (TypeError, ValueError):
        return None, None

    if pref.shape != (K, I) or price.shape != (K, I):
        return None, None

    if not (np.isfinite(pref).all() and np.isfinite(price).all()):
        return None, None

    pref = np.maximum(pref, 0.0)
    price = np.maximum(price, 0.0)
    return pref, price


def _build_adjusted_costs(items, j, S_arr, c_arr, pref, price, remaining):
    """Adjusted item shipping costs with stochastic-protection scarcity penalties."""
    K = S_arr.shape[0]
    I = S_arr.shape[1]

    adj_c = np.full((K, I), float("inf"), dtype=np.float64)

    # Facility 0 is always available and has no scarcity penalty.
    if 0 < K:
        for i in items:
            adj_c[0, i] = float(c_arr[0, i, j])

    pen_exp = 1.5

    # Real facilities.
    for k in range(1, K):
        for i in items:
            stock = float(S_arr[k, i])
            if stock <= 1e-12:
                adj_c[k, i] = float("inf")
                continue

            val = float(c_arr[k, i, j])

            if pref is not None and price is not None and remaining > 0:
                # At most one order per period means at most 'remaining'
                # future unit-days of this item are reachable.
                target = min(float(pref[k, i]) * float(remaining), float(remaining))
                if target > 1e-12 and stock < target:
                    shortage = target - stock
                    ratio = shortage / target
                    if ratio > 1.0:
                        ratio = 1.0
                    val += float(price[k, i]) * (ratio ** pen_exp)

            adj_c[k, i] = val

    return adj_c


def _assignment_cost(assign, items, adj_c, box):
    total = 0.0
    used = set()
    for item in items:
        k = assign[item]
        v = adj_c[k][item]
        if v >= float("inf"):
            return float("inf")
        total += v
        used.add(k)
    for k in used:
        total += box[k]
    return total


def _assign_exact_subset(facility_list, items, adj_c, box, S_arr):
    """Exact facility-subset enumeration with stock-aware item placement."""
    L = len(facility_list)
    limit = 1 << L

    box_sum = [0.0] * limit
    for mask in range(1, limit):
        lsb = mask & -mask
        local_k = lsb.bit_length() - 1
        orig_k = facility_list[local_k]
        box_sum[mask] = box_sum[mask ^ lsb] + float(box[orig_k])

    item_costs = []
    for item in items:
        arr = [float("inf")] * limit
        for mask in range(1, limit):
            lsb = mask & -mask
            local_k = lsb.bit_length() - 1
            orig_k = facility_list[local_k]
            prev = mask ^ lsb
            val = float(adj_c[orig_k][item])
            arr[mask] = val if val < arr[prev] else arr[prev]
        item_costs.append(arr)

    best_mask = 0
    best_cost = float("inf")

    for mask in range(1, limit):
        total = box_sum[mask]
        if total >= best_cost:
            continue

        feasible = True
        for arr in item_costs:
            v = arr[mask]
            if v >= float("inf"):
                feasible = False
                break
            total += v
            if total >= best_cost:
                feasible = False
                break

        if feasible:
            if total < best_cost - 1e-12:
                best_cost = total
                best_mask = mask
            elif total <= best_cost + 1e-12:
                # On tie prefer fewer opened facilities.
                if mask.bit_count() < best_mask.bit_count():
                    best_cost = total
                    best_mask = mask

    if best_mask == 0:
        return {item: 0 for item in items}

    assign = {}
    for item in items:
        best_orig = 0
        best_val = float("inf")
        m = best_mask
        while m:
            lsb = m & -m
            local_k = lsb.bit_length() - 1
            orig_k = facility_list[local_k]
            val = float(adj_c[orig_k][item])

            if val < best_val - 1e-12:
                best_val = val
                best_orig = orig_k
            elif val <= best_val + 1e-12:
                if orig_k > 0 and best_orig == 0:
                    best_val = val
                    best_orig = orig_k
                elif orig_k > 0 and best_orig > 0:
                    # Use the facility with more remaining stock for this item.
                    if float(S_arr[orig_k][item]) > float(S_arr[best_orig][item]) + 1e-12:
                        best_val = val
                        best_orig = orig_k

            m ^= lsb

        assign[item] = int(best_orig)

    return assign


def _assign_greedy(items, adj_c, box, K, S_arr):
    """Multi-start fixed-charge assignment followed by local improvement."""
    starts = []
    eps = 1e-12

    # Start 1: greedy insertion.
    assign = {}
    used = set()
    for item in items:
        best_k = 0
        best_val = float("inf")
        for k in range(K):
            v = adj_c[k][item]
            if v >= float("inf"):
                continue
            cand = v + (0.0 if k in used else box[k])

            if cand < best_val - eps:
                best_val = cand
                best_k = k
            elif cand <= best_val + eps:
                if k > 0 and best_k == 0:
                    best_val = cand
                    best_k = k
                elif k > 0 and best_k > 0:
                    if float(S_arr[k][item]) > float(S_arr[best_k][item]) + eps:
                        best_val = cand
                        best_k = k

        assign[item] = int(best_k)
        used.add(best_k)
    starts.append(assign)

    # Start 2: best single facility for the whole order.
    for k in range(K):
        total = box[k]
        feasible = True
        for item in items:
            v = adj_c[k][item]
            if v >= float("inf"):
                feasible = False
                break
            total += v
        if feasible:
            starts.append({item: int(k) for item in items})

    # Start 3: independent cheapest item cost, ignoring box fees.
    assign = {}
    for item in items:
        best_k = 0
        best_val = float("inf")
        for k in range(K):
            v = adj_c[k][item]
            if v < best_val - eps:
                best_val = v
                best_k = k
            elif v <= best_val + eps:
                if k > 0 and best_k == 0:
                    best_val = v
                    best_k = k
                elif k > 0 and best_k > 0:
                    if float(S_arr[k][item]) > float(S_arr[best_k][item]) + eps:
                        best_val = v
                        best_k = k
        assign[item] = int(best_k)
    starts.append(assign)

    best_assign = None
    best_overall_cost = float("inf")
    best_overall_used = 10**9

    for start_assign in starts:
        assign = start_assign.copy()
        current = _assignment_cost(assign, items, adj_c, box)
        improved = True
        passes = 0

        while improved and passes < 8:
            improved = False
            passes += 1

            current_used = len(set(assign.values()))

            # Move one item to another facility.
            for item in items:
                old = assign[item]
                for k in range(K):
                    if k == old:
                        continue
                    if adj_c[k][item] >= float("inf"):
                        continue
                    new_assign = assign.copy()
                    new_assign[item] = k
                    cost = _assignment_cost(new_assign, items, adj_c, box)
                    new_used = len(set(new_assign.values()))

                    if cost < current - eps or (cost <= current + eps and new_used < current_used):
                        assign = new_assign
                        current = cost
                        improved = True
                        break
                if improved:
                    break
            if improved:
                continue

            # Move all items assigned to one facility to another facility.
            for old_k in list(set(assign.values())):
                items_old = [it for it in items if assign[it] == old_k]
                if not items_old:
                    continue
                for new_k in range(K):
                    if new_k == old_k:
                        continue
                    feasible = True
                    for it in items_old:
                        if adj_c[new_k][it] >= float("inf"):
                            feasible = False
                            break
                    if not feasible:
                        continue
                    new_assign = assign.copy()
                    for it in items_old:
                        new_assign[it] = new_k
                    cost = _assignment_cost(new_assign, items, adj_c, box)
                    new_used = len(set(new_assign.values()))

                    if cost < current - eps or (cost <= current + eps and new_used < current_used):
                        assign = new_assign
                        current = cost
                        improved = True
                        break
                if improved:
                    break
            if improved:
                continue

            # Try to close one used facility by redistributing its items greedily.
            for old_k in list(set(assign.values())):
                if old_k == 0:
                    continue
                items_old = [it for it in items if assign[it] == old_k]
                if not items_old:
                    continue

                new_assign = assign.copy()
                temp_used = set(assign.values())
                temp_used.discard(old_k)
                ok = True

                for it in items_old:
                    best_k = None
                    best_val = float("inf")
                    for k in range(K):
                        if k == old_k:
                            continue
                        v = adj_c[k][it]
                        if v >= float("inf"):
                            continue
                        cand = v + (0.0 if k in temp_used else box[k])
                        if cand < best_val - eps:
                            best_val = cand
                            best_k = k
                        elif cand <= best_val + eps:
                            if best_k is None:
                                best_val = cand
                                best_k = k
                            elif k > 0 and best_k == 0:
                                best_val = cand
                                best_k = k
                            elif k > 0 and best_k > 0:
                                if float(S_arr[k][it]) > float(S_arr[best_k][it]) + eps:
                                    best_val = cand
                                    best_k = k

                    if best_k is None:
                        ok = False
                        break
                    new_assign[it] = best_k
                    temp_used.add(best_k)

                if ok:
                    cost = _assignment_cost(new_assign, items, adj_c, box)
                    new_used = len(set(new_assign.values()))
                    if cost < current - eps or (cost <= current + eps and new_used < current_used):
                        assign = new_assign
                        current = cost
                        improved = True
                        break
            if improved:
                continue

        used_count = len(set(assign.values()))
        if current < best_overall_cost - eps or (current <= best_overall_cost + eps and used_count < best_overall_used):
            best_overall_cost = current
            best_assign = assign
            best_overall_used = used_count

    if best_assign is None:
        return {item: 0 for item in items}
    return {item: int(k) for item, k in best_assign.items()}


def dispatch(q, j, S, rng, artifact, t, T):
    S_arr = np.asarray(S, dtype=np.float64)
    K = S_arr.shape[0]
    I = S_arr.shape[1]

    items = [int(x) for x in inst.order_types[q]]
    if not items:
        return {}

    remaining = max(0, T - t)

    pref, price = _extract_artifact_signal(artifact, K, I)
    if pref is None or price is None:
        pref = np.zeros((K, I), dtype=np.float64)
        price = np.zeros((K, I), dtype=np.float64)

    c_arr = np.asarray(inst.c, dtype=np.float64)
    b_arr = np.asarray(inst.b, dtype=np.float64)

    adj_c = _build_adjusted_costs(items, j, S_arr, c_arr, pref, price, remaining)
    box = [float(b_arr[k, j]) for k in range(K)]

    # Exact over all facilities when small enough.
    if K <= 15 and (1 << K) * len(items) <= 800000:
        return _assign_exact_subset(list(range(K)), items, adj_c, box, S_arr)

    # For larger K, try to build a compact high-quality candidate set.
    cand = {0}

    per_item_top = {}
    for item in items:
        scored = []
        c0 = float(adj_c[0][item]) if adj_c[0][item] < float("inf") else float("inf")
        for k in range(1, K):
            v = adj_c[k][item]
            if v < float("inf") and c0 < float("inf"):
                scored.append((float(c0 - v), k))
        scored.sort(reverse=True)
        top = [k for _, k in scored[:5]]
        per_item_top[item] = set(top)
        cand.update(top)

    facility_scores = []
    for k in range(1, K):
        score = 0.0
        feasible_all = True
        for item in items:
            v = adj_c[k][item]
            c0 = adj_c[0][item]
            if v >= float("inf") or c0 >= float("inf"):
                feasible_all = False
                continue
            score += max(0.0, float(c0 - v))
        if feasible_all:
            score += max(0.0, float(box[0] - box[k]))
        facility_scores.append((score, k))
    facility_scores.sort(reverse=True)
    for _, k in facility_scores[:10]:
        cand.add(k)

    # Keep the candidate set small enough for exact enumeration.
    max_total = 15
    if len(cand) > max_total:
        real_candidates = [k for k in cand if k != 0]
        scored_real = []
        for k in real_candidates:
            score = 0.0
            for item in items:
                v = adj_c[k][item]
                c0 = adj_c[0][item]
                if v < float("inf") and c0 < float("inf"):
                    score += max(0.0, float(c0 - v))
                if k in per_item_top.get(item, set()):
                    score += 5.0
            score += max(0.0, float(box[0] - box[k]))
            scored_real.append((score, k))
        scored_real.sort(reverse=True)
        cand = {0}
        for _, k in scored_real[:max_total - 1]:
            cand.add(k)

    cand_list = sorted(cand)
    if len(cand_list) <= max_total and (1 << len(cand_list)) * len(items) <= 800000:
        return _assign_exact_subset(cand_list, items, adj_c, box, S_arr)

    return _assign_greedy(items, adj_c, box, K, S_arr)