# PRESOLVE_PURPOSE: Provide expected marginal replacement cost per consumed inventory unit, plus the
# corresponding Bernoulli demand probability for each facility-item pair. These two quantities let the
# dispatch stage apply a finite-horizon Binomial protection penalty directly, without encoding shadow
# prices as inventory-target rates.
# ARTIFACT_DATA_SCHEMA: {"marginal_value": (K, I) float32 array where K=inst.n_facilities and I=number
# of items; "usage_prob": (K, I) float32 array; "shadow_cap": float scalar; "item_ids": (I,) int32;
# "facility_ids": (K,) int32. For real facility k>0, marginal_value[k, i] is the average cost increase
# to replace one unit of item i at facility k with the best available alternative, including box-fee
# changes. usage_prob[k, i] is the per-period Bernoulli probability that an arriving order would request
# item i from facility k under the unconstrained base assignment. Facility 0 entries are zero.}


def presolve(inst):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S = np.asarray(inst.S, dtype=np.float64)
    lam_prob = np.asarray(inst.lam, dtype=np.float64)

    K = c.shape[0]
    I = c.shape[1]
    J = lam_prob.shape[1]
    Q = len(inst.order_types)
    T = float(inst.T)

    orders = []
    for q in range(Q):
        items = list(inst.order_types[q])
        if not items:
            continue
        for j in range(J):
            p_order = float(lam_prob[q, j])
            if p_order > 1e-12:
                orders.append((items, j, p_order))

    marginal_value = np.zeros((K, I), dtype=np.float64)
    usage_prob = np.zeros((K, I), dtype=np.float64)

    if not orders:
        data = {
            "marginal_value": marginal_value.astype(np.float32),
            "usage_prob": usage_prob.astype(np.float32),
            "shadow_cap": 1e-6,
            "item_ids": np.arange(I, dtype=np.int32),
            "facility_ids": np.arange(K, dtype=np.int32),
        }
        return Artifact(
            id="marginal_replacement_value_v1",
            description=(
                "Expected marginal replacement cost per consumed inventory unit and its associated "
                "per-period demand probability under the unconstrained assignment policy."
            ),
            form=(
                "marginal_value: (K,I) float32. usage_prob: (K,I) float32. shadow_cap: float. "
                "item_ids: (I,) int32. facility_ids: (K,) int32."
            ),
            data=data,
        )

    # Subset-sum box fees and popcounts for exact assignment when K is small.
    popcount = None
    box_sum_by_j = None
    if K <= 12:
        limit = 1 << K
        popcount = [0] * limit
        for mask in range(1, limit):
            popcount[mask] = popcount[mask >> 1] + (mask & 1)

        box_sum_by_j = []
        for j in range(J):
            box_j = [float(b[k, j]) for k in range(K)]
            bs = [0.0] * limit
            for mask in range(1, limit):
                lsb = mask & -mask
                k = lsb.bit_length() - 1
                bs[mask] = bs[mask ^ lsb] + box_j[k]
            box_sum_by_j.append(bs)

    def exact_assignment(items, j):
        limit = 1 << K
        box_sum = box_sum_by_j[j]
        n = len(items)

        item_mins = []
        for item in items:
            arr = [float("inf")] * limit
            for mask in range(1, limit):
                lsb = mask & -mask
                k = lsb.bit_length() - 1
                if k > 0 and S[k, item] <= 1e-12:
                    val = float("inf")
                else:
                    val = float(c[k, item, j])
                    if not np.isfinite(val):
                        val = float("inf")
                prev = mask ^ lsb
                arr[mask] = val if val < arr[prev] else arr[prev]
            item_mins.append(arr)

        best_mask = 0
        best_cost = float("inf")

        for mask in range(1, limit):
            if popcount[mask] > n:
                continue
            total = box_sum[mask]
            if total >= best_cost:
                continue
            feasible = True
            for arr in item_mins:
                v = arr[mask]
                if not np.isfinite(v):
                    feasible = False
                    break
                total += v
                if total >= best_cost:
                    feasible = False
                    break
            if feasible and total < best_cost - 1e-12:
                best_cost = total
                best_mask = mask

        if best_mask == 0:
            return {item: 0 for item in items}

        assign = {}
        for item in items:
            best_k = 0
            best_c = float("inf")
            m = best_mask
            while m:
                lsb = m & -m
                k = lsb.bit_length() - 1
                m -= lsb
                if k > 0 and S[k, item] <= 1e-12:
                    continue
                val = float(c[k, item, j])
                if not np.isfinite(val):
                    continue
                if val < best_c - 1e-12 or (val <= best_c + 1e-12 and k > 0 and best_k == 0):
                    best_c = val
                    best_k = k
            assign[item] = best_k
        return assign

    def greedy_assignment(items, j):
        box = [float(b[k, j]) for k in range(K)]
        n = len(items)
        assign = []
        used = set()

        for item in items:
            best_k = 0
            best_cost = float("inf")
            for k in range(K):
                if k > 0 and S[k, item] <= 1e-12:
                    continue
                val = float(c[k, item, j])
                if not np.isfinite(val):
                    continue
                cand = val + (0.0 if k in used else box[k])
                if cand < best_cost - 1e-12 or (cand <= best_cost + 1e-12 and k > 0 and best_k == 0):
                    best_cost = cand
                    best_k = k
            assign.append(int(best_k))
            used.add(int(best_k))

        def total_cost(a):
            used_set = set()
            total = 0.0
            for idx, k in enumerate(a):
                used_set.add(k)
                total += float(c[k, items[idx], j])
            for k in used_set:
                total += box[k]
            return total

        current = total_cost(assign)
        improved = True
        passes = 0

        while improved and passes < 12:
            improved = False
            passes += 1

            for idx in range(n):
                old = assign[idx]
                for k in range(K):
                    if k == old:
                        continue
                    if k > 0 and S[k, items[idx]] <= 1e-12:
                        continue
                    if not np.isfinite(c[k, items[idx], j]):
                        continue
                    new = list(assign)
                    new[idx] = k
                    cost = total_cost(new)
                    if cost < current - 1e-12:
                        assign = new
                        current = cost
                        improved = True
                        break
                if improved:
                    break

            if improved:
                continue

            used_facs = set(assign)
            for old_k in used_facs:
                old_indices = [idx for idx, kk in enumerate(assign) if kk == old_k]
                if not old_indices:
                    continue
                for new_k in range(K):
                    if new_k == old_k:
                        continue
                    feasible_move = True
                    for idx in old_indices:
                        if new_k > 0 and S[new_k, items[idx]] <= 1e-12:
                            feasible_move = False
                            break
                        if not np.isfinite(c[new_k, items[idx], j]):
                            feasible_move = False
                            break
                    if not feasible_move:
                        continue
                    new = list(assign)
                    for idx in old_indices:
                        new[idx] = new_k
                    cost = total_cost(new)
                    if cost < current - 1e-12:
                        assign = new
                        current = cost
                        improved = True
                        break
                if improved:
                    break

        return {items[idx]: assign[idx] for idx in range(n)}

    def solve_assignment(items, j):
        if popcount is not None and box_sum_by_j is not None:
            return exact_assignment(items, j)
        return greedy_assignment(items, j)

    value_sum = np.zeros((K, I), dtype=np.float64)
    value_weight = np.zeros((K, I), dtype=np.float64)

    for items, j, p_order in orders:
        assign = solve_assignment(items, j)
        used = set(assign.values())
        box_j = [float(b[k, j]) for k in range(K)]
        old_box = sum(box_j[k] for k in used)
        count_by_facility = {}
        for kk in assign.values():
            count_by_facility[kk] = count_by_facility.get(kk, 0) + 1

        for item, k in assign.items():
            if k <= 0:
                continue

            usage_prob[k, item] += p_order

            U_minus = set(used)
            if count_by_facility.get(k, 0) <= 1:
                U_minus.discard(k)

            best_increment = float("inf")
            for l in range(K):
                if l == k:
                    continue
                if l != 0 and S[l, item] <= 1e-12:
                    continue
                if not np.isfinite(c[l, item, j]):
                    continue

                cand_used = set(U_minus)
                cand_used.add(l)
                box_delta = sum(box_j[kk] for kk in cand_used) - old_box
                delta_l = float(c[l, item, j]) - float(c[k, item, j]) + box_delta
                if delta_l < best_increment:
                    best_increment = delta_l

            saving = max(0.0, best_increment) if np.isfinite(best_increment) else 0.0
            value_sum[k, item] += p_order * saving
            value_weight[k, item] += p_order

    np.divide(value_sum, value_weight, out=marginal_value, where=value_weight > 1e-12)

    if K > 1:
        max_var_gap = float(np.max(np.maximum(0.0, c[0] - np.min(c[1:], axis=0))))
    else:
        max_var_gap = 0.0
    max_box = float(np.max(b)) if b.size else 0.0
    shadow_cap = float(max(max_var_gap + max_box, 1e-6))

    marginal_value = np.clip(marginal_value, 0.0, shadow_cap)
    marginal_value[0, :] = 0.0
    usage_prob[0, :] = 0.0
    usage_prob = np.clip(usage_prob, 0.0, 1.0)

    data = {
        "marginal_value": marginal_value.astype(np.float32),
        "usage_prob": usage_prob.astype(np.float32),
        "shadow_cap": shadow_cap,
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="marginal_replacement_value_v1",
        description=(
            "Expected marginal replacement cost per consumed inventory unit, computed from the best "
            "available alternative assignment including box-fee changes. usage_prob gives the "
            "corresponding per-period Bernoulli demand probability under the unconstrained base "
            "assignment, allowing the dispatcher to form finite-horizon Binomial protection penalties."
        ),
        form=(
            "Artifact.data keys: marginal_value (float32 shape (K,I)), usage_prob (float32 shape "
            "(K,I)), shadow_cap (float), item_ids (int32 shape (I,)), facility_ids (int32 shape "
            "(K,)). For real k>0, marginal_value[k,i] is in cost units per unit. usage_prob[k,i] is "
            "in [0,1] and can be used directly as a Bernoulli probability. Facility 0 entries are zero."
        ),
        data=data,
    )