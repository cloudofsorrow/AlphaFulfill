# PRESOLVE_PURPOSE: Provide capacity-aware expected per-period fluid usage rates by facility and item.
# The rates are the optimal item-level flows of a deterministic, order-level fluid LP over the horizon.
# The LP is solved by column generation, where each column is an exact order-level assignment pattern
# (so per-order box fees are modeled exactly). Dispatch compares live stock with preferred_rate * (T - t)
# to form scarcity penalties.
# ARTIFACT_DATA_SCHEMA: {"preferred_rate": (K, I) float32 numpy array where K=inst.n_facilities and
# I=number of items; "item_ids": (I,) int32 numpy array; "facility_ids": (K,) int32 numpy array.
# preferred_rate[k,i] is the expected number of arriving orders per period that should use real facility k
# for item i under the deterministic fluid optimum. Real-facility rates are capped by initial stock / T.}


from scipy.optimize import linprog
from scipy.sparse import coo_matrix


def _prepare_exact_lookup(inst, K, J):
    """Precompute subset popcounts and box-fee sums when exact subset enumeration is affordable."""
    if K > 12:
        return None, None

    limit = 1 << K
    popcount = [0] * limit
    for mask in range(1, limit):
        popcount[mask] = popcount[mask >> 1] + (mask & 1)

    b = np.asarray(inst.b, dtype=np.float64)
    box_sum_by_j = []
    for j in range(J):
        box = [float(b[k, j]) for k in range(K)]
        bs = [0.0] * limit
        for mask in range(1, limit):
            lsb = mask & -mask
            k = lsb.bit_length() - 1
            bs[mask] = bs[mask ^ lsb] + box[k]
        box_sum_by_j.append(bs)

    return popcount, box_sum_by_j


def _solve_order_assignment(inst, items, j, lam, popcount, box_sum_by_j):
    """Solve a single order-level assignment with modified item costs c + lam for real facilities."""
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S = np.asarray(inst.S, dtype=np.float64)
    K = c.shape[0]
    n = len(items)

    def _exact_assignment():
        limit = 1 << K
        box_sum = box_sum_by_j[j]
        item_costs = []

        for item in items:
            arr = [float("inf")] * limit
            for mask in range(1, limit):
                lsb = mask & -mask
                k = lsb.bit_length() - 1
                prev = mask ^ lsb
                val = float("inf")
                if k == 0 or S[k, item] > 1e-12:
                    val = float(c[k, item, j]) + (float(lam[k, item]) if k > 0 else 0.0)
                prev_val = arr[prev]
                arr[mask] = val if val < prev_val else prev_val
            item_costs.append(arr)

        best_mask = 0
        best_cost = float("inf")

        for mask in range(1, limit):
            if popcount[mask] > n:
                continue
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
            if feasible and total < best_cost:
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
                if k == 0 or S[k, item] > 1e-12:
                    val = float(c[k, item, j]) + (float(lam[k, item]) if k > 0 else 0.0)
                    if val < best_c:
                        best_c = val
                        best_k = k
                m -= lsb
            assign[item] = best_k
        return assign

    def _greedy_assignment():
        item_cost = []
        for k in range(K):
            row = []
            for item in items:
                val = float("inf")
                if k == 0 or S[k, item] > 1e-12:
                    val = float(c[k, item, j]) + (float(lam[k, item]) if k > 0 else 0.0)
                row.append(val)
            item_cost.append(row)

        assign = {}
        used = set()
        for idx, item in enumerate(items):
            best_k = 0
            best_cost = float("inf")
            for k in range(K):
                if item_cost[k][idx] >= float("inf"):
                    continue
                val = item_cost[k][idx] + (0.0 if k in used else float(b[k, j]))
                if val < best_cost:
                    best_cost = val
                    best_k = k
            assign[item] = best_k
            used.add(best_k)

        def total_cost(a):
            used_facs = set(a.values())
            total = sum(float(b[k, j]) for k in used_facs)
            for idx, item in enumerate(items):
                k = a[item]
                if item_cost[k][idx] >= float("inf"):
                    return float("inf")
                total += item_cost[k][idx]
            return total

        current = total_cost(assign)
        improved = True
        passes = 0

        while improved and passes < 10:
            improved = False

            for idx, item in enumerate(items):
                old = assign[item]
                for k in range(K):
                    if k == old:
                        continue
                    if item_cost[k][idx] >= float("inf"):
                        continue
                    new_assign = assign.copy()
                    new_assign[item] = k
                    cost = total_cost(new_assign)
                    if cost < current - 1e-12:
                        assign = new_assign
                        current = cost
                        improved = True
                        break
                if improved:
                    break

            if improved:
                continue

            used_facs = set(assign.values())
            for old_k in used_facs:
                items_old = [item for item in items if assign[item] == old_k]
                if not items_old:
                    continue
                for new_k in range(K):
                    if new_k == old_k:
                        continue
                    new_assign = assign.copy()
                    ok = True
                    for item in items_old:
                        idx_item = items.index(item)
                        if item_cost[new_k][idx_item] >= float("inf"):
                            ok = False
                            break
                        new_assign[item] = new_k
                    if not ok:
                        continue
                    cost = total_cost(new_assign)
                    if cost < current - 1e-12:
                        assign = new_assign
                        current = cost
                        improved = True
                        break
                if improved:
                    break

            passes += 1

        return assign

    if popcount is not None and box_sum_by_j is not None:
        return _exact_assignment()
    return _greedy_assignment()


def _column_generation_fluid_rate(inst, active, popcount, box_sum_by_j, T, K, I):
    """Solve the deterministic order-level fluid LP by column generation and return preferred rates."""
    c_arr = np.asarray(inst.c, dtype=np.float64)
    b_arr = np.asarray(inst.b, dtype=np.float64)
    S_arr = np.asarray(inst.S, dtype=np.float64)

    cols = []
    col_set = set()

    def add_column(a_idx, items, j, assign):
        used = set(assign.values())
        cost = sum(float(c_arr[k, item, j]) for item, k in assign.items()) + sum(
            float(b_arr[k, j]) for k in used
        )
        usage = [(k, item) for item, k in assign.items() if k > 0]
        sig = tuple(assign[item] for item in items)
        key = (a_idx, sig)
        if key in col_set:
            return
        col_set.add(key)
        cols.append(
            {
                "a": a_idx,
                "items": items,
                "assign": assign.copy(),
                "cost": cost,
                "usage": usage,
            }
        )

    zero_lam = np.zeros((K, I), dtype=np.float64)

    # Initial columns: fallback, each single real facility, and the unconstrained
    # cheapest order-level assignment.
    for a_idx, a in enumerate(active):
        items = a["items"]
        j = a["j"]

        add_column(a_idx, items, j, {item: 0 for item in items})

        for k in range(1, K):
            assign_k = {}
            for item in items:
                if S_arr[k, item] > 1e-12:
                    assign_k[item] = k
                else:
                    assign_k[item] = 0
            add_column(a_idx, items, j, assign_k)

        assign_un = _solve_order_assignment(inst, items, j, zero_lam, popcount, box_sum_by_j)
        add_column(a_idx, items, j, assign_un)

    n_eq = len(active)

    cap_keys = []
    for k in range(1, K):
        for i in range(I):
            if S_arr[k, i] > 1e-12:
                cap_keys.append((k, i))
    cap_row = {key: idx for idx, key in enumerate(cap_keys)}
    n_ub = len(cap_keys)

    def build_lp():
        ncol = len(cols)
        c_vec = np.array([col["cost"] for col in cols], dtype=np.float64)

        eq_rows = []
        eq_cols = []
        eq_data = []
        for ci, col in enumerate(cols):
            eq_rows.append(col["a"])
            eq_cols.append(ci)
            eq_data.append(1.0)

        if eq_data:
            A_eq = coo_matrix((eq_data, (eq_rows, eq_cols)), shape=(n_eq, ncol)).tocsr()
        else:
            A_eq = coo_matrix((n_eq, ncol), dtype=np.float64).tocsr()

        b_eq = np.array([a["D"] for a in active], dtype=np.float64)

        ub_rows = []
        ub_cols = []
        ub_data = []
        for ci, col in enumerate(cols):
            for k, item in col["usage"]:
                row = cap_row[(k, item)]
                ub_rows.append(row)
                ub_cols.append(ci)
                ub_data.append(1.0)

        if n_ub > 0:
            if ub_data:
                A_ub = coo_matrix((ub_data, (ub_rows, ub_cols)), shape=(n_ub, ncol)).tocsr()
            else:
                A_ub = coo_matrix((n_ub, ncol), dtype=np.float64).tocsr()
            b_ub = np.array([S_arr[k, item] for k, item in cap_keys], dtype=np.float64)
        else:
            A_ub = None
            b_ub = None

        return c_vec, A_eq, A_ub, b_eq, b_ub

    def solve_lp(c_vec, A_eq, A_ub, b_eq, b_ub):
        try:
            if A_ub is None:
                return linprog(
                    c_vec,
                    A_eq=A_eq,
                    b_eq=b_eq,
                    bounds=(0, None),
                    method="highs",
                    options={"disp": False},
                )
            return linprog(
                c_vec,
                A_ub=A_ub,
                b_ub=b_ub,
                A_eq=A_eq,
                b_eq=b_eq,
                bounds=(0, None),
                method="highs",
                options={"disp": False},
            )
        except Exception:
            return None

    lam = np.zeros((K, I), dtype=np.float64)
    mu = np.zeros(n_eq, dtype=np.float64)
    max_iters = 30
    final_res = None

    for _ in range(max_iters):
        c_vec, A_eq, A_ub, b_eq, b_ub = build_lp()
        res = solve_lp(c_vec, A_eq, A_ub, b_eq, b_ub)
        if res is None or not res.success:
            break

        y = res.x
        if not np.all(np.isfinite(y)):
            break

        if not hasattr(res, "eqlin") or res.eqlin is None:
            break
        mu = np.asarray(res.eqlin.marginals, dtype=np.float64).copy()
        if mu.shape != (n_eq,):
            break

        lam_row = np.zeros(n_ub, dtype=np.float64)
        if hasattr(res, "ineqlin") and res.ineqlin is not None:
            lam_row = np.asarray(res.ineqlin.marginals, dtype=np.float64).copy()

        lam.fill(0.0)
        for idx, (k, item) in enumerate(cap_keys):
            val = lam_row[idx]
            if not np.isfinite(val) or val < 0:
                val = 0.0
            lam[k, item] = val

        # Sign correction for equality marginals using basic columns.
        usage_lam = np.array(
            [sum(lam[k, i] for k, i in col["usage"]) for col in cols],
            dtype=np.float64,
        )
        a_cols = np.array([col["a"] for col in cols], dtype=np.int32)
        basic = np.where(y > 1e-7)[0]
        if basic.size:
            r_plus_basic = c_vec[basic] + usage_lam[basic] + mu[a_cols[basic]]
            r_minus_basic = c_vec[basic] + usage_lam[basic] - mu[a_cols[basic]]
            if np.mean(np.abs(r_minus_basic)) < np.mean(np.abs(r_plus_basic)):
                mu = -mu

        added = False
        for a_idx, a in enumerate(active):
            items = a["items"]
            j = a["j"]
            assign = _solve_order_assignment(inst, items, j, lam, popcount, box_sum_by_j)

            used = set(assign.values())
            cost_actual = sum(float(c_arr[k, item, j]) for item, k in assign.items()) + sum(
                float(b_arr[k, j]) for k in used
            )
            lam_usage = sum(float(lam[k, item]) for item, k in assign.items() if k > 0)
            reduced = cost_actual + lam_usage + mu[a_idx]

            if reduced < -1e-6:
                usage = [(k, item) for item, k in assign.items() if k > 0]
                sig = tuple(assign[item] for item in items)
                key = (a_idx, sig)
                if key not in col_set:
                    col_set.add(key)
                    cols.append(
                        {
                            "a": a_idx,
                            "items": items,
                            "assign": assign.copy(),
                            "cost": cost_actual,
                            "usage": usage,
                        }
                    )
                    added = True

        final_res = res
        if not added:
            break

    # Solve the final master once with all generated columns.
    c_vec, A_eq, A_ub, b_eq, b_ub = build_lp()
    res = solve_lp(c_vec, A_eq, A_ub, b_eq, b_ub)
    if res is None or not res.success:
        if final_res is not None and final_res.success:
            res = final_res
        else:
            return None

    y = res.x
    usage = np.zeros((K, I), dtype=np.float64)
    for ci, col in enumerate(cols):
        val = y[ci]
        if val > 1e-10:
            for k, item in col["usage"]:
                usage[k, item] += val

    preferred_rate = usage / T
    if K > 1:
        cap = S_arr[1:, :] / T
        preferred_rate[1:, :] = np.minimum(preferred_rate[1:, :], cap)
    preferred_rate = np.maximum(preferred_rate, 0.0)
    return preferred_rate.astype(np.float32)


def _unconstrained_fluid_rate(inst, active, popcount, box_sum_by_j, T, K, I):
    """Fallback heuristic: expected usage from unconstrained cheapest order assignments."""
    S_arr = np.asarray(inst.S, dtype=np.float64)
    zero_lam = np.zeros((K, I), dtype=np.float64)
    usage = np.zeros((K, I), dtype=np.float64)

    for a in active:
        items = a["items"]
        j = a["j"]
        D = a["D"]
        assign = _solve_order_assignment(inst, items, j, zero_lam, popcount, box_sum_by_j)
        for item, k in assign.items():
            if k > 0:
                usage[k, item] += D

    rate = usage / T
    if K > 1:
        cap = S_arr[1:, :] / T
        rate[1:, :] = np.minimum(rate[1:, :], cap)
    return np.maximum(rate, 0.0).astype(np.float32)


def presolve(inst):
    S_arr = np.asarray(inst.S)
    K = S_arr.shape[0]
    I = S_arr.shape[1]

    lam_arr = np.asarray(inst.lam, dtype=np.float64)
    J = lam_arr.shape[1]
    T = float(inst.T)

    active = []
    for q in range(len(inst.order_types)):
        items = list(inst.order_types[q])
        if not items:
            continue
        for j in range(J):
            D = lam_arr[q, j] * T
            if D > 1e-12:
                active.append({"q": q, "j": j, "D": D, "items": items})

    if not active:
        preferred_rate = np.zeros((K, I), dtype=np.float32)
    else:
        popcount, box_sum_by_j = _prepare_exact_lookup(inst, K, J)
        preferred_rate = _column_generation_fluid_rate(
            inst, active, popcount, box_sum_by_j, T, K, I
        )
        if preferred_rate is None:
            preferred_rate = _unconstrained_fluid_rate(
                inst, active, popcount, box_sum_by_j, T, K, I
            )

    data = {
        "preferred_rate": preferred_rate.astype(np.float32),
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="lp_fluid_preferred_rate_by_facility_item",
        description=(
            "Capacity-aware expected per-period item-level usage rates by facility, computed from "
            "a deterministic order-level fluid LP solved by column generation. Each LP column "
            "represents an exact order-level assignment pattern, so per-order box fees are modeled "
            "correctly in the fluid optimum. Dispatch should compare live stock to preferred_rate * (T - t)."
        ),
        form=(
            "Artifact.data has keys: preferred_rate (float32 array shape (K, I), "
            "K=inst.n_facilities, I=number of items), item_ids (int32 array shape (I,)), "
            "facility_ids (int32 array shape (K,)). preferred_rate[k,i] is the expected number "
            "of incoming orders per period that should use real facility k for item i under the "
            "deterministic fluid optimum. Real-facility rates are capped by initial stock / T."
        ),
        data=data,
    )