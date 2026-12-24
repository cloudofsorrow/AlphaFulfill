# PRESOLVE_PURPOSE: Provide a pair-specific Poisson-bid-price model for real
# facility-item inventory. For each pair (k,i), the artifact stores:
#   (i) demand_rate: expected potential-use rate (per period) of orders where
#       one unit of k,i can reduce cost compared with the next-best assignment;
#   (ii) unit_value: a calibrated per-unit opportunity value used as the cap in
#       a Poisson survival penalty.
# Dispatch can then penalize using one unit of k,i by
#     penalty = unit_value[k,i] * P(Poisson(demand_rate[k,i] * future_periods) >= S[k,i]).
# This approximates the marginal future value of inventory better than a linear
# stock-ratio rule, especially when stock is low.
# ARTIFACT_DATA_SCHEMA:
# {
#   "demand_rate": (K, I) float32 array, per-period potential demand rate for each facility-item pair,
#   "unit_value": (K, I) float32 array, pair-specific opportunity-value cap,
#   "item_ids": (I,) int32 array,
#   "facility_ids": (K,) int32 array
# }
# Fallback row 0 is always zero.

import numpy as np

try:
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix
    from scipy.stats import poisson
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False


def _enum_order_masks(c, b, items, j, K):
    """Enumerate all facility subsets for one order and return cost arrays."""
    N = 1 << K
    mask_arr = np.arange(1, N, dtype=np.int64)
    m = len(items)

    min_item = np.full((m, N), np.inf, dtype=np.float64)
    box_cost = np.zeros(N, dtype=np.float64)

    for mask in mask_arr:
        bits = int(mask)
        k = 0
        bc = 0.0
        while bits:
            if bits & 1:
                bc += float(b[k, j])
            bits >>= 1
            k += 1
        box_cost[mask] = bc

    for idx, item in enumerate(items):
        for mask in mask_arr:
            bits = int(mask)
            k = 0
            best = np.inf
            while bits:
                if bits & 1:
                    val = float(c[k, item, j])
                    if val < best:
                        best = val
                bits >>= 1
                k += 1
            min_item[idx, mask] = best

    total_cost = box_cost + np.sum(min_item, axis=0)
    total_cost[0] = np.inf
    return mask_arr, total_cost, min_item


def _poisson_sf(k, mu):
    """P(Poisson(mu) > k). Used for calibration in presolve."""
    if k < 0:
        return 1.0
    if mu <= 0:
        return 0.0
    if HAS_SCIPY:
        try:
            return float(poisson.sf(k, mu))
        except Exception:
            pass

    import math
    if mu > 30.0:
        return 0.5 * math.erfc((k + 0.5 - mu) / math.sqrt(2.0 * mu))

    term = math.exp(-mu)
    cdf = term
    for m in range(1, int(k) + 1):
        term *= mu / m
        cdf += term
    return max(0.0, 1.0 - cdf)


def _solve_flow_orders(flow_orders, S, c, b, K, I, shadow_cap):
    """Solve a deterministic fluid LP for a set of order counts.

    Returns usage, dual, solved.  The duals are capacity shadow prices clipped
    to shadow_cap.
    """
    usage = np.zeros((K, I), dtype=np.float64)
    dual = np.zeros((K, I), dtype=np.float64)

    if not HAS_SCIPY:
        return usage, dual, False

    n_vars_est = sum((len(items) + 1) * K
                     for _, items, _, d in flow_orders if d > 1e-12)
    if n_vars_est == 0 or n_vars_est > 120000:
        return usage, dual, False

    n_vars = 0
    y_idx = {}
    x_idx = {}
    x_records = []
    x_links = []
    obj = []
    bounds = []

    for q, items, j, d in flow_orders:
        if d <= 1e-12:
            continue
        for k in range(K):
            y_idx[(q, j, k)] = n_vars
            obj.append(d * float(b[k, j]))
            bounds.append((0.0, 1.0))
            n_vars += 1

        for item in items:
            for k in range(K):
                x_idx[(q, j, item, k)] = n_vars
                x_records.append((n_vars, k, item, d))
                x_links.append((n_vars, y_idx[(q, j, k)]))
                obj.append(d * float(c[k, item, j]))
                bounds.append((0.0, None))
                n_vars += 1

    eq_rows, eq_cols, eq_data, eq_b = [], [], [], []
    row = 0
    for q, items, j, d in flow_orders:
        if d <= 1e-12:
            continue
        for item in items:
            for k in range(K):
                eq_rows.append(row)
                eq_cols.append(x_idx[(q, j, item, k)])
                eq_data.append(1.0)
            eq_b.append(1.0)
            row += 1

    ub_rows, ub_cols, ub_data, ub_b = [], [], [], []
    cap_map = []

    for k in range(1, K):
        for item in range(I):
            cap_row = len(ub_b)
            cap_map.append((k, item))

            for q, items, j, d in flow_orders:
                if d <= 1e-12:
                    continue
                if item in items:
                    ub_rows.append(cap_row)
                    ub_cols.append(x_idx[(q, j, item, k)])
                    ub_data.append(d)

            ub_b.append(float(S[k, item]))

    for x_var, y_var in x_links:
        cap_row = len(ub_b)
        ub_rows.append(cap_row)
        ub_cols.append(x_var)
        ub_data.append(1.0)

        ub_rows.append(cap_row)
        ub_cols.append(y_var)
        ub_data.append(-1.0)

        ub_b.append(0.0)

    A_eq = csr_matrix((eq_data, (eq_rows, eq_cols)),
                      shape=(len(eq_b), n_vars))
    A_ub = csr_matrix((ub_data, (ub_rows, ub_cols)),
                      shape=(len(ub_b), n_vars))

    try:
        res = linprog(
            np.asarray(obj, dtype=np.float64),
            A_ub=A_ub,
            b_ub=np.asarray(ub_b, dtype=np.float64),
            A_eq=A_eq,
            b_eq=np.asarray(eq_b, dtype=np.float64),
            bounds=bounds,
            method="highs",
        )
    except Exception:
        return usage, dual, False

    if res.status != 0 or res.x is None:
        return usage, dual, False

    for idx, k, item, d in x_records:
        val = float(res.x[idx])
        if val > 1e-12:
            usage[k, item] += val * d

    try:
        marginals = res.ineqlin.marginals
    except AttributeError:
        marginals = None

    if marginals is not None and len(marginals) >= len(cap_map):
        for cap_idx, (k, item) in enumerate(cap_map):
            m = abs(float(marginals[cap_idx]))
            if np.isfinite(m) and m > 0:
                dual[k, item] = min(m, shadow_cap)

    return usage, dual, True


def presolve(inst):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S0 = np.asarray(inst.S, dtype=np.float64)
    K, I = S0.shape
    T = int(inst.T)

    lam = np.asarray(inst.lam, dtype=np.float64)
    Q = len(inst.order_types)
    J = lam.shape[1]

    caps = np.zeros((K, I), dtype=np.float64)
    usage_potential = np.zeros((K, I), dtype=np.float64)

    # ---------- order-level pair values and potential-demand rates ----------
    if K <= 13:
        for q, items in enumerate(inst.order_types):
            if not items:
                continue
            items = list(items)
            for j in range(J):
                d = float(lam[q, j]) * T
                if d <= 1e-12:
                    continue

                mask_arr, total_cost, min_item = _enum_order_masks(c, b, items, j, K)

                for idx_i, item in enumerate(items):
                    for k in range(1, K):
                        bit = 1 << k
                        containing = (mask_arr & bit).astype(bool)

                        if np.any(containing):
                            forced_vals = (
                                total_cost[mask_arr[containing]]
                                - min_item[idx_i, mask_arr[containing]]
                                + c[k, item, j]
                            )
                            best_forced = float(np.min(forced_vals))
                        else:
                            best_forced = np.inf

                        not_containing = ~containing
                        if np.any(not_containing):
                            best_forbid = float(np.min(total_cost[mask_arr[not_containing]]))
                        else:
                            best_forbid = np.inf

                        # Exclude k for item i only, while k may still be used
                        # by other items and thus its box fee may already be paid.
                        if np.any(containing):
                            cont_masks = mask_arr[containing]
                            alt_vals = np.full(cont_masks.shape, np.inf, dtype=np.float64)
                            for ai, mask in enumerate(cont_masks):
                                bits = int(mask)
                                kk = 0
                                best_alt = np.inf
                                while bits:
                                    if bits & 1 and kk != k:
                                        val = float(c[kk, item, j])
                                        if val < best_alt:
                                            best_alt = val
                                    bits >>= 1
                                    kk += 1
                                alt_vals[ai] = best_alt

                            forbid_containing = (
                                total_cost[cont_masks]
                                - min_item[idx_i, cont_masks]
                                + alt_vals
                            )
                            if np.any(np.isfinite(forbid_containing)):
                                best_forbid = min(best_forbid, float(np.min(forbid_containing)))

                        if np.isfinite(best_forced) and np.isfinite(best_forbid):
                            saving = best_forbid - best_forced
                            if saving > caps[k, item]:
                                caps[k, item] = float(saving)
                            if saving > 1e-9:
                                usage_potential[k, item] += d

        caps = np.maximum(caps, 0.0)
        usage_potential[0, :] = 0.0

    else:
        # Rare fallback for very large K: use static bounds and a rough rate.
        c0 = c[0, :, :]
        b0 = b[0, :]
        for k in range(1, K):
            saving = c0 - c[k, :, :] + b0[None, :]
            caps[k, :] = np.maximum(0.0, np.max(saving, axis=1))

        for q, items in enumerate(inst.order_types):
            if not items:
                continue
            items = list(items)
            for j in range(J):
                d = float(lam[q, j]) * T
                if d <= 1e-12:
                    continue
                for item in items:
                    best_k = min(range(K), key=lambda kk: c[kk, item, j])
                    usage_potential[best_k, item] += d

    rate = usage_potential / max(T, 1)
    rate[0, :] = 0.0

    # ---------- stochastic LP duals for calibration ----------
    probs = np.concatenate(([float(inst.lam0)], lam.ravel()))
    probs = np.clip(probs, 0.0, None)
    prob_sum = probs.sum()
    if prob_sum <= 0:
        probs = np.full_like(probs, 1.0 / len(probs), dtype=np.float64)
    else:
        probs = probs / prob_sum

    H0 = max(1, T - 1)
    n_scenarios = 12 if T <= 80 else 8 if T <= 200 else 5
    rng = np.random.default_rng(20250701 + int(T) + K)

    dual_sum = np.zeros((K, I), dtype=np.float64)
    n_ok = 0

    if HAS_SCIPY:
        global_cap = max(1e-6, float(np.max(caps)))

        for _ in range(n_scenarios):
            counts = rng.multinomial(H0, probs)
            flow_orders = []

            for q, items in enumerate(inst.order_types):
                if not items:
                    continue
                items = list(items)
                for j in range(J):
                    cnt = int(counts[1 + q * J + j])
                    if cnt > 0:
                        flow_orders.append((q, items, j, float(cnt)))

            if not flow_orders:
                dual_sum += np.zeros((K, I), dtype=np.float64)
                n_ok += 1
                continue

            _, dual, solved = _solve_flow_orders(
                flow_orders, S0, c, b, K, I, global_cap
            )
            if solved:
                dual_sum += dual
                n_ok += 1

    unit_value = np.zeros((K, I), dtype=np.float64)

    if n_ok > 0:
        dual_avg = dual_sum / n_ok
        for k in range(1, K):
            for i in range(I):
                if caps[k, i] <= 0:
                    continue
                if dual_avg[k, i] <= 0:
                    unit_value[k, i] = 0.0
                    continue

                mu0 = float(rate[k, i]) * H0
                tail = _poisson_sf(S0[k, i], mu0)  # P(Poisson(mu0) > S0[k,i])
                if tail > 1e-6:
                    p = float(dual_avg[k, i]) / tail
                else:
                    p = caps[k, i]

                unit_value[k, i] = max(0.0, min(p, caps[k, i]))
    else:
        # Without reliable solver-based duals, fall back to the order-level caps.
        unit_value[1:, :] = caps[1:, :]

    unit_value[0, :] = 0.0

    data = {
        "demand_rate": rate.astype(np.float32),
        "unit_value": unit_value.astype(np.float32),
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="poisson_pair_bid",
        description=(
            "Pair-specific Poisson bid-price parameters. demand_rate is the per-period "
            "potential-demand rate for each real facility-item pair; unit_value is a "
            "calibrated per-unit opportunity-value cap. Dispatch should penalize using "
            "a real facility-item pair by "
            "unit_value[k,i] * P(Poisson(demand_rate[k,i] * future_periods) >= S[k,i])."
        ),
        form=(
            "Artifact.data keys: demand_rate (K,I float32, per-period rate); "
            "unit_value (K,I float32, opportunity-value cap); "
            "item_ids (I, int32); facility_ids (K, int32). "
            "Fallback row 0 is zero in both arrays."
        ),
        data=data,
    )