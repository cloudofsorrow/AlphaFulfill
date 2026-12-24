# PRESOLVE_PURPOSE: Provide an approximate per-period protection rate for each
# real facility-item pair. The rates are estimated with a sample-average
# Lagrangian subgradient method. Each subproblem is an exact/order-level
# assignment for one order type, so the per-order box fee is modeled as a
# per used facility and not through a fractional facility-opening variable.
#
# ARTIFACT_DATA_SCHEMA:
# {
#   "target_rate": (K, I) float32 array, K=inst.n_facilities, I=number of items.
#                  target_rate[0, :] is always zero.
#   "rate_horizon": int, the number of future periods used to encode target_rate
#                   (max(1, T-1)).
#   "item_ids": (I,) int32 array,
#   "facility_ids": (K,) int32 array
# }
#
# DISPATCH DECODE FORMULA:
#   future_periods = max(0, T - t - 1)
#   local_cap[k, i] = max_j [ c[0, i, j] - c[k, i, j] + max(0, b[0, j] - b[k, j]) ]
#   target = target_rate[k, i] * future_periods
#   penalty = local_cap[k, i] * max(0.0, 1.0 - S[k, i] / target)   if target > 0
#   penalty = 0.0                                                  otherwise
#
# This is an approximate marginal-scarcity policy, not an exact reproduction
# of an LP dual at the initial state.

import numpy as np


def _compute_local_cap(inst):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    K, I, J = c.shape

    cap = np.zeros((K, I), dtype=np.float64)
    if K > 1:
        b0 = b[0:1, :]
        for k in range(1, K):
            gap = c[0] - c[k] + np.maximum(0.0, b0 - b[k:k + 1, :])
            cap[k, :] = np.max(gap, axis=1)

    cap[1:, :] = np.maximum(cap[1:, :], 1e-6)
    return cap


def _solve_item_dp(items, j, lam, c, b):
    """Exact order-level assignment for small item counts.

    The DP works over the remaining items still to assign to real facilities.
    It charges the per-order box fee once for each facility that is actually
    used, including facility 0 only if fallback items remain.
    """
    m = len(items)
    K = len(b)
    full = (1 << m) - 1
    INF = 1e100

    v0 = [float(c[0, item, j]) for item in items]
    v_real = {
        p: {k: float(c[k, item, j]) + float(lam[k, item]) for k in range(1, K)}
        for p, item in enumerate(items)
    }

    dp = [INF] * (1 << m)
    dp[full] = 0.0
    choices = [None] * (K - 1)

    for kidx, k in enumerate(range(1, K)):
        new_dp = dp.copy()
        choice_k = {}

        # Precompute the adjusted item cost for every subset assigned to k.
        sum_cost = [0.0] * (1 << m)
        for mask in range(1, full + 1):
            lsb = mask & -mask
            p = lsb.bit_length() - 1
            prev = mask ^ lsb
            sum_cost[mask] = sum_cost[prev] + v_real[p][k]

        for mask in range(full + 1):
            base = dp[mask]
            if base >= INF:
                continue

            sub = mask
            while sub:
                val = base + float(b[k, j]) + sum_cost[sub]
                nmask = mask ^ sub
                if val < new_dp[nmask] - 1e-12:
                    new_dp[nmask] = val
                    choice_k[nmask] = (mask, sub)
                sub = (sub - 1) & mask

        dp = new_dp
        choices[kidx] = choice_k

    best_cost = INF
    best_mask = full

    # Add fallback costs for the items not assigned to any real facility.
    for mask in range(full + 1):
        if dp[mask] >= INF:
            continue

        cost = dp[mask]
        rem = mask
        while rem:
            lsb = rem & -rem
            p = lsb.bit_length() - 1
            cost += v0[p]
            rem ^= lsb

        if mask:
            cost += float(b[0, j])

        # On ties prefer fewer fallback items (smaller remaining mask).
        if cost < best_cost - 1e-12 or (
            abs(cost - best_cost) <= 1e-12 and mask < best_mask
        ):
            best_cost = cost
            best_mask = mask

    assignment = [0] * m

    rem = best_mask
    while rem:
        lsb = rem & -rem
        p = lsb.bit_length() - 1
        assignment[p] = 0
        rem ^= lsb

    mask = best_mask
    for kidx in range(K - 2, -1, -1):
        choice = choices[kidx].get(mask)
        if choice is not None:
            prev, sub = choice
            ss = sub
            while ss:
                lsb = ss & -ss
                p = lsb.bit_length() - 1
                assignment[p] = kidx + 1
                ss ^= lsb
            mask = prev

    return {items[p]: assignment[p] for p in range(m)}


def _solve_facility_heuristic(items, j, lam, c, b):
    """Facility-set local search for larger order types.

    It selects a set of real facilities, assigns each item to the cheapest
    selected facility (fallback is always available), and charges each used
    facility's box fee exactly once per order.
    """
    m = len(items)
    K = len(b)

    v0 = [float(c[0, item, j]) for item in items]
    v_real = {
        p: {k: float(c[k, item, j]) + float(lam[k, item]) for k in range(1, K)}
        for p, item in enumerate(items)
    }

    def evaluate(F):
        available = set(F)
        available.add(0)

        assign = [0] * m
        used = set()
        total = 0.0

        for p in range(m):
            best_k = 0
            best_v = v0[p]

            for k in available:
                if k == 0:
                    continue
                v = v_real[p][k]
                if v < best_v - 1e-12 or (
                    abs(v - best_v) <= 1e-12 and best_k == 0 and k != 0
                ):
                    best_v = v
                    best_k = k

            assign[p] = best_k
            used.add(best_k)

        total += sum(float(b[k, j]) for k in used)
        for p in range(m):
            if assign[p] == 0:
                total += v0[p]
            else:
                total += v_real[p][assign[p]]

        return total, assign

    starts = [set()]
    for k in range(1, K):
        starts.append({k})
    if K <= 15:
        starts.append(set(range(1, K)))

    best_cost = 1e100
    best_assign = None

    for start in starts:
        F = set(start)
        cur_cost, cur_assign = evaluate(F)

        for _ in range(8):
            improved = False

            # Add a facility.
            for k in range(1, K):
                if k in F:
                    continue
                cost, assign = evaluate(F | {k})
                if cost < cur_cost - 1e-12:
                    F.add(k)
                    cur_cost = cost
                    cur_assign = assign
                    improved = True
                    break

            if improved:
                continue

            # Remove a facility.
            for k in list(F):
                cost, assign = evaluate(F - {k})
                if cost < cur_cost - 1e-12:
                    F.remove(k)
                    cur_cost = cost
                    cur_assign = assign
                    improved = True
                    break

            if improved:
                continue

            # Swap a used facility with an unused one.
            for k in list(F):
                for l in range(1, K):
                    if l in F:
                        continue
                    cost, assign = evaluate((F - {k}) | {l})
                    if cost < cur_cost - 1e-12:
                        F = (F - {k}) | {l}
                        cur_cost = cost
                        cur_assign = assign
                        improved = True
                        break
                if improved:
                    break

            if not improved:
                break

        if cur_cost < best_cost - 1e-12:
            best_cost = cur_cost
            best_assign = cur_assign

    if best_assign is None:
        return {item: 0 for item in items}

    return {items[p]: best_assign[p] for p in range(m)}


def _assign_order(items, j, lam, c, b):
    """Exact/order-level assignment used inside the Lagrangian subproblem."""
    if not items:
        return {}
    if len(b) <= 1:
        return {item: 0 for item in items}

    if len(items) <= 7:
        return _solve_item_dp(items, j, lam, c, b)
    return _solve_facility_heuristic(items, j, lam, c, b)


def _lagrangian_dual_one(flow_counts, S, c, b, local_cap, iterations):
    """Estimate Lagrangian scarcity multipliers for one integer scenario.

    The subproblem assigns each order type exactly once, so the per-order box
    fee is charged only for the facilities actually used by that order type.
    """
    K, I = S.shape
    lam = np.zeros((K, I), dtype=np.float64)

    if K > 1:
        zero_stock = S[1:, :] <= 1e-9
        lam[1:, :] = np.where(zero_stock, local_cap[1:, :], 0.0)
    else:
        zero_stock = None

    usage = np.zeros((K, I), dtype=np.float64)

    for it in range(iterations):
        usage.fill(0.0)

        for q, items, j, cnt in flow_counts:
            if cnt <= 0:
                continue
            assign = _assign_order(items, j, lam, c, b)
            for item, k in assign.items():
                usage[k, item] += cnt

        if K <= 1:
            break

        violation = usage[1:, :] - S[1:, :]
        scale = np.maximum(S[1:, :], 1.0)
        rel = np.clip(violation / scale, -0.5, 0.5)
        step_coef = 0.3 / np.sqrt(1.0 + it)

        lam[1:, :] = lam[1:, :] + step_coef * rel * local_cap[1:, :]
        lam[1:, :] = np.clip(lam[1:, :], 0.0, local_cap[1:, :])
        lam[1:, :] = np.where(zero_stock, local_cap[1:, :], lam[1:, :])

    if K > 1:
        slack = S[1:, :] - usage[1:, :]
        tol = 1e-6 * np.maximum(S[1:, :], 1.0)
        lam[1:, :] = np.where(slack > tol, 0.0, lam[1:, :])
        lam[1:, :] = np.where(zero_stock, local_cap[1:, :], lam[1:, :])

    return lam, usage


def presolve(inst):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S = np.asarray(inst.S, dtype=np.float64)
    K, I = S.shape
    lam_arr = np.asarray(inst.lam, dtype=np.float64)
    J = lam_arr.shape[1]
    T_int = int(inst.T)

    local_cap = _compute_local_cap(inst)
    rate_horizon = max(1, T_int - 1)

    if T_int <= 1:
        data = {
            "target_rate": np.zeros((K, I), dtype=np.float32),
            "rate_horizon": rate_horizon,
            "item_ids": np.arange(I, dtype=np.int32),
            "facility_ids": np.arange(K, dtype=np.int32),
        }
        return Artifact(
            id="lagrangian_bid_levels",
            description=(
                "Zero protection rates: there are no periods after the current "
                "arrival, so real inventory has no future scarcity value."
            ),
            form=(
                "target_rate float32 (K,I), rate_horizon int, item_ids int32 (I,), "
                "facility_ids int32 (K,). target_rate[0,:] is zero."
            ),
            data=data,
        )

    H = float(rate_horizon)

    probs = np.concatenate(
        ([float(inst.lam0)], lam_arr.ravel())
    )
    probs = np.clip(probs, 0.0, None)
    probs_sum = probs.sum()
    if probs_sum <= 0:
        probs = np.full_like(probs, 1.0 / len(probs), dtype=np.float64)
    else:
        probs = probs / probs_sum

    q_count = 0
    for q, items in enumerate(inst.order_types):
        if not items:
            continue
        for j in range(J):
            if float(inst.lam[q, j]) * H > 1e-6:
                q_count += 1

    if q_count <= 100:
        n_scenarios = 6
        n_iterations = 10
    elif q_count <= 400:
        n_scenarios = 3
        n_iterations = 6
    else:
        n_scenarios = 2
        n_iterations = 4

    rng = np.random.default_rng(20250701)

    dual_list = []
    usage_list = []

    for _ in range(n_scenarios):
        counts = rng.multinomial(rate_horizon, probs)

        flow_counts = []
        for q, items in enumerate(inst.order_types):
            if not items:
                continue
            for j in range(J):
                cnt = counts[1 + q * J + j]
                if cnt > 0:
                    flow_counts.append((q, list(items), j, int(cnt)))

        if not flow_counts:
            dual_list.append(np.zeros((K, I), dtype=np.float64))
            usage_list.append(np.zeros((K, I), dtype=np.float64))
            continue

        dual_scenario, usage_scenario = _lagrangian_dual_one(
            flow_counts, S, c, b, local_cap, n_iterations
        )
        dual_list.append(dual_scenario)
        usage_list.append(usage_scenario)

    dual_avg = np.clip(
        np.mean(np.stack(dual_list, axis=0), axis=0),
        0.0,
        local_cap,
    )
    usage_avg = np.mean(np.stack(usage_list, axis=0), axis=0)

    target_rate = np.zeros((K, I), dtype=np.float64)

    if K > 1:
        usage_real = np.minimum(usage_avg[1:, :], S[1:, :])
        base_rate = usage_real / H

        dual_real = np.clip(dual_avg[1:, :], 0.0, local_cap[1:, :])
        cap_real = np.maximum(local_cap[1:, :], 1e-6)
        frac = np.clip(dual_real / cap_real, 0.0, 0.999999)

        denom = np.maximum(1.0 - frac, 1e-6)
        with np.errstate(divide="ignore", invalid="ignore"):
            scarcity_rate = S[1:, :] / denom / H
        scarcity_rate = np.nan_to_num(
            scarcity_rate, nan=0.0, posinf=0.0, neginf=0.0
        )

        target_real = np.where(
            dual_real > 1e-8,
            np.maximum(base_rate, scarcity_rate),
            base_rate,
        )

        zero_stock = S[1:, :] <= 1e-9
        min_positive_rate = 1e-6 / H
        target_real = np.where(
            zero_stock & (dual_real > 1e-8),
            np.maximum(target_real, min_positive_rate),
            target_real,
        )

        target_real = np.clip(target_real, 0.0, 1e9)
        target_rate[1:, :] = target_real

    data = {
        "target_rate": target_rate.astype(np.float32),
        "rate_horizon": rate_horizon,
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="lagrangian_bid_levels",
        description=(
            "Approximate per-period protection rates for real facility-item pairs. "
            "Rates are estimated with a sample-average Lagrangian subgradient method "
            "using exact order-level assignment subproblems, so per-order box fees are "
            "not approximated by fractional facility-opening variables. Dispatch decodes "
            "linear scarce-inventory penalties from these rates."
        ),
        form=(
            "Artifact.data keys: target_rate float32 (K,I); "
            "rate_horizon int (max(1,T-1)); item_ids int32 (I,); "
            "facility_ids int32 (K,). target_rate[0,:] is zero. "
            "Dispatch decodes: future=max(0,T-t-1); "
            "cap[k,i]=max_j(c[0,i,j]-c[k,i,j]+max(0,b[0,j]-b[k,j])); "
            "target=target_rate[k,i]*future; "
            "penalty=cap[k,i]*max(0,1-S[k,i]/target) if target>0 else 0."
        ),
        data=data,
    )