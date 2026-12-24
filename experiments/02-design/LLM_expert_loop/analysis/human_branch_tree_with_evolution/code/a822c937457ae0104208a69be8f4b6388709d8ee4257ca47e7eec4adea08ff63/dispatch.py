# DISPATCH_STRATEGY: Use the presolve Artifact demand_rate/shadow_cap as a
# Poisson pivotal inventory penalty. For each real facility-item pair, add
# penalty = shadow_cap * P(Poisson(demand_rate[k,i] * rem) >= S[k,i]) to the
# item shipping cost, where rem = rate_horizon - t (fallback T-t-1). Then solve
# the order-level assignment minimizing item costs plus per-order box fees
# b[k,j]. Exact enumeration is used when the candidate facility count is small;
# otherwise a multi-start local search optimizes the same order-level objective.
import math
import numpy as np

try:
    from scipy.special import gammainc
except Exception:
    gammainc = None


_INF = 1e100


def _extract_artifact_params(inst, artifact, t, T):
    """Load and validate demand_rate, shadow_cap, and remaining horizon."""
    K, I = inst.S.shape

    demand_rate = np.zeros((K, I), dtype=np.float64)
    shadow_cap = 0.0
    rem = max(0, int(T) - int(t) - 1)

    try:
        data = artifact_data(artifact, None)
    except Exception:
        data = None

    if isinstance(data, dict):
        raw_rate = data.get("demand_rate")
        try:
            arr = np.asarray(raw_rate, dtype=np.float64)
        except Exception:
            arr = None

        if arr is not None and arr.shape == (K, I):
            # Respect item_ids/facility_ids if present, otherwise assume canonical.
            item_ids = data.get("item_ids")
            facility_ids = data.get("facility_ids")
            if item_ids is not None and facility_ids is not None:
                try:
                    iids = np.asarray(item_ids).reshape(-1)
                    fids = np.asarray(facility_ids).reshape(-1)
                    if iids.shape == (I,) and fids.shape == (K,):
                        if not (np.array_equal(iids, np.arange(I)) and
                                np.array_equal(fids, np.arange(K))):
                            mapped = np.zeros((K, I), dtype=np.float64)
                            fpos = {}
                            for pos, fid in enumerate(fids):
                                try:
                                    fid = int(fid)
                                except Exception:
                                    continue
                                if 0 <= fid < K:
                                    fpos[fid] = pos
                            ipos = {}
                            for pos, iid in enumerate(iids):
                                try:
                                    iid = int(iid)
                                except Exception:
                                    continue
                                if 0 <= iid < I:
                                    ipos[iid] = pos
                            for k in range(K):
                                r = fpos.get(k)
                                if r is None:
                                    continue
                                for i in range(I):
                                    c = ipos.get(i)
                                    if c is None:
                                        continue
                                    mapped[k, i] = arr[r, c]
                            arr = mapped
                except Exception:
                    pass

            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            demand_rate = np.clip(arr, 0.0, None)

        raw_cap = data.get("shadow_cap")
        try:
            cap = float(raw_cap)
        except Exception:
            cap = 0.0
        if np.isfinite(cap) and cap > 0.0:
            shadow_cap = cap

        raw_horizon = data.get("rate_horizon")
        if raw_horizon is not None:
            try:
                rem = max(0, int(raw_horizon) - int(t))
            except Exception:
                rem = max(0, int(T) - int(t) - 1)

    return demand_rate, shadow_cap, rem


def _poisson_tail(s, lam):
    """P(Poisson(lam) >= s) for integer s >= 1.

    Uses scipy.special.gammainc(s, lam). With s=1 this is 1-exp(-lam).
    """
    if s <= 0:
        return 1.0
    if lam <= 0.0:
        return 0.0
    lam = float(lam)
    if lam > 1e9:
        lam = 1e9

    if gammainc is not None:
        try:
            return float(gammainc(float(s), lam))
        except Exception:
            pass

    # Fallback normal approximation if scipy is unavailable.
    z = (s - 0.5 - lam) / math.sqrt(max(lam, 1e-12))
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def _order_assignment(item_costs, box_costs, K):
    """Order-level assignment minimizing item costs + fixed per-facility box fees."""
    m = len(item_costs)
    if m == 0:
        return [], 0.0

    candidate = [k for k in range(K)
                 if any(item_costs[i][k] < _INF * 0.5 for i in range(m))]
    if not candidate:
        candidate = [0]

    cK = len(candidate)
    max_ops = 1_500_000

    def _exact_assignment():
        if cK > 20 or (1 << cK) * m > max_ops:
            return None, _INF

        box_sum = [0.0] * (1 << cK)
        for mask in range(1, 1 << cK):
            lsb = mask & -mask
            idx = (lsb.bit_length() - 1)
            box_sum[mask] = box_sum[mask ^ lsb] + box_costs[candidate[idx]]

        best_cost = _INF
        best_assign = None

        for mask in range(1, 1 << cK):
            fixed = box_sum[mask]
            if fixed >= best_cost:
                continue

            assign = []
            item_total = 0.0
            feasible = True

            for i in range(m):
                best_val = _INF
                best_k = -1
                tmp = mask
                row = item_costs[i]
                while tmp:
                    lsb = tmp & -tmp
                    k = candidate[lsb.bit_length() - 1]
                    val = row[k]
                    if val < best_val:
                        best_val = val
                        best_k = k
                    tmp ^= lsb

                if best_val >= _INF * 0.5:
                    feasible = False
                    break

                item_total += best_val
                assign.append(best_k)

            if not feasible:
                continue

            cost = fixed + item_total
            if cost < best_cost:
                best_cost = cost
                best_assign = assign

        return best_assign, best_cost

    def _total_cost(assign):
        used = set()
        cost = 0.0
        for i, k in enumerate(assign):
            val = item_costs[i][k]
            if val >= _INF * 0.5:
                return _INF
            cost += val
            used.add(k)
        for k in used:
            cost += box_costs[k]
        return cost

    def _local_search(start):
        assign = start[:]
        current = _total_cost(assign)
        m_local = len(assign)
        improved = True
        iterations = 0

        while improved and iterations < 100:
            improved = False
            iterations += 1
            for i in range(m_local):
                old_k = assign[i]
                for k in range(K):
                    if k == old_k:
                        continue
                    if item_costs[i][k] >= _INF * 0.5:
                        continue
                    new_assign = assign.copy()
                    new_assign[i] = k
                    cost = _total_cost(new_assign)
                    if cost < current - 1e-12:
                        assign = new_assign
                        current = cost
                        improved = True
                        break
                if improved:
                    break

        return assign, current

    def _heuristic_assignment():
        starts = []

        if all(item_costs[i][0] < _INF * 0.5 for i in range(m)):
            starts.append([0] * m)

        for k in range(K):
            if all(item_costs[i][k] < _INF * 0.5 for i in range(m)):
                starts.append([k] * m)

        for order in (range(m), range(m - 1, -1, -1)):
            used = set()
            assign = [0] * m
            ok = True
            for i in order:
                best_k = -1
                best_val = _INF
                for k in range(K):
                    val = item_costs[i][k]
                    if val >= _INF * 0.5:
                        continue
                    val += 0.0 if k in used else box_costs[k]
                    if val < best_val:
                        best_val = val
                        best_k = k
                if best_k < 0:
                    ok = False
                    break
                assign[i] = best_k
                used.add(best_k)
            if ok:
                starts.append(assign)

        assign = [0] * m
        ok = True
        for i in range(m):
            best_k = 0
            best_val = _INF
            for k in range(K):
                val = item_costs[i][k]
                if val < best_val:
                    best_val = val
                    best_k = k
            if best_val >= _INF * 0.5:
                ok = False
                break
            assign[i] = best_k
        if ok:
            starts.append(assign)

        best_assign = None
        best_cost = _INF
        for start in starts:
            assign, cost = _local_search(start)
            if cost < best_cost:
                best_cost = cost
                best_assign = assign

        if best_assign is None:
            best_assign = [0] * m
            best_cost = 0.0
        return best_assign, best_cost

    exact_assign, exact_cost = _exact_assignment()
    if exact_assign is not None:
        return exact_assign, exact_cost
    return _heuristic_assignment()


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    K, I = inst.S.shape
    demand_rate, shadow_cap, rem = _extract_artifact_params(inst, artifact, t, T)

    item_costs = []
    for i in items:
        row = [0.0] * K
        for k in range(K):
            if k == 0:
                penalty = 0.0
            else:
                stock = int(S[k, i])
                if stock <= 0:
                    row[k] = _INF
                    continue
                lam = demand_rate[k, i] * rem
                penalty = shadow_cap * _poisson_tail(stock, lam)
            row[k] = float(inst.c[k, i, j]) + penalty
        item_costs.append(row)

    box_costs = [float(inst.b[k, j]) for k in range(K)]

    assignment, _ = _order_assignment(item_costs, box_costs, K)
    if assignment is None:
        assignment = [0] * len(items)

    return {int(item): int(k) for item, k in zip(items, assignment)}