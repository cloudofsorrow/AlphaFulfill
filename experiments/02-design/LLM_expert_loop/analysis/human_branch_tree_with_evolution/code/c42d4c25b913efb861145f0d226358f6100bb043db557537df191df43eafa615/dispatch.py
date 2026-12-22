# DISPATCH_STRATEGY:
# 1) Extract the presolve fluid preferred_rate. If the artifact is missing or malformed,
#    treat preferred_rate as zero (orders are then cost-only assigned).
# 2) For each real facility/item, if current stock is scarce relative to
#    preferred_rate[k,i]*(T-t), add a scarcity penalty to its variable cost:
#        P(Poisson(preferred_rate*(T-t)) >= stock) *
#        max(0, fallback_variable_cost - real_variable_cost +
#             max(0, fallback_box_fee - real_box_fee)).
#    This makes the fluid plan the primary signal while staying order-level.
# 3) Solve the current order-level assignment with adjusted item costs and original
#    per-order box fees. Exact subset enumeration is used up to 11 real facilities;
#    otherwise greedy opening plus local search is used.
from scipy.stats import poisson
import numpy as np

EXACT_MAX_REAL = 11


def _extract_pref(artifact, K, I):
    data = artifact_data(artifact, None)
    if not isinstance(data, dict):
        return np.zeros((K, I), dtype=np.float64)

    rate = data.get("preferred_rate")
    if rate is None:
        return np.zeros((K, I), dtype=np.float64)

    try:
        arr = np.asarray(rate, dtype=np.float64)
    except Exception:
        return np.zeros((K, I), dtype=np.float64)

    if arr.ndim != 2 or arr.shape[0] < K or arr.shape[1] < I:
        return np.zeros((K, I), dtype=np.float64)

    arr = arr[:K, :I]
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return np.maximum(arr, 0.0)


def _poisson_sf(k, mu):
    if mu <= 0.0:
        return 0.0 if k >= 0 else 1.0
    if k < 0:
        return 1.0
    return float(poisson.sf(int(k), mu))


def _build_var_cost(inst, items, j, S, pref, rem):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    K = int(S.shape[0])
    n = len(items)

    var_cost = np.full((K, n), np.inf, dtype=np.float64)

    for idx, item in enumerate(items):
        item = int(item)
        var_cost[0, idx] = float(c[0, item, j])

        for k in range(1, K):
            stock = int(np.floor(S[k, item]))
            if stock <= 0:
                continue

            base = float(c[k, item, j])

            if rem > 0 and pref[k, item] > 0.0:
                mu = float(pref[k, item]) * float(rem)
                if mu > 0.0 and np.isfinite(mu):
                    p = _poisson_sf(stock - 1, mu)
                    if p > 0.0:
                        gap = max(0.0, float(c[0, item, j]) - base)
                        box_delta = max(0.0, float(b[0, j]) - float(b[k, j]))
                        base += p * (gap + box_delta)

            var_cost[k, idx] = base

    return var_cost


def _solve_assignment(inst, items, j, var_cost):
    K = int(var_cost.shape[0])
    n = len(items)

    if n == 0:
        return []

    b = np.asarray(inst.b, dtype=np.float64)
    fallback_cost = [float(var_cost[0, idx]) for idx in range(n)]

    real_facs = []
    for k in range(1, K):
        if any(np.isfinite(var_cost[k, idx]) for idx in range(n)):
            real_facs.append(k)

    box0 = float(b[0, j])
    box_real = {k: float(b[k, j]) for k in real_facs}

    best_cost = np.inf
    best_choices = [0] * n

    def eval_subset(M):
        feasible_no = True
        total_real_var = 0.0
        best_vals = []
        best_ks = []

        for idx in range(n):
            best = np.inf
            best_k = -1
            for k in M:
                v = float(var_cost[k, idx])
                if v < best:
                    best = v
                    best_k = k

            best_vals.append(best)
            best_ks.append(best_k)

            if np.isfinite(best):
                total_real_var += best
            else:
                feasible_no = False

        box_M = sum(box_real[k] for k in M)

        # Option A: do not open fallback.
        cost_no = total_real_var + box_M if feasible_no else np.inf

        # Option B: open fallback.
        total_with = 0.0
        used_fb = False
        choices_with = [0] * n

        for idx in range(n):
            br = best_vals[idx]
            fb = fallback_cost[idx]
            if np.isfinite(br) and br < fb:
                choices_with[idx] = best_ks[idx]
                total_with += br
            else:
                choices_with[idx] = 0
                total_with += fb
                used_fb = True

        cost_with = total_with + box_M + (box0 if used_fb else 0.0)

        if feasible_no and cost_no <= cost_with:
            return cost_no, best_ks[:]
        else:
            return cost_with, choices_with

    # Empty real facility subset.
    best_cost, best_choices = eval_subset(set())

    if len(real_facs) <= EXACT_MAX_REAL:
        limit = 1 << len(real_facs)
        for mask in range(1, limit):
            M = set()
            mm = mask
            while mm:
                lsb = mm & -mm
                idx_bit = lsb.bit_length() - 1
                M.add(real_facs[idx_bit])
                mm -= lsb

            cost, choices = eval_subset(M)
            if cost < best_cost - 1e-12:
                best_cost = cost
                best_choices = choices
    else:
        M = set()

        # Greedy opening.
        improved = True
        while improved:
            improved = False
            best_cand = None
            best_cand_cost = best_cost
            best_cand_choices = best_choices

            for k in real_facs:
                if k in M:
                    continue
                cand = M | {k}
                cost, choices = eval_subset(cand)
                if cost < best_cand_cost - 1e-12:
                    best_cand_cost = cost
                    best_cand = k
                    best_cand_choices = choices
                    improved = True

            if improved:
                M.add(best_cand)
                best_cost = best_cand_cost
                best_choices = best_cand_choices

        # Local search passes: remove, add, swap.
        for _ in range(5):
            changed = False

            for k in list(M):
                cand = M - {k}
                cost, choices = eval_subset(cand)
                if cost < best_cost - 1e-12:
                    M = cand
                    best_cost = cost
                    best_choices = choices
                    changed = True
                    break
            if changed:
                continue

            for k in real_facs:
                if k in M:
                    continue
                cand = M | {k}
                cost, choices = eval_subset(cand)
                if cost < best_cost - 1e-12:
                    M = cand
                    best_cost = cost
                    best_choices = choices
                    changed = True
                    break
            if changed:
                continue

            for k in list(M):
                for l in real_facs:
                    if l in M:
                        continue
                    cand = (M - {k}) | {l}
                    cost, choices = eval_subset(cand)
                    if cost < best_cost - 1e-12:
                        M = cand
                        best_cost = cost
                        best_choices = choices
                        changed = True
                        break
                if changed:
                    break

            if not changed:
                break

    return best_choices


def dispatch(q, j, S, rng, artifact, t, T):
    items = [int(x) for x in inst.order_types[q]]
    if not items:
        return {}

    S_arr = np.asarray(S)
    K = int(S_arr.shape[0])
    I = int(S_arr.shape[1])

    pref = _extract_pref(artifact, K, I)
    rem = max(0, int(T) - int(t))

    var_cost = _build_var_cost(inst, items, j, S_arr, pref, rem)
    choices = _solve_assignment(inst, items, j, var_cost)

    allocation = {}
    for idx, item in enumerate(items):
        k = int(choices[idx])
        if k > 0 and int(np.floor(S_arr[k, item])) <= 0:
            k = 0
        allocation[item] = k

    return allocation