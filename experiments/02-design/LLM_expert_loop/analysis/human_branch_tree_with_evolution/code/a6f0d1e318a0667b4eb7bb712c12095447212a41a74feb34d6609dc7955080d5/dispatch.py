# DISPATCH_STRATEGY: Use the presolved artifact's preferred_rate and penalty_cap directly.
# For each real facility/item, add a shortage penalty penalty_cap[k,i] * max(0, 1 - S[k,i] /
# (preferred_rate[k,i] * remaining_periods)). Then solve the order-level facility-location
# problem over a bounded candidate set: item-level variable+penalty costs plus each used
# facility's box fee b[k,j] once. No penalty cap is recomputed from raw costs.
import numpy as np

MAX_REAL_CAND = 12


def _extract_artifact(artifact):
    data = artifact_data(artifact, None)
    if not isinstance(data, dict):
        return None
    pr = data.get("preferred_rate")
    pc = data.get("penalty_cap")
    if pr is None or pc is None:
        return None
    try:
        pr = np.asarray(pr, dtype=np.float64)
        pc = np.asarray(pc, dtype=np.float64)
    except Exception:
        return None
    Sshape = np.asarray(inst.S).shape
    if pr.shape != Sshape or pc.shape != Sshape:
        return None
    if not (np.all(np.isfinite(pr)) and np.all(np.isfinite(pc))):
        return None
    return {"preferred_rate": pr, "penalty_cap": pc}


def _penalty(art, k, i, S, remaining_periods):
    if art is None or k == 0 or remaining_periods <= 0:
        return 0.0
    target = max(0.0, float(art["preferred_rate"][k, i])) * remaining_periods
    cap = max(0.0, float(art["penalty_cap"][k, i]))
    stock = float(S[k, i])
    if target <= 1e-12 or cap <= 0.0 or stock <= 0.0:
        return 0.0
    if stock >= target:
        return 0.0
    return cap * (1.0 - stock / target)


def _build_candidate_lists(items, j, S, art, remaining_periods):
    n_items = max(1, len(items))
    cand_lists = []

    for i in items:
        cand = []
        for k in range(1, inst.n_facilities):
            if float(S[k, i]) > 0.0:
                pen = _penalty(art, k, i, S, remaining_periods)
                variable_and_penalty = float(inst.c[k, i, j]) + pen
                cand.append((variable_and_penalty, k))

        # Keep real facilities with low amortized cost first; the true box fee
        # is charged only once in the final DP, not in these per-item costs.
        cand.sort(key=lambda x: (x[0] + float(inst.b[x[1], j]) / n_items, x[1]))

        cand.append((float(inst.c[0, i, j]), 0))
        cand_lists.append(cand)

    return cand_lists


def _select_candidates(cand_lists, max_real=MAX_REAL_CAND):
    all_real = set()
    for cand in cand_lists:
        for _, k in cand:
            if k != 0:
                all_real.add(k)

    if len(all_real) <= max_real:
        return set(all_real) | {0}

    n_items = max(1, len(cand_lists))
    per_item = max(1, max_real // n_items)

    freq = {}
    for cand in cand_lists:
        count = 0
        for _, k in cand:
            if k == 0:
                continue
            if count >= per_item:
                break
            freq[k] = freq.get(k, 0.0) + 1.0 / (count + 1.0)
            count += 1

    ranked = sorted(freq.keys(), key=lambda k: (-freq[k], k))
    if len(ranked) > max_real:
        ranked = ranked[:max_real]

    return set(ranked) | {0}


def _solve_order_dp(items, cand_lists, j, allowed_set):
    allowed = [0] + sorted(k for k in allowed_set if k != 0)
    idx = {k: i for i, k in enumerate(allowed)}
    N = len(allowed)
    INF = 1e100

    dp = np.full(1 << N, INF, dtype=np.float64)
    dp[0] = 0.0

    for cand in cand_lists:
        ndp = np.full(1 << N, INF, dtype=np.float64)
        for mask in range(1 << N):
            val = dp[mask]
            if val >= INF:
                continue
            for cost, k in cand:
                bit = idx.get(k)
                if bit is None:
                    continue
                nm = mask | (1 << bit)
                nv = val + cost
                if nv < ndp[nm]:
                    ndp[nm] = nv
        dp = ndp

    box = np.zeros(1 << N, dtype=np.float64)
    for mask in range(1 << N):
        s = 0.0
        m = mask
        while m:
            lsb = m & -m
            k_idx = lsb.bit_length() - 1
            k = allowed[k_idx]
            s += float(inst.b[k, j])
            m -= lsb
        box[mask] = s

    total = dp + box
    best_mask = int(np.argmin(total))

    allocation = {}
    for item, cand in zip(items, cand_lists):
        best_k = 0
        best_cost = INF
        for cost, k in cand:
            bit = idx.get(k)
            if bit is None:
                continue
            if (best_mask >> bit) & 1 and cost < best_cost:
                best_cost = cost
                best_k = k
        allocation[item] = int(best_k)

    return allocation


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    art = _extract_artifact(artifact)
    remaining_periods = max(0.0, float(T - t))

    cand_lists = _build_candidate_lists(items, j, S, art, remaining_periods)
    allowed_set = _select_candidates(cand_lists, MAX_REAL_CAND)

    filtered_cand_lists = []
    for item, cand in zip(items, cand_lists):
        filtered = [(cost, k) for cost, k in cand if k in allowed_set]
        if not filtered:
            filtered = [(float(inst.c[0, item, j]), 0)]
        filtered_cand_lists.append(filtered)

    return _solve_order_dp(items, filtered_cand_lists, j, allowed_set)