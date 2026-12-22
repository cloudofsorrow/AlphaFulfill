# DISPATCH_STRATEGY: Convert the artifact's expected Bernoulli usage rates into
# a per-unit future-shortage penalty using its own shadow_cap and rate_horizon
# convention (future=max(1,rate_horizon-t), normal CDF). Add this penalty to
# current variable costs to get effective per-item costs. Select a small set of
# real facilities by exact dynamic programming over {0,k} single-facility
# costs, then run one DP over the top real facilities plus facility 0. The DP
# minimizes effective item costs plus per-order box fees for all used facilities
# without mutating S.

import math
import numpy as np


def _phi(x):
    """Standard normal CDF."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _sanitize_artifact(artifact, K, I, T):
    """Return safe expected_rate, shadow_cap, rate_horizon from artifact."""
    try:
        data = artifact_data(artifact, None)
    except Exception:
        data = None

    rate_horizon = max(1, int(T) - 1)
    er = np.zeros((K, I), dtype=np.float64)
    shadow = 0.0

    if isinstance(data, dict):
        raw_rate = data.get("expected_rate", None)
        if raw_rate is not None:
            try:
                arr = np.asarray(raw_rate, dtype=np.float64)
                if arr.shape == (K, I):
                    er = arr.copy()
            except Exception:
                er = np.zeros((K, I), dtype=np.float64)

        rh_raw = data.get("rate_horizon", None)
        if rh_raw is not None:
            try:
                rh = int(rh_raw)
                rate_horizon = max(1, min(rh, max(1, int(T))))
            except Exception:
                rate_horizon = max(1, int(T) - 1)

        try:
            shadow = float(data.get("shadow_cap", 0.0))
        except Exception:
            shadow = 0.0

    er = np.nan_to_num(er, nan=0.0, posinf=0.0, neginf=0.0)
    er = np.clip(er, 0.0, 1.0)
    er[0, :] = 0.0

    if not np.isfinite(shadow) or shadow < 0.0:
        shadow = 0.0

    return er, shadow, rate_horizon


def _effective_costs(items, S, c, er, shadow, future, K, j):
    """Return per-item effective cost rows adding shortage penalty to real facilities."""
    eff = []
    INF = 1e100

    for i in items:
        row = [INF] * K
        row[0] = float(c[0, i, j])

        for k in range(1, K):
            if S[k, i] > 0:
                p = float(er[k, i])
                mu = p * future
                sigma = math.sqrt(max(p * (1.0 - p), 1e-12) * future)
                z = (mu - float(S[k, i]) + 0.5) / sigma
                penalty = float(shadow) * _phi(z)
                row[k] = float(c[k, i, j]) + penalty

        eff.append(row)

    return eff


def _dp_assign(F, items, S, eff, box):
    """Exact DP over allowed facilities F; returns (cost, assignment)."""
    n = len(F)
    INF = 1e100
    dp = [INF] * (1 << n)
    dp[0] = 0.0

    choices = []
    parents = []

    for idx_item, item in enumerate(items):
        ndp = [INF] * (1 << n)
        choice = [-1] * (1 << n)
        parent = [-1] * (1 << n)

        for mask in range(1 << n):
            val = dp[mask]
            if val >= INF * 0.5:
                continue

            for l, k in enumerate(F):
                if k != 0 and S[k, item] <= 0:
                    continue

                nm = mask | (1 << l)
                nv = val + eff[idx_item][k]

                if nv < ndp[nm]:
                    ndp[nm] = nv
                    choice[nm] = l
                    parent[nm] = mask

        dp = ndp
        choices.append(choice)
        parents.append(parent)

    best_mask = 0
    best_cost = INF

    for mask, val in enumerate(dp):
        if val >= INF * 0.5:
            continue

        total = val
        for l, k in enumerate(F):
            if mask & (1 << l):
                total += box[k]

        if total < best_cost:
            best_cost = total
            best_mask = mask

    assignment = {}
    mask = best_mask

    for idx in range(len(items) - 1, -1, -1):
        l = choices[idx][mask]
        if l < 0:
            l = 0
        assignment[items[idx]] = F[l]
        mask = parents[idx][mask]

    return best_cost, assignment


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    K, I = S.shape

    er, shadow, rate_horizon = _sanitize_artifact(artifact, K, I, T)
    future = max(1, int(rate_horizon) - int(t))

    eff = _effective_costs(items, S, inst.c, er, shadow, future, K, j)
    box = [float(inst.b[k, j]) for k in range(K)]

    cands = []
    for k in range(1, K):
        if any(S[k, i] > 0 for i in items):
            cands.append(k)

    if not cands:
        return {i: 0 for i in items}

    def _single_cost(k):
        return _dp_assign([0, k], items, S, eff, box)[0]

    cands.sort(key=_single_cost)
    top_real = cands[:8]

    _, assignment = _dp_assign([0] + list(top_real), items, S, eff, box)
    return assignment