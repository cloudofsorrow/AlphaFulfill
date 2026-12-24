# DISPATCH_STRATEGY: For the current order, decode the presolve artifact into
# real-facility reservation penalties:
#   future = max(0, rate_horizon - t)
#   penalty[k,i] = shadow_cap * max(0, 1 - S[k,i]/(preferred_rate[k,i]*future))
# when preferred_rate[k,i] > 0 and S[k,i] < preferred_rate[k,i]*future.
# Then solve an order-level assignment minimizing item variable costs, adjusted
# by those penalties, plus each used facility's per-order box fee b[k,j] once.
# Small orders are solved exactly by facility-subset DP; larger orders use
# iterative improvement. If the artifact is None or corrupted, the entire
# artifact is ignored and the same order-level assignment uses zero penalties.

import numpy as np


def _validate_artifact(artifact, inst, T):
    """Return decoded artifact data, or None if artifact is missing/corrupted."""
    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return None

    required = {"preferred_rate", "shadow_cap", "rate_horizon"}
    if not required.issubset(data.keys()):
        return None

    K, I = inst.S.shape

    try:
        pref = np.array(data["preferred_rate"], dtype=np.float64)
    except Exception:
        return None

    if pref.shape != (K, I):
        return None
    if not np.all(np.isfinite(pref)):
        return None
    if np.any(pref[0, :] != 0.0):
        return None

    try:
        shadow_cap = float(data["shadow_cap"])
    except Exception:
        return None
    if not np.isfinite(shadow_cap) or shadow_cap <= 0.0:
        return None

    rh = data["rate_horizon"]
    if isinstance(rh, (bool, np.bool_)) or not isinstance(rh, (int, np.integer)):
        return None
    rh = int(rh)
    expected_rh = max(0, int(T) - 1)
    if rh != expected_rh:
        return None

    return {
        "preferred_rate": pref,
        "shadow_cap": shadow_cap,
        "rate_horizon": rh,
    }


def _compute_penalties(inst, pref, shadow_cap, rate_horizon, t, S, items):
    """Compute reservation penalties only for items in the current order."""
    K, I = S.shape
    penalties = np.zeros((K, I), dtype=np.float64)

    future = max(0, int(rate_horizon) - int(t))
    if future <= 0:
        return penalties

    for k in range(1, K):
        for i in items:
            rate = float(pref[k, i])
            if rate <= 1e-12:
                continue
            target = rate * future
            if target <= 1e-12:
                continue
            stock = float(S[k, i])
            if stock < target:
                penalties[k, i] = shadow_cap * (1.0 - stock / target)
                penalties[k, i] = min(max(penalties[k, i], 0.0), shadow_cap)

    return penalties


def _order_assignment(inst, items, j, S, penalties):
    """Return an order-level allocation dict for the current order."""
    K = inst.n_facilities
    m = len(items)

    if m == 0:
        return {}

    c = inst.c
    b = inst.b

    # Build variable-cost matrix for this order. Infeasible real assignments
    # have infinite cost; facility 0 is always available.
    cost = np.full((K, m), np.inf)
    for idx, item in enumerate(items):
        cost[0, idx] = float(c[0, item, j])
        for k in range(1, K):
            if S[k, item] > 0:
                cost[k, idx] = float(c[k, item, j]) + float(penalties[k, item])

    # Keep only facilities that can serve at least one item of this order.
    active_ks = [0]
    for k in range(1, K):
        if np.any(np.isfinite(cost[k])):
            active_ks.append(k)

    active_cost = cost[active_ks]
    active_box = np.array([float(b[k, j]) for k in active_ks], dtype=np.float64)

    def exact_assignment(cost_mat, box_vec, ks):
        n_fac = len(ks)
        n_states = 1 << m
        full = n_states - 1

        # f_list[r][mask] = cost of assigning exactly the items in mask to
        # facility ks[r], including box fee if mask is nonempty.
        f_list = []
        for r in range(n_fac):
            f = np.full(n_states, np.inf)
            f[0] = 0.0

            for mask in range(1, n_states):
                lb = mask & -mask
                idx = lb.bit_length() - 1
                prev = mask ^ lb
                if np.isfinite(f[prev]) and np.isfinite(cost_mat[r, idx]):
                    f[mask] = f[prev] + cost_mat[r, idx]

            box = box_vec[r]
            for mask in range(1, n_states):
                if np.isfinite(f[mask]):
                    f[mask] += box
            f_list.append(f)

        # Facility-location DP over item subsets.
        dp = np.full(n_states, np.inf)
        dp[0] = 0.0
        back = []

        for r in range(n_fac):
            new_dp = dp.copy()
            bk = [None] * n_states
            f = f_list[r]

            for mask in range(n_states):
                val = dp[mask]
                if not np.isfinite(val):
                    continue
                rem = full ^ mask
                sub = rem
                while sub:
                    if np.isfinite(f[sub]):
                        cand = val + f[sub]
                        nm = mask | sub
                        if cand < new_dp[nm] - 1e-9:
                            new_dp[nm] = cand
                            bk[nm] = (mask, sub)
                    sub = (sub - 1) & rem

            back.append(bk)
            dp = new_dp

        # Reconstruct assignment.
        assignment = {}
        state = full

        for r in range(n_fac - 1, -1, -1):
            rec = back[r][state]
            if rec is not None:
                prev_state, sub = rec
                tmp = sub
                while tmp:
                    lb = tmp & -tmp
                    idx = lb.bit_length() - 1
                    assignment[items[idx]] = ks[r]
                    tmp ^= lb
                state = prev_state

        # Safety: if reconstruction missed any item, route it to fallback.
        if state != 0:
            tmp = state
            while tmp:
                lb = tmp & -tmp
                idx = lb.bit_length() - 1
                if items[idx] not in assignment:
                    assignment[items[idx]] = 0
                tmp ^= lb

        return assignment

    def heuristic_assignment(cost_mat, box_vec, ks):
        n_fac = len(ks)

        candidates = []
        for idx in range(m):
            cand = []
            for r in range(n_fac):
                if np.isfinite(cost_mat[r, idx]):
                    cand.append((r, float(cost_mat[r, idx])))
            if not cand:
                cand = [(0, np.inf)]
            candidates.append(cand)

        assign = [min(candidates[idx], key=lambda x: x[1])[0] for idx in range(m)]

        def total(assign_vec):
            used = set(assign_vec)
            return (
                sum(cost_mat[r, idx] for idx, r in enumerate(assign_vec))
                + sum(box_vec[r] for r in used)
            )

        cur_total = total(assign)
        improved = True
        passes = 0
        max_passes = 10

        while improved and passes < max_passes:
            improved = False
            passes += 1

            for idx in range(m):
                old_r = assign[idx]
                best_r = old_r
                best_total = cur_total

                for r, _ in candidates[idx]:
                    if r == old_r:
                        continue
                    new_assign = assign.copy()
                    new_assign[idx] = r
                    new_total = total(new_assign)
                    if new_total < best_total - 1e-9:
                        best_total = new_total
                        best_r = r

                if best_r != old_r:
                    assign[idx] = best_r
                    cur_total = best_total
                    improved = True

        return {items[idx]: ks[assign[idx]] for idx in range(m)}

    # Use exact DP when it is reasonably cheap; otherwise local-search still
    # makes an order-level decision including per-order box fees.
    if m <= 10 and (3 ** m) * len(active_ks) <= 2_000_000:
        return exact_assignment(active_cost, active_box, active_ks)
    return heuristic_assignment(active_cost, active_box, active_ks)


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    valid = _validate_artifact(artifact, inst, T)

    if valid is None:
        penalties = np.zeros_like(inst.S, dtype=np.float64)
    else:
        penalties = _compute_penalties(
            inst,
            valid["preferred_rate"],
            valid["shadow_cap"],
            valid["rate_horizon"],
            t,
            S,
            items,
        )

    return _order_assignment(inst, items, j, S, penalties)