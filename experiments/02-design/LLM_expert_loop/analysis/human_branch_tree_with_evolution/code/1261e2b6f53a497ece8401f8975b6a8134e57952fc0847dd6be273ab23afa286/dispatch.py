# DISPATCH_STRATEGY: The artifact provides time-indexed critical-stock targets and penalty caps.
# For the current remaining horizon, dispatch linearly interpolates target stock levels over
# anchor_rems and decodes, for each real facility-item, a scarcity penalty:
#     penalty = penalty_cap * max(0, 1 - S/target)
# with target <= eps handled as full penalty only when S <= eps.
# This penalty is added to item-facility variable costs. Whole-order candidate assignments are
# generated greedily, as all-same-facility allocations, and as fallback allocations, then improved
# by local item and group moves. Candidates are scored with actual variable costs plus actual box
# fees only for facilities actually used, plus the scarcity penalties. The final allocation
# minimizes adjusted score with actual cost as tie-breaker.
import numpy as np


def _get_scarcity_penalty(artifact, S, rem, K, I):
    R = K - 1
    if R <= 0:
        return np.zeros((0, I), dtype=float)

    try:
        data = artifact_data(artifact, default=None)
        if not isinstance(data, dict):
            raise ValueError("bad artifact data")

        targets = np.asarray(data.get("scarcity_targets"), dtype=float)
        cap = np.asarray(data.get("penalty_cap"), dtype=float)
        anchors = np.asarray(data.get("anchor_rems"), dtype=float).reshape(-1)

        if anchors.size == 0 or targets.ndim != 3 or cap.ndim != 2:
            raise ValueError("bad artifact shapes")
        if targets.shape[0] != anchors.size or targets.shape[1] != R or targets.shape[2] != I:
            raise ValueError("bad target shape")
        if cap.shape != (R, I):
            raise ValueError("bad cap shape")

        targets = np.nan_to_num(targets, nan=0.0, posinf=0.0, neginf=0.0)
        cap = np.nan_to_num(cap, nan=0.0, posinf=0.0, neginf=0.0)
        anchors = np.nan_to_num(anchors, nan=0.0, posinf=0.0, neginf=0.0)

        order = np.argsort(anchors)[::-1]
        anchors = anchors[order]
        targets = targets[order]

        rem = float(rem)
        if rem >= anchors[0]:
            target = targets[0].copy()
        elif rem <= anchors[-1]:
            target = targets[-1].copy()
        else:
            hi = int(np.searchsorted(-anchors, -rem, side='right') - 1)
            lo = hi + 1
            a_hi = anchors[hi]
            a_lo = anchors[lo]
            alpha = (a_hi - rem) / max(a_hi - a_lo, 1e-12)
            target = (1.0 - alpha) * targets[hi] + alpha * targets[lo]
    except Exception:
        return np.zeros((R, I), dtype=float)

    target = np.maximum(target.reshape(R, I), 0.0)
    S_real = np.asarray(S)[1:, :].astype(float)

    pen = np.zeros((R, I), dtype=float)
    eps = 1e-6
    small = target <= eps
    pen[small] = np.where(S_real[small] <= eps, cap[small], 0.0)

    big = ~small
    pen[big] = cap[big] * np.clip(1.0 - S_real[big] / target[big], 0.0, None)

    return np.nan_to_num(pen, nan=0.0, posinf=0.0, neginf=0.0)


def _score_assignment(assign, items, j, S, pen, inst):
    """Adjusted whole-order score: actual variable/box cost plus scarcity penalty.

    Box fees are charged only for facilities actually used by assign.
    """
    used = set()
    total = 0.0

    for i0 in items:
        i = int(i0)
        k = int(assign.get(i, 0))

        if k != 0 and int(S[k, i]) <= 0:
            k = 0

        if k != 0:
            total += float(inst.c[k, i, j]) + float(pen[k - 1, i])
        else:
            total += float(inst.c[0, i, j])

        used.add(k)

    for k in used:
        total += float(inst.b[k, j])

    return total


def _greedy_assign(order_items, j, S, pen, inst):
    K = np.asarray(S).shape[0]
    assign = {}
    used = set()

    for i0 in order_items:
        i = int(i0)
        best_k = 0
        best_inc = float('inf')

        for k in range(K):
            if k > 0 and int(S[k, i]) <= 0:
                continue

            inc = float(inst.c[k, i, j])
            if k > 0:
                inc += float(pen[k - 1, i])
            if k not in used:
                inc += float(inst.b[k, j])

            if inc < best_inc - 1e-12:
                best_inc = inc
                best_k = k

        assign[i] = best_k
        used.add(best_k)

    return assign


def _improve_assignment(assign, items, j, S, pen, inst, rng):
    K = np.asarray(S).shape[0]
    current = _score_assignment(assign, items, j, S, pen, inst)

    for _ in range(12):
        improved = False

        # Single-item moves.
        for i0 in items:
            i = int(i0)
            old = int(assign[i])

            for k in range(K):
                if k == old:
                    continue
                if k > 0 and int(S[k, i]) <= 0:
                    continue

                new_assign = assign.copy()
                new_assign[i] = k
                score = _score_assignment(new_assign, items, j, S, pen, inst)

                if score < current - 1e-12:
                    assign = new_assign
                    current = score
                    improved = True
                    break

            if improved:
                break

        if improved:
            continue

        # Group moves: move all items currently using one facility to another.
        used_facs = list(set(int(x) for x in assign.values()))
        for old_k in used_facs:
            group = [int(i0) for i0 in items if int(assign[i0]) == old_k]
            if not group:
                continue

            for new_k in range(K):
                if new_k == old_k:
                    continue
                if new_k > 0 and any(int(S[new_k, i]) <= 0 for i in group):
                    continue

                new_assign = assign.copy()
                for i in group:
                    new_assign[i] = new_k

                score = _score_assignment(new_assign, items, j, S, pen, inst)

                if score < current - 1e-12:
                    assign = new_assign
                    current = score
                    improved = True
                    break

            if improved:
                break

        if not improved:
            break

    return assign


def _candidate_assignments(items, j, S, pen, inst, rng):
    K = np.asarray(S).shape[0]
    candidates = []

    candidates.append(_greedy_assign(items, j, S, pen, inst))
    candidates.append(_greedy_assign(list(reversed(items)), j, S, pen, inst))

    min_costs = []
    for i0 in items:
        i = int(i0)
        vals = []
        for k in range(K):
            if k > 0 and int(S[k, i]) > 0:
                vals.append(float(inst.c[k, i, j]) + float(pen[k - 1, i]))
        min_costs.append((min(vals) if vals else float('inf'), i))

    scarce_order = [
        i for _, i in sorted(
            min_costs,
            key=lambda x: x[0] if np.isfinite(x[0]) else 1e18,
            reverse=True,
        )
    ]
    candidates.append(_greedy_assign(scarce_order, j, S, pen, inst))

    for k in range(K):
        if k > 0:
            if all(int(S[k, int(i0)]) > 0 for i0 in items):
                candidates.append({int(i0): k for i0 in items})
        else:
            candidates.append({int(i0): 0 for i0 in items})

    return candidates


def dispatch(q, j, S, rng, artifact, t, T):
    items = [int(i) for i in inst.order_types[q]]
    if not items:
        return {}

    S_arr = np.asarray(S)
    K, I = S_arr.shape

    rem = max(0.0, float(T) - float(t))
    pen = _get_scarcity_penalty(artifact, S_arr, rem, K, I)

    candidates = _candidate_assignments(items, j, S_arr, pen, inst, rng)

    best = None
    best_score = float('inf')
    best_actual = float('inf')
    zero_pen = np.zeros_like(pen)

    for cand in candidates:
        improved = _improve_assignment(cand, items, j, S_arr, pen, inst, rng)
        score = _score_assignment(improved, items, j, S_arr, pen, inst)
        actual = _score_assignment(improved, items, j, S_arr, zero_pen, inst)

        if (score < best_score - 1e-9) or (
            abs(score - best_score) <= 1e-9 and actual < best_actual - 1e-9
        ):
            best = improved
            best_score = score
            best_actual = actual

    if best is None:
        best = {i: 0 for i in items}

    return {int(i): int(best.get(int(i), 0)) for i in items}