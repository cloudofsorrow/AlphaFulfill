# DISPATCH_STRATEGY:
# Use the fixed presolve artifact's preferred_rate and shadow_cap to compute
# a scarcity penalty for each real facility/item pair in the current order:
#   future = max(0, min(rate_horizon - t, T - t - 1))
#   penalty = shadow_cap * max(0, 1 - S[k,i] / (preferred_rate[k,i] * future))
# when future > 0 and preferred_rate > 0.  This treats the artifact rates as
# target remaining demand and makes scarce inventory more expensive to use now.
#
# Given those penalties, the dispatch chooses an order-level assignment by
# minimizing variable cost + per-order box fee + penalty.  The improvement in
# this version is the assignment optimizer: when the number of items is small
# enough, it solves the fixed-charge facility assignment problem exactly with
# subset DP, which fully captures box-fee sharing.  For larger orders it uses
# greedy multi-start, single-item local search, and facility merge/pair moves
# that can consolidate items onto the same facility to save a box fee.

import itertools

import numpy as np


def _load_artifact_maps(artifact, K, I):
    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return None

    pref = data.get("preferred_rate")
    cap = data.get("shadow_cap")
    rate_horizon = data.get("rate_horizon")
    item_ids = data.get("item_ids")
    facility_ids = data.get("facility_ids")

    if pref is None or cap is None or rate_horizon is None:
        return None

    try:
        pref = np.asarray(pref, dtype=np.float64)
        if pref.shape != (K, I):
            return None
        if not np.all(np.isfinite(pref)):
            return None

        cap = float(cap)
        if not np.isfinite(cap) or cap < 0.0:
            return None

        rate_horizon = int(rate_horizon)
        if rate_horizon <= 0:
            return None

        item_ids = np.asarray(item_ids)
        facility_ids = np.asarray(facility_ids)
        if item_ids.shape != (I,) or facility_ids.shape != (K,):
            return None

        row_for_k = np.full(K, -1, dtype=np.int64)
        for idx, fid in enumerate(facility_ids):
            fid = int(fid)
            if 0 <= fid < K:
                row_for_k[fid] = idx

        col_for_i = np.full(I, -1, dtype=np.int64)
        for idx, iid in enumerate(item_ids):
            iid = int(iid)
            if 0 <= iid < I:
                col_for_i[iid] = idx

        return pref, cap, rate_horizon, row_for_k, col_for_i
    except Exception:
        return None


def _compute_future(t, T, rate_horizon):
    if T <= 1:
        return 0
    future = min(int(rate_horizon) - int(t), int(T) - int(t) - 1)
    return max(0, future)


def _compute_penalty_matrix(order_items, S, pref, cap, future, row_for_k, col_for_i):
    K, I = S.shape
    m = len(order_items)
    pen = np.zeros((K, m), dtype=np.float64)

    if pref is None or future <= 0 or cap <= 0:
        return pen

    for pos, i in enumerate(order_items):
        if i < 0 or i >= len(col_for_i):
            continue
        col = int(col_for_i[i])
        if col < 0:
            continue

        for k in range(1, K):
            if S[k, i] <= 1e-12:
                continue

            row = int(row_for_k[k])
            if row < 0:
                continue

            rate = float(pref[row, col])
            if not np.isfinite(rate) or rate <= 1e-12:
                continue

            target = float(rate * future)
            if target <= 1e-12:
                continue

            shortage = 1.0 - float(S[k, i]) / target
            if shortage > 0.0:
                pen[k, pos] = float(cap * shortage)

    return pen


def _assignment_cost(order_items, assign, S, c, b, j, pen):
    used = set()
    total = 0.0

    for pos, i in enumerate(order_items):
        k = int(assign[pos])

        if k != 0 and S[k, i] <= 1e-12:
            k = 0

        total += float(c[k, i, j])
        if k != 0:
            total += float(pen[k, pos])
        used.add(k)

    for k in used:
        total += float(b[k, j])

    return total


def _choose_assignment(order_items, S, c, b, j, pen, rng=None):
    K = S.shape[0]
    m = len(order_items)
    if m == 0:
        return []

    valid = []
    total_comb = 1
    for pos, i in enumerate(order_items):
        cand = [0]
        for k in range(1, K):
            if S[k, i] > 1e-12:
                cand.append(k)
        valid.append(cand)
        total_comb *= len(cand)

    # Exact enumeration for very small feasible sets.
    if total_comb <= 20000:
        best_assign = None
        best_cost = float("inf")

        for combo in itertools.product(*valid):
            used = set()
            total = 0.0
            for pos, k in enumerate(combo):
                i = order_items[pos]
                total += float(c[k, i, j])
                if k != 0:
                    total += float(pen[k, pos])
                used.add(k)
            for k in used:
                total += float(b[k, j])

            if total < best_cost - 1e-12:
                best_cost = total
                best_assign = list(combo)

        if best_assign is None:
            best_assign = [0] * m
        return best_assign

    INF = 1e100

    # Facilities that can be used by at least one item in this order.
    allowed = [0]
    for k in range(1, K):
        if any(S[k, i] > 1e-12 for i in order_items):
            allowed.append(k)

    L = len(allowed)

    item_cost = np.full((L, m), INF, dtype=np.float64)
    for f, k in enumerate(allowed):
        for pos, i in enumerate(order_items):
            if k == 0:
                item_cost[f, pos] = float(c[0, i, j])
            elif S[k, i] > 1e-12:
                item_cost[f, pos] = float(c[k, i, j]) + float(pen[k, pos])

    box = np.array([float(b[k, j]) for k in allowed], dtype=np.float64)

    def dp_exact():
        full = (1 << m) - 1

        fac_costs = []
        for f in range(L):
            arr = np.full(full + 1, INF, dtype=np.float64)
            arr[0] = 0.0
            for sub in range(1, full + 1):
                lsb = sub & -sub
                pos = (lsb.bit_length() - 1)
                prev = sub ^ lsb
                base = arr[prev]
                a_val = item_cost[f, pos]
                if base < INF / 2 and a_val < INF / 2:
                    arr[sub] = base + a_val + (box[f] if prev == 0 else 0.0)
            fac_costs.append(arr)

        dp_prev = np.full(full + 1, INF, dtype=np.float64)
        dp_prev[0] = 0.0
        choices = []

        for f in range(L):
            dp_cur = dp_prev.copy()
            ch = np.zeros(full + 1, dtype=np.int64)
            fc = fac_costs[f]

            for mask in range(full + 1):
                val = dp_prev[mask]
                if val >= INF / 2:
                    continue

                rem = full ^ mask
                sub = rem
                while sub:
                    add = fc[sub]
                    if add < INF / 2:
                        new_mask = mask | sub
                        cand = val + add
                        if cand < dp_cur[new_mask] - 1e-12:
                            dp_cur[new_mask] = cand
                            ch[new_mask] = sub
                    sub = (sub - 1) & rem

            choices.append(ch)
            dp_prev = dp_cur

        if dp_prev[full] >= INF / 2:
            return [0] * m

        assign = [0] * m
        mask = full
        for f in range(L - 1, -1, -1):
            sub = int(choices[f][mask])
            prev_mask = mask ^ sub

            tmp = sub
            while tmp:
                lsb = tmp & -tmp
                pos = (lsb.bit_length() - 1)
                assign[pos] = int(allowed[f])
                tmp ^= lsb

            mask = prev_mask

        return assign

    # Exact fixed-charge DP when it is affordable.
    if m <= 11:
        ops = L * (3 ** m)
        if ops <= 500000:
            return dp_exact()

    top = []
    for pos, i in enumerate(order_items):
        lst = []
        for k in range(1, K):
            if S[k, i] > 1e-12:
                lst.append((float(c[k, i, j]) + float(pen[k, pos]), k))
        lst.sort(key=lambda x: x[0])
        top.append(lst)

    scores = []
    for pos, i in enumerate(order_items):
        fallback = float(c[0, i, j])
        best_real = fallback
        for k in range(1, K):
            if S[k, i] > 1e-12:
                adj = float(c[k, i, j]) + float(pen[k, pos])
                if adj < best_real:
                    best_real = adj
        scores.append((pos, fallback, best_real, fallback - best_real))

    perms = [
        list(range(m)),
        list(range(m - 1, -1, -1)),
        [p for p, _, _, _ in sorted(scores, key=lambda x: -x[3])],
        [p for p, _, _, _ in sorted(scores, key=lambda x: -x[1])],
        [p for p, _, _, _ in sorted(scores, key=lambda x: x[2])],
    ]
    if rng is not None:
        for _ in range(3):
            p = list(range(m))
            rng.shuffle(p)
            perms.append(p)

    def greedy_assign(perm):
        used = set()
        assign = [0] * m

        for pos in perm:
            i = order_items[pos]
            best_k = 0
            best_inc = float(c[0, i, j])
            if 0 not in used:
                best_inc += float(b[0, j])

            for k in range(1, K):
                if S[k, i] <= 1e-12:
                    continue
                inc = float(c[k, i, j]) + float(pen[k, pos])
                if k not in used:
                    inc += float(b[k, j])
                if inc < best_inc - 1e-12:
                    best_inc = inc
                    best_k = k

            assign[pos] = int(best_k)
            used.add(best_k)

        return assign

    def eval_assign(assign):
        return _assignment_cost(order_items, assign, S, c, b, j, pen)

    def local_improve(assign, best_cost=None):
        if best_cost is None:
            best_cost = eval_assign(assign)

        while True:
            improved = False
            used_set = set(assign)

            for pos, i in enumerate(order_items):
                old_k = int(assign[pos])
                cand_set = {0}

                for k in used_set:
                    if k != 0 and S[k, i] > 1e-12:
                        cand_set.add(int(k))
                for _, k in top[pos][:12]:
                    cand_set.add(int(k))
                cand_set.discard(old_k)

                for k in cand_set:
                    trial = list(assign)
                    trial[pos] = k
                    cost = eval_assign(trial)
                    if cost < best_cost - 1e-12:
                        assign = trial
                        best_cost = cost
                        improved = True
                        break

            if not improved:
                break

        return assign, best_cost

    def merge_moves(assign, best_cost):
        used_items = {}
        for pos, k in enumerate(assign):
            k = int(k)
            used_items.setdefault(k, []).append(pos)

        for src in list(used_items.keys()):
            items_src = used_items[src]
            if not items_src:
                continue

            targets = set(used_items.keys())
            for pos in items_src:
                for _, k in top[pos][:8]:
                    targets.add(int(k))
            targets.discard(src)

            for tgt in targets:
                if all(
                    tgt == 0 or S[tgt, order_items[pos]] > 1e-12
                    for pos in items_src
                ):
                    trial = list(assign)
                    for pos in items_src:
                        trial[pos] = tgt
                    cost = eval_assign(trial)
                    if cost < best_cost - 1e-12:
                        assign = trial
                        best_cost = cost

        return assign, best_cost

    def pair_moves(assign, best_cost):
        used_items = {}
        for pos, k in enumerate(assign):
            k = int(k)
            used_items.setdefault(k, []).append(pos)

        for src, items_src in used_items.items():
            if len(items_src) < 2:
                continue

            if len(items_src) <= 8:
                pairs = list(itertools.combinations(items_src, 2))
            else:
                pairs = list(itertools.islice(itertools.combinations(items_src, 2), 40))
                if rng is not None:
                    arr = list(items_src)
                    for _ in range(15):
                        rng.shuffle(arr)
                        pairs.append((arr[0], arr[1]))

            for pos1, pos2 in pairs:
                targets = set(used_items.keys())
                for pos in (pos1, pos2):
                    for _, k in top[pos][:8]:
                        targets.add(int(k))
                targets.discard(src)

                for tgt in targets:
                    if all(
                        tgt == 0 or S[tgt, order_items[pos]] > 1e-12
                        for pos in (pos1, pos2)
                    ):
                        trial = list(assign)
                        trial[pos1] = tgt
                        trial[pos2] = tgt
                        cost = eval_assign(trial)
                        if cost < best_cost - 1e-12:
                            assign = trial
                            best_cost = cost

        return assign, best_cost

    best_assign = None
    best_cost = float("inf")

    for perm in perms:
        assign = greedy_assign(perm)
        assign, cost = local_improve(assign)
        if cost < best_cost - 1e-12:
            best_assign = assign
            best_cost = cost

    for _ in range(3):
        best_assign, best_cost = merge_moves(best_assign, best_cost)
        best_assign, best_cost = pair_moves(best_assign, best_cost)
        best_assign, best_cost = local_improve(best_assign, best_cost)

    if best_assign is None:
        best_assign = [0] * m

    return best_assign


def dispatch(q, j, S, rng, artifact, t, T):
    K, I = S.shape
    order_items = list(inst.order_types[q])
    if not order_items:
        return {}

    loaded = _load_artifact_maps(artifact, K, I)

    if loaded is None:
        pref = None
        cap = 0.0
        future = 0
        row_for_k = np.full(K, -1, dtype=np.int64)
        col_for_i = np.full(I, -1, dtype=np.int64)
    else:
        pref, cap, rate_horizon, row_for_k, col_for_i = loaded
        future = _compute_future(t, T, rate_horizon)

    pen = _compute_penalty_matrix(
        order_items, S, pref, cap, future, row_for_k, col_for_i
    )

    assignment = _choose_assignment(
        order_items, S, inst.c, inst.b, j, pen, rng
    )

    return {int(item): int(k) for item, k in zip(order_items, assignment)}