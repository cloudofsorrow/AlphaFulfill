# DISPATCH_STRATEGY: Convert the presolve preferred_rate into a per-item facility
# scarcity penalty by comparing live stock S[k,i] with preferred_rate[k,i]*(T-t-1).
# Then make an order-level fixed-charge-style assignment: variable cost plus
# scarcity penalty plus per-used-facility box fee. Small candidate sets are
# enumerated exactly; otherwise greedy starts followed by local single/pair
# improvements.

def _get_preferred_rate(artifact, K, I):
    """Return preferred_rate as a numpy (K,I) float32 array, or zeros if malformed."""
    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return np.zeros((K, I), dtype=np.float32)

    rate = data.get("preferred_rate")
    if rate is None:
        return np.zeros((K, I), dtype=np.float32)

    try:
        rate = np.asarray(rate, dtype=np.float32)
    except (TypeError, ValueError):
        return np.zeros((K, I), dtype=np.float32)

    if rate.shape != (K, I):
        return np.zeros((K, I), dtype=np.float32)

    return np.nan_to_num(rate, nan=0.0, posinf=0.0, neginf=0.0)


def _scarcity_penalty(k, i, j, S, rate, remaining, inst):
    """Penalty for using one unit of (k,i) now, based on future expected need."""
    if k == 0 or S[k][i] <= 0:
        return 0.0
    if remaining <= 0:
        return 0.0

    future_mean = float(rate[k][i]) * remaining
    if future_mean <= 1e-12:
        return 0.0

    coverage = float(S[k][i]) / future_mean
    gap = float(inst.c[0][i][j] - inst.c[k][i][j])
    if gap <= 0.0:
        return 0.0

    # Smooth coverage-based scarcity penalty.
    if coverage >= 1.2:
        return 0.0
    elif coverage >= 0.8:
        return gap * (1.2 - coverage) / 0.4
    else:
        return gap


def _build_candidates(items, j, S, rate, remaining, inst):
    """Build a small list of plausible facilities per item and base costs."""
    K = inst.n_facilities
    cand_lists = []
    base_cost = {}

    max_real = 6
    max_box = 2
    max_total = 2

    for i in items:
        cand = [0]
        base_cost[(i, 0)] = float(inst.c[0][i][j])
        entries = []

        for k in range(1, K):
            if S[k][i] <= 0:
                continue

            pen = _scarcity_penalty(k, i, j, S, rate, remaining, inst)
            base = float(inst.c[k][i][j]) + pen
            base_cost[(i, k)] = base
            entries.append((base, float(inst.b[k][j]), k))

        if entries:
            by_base = sorted(entries, key=lambda x: x[0])
            for entry in by_base[:max_real]:
                cand.append(entry[2])

            by_box = sorted(entries, key=lambda x: x[1])
            for entry in by_box[:max_box]:
                if entry[2] not in cand:
                    cand.append(entry[2])

            by_total = sorted(entries, key=lambda x: x[0] + x[1])
            for entry in by_total[:max_total]:
                if entry[2] not in cand:
                    cand.append(entry[2])

        cand_lists.append(cand)

    return cand_lists, base_cost


def _assignment_score(assign, items, j, base_cost, inst):
    """Total order cost: variable + scarcity penalty + per-used-facility box fee."""
    used = set()
    total = 0.0
    for i in items:
        k = assign[i]
        total += base_cost[(i, k)]
        used.add(k)

    total += sum(float(inst.b[k][j]) for k in used)
    return total


def _local_improve(assign, cand_lists, items, j, base_cost, inst):
    """Single-item moves followed by a bounded pair-swap pass."""
    current = _assignment_score(assign, items, j, base_cost, inst)
    n = len(items)

    improved = True
    passes = 0
    while improved and passes < 8:
        improved = False
        passes += 1

        for idx, i in enumerate(items):
            old_k = assign[i]
            best_k = old_k
            best_sc = current

            for k in cand_lists[idx]:
                if k == old_k:
                    continue
                new_assign = assign.copy()
                new_assign[i] = k
                sc = _assignment_score(new_assign, items, j, base_cost, inst)
                if sc < best_sc - 1e-12:
                    best_sc = sc
                    best_k = k

            if best_k != old_k:
                assign[i] = best_k
                current = best_sc
                improved = True
                break

    if n <= 12:
        changed = True
        pair_passes = 0
        while changed and pair_passes < 2:
            changed = False
            pair_passes += 1

            for idx in range(n):
                i = items[idx]
                for hdx in range(idx + 1, n):
                    h = items[hdx]
                    old_i = assign[i]
                    old_h = assign[h]
                    best_i = old_i
                    best_h = old_h
                    best_pair_sc = current

                    for k_i in cand_lists[idx]:
                        for k_h in cand_lists[hdx]:
                            if k_i == old_i and k_h == old_h:
                                continue
                            new_assign = assign.copy()
                            new_assign[i] = k_i
                            new_assign[h] = k_h
                            sc = _assignment_score(new_assign, items, j, base_cost, inst)
                            if sc < best_pair_sc - 1e-12:
                                best_pair_sc = sc
                                best_i = k_i
                                best_h = k_h

                    if best_i != old_i or best_h != old_h:
                        assign[i] = best_i
                        assign[h] = best_h
                        current = best_pair_sc
                        changed = True
                        break

                if changed:
                    break

    return assign, current


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    K = inst.n_facilities
    I = S.shape[1]

    rate = _get_preferred_rate(artifact, K, I)
    remaining = max(0, T - t - 1)

    cand_lists, base_cost = _build_candidates(items, j, S, rate, remaining, inst)

    # For small candidate spaces, enumerate all order-level assignments.
    product = 1
    for cand in cand_lists:
        product *= len(cand)
        if product > 25000:
            break

    if product <= 25000:
        best_assign = None
        best_score = float("inf")

        for combo in itertools.product(*cand_lists):
            assign = {items[idx]: int(combo[idx]) for idx in range(len(items))}
            sc = _assignment_score(assign, items, j, base_cost, inst)
            if sc < best_score - 1e-12:
                best_score = sc
                best_assign = assign

        return best_assign

    # Large candidate spaces: diverse initial assignments plus local search.
    initial_assigns = []

    # Independent min-base assignment.
    ind = {}
    for idx, i in enumerate(items):
        ind[i] = min(cand_lists[idx], key=lambda k: base_cost[(i, k)])
    initial_assigns.append(ind)

    # Greedy sequential fixed-charge assignment.
    greedy = {}
    used = set()
    for idx, i in enumerate(items):
        best_k = cand_lists[idx][0]
        best_sc = float("inf")
        for k in cand_lists[idx]:
            sc = base_cost[(i, k)] + (0.0 if k in used else float(inst.b[k][j]))
            if sc < best_sc - 1e-12:
                best_sc = sc
                best_k = k
        greedy[i] = best_k
        used.add(best_k)
    initial_assigns.append(greedy)

    # All fallback.
    initial_assigns.append({i: 0 for i in items})

    # Cheap single-facility assignments.
    union = set()
    for cand in cand_lists:
        union.update(cand)

    single_scores = []
    for k in union:
        if k == 0:
            continue
        if all((i, k) in base_cost for i in items):
            sc = sum(base_cost[(i, k)] for i in items) + float(inst.b[k][j])
            single_scores.append((sc, k))

    single_scores.sort()
    for _, k in single_scores[:2]:
        initial_assigns.append({i: k for i in items})

    best_assign = None
    best_score = float("inf")
    seen = set()

    for init in initial_assigns:
        assign = dict(init)
        assign, sc = _local_improve(assign, cand_lists, items, j, base_cost, inst)

        key = tuple(assign[i] for i in items)
        if key in seen:
            continue
        seen.add(key)

        if sc < best_score - 1e-12:
            best_score = sc
            best_assign = assign

    if best_assign is None:
        best_assign = {i: 0 for i in items}

    return {i: int(k) for i, k in best_assign.items()}