def dispatch(q, j, S, rng, artifact, t, T):
    items = inst.order_types[q]
    available = []
    for k in range(1, inst.n_facilities):
        if any(S[k, i] > 0 for i in items):
            available.append(k)
    best_cost = float("inf")
    best = None
    for mask in range(1 << len(available)):
        assignment = {}
        cost = 0.0
        for bit, k in enumerate(available):
            if mask & (1 << bit):
                cost += inst.b[k, j]
        uses_fallback = False
        for i in items:
            k_best = 0
            c_best = inst.c[0, i, j]
            for bit, k in enumerate(available):
                if mask & (1 << bit) and S[k, i] > 0 and inst.c[k, i, j] < c_best:
                    k_best = k
                    c_best = inst.c[k, i, j]
            assignment[int(i)] = k_best
            uses_fallback |= k_best == 0
            cost += c_best
        if uses_fallback:
            cost += inst.b[0, j]
        if cost < best_cost:
            best_cost = cost
            best = assignment
    return best
