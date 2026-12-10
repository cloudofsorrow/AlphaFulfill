def score(k, i, q, j, S, inst):
    """Myopic baseline: prefer the cheapest facility that still has stock."""
    if k == 0:
        return -inst.c[k, i, j] - 100.0
    if S[k, i] <= 0:
        return -1e9
    return -inst.c[k, i, j]
