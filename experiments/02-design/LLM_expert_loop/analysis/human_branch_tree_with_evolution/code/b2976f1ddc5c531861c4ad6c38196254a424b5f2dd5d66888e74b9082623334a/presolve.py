# PRESOLVE_PURPOSE: Provide an opportunity-adjusted priority score for every
# item-facility-region triple. The score is the immediate variable-cost saving
# of using a real facility relative to fallback minus the expected future
# inventory value destroyed by consuming one unit. The future-value calculation
# uses a box-fee-aware per-unit saving measure instead of raw variable-cost
# savings only.
# ARTIFACT_DATA_SCHEMA: data is a dict with one key 'priority': np.ndarray of
# dtype float32 and shape (I, K, J). I=number of items, K=inst.n_facilities
# (index 0 is the unlimited fallback, entries fixed to 0.0), J=number of
# regions. priority[i,k,j] is larger when assigning item i from facility k to
# region j is more attractive after accounting for scarcity. Real facilities
# with no initial stock are set to -1e9. Box fees are NOT included in the
# priority score itself; dispatch handles current-order box fees separately.

class Edge:
    __slots__ = ('to', 'rev', 'cap', 'cost')

    def __init__(self, to, rev, cap, cost):
        self.to = to
        self.rev = rev
        self.cap = cap
        self.cost = cost


def add_edge(adj, u, v, cap, cost):
    adj[u].append(Edge(v, len(adj[v]), cap, cost))
    adj[v].append(Edge(u, len(adj[u]) - 1, 0.0, -cost))


def min_cost_flow(adj, s, t, maxf):
    n = len(adj)
    EPS = 1e-12
    INF = 1e100

    if maxf <= EPS:
        return 0.0

    pi = [0.0] * n
    dist = [INF] * n
    dist[s] = 0.0
    q = [s]
    inq = [False] * n
    inq[s] = True
    head = 0

    while head < len(q):
        u = q[head]
        head += 1
        inq[u] = False
        du = dist[u]
        for e in adj[u]:
            if e.cap > EPS:
                nd = du + e.cost
                if nd < dist[e.to] - EPS:
                    dist[e.to] = nd
                    if not inq[e.to]:
                        q.append(e.to)
                        inq[e.to] = True

    for v in range(n):
        if dist[v] < INF / 2:
            pi[v] = dist[v]

    flow = 0.0
    cost = 0.0

    while flow < maxf - EPS:
        dist = [INF] * n
        prev_v = [-1] * n
        prev_e = [-1] * n
        dist[s] = 0.0
        heap = [(0.0, s)]

        while heap:
            d, u = heapq.heappop(heap)
            if d > dist[u] + EPS:
                continue
            for ei, e in enumerate(adj[u]):
                if e.cap > EPS:
                    rc = e.cost + pi[u] - pi[e.to]
                    if rc < 0.0 and rc > -EPS:
                        rc = 0.0
                    nd = d + rc
                    if nd < dist[e.to] - EPS:
                        dist[e.to] = nd
                        prev_v[e.to] = u
                        prev_e[e.to] = ei
                        heapq.heappush(heap, (nd, e.to))

        if prev_v[t] == -1:
            break

        add = maxf - flow
        v = t
        while v != s:
            u = prev_v[v]
            e = adj[u][prev_e[v]]
            if e.cap < add:
                add = e.cap
            v = u

        v = t
        while v != s:
            u = prev_v[v]
            e = adj[u][prev_e[v]]
            e.cap -= add
            adj[e.to][e.rev].cap += add
            cost += add * e.cost
            v = u

        flow += add
        for v in range(n):
            if dist[v] < INF / 2:
                pi[v] += dist[v]

    return cost


def solve_value(S_vec, D_vec, a_mat):
    K = len(S_vec)
    J = len(D_vec)
    EPS = 1e-12

    total_s = float(np.sum(S_vec))
    if total_s <= EPS:
        return 0.0

    source = 0
    sink = 1 + K + J
    n = sink + 1
    adj = [[] for _ in range(n)]

    INF_CAP = max(1.0, total_s)

    # Direct source->sink path corresponds to leaving inventory unused.
    add_edge(adj, source, sink, total_s, 0.0)

    for k in range(K):
        if S_vec[k] > EPS:
            add_edge(adj, source, 1 + k, float(S_vec[k]), 0.0)

    for j in range(J):
        if D_vec[j] > EPS:
            add_edge(adj, 1 + K + j, sink, float(D_vec[j]), 0.0)

    has_value = False
    for k in range(K):
        if S_vec[k] <= EPS:
            continue
        for j in range(J):
            if D_vec[j] > EPS and a_mat[k, j] > EPS:
                # min-cost flow minimizes cost; saving a becomes cost -a.
                add_edge(adj, 1 + k, 1 + K + j, INF_CAP, -float(a_mat[k, j]))
                has_value = True

    if not has_value:
        return 0.0

    flow_cost = min_cost_flow(adj, source, sink, total_s)
    return -flow_cost


def presolve(inst):
    I = inst.S.shape[1]
    K = inst.n_facilities
    J = inst.lam.shape[1]
    Q = len(inst.order_types)

    # Per-period probability that item i is demanded in region j.
    lam_item = np.zeros((I, J), dtype=float)
    for q in range(Q):
        items = inst.order_types[q]
        if not items:
            continue
        for j in range(J):
            p = inst.lam[q, j]
            if p > 0.0:
                for i in items:
                    lam_item[i, j] += p

    # Box-fee-aware future saving per item-facility-region.
    # For an order type of size n assigned entirely to facility k, the total
    # saving against all-fallback is sum_i(c0-c_k) - (b_k - b_0).
    # Allocating it equally among items gives the effective per-unit value:
    # (c0-c_k) - (b_k - b_0) / n.
    a_eff = np.zeros((I, K, J), dtype=float)
    for q in range(Q):
        items = inst.order_types[q]
        n = len(items)
        if n <= 0:
            continue
        for j in range(J):
            p = inst.lam[q, j]
            if p <= 0.0:
                continue
            b0 = float(inst.b[0, j])
            for i in items:
                denom = lam_item[i, j]
                if denom <= 1e-12:
                    continue
                w = p / denom
                for k in range(1, K):
                    a = float(inst.c[0, i, j] - inst.c[k, i, j])
                    box_adj = (float(inst.b[k, j]) - b0) / float(n)
                    a_eff[i, k, j] += w * (a - box_adj)

    priority = np.zeros((I, K, J), dtype=np.float32)
    LARGE_NEG = float(-1e9)

    future_mult = float(max(0, inst.T - 1))

    for i in range(I):
        real_K = K - 1
        S_real = np.array(inst.S[1:, i], dtype=float)

        if np.sum(S_real) <= 1e-12:
            priority[i, 1:, :] = LARGE_NEG
            continue

        a_future = a_eff[i, 1:, :].copy()
        a_actual = np.zeros((real_K, J), dtype=float)
        for rk in range(real_K):
            k = rk + 1
            for j in range(J):
                a_actual[rk, j] = float(inst.c[0, i, j] - inst.c[k, i, j])

        D_future = future_mult * lam_item[i]

        if np.sum(D_future) <= 1e-12:
            for rk in range(real_K):
                priority[i, rk + 1, :] = a_actual[rk, :]
            continue

        V_base = solve_value(S_real, D_future, a_future)

        if V_base <= 1e-12:
            for rk in range(real_K):
                priority[i, rk + 1, :] = a_actual[rk, :]
            continue

        for rk in range(real_K):
            k = rk + 1
            if S_real[rk] < 1.0 - 1e-12:
                priority[i, k, :] = LARGE_NEG
                continue

            S2 = S_real.copy()
            S2[rk] -= 1.0
            V_k = solve_value(S2, D_future, a_future)
            opp = V_base - V_k
            if opp < 0.0:
                if opp > -1e-9:
                    opp = 0.0
                else:
                    opp = 0.0

            priority[i, k, :] = a_actual[rk, :] - opp

    return Artifact(
        id="box_aware_item_facility_region_scarcity_priority",
        description=(
            "Opportunity-adjusted variable-cost priority scores for item-facility-region "
            "assignment. Future inventory value is computed from box-fee-aware per-unit "
            "savings, so opportunities account for the fixed box fee and fallback box "
            "fee through an all-items-to-one-facility allocation."
        ),
        form=(
            "Artifact.data is a dict with key 'priority': np.ndarray dtype float32 and shape "
            "(I, K, J). I=items, K=inst.n_facilities (index 0 is fallback with score 0.0), "
            "J=regions. priority[i,k,j] is larger for more attractive variable-cost assignments "
            "after scarcity; real facilities with no initial stock are -1e9."
        ),
        data={"priority": priority}
    )