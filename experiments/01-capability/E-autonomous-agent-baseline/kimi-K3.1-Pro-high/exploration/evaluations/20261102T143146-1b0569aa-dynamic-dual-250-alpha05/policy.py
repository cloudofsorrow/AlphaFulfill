import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

Q = inst.n_order_types
K = inst.n_facilities
I = inst.n_items
J = inst.n_regions
u_indices = [(q, k, i, j) for q, items in enumerate(inst.order_types)
             for k in range(K) for i in items for j in range(J)]
y_indices = [(q, k, j) for q in range(Q) for k in range(K) for j in range(J)]
u_pos = {key: p for p, key in enumerate(u_indices)}
y_pos = {key: len(u_indices) + p for p, key in enumerate(y_indices)}
n_vars = len(u_indices) + len(y_indices)
objective = np.zeros(n_vars)
for p, (q, k, i, j) in enumerate(u_indices):
    objective[p] = inst.c[k, i, j]
for p, (q, k, j) in enumerate(y_indices):
    objective[len(u_indices) + p] = inst.b[k, j]

eq_rows = []
eq_cols = []
eq_data = []
eq_rates = []
eq_keys = [(q, i, j) for q, items in enumerate(inst.order_types)
           for i in items for j in range(J)]
for row, (q, i, j) in enumerate(eq_keys):
    eq_rates.append(inst.lam[q, j])
    for k in range(K):
        eq_rows.append(row)
        eq_cols.append(u_pos[q, k, i, j])
        eq_data.append(1.0)
eq_rates = np.asarray(eq_rates)

ub_rows = []
ub_cols = []
ub_data = []
ub_rhs = np.zeros(len(u_indices) + (K - 1) * I)
cap_keys = []
for k in range(1, K):
    for i in range(I):
        relevant = [(q, j) for q, items in enumerate(inst.order_types)
                    if i in items for j in range(J)]
        if not relevant:
            continue
        row = len(cap_keys)
        cap_keys.append((k, i))
        for q, j in relevant:
            ub_rows.append(row)
            ub_cols.append(u_pos[q, k, i, j])
            ub_data.append(1.0)
n_caps = len(cap_keys)
for p, (q, k, i, j) in enumerate(u_indices):
    row = n_caps + p
    ub_rows.extend((row, row))
    ub_cols.extend((u_pos[q, k, i, j], y_pos[q, k, j]))
    ub_data.extend((1.0, -1.0))

A_eq = coo_matrix((eq_data, (eq_rows, eq_cols)), shape=(len(eq_rates), n_vars)).tocsr()
A_ub = coo_matrix((ub_data, (ub_rows, ub_cols)), shape=(n_caps + len(u_indices), n_vars)).tocsr()
shadow = np.zeros((K, I))
next_solve = 0


def solve_shadow(S, periods):
    capacities = np.zeros(n_caps)
    for p, (k, i) in enumerate(cap_keys):
        capacities[p] = S[k, i]
    rhs = np.concatenate((capacities, np.zeros(len(u_indices))))
    result = linprog(objective, A_ub=A_ub, b_ub=rhs, A_eq=A_eq,
                     b_eq=periods * eq_rates, bounds=(0, None), method="highs")
    values = np.zeros((K, I))
    if result.success:
        for p, (k, i) in enumerate(cap_keys):
            values[k, i] = max(0.0, -result.ineqlin.marginals[p])
    return values


def dispatch(q, j, S, rng, artifact, t, T):
    global shadow, next_solve
    if t >= next_solve:
        shadow = solve_shadow(S, T - t)
        next_solve = t + 250
    items = inst.order_types[q]
    available = [k for k in range(1, inst.n_facilities)
                 if any(S[k, i] > 0 for i in items)]
    best_cost = float("inf")
    best = None
    for mask in range(1 << len(available)):
        cost = 0.0
        assignment = {}
        for bit, k in enumerate(available):
            if mask & (1 << bit):
                cost += inst.b[k, j]
        uses_fallback = False
        for i in items:
            k_best = 0
            c_best = inst.c[0, i, j]
            for bit, k in enumerate(available):
                if mask & (1 << bit) and S[k, i] > 0:
                    effective = inst.c[k, i, j] + 0.5 * shadow[k, i]
                    if effective < c_best:
                        k_best = k
                        c_best = effective
            assignment[int(i)] = k_best
            uses_fallback |= k_best == 0
            cost += c_best
        if uses_fallback:
            cost += inst.b[0, j]
        if cost < best_cost:
            best_cost = cost
            best = assignment
    return best
