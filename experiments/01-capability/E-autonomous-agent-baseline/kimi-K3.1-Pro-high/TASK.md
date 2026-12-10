# Online fulfillment policy task

Design and improve a Python policy that minimizes total fulfillment cost over
the supplied training instances. You may inspect the supplied environment,
write and run code, choose your own methods, and repeatedly evaluate candidates.
Keep a concise exploration log in `exploration/NOTES.md`: for each idea record
the motivation, changes, evaluation ID, observations, and next action. The
evaluation tool independently records the submitted code and results.

## Problem

There are items, customer regions, and facilities. Facility 0 is an unlimited,
expensive fallback; the remaining facilities have finite initial inventory.
Over `T` periods, at most one order arrives per period. An arriving order has
type `q` and destination region `j`. The type specifies a tuple of distinct items.
The probability of each arrival is `inst.lam[q, j]`, and `inst.lam0` is the
probability of no arrival. An allocation is irrevocable and real inventory is
decremented; there is no replenishment.

For each order, return a facility for every requested item. The cost is
`sum(inst.c[k, i, j] for each assigned item i)` plus `inst.b[k, j]` once per
facility used by that order. This fixed box cost is charged again for every
subsequent order. If a real facility lacks stock, the simulator routes the
excess to facility 0. The goal is to minimize total cost across the horizon.

## Policy interface

Submit one self-contained Python file defining:

```python
def dispatch(q, j, S, rng, artifact, t, T):
    return {item_index: facility_index, ...}
```

`q` is the order-type index, `j` the region, `S` a copy of current inventory
with shape `(facilities, items)`, `rng` a NumPy generator, `t` the zero-based
period, and `T` the total horizon. `artifact` is always `None` for this task.
The global `inst` is a per-instance copy of the complete static instance and
is available when the file is loaded, so module-level initialization can use
its data. The program is loaded afresh for each instance/seed. Do not mutate
`inst` or rely on hidden future arrivals. `inst.order_types[q]` lists the items;
`inst.S`, `inst.c`, `inst.b`, `inst.lam`, `inst.lam0`, `inst.T` and the
`inst.n_*` dimensions describe the instance. See the supplied source for
precise behavior. Return a dictionary with one valid facility index per item;
missing or invalid entries are routed to facility 0 by the evaluator.

The evaluator applies the same code checks as the existing free-policy search:
use computational libraries, but no file or network access, subprocesses,
dynamic evaluation, or unsafe imports inside the submitted policy. The policy
can use standard numerical libraries and COPT if available. Solver licensing is
environment-specific. `np`, `math` and several standard computational modules
are available in the initial namespace, though explicit imports are allowed.

## Evaluation and delivery

Run `python evaluate.py work/my_policy.py --label short-description`. A full
evaluation uses all 20 supplied instances and simulation seed 111. The score
is the arithmetic mean of their total costs; lower is better. Each candidate
has a 600-second wall-clock limit for the whole panel. Failures, snapshots,
individual instance metrics and configuration are recorded under
`exploration/evaluations/`. `--limit 1` is for interface debugging only.
Keep full-evaluation results separate from partial checks.

Use only the supplied training data for development. Select a final policy
using training evidence and place its complete code at `final/policy.py`.
In `final/REPORT.md`, state the chosen evaluation ID, training score, principal
ideas, known limitations, and dependencies. Never select a candidate using
held-out results. Record your reasoning and experiments in the exploration log.
