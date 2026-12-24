# Online fulfillment policy task

Design and improve a Python policy that minimizes total fulfillment cost over
the supplied training instances. You may inspect the supplied environment,
write and run code, choose your own methods, and repeatedly evaluate candidates.
Keep a concise exploration log in `exploration/NOTES.md`: for each idea record
the motivation, changes, evaluation ID, observations, and next action. The
evaluation tool independently records the submitted code and results.

## Local execution

Use the following Python command prefix for every evaluation, submission and
Python check. Shell settings may reset between calls.

`TMPDIR=/tmp TEMP=/tmp TMP=/tmp /DATA/disk0/xutianyi/conda_envs/fulfill/bin/python`

If previous evaluation records exist, continue the recorded batch count.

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

## Deployment setting

This policy will be deployed in a real-time order fulfillment system. Customer
orders arrive continuously throughout the day, and each incoming order requires
an immediate allocation decision before downstream fulfillment can proceed.

The system must support high order volumes, including peak demand periods.
Online decision latency directly affects operational throughput and service
responsiveness. Computational resources are shared across concurrent requests.

## Policy interface

Submit one self-contained Python file defining:

```python
def dispatch(q, j, S, rng, artifact, t, T):
    return {item_index: facility_index, ...}
```

`q` is the order-type index, `j` the region, `S` a copy of current inventory
with shape `(facilities, items)`, `rng` a NumPy generator, `t` the zero-based
period, and `T` the total horizon. `artifact` is always `None` for this task.
The global `inst` holds the static instance. Each instance/seed loads a fresh
policy file. Do not mutate
`inst` or rely on hidden future arrivals. `inst.order_types[q]` lists the items;
`inst.S`, `inst.c`, `inst.b`, `inst.lam`, `inst.lam0`, `inst.T` and the
`inst.n_*` dimensions describe the instance. See the supplied source for
precise behavior. Return a dictionary with one valid facility index per item;
missing or invalid entries are routed to facility 0 by the evaluator.

Use computational libraries only in submitted policies. Do not access files
or networks, run subprocesses, use dynamic evaluation or make unsafe imports.
See environment/validation.py for the code checks.

## Evaluation and delivery

Run `TMPDIR=/tmp TEMP=/tmp TMP=/tmp /DATA/disk0/xutianyi/conda_envs/fulfill/bin/python evaluate.py work/my_policy.py --label short-description`. A full
evaluation uses all 20 supplied instances and simulation seed 111. The score
is the arithmetic mean of their total costs; lower is better. Each candidate
has a 600-second wall-clock limit for the whole panel. Failures, snapshots,
individual instance metrics and configuration are recorded under
`exploration/evaluations/`. `--limit 1` is for interface debugging only.
Keep full-evaluation results separate from partial checks.

### Evolution budget and stopping

Each submission batch to `evaluate.py` counts as one generation. You may submit
any number of candidate files in a batch and run one evaluation per file.
Finalize all candidate code before launching the batch and record its generation
number and candidate files in `exploration/NOTES.md`. Use the same generation
prefix in each evaluation label (for example, `g01-my-policy`). Wait for the
whole batch to finish before submitting the next one. Any candidate added after
the batch starts belongs to a new generation. Record each batch's evaluation IDs
and its best full-panel score, if available, when it finishes.

The first baseline batch counts. A batch also counts if it contains only
debug evaluations or if every evaluation fails or times out. A later retry is
a new submission. When resuming, reconcile the exploration log with the saved
evaluations, finish monitoring any in-flight batch, and continue at the next
generation. Reuse completed evaluation IDs.

The first successful full-panel score establishes the baseline. After that,
improvement means a successful full-panel training score strictly lower than
the best score across all earlier batches. Always finish generations 1 through
15, even if the score has stalled. Initialize the consecutive non-improvement
count to zero after generation 15 and begin counting with generation 16.
Reset the count to zero when a generation sets a new best score. Count a
generation with no qualifying score as a non-improvement. Continue until
three consecutive generations have not improved the best score (patience = 3).
The earliest stopping point is after generation 18. Check the stopping rule
only after the full batch has finished. No discretionary early stop or fixed
generation cap applies.

Once the stopping condition is met, deliver the final policy and report from
the successful full-panel results across the entire run. Reuse the selected
evaluation result for the final report. Record the final batch number, the
three stopping generations, and the selected evaluation ID.

Use only the supplied training data for development. Select a final policy
using training evidence and place its complete code at `final/policy.py`.
In `final/REPORT.md`, state the chosen evaluation ID, training score, principal
ideas, known limitations, and dependencies. Never select a candidate using
held-out results. Record your reasoning and experiments in the exploration log.

Stay within this workspace. Use only the supplied environment and training
panel. Do not consult other runs, external implementations or held-out data.
Keep the evaluator, inputs, environment and task files unchanged. Use the
default timeout. Save the chosen snapshot with `TMPDIR=/tmp TEMP=/tmp TMP=/tmp /DATA/disk0/xutianyi/conda_envs/fulfill/bin/python submit.py EVALUATION_ID`.
