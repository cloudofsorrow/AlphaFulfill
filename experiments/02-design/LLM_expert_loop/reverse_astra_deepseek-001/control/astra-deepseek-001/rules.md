# V7 Hard Rule List (base version)

This is the shared base version of each run's `rules.md`. It is copied into the
run directory (`<run_dir>/rules.md`) when a run starts and then evolves
independently inside that run; changes to this base version only affect newly
started runs.

This list contains **hard rules only**: absolute bottom lines about the problem
setting, cost accounting, and information usage. Any individual violating one
of them must be killed, even if its measured performance looks good. Rule
violations are judged in one pass before each human review round (see
`static/scripts/rule_violation_check.py`); the verdicts are advisory input for
the human.

## R1 Cost model must exactly match the simulator

- Variable cost `c[k, i, j]` is charged per item: every item of an order is
  charged once.
- Box fee `b[k, j]` is charged per order: each order that uses facility k pays
  `b[k, j]` once. It is NOT a one-time activation cost — a later order using
  the same facility pays it again. Never model it as "paid once, then free".
- Facility 0 (fallback) is charged the same way: items shipped via facility 0
  pay `c[0, i, j]`, and any order that uses facility 0 pays `b[0, j]`.

## R2 No information beyond the interface

- dispatch decisions may only use: the current order `(q, j)`, current stock
  `S`, the artifact, `t`, `T`, `rng`, and the static data of `inst`.
- Do not smuggle information across orders or bypass the interface via
  module-level globals, closure state, or similar tricks.
- presolve may only use `inst`; no files, network, or any runtime environment
  data.

## R3 Do not mutate read-only data

- Never mutate any field of `inst`.
- dispatch must not mutate `S` (current stock is maintained by the simulator).

## R4 Use rng correctly

- `rng` is a `numpy.random.Generator`: it has no `randint`/`rand`/`randn`
  methods. Use `rng.integers(...)` for random integers and `rng.shuffle(...)`
  for shuffling.

## R5 Order structure assumptions

- Each item appears at most once in `inst.order_types[q]`; the allocation
  returned by dispatch must cover every item of the order, mapping item index
  to facility index (int in `[0, inst.n_facilities - 1]`).

## R6 The artifact must be genuinely used

- dispatch must actually consume the artifact as the primary decision signal:
  no silent fallback to an artifact-free policy via bare try/except or similar.
- presolve must not produce an uninformative artifact (all zeros, constant,
  or fixed values unrelated to the instance).

## R7 Safety red lines

- No imports (available names are provided in the namespace); no files,
  network, subprocesses, `eval`/`exec`/`compile`/`open`/`input`/`__import__`.
