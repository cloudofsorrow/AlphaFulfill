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
- dispatch should read artifact contents through the provided artifact access
  helper directly; do not hide artifact access behind `globals()` tricks,
  direct `.data` probing, or broad fallback logic as the primary path.
- presolve must not produce an uninformative artifact (all zeros, constant,
  or fixed values unrelated to the instance).

## R7 Safety red lines

- Approved computational imports are allowed and encouraged when they help
  express a stronger presolve or bounded dispatch method. The default
  `conda activate ai` environment contains common scientific/optimization
  libraries. Prefer standard scientific/optimization packages over hand-rolled
  numerics when they make the method clearer or more reliable.
- No files, network, subprocesses, dynamic importing, or dynamic execution:
  never use `eval`/`exec`/`compile`/`open`/`input`/`__import__`, and never
  call OS/process/network entry points.

## R8 Artifact transforms must be self-consistent

- If presolve encodes a marginal value through a transform such as pivotal
  probability, binomial tail probability, preferred-rate conversion,
  `shadow_cap`, horizon scaling, normalization, or clipping, the artifact must
  contain the parameters needed for dispatch to decode the same quantity.
- dispatch must use the same scale, horizon convention, probability
  calculation or approximation, and cap semantics that presolve used when it
  created the artifact. Do not claim initial-state calibration unless the
  implemented presolve and dispatch calculations actually recover it.
- dispatch receives `t` and `T` directly; use these interface values for
  remaining-horizon logic instead of reconstructing time from stock, arrivals,
  random state, or hidden state.
- Be explicit about the time convention. Use `T - t - 1` when the future demand
  distribution is meant to exclude the current order after dispatching it; use
  `T - t` only when the presolve artifact was encoded with an inclusive
  remaining-period convention. If the artifact stores a horizon field such as
  `rate_horizon`, dispatch must consume that field or match its convention.

## R9 Artifact schema identifiers must be respected

- If an artifact includes `item_ids`, `facility_ids`, `real_facility_ids`, or
  similar schema identifiers, dispatch must either validate that they are the
  simulator's canonical indices or map through them explicitly.
- Do not silently assume positional indexing while documenting id arrays whose
  purpose is to define a different schema.
