"""Prompt builders for 2sEvolve bounded-channel evolution."""

from __future__ import annotations

from src.evolve_2sevolve.types import PairEvalResult


PROBLEM_DESCRIPTION = """\
You are writing Python code for a DYNAMIC online order-fulfillment simulator.

Problem setting:
- The horizon has ``inst.T`` periods, exactly as in the static problem.
- In each period, an order may or may not arrive. The underlying arrival
  distribution can change over time, but the TRUE distribution is NEVER visible
  to the algorithm.
- The algorithm only sees:
  - the static initial instance parameters,
  - the current inventory ``inst.S``,
  - the current ``inst.period_index`` and ``inst.T``,
  - the OBSERVED arrival trajectory: ``inst.observed_arrivals()`` returns a list
    of ``(period_index, q, j)`` for every order that has arrived so far.
- ``inst.lam`` and ``inst.lam0`` are ESTIMATES: a padded sliding-window
  estimate over the most recent observed periods (periods not yet sampled
  are filled with the initial demand, which is known at deployment start).
  They are not the true current distribution. Use
  ``inst.observed_arrivals()`` to build your own estimator.
- Demand can change at unknown period indices. Future changes are never visible.
- The horizon is divided into decision epochs of a fixed number of periods.
- At the start of each epoch, presolve is called with an ``InstanceView`` that
  contains only the information listed above.
- Within an epoch, dispatch is called for each arriving order and must make an
  irrevocable allocation using current remaining inventory and the epoch's artifact.
- Total cost combines item shipping costs and one fixed box cost per used facility.
- Facility 0 is an expensive fallback with unlimited stock.

InstanceView objects and arrays (available in both presolve and dispatch):
- inst.order_types[q]: tuple of item indices in order type q.
- inst.n_facilities includes facility 0, the fictitious fallback facility.
- inst.S[k, i]: current inventory at the view's period index. S[0, :] is infinite.
- inst.c[k, i, j]: variable cost for shipping item i from facility k to region j.
- inst.b[k, j]: fixed box cost if facility k ships at least one item to region j.
- inst.lam[q, j]: estimate of the arrival distribution — a padded
  sliding-window estimate (see above). NOT the true current distribution.
- inst.lam0: corresponding estimate of the no-arrival probability.
- inst.observed_arrivals(): list of (period_index, q, j) arrivals observed so far.
  Use this raw history to build your own demand estimate if you prefer.
- inst.period_index: the absolute period index at which this view was taken.
- inst.horizon: total number of periods in the FULL horizon.
- inst.periods_remaining: periods left after inst.period_index (>= 1).
- inst.T: number of periods in the current planning problem. In PRESOLVE,
  inst.T == inst.periods_remaining (you always receive the remaining
  sub-problem — solve it like a static instance, e.g. solve_dlp(inst)
  directly). In DISPATCH, inst.T == inst.horizon (full horizon); use
  inst.remaining_view() there if you need the remaining sub-problem.
- S passed to dispatch is the current live inventory, shape (K, I).

Available names in both stages:
- np
- Artifact: dataclass with fields id, description, form, data
- solve_dlp: DLP solver (accepts the InstanceView; uses the empirical demand;
  uses COPT)
- math, random, collections, itertools, heapq, statistics, functools

Additional dispatch-only helpers:
- artifact_data(artifact, default=None)
- artifact_id(artifact, default="")

Hard safety rules:
- Do not write imports.
- Do not use files, network, subprocess, eval, exec, compile, open, input, or __import__.
- Do not mutate inst.
- Do not attempt to infer future demand changes.
- Return ONLY Python code inside fenced ```python code blocks.
"""


PRESOLVE_CONTRACT = """\
PRESOLVE CONTRACT
Write code that defines exactly this public function:

    def presolve(inst):
        ...
        return Artifact(id=..., description=..., form=..., data=...)

The function is called at the start of each decision epoch with an
``InstanceView`` that contains ONLY information available at that period
index: static parameters, current inventory, and the observed arrival
history. The TRUE demand distribution and future changes are NOT included.
The view IS the remaining sub-problem: ``inst.T`` equals the number of
remaining periods, so planning code written for a static instance
(e.g. ``solve_dlp(inst)``) is automatically correct.

Artifact requirements:
- Return exactly one Artifact object.
- Begin the code with `# PRESOLVE_PURPOSE:` and `# ARTIFACT_DATA_SCHEMA:` comments.
- Artifact.id must be a short non-empty snake_case string.
- Artifact.description must explain what decision-relevant information is stored.
- Artifact.form must precisely describe the data layout, including dimensions and keys.
- Artifact.data must be pickleable and should be self-describing.
- Artifact.data must be usable from only its documented runtime schema.
- Do not use unavailable solvers, hidden globals, files, or network access.

Goal:
Independently determine what single information object would most help a future
online dispatcher minimize expected total cost over the upcoming epoch, given
ONLY the observed arrival history (inst.observed_arrivals()) and the demand
estimate (inst.lam / inst.lam0). Plan for the view's horizon inst.T (which IS
the remaining horizon). You must not rely on any future demand information or
the true hidden distribution.
"""


DISPATCH_CONTRACT = """\
DISPATCH CONTRACT
Write code that defines exactly this public function:

    def dispatch(q, j, S, rng, artifact):
        ...
        return allocation

The function is called for each arriving order. It must make an ORDER-LEVEL
decision, not independent item decisions only. This is the SAME signature as
in the static setting.

Arguments:
- q, j: order type and region of the arriving order.
- S: current live inventory, shape (K, I). Do not mutate S.
- rng: numpy random Generator (use sparingly).
- artifact: the Artifact produced by presolve at the start of the current epoch.

Time information is available through the InstanceView in ``inst``:
- inst.period_index: the current period index in the full horizon.
- inst.T: total number of periods.
- inst.observed_arrivals(): observed arrivals up to the current period.
Use these only if you believe they help; the baseline behavior can ignore them.

Required behavior:
- Return a dict mapping every item in inst.order_types[q] to a facility index.
- Facility index must be an int in [0, inst.n_facilities - 1].
- Prefer real facilities with S[k, i] > 0; facility 0 is a costly fallback.
- Total cost includes a fixed box cost per facility-region pair, so an
  order-level decision can be cheaper than independent per-item decisions.
- Use current live inventory S. Do not mutate S.
- Explicitly inspect and use artifact via artifact_data(artifact, default=...).
- The artifact is intentionally designed to carry epoch-specific guidance;
  treat it as the primary signal for decisions, not merely a tie-breaker.
- Handle artifact is None, malformed data, randomized data, or wrong shapes
  gracefully, but in normal operation the true Artifact must be useful.
- Keep per-order computation bounded; expensive static work belongs in presolve.

The simulator will repair infeasible assignments, but relying on repair causes
fictitious shipments and bad cost. Return a complete and sensible allocation.
"""


OUTPUT_FORMAT_SINGLE = """\
OUTPUT FORMAT
Return exactly one fenced Python code block. No explanation before or after it.
The code block must contain the requested function and any helper functions only.
"""


def build_presolve_init_prompt(max_helpers: int) -> str:
    return f"""\
{PROBLEM_DESCRIPTION}

{PRESOLVE_CONTRACT}

TASK
Design the SINGLE presolve method you believe will provide the most useful
instance-specific information to a future online order-level dispatcher.

Choose one coherent information design. Do not return alternatives, a list of
candidates, or several unrelated ideas packed into Artifact.data. Think through
the decision value and data layout internally before writing the final code.

The returned Python code must begin with exactly these two concise comments,
completed with concrete content:

    # PRESOLVE_PURPOSE: <why this information should improve online dispatch>
    # ARTIFACT_DATA_SCHEMA: <exact keys, dimensions, dtypes, and semantics>

Artifact.description must state the same decision purpose. Artifact.form must
state the exact runtime schema a dispatcher can validate and consume. The code
must define presolve(inst) and return exactly one Artifact.

You may define up to {max_helpers} helper functions/classes.

OUTPUT FORMAT
Return exactly one fenced Python code block and no prose outside it. The block
must include the two required comments and independently define presolve(inst).
"""


def build_dispatch_init_prompt(
    presolve_code: str,
    max_helpers: int,
    *,
    attempt_index: int = 1,
    attempt_count: int = 1,
    artifact_description: str = "",
    artifact_form: str = "",
) -> str:
    artifact_section = _artifact_metadata_section(artifact_description, artifact_form)
    return f"""\
{PROBLEM_DESCRIPTION}

{DISPATCH_CONTRACT}

FIXED PRESOLVE
The following presolve code is fixed. Your dispatch must adapt to the Artifact
it returns.
{artifact_section}
```python
{presolve_code}
```

TASK
This is independent adaptation attempt {attempt_index} of {attempt_count}. Write
one new order-level dispatch policy that uses the fixed presolve Artifact as its
primary guidance signal. Do not assume compatibility with a dispatcher paired
with some other presolve.

Make the policy robust to artifact=None and corrupted artifacts, but make the
true Artifact useful in normal operation.

You may define up to {max_helpers} helper functions/classes.

{OUTPUT_FORMAT_SINGLE}
"""


def build_presolve_mutate_prompt(
    parent_code: str,
    parent_result: PairEvalResult | None,
    max_helpers: int,
) -> str:
    metrics = _format_result(parent_result)
    return f"""\
{PROBLEM_DESCRIPTION}

{PRESOLVE_CONTRACT}

CURRENT PRESOLVE
```python
{parent_code}
```

CURRENT PAIR PERFORMANCE
{metrics}

TASK
Improve only presolve(inst). Keep the single Artifact channel, but change what
decision-relevant information is computed or how it is represented.

You may define up to {max_helpers} helper functions/classes.

{OUTPUT_FORMAT_SINGLE}
"""


def build_dispatch_mutate_prompt(
    presolve_code: str,
    parent_dispatch_code: str,
    parent_result: PairEvalResult | None,
    max_helpers: int,
    *,
    artifact_description: str = "",
    artifact_form: str = "",
) -> str:
    metrics = _format_result(parent_result)
    artifact_section = _artifact_metadata_section(artifact_description, artifact_form)
    return f"""\
{PROBLEM_DESCRIPTION}

{DISPATCH_CONTRACT}

FIXED PRESOLVE
The following presolve code is fixed.
{artifact_section}
```python
{presolve_code}
```

CURRENT DISPATCH
```python
{parent_dispatch_code}
```

CURRENT PERFORMANCE
{metrics}

TASK
Improve only dispatch(q, j, S, rng, artifact) based on the observed metrics.
Choose the algorithmic change yourself while keeping the fixed Artifact contract.
Make the true Artifact more useful than randomized or mismatched artifacts.

You may define up to {max_helpers} helper functions/classes.

{OUTPUT_FORMAT_SINGLE}
"""


def _format_result(result: PairEvalResult | None) -> str:
    if result is None:
        return "No metrics yet."
    parts = [
        f"cost_real={result.cost_real:,.2f}",
        f"usage_passed={result.usage_passed}",
        f"IG_random={_fmt(result.ig_random)}",
        f"IG_shuffled={_fmt(result.ig_shuffled)}",
        f"IG_simple={_fmt(result.ig_simple)}",
        f"fictitious_units={result.n_fictitious_units}",
        f"split_orders={result.n_split_orders}",
        f"avg_boxes={result.avg_boxes_per_order:.3f}",
    ]
    if result.warnings:
        parts.append("warnings=" + "; ".join(result.warnings[:3]))
    return "\n".join(parts)


def _artifact_metadata_section(description: str, form: str) -> str:
    if not description and not form:
        return ""
    parts = []
    if description:
        parts.append(f"Artifact purpose: {description.strip()}")
    if form:
        parts.append(f"Artifact data layout: {form.strip()}")
    return "\n".join(parts) + "\n"


def _fmt(value: float | None) -> str:
    return "N/A" if value is None else f"{value:,.2f}"
