"""Prompt builders for v4 bounded-channel evolution."""

from __future__ import annotations

from static.src.evolve_v7.types import PairEvalResult
from static.src.utils.human_tags import active_tags


PROBLEM_DESCRIPTION = """\
You are writing Python code for an online order-fulfillment simulator.

Problem setting:
- Before simulation, presolve sees the complete static instance once.
- During simulation, orders arrive stochastically over inst.T periods.
- Dispatch must make an irrevocable allocation using current remaining inventory.
- Dispatch also receives the current period index t (0-based) and the total
  horizon T, so it can plan against the remaining periods (T - t).

Arrival process:
- Each period, at most one order arrives: with probability inst.lam0 no
  order arrives; otherwise an order of type q to region j arrives with
  probability inst.lam[q, j]. (inst.lam0 + sum(inst.lam) = 1.)
- Periods without an arrival still count toward the horizon; dispatch is
  only called on arrivals.

Cost accounting (authoritative; both stages must use exactly this model):
- An order's items may be split across facilities (item-level assignment).
  Each order type contains each item at most once.
- For an order (q, j) with assignment sigma: item -> facility, the simulator
  charges, for THAT order alone:
      cost = sum_i c[sigma(i), i, j]
           + sum_{k : k ships at least one item of this order} b[k, j]
- b[k, j] is a PER-ORDER box fee: it is charged once for each facility k
  used by the current order, every time an order uses it. No usage history
  is tracked: if the next order also uses facility k, b[k, j] is charged
  again. It is NOT a one-time activation cost over the horizon.
- Facility 0 (fictitious fallback) has unlimited stock. Each item routed to
  it pays c[0, i, j], and if an order uses facility 0 at all, b[0, j] is
  charged for that order as well.
- Total cost = sum of per-order costs over the whole horizon. The objective
  is to minimize expected total cost.

Cost example (order {item 0, item 1} to region j, facilities 1, 2 real):
  Both items from facility 1:  c[1,0,j] + c[1,1,j] + b[1,j]
  Split, item 0->1, item 1->2: c[1,0,j] + c[2,1,j] + b[1,j] + b[2,j]
  If the NEXT order also ships from facility 1, b[1,j] is charged again.

Inventory dynamics:
- The simulator decrements inventory after each order: S[k, i] -= 1 for
  each item i shipped from a real facility k. There is no replenishment.
- The S passed to dispatch is the live inventory before the current order.
  Do not mutate S.
- If dispatch assigns more units of item i to facility k than S[k, i] holds,
  the simulator repairs by routing the excess units to facility 0 at its
  inflated costs; relying on repair is expensive.

Simulator cost loop (reference pseudocode, authoritative for semantics):
    used_k = set()
    cost = 0
    for each item i in the order, assigned to k = sigma(i):
        if k == 0 or stock of (k, i) is exhausted for this order:
            k = 0                        # repair: route to fallback
        else:
            S[k, i] -= 1
        cost += c[k, i, j]
        used_k.add(k)
    cost += sum(b[k, j] for k in used_k)   # per order, per used facility

Instance objects and arrays:
- inst.order_types[q]: tuple of item indices in order type q (no duplicates).
- inst.n_facilities includes facility 0, the fictitious fallback facility.
- inst.S[k, i]: initial inventory. S[0, :] is infinite.
- inst.c[k, i, j]: variable cost for shipping item i from facility k to region j.
- inst.b[k, j]: per-order box fee, charged for every order that uses facility
  k to ship to region j (see Cost accounting above).
- inst.lam[q, j]: per-period arrival probability for order type q and region j.
- inst.lam0: per-period no-arrival probability.
- S passed to dispatch is current live inventory, shape (K, I).
- t passed to dispatch is the current period index in [0, T - 1]; periods
  without an order arrival also count (dispatch is only called on arrivals).

Available in both stages:
- inst: the static problem instance (read-only). BOTH presolve and dispatch can
  read costs, box fees, demand rates, and initial stock directly from inst, so
  raw instance data never belongs in the Artifact.
- Artifact: dataclass with fields id, description, form, data

Additional dispatch-only helpers:
- artifact_data(artifact, default=None)
- artifact_id(artifact, default="")

Hard safety rules:
- You may import computational libraries when useful, especially scientific
  and optimization packages available in the default environment.
- The project LP backend is COPT (coptpy); Gurobi is unavailable.
- Do not use files, network, subprocess, eval, exec, compile, open, input, or __import__.
- Do not mutate inst.
- Return ONLY Python code inside fenced ```python code blocks.
"""


PRESOLVE_CONTRACT = """\
PRESOLVE CONTRACT
Write code that defines exactly this public function:

    def presolve(inst):
        ...
        return Artifact(id=..., description=..., form=..., data=...)

The function is called once per instance before simulation starts.

Artifact requirements:
- Return exactly one Artifact object.
- Begin the code with `# PRESOLVE_PURPOSE:` and `# ARTIFACT_DATA_SCHEMA:` comments.
- Artifact.id must be a short non-empty snake_case string.
- Artifact.description must explain what decision-relevant information is stored.
- Artifact.form must precisely describe the data layout, including dimensions and keys.
- Artifact.data must be pickleable and should be self-describing.
- Artifact.data must be usable from only its documented runtime schema.
- Artifact.data carries ONE main piece of decision-relevant information, plus
  at most the auxiliary data needed to interpret or consume it (for example the
  index keys or the scaling a value table requires). It is not a bundle of
  every quantity that might turn out useful, and never a copy of raw instance
  data (dispatch reads inst directly).
- Hard limits: a dict Artifact.data has at most 5 top-level keys, and the
  pickled Artifact must not exceed 256000 bytes. Larger artifacts are rejected.
- Do not use unavailable solvers, hidden globals, files, or network access.
"""

PRESOLVE_DIRECTIONS = (
    "A deterministic fluid approximation of expected demand and capacity.",
    "Estimated shadow prices / bid prices for inventory units, possibly computed "
    "with an LP solver.",
    "Facility rankings or consolidation scores per order type and region.",
    "Item-facility-region priority tables that account for scarcity.",
    "Expected-fallback-cost tables when scarce stock is consumed.",
    "Demand-rate summaries and stock-coverage indices.",
)

_PRESOLVE_GOAL_TAIL = """\
Use any available libraries or solvers you find useful. The presolve runs only
once per instance, so moderate computation is acceptable, but keep the Artifact
compact and self-describing. Choose one coherent information design and return
it as a single Artifact.
"""

PRESOLVE_GOAL_FULL = """
Goal:
Independently determine the single most useful piece of instance-specific
information for a future online dispatcher minimizing expected total cost.
Pick ONE direction, drawing on operations-research ideas such as:

- """ + "\n- ".join(PRESOLVE_DIRECTIONS) + """

No method, model, representation, or optimization technique is prescribed.
""" + _PRESOLVE_GOAL_TAIL


def _presolve_goal_section(guidance: str, direction_index: int | None) -> str:
    """Goal paragraph for presolve-init prompts: guided assigns one direction."""
    if guidance == "guided":
        idx = ((direction_index or 1) - 1) % len(PRESOLVE_DIRECTIONS)
        direction = PRESOLVE_DIRECTIONS[idx]
        return f"""
Goal:
Your assigned direction is:

- {direction}

Other directions are assigned to other presolve individuals. Stay within your
assigned direction and design the single most useful information object of
that kind for a future online dispatcher minimizing expected total cost.
{_PRESOLVE_GOAL_TAIL}"""
    return f"""
Goal:
Independently determine the single most useful piece of instance-specific
information for a future online dispatcher minimizing expected total cost.
No method, model, representation, or optimization technique is prescribed.
{_PRESOLVE_GOAL_TAIL}"""


DISPATCH_CONTRACT = """\
DISPATCH CONTRACT
Write code that defines exactly this public function:

    def dispatch(q, j, S, rng, artifact, t, T):
        ...
        return allocation

The function is called for each arriving order. It must make an ORDER-LEVEL
decision, not independent item decisions only.

Parameters:
- q: order type index; items are inst.order_types[q].
- j: region index of the order.
- S: current live inventory, shape (K, I). Do not mutate S.
- rng: numpy random Generator for any randomness.
- artifact: the Artifact produced by presolve (may be None or corrupted).
- t: current period index, 0-based; counts all periods including no-arrival ones.
- T: total number of periods in the horizon (equals inst.T).

Required behavior:
- Return a dict mapping every item in inst.order_types[q] to a facility index.
- Facility index must be an int in [0, inst.n_facilities - 1].
- Prefer real facilities with S[k, i] > 0; facility 0 is a costly fallback.
- Total cost includes a per-order box fee for each facility an order uses,
  so an order-level decision can be cheaper than independent per-item decisions.
- Use current live inventory S. Do not mutate S.
- You may use t and T to adapt decisions to the remaining horizon (T - t).
- Explicitly inspect and use artifact via artifact_data(artifact, default=...).
- The artifact is intentionally designed to carry instance-specific guidance;
  treat it as the primary signal for decisions, not merely a tie-breaker.
- Handle artifact is None, malformed data, randomized data, or wrong shapes
  gracefully, but in normal operation the true Artifact must be useful.
- Keep per-order computation bounded; expensive static work belongs in presolve.
- Begin the code with a `# DISPATCH_STRATEGY:` comment stating the decision
  rule and how the artifact guides it; the consistency checker audits the
  implementation against this declared strategy.

The simulator will repair infeasible assignments, but relying on repair causes
fictitious shipments and bad cost. Return a complete and sensible allocation.
"""


OUTPUT_FORMAT_SINGLE = """\
OUTPUT FORMAT
Return exactly one fenced Python code block. No explanation before or after it.
The code block must contain the requested function and any helper functions only.
"""


DISPATCH_STAGE_CONTEXT = """\
DISPATCH STAGE (context only — do NOT write dispatch code)
A separate dispatcher is evolved independently to consume your Artifact:
- dispatch(q, j, S, rng, artifact, t, T) is rewritten and re-adapted to your
  Artifact every time you change it, so there is no fixed consumer to stay
  compatible with.
- It also has read-only access to inst: costs, box fees, demand rates, and
  initial stock are already available to it. Never copy raw instance data into
  the Artifact.
- The Artifact is the one channel where YOU set the direction: put the single
  piece of information you judge most useful, plus only the auxiliary data
  needed to consume it. Do not ship many candidate signals and leave the
  choice to the dispatcher — deciding what matters is your job.
- It makes an ORDER-LEVEL decision: a dict mapping every item of the order to
  a facility, weighing item shipping costs against the per-order box fee of
  each facility the order uses. It is not limited to per-item greedy choices.
- It reads the Artifact via artifact_data(artifact, default=...) and is
  instructed to treat it as the primary decision signal.
- It sees live inventory S and the remaining horizon via (t, T), but its
  per-order compute is bounded; decision-relevant precomputation belongs in
  your Artifact, not in the dispatcher.
"""


def _rules_section(rules_text: str) -> str:
    """Render the hard-rules section injected into every generation prompt."""
    if not rules_text.strip():
        return ""
    return f"""\
HARD RULES
The following rules are absolute bottom lines about the problem setting, cost
accounting, and information usage. Any violation makes the individual invalid
regardless of its measured performance.

{rules_text.strip()}
"""


def _human_tags_section(human_tags: list[dict] | None) -> str:
    """Render unresolved human review tags inherited by an individual."""
    open_tags = active_tags(human_tags)
    if not open_tags:
        return ""

    lines = [
        "HUMAN-ON-THE-LOOP SUGGESTIONS",
        "The parent individual carries the following active human guidance.",
        "These tags are not hard rules and do not override the simulator",
        "semantics, but they are the human review signal for this lineage.",
        "Try to preserve the useful idea while addressing the guidance when",
        "you mutate presolve or dispatch.",
        "",
        "Do not mark tags as resolved in code. A separate checker decides",
        "whether an active tag should be deactivated after evaluation.",
        "",
    ]
    for tag in open_tags:
        tag_id = str(tag.get("id", "")).strip() or "untitled"
        scope = str(tag.get("scope", "both")).strip() or "both"
        severity = str(tag.get("severity", "medium")).strip() or "medium"
        title = str(tag.get("title", "")).strip()
        instruction = str(tag.get("instruction", "")).strip()
        rationale = str(tag.get("rationale", "")).strip()
        lines.append(f"- {tag_id} [{scope}, {severity}]: {title}")
        if instruction:
            lines.append(f"  Guidance: {instruction}")
        if rationale:
            lines.append(f"  Rationale: {rationale}")
    return "\n".join(lines) + "\n\n"


def _consistency_tags_section(consistency_tags: list[dict] | None) -> str:
    """Render unresolved checker-raised consistency issues for an individual."""
    from static.src.utils.consistency_tags import active_tags as active_consistency_tags

    open_tags = active_consistency_tags(consistency_tags)
    if not open_tags:
        return ""

    lines = [
        "CONSISTENCY-FIX REQUESTS (automated checker)",
        "The parent individual was flagged by an automated",
        "intent-vs-implementation audit: the issues below are concrete",
        "mismatches between what the code claims (comments / Artifact",
        "metadata) and what it actually does, or between the code and the",
        "environment semantics. Fix the mismatch while preserving the",
        "useful idea and the cost performance. The tagged parent stays in",
        "the population regardless, so this offspring is the place to",
        "attempt the fix.",
        "",
        "Do not mark the issue as resolved in code. A separate checker",
        "re-audits the offspring and decides whether to close the tag.",
        "",
    ]
    for tag in open_tags:
        tag_id = str(tag.get("id", "")).strip() or "untitled"
        scope = str(tag.get("scope", "both")).strip() or "both"
        severity = str(tag.get("severity", "medium")).strip() or "medium"
        title = str(tag.get("title", "")).strip()
        instruction = str(tag.get("instruction", "")).strip()
        lines.append(f"- {tag_id} [{scope}, {severity}]: {title}")
        if instruction:
            lines.append("  Issues to fix:")
            lines.extend(f"  {line}" for line in instruction.splitlines())
    return "\n".join(lines) + "\n\n"


def _dispatch_context_section(
    dispatch_context: str,
    parent_dispatch_code: str | None = None,
) -> str:
    """Render the optional dispatch-stage visibility section for presolve prompts."""
    if dispatch_context not in ("contract", "code"):
        return ""
    section = DISPATCH_STAGE_CONTEXT
    if dispatch_context == "code" and parent_dispatch_code:
        section += f"""
CURRENT DISPATCH
The dispatcher below is currently paired with the parent presolve. It will be
rewritten and re-adapted whenever your Artifact changes.
```python
{parent_dispatch_code}
```
"""
    return section + "\n"


def _helper_constraint(max_helpers: int | None) -> str:
    """Render an optional legacy source-structure cap.

    The default experiment protocol deliberately leaves this empty: helper
    count is not an algorithmic constraint and should not restrict either
    stage's expressiveness.
    """
    if max_helpers is None:
        return ""
    return f"\nYou may define up to {max_helpers} helper functions/classes.\n"


def build_presolve_init_prompt(
    max_helpers: int | None,
    *,
    dispatch_context: str = "none",
    rules_text: str = "",
    guidance: str = "guided",
    direction_index: int | None = None,
) -> str:
    context_section = _dispatch_context_section(dispatch_context)
    rules_section = _rules_section(rules_text)
    goal_section = _presolve_goal_section(guidance, direction_index)
    if guidance == "guided":
        task_open = (
            "Design the SINGLE presolve method within your assigned direction "
            "that provides the most useful instance-specific information to a "
            "future online order-level dispatcher."
        )
    else:
        task_open = (
            "Design the SINGLE presolve method you believe will provide the "
            "most useful instance-specific information to a future online "
            "order-level dispatcher."
        )
    return f"""\
{PROBLEM_DESCRIPTION}

{rules_section}{PRESOLVE_CONTRACT}{goal_section}

{context_section}TASK
{task_open}

Commit to the ONE information design you judge most useful: Artifact.data holds
that main information plus at most the auxiliary data needed to consume it. Do
not return alternatives, a list of candidates, or a bundle of loosely related
quantities. Think through the decision value and data layout internally before
writing the final code.

The returned Python code must begin with exactly these two concise comments,
completed with concrete content:

    # PRESOLVE_PURPOSE: <why this information should improve online dispatch>
    # ARTIFACT_DATA_SCHEMA: <exact keys, dimensions, dtypes, and semantics>

Artifact.description must state the same decision purpose. Artifact.form must
state the exact runtime schema a dispatcher can validate and consume. The code
must define presolve(inst) and return exactly one Artifact.

{_helper_constraint(max_helpers)}

OUTPUT FORMAT
Return exactly one fenced Python code block and no prose outside it. The block
must include the two required comments and independently define presolve(inst).
"""


def build_dispatch_init_prompt(
    presolve_code: str,
    max_helpers: int | None,
    *,
    attempt_index: int = 1,
    attempt_count: int = 1,
    artifact_description: str = "",
    artifact_form: str = "",
    rules_text: str = "",
    human_tags: list[dict] | None = None,
    consistency_tags: list[dict] | None = None,
) -> str:
    artifact_section = _artifact_metadata_section(artifact_description, artifact_form)
    rules_section = _rules_section(rules_text)
    human_tags_section = _human_tags_section(human_tags)
    consistency_tags_section = _consistency_tags_section(consistency_tags)
    return f"""\
{PROBLEM_DESCRIPTION}

{rules_section}{human_tags_section}{consistency_tags_section}{DISPATCH_CONTRACT}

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

{_helper_constraint(max_helpers)}

{OUTPUT_FORMAT_SINGLE}
"""


def build_presolve_mutate_prompt(
    parent_code: str,
    parent_result: PairEvalResult | None,
    max_helpers: int | None,
    *,
    dispatch_context: str = "none",
    parent_dispatch_code: str | None = None,
    rules_text: str = "",
    human_tags: list[dict] | None = None,
    consistency_tags: list[dict] | None = None,
) -> str:
    metrics = _format_result(parent_result)
    context_section = _dispatch_context_section(dispatch_context, parent_dispatch_code)
    rules_section = _rules_section(rules_text)
    human_tags_section = _human_tags_section(human_tags)
    consistency_tags_section = _consistency_tags_section(consistency_tags)
    return f"""\
{PROBLEM_DESCRIPTION}

{rules_section}{human_tags_section}{consistency_tags_section}{PRESOLVE_CONTRACT}{PRESOLVE_GOAL_FULL}

CURRENT PRESOLVE
```python
{parent_code}
```

{context_section}CURRENT PAIR PERFORMANCE
{metrics}

TASK
Improve only presolve(inst). Keep the single Artifact channel, but change what
decision-relevant information is computed or how it is represented. The
Artifact stays one main information plus the auxiliary data needed to consume
it, within the hard limits above.

{_helper_constraint(max_helpers)}

{OUTPUT_FORMAT_SINGLE}
"""


def build_dispatch_mutate_prompt(
    presolve_code: str,
    parent_dispatch_code: str,
    parent_result: PairEvalResult | None,
    max_helpers: int | None,
    *,
    artifact_description: str = "",
    artifact_form: str = "",
    rules_text: str = "",
    human_tags: list[dict] | None = None,
    consistency_tags: list[dict] | None = None,
) -> str:
    metrics = _format_result(parent_result)
    artifact_section = _artifact_metadata_section(artifact_description, artifact_form)
    rules_section = _rules_section(rules_text)
    human_tags_section = _human_tags_section(human_tags)
    consistency_tags_section = _consistency_tags_section(consistency_tags)
    return f"""\
{PROBLEM_DESCRIPTION}

{rules_section}{human_tags_section}{consistency_tags_section}{DISPATCH_CONTRACT}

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
Improve only dispatch(q, j, S, rng, artifact, t, T) based on the observed metrics.
Choose the algorithmic change yourself while keeping the fixed Artifact contract.
Make the true Artifact more useful than randomized or mismatched artifacts.

{_helper_constraint(max_helpers)}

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
