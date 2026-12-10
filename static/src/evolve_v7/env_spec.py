"""Authoritative environment specification for the order-fulfillment simulator.

This is the single structured source of truth for the simulator's semantics
(arrivals, cost accounting, inventory dynamics). It is intended for machine
consumption by the checker / rule-list components (e.g., validating that
evolved presolve/dispatch code shares the same cost model), and as a lint for
whoever edits prompts: every field below must be filled in, so semantic
dimensions like charging frequency cannot be silently omitted the way prose
allows.

Keep ``PROBLEM_DESCRIPTION`` in ``prompts.py`` in sync with this spec; the
prose there is the human/LLM-facing rendering of the same contract.
Verified against ``base_algorithm/jasin_sinha/simulator.py`` (2026-08-19).
"""

ENVIRONMENT_SPEC = """\
ENVIRONMENT SPEC (authoritative; overrides any prior assumption):
  arrival:
    periods:        inst.T
    per_period:     at most one order
    no_arrival:     probability inst.lam0
    order_draw:     (q, j) with probability inst.lam[q, j]
    normalization:  inst.lam0 + sum(inst.lam) = 1
    idle_periods:   count toward horizon; dispatch only called on arrivals
  order:
    split_allowed:  true (item-level assignment)
    sku_per_order:  each item at most once per order type
  var_cost.c[k,i,j]:
    unit:           item
    frequency:      per shipped item
    condition:      item i of the current order shipped from k to region j
  box_fee.b[k,j]:
    unit:           facility-order pair
    frequency:      per order
    condition:      facility k ships at least one item of the current order
                    to region j
    history:        none (re-charged on reuse by later orders)
    facility_0:     also charged if the order uses the fallback
  fallback.facility_0:
    stock:          unlimited
    var_cost:       c[0, i, j] per item (inflated)
    box_fee:        b[0, j] per order that uses it
  inventory:
    initial:        inst.S[k, i]; S[0, :] infinite
    decrement:      by simulator after each order (S[k, i] -= 1 per item
                    shipped from real facility k)
    replenishment:  none
    dispatch_view:  live inventory before the current order; do not mutate
    repair:         units assigned beyond available stock are rerouted to
                    facility 0 at its inflated costs
  objective:        minimize E[sum over all periods of (var_cost + box_fees)]
  contract:         both stages (presolve and dispatch) must model costs
                    exactly as specified here
"""
