# Exploration log

Record each idea, code change, evaluation ID, observed result, and next step.

## Initial plan
- Exact myopic subset enumeration: account for variable and per-box costs jointly.
- DLP shadow prices: charge inventory consumption for its expected future value.
- Dynamic scarcity/reoptimization: adapt protection to remaining time and observed depletion.
- Select by full basic_20 score, using partial runs only for debugging.

## Fallback baseline — 20261102T142259-9139bc7c-fallback-baseline
- Idea: establish the interface and worst-case reference with facility 0 only.
- Full basic_20: mean cost 202084.9335, 1.316 s.
- Judgment: valid but deliberately weak; real inventory must supply most units.

## Myopic subset, initial implementation — 20261102T142304-7016a98b-myopic-subset
- Idea: enumerate all real-facility subsets and choose the cheapest feasible assignment.
- Change: first version incorrectly charged the fallback box in every subset.
- Full basic_20: mean cost 200155.6091; nearly all units still used facility 0.
- Judgment: diagnostics exposed the bug; do not use this score as an algorithm comparison.

## Corrected myopic subset — 20261102T142353-6ef67041-myopic-subset-fixed
- Change: charge facility 0's box only when at least one item actually uses it.
- Full basic_20: mean cost 114407.2575, 6.422 s.
- Judgment: strong improvement and a useful baseline; next protect inventory using DLP duals.

## Static DLP duals — 20261102T142516-f9f621b3-dlp-dual-alpha1
- Idea: add each stocked unit's DLP capacity shadow price to its immediate variable cost.
- Full basic_20: mean cost 123028.8725, 6.572 s.
- Observation: fewer real units were used than myopic and split orders increased; fixed protection cannot release excess stock as the horizon ends.
- Judgment: reject static duals despite their theoretical appeal.

## Dynamic DLP duals, 250 periods — 20261102T142942-9b71c4dd-dynamic-dual-250-fixed
- Idea: re-solve the DLP every 250 periods with current stock and remaining expected demand.
- Debugging: evaluation 20261102T142659-58b2e8e5-dynamic-dual-250 failed because unused items made the preallocated matrix too large; single-instance debug 20261102T142849-d40f2617-dynamic-dual-250-debug passed after shaping from actual constraints.
- Full basic_20: mean cost 113795.8575, 23.945 s, versus myopic 114407.2575.
- Observation: improves 16/20 instances; DLP mean lower bound is 111956.2560, so a material gap remains.
- Next: tune dual strength and reoptimization frequency rather than pursuing the static variant.

## Dual strength and frequency sweep
- 0.5x dual, 250 periods — 20261102T143146-1b0569aa-dynamic-dual-250-alpha05: full mean 114232.1353; worse than 1.0x.
- 1.5x dual, 250 periods — 20261102T143347-0d6b55c9-dynamic-dual-250-alpha15: full mean 113823.7389; slightly worse than 1.0x.
- 1.0x dual, 100 periods — 20261102T143542-f644d368-dynamic-dual-100-alpha1: full mean 113625.3764, 49.525 s.
- 1.0x dual, 50 periods — 20261102T143747-9dca763e-dynamic-dual-50-alpha1: full mean 113575.3588, 92.422 s; current best.
- Judgment: retain 1.0x; more frequent updates help but with diminishing returns and roughly linear runtime growth.
- Diagnostic: against an LP using realized arrival counts, the 50-period policy's mean gap is 1637.45. Mean leftover real stock is 1613 units, showing item/location mismatch rather than aggregate shortage.
- Next: try mild demand inflation for stochastic protection; avoid an expensive frequency sweep unless it promises meaningful gains.

## Demand inflation and final frequency check
- 2% demand inflation, 50 periods — 20261102T144246-67c59ed4-dynamic-dual-50-demand102: full mean 113661.8605, worse than uninflated 113575.3588. Reject extra protection.
- No inflation, 25 periods — 20261102T144542-4cac9a22-dynamic-dual-25-alpha1: full mean 113550.4282, 177.739 s; best full-panel result.
- Judgment: 25 periods improves only 24.93 over 50 periods while roughly doubling runtime, so the frequency curve is saturated. Select the 25-period version for the final deliverable; do not spend hundreds more seconds on marginal frequency tuning.
- Final action: copy this candidate to final/policy.py, rerun all 20 instances, and record the verification evaluation in the report.

## Final deliverable verification — 20261102T145218-964394d4-final-verification
- Code: final/policy.py, with only unused workspace initialization removed and formatting adjusted.
- Full basic_20: mean cost 113550.42818061184, 179.430 s, status completed.
- Judgment: exactly reproduces the selected candidate's score; final policy and report are ready.
