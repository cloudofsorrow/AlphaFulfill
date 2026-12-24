# Final policy and report

Selected evaluation: `20261223T073828-fd96765d-g26-center_quarter`.
Training mean cost: **112246.97331935665**, all 20 supplied instances, seed 111.
Greedy baseline: 114407.25747737379; reduction **1.8882%**; improved 20/20 instances.
Inherited g07 incumbent: 112257.29617575856; continuation improvement 10.32285640191 mean cost.
Against g07, per-instance results are 17 improvements, 0 ties, and 3 regressions.
Selected evaluation runtime: 436.846 seconds (600-second cap); the inherited g07 evaluation recorded 167.974 seconds. Runtime measurements include their original execution conditions and are not controlled timing comparisons.

## Policy

The policy repeatedly solves a sparse expected-demand linear program with item-demand equalities, facility/item capacities, and box variables. Inventory dual prices estimate the opportunity cost of consuming stock. It averages dual prices and planned consumption across perturbed capacity scenarios, applies stock-deviation feedback, and enumerates all 31 nonempty facility subsets to minimize current shipping and box costs plus inventory opportunity costs. Only currently available stock can be assigned. Static arrival probabilities, current inventory, and remaining time determine decisions; there is no future-arrival access.

Selected settings:

- Capacity shocks: `[-1.299038105676658, 0.0, 1.299038105676658, 0.0, 0.0]` times the square root of the variance proxy; weights `[0.09375, 0.375, 0.09375, 0.18749999999999997, 0.25]`.
- Variance proxy: min(S, h * p_i * (1-p_i)), where h is the remaining planning horizon and p_i is the per-period probability of an order containing item i; shock pattern: `common`; capacity shift: `0.25` units.
- Expected-demand horizon: `max(0, T-t-0)`.
- Resolve interval: `max(1, min(250, (T-t)//20))` periods.
- Stock-deviation feedback coefficient: `0.15`; dual-price multiplier: `1.0`; terminal taper window: `12` (zero disables taper).

The repeated zero-shock entries give the central scenario a combined weight of 81.25%, with 9.375% on each tail. The saved implementation solves five LPs per update, including three identical central scenarios. It is retained unchanged to match the evaluated snapshot.

`final/policy.py` is the complete, byte-for-byte selected evaluation snapshot. The report reuses the saved successful full-panel result; no final rerun or held-out evaluation was used.

## Reconciliation and stopping

All 20 inherited evaluations from g01–g07 were reconciled against the original log. Snapshot hashes, copied training-input hashes, individual costs, aggregate scores, and panel membership were verified. All succeeded; none were partial or in flight. The original g07 discretionary stop was superseded by the current TASK.md.

Completed **29 generations**, with **63 evaluations** (63 successful full panels; 0 failures/timeouts; 0 partial/debug panels). Candidate files were finalized and recorded before each continuation batch launched, and the entire batch finished before the next began.

All generations through g15 were completed before counting patience. The counter was initialized to zero after g15; counting began at g16. The first occurrence of three consecutive non-improving completed generations was **g27, g28, g29**. The run stopped after **g29**. A strict new best resets the counter; unsuccessful batches also count as non-improvement.

| Generation | Candidates | Best full-panel mean cost | New best | Patience |
| --- | ---: | ---: | :---: | ---: |
| g01 | 1 | 114407.25747737379 | yes | not started |
| g02 | 2 | 112406.41556528051 | yes | not started |
| g03 | 4 | 112300.27045286089 | yes | not started |
| g04 | 4 | 112301.25033927406 | no | not started |
| g05 | 3 | 112262.78723765459 | yes | not started |
| g06 | 3 | 112264.01065064920 | no | not started |
| g07 | 3 | 112257.29617575856 | yes | not started |
| g08 | 2 | 112257.53358774858 | no | not started |
| g09 | 2 | 112262.45716374496 | no | not started |
| g10 | 1 | 112259.90540613219 | no | not started |
| g11 | 2 | 112259.83497960497 | no | not started |
| g12 | 2 | 112251.36912439458 | yes | not started |
| g13 | 2 | 112251.36508416773 | yes | not started |
| g14 | 2 | 112252.22859386801 | no | not started |
| g15 | 2 | 112252.54051872231 | no | not started |
| g16 | 2 | 112250.79047717818 | yes | 0 |
| g17 | 2 | 112263.31113991336 | no | 1 |
| g18 | 2 | 112250.13800558339 | yes | 0 |
| g19 | 2 | 112248.68209733702 | yes | 0 |
| g20 | 2 | 112252.11636036406 | no | 1 |
| g21 | 2 | 112247.48631648035 | yes | 0 |
| g22 | 2 | 112248.38003992676 | no | 1 |
| g23 | 2 | 112248.95063573474 | no | 2 |
| g24 | 2 | 112247.14844270989 | yes | 0 |
| g25 | 2 | 112259.41739278442 | no | 1 |
| g26 | 2 | 112246.97331935665 | yes | 0 |
| g27 | 2 | 112248.28567055965 | no | 1 |
| g28 | 2 | 112247.26825267190 | no | 2 |
| g29 | 2 | 112247.59377538037 | no | 3 |

## Principal experiments

The inherited run established dual inventory pricing, capacity smoothing, feedback, and increasingly frequent terminal updates. The continuation tested feedback under the fast schedule, smoothing widths, a conditional future horizon, half-unit capacity shifts, additional quadrature scenarios, variance corrections, price calibration, and update frequency. Subsequent batches investigated terminal tapering, facility substitution shocks, and additional local refinements where required by the stopping rule. Full motivations, candidate definitions, evaluation IDs, observations, and next actions are recorded in the exploration log.

Candidates generated from g09 onward omit flow variables for facility/item pairs with zero initial stock. At zero capacity bias this preserves the LP feasible flows and optimum, but may change which dual solution is selected under degeneracy. With a positive capacity bias, these pairs remain excluded instead of receiving artificial planning capacity. Comparisons to the original g07 policy therefore include this implementation change as well as the stated tuning change.

## Limitations and dependencies

Development and selection used only the supplied 20-instance training panel and its fixed seed 111. Repeated selection on this same panel can overfit, and small gains are not evidence of statistical significance or generalization. No held-out result was consulted. The expected-demand LP relaxes stochastic demand and integer box decisions; capacity perturbations and feedback are heuristics. Facility-subset enumeration is exponential in the facility count. If all LP calls return unsuccessful results at an update, previous prices are retained. Solver exceptions are not caught, and runtime may vary by machine.

The inherited static expected-demand LP mean was 111956.25602669685. It bounds expected performance under the relaxation, not this particular seed’s realized cost; no seed-specific optimality gap is claimed.

Dependencies: Python 3.10+, NumPy, and SciPy (`scipy.optimize.linprog`, HiGHS, and sparse matrices). No COPT license is required. Evaluation and Python checks used `TMPDIR=/tmp TEMP=/tmp TMP=/tmp /DATA/disk0/xutianyi/conda_envs/fulfill/bin/python`. The policy uses no file or network access and does not mutate `inst`.

Recorded runtime: Python 3.10.22, NumPy 2.2.5, SciPy 1.15.3. Full runtime metadata is in `exploration/runtime.json`.

Final audit verified 53 protected task/evaluator/environment/training files unchanged, selected snapshot identity, all successful full-panel means, batch sequencing, and the first valid patience stop.

Artifacts: [exploration log](../exploration/NOTES.md), [evaluation summary](../exploration/evaluation_summary.csv), [final audit](../exploration/final_audit.json), and the per-evaluation snapshots/results under `exploration/evaluations/`.
