# Final submission

Selected evaluation: `20261213T140458-3d0f5390-g07-terminal_fast`.
Training mean cost: **112257.29617575856** across all 20 supplied instances, seed 111.
Baseline: 114407.25747737379; reduction: **1.8792%**. Improved 20/20 instances.
Selected full-panel runtime: 167.974 seconds, within the 600-second limit.

## Method

The policy constructs a sparse expected-demand linear program with item-demand equalities, facility/item inventory capacities, and box variables that dominate each item flow. Inventory dual values act as opportunity costs. It averages prices from two capacity scenarios, offset by ±0.75 times the square root of remaining stock, and tracks expected consumption with a small feedback correction. Prices are recomputed when elapsed periods reach `max(1, min(250, remaining_periods // 20))`, increasingly often near the horizon. Capacity-scenario prices are averaged, clipped to nonnegative values after feedback, and used with a feedback coefficient of 0.25. For each arriving order, all 31 nonempty facility subsets are considered, including box costs; unavailable inventory is excluded. The cheapest adjusted-cost assignment is returned.

The complete policy is `policy.py`, copied byte-for-byte from the selected evaluation snapshot. It does not read files, use the network, mutate `inst`, or use future arrivals. Per-instance module state stores the LP matrices, prices, and consumption targets.

## Evaluation history

| Generation | Candidates | Best full-panel mean cost |
| --- | ---: | ---: |
| g01 | 1 | 114407.25747737379 |
| g02 | 2 | 112406.41556528051 |
| g03 | 4 | 112300.27045286089 |
| g04 | 4 | 112301.25033927406 |
| g05 | 3 | 112262.78723765459 |
| g06 | 3 | 112264.01065064920 |
| g07 | 3 | 112257.29617575856 |

Submitted **7 batches**, comprising 20 full-panel evaluations; no partial/debug evaluations. All candidates were finalized and logged before their batch started; each batch completed before the next started. Selection uses only recorded training results. The selected result is reused without a new evaluation.

Stopped after generation 07 for diminishing returns: generation 06 did not improve, and generation 07 improved the mean by only 5.49106189603 (0.00489%) while increasing the winning runtime from 64.719 to 167.974 seconds. Feedback, capacity buffers, smoothing widths, update schedules, and terminal behavior have been explored. Further tuning on the single training seed is unlikely to deliver a material, reliable gain. This is the task-authorized early stopping option, not the generation-16 patience rule.

## Limitations and dependencies

Only the supplied training panel and its fixed evaluation seed were used. Improvements may not generalize to different instances or seeds. The expected-demand LP relaxes stochastic demand and integer box decisions; smoothing and feedback are heuristics. Facility-subset enumeration grows exponentially with the number of facilities, though there are only five in this panel.

The mean expected-demand LP bound is 111956.25602669685. This is a diagnostic bound on expected performance, not a lower bound for the realized seed-111 sample, so no sample-specific optimality gap is claimed.

Dependencies: Python 3.10+, NumPy, and SciPy (`optimize.linprog` with HiGHS and sparse matrices). No COPT solver license is required by the policy. Evaluations used `/DATA/disk0/xutianyi/conda_envs/fulfill/bin/python`.

Full audit trail: `../exploration/NOTES.md` and `../exploration/evaluations/`. Static LP diagnostics are in `../exploration/lower_bounds.json`.
