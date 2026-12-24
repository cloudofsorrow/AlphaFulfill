# Exploration log

## Generation 01
- Motivation: establish a feasible, fast baseline optimizing immediate variable and box costs.
- Candidate: `work/greedy.py`; enumerate the 31 nonempty facility subsets and choose the cheapest feasible assignment.
- Batch finalized before launch; full panel, default timeout, seed 111.
- Evaluation `20261217T073219-c4867512-g01-greedy`: completed, mean cost 114407.257477; baseline. Next: account for opportunity cost of inventory.

## Generation 02
- Candidates finalized: `work/lp.py`, `work/lp_feedback.py`.
- Motivation: allocate expected demand across facilities with an inventory-constrained fluid LP, then use resource dual prices in exact per-order optimization. Replan every 500 periods. Feedback variant adds a standardized stock-deviation penalty with gain 1.
- G02 evaluations: `20261217T073251-c3f093b0-g02-lp` = 114205.769556; `20261217T073301-4b42c03c-g02-feedback` = 114000.180300 (batch best). Both completed. Small gain suggests consolidated-only planning is misspecified for sparse inventory. Next: split-aware fluid optimization.

## Generation 03
- Finalized candidate `work/cg.py`: column generation adds optimal split assignments under current dual prices; up to 5 LP solves per replan, interval 500, feedback gain 0.3. Motivation: improve stock opportunity costs while retaining exact immediate allocation.
- G03 `20261217T073340-25658076-g03-column-generation` completed at 112596.967641, a clear improvement. Next: distinguish planning convergence, replan frequency, and feedback strength.

## Generation 04
- Finalized candidates: `work/cg_fast.py` (interval 100), `work/cg_gain1.py` (gain 1), `work/cg_gain2.py` (gain 2), `work/cg_deep.py` (15 column-generation rounds). Other settings unchanged from G03.
- Motivation: reduce stale-price effects and check whether truncated planning limits quality.
- G04 results: `20261217T073408-5ce8a41e-g04-cg_fast` 112350.972525 (best); `20261217T073449-20c4d4c0-g04-cg_gain1` 112932.185085; `20261217T073505-a7457fa2-g04-cg_gain2` 113270.738413; `20261217T073520-17c30f9e-g04-cg_deep` 112596.967641. All completed. More frequent planning helps; stronger feedback harms; extra CG rounds have no effect. Interval 100 raises p99 dispatch latency to 13.86 ms. Next: incremental dual control.

## Generation 05
- Finalized candidates `work/online1.py`, `work/online3.py`, `work/online10.py`, `work/hybrid3.py`.
- Motivation: smooth resource prices after every observed stock change, avoiding repeated LP spikes. Price updates use consumption minus a remaining-horizon inventory budget, scaled by sqrt(stock+10); gains 1, 3, 10 with initial-only planning, plus gain 3 with replanning every 2000 periods. Planning cap 15 rounds.
- G05 results: `20261217T073546-52135565-g05-online1` 112301.393752 (best); `20261217T073555-73284324-g05-online3` 112452.562947; `20261217T073604-71b0d178-g05-online10` 113173.386628; `20261217T073613-3e6e5d51-g05-hybrid3` 112436.791380. All completed. Incremental gain 1 achieves lower cost with just one initial planning operation. Next: test LP allocation mixtures as an alternative to dual tie-breaking.

## Generation 06
- Finalized candidates `work/mix500.py`, `work/mix100.py`, `work/fair500.py`.
- Motivation: follow LP allocation proportions directly to avoid unstable dual-price ties. Random mixtures replan every 500 or 100 periods; deterministic weighted-credit selection replans every 500. If a selected allocation is infeasible, use feasible dual-priced optimization.
- G06 results: `20261217T073632-b7822d9e-g06-mix500` 112309.528796; `20261217T073652-9a1fa47b-g06-mix100` 112261.962342 (best); `20261217T073759-9e138d26-g06-fair500` 112307.658684. All completed. Frequent sampling-based replanning narrowly improves cost, but is computationally heavier. Next: refine incremental gains and test frequent deterministic mixtures.
- Static diagnostic (not a simulation/evaluation): expected cost with initial availability but unlimited quantities is 105580.824504, a loose expected relaxation, not a seed-specific bound.

## Generation 07
- Finalized candidates: `work/online02.py`, `work/online05.py`, `work/online075.py`, `work/online15.py`, `work/hybrid1.py`, `work/fair100.py`.
- Motivation: gain sweep 0.2/0.5/0.75/1.5 around the best incremental policy, gain 1 plus interval-1000 replanning, and deterministic LP proportions at interval 100.
- G07 results: `20261217T073827-1b3bb169-g07-online02` 112319.806839; `20261217T073836-9350831e-g07-online05` 112303.499420; `20261217T073845-e0a00905-g07-online075` 112296.988196; `20261217T073854-60b9a688-g07-online15` 112325.961896; `20261217T073903-42d2b592-g07-hybrid1` 112303.911352; `20261217T073916-9fe2839b-g07-fair100` 112260.290969 (best). All completed. Improvements are now small. Next: test risk buffers and terminal release, two remaining structural hypotheses.

## Generation 08
- Finalized candidates: `work/online_reserve.py`, `work/online_release.py`, `work/online_terminal200.py`, `work/online_terminal500.py`, `work/mix_reserve.py`, `work/mix_release.py`.
- Motivation: handle uncertainty by subtracting/adding half a sqrt(stock) to the target inventory budget (buffer released over final 500 periods), or taper opportunity prices over the final 200/500 periods. Apply budget changes to the gain-0.75 online policy and interval-100 randomized LP policy.
- G08 results: `20261217T074033-12e79a2e-g08-online_reserve` 112342.421489; `20261217T074043-e821b7af-g08-online_release` 112291.474189; `20261217T074053-1e889e6b-g08-online_terminal200` 112291.457371; `20261217T074102-cb392ff9-g08-online_terminal500` 112308.184611; `20261217T074111-a891ee85-g08-mix_reserve` 112300.839755; `20261217T074218-bd9e7e0e-g08-mix_release` 112264.779832 (batch best). All completed; no overall improvement. Reserve/release adjustments do not establish a useful new direction. Next: optimize the best policy's implementation and evaluate adaptive planning frequency.

## Generation 09
- Finalized candidates: `work/fair_optimized.py`, `work/fair_adaptive.py`, `work/online_adaptive.py`.
- Motivation: eliminate repeated full-column scans when constructing allocation mixtures, preserving exact plan probabilities. Adaptive variants replan at max(50,min(1000,remaining_periods//5)) periods, concentrating work near exhaustion. Compare deterministic mixture and gain-0.75 incremental control.
- G09 results: `20261217T074335-21f33a7f-g09-fair_optimized` 112260.290969; `20261217T074413-368f6c77-g09-fair_adaptive` 112254.671761 (best); `20261217T074429-ea395058-g09-online_adaptive` 112282.102645. All completed. Optimized mixture construction preserves exact cost and lowers runtime 64.69 to 38.18 seconds. Adaptive deterministic mixture improves cost slightly and reduces runtime further to 15.79 seconds. Next: a small final neighborhood check on planning schedule, then select from recorded results.

## Generation 10
- Finalized candidates: `work/fair_adaptive_dense.py`, `work/fair_adaptive_sparse.py`, `work/fair_adaptive_mid.py`.
- Motivation: confirm cost/latency tradeoff around the adaptive winner. Planning intervals respectively clamp remaining/10 to [25,500], remaining/3 to [100,2000], and remaining/5 to [50,500]. No other changes.
- G10 results: `20261217T074502-b731aa97-g10-fair_adaptive_dense` 112248.608325 (best); `20261217T074526-c507b592-g10-fair_adaptive_sparse` 112256.534901; `20261217T074538-1b2db388-g10-fair_adaptive_mid` 112254.108757. All completed. Denser adaptive planning gains only 6.06 cost units over G09; sparse planning is cheaper computationally but slightly higher cost.

## Final selection and stop
- Select `20261217T074502-b731aa97-g10-fair_adaptive_dense`, the lowest successful full-panel score among all allowed evaluations. Its interval is max(25,min(500,remaining_periods//10)).
- Submitted 10 batches, 33 full-panel evaluations, no partial checks; all completed under default limits. Reuse this existing result for final submission without re-evaluation.
- Stop voluntarily after G10: core structural alternatives and local parameter neighborhoods have been covered; gains since G06 are about 0.012%, and further single-seed tuning is unlikely to provide meaningful reliable improvement. The generation-16 patience rule has not been reached; this is the permitted early stop for stalled practical progress.
- Next action: save the selected evaluator snapshot using submit.py, produce final/REPORT.md, and verify the saved policy hash matches the recorded evaluation.
- Final verification: submit.py saved the selected snapshot; byte equality and SHA-256 match the recorded policy hash. Static validation passed. Report complete; no additional simulation or batch was launched.

## Resumption under revised TASK.md (2026-12-22)
- Reconciled 33 completed full-panel evaluations in g01–g10; no in-flight batch. Previous final submission and early-stop rationale are historical and superseded by this continuation.
- Revised rule: finish g15, initialize patience to zero, count non-improvements beginning g16, stop only after 3 consecutive non-improving full batches; no discretionary stop or generation cap. Reuse all prior results.

## Generation 11
- Motivation and finalized changes: Test stale allocation credits across LP replans: reset them or decay by 0.5 to track changed mixtures.
- Finalized candidates: `work/credit_reset.py`, `work/credit_decay.py`. Full panel; seed 111; default 600-second timeout.
- Result `20261222T152058-baccee41-g11-credit_reset`: completed; mean cost 112248.62079216263.
- Result `20261222T152124-48a33bf8-g11-credit_decay`: completed; mean cost 112249.83404966719.
- Batch best: 112248.62079216263. Overall best: 112248.6083252617. Patience count: 0 (counting starts at g16).
- Next action: continue to the next generation; inspect these results to choose the next change.

## Generation 12
- Motivation and finalized changes: Handle stale allocations when stock is exhausted: filter mixture to feasible plans, or replan upon a depleted plan (minimum spacing 25 periods).
- Finalized candidates: `work/feasible_mix.py`, `work/depletion_replan.py`. Full panel; seed 111; default 600-second timeout.
- Result `20261222T152217-90c8be92-g12-feasible_mix`: completed; mean cost 112248.6083252617.
- Result `20261222T152244-4f2b0aa6-g12-depletion_replan`: completed; mean cost 112248.51188231928.
- Batch best: 112248.51188231928. Overall best: 112248.51188231928. Patience count: 0 (counting starts at g16).
- Next action: continue to the next generation; inspect these results to choose the next change.

## Generation 13
- Motivation and finalized changes: Compare a two-round CG cap for cheaper replanning against adding up to three negative-reduced-cost facility-subset assignments per demand row to enrich the LP.
- Finalized candidates: `work/short_cg.py`, `work/multi_column.py`. Full panel; seed 111; default 600-second timeout.
- Result `20261222T152353-077090cc-g13-short_cg`: completed; mean cost 112268.52134799861.
- Result `20261222T152418-1a186a74-g13-multi_column`: completed; mean cost 112247.87539051236.
- Batch best: 112247.87539051236. Overall best: 112247.87539051236. Patience count: 0 (counting starts at g16).
- Observation: this batch sets a new global best.
- Next action: continue to the next generation; inspect these results to choose the next change.

## Generation 14
- Motivation and finalized changes: Condition fluid demand on the currently observed order: one known demand plus T-t-1 periods of expected future demand, instead of treating the current period as random.
- Finalized candidates: `work/conditional_demand.py`. Full panel; seed 111; default 600-second timeout.
- Result `20261222T152512-cf19cfb7-g14-conditional_demand`: completed; mean cost 112247.9445852432.
- Batch best: 112247.9445852432. Overall best: 112247.87539051236. Patience count: 0 (counting starts at g16).
- Observation: no candidate in this batch improves the prior global best; retain the incumbent.
- Next action: continue to the next generation; inspect these results to choose the next change.

## Generation 15
- Motivation and finalized changes: Test a small stochastic-inventory budget correction on the improved deterministic planner: reserve or release 0.1*sqrt(stock), tapered over the last 500 periods.
- Finalized candidates: `work/small_reserve.py`, `work/small_release.py`. Full panel; seed 111; default 600-second timeout.
- Result `20261222T152549-fad6e210-g15-small_reserve`: completed; mean cost 112254.01785269278.
- Result `20261222T152615-01f60bb4-g15-small_release`: completed; mean cost 112245.21879274693.
- Batch best: 112245.21879274693. Overall best: 112245.21879274693. Patience count: 0 (counting starts at g16).
- Observation: this batch sets a new global best.
- Next action: continue to the next generation; inspect these results to choose the next change.
- Required g15 boundary reached: consecutive non-improvement count explicitly initialized to 0. Counting begins with g16.

## Generation 16
- Motivation and finalized changes: Among LP-mixture allocations, bias credit choice toward resources above their planned inventory trajectory; test standardized-stock-surplus gains 0.1 and 0.5.
- Finalized candidates: `work/balanced_credit01.py`, `work/balanced_credit05.py`. Full panel; seed 111; default 600-second timeout.
- Result `20261222T152715-9da7741b-g16-balanced_credit01`: completed; mean cost 112243.90386204908.
- Result `20261222T152744-a2b3af30-g16-balanced_credit05`: completed; mean cost 112243.46047824915.
- Batch best: 112243.46047824915. Overall best: 112243.46047824915. Patience count: 0.
- Observation: this batch sets a new global best.
- Next action: continue to the next generation; inspect these results to choose the next change.

## Generation 17
- Motivation and finalized changes: Refine the inventory-release magnitude that improved g15, on the current best policy: compare 0.05 and 0.2 times sqrt(stock) against the incumbent 0.1.
- Finalized candidates: `work/release005.py`, `work/release02.py`. Full panel; seed 111; default 600-second timeout.
- Result `20261222T152829-c207b537-g17-release005`: completed; mean cost 112247.89931344827.
- Result `20261222T152858-07620622-g17-release02`: completed; mean cost 112246.39009091577.
- Batch best: 112246.39009091577. Overall best: 112243.46047824915. Patience count: 1.
- Observation: no candidate in this batch improves the prior global best; retain the incumbent.
- Next action: continue to the next generation; inspect these results to choose the next change.

## Generation 18
- Motivation and finalized changes: Test whether stronger stock-trajectory balancing improves on gain 0.5: increase the credit-choice stock-surplus coefficient to 1 or 2 while retaining the best planning model.
- Finalized candidates: `work/balanced_credit1.py`, `work/balanced_credit2.py`. Full panel; seed 111; default 600-second timeout.
- Result `20261222T152943-d5188346-g18-balanced_credit1`: completed; mean cost 112246.06693065309.
- Result `20261222T153011-198d6f5f-g18-balanced_credit2`: completed; mean cost 112248.2903410383.
- Batch best: 112246.06693065309. Overall best: 112243.46047824915. Patience count: 2.
- Observation: no candidate in this batch improves the prior global best; retain the incumbent.
- Next action: continue to the next generation; inspect these results to choose the next change.

## Generation 19
- Motivation and finalized changes: Isolate recourse behavior when a planned allocation is infeasible: remove or strengthen the inventory-deviation correction in the exact subset fallback, leaving LP-mixture decisions unchanged.
- Finalized candidates: `work/fallback_no_feedback.py`, `work/fallback_strong_feedback.py`. Full panel; seed 111; default 600-second timeout.
- Result `20261222T153104-78e1bce5-g19-fallback_no_feedback`: completed; mean cost 112243.29581866886.
- Result `20261222T153133-27f8e580-g19-fallback_strong_feedback`: completed; mean cost 112244.3297478273.
- Batch best: 112243.29581866886. Overall best: 112243.29581866886. Patience count: 0.
- Observation: this batch sets a new global best.
- Next action: continue to the next generation; inspect these results to choose the next change.

## Generation 20
- Motivation and finalized changes: Test the end-horizon release schedule: taper the optimistic stock budget over the final 100 or 1000 periods, versus the incumbent 500, to balance residual stock and shortage risk.
- Finalized candidates: `work/release_taper100.py`, `work/release_taper1000.py`. Full panel; seed 111; default 600-second timeout.
- Result `20261222T153238-7b126127-g20-release_taper100`: completed; mean cost 112244.3136062067.
- Result `20261222T153309-2c1a256e-g20-release_taper1000`: completed; mean cost 112244.63531903725.
- Batch best: 112244.3136062067. Overall best: 112243.29581866886. Patience count: 1.
- Observation: no candidate in this batch improves the prior global best; retain the incumbent.
- Next action: continue to the next generation; inspect these results to choose the next change.

## Generation 21
- Motivation and finalized changes: Check whether the improved multi-column, relaxed-budget, stock-balanced planner is limited by its five-round column-generation cap; allow up to fifteen rounds, keeping early convergence exit.
- Finalized candidates: `work/converged_multi_column.py`. Full panel; seed 111; default 600-second timeout.
- Result `20261222T153358-389539db-g21-converged_multi_column`: completed; mean cost 112243.29581866886.
- Batch best: 112243.29581866886. Overall best: 112243.29581866886. Patience count: 2.
- Observation: no candidate in this batch improves the prior global best; retain the incumbent.
- Next action: continue to the next generation; inspect these results to choose the next change.

## Generation 22
- Motivation and finalized changes: Test tighter LP numerical feasibility tolerances on per-period fractional stock capacities: primal/dual 1e-9 and IPM optimality 1e-10, to check whether numerical accuracy improves allocations.
- Finalized candidates: `work/tight_lp_tolerance.py`. Full panel; seed 111; default 600-second timeout.
- Result `20261222T153438-17577fbc-g22-tight_lp_tolerance`: completed; mean cost 112243.42237965977.
- Batch best: 112243.42237965977. Overall best: 112243.29581866886. Patience count: 3.
- Observation: no candidate in this batch improves the prior global best; retain the incumbent.
- Next action: stop and submit the best recorded full-panel snapshot.

## Final submission under revised stopping rule
- Final generation g22; stopping generations g20, g21, g22; patience 3/3. Total evaluations: 54.
- Selected `20261222T153104-78e1bce5-g19-fallback_no_feedback` with score 112243.295818668863, using all successful full-panel results.
- Reused existing evaluation; submit.py saved the snapshot. Final byte equality, SHA-256, and static validation passed. Independent stopping audit confirms this was the first eligible patience=3 boundary. No additional evaluation was run.
- final/REPORT.md supersedes the earlier g10 report. Task completed.
