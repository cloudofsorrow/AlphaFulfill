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
