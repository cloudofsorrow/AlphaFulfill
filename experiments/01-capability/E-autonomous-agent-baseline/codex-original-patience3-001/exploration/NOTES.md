# Exploration log

Only supplied training instances are used. Full evaluations use seed 111 and the default 600-second cap. The system Python lacks NumPy; evaluations use `/DATA/disk0/xutianyi/conda_envs/fulfill/bin/python`.

## Generation 01
- Motivation: establish a meaningful immediate-cost baseline.
- Candidate: `work/greedy.py`. Enumerate all facility subsets; assign items to cheapest available facility within each subset and include box costs. This exactly minimizes current order cost.
- Batch finalized before launch; one full-panel evaluation, label `g01-greedy`.
- Results pending.
- Result: `20261213T135916-4bebeb3a-g01-greedy`, successful full panel, **114407.25747737379**. This establishes the baseline. Next: account for opportunity cost of inventory.

## Generation 02
- Motivation: cheap current allocations may exhaust stock useful to future multi-item orders.
- Candidates finalized: `work/dual_static.py`, `work/dual_dynamic.py`.
- Both solve the expected-demand box-coupled LP with SciPy HiGHS and use inventory dual prices in exact subset dispatch. Static solves once; dynamic resolves every 500 periods and adds stock-deviation feedback (coefficient 2).
- Full-panel labels: `g02-dual-static`, `g02-dual-dynamic`. Results pending.

- Generation 02 results: `20261213T135946-71a4f8c2-g02-dual-static` = 112807.31557295952; `20261213T135947-b4cbc9d7-g02-dual-dynamic` = **112406.4155652805**, both full-panel successes. Dynamic improves the baseline by 1.75%. Next: tune feedback and resolution frequency.

## Generation 03
- Motivation: balance inventory consumption without distorting the LP opportunity costs excessively.
- Finalized candidates: `work/gentle.py` (500-period updates, feedback .25), `work/medium.py` (500, .75), `work/frequent.py` (100, .75), `work/strong.py` (500, 5).
- Full-panel labels use `g03-` followed by the candidate name. Results pending.

- Generation 03 full-panel results:
  - `20261213T140019-19aa6a94-g03-gentle`: 112300.27045286089.
  - `20261213T140019-58566f9e-g03-frequent`: 112307.43340492761.
  - `20261213T140019-851f4c39-g03-strong`: 112668.31922601923.
  - `20261213T140019-e0b31119-g03-medium`: 112318.72657045655.
- Best: 112300.27045286089 (gentle), an improvement. Frequent updates alone do not justify the runtime increase.

## Generation 04
- Motivation: smaller corrections and inventory uncertainty buffers may improve consumption timing.
- Finalized candidates: `work/tiny.py` (.05 feedback), `work/light.py` (.1), `work/reserve.py` (.25 feedback, subtract .5 sqrt(stock) from LP capacity), `work/release.py` (.25 feedback, add .5 sqrt(stock) to LP capacity).
- All retain 500-period updates and use full-panel labels `g04-<name>`. Results pending.

- Generation 04 full-panel results:
  - `20261213T140143-55c14896-g04-tiny`: 112305.05621010638.
  - `20261213T140143-7ab23ade-g04-release`: 112306.43886282625.
  - `20261213T140143-97219425-g04-light`: 112301.25033927406.
  - `20261213T140143-bf2e938d-g04-reserve`: 112342.34261116495.
- Batch best 112301.25033927406; no improvement over generation 03. Buffers and smaller feedback provide no clear gain. Next: smooth LP marginal prices and refine end-of-horizon updates.

## Generation 05
- Motivation: LP prices can jump at capacity thresholds; averaging prices from nearby capacity states may approximate stochastic opportunity costs. More frequent updates near the horizon may avoid residual stock.
- Finalized candidates: `work/smooth.py` (average prices and flow rates at capacities plus/minus .75 sqrt(stock)); `work/adaptive.py` (update interval max(25,min(500,remaining//10))); `work/smooth_adaptive.py` (both).
- Full-panel labels `g05-<name>`. Results pending.

- Generation 05 full-panel results:
  - `20261213T140217-0e7b775f-g05-adaptive`: 112287.72391701797.
  - `20261213T140217-5b8c567d-g05-smooth_adaptive`: 112262.78723765459.
  - `20261213T140217-70e45dc8-g05-smooth`: 112286.43032205166.
- Best: 112262.78723765459, smooth adaptive, improvement. Both changes help together.
- Static diagnostic `work/lower_bounds.py` computes the expected-demand LP objective, with no policy simulation. Mean 111956.25602669685 (saved in `exploration/lower_bounds.json`). This is a bound on expected cost, not on the particular seed's realized cost; comparison suggests limited remaining headroom but does not establish a seed-specific optimality gap.

## Generation 06
- Motivation: assess smoothing sensitivity and whether feedback is still beneficial with smoother prices.
- Finalized candidates: `work/smooth_narrow.py` (capacity shocks ±.3 sqrt(stock)), `work/smooth_wide.py` (±1.5), `work/smooth_nofeedback.py` (±.75, zero feedback). All use adaptive updates.
- Full-panel labels `g06-<name>`. Results pending.

- Generation 06 full-panel results:
  - `20261213T140332-04456a30-g06-smooth_narrow`: 112270.45409647864.
  - `20261213T140332-67e9e919-g06-smooth_wide`: 112282.09606083471.
  - `20261213T140332-99a261a3-g06-smooth_nofeedback`: 112264.0106506492.
- Batch best 112264.0106506492; no improvement. Retain generation 05 smooth adaptive. It improves all 20 instances versus greedy (total boxes 223912 -> 220486; fallback units 15896 -> 14300).

## Generation 07
- Motivation: the 25-period minimum update interval can leave stale prices in the final periods.
- Finalized candidates: `work/terminal_fresh.py` (minimum interval 1), `work/terminal_fade.py` (prices taper linearly over final 100 periods), `work/terminal_fast.py` (minimum 1, maximum 250, remaining//20).
- Full-panel labels `g07-<name>`. Results pending. If no improvement, stop for diminishing returns after this additional structural test.

- Generation 07 full-panel results:
  - `20261213T140458-3d0f5390-g07-terminal_fast`: 112257.29617575856.
  - `20261213T140458-b6649a4f-g07-terminal_fade`: 112261.97340453253.
  - `20261213T140458-b7d3b689-g07-terminal_fresh`: 112260.82541482509.
- Batch best and overall best: **112257.29617575856**, terminal_fast. Improvement over generation 05: 5.49106189603.

## Historical g07 selection and stopping (superseded)
Stopped after generation 07 for diminishing returns: generation 06 did not improve, and generation 07 improved the mean by only 5.49106189603 (0.00489%) while increasing the winning runtime from 64.719 to 167.974 seconds. Feedback, capacity buffers, smoothing widths, update schedules, and terminal behavior have been explored. Further tuning on the single training seed is unlikely to deliver a material, reliable gain. This is the task-authorized early stopping option, not the generation-16 patience rule.
- Submitted 7 batches, 20 successful full-panel candidate evaluations; no failures or partial evaluations. Selected `20261213T140458-3d0f5390-g07-terminal_fast` using training results only. Copied the recorded snapshot unchanged to `final/policy.py`; report reuses this evaluation. No additional evaluation was launched.

## Continuation reconciliation
- Current TASK.md supersedes the historical discretionary g07 stop. Resume at g08; finish through g15; initialize patience to zero after g15; count from g16 and stop only after three consecutive non-improving completed batches.
- Reconciled all 20 inherited evaluations: g01=1, g02=2, g03=4, g04=4, g05=3, g06=3, g07=3. All are successful full panels with seed 111; no partial, failed, or in-flight evaluations.
- Verified all 20 snapshot hashes and copied training-input hashes, each 20-instance result mean against result.json and worker_result.json, and all evaluation IDs against this log. Details: exploration/reconciliation.json. Reused all results; no reruns.
- Incumbent remains 20261213T140458-3d0f5390-g07-terminal_fast, score 112257.29617575856. The old final report remains historical until final replacement.

## Generation 08

- Motivation: The faster g07 update schedule may change the useful strength of stock-deviation feedback.
- Previous incumbent: `20261213T140458-3d0f5390-g07-terminal_fast`, 112257.29617575856.
- All candidate code finalized before launch; full 20-instance panel, seed 111, 600-second cap per candidate.
- `work/g08_no_feedback.py`: Keep g07 terminal_fast and set feedback coefficient to 0.0. Label `g08-no_feedback`.
- `work/g08_feedback_half.py`: Keep g07 terminal_fast and set feedback coefficient to 0.5. Label `g08-feedback_half`.
- Batch manifest: `exploration/g08_batch.json`. Results pending.

- Generation 08 results:
  - `20261223T060913-91571973-g08-no_feedback`: completed, 112257.53358774858, 196.366 seconds, basic_20.
  - `20261223T060913-d0f8318a-g08-feedback_half`: completed, 112266.00880831927, 198.43 seconds, basic_20.
- Batch best: 112257.53358774858; no improvement. Overall best: 112257.29617575856.
- Post-g15 consecutive non-improvement count: 0 (counting starts at g16).
- Observation: zero feedback nearly ties g07 (+0.23741199 mean cost), while feedback 0.5 is worse (+8.71263256). Retain feedback 0.25. Next: g09 smoothing widths with equivalent zero-stock LP-column elimination.

## Generation 09
- Implementation note: factory candidates from g09 onward omit permanently zero-stock item/facility flow columns. This preserves the LP feasible flows and optimum, but degeneracy may change the selected dual solution; comparisons to the unpruned g07 policy therefore also include this implementation change.

- Motivation: Refine capacity smoothing under the faster schedule, and remove permanently zero-inventory flow columns (an equivalent LP reduction).
- Previous incumbent: `20261213T140458-3d0f5390-g07-terminal_fast`, 112257.29617575856.
- All candidate code finalized before launch; full 20-instance panel, seed 111, 600-second cap per candidate.
- `work/g09_width_half.py`: Smoothing width 0.5 sqrt(stock). Other settings inherited from the overall incumbent. Label `g09-width_half`.
- `work/g09_width_one.py`: Smoothing width 1.0 sqrt(stock). Other settings inherited from the overall incumbent. Label `g09-width_one`.
- Batch manifest: `exploration/g09_batch.json`. Results pending.

- Generation 09 results:
  - `20261223T061242-13205a95-g09-width_one`: completed, 112265.45389277286, 170.911 seconds, basic_20.
  - `20261223T061242-24236500-g09-width_half`: completed, 112262.45716374496, 170.186 seconds, basic_20.
- Batch best: 112262.45716374496; no improvement. Overall best: 112257.29617575856.
- Post-g15 consecutive non-improvement count: 0 (counting starts at g16).
- Observation: This batch does not improve the incumbent; retain the prior configuration. Next action: continue with the next completed-batch comparison.

## Generation 10

- Motivation: Conditional on the current order, only T-t-1 future periods remain; test eliminating the extra expected period.
- Previous incumbent: `20261213T140458-3d0f5390-g07-terminal_fast`, 112257.29617575856.
- All candidate code finalized before launch; full 20-instance panel, seed 111, 600-second cap per candidate.
- `work/g10_future_horizon.py`: Use max(0,T-t-1) in expected future demand; last-period opportunity cost vanishes. Other settings inherited from the overall incumbent. Label `g10-future_horizon`.
- Batch manifest: `exploration/g10_batch.json`. Results pending.

- Generation 10 results:
  - `20261223T061533-3bafc593-g10-future_horizon`: completed, 112259.9054061322, 171.532 seconds, basic_20.
- Batch best: 112259.9054061322; no improvement. Overall best: 112257.29617575856.
- Post-g15 consecutive non-improvement count: 0 (counting starts at g16).
- Observation: This batch does not improve the incumbent; retain the prior configuration. Next action: continue with the next completed-batch comparison.

## Generation 11

- Motivation: A unit is indivisible; a half-unit capacity shift may better approximate its finite marginal value than a derivative.
- Previous incumbent: `20261213T140458-3d0f5390-g07-terminal_fast`, 112257.29617575856.
- All candidate code finalized before launch; full 20-instance panel, seed 111, 600-second cap per candidate.
- `work/g11_midpoint_reserve.py`: Subtract half a unit before capacity smoothing. Other settings inherited from the overall incumbent. Label `g11-midpoint_reserve`.
- `work/g11_midpoint_release.py`: Add half a unit before capacity smoothing, testing the opposite bias. Other settings inherited from the overall incumbent. Label `g11-midpoint_release`.
- Batch manifest: `exploration/g11_batch.json`. Results pending.

- Generation 11 results:
  - `20261223T061825-6919516b-g11-midpoint_release`: completed, 112259.83497960497, 183.758 seconds, basic_20.
  - `20261223T061825-f9a43050-g11-midpoint_reserve`: completed, 112270.35112059442, 174.549 seconds, basic_20.
- Batch best: 112259.83497960497; no improvement. Overall best: 112257.29617575856.
- Post-g15 consecutive non-improvement count: 0 (counting starts at g16).
- Observation: This batch does not improve the incumbent; retain the prior configuration. Next action: continue with the next completed-batch comparison.

## Generation 12

- Motivation: Two simultaneous capacity shocks may poorly integrate nonsmooth LP prices; test more quadrature points and cross-facility variation.
- Previous incumbent: `20261213T140458-3d0f5390-g07-terminal_fast`, 112257.29617575856.
- All candidate code finalized before launch; full 20-instance panel, seed 111, 600-second cap per candidate.
- `work/g12_three_point.py`: Three-point quadrature with the same nominal variance. Other settings inherited from the overall incumbent. Label `g12-three_point`.
- `work/g12_mixed_shocks.py`: Average common and alternating-facility shocks. Other settings inherited from the overall incumbent. Label `g12-mixed_shocks`.
- Batch manifest: `exploration/g12_batch.json`. Results pending.

- Generation 12 results:
  - `20261223T062129-32f2d557-g12-three_point`: completed, 112251.36912439458, 254.055 seconds, basic_20.
  - `20261223T062129-de5051be-g12-mixed_shocks`: completed, 112255.96450509239, 337.487 seconds, basic_20.
- Batch best: 112251.36912439458; new overall best. Overall best: 112251.36912439458.
- Post-g15 consecutive non-improvement count: 0 (counting starts at g16).
- Observation: This batch improves the incumbent; carry its configuration forward. Next action: continue with the next completed-batch comparison.

## Generation 13

- Motivation: Remaining consumption is bounded by the arrival process; compare binomial variance corrections to sqrt(stock) smoothing.
- Previous incumbent: `20261223T062129-32f2d557-g12-three_point`, 112251.36912439458.
- All candidate code finalized before launch; full 20-instance panel, seed 111, 600-second cap per candidate.
- `work/g13_binomial_variance.py`: Variance proxy S*(1-min(S/remaining,1)). Other settings inherited from the overall incumbent. Label `g13-binomial_variance`.
- `work/g13_demand_variance.py`: Cap stock variance by remaining item-demand Bernoulli variance. Other settings inherited from the overall incumbent. Label `g13-demand_variance`.
- Batch manifest: `exploration/g13_batch.json`. Results pending.

- Generation 13 results:
  - `20261223T062706-123ca880-g13-binomial_variance`: completed, 112253.05031841919, 252.691 seconds, basic_20.
  - `20261223T062706-d0b7788b-g13-demand_variance`: completed, 112251.36508416773, 252.548 seconds, basic_20.
- Batch best: 112251.36508416773; new overall best. Overall best: 112251.36508416773.
- Post-g15 consecutive non-improvement count: 0 (counting starts at g16).
- Observation: This batch improves the incumbent; carry its configuration forward. Next action: continue with the next completed-batch comparison.

## Generation 14

- Motivation: The relaxed LP may systematically overprice or underprice discrete inventory; test a small global calibration.
- Previous incumbent: `20261223T062706-d0b7788b-g13-demand_variance`, 112251.36508416773.
- All candidate code finalized before launch; full 20-instance panel, seed 111, 600-second cap per candidate.
- `work/g14_prices_low.py`: Multiply inventory dual prices by 0.98. Other settings inherited from the overall incumbent. Label `g14-prices_low`.
- `work/g14_prices_high.py`: Multiply inventory dual prices by 1.02. Other settings inherited from the overall incumbent. Label `g14-prices_high`.
- Batch manifest: `exploration/g14_batch.json`. Results pending.

- Generation 14 results:
  - `20261223T063119-18e391b6-g14-prices_low`: completed, 112252.22859386801, 246.646 seconds, basic_20.
  - `20261223T063119-ceb7f81c-g14-prices_high`: completed, 112279.56683798651, 254.716 seconds, basic_20.
- Batch best: 112252.22859386801; no improvement. Overall best: 112251.36508416773.
- Post-g15 consecutive non-improvement count: 0 (counting starts at g16).
- Observation: This batch does not improve the incumbent; retain the prior configuration. Next action: continue with the next completed-batch comparison.

## Generation 15

- Motivation: Revisit update frequency after smoothing and conditional-horizon changes; finish this mandatory batch before starting patience.
- Previous incumbent: `20261223T062706-d0b7788b-g13-demand_variance`, 112251.36508416773.
- All candidate code finalized before launch; full 20-instance panel, seed 111, 600-second cap per candidate.
- `work/g15_updates_faster.py`: Update at max(1,min(125,remaining//30)). Other settings inherited from the overall incumbent. Label `g15-updates_faster`.
- `work/g15_updates_slower.py`: Update at max(1,min(500,remaining//10)). Other settings inherited from the overall incumbent. Label `g15-updates_slower`.
- Batch manifest: `exploration/g15_batch.json`. Results pending.

- Generation 15 results:
  - `20261223T063534-6e03314b-g15-updates_faster`: completed, 112252.54051872231, 375.16 seconds, basic_20.
  - `20261223T063534-f06faa45-g15-updates_slower`: completed, 112253.46098160087, 140.662 seconds, basic_20.
- Batch best: 112252.54051872231; no improvement. Overall best: 112251.36508416773.
- Post-g15 consecutive non-improvement count: 0 (counting starts at g16).
- Observation: This batch does not improve the incumbent; retain the prior configuration. Next action: continue with the next completed-batch comparison.

## Generation 16

- Motivation: Test whether a short terminal price taper releases inventory that fluid opportunity costs still reserve.
- Previous incumbent: `20261223T062706-d0b7788b-g13-demand_variance`, 112251.36508416773.
- All candidate code finalized before launch; full 20-instance panel, seed 111, 600-second cap per candidate.
- `work/g16_fade_short.py`: Taper penalties over the final short window. Other settings inherited from the overall incumbent. Label `g16-fade_short`.
- `work/g16_fade_long.py`: Taper penalties over the final longer window. Other settings inherited from the overall incumbent. Label `g16-fade_long`.
- Batch manifest: `exploration/g16_batch.json`. Results pending.

- Generation 16 results:
  - `20261223T064149-0ec1f873-g16-fade_short`: completed, 112250.79047717818, 251.74 seconds, basic_20.
  - `20261223T064149-a2270dab-g16-fade_long`: completed, 112252.42187503919, 253.105 seconds, basic_20.
- Batch best: 112250.79047717818; new overall best. Overall best: 112250.79047717818.
- Post-g15 consecutive non-improvement count: 0.
- Observation: This batch improves the incumbent; carry its configuration forward. Next action: continue with the next completed-batch comparison.

## Generation 17

- Motivation: Test substitution between facilities under differential capacity shocks.
- Previous incumbent: `20261223T064149-0ec1f873-g16-fade_short`, 112250.79047717818.
- All candidate code finalized before launch; full 20-instance panel, seed 111, 600-second cap per candidate.
- `work/g17_facility_shocks.py`: Use opposite shocks at alternating facilities. Other settings inherited from the overall incumbent. Label `g17-facility_shocks`.
- `work/g17_mixed_shocks.py`: Combine common and differential capacity shocks. Other settings inherited from the overall incumbent. Label `g17-mixed_shocks`.
- Batch manifest: `exploration/g17_batch.json`. Results pending.

- Generation 17 results:
  - `20261223T064602-633ce055-g17-mixed_shocks`: completed, 112263.31113991336, 331.851 seconds, basic_20.
  - `20261223T064602-a7f73534-g17-facility_shocks`: completed, 112263.95815290057, 170.356 seconds, basic_20.
- Batch best: 112263.31113991336; no improvement. Overall best: 112250.79047717818.
- Post-g15 consecutive non-improvement count: 1.
- Observation: This batch does not improve the incumbent; retain the prior configuration. Next action: continue with the next completed-batch comparison.

## Generation 18

- Motivation: Test giving additional weight to the unperturbed inventory state in the smoothed marginal values.
- Previous incumbent: `20261223T064149-0ec1f873-g16-fade_short`, 112250.79047717818.
- All candidate code finalized before launch; full 20-instance panel, seed 111, 600-second cap per candidate.
- `work/g18_center_quarter.py`: Blend 25% unperturbed LP prices into the current smoothing rule. Other settings inherited from the overall incumbent. Label `g18-center_quarter`.
- `work/g18_center_half.py`: Blend 50% unperturbed LP prices into the current smoothing rule. Other settings inherited from the overall incumbent. Label `g18-center_half`.
- Batch manifest: `exploration/g18_batch.json`. Results pending.

- Generation 18 results:
  - `20261223T065134-457d77ee-g18-center_quarter`: completed, 112250.13800558339, 330.963 seconds, basic_20.
  - `20261223T065134-e983a020-g18-center_half`: completed, 112252.89870836776, 331.469 seconds, basic_20.
- Batch best: 112250.13800558339; new overall best. Overall best: 112250.13800558339.
- Post-g15 consecutive non-improvement count: 0.
- Observation: This batch improves the incumbent; carry its configuration forward. Next action: continue with the next completed-batch comparison.

## Generation 19

- Motivation: Check whether stock-deviation feedback remains useful after the structural changes.
- Previous incumbent: `20261223T065134-457d77ee-g18-center_quarter`, 112250.13800558339.
- All candidate code finalized before launch; full 20-instance panel, seed 111, 600-second cap per candidate.
- `work/g19_feedback_down.py`: Reduce feedback locally. Other settings inherited from the overall incumbent. Label `g19-feedback_down`.
- `work/g19_feedback_up.py`: Increase feedback locally. Other settings inherited from the overall incumbent. Label `g19-feedback_up`.
- Batch manifest: `exploration/g19_batch.json`. Results pending.

- Generation 19 results:
  - `20261223T065706-2f2279a1-g19-feedback_down`: completed, 112248.68209733702, 334.362 seconds, basic_20.
  - `20261223T065706-3dff70e5-g19-feedback_up`: completed, 112252.52705095235, 333.621 seconds, basic_20.
- Batch best: 112248.68209733702; new overall best. Overall best: 112248.68209733702.
- Post-g15 consecutive non-improvement count: 0.
- Observation: This batch improves the incumbent; carry its configuration forward. Next action: continue with the next completed-batch comparison.

## Generation 20

- Motivation: Refine smoothing width around the current best policy.
- Previous incumbent: `20261223T065706-2f2279a1-g19-feedback_down`, 112248.68209733702.
- All candidate code finalized before launch; full 20-instance panel, seed 111, 600-second cap per candidate.
- `work/g20_width_down.py`: Narrow the current shock distribution. Other settings inherited from the overall incumbent. Label `g20-width_down`.
- `work/g20_width_up.py`: Widen the current shock distribution. Other settings inherited from the overall incumbent. Label `g20-width_up`.
- Batch manifest: `exploration/g20_batch.json`. Results pending.

- Generation 20 results:
  - `20261223T070240-5c6cf9da-g20-width_down`: completed, 112252.35953916071, 333.588 seconds, basic_20.
  - `20261223T070240-a0f8ff30-g20-width_up`: completed, 112252.11636036406, 335.388 seconds, basic_20.
- Batch best: 112252.11636036406; no improvement. Overall best: 112248.68209733702.
- Post-g15 consecutive non-improvement count: 1.
- Observation: This batch does not improve the incumbent; retain the prior configuration. Next action: continue with the next completed-batch comparison.

## Generation 21

- Motivation: Refine the finite-unit inventory correction around the incumbent.
- Previous incumbent: `20261223T065706-2f2279a1-g19-feedback_down`, 112248.68209733702.
- All candidate code finalized before launch; full 20-instance panel, seed 111, 600-second cap per candidate.
- `work/g21_bias_down.py`: Decrease the capacity shift. Other settings inherited from the overall incumbent. Label `g21-bias_down`.
- `work/g21_bias_up.py`: Increase the capacity shift. Other settings inherited from the overall incumbent. Label `g21-bias_up`.
- Batch manifest: `exploration/g21_batch.json`. Results pending.

- Generation 21 results:
  - `20261223T070816-56fca958-g21-bias_up`: completed, 112247.48631648035, 351.949 seconds, basic_20.
  - `20261223T070816-cb556a11-g21-bias_down`: completed, 112254.14471527623, 335.137 seconds, basic_20.
- Batch best: 112247.48631648035; new overall best. Overall best: 112247.48631648035.
- Post-g15 consecutive non-improvement count: 0.
- Observation: This batch improves the incumbent; carry its configuration forward. Next action: continue with the next completed-batch comparison.

## Generation 22

- Motivation: Test local sensitivity to dual-price calibration.
- Previous incumbent: `20261223T070816-56fca958-g21-bias_up`, 112247.48631648035.
- All candidate code finalized before launch; full 20-instance panel, seed 111, 600-second cap per candidate.
- `work/g22_scale_down.py`: Reduce dual-price scale locally. Other settings inherited from the overall incumbent. Label `g22-scale_down`.
- `work/g22_scale_up.py`: Increase dual-price scale locally. Other settings inherited from the overall incumbent. Label `g22-scale_up`.
- Batch manifest: `exploration/g22_batch.json`. Results pending.

- Generation 22 results:
  - `20261223T071408-afdc0c4b-g22-scale_up`: completed, 112266.45107247974, 351.746 seconds, basic_20.
  - `20261223T071408-b83b6bb9-g22-scale_down`: completed, 112248.38003992676, 350.934 seconds, basic_20.
- Batch best: 112248.38003992676; no improvement. Overall best: 112247.48631648035.
- Post-g15 consecutive non-improvement count: 1.
- Observation: This batch does not improve the incumbent; retain the prior configuration. Next action: continue with the next completed-batch comparison.

## Generation 23

- Motivation: Check update-schedule sensitivity around the incumbent.
- Previous incumbent: `20261223T070816-56fca958-g21-bias_up`, 112247.48631648035.
- All candidate code finalized before launch; full 20-instance panel, seed 111, 600-second cap per candidate.
- `work/g23_cadence_down.py`: Resolve less frequently near the horizon. Other settings inherited from the overall incumbent. Label `g23-cadence_down`.
- `work/g23_cadence_up.py`: Resolve more frequently near the horizon. Other settings inherited from the overall incumbent. Label `g23-cadence_up`.
- Batch manifest: `exploration/g23_batch.json`. Results pending.

- Generation 23 results:
  - `20261223T071959-ac3329f9-g23-cadence_up`: completed, 112248.95063573474, 409.19 seconds, basic_20.
  - `20261223T071959-cf96af2f-g23-cadence_down`: completed, 112251.42438114058, 299.461 seconds, basic_20.
- Batch best: 112248.95063573474; no improvement. Overall best: 112247.48631648035.
- Post-g15 consecutive non-improvement count: 2.
- Observation: This batch does not improve the incumbent; retain the prior configuration. Next action: continue with the next completed-batch comparison.

## Generation 24

- Motivation: Test whether a short terminal price taper releases inventory that fluid opportunity costs still reserve.
- Previous incumbent: `20261223T070816-56fca958-g21-bias_up`, 112247.48631648035.
- All candidate code finalized before launch; full 20-instance panel, seed 111, 600-second cap per candidate.
- `work/g24_fade_short.py`: Taper penalties over the final short window. Other settings inherited from the overall incumbent. Label `g24-fade_short`.
- `work/g24_fade_long.py`: Taper penalties over the final longer window. Other settings inherited from the overall incumbent. Label `g24-fade_long`.
- Batch manifest: `exploration/g24_batch.json`. Results pending.

- Generation 24 results:
  - `20261223T072649-a6355c23-g24-fade_long`: completed, 112249.60127385333, 349.722 seconds, basic_20.
  - `20261223T072649-b8a8d852-g24-fade_short`: completed, 112247.14844270989, 352.004 seconds, basic_20.
- Batch best: 112247.14844270989; new overall best. Overall best: 112247.14844270989.
- Post-g15 consecutive non-improvement count: 0.
- Observation: This batch improves the incumbent; carry its configuration forward. Next action: continue with the next completed-batch comparison.

## Generation 25

- Motivation: Test substitution between facilities under differential capacity shocks.
- Previous incumbent: `20261223T072649-b8a8d852-g24-fade_short`, 112247.14844270989.
- All candidate code finalized before launch; full 20-instance panel, seed 111, 600-second cap per candidate.
- `work/g25_facility_shocks.py`: Use opposite shocks at alternating facilities. Other settings inherited from the overall incumbent. Label `g25-facility_shocks`.
- `work/g25_mixed_shocks.py`: Combine common and differential capacity shocks. Other settings inherited from the overall incumbent. Label `g25-mixed_shocks`.
- Batch manifest: `exploration/g25_batch.json`. Results pending.

- Generation 25 results:
  - `20261223T073241-4b441602-g25-facility_shocks`: completed, 112260.87204203995, 177.034 seconds, basic_20.
  - `20261223T073241-737ee3a7-g25-mixed_shocks`: completed, 112259.41739278442, 347.172 seconds, basic_20.
- Batch best: 112259.41739278442; no improvement. Overall best: 112247.14844270989.
- Post-g15 consecutive non-improvement count: 1.
- Observation: This batch does not improve the incumbent; retain the prior configuration. Next action: continue with the next completed-batch comparison.

## Generation 26

- Motivation: Test giving additional weight to the unperturbed inventory state in the smoothed marginal values.
- Previous incumbent: `20261223T072649-b8a8d852-g24-fade_short`, 112247.14844270989.
- All candidate code finalized before launch; full 20-instance panel, seed 111, 600-second cap per candidate.
- `work/g26_center_quarter.py`: Blend 25% unperturbed LP prices into the current smoothing rule. Other settings inherited from the overall incumbent. Label `g26-center_quarter`.
- `work/g26_center_half.py`: Blend 50% unperturbed LP prices into the current smoothing rule. Other settings inherited from the overall incumbent. Label `g26-center_half`.
- Batch manifest: `exploration/g26_batch.json`. Results pending.

- Generation 26 results:
  - `20261223T073828-1f7567ec-g26-center_half`: completed, 112249.2857434679, 433.895 seconds, basic_20.
  - `20261223T073828-fd96765d-g26-center_quarter`: completed, 112246.97331935665, 436.846 seconds, basic_20.
- Batch best: 112246.97331935665; new overall best. Overall best: 112246.97331935665.
- Post-g15 consecutive non-improvement count: 0.
- Observation: This batch improves the incumbent; carry its configuration forward. Next action: continue with the next completed-batch comparison.

## Generation 27

- Motivation: Check whether stock-deviation feedback remains useful after the structural changes.
- Previous incumbent: `20261223T073828-fd96765d-g26-center_quarter`, 112246.97331935665.
- All candidate code finalized before launch; full 20-instance panel, seed 111, 600-second cap per candidate.
- `work/g27_feedback_down.py`: Reduce feedback locally. Other settings inherited from the overall incumbent. Label `g27-feedback_down`.
- `work/g27_feedback_up.py`: Increase feedback locally. Other settings inherited from the overall incumbent. Label `g27-feedback_up`.
- Batch manifest: `exploration/g27_batch.json`. Results pending.

- Generation 27 results:
  - `20261223T074545-35a6027f-g27-feedback_down`: completed, 112248.28567055965, 443.968 seconds, basic_20.
  - `20261223T074545-96a6a5f5-g27-feedback_up`: completed, 112249.11583022359, 441.099 seconds, basic_20.
- Batch best: 112248.28567055965; no improvement. Overall best: 112246.97331935665.
- Post-g15 consecutive non-improvement count: 1.
- Observation: This batch does not improve the incumbent; retain the prior configuration. Next action: continue with the next completed-batch comparison.

## Generation 28

- Motivation: Refine smoothing width around the current best policy.
- Previous incumbent: `20261223T073828-fd96765d-g26-center_quarter`, 112246.97331935665.
- All candidate code finalized before launch; full 20-instance panel, seed 111, 600-second cap per candidate.
- `work/g28_width_down.py`: Narrow the current shock distribution. Other settings inherited from the overall incumbent. Label `g28-width_down`.
- `work/g28_width_up.py`: Widen the current shock distribution. Other settings inherited from the overall incumbent. Label `g28-width_up`.
- Batch manifest: `exploration/g28_batch.json`. Results pending.

- Generation 28 results:
  - `20261223T075309-60c2cee9-g28-width_down`: completed, 112249.80822341223, 443.88 seconds, basic_20.
  - `20261223T075309-de396f4e-g28-width_up`: completed, 112247.2682526719, 438.232 seconds, basic_20.
- Batch best: 112247.2682526719; no improvement. Overall best: 112246.97331935665.
- Post-g15 consecutive non-improvement count: 2.
- Observation: This batch does not improve the incumbent; retain the prior configuration. Next action: continue with the next completed-batch comparison.

## Generation 29

- Motivation: Refine the finite-unit inventory correction around the incumbent.
- Previous incumbent: `20261223T073828-fd96765d-g26-center_quarter`, 112246.97331935665.
- All candidate code finalized before launch; full 20-instance panel, seed 111, 600-second cap per candidate.
- `work/g29_bias_down.py`: Decrease the capacity shift. Other settings inherited from the overall incumbent. Label `g29-bias_down`.
- `work/g29_bias_up.py`: Increase the capacity shift. Other settings inherited from the overall incumbent. Label `g29-bias_up`.
- Batch manifest: `exploration/g29_batch.json`. Results pending.

- Generation 29 results:
  - `20261223T080033-b03efeb9-g29-bias_up`: completed, 112247.59377538037, 440.863 seconds, basic_20.
  - `20261223T080033-f6c03874-g29-bias_down`: completed, 112248.06232977647, 435.899 seconds, basic_20.
- Batch best: 112247.59377538037; no improvement. Overall best: 112246.97331935665.
- Post-g15 consecutive non-improvement count: 3.
- Observation: This batch does not improve the incumbent; retain the prior configuration. Next action: finalize the best saved successful full-panel result; the stopping rule is met.

## Final continuation selection and stopping
- Final batch: g29. Stopping generations: g27, g28, g29; three consecutive non-improvements after the mandatory g15 boundary.
- Selected `20261223T073828-fd96765d-g26-center_quarter` with full-panel score **112246.97331935665** from all 63 saved evaluations.
- Copied its snapshot byte-for-byte to final/policy.py and reused its result in final/REPORT.md. No selection or evaluation on held-out data.
- Final audit: exploration/final_audit.json. Verified saved scores and hashes, batch boundaries, stopping counter, and unchanged protected inputs.
