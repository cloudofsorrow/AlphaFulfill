# Final report — resumed experiment

- Selected evaluation: `20261222T153104-78e1bce5-g19-fallback_no_feedback`.
- Training mean total cost: **112243.29581867**, full panel of 20 supplied instances, seed 111, default 600-second timeout.
- Baseline: 114407.25747737; improvement: **1.89145%**.
- Final generation: **g22**, 54 total evaluations across the entire run.
- Stopping generations: **g20, g21, g22**; each failed to strictly improve the prior overall best. Patience reached **3/3** only after the final batch completed.

## Reconciliation and stopping audit

Resumption reconciled all 33 saved evaluations in g01–g10, with no in-flight batch, and continued from g11. All prior results remain eligible. The earlier g10 discretionary-stop report is superseded by this report and the revised TASK.md. Generations through g15 were completed; the consecutive non-improvement counter was initialized to zero after g15 and counted from g16. Any strictly lower successful full-panel score reset it to zero. There was no discretionary early stop and no fixed generation cap. Candidate files were finalized and recorded before each batch, and completed results were saved before launching the next batch.

| Generation | Evaluations | Batch-best mean cost | New global best | Patience |
|---|---:|---:|---|---|
| g01 | 1 | 114407.25747737 | yes | not counted |
| g02 | 2 | 114000.18030007 | yes | not counted |
| g03 | 1 | 112596.96764142 | yes | not counted |
| g04 | 4 | 112350.97252524 | yes | not counted |
| g05 | 4 | 112301.39375159 | yes | not counted |
| g06 | 3 | 112261.96234228 | yes | not counted |
| g07 | 6 | 112260.29096941 | yes | not counted |
| g08 | 6 | 112264.77983215 | no | not counted |
| g09 | 3 | 112254.67176065 | yes | not counted |
| g10 | 3 | 112248.60832526 | yes | not counted |
| g11 | 2 | 112248.62079216 | no | not counted |
| g12 | 2 | 112248.51188232 | yes | not counted |
| g13 | 2 | 112247.87539051 | yes | not counted |
| g14 | 1 | 112247.94458524 | no | not counted |
| g15 | 2 | 112245.21879275 | yes | not counted |
| g16 | 2 | 112243.46047825 | yes | 0 |
| g17 | 2 | 112246.39009092 | no | 1 |
| g18 | 2 | 112246.06693065 | no | 2 |
| g19 | 2 | 112243.29581867 | yes | 0 |
| g20 | 2 | 112244.31360621 | no | 1 |
| g21 | 1 | 112243.29581867 | no | 2 |
| g22 | 1 | 112243.42237966 | no | 3 |

The final snapshot was selected across all successful full-panel results. Equal-cost candidates use measured runtime as a tie-breaker. Its existing evaluation result was reused; final submission did not launch another evaluation.

## Principal policy ideas

A rolling expected-demand LP assigns order-region demand to fulfillment plans. Column generation adds up to three beneficial facility-subset assignments per row per round, with a bounded round count and early convergence exit. The LP includes item shipping and per-facility box costs. A small inventory-budget release encourages use of remaining stock; it tapers near the horizon's end.

Online decisions follow the LP allocation proportions using deterministic accumulated credits. Stock-surplus feedback biases choices toward inventory above its planned trajectory. Replanning becomes more frequent near the horizon end and can also be triggered when a planned allocation becomes infeasible. Exact facility-subset minimization with dual inventory prices provides feasible recourse if the selected plan lacks stock. The source snapshot is authoritative for numerical settings.

## Validation and latency

The selected candidate completed the official 20-instance evaluation in 28.924 seconds. Mean dispatch time: 0.150705 ms; p95: 0.043559 ms; p99: 0.055859 ms; maximum: 94.623677 ms. Initialization and periodic LP solves create latency spikes despite fast typical calls.

All saved policy hashes were checked during reconciliation/finalization. The final policy passed static interface validation and was saved with submit.py. Its bytes and SHA-256 match the selected evaluator snapshot. See `exploration/evaluations/20261222T153104-78e1bce5-g19-fallback_no_feedback/` for the immutable snapshot, instance costs, and dispatch timing audit; `exploration/NOTES.md` for candidate motivations and per-generation outcomes; and `exploration/stopping_audit.json` for the independently reconstructed patience trace.

## Limitations and dependencies

Only the supplied training panel and seed 111 informed selection. Small gains may not generalize; no held-out or multi-seed claim is made. Fluid demand, the relaxed inventory budget, and capped column generation approximate a stochastic problem and do not guarantee online optimality. Facility-subset enumeration is exponential in facility count; the supplied panel has five facilities. Global policy state assumes one sequential instance stream per loaded module. Planning spikes matter for strict latency limits.

Dependencies: Python, NumPy 2.2.5, SciPy 1.15.3 with HiGHS linprog. The policy uses no file/network access, subprocesses, dynamic evaluation, or external artifacts; artifact is unused. The evaluator, task, environment, and input files were not edited.
