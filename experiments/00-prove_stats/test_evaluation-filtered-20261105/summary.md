# T2–T3 test evaluation

- Fixed reference threshold (`myopic_js`, mean over 3 sampled instances and configured seeds): **118520.2070**.
- Locked sample candidates: 258 (258 complete; 0 missing).
- Extra cached candidates reused from the earlier full-filter pass: 50; total rows in the test-cost table: 308.
- Candidate sample: all last-archived-population members plus up to 5 non-member eligible candidates with lowest training cost; this is a descriptive subsample, so Q(B) is an observed lower bound and the best-cost curve is the best among evaluated candidates, not the full archive.
- Retention is estimated only over sampled, train-eligible candidates with complete costs; it is not the exact all-candidate R statistic.
- Completed run-level evaluation batches: 29.
- Per-candidate costs are averaged over seeds within each instance, then equally across the three instances.
- Q(B) uses independent run trajectories as its denominator. The archive-level candidate screen limits inference to policies whose training cost was no worse than that run's worst final survivor.

## Per-model top-five candidate averages

See `model_top5_summary.csv`; within each run up to five strongest historical eligible candidates are averaged separately from the final population; run averages are reported without pooling candidates as independent runs.

## Retention

Reconstructed eligible retention rounds: 9. See `retention_rounds.csv` and `t2_test_summary.csv`; numerator and denominator are explicit. The denominator excludes rounds lacking test costs for either retained or discarded screened candidates.

## Best historical candidate absent from the final population

See `unretained_best_summary.csv`. A run counts as an unretained event when a tested, training-eligible historical candidate has lower test cost than every tested final-population member. Runs with no tested non-final historical candidate are marked not evaluable, not as zero events. This is a sampled estimate, not an archive-wide rate.

## Fixed-budget results

See `fixed_budget_discovery.csv` for Q_A(B), Q_W(B), actual numerator/denominator, and best test cost at each API-call budget.
