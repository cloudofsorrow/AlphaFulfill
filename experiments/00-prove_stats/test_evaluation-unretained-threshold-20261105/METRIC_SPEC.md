# Per-generation test-best drop rate

For each generation `t=1...T`, choose the lowest-test-cost individual newly generated in that generation among training-screened candidates. Count one drop if that individual is absent from the survivor population in the **same generation's completed checkpoint**. The denominator is all evolution rounds; initialization generation 0 is excluded. This is not a comparison with the terminal population.

| Model and run | Confirmed drops / total rounds | Drop-rate bounds | Rounds with test candidate and survivor checkpoint |
|---|---:|---:|---:|
| GPT-5.5, `gpt-5-5-two-stage-002` | 4/17 | 23.53%–35.29% | 15/17 |
| GPT-6.1-sol, `two-stage-001` (Nov 3) | 5/17 | 29.41% | 17/17 |

Historical candidates are screened using training cost no worse than the worst terminal-population training cost; final-population members are always tested. Rounds with no candidate passing the screen remain in the denominator and are unknown, not assumed to be retained or dropped. Thus GPT-5.5 has two unknown rounds and a bounded rate; GPT-6.1-sol has all 17 rounds observed. Survivor populations are reconstructed from generation-complete checkpoints and preserved parent-branch event logs.

Reported runs are the latest completed run for each model. The newer GPT-6.1-sol run from Nov 5 is still evolving and is excluded because it has no terminal population. No results are averaged across runs.

Test panel: `basic_081`, `basic_090`, `basic_100`; seeds `111`, `202`, `303`. Each individual's score averages seeds within instances, then averages the three instances.

See `generation_best_retention_summary.md` and `generation_best_retention_by_round.csv`. Regenerate with `finalize_generation_best_retention.py`, passing one `--run-dir` per selected completed run.
