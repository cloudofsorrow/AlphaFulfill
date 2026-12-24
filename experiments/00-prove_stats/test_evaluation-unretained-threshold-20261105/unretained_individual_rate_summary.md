# Two-stage unretained-individual rate

Definition: numerator counts non-final historical individuals whose test cost beats the worst (highest-cost) member of the final population. Denominator counts every archived individual in the run. Historical candidates are screened by training cost: only candidates no worse than the worst final-population training cost are tested, while the final population is always tested. Thus this is a conservative rate over the full process population.

Only the newest run per model is included, selected by `summary.json` modification time. Selected runs: gpt-5.5: `/DATA/disk0/xutianyi/projects/AlphaFulfill/results/02-design/R-two-stage-search/medium-gpt55-two-stage-free-2x2-20261029/runs/gpt-5-5-two-stage-002`; gpt-6.1-sol: `/DATA/disk0/xutianyi/projects/AlphaFulfill/results/02-design/R-two-stage-search/gpt61-sol-stream-paired-20261103/two-stage-001`.

Excluded unfinished runs: `/DATA/disk0/xutianyi/projects/AlphaFulfill/results/02-design/R-two-stage-search/gpt61-sol-stream-two-stage-init12-api100-20261105/two-stage-001`.
Costs use basic_081, basic_090, basic_100, averaged over seeds 111, 202, 303.

| Model | Better unselected / all process | Rate | Better unselected / all unselected | Rate among unselected | Eligible history tested / total |
|---|---:|---:|---:|---:|---:|
| gpt-5.5 | 37 / 352 | 10.5114% | 37 / 342 | 10.8187% | 38 / 38 |
| gpt-6.1-sol | 110 / 198 | 55.5556% | 110 / 187 | 58.8235% | 113 / 113 |
