# Per-generation test-best retention

For each evolution generation, select the lowest test-cost newly generated individual among the training-screened candidates. Count one event if this individual is absent from that generation's completed survivor checkpoint. The denominator is every evolution round in the run. Initial generation 0 is excluded.
Historical candidates pass the training-cost screen only when their training cost is no worse than the worst final-population training cost; all final members are evaluated. A round with no tested candidate or no survivor checkpoint remains in the denominator as unknown; the table shows bounds for the drop rate.

| Model | Generation best dropped / total rounds | Drop-rate bounds | Tested rounds |
|---|---:|---:|---:|
| gpt-5.5 | 4 / 17 | 23.53%–35.29% | 15 / 17 |
| gpt-6.1-sol | 5 / 17 | 29.41%–29.41% | 17 / 17 |
