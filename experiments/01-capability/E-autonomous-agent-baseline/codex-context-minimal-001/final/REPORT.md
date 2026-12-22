# Final experiment report

Selected evaluation: `20261217T074502-b731aa97-g10-fair_adaptive_dense`  
Training mean total cost: **112248.60832526** across all 20 supplied instances, simulation seed 111.  
Greedy baseline: 114407.25747737; reduction **1.8868%** (2158.6492 cost units).

## Policy

The selected policy solves an inventory-constrained expected-demand LP, using column generation to add split-shipment allocations. It chooses feasible per-order assignments by tracking deterministic credits for each allocation in the LP mixture. If a planned assignment is out of stock, exact facility-subset optimization with inventory opportunity prices provides a feasible alternative. Planning becomes more frequent as the horizon ends: the interval is max(25, min(500, remaining_periods // 10)). All decisions use only static instance data, current stock and elapsed time.

The LP includes whole-order allocations initially, then adds allocations with negative reduced cost. Its column-generation cap is 5 rounds per planning call. Fixed box costs are included once per used facility. Allocation-table construction scans only positive LP variables.

## Validation and latency

The chosen snapshot completed the official full-panel evaluator within its default 600-second limit. Evaluation runtime was 23.903 seconds. The evaluator validated the policy interface and recorded all 20 instance results. Dispatch mean: 0.123676 ms/order; p95: 0.013633 ms; p99: 0.020189 ms; maximum: 95.102341 ms. These measurements include planning calls; initial and periodic LP solves create latency spikes.

## Exploration and stopping

Submitted **10 generations / 33 full-panel evaluations**, with no debug-only runs. Every batch was finalized and logged before launch; each finished before the next began. The baseline batch counts toward the budget. The selected result is reused without another evaluation. Selection uses training results only; equal-cost snapshots favor the faster recorded implementation.

Stopped after generation 10: structural alternatives, feedback strengths, risk buffers, terminal release and planning schedules were tested. Recent cost gains were very small (about 0.012% from generation 6 to the final best), and further tuning on this single-seed panel is unlikely to yield a meaningful, reliable gain. This is the task's permitted discretionary early stop, not the generation-16 patience rule.

| Generation | Evaluations | Best candidate | Mean cost |
|---|---:|---|---:|
| 01 | 1 | g01-greedy | 114407.257477 |
| 02 | 2 | g02-feedback | 114000.180300 |
| 03 | 1 | g03-column-generation | 112596.967641 |
| 04 | 4 | g04-cg_fast | 112350.972525 |
| 05 | 4 | g05-online1 | 112301.393752 |
| 06 | 3 | g06-mix100 | 112261.962342 |
| 07 | 6 | g07-fair100 | 112260.290969 |
| 08 | 6 | g08-mix_release | 112264.779832 |
| 09 | 3 | g09-fair_adaptive | 112254.671761 |
| 10 | 3 | g10-fair_adaptive_dense | 112248.608325 |

## Limitations and dependencies

Evidence is limited to the supplied training panel and seed 111; there is no held-out or multi-seed generalization claim. The fluid LP approximates stochastic demand and caps column-generation rounds, so it does not guarantee globally optimal online decisions. Facility-subset search scales exponentially in the number of facilities; these instances have five. Initialization and replanning latency may matter in a strict real-time service even when typical calls are fast. Global planning state assumes one sequential instance stream per loaded policy.

Runtime dependencies: Python, NumPy (tested 2.2.5), SciPy (tested 1.15.3, HiGHS `linprog`). No files, networks, subprocesses or external artifacts are accessed by the policy. `artifact` is unused. The evaluator, task, environment and input data were not edited.

See `exploration/NOTES.md` for motivations and observations and the selected evaluation directory for the immutable policy snapshot, individual instance results and dispatch audit. `final/policy.py` is saved through `submit.py` and must match that snapshot byte for byte.
