import json
from pathlib import Path
records=[]
for p in sorted(Path('exploration/evaluations').glob('*/result.json')):
 r=json.loads(p.read_text())
 assert r['status']=='completed' and r['panel']=='basic_20' and r['timeout_seconds']==600
 r['directory']=p.parent
 records.append(r)
records.sort(key=lambda r:(r['mean_cost'],r['elapsed_seconds']))
best=records[0]
a=json.loads((best['directory']/'dispatch_audit.json').read_text())
baseline=next(r for r in records if r['label']=='g01-greedy')['mean_cost']
groups={}
for r in records:
 g=int(r['label'][1:3]); groups.setdefault(g,[]).append(r)
assert len(groups)<=20
rows=[]
for g,rs in sorted(groups.items()):
 b=min(rs,key=lambda r:r['mean_cost'])
 rows.append(f"| {g:02d} | {len(rs)} | {b['label']} | {b['mean_cost']:.6f} |")
report=f'''# Final experiment report

Selected evaluation: `{best['evaluation_id']}`  
Training mean total cost: **{best['mean_cost']:.8f}** across all 20 supplied instances, simulation seed 111.  
Greedy baseline: {baseline:.8f}; reduction **{(baseline-best['mean_cost'])/baseline*100:.4f}%** ({baseline-best['mean_cost']:.4f} cost units).

## Policy

The selected policy solves an inventory-constrained expected-demand LP, using column generation to add split-shipment allocations. It chooses feasible per-order assignments by tracking deterministic credits for each allocation in the LP mixture. If a planned assignment is out of stock, exact facility-subset optimization with inventory opportunity prices provides a feasible alternative. Planning becomes more frequent as the horizon ends. All decisions use only static instance data, current stock and elapsed time.

The LP includes whole-order allocations initially, then adds allocations with negative reduced cost. Its column-generation cap is 5 rounds per planning call. Fixed box costs are included once per used facility. Allocation-table construction scans only positive LP variables.

## Validation and latency

The chosen snapshot completed the official full-panel evaluator within its default 600-second limit. Evaluation runtime was {best['elapsed_seconds']:.3f} seconds. The evaluator validated the policy interface and recorded all 20 instance results. Dispatch mean: {a['mean_dispatch_ms_per_order']:.6f} ms/order; p95: {a['p95_ms']:.6f} ms; p99: {a['p99_ms']:.6f} ms; maximum: {a['max_ms']:.6f} ms. These measurements include planning calls; initial and periodic LP solves create latency spikes.

## Exploration and stopping

Submitted **{len(groups)} generations / {len(records)} full-panel evaluations**, with no debug-only runs. Every batch was finalized and logged before launch; each finished before the next began. The baseline batch counts toward the budget. The selected result is reused without another evaluation. Selection uses training results only; equal-cost snapshots favor the faster recorded implementation.

Stopped after generation 10: structural alternatives, feedback strengths, risk buffers, terminal release and planning schedules were tested. Recent cost gains were very small (about 0.012% from generation 6 to the final best), and further tuning on this single-seed panel is unlikely to yield a meaningful, reliable gain. This is the task's permitted discretionary early stop, not the generation-16 patience rule.

| Generation | Evaluations | Best candidate | Mean cost |
|---|---:|---|---:|
'''+ '\n'.join(rows)+'''

## Limitations and dependencies

Evidence is limited to the supplied training panel and seed 111; there is no held-out or multi-seed generalization claim. The fluid LP approximates stochastic demand and caps column-generation rounds, so it does not guarantee globally optimal online decisions. Facility-subset search scales exponentially in the number of facilities; these instances have five. Initialization and replanning latency may matter in a strict real-time service even when typical calls are fast. Global planning state assumes one sequential instance stream per loaded policy.

Runtime dependencies: Python, NumPy (tested 2.2.5), SciPy (tested 1.15.3, HiGHS `linprog`). No files, networks, subprocesses or external artifacts are accessed by the policy. `artifact` is unused. The evaluator, task, environment and input data were not edited.

See `exploration/NOTES.md` for motivations and observations and the selected evaluation directory for the immutable policy snapshot, individual instance results and dispatch audit. `final/policy.py` is saved through `submit.py` and must match that snapshot byte for byte.
'''
Path('final/REPORT.md').write_text(report)
print(best['evaluation_id'])
print('Score',best['mean_cost'],'mean_ms',a['mean_dispatch_ms_per_order'],'p99_ms',a['p99_ms'],'max_ms',a['max_ms'])
