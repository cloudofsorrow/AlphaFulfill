from pathlib import Path
import json, hashlib
root=Path('.')
records=[]
for p in sorted(Path('exploration/evaluations').glob('*/result.json')):
 r=json.loads(p.read_text());r['directory']=p.parent;records.append(r)
assert all(r['status']=='completed' and r['panel']=='basic_20' for r in records)
best=min(records,key=lambda r:r['mean_cost'])
baseline=next(r for r in records if r['label']=='g01-greedy')
generations=sorted(set(r['label'].split('-')[0] for r in records))
assert len(generations)<=20
code=(best['directory']/'policy.py').read_bytes()
Path('final/policy.py').write_bytes(code)
assert hashlib.sha256(code).hexdigest()==best['policy_sha256']
improvement=100*(1-best['mean_cost']/baseline['mean_cost'])
rows=json.loads((best['directory']/'instances.json').read_text())
base_rows=json.loads((baseline['directory']/'instances.json').read_text())
count=sum(a['cost']<b['cost'] for a,b in zip(rows,base_rows))
lines=['# Final submission','',f"Selected evaluation: `{best['evaluation_id']}`.",f"Training mean cost: **{best['mean_cost']:.11f}** across all 20 supplied instances, seed 111.",f"Baseline: {baseline['mean_cost']:.11f}; reduction: **{improvement:.4f}%**. Improved {count}/20 instances.",f"Selected full-panel runtime: {best['elapsed_seconds']} seconds, within the 600-second limit.",'','## Method','',
'The policy constructs a sparse expected-demand linear program with item-demand equalities, facility/item inventory capacities, and box variables that dominate each item flow. Inventory dual values act as opportunity costs. It averages prices from two capacity scenarios, offset by ±0.75 times the square root of remaining stock, and tracks expected consumption with a small feedback correction. Prices are recomputed throughout the horizon, increasingly often near its end. For each arriving order, all 31 nonempty facility subsets are considered, including box costs; unavailable inventory is excluded. The cheapest adjusted-cost assignment is returned.',
'','The complete policy is `policy.py`, copied byte-for-byte from the selected evaluation snapshot. It does not read files, use the network, mutate `inst`, or use future arrivals. Per-instance module state stores the LP matrices, prices, and consumption targets.','',
'## Evaluation history','', '| Generation | Candidates | Best full-panel mean cost |','| --- | ---: | ---: |']
for gen in generations:
 rr=[r for r in records if r['label'].startswith(gen+'-')]
 lines.append(f"| {gen} | {len(rr)} | {min(r['mean_cost'] for r in rr):.11f} |")
lines+=['',f"Submitted **{len(generations)} batches**, comprising {len(records)} full-panel evaluations; no partial/debug evaluations. All candidates were finalized and logged before their batch started; each batch completed before the next started. Selection uses only recorded training results. The selected result is reused without a new evaluation.", '', 'STOP_REASON', '',
'## Limitations and dependencies','',
'Only the supplied training panel and its fixed evaluation seed were used. Improvements may not generalize to different instances or seeds. The expected-demand LP relaxes stochastic demand and integer box decisions; smoothing and feedback are heuristics. Facility-subset enumeration grows exponentially with the number of facilities, though there are only five in this panel.', '',
'The mean expected-demand LP bound is 111956.25602669685. This is a diagnostic bound on expected performance, not a lower bound for the realized seed-111 sample, so no sample-specific optimality gap is claimed.', '',
'Dependencies: Python 3.10+, NumPy, and SciPy (`optimize.linprog` with HiGHS and sparse matrices). No COPT solver license is required by the policy. Evaluations used `/DATA/disk0/xutianyi/conda_envs/fulfill/bin/python`.', '',
'Full audit trail: `../exploration/NOTES.md` and `../exploration/evaluations/`. Static LP diagnostics are in `../exploration/lower_bounds.json`.', '']
Path('final/REPORT.md').write_text('\n'.join(lines))
print(best['evaluation_id'],best['mean_cost'],len(generations),len(records),improvement)
