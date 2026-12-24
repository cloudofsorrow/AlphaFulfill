import json, hashlib, subprocess, sys
from pathlib import Path
import numpy, scipy
sys.path.insert(0,str(Path.cwd()))
from environment.validation import _extract_and_validate

def eligible(r):
 return r['status']=='completed' and r['panel']=='basic_20' and r['seed']==111 and r['timeout_seconds']==600
rs=[json.loads(p.read_text()) for p in sorted(Path('exploration/evaluations').glob('*/result.json'))]
assert all(r['status']!='running' for r in rs)
groups={}
for r in rs:
 groups.setdefault(int(r['label'][1:3]),[]).append(r)
 p=Path('exploration/evaluations')/r['evaluation_id']/'policy.py'
 assert hashlib.sha256(p.read_bytes()).hexdigest()==r['policy_sha256']
assert sorted(groups)==list(range(1,max(groups)+1))
best=float('inf'); streak=0; audit=[]; triggers=[]
for g,rr in sorted(groups.items()):
 score=min((r['mean_cost'] for r in rr if eligible(r)),default=float('inf'))
 improved=score<best
 streak=0 if g<=15 or improved else streak+1
 best=min(best,score)
 audit.append({'generation':g,'evaluations':len(rr),'best_score':score,'improved':improved,'patience':streak})
 if g>=18 and streak>=3: triggers.append(g)
last=max(groups)
assert triggers==[last], 'Stopping condition must first become true at the final completed batch'
state=json.loads(Path('exploration/resume_state.json').read_text())
assert state['stop'] and state['last_generation']==last and state['non_improvement_streak']==3
chosen=min((r for r in rs if eligible(r)),key=lambda r:(r['mean_cost'],r['elapsed_seconds']))
assert chosen['evaluation_id']==state['best_evaluation_id']
eid=chosen['evaluation_id']; directory=Path('exploration/evaluations')/eid
code=(directory/'policy.py').read_text()
valid,error=_extract_and_validate(code,required_name='dispatch',required_args=['q','j','S','rng','artifact','t','T'],required_markers=[],max_helpers=None,allowed_imports=None)
assert valid is not None,error
subprocess.run([sys.executable,'submit.py',eid],check=True)
assert Path('final/policy.py').read_bytes()==(directory/'policy.py').read_bytes()
assert hashlib.sha256(Path('final/policy.py').read_bytes()).hexdigest()==chosen['policy_sha256']
lat=json.loads((directory/'dispatch_audit.json').read_text())
baseline=min(r['mean_cost'] for r in groups[1] if eligible(r))
stopping=list(range(last-2,last+1))
table='\n'.join(f"| g{x['generation']:02d} | {x['evaluations']} | {x['best_score']:.8f} | {'yes' if x['improved'] else 'no'} | {x['patience'] if x['generation']>=16 else 'not counted'} |" for x in audit)
report=f'''# Final report — resumed experiment

- Selected evaluation: `{eid}`.
- Training mean total cost: **{chosen['mean_cost']:.8f}**, full panel of 20 supplied instances, seed 111, default 600-second timeout.
- Baseline: {baseline:.8f}; improvement: **{100*(baseline-chosen['mean_cost'])/baseline:.5f}%**.
- Final generation: **g{last:02d}**, {len(rs)} total evaluations across the entire run.
- Stopping generations: **{', '.join(f'g{g:02d}' for g in stopping)}**; each failed to strictly improve the prior overall best. Patience reached **3/3** only after the final batch completed.

## Reconciliation and stopping audit

Resumption reconciled all 33 saved evaluations in g01–g10, with no in-flight batch, and continued from g11. All prior results remain eligible. The earlier g10 discretionary-stop report is superseded by this report and the revised TASK.md. Generations through g15 were completed; the consecutive non-improvement counter was initialized to zero after g15 and counted from g16. Any strictly lower successful full-panel score reset it to zero. There was no discretionary early stop and no fixed generation cap. Candidate files were finalized and recorded before each batch, and completed results were saved before launching the next batch.

| Generation | Evaluations | Batch-best mean cost | New global best | Patience |
|---|---:|---:|---|---|
{table}

The final snapshot was selected across all successful full-panel results. Equal-cost candidates use measured runtime as a tie-breaker. Its existing evaluation result was reused; final submission did not launch another evaluation.

## Principal policy ideas

A rolling expected-demand LP assigns order-region demand to fulfillment plans. Column generation adds up to three beneficial facility-subset assignments per row per round, with a bounded round count and early convergence exit. The LP includes item shipping and per-facility box costs. A small inventory-budget release encourages use of remaining stock; it tapers near the horizon's end.

Online decisions follow the LP allocation proportions using deterministic accumulated credits. Stock-surplus feedback biases choices toward inventory above its planned trajectory. Replanning becomes more frequent near the horizon end and can also be triggered when a planned allocation becomes infeasible. Exact facility-subset minimization with dual inventory prices provides feasible recourse if the selected plan lacks stock. The source snapshot is authoritative for numerical settings.

## Validation and latency

The selected candidate completed the official 20-instance evaluation in {chosen['elapsed_seconds']:.3f} seconds. Mean dispatch time: {lat['mean_dispatch_ms_per_order']:.6f} ms; p95: {lat['p95_ms']:.6f} ms; p99: {lat['p99_ms']:.6f} ms; maximum: {lat['max_ms']:.6f} ms. Initialization and periodic LP solves create latency spikes despite fast typical calls.

All saved policy hashes were checked during reconciliation/finalization. The final policy passed static interface validation and was saved with submit.py. Its bytes and SHA-256 match the selected evaluator snapshot. See `exploration/evaluations/{eid}/` for the immutable snapshot, instance costs, and dispatch timing audit; `exploration/NOTES.md` for candidate motivations and per-generation outcomes; and `exploration/stopping_audit.json` for the independently reconstructed patience trace.

## Limitations and dependencies

Only the supplied training panel and seed 111 informed selection. Small gains may not generalize; no held-out or multi-seed claim is made. Fluid demand, the relaxed inventory budget, and capped column generation approximate a stochastic problem and do not guarantee online optimality. Facility-subset enumeration is exponential in facility count; the supplied panel has five facilities. Global policy state assumes one sequential instance stream per loaded module. Planning spikes matter for strict latency limits.

Dependencies: Python, NumPy {numpy.__version__}, SciPy {scipy.__version__} with HiGHS linprog. The policy uses no file/network access, subprocesses, dynamic evaluation, or external artifacts; artifact is unused. The evaluator, task, environment, and input files were not edited.
'''
Path('final/REPORT.md').write_text(report)
Path('exploration/stopping_audit.json').write_text(json.dumps({'generations':audit,'stopping_generations':stopping,'selected_evaluation_id':eid,'policy_sha256':chosen['policy_sha256']},indent=2)+'\n')
with Path('exploration/NOTES.md').open('a') as f:
 f.write(f'\n## Final submission under revised stopping rule\n- Final generation g{last:02d}; stopping generations '+', '.join(f'g{g:02d}' for g in stopping)+f'; patience 3/3. Total evaluations: {len(rs)}.\n- Selected `{eid}` with score {chosen["mean_cost"]:.12f}, using all successful full-panel results.\n- Reused existing evaluation; submit.py saved the snapshot. Final byte equality, SHA-256, and static validation passed. Independent stopping audit confirms this was the first eligible patience=3 boundary. No additional evaluation was run.\n- final/REPORT.md supersedes the earlier g10 report. Task completed.\n')
print(json.dumps({'evaluation_id':eid,'score':chosen['mean_cost'],'final_generation':last,'stopping_generations':stopping,'evaluations':len(rs),'snapshot_verified':True},indent=2))
