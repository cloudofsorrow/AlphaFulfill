import argparse, json, hashlib, subprocess, sys
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument('generation',type=int); p.add_argument('motivation'); p.add_argument('candidates',nargs='+'); a=p.parse_args()
root=Path.cwd(); notes=root/'exploration/NOTES.md'
def records():
 return [json.loads(p.read_text()) for p in sorted((root/'exploration/evaluations').glob('*/result.json'))]
old=records()
assert all(r['status']!='running' for r in old)
assert max(int(r['label'][1:3]) for r in old)+1==a.generation
for r in old:
 path=root/'exploration/evaluations'/r['evaluation_id']/'policy.py'
 assert hashlib.sha256(path.read_bytes()).hexdigest()==r['policy_sha256']
files=[Path(f) for f in a.candidates]
assert all(f.exists() for f in files)
snapshots={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
with notes.open('a') as f:
 f.write(f'\n## Generation {a.generation:02d}\n- Motivation and finalized changes: {a.motivation}\n- Finalized candidates: '+', '.join('`'+str(f)+'`' for f in files)+'. Full panel; seed 111; default 600-second timeout.\n')
for f in files:
 assert hashlib.sha256(f.read_bytes()).hexdigest()==snapshots[str(f)]
 subprocess.run([sys.executable,'evaluate.py',str(f),'--label',f'g{a.generation:02d}-{f.stem}'],check=False)
allr=records(); batch=[r for r in allr if int(r['label'][1:3])==a.generation]
assert len(batch)==len(files) and all(r['status']!='running' for r in batch)
def good(r): return r['status']=='completed' and r['panel']=='basic_20' and r['timeout_seconds']==600 and r['seed']==111
best=float('inf'); streak=0; bygen={}
for r in allr: bygen.setdefault(int(r['label'][1:3]),[]).append(r)
for g,rs in sorted(bygen.items()):
 score=min((r['mean_cost'] for r in rs if good(r)),default=float('inf'))
 improved=score<best
 if g<=15: streak=0
 else: streak=0 if improved else streak+1
 best=min(best,score)
winner=min((r for r in allr if good(r)),key=lambda r:(r['mean_cost'],r['elapsed_seconds']))
state={'last_generation':a.generation,'non_improvement_streak':streak,'stop':a.generation>=18 and streak>=3,'best_evaluation_id':winner['evaluation_id'],'best_score':winner['mean_cost'],'evaluations':len(allr),'batch_results':[{k:r.get(k) for k in ['evaluation_id','status','mean_cost']} for r in batch]}
(root/'exploration/resume_state.json').write_text(json.dumps(state,indent=2)+'\n')
with notes.open('a') as f:
 for r in batch: f.write(f"- Result `{r['evaluation_id']}`: {r['status']}; mean cost {r.get('mean_cost')}.\n")
 f.write(f"- Batch best: {min((r['mean_cost'] for r in batch if good(r)),default=None)}. Overall best: {best}. Patience count: {streak}"+(' (counting starts at g16)' if a.generation<=15 else '')+'.\n')
 f.write('- Observation: '+('this batch sets a new global best.' if min((r['mean_cost'] for r in batch if good(r)),default=float('inf')) < min((r['mean_cost'] for r in old if good(r)),default=float('inf')) else 'no candidate in this batch improves the prior global best; retain the incumbent.')+'\n')
 f.write('- Next action: '+('stop and submit the best recorded full-panel snapshot.' if state['stop'] else 'continue to the next generation; inspect these results to choose the next change.')+'\n')
print(json.dumps(state,indent=2),flush=True)
