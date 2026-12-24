# Static optimization diagnostic only: no policy simulation or candidate scoring.
import sys,runpy,json
from pathlib import Path
sys.path.insert(0,str(Path('environment').resolve()))
from static.src.scenarios.jasin_sinha import Instance
import numpy as np
rows=[]
for p in sorted(Path('data/train').glob('basic_*')):
 inst=Instance.load(p)
 g=runpy.run_path('work/gentle.py',init_globals={'inst':inst})
 rhs=np.zeros(g['row']);rhs[:(g['K']-1)*g['I']]=inst.S[1:].ravel()
 r=g['linprog'](g['objective'],A_ub=g['A'],b_ub=rhs,A_eq=g['E'],b_eq=g['demands']*inst.T,bounds=(0,None),method='highs')
 rows.append({'instance':p.name,'expected_demand_lp_bound':r.fun})
Path('exploration/lower_bounds.json').write_text(json.dumps(rows,indent=2)+'\n')
print('Expected-demand LP bound mean:',np.mean([r['expected_demand_lp_bound'] for r in rows]))
