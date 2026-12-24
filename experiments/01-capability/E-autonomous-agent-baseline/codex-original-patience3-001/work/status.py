import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]
rs=[json.loads(p.read_text()) for p in (root/'exploration/evaluations').glob('*/result.json')]
g=max(int(r['label'].split('-')[0][1:]) for r in rs)
for r in sorted(rs,key=lambda r:r['label']):
    if r['label'].startswith(f'g{g:02}-'):
        p=root/'exploration/evaluations'/r['evaluation_id']/'instances.json'
        rows=json.loads(p.read_text()) if p.exists() else []
        print(r['label'],r['status'],f'{len(rows)}/20',r.get('mean_cost','pending'))
best=min((r for r in rs if r['status']=='completed' and r['panel']=='basic_20'),key=lambda r:r['mean_cost'])
print('Best:',best['evaluation_id'],best['mean_cost'])
