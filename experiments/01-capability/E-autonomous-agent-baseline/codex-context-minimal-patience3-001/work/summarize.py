import json
from pathlib import Path
for p in sorted(Path('exploration/evaluations').glob('*')):
 r=json.loads((p/'result.json').read_text())
 if r['status']=='completed':
  a=json.loads((p/'dispatch_audit.json').read_text())
  print(r['label'],r['evaluation_id'],round(r['mean_cost'],6), 'ms mean/p99/max',*[round(a[k],4) for k in ['mean_dispatch_ms_per_order','p99_ms','max_ms']])
 else: print(r['label'],r['status'])
