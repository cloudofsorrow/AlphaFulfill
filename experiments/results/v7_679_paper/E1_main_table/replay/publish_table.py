import argparse
import csv
import io
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from run_benchmark import ARCHIVE, ARRIVAL_SEEDS, LABELS, METHODS, PANELS, ROOT, atomic_json, instance_name

SUMMARY_DEST = ROOT/'main_table_appended.md'
RAW_DEST = ROOT/'main_table_appended_seed_results.csv'
FIELDS = ('algorithm_id','panel','instance','arrival_seed','status','source','total_cost','dlp_cost',
          'regret_vs_dlp','arrivals','units','offline_presolve_s','offline_build_s','offline_total_s',
          'online_dispatch_s','online_cpu_s','online_ms_per_order','simulator_wall_s','elapsed_wall_s')


def row_key(record):
    return record['algorithm_id'],record['panel'],record['instance'],int(record['arrival_seed'])


def local_results():
    records={}
    for path in (ROOT/'raw').glob('*.json'):
        row=json.loads(path.read_text())
        key=row_key(row)
        assert key not in records, key
        row['status']='ok'
        records[key]=row
    return records


def bounds_data():
    bounds={}
    for path in (ROOT/'bounds').glob('*.json'):
        row=json.loads(path.read_text())
        key=(row['panel'],row['instance'])
        assert key not in bounds and row['cost']>0
        bounds[key]=row['cost']
    assert set(bounds)=={(p,instance_name(path)) for p,paths in PANELS.items() for path in paths}
    return bounds


def ppo_rows(bounds):
    inst_by_seed={int(path.name.rsplit('_s',1)[1]):path.name for path in PANELS['E1']}
    with (ARCHIVE/'blackbox/seed_results.csv').open(newline='') as handle:
        for row in csv.DictReader(handle):
            if row['algorithm_id']!='ppo_g12':
                continue
            name=inst_by_seed[int(row['instance_seed'])]
            cost,ratio=float(row['cost']),float(row['regret_vs_dlp'])
            assert math.isclose(cost/bounds['E1',name],ratio,rel_tol=1e-10)
            ms=float(row['dispatch_ms_per_order'])
            arrivals=int(row['n_arrivals'])
            yield dict(algorithm_id='ppo_g12',panel='E1',instance=name,arrival_seed=int(row['arrival_seed']),
                       status='ok',source='historical_E1_archive',total_cost=cost,arrivals=arrivals,
                       online_ms_per_order=ms,online_dispatch_s=ms*arrivals/1000)


def expected_status(algorithm,panel):
    if algorithm=='ppo_g12' and panel!='E1':
        return 'missing_original_inference'
    if algorithm=='hdpo_h3' and panel in ('high','max'):
        return 'checkpoint_input_dim_mismatch'
    return 'ok'


def paired_grid(records):
    bounds=bounds_data()
    archival={row_key(row):row for row in ppo_rows(bounds)}
    assert len(archival)==50
    assert not (records.keys() & archival.keys())
    records={**records,**archival}
    counts=defaultdict(list)
    paired={}
    all_rows=[]
    keys=set()
    for m in METHODS:
        for panel,paths in PANELS.items():
            status=expected_status(m,panel)
            for path in paths:
                for seed in ARRIVAL_SEEDS:
                    instance=instance_name(path)
                    key=m,panel,instance,seed
                    keys.add(key)
                    row=records.get(key)
                    if status=='ok':
                        if row is None:
                            counts[m,panel].append(seed)
                            continue
                        arrivals=row['arrivals']
                        pair=(panel,instance,seed)
                        if pair not in paired:
                            paired[pair]=(arrivals,row.get('units'))
                        else:
                            ref_arrivals,ref_units=paired[pair]
                            assert arrivals==ref_arrivals
                            if row.get('units') is not None and ref_units is not None:
                                assert row['units']==ref_units
                        assert row['online_ms_per_order']>0 and row['total_cost']>0
                        if row['source']=='local_benchmark':
                            assert row['offline_total_s']>=0 and row['elapsed_wall_s']>=row['online_dispatch_s']
                    else:
                        assert row is None, (key,row)
                        row=dict(algorithm_id=m,panel=panel,instance=instance,arrival_seed=seed,
                                 status=status,source='')
                    row['dlp_cost']=bounds[panel,instance]
                    if status=='ok':
                        row['regret_vs_dlp']=row['total_cost']/row['dlp_cost']
                    all_rows.append(row)
    assert set(records)<=keys
    assert not counts, {key:len(values) for key,values in counts.items()}
    assert len(all_rows)==len(METHODS)*200 and len(paired)==200
    return all_rows


def render(all_rows):
    grouped=defaultdict(list)
    for row in all_rows:
        if row['status']=='ok':
            grouped[row['algorithm_id'],row['panel']].append(row)
    panels=tuple(PANELS)
    titles=('E1','Basic','High','Max')
    headings=['策略']+[f'Regret · {p}' for p in titles]+[f'在线 · {p}' for p in titles]
    body=['# 主表补充实验', '',
          'Basic 使用 `basic_081–085`，E1 使用 canonical 实例 `41001–41005`，High 和 Max 分别使用 `scale-5x10` 下各自编号 `081–085` 的实例。每个面板使用同一组 10 条配对到货流，所以每个完整单元格包含 50 条轨迹。', '',
          'Regret 是逐轨迹 `Cost / DLP` 的算术平均。在线耗时以毫秒/单计，先用每条轨迹的 `dispatch` 墙钟时间除以实际订单数，再取平均。在线重求解计入 `dispatch`。本地计时在共享服务器上以并行方式测得，求解器使用单线程。', '',
          '| '+' | '.join(headings)+' |',
          '| '+' | '.join(['---']+['---:']*8)+' |']
    summary={}
    for m in METHODS:
        vals=[LABELS[m]]
        s={}
        for field,fmt in (('regret_vs_dlp','.6f'),('online_ms_per_order','.4f')):
            for p in panels:
                rows=grouped[m,p]
                if rows:
                    assert len(rows)==50
                    val=fmean(r[field] for r in rows)
                    vals.append(format(val,fmt)+('†' if m=='ppo_g12' else ''))
                    s.setdefault(p,{'n_runs':len(rows)})[field]=val
                else:
                    assert expected_status(m,p)!='ok'
                    vals.append('—')
        summary[m]=s
        body.append('| '+' | '.join(vals)+' |')
    body.extend(['','到货 seed 为 `147, 505, 973, 1681, 2857, 4697, 5508, 6827, 8388, 9672`。','',
                 'HDPO-H3 checkpoint 的输入层依赖 20 个商品。High 和 Max 分别有 60 和 200 个商品，原模型加载时维度不匹配。PPO-G12 的原始推理源码缺失。† 为 E1 存档中的原始 50 条配对结果及其历史在线计时。','',
                 '逐轨迹明细含离线预求解、构建和总计时。可复用的离线准备在每个策略和实例上测一次，并在对应的到货流记录中沿用。 [逐轨迹结果](main_table_appended_seed_results.csv)',''])
    return '\n'.join(body),summary


def verify_archive():
    source = ARCHIVE/'raw/main_table_appended_seed_results.csv'
    with source.open(newline='') as handle:
        records = list(csv.DictReader(handle))
    expected_keys = {(m, p, instance_name(path), seed)
                     for m in METHODS for p, paths in PANELS.items()
                     for path in paths for seed in ARRIVAL_SEEDS}
    assert len(records) == len(expected_keys) and {row_key(r) for r in records} == expected_keys
    bounds = {(row['panel'], row['instance']): row['cost'] for row in
              json.loads(Path(__file__).with_name('dlp_bounds.json').read_text())}
    arrivals = {}
    complete = []
    for row in records:
        m, p, instance, seed = row_key(row)
        assert row['status'] == expected_status(m, p)
        bound = float(row['dlp_cost'])
        assert math.isclose(bound, bounds[p, instance], rel_tol=1e-12)
        if row['status'] != 'ok':
            continue
        n = int(row['arrivals'])
        assert n == arrivals.setdefault((p, instance, seed), n)
        for field in ('total_cost','regret_vs_dlp','online_dispatch_s','online_ms_per_order'):
            row[field] = float(row[field])
        assert math.isclose(row['regret_vs_dlp'], row['total_cost']/bound, rel_tol=1e-12)
        assert math.isclose(row['online_ms_per_order'], row['online_dispatch_s']*1000/n, rel_tol=1e-12)
        complete.append(row)
    markdown,_ = render(complete)
    table = ARCHIVE/'tables/main_table_appended_78_260.md'
    if not table.is_file():
        table = ARCHIVE/'tables/main_table_appended.md'
    table_rows = lambda text: [line for line in text.splitlines() if line.startswith('| ')]
    assert table_rows(markdown) == table_rows(table.read_text())
    print(f"{len(records)} rows, {len(complete)} completed trajectories, {len(arrivals)} paired arrivals.")
    print("DLP ratios, online dispatch times and all published table cells match.")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--publish',action='store_true')
    parser.add_argument('--verify-archive',action='store_true')
    opts=parser.parse_args()
    if opts.verify_archive:
        verify_archive()
        return
    records=local_results()
    counts=defaultdict(int)
    for m,p,_,_ in records:
        counts[p,m]+=1
    for p in PANELS:
        print(p,' '.join(f'{m}:{counts[p,m]}' for m in METHODS),flush=True)
    if not opts.publish:
        return
    rows=paired_grid(records)
    markdown,summary=render(rows)
    buffer=io.StringIO(newline='')
    writer=csv.DictWriter(buffer,FIELDS)
    writer.writeheader()
    writer.writerows(rows)
    for path,payload in ((RAW_DEST,buffer.getvalue()),(SUMMARY_DEST,markdown)):
        if path.exists():
            assert path.read_bytes()==payload.encode(),f'existing deliverable differs {path}'
        else:
            with path.open('x',encoding='utf-8',newline='') as handle:
                handle.write(payload)
    atomic_json(ROOT/'summary.json',summary)
    print(len(rows),'grid rows',sum(r['status']=='ok' for r in rows),'available')
    print(SUMMARY_DEST)
    print(RAW_DEST)


if __name__=='__main__':
    main()
