import argparse
import csv
import hashlib
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import sys
import time
import warnings

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))

import scipy.optimize
from experiments.v7_679_paper.config import ARRIVAL_SEEDS, E1_DIR
from experiments.v7_679_paper.evaluation import prepare_algorithm, stable_policy_seed
from static.src.base_algorithm.jasin_sinha.dlp import solve_dlp
from static.src.base_algorithm.jasin_sinha.simulator import simulate
from static.src.evolve_v7.artifacts import DEFAULT_MAX_ARTIFACT_BYTES
from static.src.evolve_v7.interface import make_dispatcher, run_presolve
from static.src.scenarios.jasin_sinha import Instance

ROOT = Path(os.environ.get("ALPHAFULFILL_SUPPLEMENT_WORK_DIR", "supplement-replay")).resolve()
RUNS = REPO / 'experiments'
STATIC = REPO / 'static'
AGENTS = RUNS / '01-capability/E-autonomous-agent-baseline'
ASTRA = RUNS / '02-design/LLM_expert_loop/reverse_astra_deepseek-001'
ARCHIVE = RUNS / 'results/v7_679_paper/E1_main_table'
HDPO_CHECKPOINT = STATIC / 'data/models/hdpo_fc/run_h3/checkpoint_best.pt'
NUMBERS = range(81, 86)
AGENT_FILES = {
    'codex': AGENTS / 'codex-autonomous-evolve/final/policy.py',
    'codex_minimal': AGENTS / 'codex-context-minimal-001/final/policy.py',
    'kimi': AGENTS / 'kimi-K3.1-Pro-high/final/policy.py',
}
V7_DIRS = {
    'astra_00513': ASTRA / 'runs/astra-deepseek-001/individuals/00513',
    'astra_00053': ASTRA / 'runs/astra-deepseek-001/individuals/00053',
    'v7_00679': STATIC / 'src/base_algorithm/our_method_e1',
}
BASELINES = ('amil_nu_0', 'zhao_myopic', 'dpfc', 'myopic_js', 'hdpo_h3')
METHODS = ('codex', 'codex_minimal', 'astra_00513', 'v7_00679', 'astra_00053', 'kimi', *BASELINES, 'ppo_g12')
LABELS = {
    'codex': 'Codex（g07）',
    'codex_minimal': 'Codex Minimal（业务情境引导，g10）',
    'astra_00513': 'Astra + DeepSeek（00513）',
    'v7_00679': 'AlphaFulfill V7（00679）',
    'astra_00053': 'Astra 无专家（00053）',
    'kimi': 'Kimi Code K3.1 Pro High',
    'amil_nu_0': 'Amil（ν=0）',
    'zhao_myopic': 'Zhao-Myopic',
    'dpfc': 'DPFC',
    'myopic_js': 'Myopic-JS',
    'hdpo_h3': 'HDPO-H3',
    'ppo_g12': 'PPO-G12',
}
EXPECTED = {
    AGENT_FILES['codex_minimal']: 'd7e574693b1c8eb84ad05b608a20c5b658c00f58e56225e44e3f825f536eff7c',
    AGENT_FILES['codex']: '9d4c843faa2673b0d5bf36e6d0345713ed5284388cd79211ebec042a8a578886',
    AGENT_FILES['kimi']: '50b26b2c76e986544abcb9b7515ca0afc34aede0cd1b145e96a55a744b44b696',
    V7_DIRS['astra_00513'] / 'presolve.py': '7636aff4db69b619d02e7406a611b3403ae5c4955cf6cbee315a0dc3342b0cdc',
    V7_DIRS['astra_00513'] / 'dispatch.py': '4d39ac79544cb1c423d68316f1df6a8b8c220bf1821f21ec202e9aea08dcc8fc',
    V7_DIRS['astra_00053'] / 'presolve.py': 'f682c14d902069b1c1cb253241643cdb3be1a4f53ee3ce1f68a76b28ecd9845a',
    V7_DIRS['astra_00053'] / 'dispatch.py': '69d1904e23e1a97601aba6de0da694ff92a945eaa73070b48042bc97cf7825a5',
}
def historical_scale_path(tier, number):
    path = STATIC/'data/instances/scale-5x10'/tier/f'{tier}_{number:03d}'
    archived = path.with_name(path.name + '_old')
    return archived if archived.is_dir() else path


def instance_name(path):
    return path.name.removesuffix('_old')


MANIFEST = json.loads((E1_DIR/'manifest.json').read_text())
PANELS = {
    'E1': tuple(REPO/entry['path'] for entry in MANIFEST['instances']),
    'basic': tuple(STATIC/'data/instances/basic_test20'/f'basic_{n:03d}' for n in NUMBERS),
    **{tier: tuple(historical_scale_path(tier,n) for n in NUMBERS)
       for tier in ('high','max')},
}
LOCKED_CODES = {m:(None,path.read_text()) for m,path in AGENT_FILES.items()}
LOCKED_CODES.update({m:tuple((p/f'{stage}.py').read_text() for stage in ('presolve','dispatch'))
                     for m,p in V7_DIRS.items()})
ORIGINAL_LINPROG = scipy.optimize.linprog
HDPO_FACTORY = None


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path,value):
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value,allow_nan=False)+'\n')
    os.replace(tmp,path)


def metadata():
    for path, digest in EXPECTED.items():
        assert sha(path) == digest, path
    protocol = {
        'seeds': ARRIVAL_SEEDS,
        'panels': {p:[{'path':str(x.relative_to(REPO)), 'files':{name:sha(x/name) for name in ('meta.json','arrays.npz')}}
                      for x in paths] for p,paths in PANELS.items()},
        'policies': {m:{str(x.relative_to(REPO)):sha(x) for x in sources} for m,sources in
                     {**{m:[x] for m,x in AGENT_FILES.items()},
                      **{m:[x/'presolve.py',x/'dispatch.py'] for m,x in V7_DIRS.items()},
                      'hdpo_h3':[HDPO_CHECKPOINT,STATIC/'src/base_algorithm/hdpo_fc/policy_hdpo.py',
                                 STATIC/'src/base_algorithm/hdpo_fc/model_gnn.py'],
                      **{m:[STATIC/'src/base_algorithm/benchmark.py',
                            *sorted((STATIC/'src/base_algorithm'/d).glob('*.py'))]
                         for m,d in [('amil_nu_0','amil_makhdoumi_wei'),('zhao_myopic','zhao_wang_xin'),
                                     ('dpfc','jasin_sinha'),('myopic_js','jasin_sinha')]}}.items()},
        'simulator_sha256':sha(STATIC/'src/base_algorithm/jasin_sinha/simulator.py'),
        'timing':{'online':'wall seconds inside dispatch', 'offline':'presolve and dispatcher build',
                  'unit':'mean of per-trajectory milliseconds per order','parallel':True,'solver_threads':1},
    }
    path=ROOT/'protocol.json'
    if path.exists():
        assert json.loads(json.dumps(protocol))==json.loads(path.read_text()),'protocol changed'
    else:
        atomic_json(path,protocol)


def single_thread_lp(*args,**kwargs):
    options=dict(kwargs.get('options') or {})
    options.setdefault('threads',1)
    kwargs['options']=options
    return ORIGINAL_LINPROG(*args,**kwargs)


def set_worker_solver():
    scipy.optimize.linprog=single_thread_lp
    warnings.filterwarnings('ignore',message='Unrecognized options detected:.*threads')


def hdpo_factory():
    global HDPO_FACTORY
    if HDPO_FACTORY is None:
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        from static.src.base_algorithm.hdpo_fc.policy_hdpo import make_hdpo_policy
        HDPO_FACTORY=make_hdpo_policy
    return HDPO_FACTORY


def prepare(m,inst):
    if m in LOCKED_CODES:
        code,dispatch = LOCKED_CODES[m]
        if code is None:
            return lambda: make_dispatcher(dispatch,inst,None),0.0
        start=time.perf_counter()
        pre=run_presolve(code,inst,max_artifact_bytes=DEFAULT_MAX_ARTIFACT_BYTES)
        if not pre.ok:
            raise RuntimeError(pre.error)
        return lambda: make_dispatcher(dispatch,inst,pre.artifact),time.perf_counter()-start
    if m=='hdpo_h3':
        build=hdpo_factory()
        return lambda: build(inst,checkpoint_path=str(HDPO_CHECKPOINT)),0.0
    start=time.perf_counter()
    dispatcher=prepare_algorithm(m,inst,solver_threads=1).dispatcher
    return lambda:dispatcher,time.perf_counter()-start


def evaluate(panel,path,m,seeds):
    idir = ROOT/'raw'
    inst=Instance.load(path)
    set_worker_solver()
    build, presolve_sec = prepare(m,inst)
    for seed in seeds:
        outfile=idir/f'{panel}-{instance_name(path)}-{m}-{seed}.json'
        if outfile.exists():
            continue
        progress=ROOT/'progress'/outfile.name
        start = time.perf_counter()
        fn = build()
        build_sec=time.perf_counter()-start
        dispatch_ns=0
        cpu_ns=0
        next_report=0
        start=time.perf_counter()

        def timed(q,j,S,rng,t):
            nonlocal dispatch_ns,cpu_ns,next_report
            if m in AGENT_FILES and t >= next_report:
                atomic_json(progress,{'period':t,'wall_s':time.perf_counter()-start,'pid':os.getpid()})
                next_report=t+500
            cpu_start=time.thread_time_ns()
            call_start=time.perf_counter_ns()
            assignment=fn(q,j,S,rng,t)
            dispatch_ns+=time.perf_counter_ns()-call_start
            cpu_ns+=time.thread_time_ns()-cpu_start
            return assignment

        sim=simulate(inst,timed,policy_name=m,pass_period=True,record_orders=True,
                     arrival_seed=seed,policy_seed=stable_policy_seed(seed,m))
        sim_sec=time.perf_counter()-start
        if not math.isfinite(sim.total_cost) or not sim.n_arrivals:
            raise ValueError('invalid simulation output')
        record = dict(panel=panel,instance=instance_name(path),arrival_seed=seed,algorithm_id=m,
                      total_cost=float(sim.total_cost),arrivals=sim.n_arrivals,units=sim.n_units,
                      offline_presolve_s=presolve_sec,offline_build_s=build_sec,
                      offline_total_s=presolve_sec+build_sec,online_dispatch_s=dispatch_ns/1e9,
                      online_cpu_s=cpu_ns/1e9,online_ms_per_order=dispatch_ns/(sim.n_arrivals*1e6),
                      simulator_wall_s=sim_sec,elapsed_wall_s=presolve_sec+build_sec+sim_sec,
                      source='local_benchmark')
        atomic_json(outfile,record)
        if m in AGENT_FILES:
            atomic_json(progress,{'period':int(inst.T),'wall_s':sim_sec,'pid':os.getpid()})
    return len(seeds)


def calculate_dlp(panel,path):
    dest=ROOT/'bounds'/f'{panel}-{instance_name(path)}.json'
    if not dest.exists():
        inst=Instance.load(path)
        solution=solve_dlp(inst,threads=1,output_flag=0)
        if solution.status!='optimal' or not math.isfinite(solution.optimal_cost) or solution.optimal_cost<=0:
            raise ValueError(f'DLP failed for {path}, status {solution.status}')
        atomic_json(dest,{'panel':panel,'instance':instance_name(path),'cost':solution.optimal_cost,
                          'seconds':solution.solve_time})
    return 1


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('group',choices=('bounds','max-agents','other-agents','non-agents'))
    parser.add_argument('--workers',type=int,required=True)
    parser.add_argument('--algorithms',nargs='+',choices=METHODS[:-1])
    args=parser.parse_args()
    for sub in ('raw','bounds','progress'):
        (ROOT/sub).mkdir(exist_ok=True)
    metadata()
    if args.group=='bounds':
        fn=calculate_dlp
        tasks=[(panel,path) for panel,paths in PANELS.items() for path in paths]
    else:
        fn=evaluate
        if args.group.endswith('-agents') and args.group!='non-agents':
            panels=('max',) if args.group=='max-agents' else ('high','E1','basic')
            chosen=args.algorithms or tuple(AGENT_FILES)
            tasks=[(panel,path,m,(seed,)) for panel in panels for seed in ARRIVAL_SEEDS
                   for path in PANELS[panel] for m in chosen]
        else:
            chosen=args.algorithms or (*V7_DIRS,*BASELINES)
            tasks=[(panel,path,m,ARRIVAL_SEEDS) for panel in ('max','high','E1','basic')
                   for m in chosen for path in PANELS[panel]
                   if not (m == 'hdpo_h3' and panel in ('high', 'max'))]
        tasks=[(p, path, m, seeds) for p,path,m,ss in tasks if (seeds:=tuple(
            s for s in ss if not (ROOT/'raw'/f'{p}-{instance_name(path)}-{m}-{s}.json').exists()))]
    print(f'{args.group} scheduling {len(tasks)} tasks over {args.workers} workers',flush=True)
    failures=[]
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending={pool.submit(fn,*task):task for task in tasks}
        for ix,future in enumerate(as_completed(pending),1):
            task=pending[future]
            try:
                count=future.result()
            except Exception as exc:
                failures.append((*map(str,task),repr(exc)))
                print('FAILED',failures[-1],flush=True)
            else:
                print(f'{ix}/{len(tasks)} {task[0]} {task[1].name} {task[2:] if len(task)>2 else ""} {count} runs; {time.monotonic()-start:.1f}s',flush=True)
    if failures:
        atomic_json(ROOT/f'failures-{args.group}.json',failures)
        raise SystemExit(f'{len(failures)} tasks failed')


if __name__=='__main__':
    main()
