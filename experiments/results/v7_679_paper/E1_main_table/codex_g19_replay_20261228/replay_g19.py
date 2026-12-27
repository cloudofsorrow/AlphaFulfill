from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import sys

repo = Path(sys.argv[1])
work = Path(sys.argv[2]).resolve()
archive = repo / "experiments/results/v7_679_paper/E1_main_table"
sys.path.insert(0, str(archive / "replay"))
import run_scale_refresh as scale

source = repo / (
    "experiments/01-capability/E-autonomous-agent-baseline/codex-context-minimal-patience3-001/"
    "exploration/evaluations/20261222T153104-78e1bce5-g19-fallback_no_feedback"
)
method = "codex_minimal"


def evaluate(panel, instance_path, bound, seed):
    scale.historical.set_worker_solver()
    inst = scale.instance(instance_path)
    code = (source/"policy.py").read_text()

    def build():
        return scale.historical.make_dispatcher(code, inst, None)

    scale.evaluate_policy(work, panel, instance_path, bound, method, (seed,), build, 0.0)


def main():
    for name in ("results", "progress"):
        (work/name).mkdir(parents=True, exist_ok=True)
    record = json.loads((source/"result.json").read_text())
    assert scale.historical.sha(source/"policy.py") == record["policy_sha256"]
    assert record["status"] == "completed" and record["label"].startswith("g19-")
    panels = {tier: scale.paths_for(tier) for tier in ("max", "high")}
    panels.update({tier: {p.name:p for p in scale.historical.PANELS[tier]} for tier in ("basic",)})
    historic = json.loads((archive/"replay/recorded_protocol.json").read_text())
    for tier in ("basic",):
        assert set(panels[tier]) == {Path(entry["path"]).name for entry in historic["panels"][tier]}
        for entry in historic["panels"][tier]:
            path = repo/entry["path"]
            assert all(scale.historical.sha(path/name) == digest for name,digest in entry["files"].items())
    assert tuple(historic["seeds"]) == tuple(scale.historical.ARRIVAL_SEEDS)
    with (archive/"replay/dlp_bounds.json").open() as f:
        panels_bounds = {(r["panel"],r["instance"]):r["cost"] for r in json.load(f)}
    for tier in ("max","high"):
        panels_bounds.update({(tier,i):cost for i,cost in scale.bounds_for(tier,panels[tier]).items()})
    trials = [(tier, path, panels_bounds[tier,name], seed)
              for tier, paths in panels.items() for name,path in paths.items() for seed in scale.historical.ARRIVAL_SEEDS]
    with ProcessPoolExecutor(max_workers=70) as pool:
        jobs = [pool.submit(evaluate,*trial) for trial in trials]
        for i, future in enumerate(as_completed(jobs),1):
            future.result()
            if i%10==0: print(i, len(trials), flush=True)
    rows=[json.loads(scale.out_path(work,tier,p.name,method,seed).read_text()) for tier,p,_,seed in trials]
    assert len(rows)==150 and all(row["status"]=="ok" for row in rows), [r for r in rows if r["status"]!="ok"]
    with (work/"seed_results.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("g19 completed",flush=True)


if __name__=="__main__":
    main()
