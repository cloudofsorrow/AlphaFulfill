#!/usr/bin/env python3
"""Reduce a frozen training-eligible roster to final survivors + top history.

Selection is deterministic: keep every member of each run's last archived
population, then add up to N non-surviving eligible individuals with the best
training costs. This supports a small, documented 3-seed post-hoc evaluation.
"""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evaluation-dir",type=Path,required=True)
    p.add_argument("--historical-per-run",type=int,default=5)
    a=p.parse_args(); out=a.evaluation_dir.resolve(); roster_path=out/"candidate_roster_for_test.json"
    d=json.loads(roster_path.read_text(encoding="utf-8"))
    if "sampling" in d: raise SystemExit("roster is already sampled; refusing to sample twice")
    (out/"candidate_roster_threshold_all.json").write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding="utf-8")
    by_run={}
    for c in d["candidates"]: by_run.setdefault(c["run_dir"],[]).append(c)
    selected=[]; details=[]; thresholds=d.get("per_run_thresholds",{})
    for run,group in sorted(by_run.items()):
        info=thresholds.get(run,{})
        final_ids={int(x) for x in info.get("final_population_ids",[])}
        final=[c for c in group if int(c["individual_id"]) in final_ids]
        hist=sorted((c for c in group if int(c["individual_id"]) not in final_ids),
                    key=lambda c:(float(c["train_cost"]),int(c["individual_id"])))[:a.historical_per_run]
        picked={int(c["individual_id"]):c for c in final+hist}
        if len(picked)<a.historical_per_run and not final:
            for c in sorted(group,key=lambda c:(float(c["train_cost"]),int(c["individual_id"]))):
                picked[int(c["individual_id"])]=c
                if len(picked)>=a.historical_per_run: break
        selected.extend(picked.values())
        details.append({"run_dir":run,"model":group[0]["model"],"arm":group[0]["arm"],
                        "final_population_count":len(final),"historical_sample_count":len(hist),
                        "evaluated_candidate_count":len(picked),
                        "selected_ids":sorted(picked)})
    d["candidates"]=sorted(selected,key=lambda c:(c["model"],c["arm"],c["run_dir"],int(c["individual_id"])))
    d["sampling"]={"rule":"all last-archived-population members plus up to N non-member eligible candidates with lowest training cost",
                    "historical_per_run":a.historical_per_run,"sampling_is_random":False,
                    "inference":"descriptive sampled evaluation; not a full-search Q(B) probability"}
    roster_path.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding="utf-8")
    with (out/"candidate_roster_for_test.csv").open("w",encoding="utf-8",newline="") as f:
        cols=["run_dir","model","arm","individual_id","generation","origin","train_cost","train_filter_threshold","final_population_member"]
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows({k:c.get(k) for k in cols} for c in d["candidates"])
    (out/"sampling_summary.json").write_text(json.dumps({"threshold_eligible_count":len(json.loads((out/"candidate_roster_threshold_all.json").read_text()) ["candidates"]),
        "selected_count":len(selected),"reduction_fraction":1-len(selected)/max(1,len(json.loads((out/"candidate_roster_threshold_all.json").read_text())["candidates"])),
        "historical_per_run":a.historical_per_run,"rule":d["sampling"],"per_run":details},ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"selected {len(selected)} candidates from {sum(len(x) for x in by_run.values())} threshold-eligible candidates across {len(by_run)} runs")

if __name__=="__main__": main()
