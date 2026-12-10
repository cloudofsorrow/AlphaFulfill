#!/usr/bin/env python3
"""Join post-hoc test costs to T2/T3 metrics and compute R, q and Q(B)."""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def jread(p: Path, default=None):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def rows_csv(p: Path):
    if not p.exists(): return []
    with p.open(encoding="utf-8", newline="") as f: return list(csv.DictReader(f))


def write_csv(p: Path, rows):
    if not rows: p.write_text("", encoding="utf-8"); return
    with p.open("w", encoding="utf-8", newline="") as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def num(x):
    try:
        y=float(x); return y if math.isfinite(y) else None
    except (TypeError, ValueError): return None


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stats-dir", type=Path, default=HERE/"output")
    ap.add_argument("--evaluation-dir", type=Path, default=HERE/"test_evaluation-v2")
    ap.add_argument("--budget-step", type=int, default=50)
    args=ap.parse_args()
    stats=args.stats_dir.resolve(); ev=args.evaluation_dir.resolve()
    roster=jread(ev/"candidate_roster_for_test.json", {}) or {}
    candidates=roster.get("candidates", [])
    sampling=roster.get("sampling")
    cost_map={}; baseline_costs=[]
    eval_runs=[]
    for d in sorted((ev/"runs").glob("*")):
        manifest=jread(d/"manifest.json", {}) or {}
        if manifest.get("kind") != "policy_comparison": continue
        if (jread(d/"status.json", {}) or {}).get("state") != "completed": continue
        a=manifest.get("arguments", {})
        run_dir=a.get("run_dir")
        individual_ids=[int(x) for x in a.get("individual_ids", [])]
        is_free=(jread(Path(run_dir)/"manifest.json", {}) or {}).get("metadata",{}).get("search_mode") == "free_policy"
        result_rows=rows_csv(d/"instance_summary.csv")
        by_algo=defaultdict(list)
        for x in result_rows:
            c=num(x.get("mean_cost"))
            if c is not None: by_algo[x["algorithm"]].append(c)
        bcost=by_algo.get("myopic_js", [])
        if len(bcost)==3: baseline_costs.extend(bcost)
        # Average instance costs equally. There is exactly one seed per instance.
        for ident in individual_ids:
            algo=("free_" if is_free else "v7_")+f"{ident:05d}"
            vals=by_algo.get(algo, [])
            if len(vals)==3:
                cost_map[(str(Path(run_dir)), ident)]=sum(vals)/3
        eval_runs.append({"run_dir":run_dir,"candidate_count":len(individual_ids),"status":(jread(d/"status.json",{}) or {}).get("state")})
    if not baseline_costs:
        raise SystemExit("no completed three-instance myopic_js reference evaluation found")
    threshold=sum(baseline_costs)/len(baseline_costs)

    # Test-set cost per candidate (one row per trajectory + individual).
    candidate_test=[]
    sampled_keys=set()
    for c in candidates:
        key=(str(Path(c["run_dir"])),int(c["individual_id"]))
        sampled_keys.add(key)
        tc=cost_map.get(key)
        source_manifest=jread(Path(c["run_dir"])/"manifest.json",{}) or {}
        source_summary=jread(Path(c["run_dir"])/"summary.json",{}) or {}
        prompt_arm=(source_manifest.get("arguments",{}).get("arm") or
                    source_manifest.get("metadata",{}).get("arm"))
        ca=source_manifest.get("arguments",{}) or {}; cc=source_summary.get("config",{}) or {}
        cfg_keys=("train_instances_dir","n_instances","pop_size","n_presolve_init","min_presolve_methods",
                  "presolve_offspring","dispatch_offspring","dispatch_adapt_batch_size","elite_size",
                  "max_iters","max_api_calls","temperature","max_tokens","reasoning_effort","thinking_budget","eval_seeds","presolve_dispatch_context")
        signature=json.dumps({k:ca.get(k,cc.get(k)) for k in cfg_keys},sort_keys=True,separators=(",",":"))
        candidate_test.append({**c,"prompt_arm":prompt_arm,"config_signature":signature,"evaluation_scope":"locked final-population + historical sample",
                               "test_mean_cost_3_instances":tc,
                               "good_vs_myopic_js":(tc < threshold) if tc is not None else None,
                               "test_cost_threshold":threshold})
    # The first run batches were completed before the roster was reduced. Reuse
    # those already-paid evaluations if they belong to the original eligibility
    # screen, so the final report does not discard observed evidence.
    all_roster=jread(ev/"candidate_roster_threshold_all.json",{}) or {}
    extra_cached=0
    for c in all_roster.get("candidates",[]):
        key=(str(Path(c["run_dir"])),int(c["individual_id"]))
        if key in sampled_keys: continue
        tc=cost_map.get(key)
        if tc is None: continue
        source_manifest=jread(Path(c["run_dir"])/"manifest.json",{}) or {}
        source_summary=jread(Path(c["run_dir"])/"summary.json",{}) or {}
        ca=source_manifest.get("arguments",{}) or {}; cc=source_summary.get("config",{}) or {}
        cfg_keys=("train_instances_dir","n_instances","pop_size","n_presolve_init","min_presolve_methods",
                  "presolve_offspring","dispatch_offspring","dispatch_adapt_batch_size","elite_size",
                  "max_iters","max_api_calls","temperature","max_tokens","reasoning_effort","thinking_budget","eval_seeds","presolve_dispatch_context")
        signature=json.dumps({k:ca.get(k,cc.get(k)) for k in cfg_keys},sort_keys=True,separators=(",",":"))
        prompt_arm=ca.get("arm") or source_manifest.get("metadata",{}).get("arm")
        candidate_test.append({**c,"prompt_arm":prompt_arm,"config_signature":signature,
                               "evaluation_scope":"extra cached full-screen evaluation",
                               "test_mean_cost_3_instances":tc,"good_vs_myopic_js":tc<threshold,
                               "test_cost_threshold":threshold})
        extra_cached+=1
    write_csv(ev/"candidate_test_costs.csv",candidate_test)
    costs={ (x["run_dir"],int(x["individual_id"])):num(x["test_mean_cost_3_instances"]) for x in candidate_test }

    # Compact per-trajectory summary requested for reporting: average the five
    # strongest-by-training eligible policies, while retaining individual rows.
    top5=[]
    by_run_candidates=defaultdict(list)
    for x in candidate_test:
        if x["test_mean_cost_3_instances"] is not None:
            by_run_candidates[x["run_dir"]].append(x)
    for run, group in sorted(by_run_candidates.items()):
        history=sorted((x for x in group if not x.get("final_population_member")),
                       key=lambda x:(float(x["train_cost"]),int(x["individual_id"])))[:5]
        final=[x for x in group if x.get("final_population_member")]
        history_vals=[float(x["test_mean_cost_3_instances"]) for x in history]
        final_vals=[float(x["test_mean_cost_3_instances"]) for x in final]
        exemplar=(history or final)[0]
        top5.append({"run_dir":run,"model":exemplar["model"],"arm":exemplar["arm"],"prompt_arm":exemplar["prompt_arm"],"config_signature":exemplar["config_signature"],
                     "eligible_candidates_tested":len(group),"n_historical_individuals_averaged":len(history),
                     "historical_individual_ids":json.dumps([int(x["individual_id"]) for x in history]),
                     "mean_test_cost_of_top5_historical_candidates":sum(history_vals)/len(history_vals) if history_vals else None,
                     "n_final_population_individuals_averaged":len(final),
                     "final_population_individual_ids":json.dumps([int(x["individual_id"]) for x in final]),
                     "mean_test_cost_of_final_population":sum(final_vals)/len(final_vals) if final_vals else None,
                     "test_threshold_myopic_js":threshold})
    write_csv(ev/"top5_train_candidates_summary.csv",top5)

    # P+D q_A directly observed by matching every adapted child in presolve blocks.
    block_rows=rows_csv(stats/"presolve_blocks.csv")
    q_by_run=defaultdict(lambda:[0,0,0]); p_block_test=[]
    for b in block_rows:
        run=b["run_dir"]
        try: ids=json.loads(b["candidate_ids"])
        except Exception: ids=[]
        vals=[costs.get((run,int(i))) for i in ids]
        vals=[x for x in vals if x is not None]
        good=any(v < threshold for v in vals)
        q_by_run[run][2]+=1
        if vals:
            q_by_run[run][0]+=int(good); q_by_run[run][1]+=1
        p_block_test.append({"run_dir":run,"model":b["model"],"arm":b["arm"],
                             "generation":b["generation"],"origin":b["origin"],
                             "candidate_ids":b["candidate_ids"],"good_candidate_count":sum(v<threshold for v in vals),
                             "candidate_count_tested":len(vals),
                             "linked_api_call_ids":b.get("linked_api_call_ids"),
                             "linked_api_call_count_lower_bound":b.get("linked_api_call_count_lower_bound"),
                             "good_threshold":threshold,"q_block_success":good})
    write_csv(ev/"test_block_success.csv",p_block_test)

    # Q_A/W(B): full trajectories are the independent statistical unit.
    call_info=defaultdict(list)
    for c in rows_csv(stats/"api_calls.csv"):
        call_info[c["run_dir"]].append(c)
    candidate_by_run=defaultdict(list)
    for c in candidate_test: candidate_by_run[c["run_dir"]].append(c)
    run_meta={}
    for c in candidates:
        run_meta.setdefault(c["run_dir"],{"model":c["model"],"arm":c["arm"]})
    bmax=defaultdict(list)
    for run, calls in call_info.items():
        if run not in run_meta: continue
        a=jread(Path(run)/"status.json",{}) or {}
        max_call=max((int(x["call_id"]) for x in calls),default=0)
        run_meta[run].update({"status":a.get("state"),"max_call":max_call})
        bmax[(run_meta[run]["model"],run_meta[run]["arm"])].append(max_call)
    q_rows=[]
    group_models=defaultdict(list)
    for run,m in run_meta.items():
        first=next((x for x in candidate_test if x["run_dir"]==run),None)
        if first: m.update({"prompt_arm":first.get("prompt_arm"),"config_signature":first.get("config_signature")})
        group_models[(m["model"],m["arm"],m.get("prompt_arm"),m.get("config_signature"))].append(run)
    for (model,arm,prompt_arm,signature), runs in sorted(group_models.items(),key=lambda x:tuple(str(y) for y in x[0])):
        complete_max=max((run_meta[r]["max_call"] for r in runs),default=0)
        for B in range(args.budget_step,complete_max+1,args.budget_step):
            eligible_runs=[]; successes=0; run_bests=[]
            for run in runs:
                info=run_meta[run]
                # Completed early-stop trajectories count as failures within B;
                # interrupted runs are included only up to the budget observed.
                if info["status"] != "completed" and info["max_call"] < B: continue
                eligible_runs.append(run)
                best=None
                for c in candidate_by_run[run]:
                    if c["test_mean_cost_3_instances"] is None: continue
                    src=jread(Path(run)/"individuals"/f"{int(c['individual_id']):05d}"/"result.json",{}) or {}
                    call_ids=[]
                    for stage_ids in (src.get("source_call_ids_by_code") or {}).values(): call_ids.extend(stage_ids or [])
                    if not call_ids:
                        for p in (src.get("code_provenance") or {}).values():
                            if p and p.get("call_id") is not None: call_ids.append(p["call_id"])
                    discovery=max((int(x) for x in call_ids),default=10**12)
                    if discovery <= B and c["test_mean_cost_3_instances"] < threshold:
                        best=True; break
                successes += int(bool(best))
                observed_costs=[]
                for c in candidate_by_run[run]:
                    if c["test_mean_cost_3_instances"] is None: continue
                    src=jread(Path(run)/"individuals"/f"{int(c['individual_id']):05d}"/"result.json",{}) or {}
                    call_ids=[]
                    for stage_ids in (src.get("source_call_ids_by_code") or {}).values(): call_ids.extend(stage_ids or [])
                    if not call_ids:
                        for p in (src.get("code_provenance") or {}).values():
                            if p and p.get("call_id") is not None: call_ids.append(p["call_id"])
                    if max((int(x) for x in call_ids),default=10**12) <= B:
                        observed_costs.append(float(c["test_mean_cost_3_instances"]))
                if observed_costs: run_bests.append(min(observed_costs))
            q_rows.append({"model":model,"arm":arm,"prompt_arm":prompt_arm,"config_signature":signature,"budget_api_calls":B,
                           "success_trajectories":successes,"eligible_trajectories":len(eligible_runs),
                           "discovery_probability":successes/len(eligible_runs) if eligible_runs else None,
                           "sampled_discovery_probability_lower_bound":successes/len(eligible_runs) if eligible_runs else None,
                           "best_test_cost_at_budget":min(run_bests) if run_bests else None,
                           "best_test_cost_in_evaluated_sample_at_budget":min(run_bests) if run_bests else None,
                           "trajectories_with_test_cost_at_budget":len(run_bests),
                           "candidate_sampling_rule":sampling.get("rule") if sampling else "all training-eligible candidates",
                           "threshold_test_cost_mean":threshold})
    write_csv(ev/"fixed_budget_discovery.csv",q_rows)

    # R_t from the last checkpoint for each unique (iteration, api_calls) state.
    retention=[]
    for run,m in run_meta.items():
        d=Path(run); snaps=[]
        for f in (d/"checkpoints").glob("*.json"):
            cp=jread(f,{}) or {}; pop=cp.get("population") or []
            ids={int(x["id"]) for x in pop if x.get("id") is not None}
            snaps.append({"iteration":cp.get("iteration"),"api_calls":int(cp.get("api_calls") or 0),"ids":ids,"file":str(f)})
        # Keep one latest checkpoint per state and use only actual population changes.
        unique={}
        for s in sorted(snaps,key=lambda x:(x["api_calls"],str(x["file"]))): unique[(s["iteration"],s["api_calls"])]=s
        snaps=sorted(unique.values(),key=lambda x:(x["api_calls"],str(x["file"])))
        prev=None
        for s in snaps:
            if prev is None: prev=s; continue
            if s["ids"]==prev["ids"]: prev=s; continue
            pool_ids=set(prev["ids"])
            for c in candidate_test:
                if c["run_dir"]!=run: continue
                cid=int(c["individual_id"])
                # Reconstruct pool from previous population plus individuals newly
                # created since the previous checkpoint using source call IDs.
                if cid in prev["ids"]: continue
                src=jread(d/"individuals"/f"{cid:05d}"/"result.json",{}) or {}
                ids=[]
                for stage_ids in (src.get("source_call_ids_by_code") or {}).values(): ids.extend(stage_ids or [])
                if not ids:
                    ids=[p.get("call_id") for p in (src.get("code_provenance") or {}).values() if p and p.get("call_id") is not None]
                if ids and prev["api_calls"] < max(int(x) for x in ids) <= s["api_calls"]: pool_ids.add(cid)
            S=s["ids"] & pool_ids
            D=pool_ids-S
            if S and D:
                vals_s=[costs.get((run,i)) for i in S]; vals_d=[costs.get((run,i)) for i in D]
                if all(v is not None for v in vals_s+vals_d):
                    loss=min(vals_d)<min(vals_s)
                    retention.append({"run_dir":run,"model":m["model"],"arm":m["arm"],"prompt_arm":m.get("prompt_arm"),"config_signature":m.get("config_signature"),
                                      "iteration":s["iteration"],"api_calls":s["api_calls"],
                                      "retained_count":len(S),"discarded_count":len(D),
                                      "retained_best_test_cost":min(vals_s),"discarded_best_test_cost":min(vals_d),
                                      "false_elimination":loss,"retention_success":not loss,
                                      "reconstruction":"checkpoint population + source call IDs"})
            prev=s
    write_csv(ev/"retention_rounds.csv",retention)
    # Recompute p/r and q_A/q_W on the same held-out panel and threshold.
    people_rows=rows_csv(stats/"candidate_roster.csv")
    people_by_run=defaultdict(dict)
    for x in people_rows:
        people_by_run[x["run_dir"]][int(x["id"])]=x
    run_metric_rows=[]
    blocks_by_run=defaultdict(list)
    for b in block_rows: blocks_by_run[b["run_dir"]].append(b)
    calls_by_run=defaultdict(list)
    for x in rows_csv(stats/"api_calls.csv"): calls_by_run[x["run_dir"]].append(x)
    for run, people in people_by_run.items():
        m=run_meta.get(run,{})
        pden_total=len(blocks_by_run[run]); pden=0; pnum=0
        for b in blocks_by_run[run]:
            ids=json.loads(b["candidate_ids"] or "[]")
            adapted=[costs.get((run,int(i))) for i in ids]
            adapted=[v for v in adapted if v is not None]
            parents=[]
            for i in ids:
                c=people.get(int(i),{})
                for pid in json.loads(c.get("parent_ids") or "[]"):
                    pv=costs.get((run,int(pid)))
                    if pv is not None: parents.append(pv)
            if not parents and (str(b["origin"]).startswith("init_") or not b.get("parent_digest")):
                pv=costs.get((run,1))
                if pv is not None: parents=[pv]
            if parents and adapted:
                pden+=1
                if min(adapted)<min(parents): pnum+=1
        r_calls=[x for x in calls_by_run[run] if x["phase"]=="dispatch_mutate"]
        r_success=set(); r_linked=set(); r_testable=set()
        for ident,c in people.items():
            if c.get("origin")!="dispatch_only_mutation": continue
            child=costs.get((run,ident)); parents=[]
            for pid in json.loads(c.get("parent_ids") or "[]"):
                pv=costs.get((run,int(pid)))
                if pv is not None: parents.append(pv)
            prov=jread(Path(run)/"individuals"/f"{ident:05d}"/"result.json",{}) or {}
            src=prov.get("source_call_ids_by_code",{}); cids=src.get("dispatch",[]) or []
            if not cids:
                cid=(prov.get("code_provenance",{}).get("dispatch") or {}).get("call_id")
                cids=[cid] if cid is not None else []
            r_linked.update(map(int,cids))
            if child is not None and parents: r_testable.update(map(int,cids))
            if child is not None and parents and child<min(parents): r_success.update(map(int,cids))
        rnum=len(r_success)
        r_invalid={int(x["call_id"]) for x in r_calls}-r_linked
        rden_observed=len(r_invalid | r_testable); rden_total=len(r_calls)
        whole_calls=[x for x in calls_by_run[run] if x["phase"] in {"whole_init","whole_mutate"}]
        whole_success=set(); whole_linked=set(); whole_testable=set()
        for ident in people:
            tc=costs.get((run,ident))
            if tc is None or tc>=threshold: continue
            prov=jread(Path(run)/"individuals"/f"{ident:05d}"/"result.json",{}) or {}
            src=prov.get("source_call_ids_by_code",{}); cids=src.get("dispatch",[]) or []
            if not cids:
                cid=(prov.get("code_provenance",{}).get("dispatch") or {}).get("call_id")
                cids=[cid] if cid is not None else []
            whole_linked.update(map(int,cids)); whole_testable.update(map(int,cids))
            whole_success.update(map(int,cids))
        whole_invalid={int(x["call_id"]) for x in whole_calls}-whole_linked
        whole_den_observed=len(whole_invalid | whole_testable)
        qb=q_by_run[run]
        first=next((x for x in candidate_test if x["run_dir"]==run),None)
        run_metric_rows.append({"run_dir":run,"model":m.get("model"),"arm":m.get("arm"),"prompt_arm":first.get("prompt_arm") if first else None,"config_signature":first.get("config_signature") if first else None,
                                "test_threshold_myopic_js":threshold,
                                "p_numerator_test":pnum,"p_denominator_test_observed":pden,"p_rate_test_screened":pnum/pden if pden else None,"p_total_blocks":pden_total,
                                "r_numerator_test":rnum,"r_denominator_test_observed":rden_observed,"r_rate_test_screened":rnum/rden_observed if rden_observed else None,"r_total_dispatch_mutate_calls":rden_total,
                                "q_A_numerator_test":qb[0],"q_A_denominator_test_observed":qb[1],"q_A_rate_test_screened":qb[0]/qb[1] if qb[1] else None,"q_A_total_blocks":qb[2],
                                "q_W_numerator_test":len(whole_success),"q_W_denominator_test_observed":whole_den_observed,"q_W_rate_test_screened":len(whole_success)/whole_den_observed if whole_den_observed else None,"q_W_total_calls":len(whole_calls),
                                "retention_missed_rounds":sum(not x["retention_success"] for x in retention if x["run_dir"]==run),
                                "retention_valid_rounds":sum(x["run_dir"]==run for x in retention),
                                "retention_rate":(sum(x["run_dir"]==run and x["retention_success"] for x in retention)/sum(x["run_dir"]==run for x in retention)) if any(x["run_dir"]==run for x in retention) else None})
    write_csv(ev/"test_run_metrics.csv",run_metric_rows)
    t2_groups=defaultdict(list)
    for x in run_metric_rows:
        t2_groups[(x.get("model"),x.get("arm"),x.get("prompt_arm"),x.get("config_signature"))].append(x)
    t2_summary=[]
    for (model,arm,prompt_arm,signature),group in sorted(t2_groups.items(),key=lambda x:tuple(str(y) for y in x[0])):
        qa_n=sum(x["q_A_numerator_test"] for x in group); qa_d=sum(x["q_A_denominator_test_observed"] for x in group)
        qa_total=sum(x["q_A_total_blocks"] for x in group)
        qw_n=sum(x["q_W_numerator_test"] for x in group); qw_d=sum(x["q_W_denominator_test_observed"] for x in group)
        qw_total=sum(x["q_W_total_calls"] for x in group)
        rr=[x for x in retention if x["model"]==model and x["arm"]==arm and x.get("prompt_arm")==prompt_arm and x.get("config_signature")==signature]
        r_n=sum(bool(x["retention_success"]) for x in rr); r_d=len(rr)
        linked_costs=[]
        group_runs={x["run_dir"] for x in group}
        for b in p_block_test:
            if b["run_dir"] in group_runs and b["candidate_count_tested"]:
                try: linked_costs.append(int(b["linked_api_call_count_lower_bound"]))
                except (TypeError,ValueError): pass
        t2_summary.append({"model":model,"arm":arm,"prompt_arm":prompt_arm,"config_signature":signature,
                           "q_A_numerator":qa_n,"q_A_denominator_test_observed":qa_d,"q_A_rate_screened":qa_n/qa_d if qa_d else None,
                           "q_A_total_search_blocks":qa_total,
                           "q_A_linked_api_calls_lower_bound_sum":sum(linked_costs),
                           "q_A_mean_linked_api_calls_per_observed_block":sum(linked_costs)/len(linked_costs) if linked_costs else None,
                           "q_W_numerator":qw_n,"q_W_denominator_test_observed":qw_d,"q_W_rate_screened":qw_n/qw_d if qw_d else None,"q_W_total_calls":qw_total,
                           "q_W_api_calls_per_attempt":1,
                           "R_numerator_retained_rounds":r_n,"R_denominator_valid_rounds":r_d,
                           "R_rate":r_n/r_d if r_d else None,
                           "R_status":"sampled eligible candidates" if sampling else "all training-eligible candidates"})
    write_csv(ev/"t2_test_summary.csv",t2_summary)
    summary_groups=defaultdict(list)
    for x in top5: summary_groups[(x["model"],x["arm"],x["prompt_arm"],x["config_signature"])].append(x)
    grouped_summary=[]
    for (model,arm,prompt_arm,signature),items in sorted(summary_groups.items(),key=lambda x:tuple(str(y) for y in x[0])):
        historical_means=[float(x["mean_test_cost_of_top5_historical_candidates"]) for x in items if x["mean_test_cost_of_top5_historical_candidates"] is not None]
        grouped_summary.append({"model":model,"arm":arm,"prompt_arm":prompt_arm,"config_signature":signature,"independent_trajectories":len(items),
                                "mean_top5_historical_test_cost_across_trajectories":sum(historical_means)/len(historical_means) if historical_means else None,
                                "threshold_myopic_js":threshold})
    write_csv(ev/"model_top5_summary.csv",grouped_summary)

    successful_eval_dirs=[]
    for d in (ev/"runs").glob("*"):
        if (jread(d/"status.json",{}) or {}).get("state")=="completed": successful_eval_dirs.append(d)
    sampled_cost_count=sum(x["test_mean_cost_3_instances"] is not None for x in candidate_test if x["evaluation_scope"]=="locked final-population + historical sample")
    missing=len(candidates)-sum(x["test_mean_cost_3_instances"] is not None for x in candidate_test if x["evaluation_scope"]=="locked final-population + historical sample")
    lines=["# T2–T3 test evaluation", "",
           f"- Fixed reference threshold (`myopic_js`, mean over 3 sampled instances and configured seeds): **{threshold:.4f}**.",
           f"- Locked sample candidates: {len(candidates)} ({sampled_cost_count} complete; {missing} missing).",
           f"- Extra cached candidates reused from the earlier full-filter pass: {extra_cached}; total rows in the test-cost table: {len(candidate_test)}.",
           f"- Completed run-level evaluation batches: {len(successful_eval_dirs)}.",
           "- Per-candidate costs are averaged over seeds within each instance, then equally across the three instances.",
           "- Q(B) uses independent run trajectories as its denominator. The archive-level candidate screen limits inference to policies whose training cost was no worse than that run's worst final survivor.",
           "", "## Per-model top-five candidate averages", "",
           "See `model_top5_summary.csv`; within each run up to five strongest historical eligible candidates are averaged separately from the final population; run averages are reported without pooling candidates as independent runs.",
           "", "## Retention", "",
           f"Reconstructed eligible retention rounds: {len(retention)}. See `retention_rounds.csv` and `t2_test_summary.csv`; numerator and denominator are explicit. The denominator excludes rounds lacking test costs for either retained or discarded screened candidates.",
           "", "## Fixed-budget results", "",
           "See `fixed_budget_discovery.csv` for Q_A(B), Q_W(B), actual numerator/denominator, and best test cost at each API-call budget.",
           ""]
    if sampling:
        rule = sampling.get("rule", "")
        n_history = sampling.get("historical_per_run")
        if n_history is not None:
            rule = rule.replace("up to N", f"up to {n_history}")
        lines.insert(5, f"- Candidate sample: {rule}; this is a descriptive subsample, so Q(B) is an observed lower bound and the best-cost curve is the best among evaluated candidates, not the full archive.")
        lines.insert(6, "- Retention is estimated only over sampled, train-eligible candidates with complete costs; it is not the exact all-candidate R statistic.")
    (ev/"summary.md").write_text("\n".join(lines),encoding="utf-8")
    print(f"reference myopic_js mean cost={threshold:.6f}; locked-sample costs={sampled_cost_count}; extra cached={extra_cached}; "
          f"q blocks={len(p_block_test)}; Q(B) points={len(q_rows)}; valid retention rounds={len(retention)}")


if __name__=="__main__": main()
