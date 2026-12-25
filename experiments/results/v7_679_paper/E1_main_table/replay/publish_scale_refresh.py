"""Validate expanded-scale results and render both static main tables."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import fmean

from run_benchmark import ARCHIVE, ARRIVAL_SEEDS, LABELS, METHODS as SUPPLEMENT
from run_scale_refresh import AMIL, METHODS, PAPER, TIERS, UNAVAILABLE, bounds_for, out_path, paths_for

METRICS = {
    "mean_cost": "total_cost",
    "mean_regret_vs_dlp": "regret_vs_dlp",
    "mean_offline_total_sec": "offline_total_s",
    "mean_dispatch_ms_per_order": "online_ms_per_order",
    "mean_split_order_rate_any": "split_order_rate_any",
    "mean_real_fc_per_order": "mean_real_fc_per_order",
    "mean_fictitious_unit_rate": "fictitious_unit_rate",
}
GROUPS = ("max-agents", "high-agents", "baselines", "amil")
PROTOCOL = "replay/scale120_600_protocol.json"
OPERATING_RAW = "raw/scale120_600_operating_seed_results.csv"
EXTRA_RAW = "raw/scale120_600_supplement_seed_results.csv"
CANONICAL_AMIL = "amil_nu_0"
OPERATING = tuple(m for m in METHODS if m not in ("codex", "codex_minimal", "kimi", *AMIL)
                  or m == CANONICAL_AMIL)


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_json(path):
    return json.loads(path.read_text())


def fetch_results(work, methods):
    protocol = read_json(work / "protocol.json")
    if methods == METHODS:
        for group in GROUPS:
            assert read_json(work / f"{group}.json")["state"] == "finished", group
    rows = []
    for tier in TIERS:
        for name in paths_for(tier):
            bound = protocol["bounds"][tier][name]
            for seed in ARRIVAL_SEEDS:
                for method in methods:
                    expected = dict(panel=tier, instance=name, arrival_seed=seed, algorithm_id=method)
                    if method in UNAVAILABLE:
                        row = dict(**expected, status=UNAVAILABLE[method], dlp_cost=bound)
                    else:
                        row = read_json(out_path(work, tier, name, method, seed))
                    rows.append(row)
    return rows, protocol


def validate_rows(rows, protocol, methods):
    from run_benchmark import sha

    expected = set()
    for tier in TIERS:
        assert protocol["order_type_counts"][tier] == TIERS[tier]
        paths = paths_for(tier)
        assert protocol["bounds"][tier] == bounds_for(tier, paths)
        for name, path in paths.items():
            for filename, digest in protocol["instances"][tier][name].items():
                assert sha(path / filename) == digest
            expected.update((tier, name, seed, method) for seed in ARRIVAL_SEEDS for method in methods)
    assert tuple(protocol["arrival_seeds"]) == ARRIVAL_SEEDS
    paired = {}
    for row in rows:
        tier, name, seed, method = (row[k] for k in ("panel", "instance", "arrival_seed", "algorithm_id"))
        seed = int(seed)
        expected.remove((tier, name, seed, method))
        if method in UNAVAILABLE:
            assert row["status"] == UNAVAILABLE[method]
        if row["status"] != "ok":
            assert row["status"] in {*UNAVAILABLE.values(), "evaluation_error", "memory_error"}
            continue
        bound = protocol["bounds"][tier][name]
        pair = int(row["arrivals"]), int(row["units"])
        assert pair == paired.setdefault((tier, name, seed), pair)
        assert float(row["dlp_cost"]) == bound
        assert math.isclose(float(row["regret_vs_dlp"]), float(row["total_cost"])/bound, rel_tol=1e-12)
        assert math.isclose(float(row["online_ms_per_order"]),
                            1000*float(row["online_dispatch_s"])/pair[0], rel_tol=1e-12)
    assert not expected
    assert len(paired) == 100


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["algorithm_id"], row["panel"]].append(row)
    stats = {}
    for key, group in grouped.items():
        assert len(group) == 50
        statuses = Counter(r["status"] for r in group)
        n_ok = statuses["ok"]
        status = "ok" if n_ok == 50 else "/".join(sorted(s for s in statuses if s != "ok"))
        metrics = ({out: fmean(float(row[k]) for row in group) for out, k in METRICS.items()}
                   if n_ok == 50 else {})
        stats[key] = dict(algorithm_id=key[0], panel=key[1], n_ok=n_ok, status=status, **metrics)
    return stats


def operating_rows(stats, chosen_amil):
    archived = ARCHIVE / "tables/main_table_e1_legacy.csv"
    if not archived.is_file():
        archived = ARCHIVE / "tables/main_table.csv"
    e1 = {r["algorithm_id"]: r for r in read_csv(archived)
          if r["algorithm_id"] not in AMIL or r["algorithm_id"] == chosen_amil}
    for method in UNAVAILABLE:
        seed_rows = [r for r in read_csv(ARCHIVE / "blackbox/seed_results.csv") if r["algorithm_id"] == method]
        assert len(seed_rows) == 50
        keys = {"mean_cost": "cost", "mean_regret_vs_dlp": "regret_vs_dlp",
                "mean_dispatch_ms_per_order": "dispatch_ms_per_order",
                "mean_split_order_rate_any": "split_order_rate_any", "mean_real_fc_per_order": "real_fc_per_order",
                "mean_fictitious_unit_rate": "fictitious_unit_rate"}
        e1[method] = dict(algorithm_id=method, mean_offline_total_sec="",
                          **{out: fmean(float(r[k]) for r in seed_rows) for out, k in keys.items()})
    for method, row in e1.items():
        for tier in TIERS:
            result = stats[method, tier]
            row.update({f"{tier}_{field}": result.get(field, "") for field in METRICS})
            row[f"{tier}_status"] = result["status"]
            row[f"{tier}_n_ok"] = result["n_ok"]
    return e1


def render_supplement(stats, chosen_amil):
    history = read_csv(ARCHIVE / "raw/main_table_appended_seed_results.csv")
    groups = defaultdict(list)
    for row in history:
        if row["panel"] in ("E1", "basic") and row["status"] == "ok":
            groups[row["algorithm_id"], row["panel"]].append(row)
    lines = [
        "# 主表补充实验",
        "",
        "E1 使用 canonical 实例 41001–41005，Basic 使用 basic_081–085。High 和 Max 分别为 120 和 600 种订单组合，"
        "使用 scale-5x10 下编号 081–085 的新版实例。每格使用 5 个实例 × 10 条配对到货流。",
        "",
        "Regret 为逐轨迹 Cost / DLP 的平均值。在线耗时为每条轨迹的 Dispatch 毫秒/单再取平均，"
        "含在线重求解。High 和 Max 按单线程求解器并行回放，逐轨迹无固定墙钟上限。E1 和 Basic 沿用历史补充主表的评估与计时。",
        "",
        "| 策略 | Regret · E1 | Regret · Basic | Regret · High 120 | Regret · Max 600 | 在线 · E1 | 在线 · Basic | 在线 · High 120 | 在线 · Max 600 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method in SUPPLEMENT:
        if method in AMIL and method != chosen_amil:
            continue
        values = []
        for old_col, new_col, fmt in (("regret_vs_dlp", "mean_regret_vs_dlp", ".6f"),
                                      ("online_ms_per_order", "mean_dispatch_ms_per_order", ".4f")):
            for panel in ("E1", "basic"):
                current = groups[method, panel]
                if current:
                    assert len(current) == 50
                    cell = format(fmean(float(r[old_col]) for r in current), fmt)
                    values.append(cell + ("†" if method == "ppo_g12" else ""))
                else:
                    values.append("N/A")
            for panel in TIERS:
                item = stats[method, panel]
                values.append(format(item[new_col], fmt) if item["status"] == "ok" else "N/A")
        lines.append("| " + " | ".join([LABELS[method], *values]) + " |")
    lines += [
        "",
        "Codex 使用主表原有的 g07 和 Minimal g10 策略。续跑后的策略另见逐代实验。"
        "Minimal 在原始履约任务上增加业务情境，用吞吐和响应速度说明在线效率要求。"
        "候选仍按训练平均履约成本评分，每次候选训练评估的总上限为 600 秒。"
        "Minimal 同时移除了 DLP 源码、示例策略与显式预计算提示。"
        "Context 和 Constrained 先前已因算法先验暴露退出主表。",
        "",
        "Amil 按既定规则，以 canonical E1 的最低平均 Regret 选出一个固定版本。"
        "四个 ν 的新版 High／Max 结果均保存在逐条数据和汇总，主表仅展示入选的 ν=0。",
        "",
        "HDPO-H3 的输入权重绑定 20 个 SKU，在 60／200 SKU 的现有 checkpoint 输入尺寸不兼容。"
        "PPO-G12 原始推理源码缺失，† 为 E1 历史 50 条配对结果及其历史计时。"
        "其余失败及可用轨迹数记录在逐条数据和汇总中。",
        "",
        f"到货 seeds 为 {', '.join(map(str, ARRIVAL_SEEDS))}。",
        "",
        "[新版 High／Max 运营方法逐轨迹 CSV](../raw/scale120_600_operating_seed_results.csv) · "
        "[Codex、Kimi 和 Amil 备选版本逐轨迹 CSV](../raw/scale120_600_supplement_seed_results.csv) · "
        "[历史 E1／Basic 逐轨迹 CSV](../raw/main_table_appended_seed_results.csv) · "
        "[完整汇总和状态](../aggregate/scale120_600_summary.csv) · [新版协议](../replay/scale120_600_protocol.json)",
    ]
    return "\n".join(lines) + "\n"


def render_case_table(e1, amil):
    names = {"v7_00679": r"Selected \OURMETHOD{} output", "myopic_js": "Myopic-JS",
             "zhao_myopic": "Zhao-Myopic", "dpfc": "DPFC", amil: r"Amil ($\nu=0$)",
             "hdpo_h3": "HDPO-H3", "ppo_g12": "PPO-G12"}
    br = chr(92) * 2
    lines = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{Scale extension to the operating comparison. High and Max contain 120 and 600 order types. Each mean uses five instances and ten paired arrival streams per instance. Dispatch timing includes online reoptimization.}",
        r"\label{tab:case-main-scale}", r"\small",
        r"\begin{tabular}{lrrrr}", r"\toprule",
        r"Policy & \multicolumn{2}{c}{High (120 types)} & \multicolumn{2}{c}{Max (600 types)} " + br,
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        "& Cost/DLP & ms/order & Cost/DLP & ms/order " + br, r"\midrule",
    ]
    for method in PAPER:
        method = amil if method == "amil" else method
        row = e1[method]
        vals = []
        for tier in TIERS:
            if row[f"{tier}_status"] == "ok":
                vals.extend(f"{row[f'{tier}_{field}']:.4f}"
                            for field in ("mean_regret_vs_dlp", "mean_dispatch_ms_per_order"))
            else:
                vals.extend(("N/A", "N/A"))
        lines.append(" & ".join([names[method], *vals]) + " " + br)
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\par\smallskip\footnotesize HDPO-H3 uses a 20-SKU checkpoint. The PPO-G12 inference implementation is unavailable for these panels.",
              r"\end{table}"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--work-dir", type=Path)
    source.add_argument("--from-archive", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--operating-only", action="store_true")
    args = parser.parse_args()
    methods = OPERATING if args.operating_only else METHODS
    if args.from_archive:
        rows = read_csv(ARCHIVE / OPERATING_RAW)
        if not args.operating_only:
            rows.extend(read_csv(ARCHIVE / EXTRA_RAW))
        protocol = read_json(ARCHIVE / PROTOCOL)
    else:
        rows, protocol = fetch_results(args.work_dir, methods)
    rank = {value: index for index, value in enumerate(methods)}
    rows.sort(key=lambda row: (row["panel"], row["instance"], int(row["arrival_seed"]), rank[row["algorithm_id"]]))
    validate_rows(rows, protocol, methods)
    stats = summarize(rows)
    amil = read_json(ARCHIVE / "aggregate/amil_selection.json")["algorithm_id"]
    assert amil == CANONICAL_AMIL
    e1 = operating_rows(stats, amil)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/Path(OPERATING_RAW).name, [row for row in rows if row["algorithm_id"] in OPERATING])
    write_csv(out/"main_table.csv", list(e1.values()))
    (out/"main_table_case_120_600.tex").write_text(render_case_table(e1, amil), encoding="utf-8")
    print(Counter(r["status"] for r in rows))
    if args.operating_only:
        return
    write_csv(out/Path(EXTRA_RAW).name, [row for row in rows if row["algorithm_id"] not in OPERATING])
    write_csv(out/"scale120_600_summary.csv", list(stats.values()))
    (out/"main_table_appended.md").write_text(render_supplement(stats, amil), encoding="utf-8")
    print("Amil new-panel cost ratios", {
        tier: {m: stats[m,tier].get("mean_regret_vs_dlp") for m in AMIL} for tier in TIERS
    })


if __name__ == "__main__":
    main()
