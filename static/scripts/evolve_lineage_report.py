#!/usr/bin/env python3
"""Rebuild the lineage / diversity / violation record of an evolution run.

Reads every ``individuals/<id>/result.json`` (plus the matching
``presolve.py`` for digest / artifact-id extraction) and, when present,
``summary.json`` (config, presolve_history) and ``rule_violations.json``
(LLM hard-rule verdicts from rule_violation_check.py).  Produces a markdown
report with:

- overview (individual / presolve counts, generation range, best cost)
- per-generation diversity (new individuals, cumulative distinct presolve
  digests and artifact ids, cost min/median)
- lineage tree from parent_ids (folded per lineage when too large)
- presolve theme clusters by artifact_id (with learnable / failure_mode
  from presolve_history when available)
- violation record ([checker] warnings, evaluation errors, and the LLM
  rule-violation summary when rule_violations.json exists)

Intended for the human-on-the-loop inspection round and for maintaining
the rule list.  Pure standard library; degrades gracefully on runs that
lack presolve_history / rules artifacts (e.g. older v4 runs).

Usage:
    python static/scripts/evolve_lineage_report.py static/runs/v4/<run_name>
    python static/scripts/evolve_lineage_report.py <run_dir> --out report.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

ARTIFACT_ID_RE = re.compile(r"Artifact\s*\(\s*id\s*=\s*[\"']([^\"']+)[\"']")
ACTIVE_TAG_STATUSES = {"open", "active"}

# Fold the lineage tree when it has more than this many nodes.
TREE_FOLD_THRESHOLD = 60
# Descendants shown per lineage root in folded mode.
TREE_FOLD_BEST = 3


@dataclass
class Individual:
    ind_id: int
    origin: str = "?"
    generation: int | None = None
    parent_ids: list[int] = field(default_factory=list)
    dispatch_attempt: int = 0
    digest: str = "?"
    artifact_id: str = "?"
    cost_real: float | None = None
    warnings: list[str] = field(default_factory=list)
    error: str | None = None

    @property
    def cost_ok(self) -> bool:
        return self.cost_real is not None and math.isfinite(self.cost_real)


def presolve_digest(code: str) -> str:
    """Match the engine's presolve digest (sha256 of stripped code, 16 hex)."""
    return hashlib.sha256(code.strip().encode("utf-8")).hexdigest()[:16]


def artifact_id_of(code: str) -> str:
    match = ARTIFACT_ID_RE.search(code)
    return match.group(1) if match else "?"


def cost_str(cost: float | None) -> str:
    if cost is None or not math.isfinite(cost):
        return "inf ✗"
    return f"{cost:,.0f}"


def load_individuals(run_dir: Path) -> list[Individual]:
    ind_dir = run_dir / "individuals"
    if not ind_dir.is_dir():
        raise SystemExit(f"no individuals/ directory in {run_dir}")
    individuals = []
    for sub in sorted(ind_dir.iterdir()):
        result_path = sub / "result.json"
        if not result_path.is_file():
            continue
        with open(result_path, encoding="utf-8") as f:
            meta = json.load(f)
        presolve_path = sub / "presolve.py"
        code = (
            presolve_path.read_text(encoding="utf-8")
            if presolve_path.is_file()
            else (meta.get("result") or {}).get("presolve_code", "")
        )
        result = meta.get("result") or {}
        individuals.append(
            Individual(
                ind_id=meta["id"],
                origin=meta.get("origin", "?"),
                generation=meta.get("generation"),
                parent_ids=list(meta.get("parent_ids") or []),
                dispatch_attempt=meta.get("dispatch_attempt", 0),
                digest=presolve_digest(code) if code else "?",
                artifact_id=artifact_id_of(code) if code else "?",
                cost_real=result.get("cost_real"),
                warnings=[str(w) for w in (result.get("warnings") or [])],
                error=result.get("error"),
            )
        )
    return individuals


def load_summary(run_dir: Path) -> dict:
    path = run_dir / "summary.json"
    if not path.is_file():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_human_tag_records(run_dir: Path, summary: dict) -> list[dict]:
    """Load the structured human-on-the-loop index, with summary fallback."""
    index_path = run_dir / "human_tags.json"
    if index_path.is_file():
        with open(index_path, encoding="utf-8") as f:
            payload = json.load(f)
        return list(payload.get("records") or [])

    records = []
    for ind in summary.get("population") or []:
        ind_id = ind.get("id")
        if ind_id is None:
            continue
        review_metadata = ind.get("review_metadata") or {}
        if not review_metadata:
            review_metadata = {
                "source_run": ind.get("source_run"),
                "source_id": ind.get("source_id"),
            }
        for tag in ind.get("human_tags") or []:
            status = str(tag.get("status", "open")).lower()
            records.append(
                {
                    "tag": tag,
                    "individual_id": int(ind_id),
                    "origin": ind.get("origin"),
                    "generation": ind.get("generation"),
                    "source_run": review_metadata.get("source_run"),
                    "source_id": review_metadata.get("source_id"),
                    "active": status in ACTIVE_TAG_STATUSES,
                }
            )
    return records


def node_label(ind: Individual) -> str:
    return f"`{ind.ind_id:05d}` {ind.origin} `{ind.artifact_id}` cost={cost_str(ind.cost_real)}"


def md_cell(value: object, *, limit: int | None = None) -> str:
    text = "" if value is None else str(value)
    text = text.replace("\n", " ").replace("|", "\\|").strip()
    if limit is not None and len(text) > limit:
        return text[: limit - 1].rstrip() + "…"
    return text or "-"


def render_overview(individuals: list[Individual], summary: dict) -> list[str]:
    digests = {i.digest for i in individuals}
    gens = [i.generation for i in individuals if i.generation is not None]
    finite_costs = [i.cost_real for i in individuals if i.cost_ok]
    lines = [
        "## 概览",
        "",
        f"- 个体总数: {len(individuals)}",
        f"- distinct presolve 数（按 digest）: {len(digests)}",
        f"- distinct artifact id 数: {len({i.artifact_id for i in individuals})}",
    ]
    if gens:
        lines.append(f"- generation 范围: {min(gens)} – {max(gens)}")
    if finite_costs:
        lines.append(f"- 最优 cost_real: {min(finite_costs):,.0f}")
    config = summary.get("config") or {}
    if config:
        interesting = {
            k: config[k]
            for k in ("population_size", "max_iterations", "init_presolve_count")
            if k in config
        }
        if interesting:
            lines.append(
                "- config: " + ", ".join(f"{k}={v}" for k, v in interesting.items())
            )
    lines.append("")
    return lines


def render_generation_diversity(individuals: list[Individual]) -> list[str]:
    lines = [
        "## 逐代多样性",
        "",
        "| generation | 新个体 | 累计 presolve digest | 累计 artifact id | cost min | cost median |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    by_gen: dict[int, list[Individual]] = defaultdict(list)
    no_gen = [i for i in individuals if i.generation is None]
    for ind in individuals:
        if ind.generation is not None:
            by_gen[ind.generation].append(ind)
    seen_digests: set[str] = set()
    seen_artifacts: set[str] = set()
    for gen in sorted(by_gen):
        group = by_gen[gen]
        seen_digests.update(i.digest for i in group)
        seen_artifacts.update(i.artifact_id for i in group)
        costs = sorted(i.cost_real for i in group if i.cost_ok)
        cost_min = f"{costs[0]:,.0f}" if costs else "-"
        cost_med = f"{statistics.median(costs):,.0f}" if costs else "-"
        lines.append(
            f"| {gen} | {len(group)} | {len(seen_digests)} | {len(seen_artifacts)} "
            f"| {cost_min} | {cost_med} |"
        )
    if no_gen:
        lines.append(f"\n（{len(no_gen)} 个个体缺少 generation 字段，未计入上表）")
    lines.append("")
    return lines


def render_lineage_tree(individuals: list[Individual]) -> list[str]:
    by_id = {i.ind_id: i for i in individuals}
    children: dict[int, list[int]] = defaultdict(list)
    has_parent_in_set: set[int] = set()
    for ind in individuals:
        for pid in ind.parent_ids:
            if pid in by_id:
                children[pid].append(ind.ind_id)
                has_parent_in_set.add(ind.ind_id)
    # Roots: baseline plus the first individual of each init presolve — in
    # practice any individual without a parent in the evaluated set.
    roots = sorted(
        (i for i in individuals if i.ind_id not in has_parent_in_set),
        key=lambda i: i.ind_id,
    )

    lines = ["## 谱系树", ""]
    if len(individuals) <= TREE_FOLD_THRESHOLD:
        lines.append("```")

        def walk(ind_id: int, depth: int) -> None:
            lines.append("  " * depth + node_label(by_id[ind_id]).replace("`", ""))
            for cid in sorted(children.get(ind_id, [])):
                walk(cid, depth + 1)

        for root in roots:
            walk(root.ind_id, 0)
        lines.append("```")
    else:
        lines.append(
            f"（共 {len(individuals)} 个节点，按 lineage 折叠：每个根显示其最优 "
            f"{TREE_FOLD_BEST} 个后代及后代总数）"
        )
        lines.append("")
        for root in roots:
            descendants: list[Individual] = []
            stack = list(children.get(root.ind_id, []))
            while stack:
                cid = stack.pop()
                descendants.append(by_id[cid])
                stack.extend(children.get(cid, []))
            ok = sorted(
                (d for d in descendants if d.cost_ok), key=lambda d: d.cost_real
            )
            n_bad = len(descendants) - len(ok)
            lines.append(f"- {node_label(root)} — 后代 {len(descendants)} 个（{n_bad} 个 cost=inf）")
            for d in ok[:TREE_FOLD_BEST]:
                lines.append(f"  - best: {node_label(d)}")
        lines.append("")
    lines.append("")
    return lines


def render_theme_clusters(
    individuals: list[Individual], presolve_history: list[dict]
) -> list[str]:
    # digest -> artifact_id / best cost over the individuals carrying it
    clusters: dict[str, set[str]] = defaultdict(set)
    best_cost: dict[str, float] = {}
    for ind in individuals:
        clusters[ind.artifact_id].add(ind.digest)
        if ind.cost_ok:
            best_cost[ind.artifact_id] = min(
                best_cost.get(ind.artifact_id, math.inf), ind.cost_real
            )

    # presolve_history verdicts, keyed by artifact_id (v7+ runs only)
    hist_by_artifact: dict[str, list[dict]] = defaultdict(list)
    for rec in presolve_history:
        hist_by_artifact[str(rec.get("artifact_id") or "?")].append(rec)

    lines = [
        "## 种群主题聚类（按 artifact id）",
        "",
        "| artifact_id | presolve 数 | 最优 cost | learnable | failure_mode 分布 |",
        "|---|---:|---:|---|---|",
    ]
    for artifact_id in sorted(clusters, key=lambda a: best_cost.get(a, math.inf)):
        cost = best_cost.get(artifact_id, math.inf)
        cost_cell = f"{cost:,.0f}" if math.isfinite(cost) else "inf"
        hist = hist_by_artifact.get(artifact_id, [])
        if hist:
            learnable_cell = (
                "yes" if any(r.get("learnable") for r in hist) else "no"
            )
            modes: dict[str, int] = defaultdict(int)
            for r in hist:
                mode = r.get("failure_mode")
                if mode:
                    modes[str(mode)] += 1
            modes_cell = ", ".join(f"{m}×{n}" for m, n in sorted(modes.items())) or "-"
        else:
            learnable_cell = "n/a"
            modes_cell = "n/a"
        lines.append(
            f"| `{artifact_id}` | {len(clusters[artifact_id])} | {cost_cell} "
            f"| {learnable_cell} | {modes_cell} |"
        )
    if not presolve_history:
        lines.append("")
        lines.append("（该 run 没有 presolve_history，learnable/failure_mode 列不可用）")
    lines.append("")
    return lines


def render_human_tags(run_dir: Path, summary: dict, individuals: list[Individual]) -> list[str]:
    records = load_human_tag_records(run_dir, summary)
    lines = ["## Human-on-the-loop 建议", ""]

    rounds = summary.get("human_review_rounds") or []
    if rounds:
        lines += [
            "### 介入记录",
            "",
            "| review_id | time | source | tag changes |",
            "|---|---|---|---:|",
        ]
        for item in rounds:
            changes = item.get("tag_changes")
            n_changes = len(changes) if isinstance(changes, list) else ""
            lines.append(
                "| "
                f"{md_cell(item.get('review_id'))} | "
                f"{md_cell(item.get('created_at') or item.get('saved_at'))} | "
                f"{md_cell(item.get('source'))} | "
                f"{n_changes} |"
            )
        lines.append("")

    if not records:
        lines.append("没有结构化 human tags。")
        lines.append("")
        return lines

    by_id = {ind.ind_id: ind for ind in individuals}
    records = sorted(
        records,
        key=lambda rec: (
            str((rec.get("tag") or {}).get("source") or ""),
            str((rec.get("tag") or {}).get("created_at") or ""),
            int(rec.get("individual_id") or 0),
            str((rec.get("tag") or {}).get("id") or ""),
        ),
    )
    active_count = sum(1 for rec in records if rec.get("active"))
    lines += [
        f"结构化 tag 共 {len(records)} 条，其中 active/open {active_count} 条。",
        "",
        "| target | source target | status | scope | severity | tag | title |",
        "|---:|---|---|---|---|---|---|",
    ]
    for rec in records:
        tag = rec.get("tag") or {}
        target_id = int(rec.get("individual_id") or 0)
        target = f"`{target_id:05d}`"
        ind = by_id.get(target_id)
        if ind:
            target += f" `{ind.artifact_id}`"
        source_run = rec.get("source_run")
        source_id = rec.get("source_id")
        source_target = (
            f"`{source_run}`:`{int(source_id):05d}`"
            if source_run and source_id is not None
            else "-"
        )
        lines.append(
            "| "
            f"{target} | "
            f"{source_target} | "
            f"{md_cell(tag.get('status', 'open'))} | "
            f"{md_cell(tag.get('scope', 'both'))} | "
            f"{md_cell(tag.get('severity', 'medium'))} | "
            f"`{md_cell(tag.get('id'))}` | "
            f"{md_cell(tag.get('title'), limit=90)} |"
        )

    lines += ["", "### 建议内容", ""]
    for rec in records:
        tag = rec.get("tag") or {}
        target_id = int(rec.get("individual_id") or 0)
        source = tag.get("source") or tag.get("created_at") or "human intervention"
        lines.append(
            f"- `{tag.get('id', '?')}` -> `{target_id:05d}` "
            f"({tag.get('status', 'open')}, {tag.get('scope', 'both')}, {tag.get('severity', 'medium')}), "
            f"source: {source}"
        )
        if tag.get("instruction"):
            lines.append(f"  - instruction: {md_cell(tag.get('instruction'))}")
        if tag.get("rationale"):
            lines.append(f"  - rationale: {md_cell(tag.get('rationale'))}")
        if tag.get("deactivation_reason"):
            lines.append(f"  - deactivated: {md_cell(tag.get('deactivation_reason'))}")
    lines.append("")
    return lines


def render_violations(run_dir: Path, individuals: list[Individual]) -> list[str]:
    lines = ["## 违规记录", ""]
    n_checker = 0
    n_error = 0
    for ind in sorted(individuals, key=lambda i: i.ind_id):
        checker = [w for w in ind.warnings if w.startswith("[checker]")]
        if not checker and not ind.error:
            continue
        lines.append(f"- `{ind.ind_id:05d}` ({ind.origin}, `{ind.artifact_id}`):")
        for w in checker:
            n_checker += 1
            lines.append(f"  - {w}")
        if ind.error:
            n_error += 1
            lines.append(f"  - error: {ind.error}")
    if n_checker == 0 and n_error == 0:
        lines.append("没有 [checker] 警告或评估错误。")
    else:
        lines.insert(2, f"[checker] 警告 {n_checker} 条，评估错误 {n_error} 个个体：")
        lines.insert(3, "")

    rv_path = run_dir / "rule_violations.json"
    if rv_path.is_file():
        with open(rv_path, encoding="utf-8") as f:
            rv = json.load(f)
        entries = rv.get("individuals") or []
        failed = [e for e in entries if e.get("status") == "FAILED"]
        errors = [e for e in entries if e.get("status") == "judge_error"]
        lines += [
            "",
            f"### LLM 硬规则判定（{rv_path.name}，model={rv.get('model', '?')}）",
            "",
            f"- 判定个体 {len(entries)} 个：FAILED {len(failed)}，judge_error {len(errors)}",
        ]
        if rv.get("killed"):
            lines.append(f"- 已被 kill 的 id: {rv['killed']}")
        for e in failed:
            lines.append(f"- `{e.get('id'):05d}` ({e.get('origin', '?')}): FAILED")
            for viol in e.get("violations") or []:
                lines.append(f"  - rule: {viol.get('rule', '?')}")
    else:
        lines += [
            "",
            "（未找到 rule_violations.json；可用 rule_violation_check.py 生成 LLM 硬规则判定）",
        ]
    lines.append("")
    return lines


def build_report(run_dir: Path) -> str:
    individuals = load_individuals(run_dir)
    if not individuals:
        raise SystemExit(f"no evaluated individuals found in {run_dir}")
    summary = load_summary(run_dir)
    presolve_history = summary.get("presolve_history") or []
    ph_path = run_dir / "presolve_history.json"
    if not presolve_history and ph_path.is_file():
        with open(ph_path, encoding="utf-8") as f:
            presolve_history = json.load(f)

    parts = [
        f"# 演化谱系报告: {run_dir.name}",
        "",
        f"run 目录: `{run_dir}`",
        "",
    ]
    parts += render_overview(individuals, summary)
    parts += render_generation_diversity(individuals)
    parts += render_lineage_tree(individuals)
    parts += render_theme_clusters(individuals, presolve_history)
    parts += render_human_tags(run_dir, summary, individuals)
    parts += render_violations(run_dir, individuals)
    return "\n".join(parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Lineage / diversity / violation report for an evolution run."
    )
    parser.add_argument("run_dir", type=Path, help="run directory, e.g. static/runs/v4/<name>")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="write the markdown report to this path (default: stdout)",
    )
    args = parser.parse_args(argv)

    run_dir: Path = args.run_dir
    if not run_dir.is_dir():
        raise SystemExit(f"not a directory: {run_dir}")

    report = build_report(run_dir)
    if args.out:
        args.out.write_text(report, encoding="utf-8")
        print(f"report written to {args.out}")
    else:
        print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
