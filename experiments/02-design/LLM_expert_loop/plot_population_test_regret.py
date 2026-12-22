"""Compare the actual current populations on the archived paired test panel."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import compare_test_populations as replay
from compare_codex_batches import load_batches

HERE = Path(__file__).resolve().parent
REVERSE = HERE / "reverse_astra_deepseek-001"
ASTRA = REVERSE / "analysis/figure-g000-g018"
ASTRA_FINAL = REVERSE / "analysis/figure-g019-final-population"
HUMAN = HERE / "analysis/human_branch_tree_with_evolution"
CODEX = REVERSE / "analysis/cross-model-study/codex-autonomous-evolve"
OUT = REVERSE / "analysis/cross-model-study/population-test-regret"
NAMES = {
    "deepseek_astra": ("DeepSeek + Astra-high expert", "#176eac", "o"),
    "astra_deepseek": ("Astra + DeepSeek expert", "#c35e1d", "s"),
    "codex": ("Codex autonomous (g07 run)", "#158568", "D"),
    "human": ("DeepSeek + human expert", "#495460", "^"),
}


def read_rows(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def archived_curve(source, old_method, series, grid, panel_bounds):
    candidates = {}
    for r in read_rows(source / "candidates.csv"):
        if r.get("method") == old_method:
            key = (int(r["generation"]), str(r["candidate_id"]), r["code_key"])
            assert key not in candidates
            candidates[key] = r
    tests = defaultdict(dict)
    for r in read_rows(source / "tests.csv"):
        if r.get("method") != old_method:
            continue
        key = (int(r["generation"]), str(r["candidate_id"]), r["code_key"])
        pair = (r["instance"], int(r["seed"]))
        assert key in candidates and pair in grid and pair not in tests[key]
        assert math.isclose(float(r["dlp"]), panel_bounds[pair[0]], rel_tol=1e-12)
        regret = float(r["cost"]) / panel_bounds[pair[0]]
        assert math.isclose(float(r["regret"]), regret, rel_tol=1e-12)
        tests[key][pair] = regret
    groups = defaultdict(list)
    for key, candidate in candidates.items():
        generation, identifier, code_key = key
        status = candidate.get("status", "ok")
        if status == "ok":
            assert tests[key].keys() == grid, (series, key)
            regret = fmean(tests[key].values())
            assert math.isclose(regret, float(candidate.get("mean_regret")
                                             or candidate["mean_cost_over_dlp"]), rel_tol=1e-12)
        else:
            assert status == "failed" and candidate["error"], (series, key, status)
            regret = None
        groups[generation].append(dict(
            series=series, generation=generation, candidate_id=identifier, code_key=code_key,
            completed_cases=len(tests[key]), status=status, mean_regret=regret,
            error=candidate.get("error", ""), archive=str(source.relative_to(HERE)),
        ))
    return groups


def assert_membership(groups, run):
    for generation, snapshot in replay.load_populations(run, 19).items():
        expected = {(str(i["id"]), replay.digest(replay.pair_codes(i))) for i in snapshot["population"]}
        assert expected == {(r["candidate_id"], r["code_key"]) for r in groups[generation]}, (run, generation)


def plot(curves, extended):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter, MaxNLocator

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none", "axes.labelcolor": "#202b36",
                         "xtick.color": "#536070", "ytick.color": "#536070"})
    height = 7.5 if extended else 4.65
    fig, axes = plt.subplots(2 if extended else 1, figsize=(11.25, height),
                             gridspec_kw={"height_ratios": [1, 1.32]} if extended else None)
    axes = list(axes) if extended else [axes]
    keys = ["deepseek_astra", "astra_deepseek"] + (["codex", "human"] if extended else [])
    title = "Best test regret by generation" if extended else "Best test regret with reciprocal AI experts"
    fig.text(.102, .965, title, fontsize=17, weight="bold", color="#1e2a36", va="top")
    fig.text(.102, .919 if extended else .90,
             "Basic 081–085  ·  seeds 111 and 222  ·  minimum mean Cost / DLP within each current population",
             fontsize=9.5, color="#516071", va="top")

    for index, ax in enumerate(axes):
        zoom = extended and index == 1
        left = 2 if zoom else 0
        if not extended:
            prefix = [r for r in curves["human"] if r["generation"] <= 5]
            ax.plot([r["generation"] for r in prefix], [r["mean_regret"] for r in prefix],
                    "--", color=NAMES["deepseek_astra"][1], alpha=.65, lw=1.65,
                    label="Shared DeepSeek prefix before Astra-high review")
        for key in keys:
            rows = [r for r in curves[key] if r["generation"] >= left]
            label, color, marker = NAMES[key]
            ax.plot([r["generation"] for r in rows], [r["mean_regret"] for r in rows],
                    color=color, marker=marker, lw=2, markersize=4.3, label=label,
                    markeredgecolor="white", markeredgewidth=.55, zorder=3)
        for g in (5, 11, 15):
            ax.axvline(g, color="#aab8c5", lw=.8, ls=(0, (3, 3)), zorder=1)
            if zoom or not extended:
                ax.text(g + .12, .952, f"G{g:02d} review", transform=ax.get_xaxis_transform(),
                        color="#516071", fontsize=8, va="top")
        if zoom:
            ax.set_title("Detail from generation 2", loc="left", fontsize=10, color="#516071", pad=8)
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
        else:
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        ax.yaxis.set_major_locator(MaxNLocator(6))
        ax.set_ylabel("Mean Cost / DLP")
        ax.set_xlim(left - .21, 19.22)
        ax.set_xticks(range(left, 20))
        ax.grid(axis="y", color="#dbe3eb", lw=.65)
        ax.spines["bottom"].set_color("#c5d0da")
        ax.spines["left"].set_color("#c5d0da")
        if index == 0:
            handles, labels = ax.get_legend_handles_labels()
            ax.legend(handles, labels, loc="lower left", bbox_to_anchor=(0, 1.035),
                      ncol=2 if extended else 3, frameon=False, fontsize=8.5,
                      borderaxespad=0, columnspacing=1.25)
    axes[-1].set_xlabel("Generation / Codex submission batch")
    footer = ("Dashed verticals mark AI expert reviews after the plotted generation. "
              "Human g17/g18 include failed replays."
              if extended else
              "Reviews occur after G05, G11 and G15. DeepSeek + Astra-high stops at G18.")
    fig.text(.102, .023, footer, color="#516071", fontsize=8.5)
    fig.subplots_adjust(left=.102, right=.98, bottom=.13 if not extended else .09,
                        top=.78 if not extended else .79, hspace=.49)
    output = OUT / ("population_regret_four_runs.svg" if extended else "population_regret_reciprocal_experts.svg")
    fig.savefig(output, metadata={"Date": None})
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((ASTRA / "protocol.json").read_text())
    core = {k: v for k, v in protocol.items() if k not in ("fingerprint", "max_generation", "runs")}
    assert replay.digest(core) == protocol["fingerprint"]
    for source in (HUMAN, CODEX):
        other = json.loads((source / "protocol.json").read_text())
        assert other["fingerprint"] == protocol["fingerprint"]
        assert all(other[k] == v for k, v in core.items())
    final_protocol = json.loads((ASTRA_FINAL / "summary.json").read_text())["protocol"]
    assert all(final_protocol[k] == v for k, v in core.items())
    panel = [Path(x) for x in protocol["panel"]]
    for file, digest in protocol["panel_files"].items():
        assert replay.sha256(panel[0].parent / file) == digest
    dlp = json.loads((HUMAN / "dlp.json").read_text())
    assert dlp["instances"] == [p.name for p in panel]
    assert dlp["costs"] == json.loads((ASTRA / "dlp.json").read_text())["costs"]
    assert dlp["panel_key"] == replay.digest(protocol["panel_files"])
    bounds = dict(zip(dlp["instances"], dlp["costs"], strict=True))
    grid = {(p.name, s) for p in panel for s in protocol["seeds"]}
    sources = [
        (ASTRA, "guided", "astra_deepseek"),
        (ASTRA_FINAL, None, "astra_deepseek"),
        (HUMAN, "astra_g005", "deepseek_astra"),
        (HUMAN, "human", "human"),
        (CODEX, "codex_autonomous", "codex"),
    ]
    groups = defaultdict(dict)
    for source, old_method, series in sources:
        part = archived_curve(source, old_method, series, grid, bounds)
        assert not (groups[series].keys() & part.keys())
        groups[series].update(part)
    assert_membership(groups["astra_deepseek"], REVERSE / "runs/astra-deepseek-001")
    assert_membership(groups["deepseek_astra"], HERE / "runs/human-astra-high-001-g005")
    assert_membership(groups["human"], replay.HUMAN)
    codex_members, _ = load_batches(OUT, core, protocol["fingerprint"])
    assert {(r["generation"], r["candidate_id"], r["code_key"]) for r in codex_members} == {
        (r["generation"], r["candidate_id"], r["code_key"])
        for group in groups["codex"].values() for r in group
    }
    assert {(r["candidate_id"], r["code_key"]) for r in groups["deepseek_astra"][5]} == {
        (r["candidate_id"], r["code_key"]) for r in groups["human"][5]
    }
    expected = {"astra_deepseek": range(20), "deepseek_astra": range(5, 19),
                "human": range(20), "codex": range(1, 8)}
    curves = {}
    evidence = []
    for series, generations in expected.items():
        assert sorted(groups[series]) == list(generations)
        curve = []
        for generation in generations:
            group = groups[series][generation]
            evidence.extend(group)
            valid = [r for r in group if r["status"] == "ok"]
            best = min(valid, key=lambda r: (r["mean_regret"], r["candidate_id"]))
            curve.append(dict(series=series, generation=generation,
                              mean_regret=best["mean_regret"], candidate_id=best["candidate_id"],
                              code_key=best["code_key"], population_size=len(group),
                              successful=len(valid), failed=len(group) - len(valid)))
        curves[series] = curve
    for filename, data in [
        ("generation_best_regret.csv", [r for curve in curves.values() for r in curve]),
        ("candidate_regret_audit.csv", evidence),
    ]:
        with (OUT / filename).open("w", newline="") as file:
            writer = csv.DictWriter(file, list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    for extended in (False, True):
        plot(curves, extended)


if __name__ == "__main__":
    main()
