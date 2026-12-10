"""Publication-style visualizations for the V7-679 E1--E4 experiments.

The script reads only persisted CSV results and never changes experiment data.
By default E2 is restricted to the balanced instance_seed=41001 snapshot used by
the current report. Pass ``--e2-instance-seed all`` after E2 finishes to use all
completed instances.
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiments" / "results" / "v7_679_paper"
DEFAULT_OUT = ROOT / "report"
DEFAULT_PREFIX = "v7-679_E1-E4_"

ALGORITHM_ORDER = [
    "v7_00679", "amil_nu_0", "amil_nu_001", "amil_nu_01", "amil_nu_1",
    "dpfc", "dilate", "forceopen", "independent", "myopic_js", "myopic_ma",
]
ALGORITHM_LABELS = {
    "v7_00679": "V7-679", "amil_nu_0": "Amil ν=0",
    "amil_nu_001": "Amil ν=0.01", "amil_nu_01": "Amil ν=0.1",
    "amil_nu_1": "Amil ν=1", "dpfc": "DPFC", "dilate": "DILATE",
    "forceopen": "ForceOpen", "independent": "Independent",
    "myopic_js": "Myopic-JS", "myopic_ma": "Myopic-MaRepo",
}
COLORS = {
    "v7_00679": "#1f5aa6", "dpfc": "#d1495b", "dilate": "#2a9d8f",
    "amil_nu_0": "#e9a23b", "amil_nu_001": "#f0b85a",
    "amil_nu_01": "#c98216", "amil_nu_1": "#8c5a12",
    "forceopen": "#8f63b8", "independent": "#777777",
    "myopic_js": "#99a3ad", "myopic_ma": "#bcc2c7",
}
MARKERS = {"v7_00679": "o", "dpfc": "s", "dilate": "^", "amil_nu_0": "D"}
SHOCK_ORDER = [
    "volume_up", "volume_down", "single_to_multi", "multi_to_single",
    "hot_item", "region_shift",
]
SHOCK_LABELS = {
    "volume_up": "Volume up", "volume_down": "Volume down",
    "single_to_multi": "Single→multi", "multi_to_single": "Multi→single",
    "hot_item": "Hot item", "region_shift": "Region shift",
}


def _style() -> None:
    plt.rcParams.update({
        "figure.dpi": 140, "savefig.dpi": 300, "font.size": 9.5,
        "axes.titlesize": 11, "axes.labelsize": 10, "legend.fontsize": 8.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.22, "grid.linewidth": 0.7,
        "figure.facecolor": "white", "axes.facecolor": "white",
    })


def _save(fig: plt.Figure, out_dir: Path, prefix: str, stem: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for suffix in ("png", "pdf"):
        path = out_dir / f"{prefix}{stem}.{suffix}"
        fig.savefig(path, bbox_inches="tight", facecolor="white")
        paths.append(path)
    plt.close(fig)
    return paths


def _label(algorithm: str) -> str:
    return ALGORITHM_LABELS.get(algorithm, algorithm)


def _color(algorithm: str) -> str:
    return COLORS.get(algorithm, "#555555")


def _mean_ci(data: pd.DataFrame, keys: list[str], fields: list[str]) -> pd.DataFrame:
    records = []
    for group_key, group in data.groupby(keys, sort=False):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        row = dict(zip(keys, group_key))
        row["n_runs"] = len(group)
        for field in fields:
            values = pd.to_numeric(group[field], errors="coerce").dropna()
            mean = float(values.mean())
            half = 1.96 * float(values.std(ddof=1)) / math.sqrt(len(values)) if len(values) > 1 else 0.0
            row[f"mean_{field}"] = mean
            row[f"low_{field}"] = mean - half
            row[f"high_{field}"] = mean + half
        records.append(row)
    return pd.DataFrame(records)


def plot_e1(out_dir: Path, prefix: str) -> list[Path]:
    path = RESULTS / "E1_main_table" / "aggregate" / "algorithm_summary.csv"
    data = pd.read_csv(path).set_index("algorithm_id").loc[ALGORITHM_ORDER].reset_index()
    labels = [_label(a) for a in data.algorithm_id]
    y = np.arange(len(data))
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2), sharey=True)
    panels = [
        ("mean_regret_vs_dlp", "Regret / DLP", False),
        ("mean_dispatch_ms_per_order", "Dispatch (ms/order, log scale)", True),
        ("mean_offline_total_sec", "Offline presolve (seconds, log scale)", True),
    ]
    for ax, (field, title, log_scale) in zip(axes.flat[:3], panels):
        values = data[field].to_numpy(float)
        ax.scatter(values, y, c=[_color(a) for a in data.algorithm_id], s=43, zorder=3)
        if log_scale:
            ax.set_xscale("log")
        ax.set_title(title)
        ax.set_yticks(y, labels)
    ax = axes.flat[3]
    split = 100 * data.mean_split_order_rate_any.to_numpy(float)
    dummy = 100 * data.mean_fictitious_unit_rate.to_numpy(float)
    ax.scatter(split, y - 0.13, marker="o", s=34, color="#3b77b8", label="Split orders")
    ax.scatter(dummy, y + 0.13, marker="s", s=30, color="#dc7b29", label="Dummy units")
    ax.set_title("Fulfillment outcomes (%)")
    ax.set_yticks(y, labels)
    ax.legend(frameon=False, loc="lower right")
    axes[0, 0].invert_yaxis()
    fig.suptitle("E1 — Canonical scenario baseline comparison", fontsize=14, y=1.01)
    fig.tight_layout()
    return _save(fig, out_dir, prefix, "E1_main_metrics")


_SCENARIO_RE = re.compile(
    r"(?P<kind>city_sweep|facility_sweep|large)_(?P<city>\d+)city_"
    r"(?P<fc>\d+)fc_(?P<item>\d+)item_h(?P<horizon>\d+)_n(?P<qmax>\d+)"
)


def _load_e2(instance_seed: int | None) -> pd.DataFrame:
    path = RESULTS / "E2_scaling" / "raw" / "seed_results.csv"
    data = pd.read_csv(path)
    data = data[data.status.eq("ok")].copy()
    if instance_seed is not None:
        data = data[data.instance_seed.eq(instance_seed)].copy()
    parsed = data.scenario.str.extract(_SCENARIO_RE)
    if parsed.isna().any(axis=None):
        bad = data.loc[parsed.isna().any(axis=1), "scenario"].unique().tolist()
        raise ValueError(f"Unrecognized E2 scenarios: {bad}")
    for field in ("city", "fc", "item", "horizon", "qmax"):
        data[field] = parsed[field].astype(int)
    data["kind"] = parsed["kind"]
    return data


def _line_with_ci(ax, data: pd.DataFrame, x: str, field: str, algorithm: str) -> None:
    subset = data[data.algorithm_id.eq(algorithm)].sort_values(x)
    if subset.empty:
        return
    xx = subset[x].to_numpy(float)
    yy = subset[f"mean_{field}"].to_numpy(float)
    low = subset[f"low_{field}"].to_numpy(float)
    high = subset[f"high_{field}"].to_numpy(float)
    ax.plot(
        xx, yy, label=_label(algorithm), color=_color(algorithm), linewidth=2,
        marker=MARKERS.get(algorithm, "o"), markersize=4.5,
    )
    ax.fill_between(xx, low, high, color=_color(algorithm), alpha=0.13, linewidth=0)


def plot_e2(out_dir: Path, prefix: str, instance_seed: int | None) -> list[Path]:
    raw = _load_e2(instance_seed)
    algorithms = ["v7_00679", "dpfc", "dilate"]
    fields = ["regret_vs_dlp", "dispatch_ms_per_order", "offline_total_sec"]
    outputs: list[Path] = []

    small = raw[raw.kind.isin(["city_sweep", "facility_sweep"])]
    small_agg = _mean_ci(small, ["kind", "city", "fc", "algorithm_id"], fields)
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.0))
    for col, (kind, x, xlabel, title) in enumerate([
        ("city_sweep", "city", "Number of cities", "City scaling"),
        ("facility_sweep", "fc", "Number of real FCs", "Facility scaling"),
    ]):
        subset = small_agg[small_agg.kind.eq(kind)]
        for algorithm in algorithms:
            _line_with_ci(axes[0, col], subset, x, "regret_vs_dlp", algorithm)
            _line_with_ci(axes[1, col], subset, x, "dispatch_ms_per_order", algorithm)
        axes[0, col].set_title(title)
        axes[0, col].set_ylabel("Regret / DLP")
        axes[1, col].set_ylabel("Dispatch (ms/order)")
        axes[1, col].set_yscale("log")
        axes[1, col].set_xlabel(xlabel)
        axes[0, col].set_xticks(sorted(subset[x].unique()))
        axes[1, col].set_xticks(sorted(subset[x].unique()))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("E2 — Small-scenario city and facility scaling", fontsize=14, y=1.08)
    fig.tight_layout()
    outputs += _save(fig, out_dir, prefix, "E2_city_facility_scaling")

    large = raw[raw.kind.eq("large")]
    agg = _mean_ci(large, ["horizon", "qmax", "algorithm_id"], fields)
    horizons = sorted(agg.horizon.unique())
    qmaxes = sorted(agg.qmax.unique())

    for field, ylabel, stem in [
        ("regret_vs_dlp", "Regret / DLP", "E2_horizon_regret"),
        ("dispatch_ms_per_order", "Dispatch (ms/order)", "E2_horizon_dispatch"),
    ]:
        fig, axes = plt.subplots(1, len(qmaxes), figsize=(13.0, 3.8), sharey=True)
        for ax, qmax in zip(axes, qmaxes):
            subset = agg[agg.qmax.eq(qmax)]
            for algorithm in algorithms:
                _line_with_ci(ax, subset, "horizon", field, algorithm)
            ax.set_xscale("log")
            if field == "dispatch_ms_per_order":
                ax.set_yscale("log")
            ax.set_title(f"q_max = {qmax}")
            ax.set_xlabel("Horizon H (log scale)")
            ax.set_xticks(horizons)
        axes[0].set_ylabel(ylabel)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.04))
        fig.suptitle(f"E2 — {ylabel} versus horizon", fontsize=14, y=1.12)
        fig.tight_layout()
        outputs += _save(fig, out_dir, prefix, stem)

    for field, ylabel, stem, log_y in [
        ("regret_vs_dlp", "Regret / DLP", "E2_qmax_regret", False),
        ("offline_total_sec", "Offline presolve (seconds)", "E2_qmax_offline", True),
    ]:
        fig, axes = plt.subplots(1, len(horizons), figsize=(15.0, 3.8), sharey=True)
        for ax, horizon in zip(axes, horizons):
            subset = agg[agg.horizon.eq(horizon)]
            for algorithm in algorithms:
                _line_with_ci(ax, subset, "qmax", field, algorithm)
            if log_y:
                ax.set_yscale("log")
            ax.set_title(f"H = {horizon:,}")
            ax.set_xlabel("Maximum order size q_max")
            ax.set_xticks(qmaxes)
        axes[0].set_ylabel(ylabel + (" (log scale)" if log_y else ""))
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.04))
        fig.suptitle(f"E2 — {ylabel} versus maximum order size", fontsize=14, y=1.12)
        fig.tight_layout()
        outputs += _save(fig, out_dir, prefix, stem)
    return outputs


def plot_e3(out_dir: Path, prefix: str) -> list[Path]:
    path = RESULTS / "E3_lineage" / "aggregate" / "lineage_summary.csv"
    data = pd.read_csv(path).sort_values("generation")
    x = np.arange(len(data))
    ids = data.individual_id.astype(int).astype(str).tolist()
    outputs: list[Path] = []

    fig = plt.figure(figsize=(15.5, 8.4))
    grid = fig.add_gridspec(2, 2, width_ratios=[3.5, 1.15], hspace=0.20, wspace=0.08)
    axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[1, 0])]
    key_ax = fig.add_subplot(grid[:, 1])
    ax = axes[0]
    ax.plot(x, data.mean_cost, color="#1f5aa6", marker="o", linewidth=2, label="Held-out cost")
    ax.set_ylabel("Mean cost")
    ax.ticklabel_format(style="plain", axis="y", useOffset=False)
    ax2 = ax.twinx()
    ax2.plot(x, data.mean_regret_vs_dlp, color="#d1495b", marker="s", linewidth=1.6,
             linestyle="--", label="Held-out regret / DLP")
    ax2.set_ylabel("Regret / DLP", color="#d1495b")
    ax2.spines["right"].set_visible(True)
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [line.get_label() for line in lines], frameon=False, loc="best")
    ax.set_title("Held-out cost and regret")
    for idx, individual_id in enumerate(ids):
        ax.annotate(str(idx + 1), (idx, data.mean_cost.iloc[idx]), xytext=(0, 7),
                    textcoords="offset points", ha="center", fontsize=7.5, color="#1f5aa6")

    ax = axes[1]
    ax.plot(x, data.mean_dispatch_ms_per_order, color="#2a9d8f", marker="^", linewidth=2,
            label="Dispatch ms/order")
    ax.plot(x, 1000 * data.mean_offline_total_sec, color="#e9a23b", marker="D", linewidth=2,
            label="Offline presolve (ms)")
    ax.set_yscale("log")
    ax.set_ylabel("Runtime (ms, log scale)")
    ax.set_xlabel("Lineage individual (oldest → newest)")
    ax.legend(frameon=False, ncol=2)
    ax.set_xticks(x, ids)
    for idx, value in enumerate(data.mean_dispatch_ms_per_order):
        ax.annotate(str(idx + 1), (idx, value), xytext=(0, -13),
                    textcoords="offset points", ha="center", fontsize=7.5, color="#207f78")
    key_ax.axis("off")
    key_ax.set_title("Mutation key", loc="left", fontsize=11, pad=10)
    key_lines = [
        f"{idx + 1}.  v7-{int(row.individual_id):03d}\n     {str(row.mutation_label)}"
        for idx, row in data.reset_index(drop=True).iterrows()
    ]
    key_ax.text(0.0, 0.99, "\n\n".join(key_lines), transform=key_ax.transAxes,
                va="top", ha="left", fontsize=7.4, linespacing=1.15)
    fig.suptitle("E3 — V7-679 held-out lineage trajectory", fontsize=14, y=1.01)
    fig.tight_layout()
    outputs += _save(fig, out_dir, prefix, "E3_lineage_trajectory")

    cost_change = data.mean_cost.pct_change().mul(100)
    dispatch_change = data.mean_dispatch_ms_per_order.pct_change().mul(100)
    fig, axes = plt.subplots(2, 1, figsize=(12.0, 6.8), sharex=True)
    for ax, values, title, color in [
        (axes[0], cost_change, "Child − parent cost change", "#1f5aa6"),
        (axes[1], dispatch_change, "Child − parent dispatch-time change", "#2a9d8f"),
    ]:
        bar_colors = ["#2a9d8f" if value < 0 else "#d1495b" for value in values.fillna(0)]
        ax.bar(x[1:], values.iloc[1:], color=bar_colors[1:], width=0.68)
        ax.axhline(0, color="#333333", linewidth=0.8)
        ax.set_ylabel("Change (%)")
        ax.set_title(title)
    axes[1].set_yscale("symlog", linthresh=10, linscale=1.0)
    axes[1].set_xticks(x[1:], [f"{ids[i-1]}→{ids[i]}" for i in range(1, len(ids))], rotation=35, ha="right")
    axes[1].set_xlabel("Mutation edge")
    fig.suptitle("E3 — Direct child-parent changes (negative means improvement)", fontsize=14, y=1.01)
    fig.tight_layout()
    outputs += _save(fig, out_dir, prefix, "E3_child_parent_changes")
    return outputs


def plot_e4(out_dir: Path, prefix: str) -> list[Path]:
    path = RESULTS / "E4_late_shift" / "aggregate" / "shock_algorithm_summary.csv"
    data = pd.read_csv(path)
    algorithms = ["v7_00679", "amil_nu_0", "dpfc", "dilate"]
    x = np.arange(len(SHOCK_ORDER))
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))
    panels = [
        ("mean_regret_vs_dlp", "Full-horizon regret / DLP"),
        ("mean_post_cost_per_order", "Post-shock cost / order"),
        ("mean_post_fictitious_unit_rate", "Post-shock dummy unit rate (%)"),
    ]
    for ax, (field, ylabel) in zip(axes, panels):
        for algorithm in algorithms:
            indexed = data[data.algorithm_id.eq(algorithm)].set_index("shock_type").reindex(SHOCK_ORDER)
            values = indexed[field].to_numpy(float)
            if field == "mean_post_fictitious_unit_rate":
                values *= 100
            ax.plot(x, values, color=_color(algorithm), marker=MARKERS.get(algorithm, "o"),
                    linewidth=2, markersize=4.5, label=_label(algorithm))
        ax.set_ylabel(ylabel)
        ax.set_xticks(x, [SHOCK_LABELS[s] for s in SHOCK_ORDER], rotation=32, ha="right")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.suptitle("E4 — Frozen-presolve policies under late demand shifts", fontsize=14, y=1.10)
    fig.tight_layout()
    return _save(fig, out_dir, prefix, "E4_shock_comparison")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--prefix", default=DEFAULT_PREFIX)
    parser.add_argument(
        "--e2-instance-seed", default="41001",
        help="Balanced E2 snapshot seed, or 'all' to aggregate every completed instance.",
    )
    args = parser.parse_args()
    instance_seed = None if args.e2_instance_seed.lower() == "all" else int(args.e2_instance_seed)
    _style()
    paths = []
    paths += plot_e1(args.output_dir, args.prefix)
    paths += plot_e2(args.output_dir, args.prefix, instance_seed)
    paths += plot_e3(args.output_dir, args.prefix)
    paths += plot_e4(args.output_dir, args.prefix)
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
