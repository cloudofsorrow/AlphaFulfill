"""Frozen defaults shared by instance generation, execution, and reports."""

from __future__ import annotations

from pathlib import Path
import os


REPO_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = REPO_ROOT / "experiments"
RESULT_ROOT = Path(os.environ.get(
    "ALPHAFULFILL_RESULT_ROOT",
    str(PROJECT_ROOT / "results" / "v7_679_paper"),
))

RUN_DIR = REPO_ROOT / (
    "static/runs/v7/"
    "deepseek-v4-pro_20260824_095349_guided_g016-g019_human-simplify"
)
INDIVIDUAL_DIR = REPO_ROOT / "static/src/base_algorithm/our_method_e1"
BASE_ALGORITHM_DIR = REPO_ROOT / "static/src/base_algorithm"
INDIVIDUAL_ID = 679

INSTANCE_SEEDS = (41001, 41002, 41003, 41004, 41005)
ARRIVAL_SEEDS = (147, 505, 973, 1681, 2857, 4697, 5508, 6827, 8388, 9672)

E1_DIR = REPO_ROOT / "static/data/paper_common_instances"
E2_DIR = REPO_ROOT / "static/data/scale_instances"
E4_DIR = REPO_ROOT / "static/data/nonstationary_instances"

MA_DATA = REPO_ROOT / "baselines/multi_item_e_commerce_fulfillment"

E1_ALGORITHMS = (
    "v7_00679",
    "myopic_js",
    "myopic_ma",
    "independent",
    "dpfc",
    "dilate",
    "forceopen",
    "amil_nu_0",
    "amil_nu_001",
    "amil_nu_01",
    "amil_nu_1",
    "zhao_myopic",
)

E2_HORIZONS = (1_000, 10_000, 100_000, 1_000_000)
E2_MAX_ORDER_SIZES = (2, 5, 10)
E2_REGION_COUNTS = (10, 30, 99)
E2_REAL_FACILITY_COUNTS = (3, 5, 10)

EXPERIMENT_DIR_NAMES = {
    "E1": "E1_main_table",
    "E2": "E2_scaling",
    "E3": "E3_lineage",
    "E4": "E4_late_shift",
}

