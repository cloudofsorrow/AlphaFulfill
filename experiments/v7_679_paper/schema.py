"""Stable result schemas for E1--E4 long-form output."""

from __future__ import annotations


SEED_RESULT_FIELDS = (
    "run_id",
    "experiment",
    "scenario",
    "instance_name",
    "instance_seed",
    "arrival_seed",
    "algorithm_id",
    "algorithm_source",
    "source_sha256",
    "instance_sha256",
    "horizon_periods",
    "n_regions",
    "n_real_facilities",
    "n_items",
    "max_order_size",
    "cost",
    "dlp_cost",
    "regret_vs_dlp",
    "n_arrivals",
    "n_units",
    "split_order_rate_any",
    "packages_per_order_all",
    "real_fc_per_order",
    "multi_item_consolidation_rate",
    "fictitious_unit_rate",
    "fictitious_order_rate",
    "ending_inventory_rate",
    "dispatch_total_sec",
    "dispatch_ms_per_order",
    "offline_solve_sec",
    "offline_policy_build_sec",
    "offline_total_sec",
    "status",
    "error_type",
    "created_at",
)

E3_EXTRA_FIELDS = (
    "individual_id",
    "parent_id",
    "generation",
    "origin",
    "mutation_label",
    "delta_cost",
    "delta_cost_ratio",
)

E4_EXTRA_FIELDS = (
    "shock_type",
    "shock_time",
    "pre_cost",
    "post_cost",
    "post_cost_per_order",
    "post_fictitious_unit_rate",
)

TIMING_FIELDS = (
    "run_id",
    "experiment",
    "scenario",
    "instance_name",
    "algorithm_id",
    "repetition",
    "offline_solve_sec",
    "offline_policy_build_sec",
    "offline_total_sec",
    "dispatch_ms_per_order",
    "status",
    "created_at",
)

