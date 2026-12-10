"""Deployment-window diagnostics for online evolution.

The diagnostics are intentionally simple and data-driven.  They are not a
statistical change detector; they summarize what the deployment policy could
actually observe at a segment boundary, and are safe to pass into mutation
prompts or gate rules.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass
class WindowDiagnostics:
    """Observed-state summary at a deployment update point."""

    period: int
    window_start: int
    window_end: int
    n_periods: int
    n_arrivals: int
    arrival_rate: float
    lam_hat_window: np.ndarray
    lam_hat_history: np.ndarray
    lam_l1_distance: float
    region_shift_l1: float
    order_mix_shift_l1: float
    inventory_used_fraction: np.ndarray
    low_stock_fraction: float
    segment_cost: float | None = None
    segment_fallback_units: int | None = None
    segment_split_orders: int | None = None
    active_pair_name: str | None = None

    def to_prompt_dict(self) -> dict[str, Any]:
        """Compact JSON-friendly dict for prompts and logs."""
        payload = asdict(self)
        for key in ("lam_hat_window", "lam_hat_history", "inventory_used_fraction"):
            value = payload.get(key)
            if isinstance(value, np.ndarray):
                payload[key] = value.tolist()
        return payload


def build_window_diagnostics(
    view: Any,
    observed_arrivals: list[tuple[int, int, int]],
    *,
    period: int,
    window: int,
    segment_cost: float | None = None,
    segment_fallback_units: int | None = None,
    segment_split_orders: int | None = None,
    active_pair_name: str | None = None,
) -> WindowDiagnostics:
    """Build diagnostics from information visible at ``period``.

    ``observed_arrivals`` must contain only arrivals up to the current update
    point.  The function does not inspect the dynamic instance ground truth.
    """
    q_count, j_count = view.lam.shape
    window_start = max(0, int(period) - int(window))
    window_end = int(period)
    n_periods = max(1, window_end - window_start)

    window_arrivals = [
        (t, q, j)
        for t, q, j in observed_arrivals
        if window_start <= int(t) < window_end
    ]
    lam_window = _arrival_distribution(window_arrivals, q_count, j_count, n_periods)
    lam_history = _arrival_distribution(
        observed_arrivals,
        q_count,
        j_count,
        max(1, int(period)),
    )

    lam_l1 = float(np.abs(lam_window - view.lam).sum())
    region_shift = float(np.abs(lam_window.sum(axis=0) - view.lam.sum(axis=0)).sum())
    order_shift = float(np.abs(lam_window.sum(axis=1) - view.lam.sum(axis=1)).sum())

    used_fraction, low_stock_fraction = _inventory_diagnostics(view)

    return WindowDiagnostics(
        period=int(period),
        window_start=window_start,
        window_end=window_end,
        n_periods=n_periods,
        n_arrivals=len(window_arrivals),
        arrival_rate=float(len(window_arrivals) / n_periods),
        lam_hat_window=lam_window,
        lam_hat_history=lam_history,
        lam_l1_distance=lam_l1,
        region_shift_l1=region_shift,
        order_mix_shift_l1=order_shift,
        inventory_used_fraction=used_fraction,
        low_stock_fraction=low_stock_fraction,
        segment_cost=segment_cost,
        segment_fallback_units=segment_fallback_units,
        segment_split_orders=segment_split_orders,
        active_pair_name=active_pair_name,
    )


def summarize_diagnostics(diag: WindowDiagnostics) -> str:
    """Short plain-text summary for mutation prompts."""
    return (
        f"period={diag.period}, window=[{diag.window_start},{diag.window_end}), "
        f"arrivals={diag.n_arrivals}, arrival_rate={diag.arrival_rate:.4f}, "
        f"lam_l1={diag.lam_l1_distance:.4f}, "
        f"region_l1={diag.region_shift_l1:.4f}, "
        f"order_mix_l1={diag.order_mix_shift_l1:.4f}, "
        f"low_stock_fraction={diag.low_stock_fraction:.4f}, "
        f"last_segment_cost={diag.segment_cost}, "
        f"last_fallback_units={diag.segment_fallback_units}, "
        f"last_split_orders={diag.segment_split_orders}, "
        f"active_pair={diag.active_pair_name}"
    )


def _arrival_distribution(
    arrivals: list[tuple[int, int, int]],
    q_count: int,
    j_count: int,
    periods: int,
) -> np.ndarray:
    lam = np.zeros((q_count, j_count), dtype=float)
    if periods <= 0:
        return lam
    for _, q, j in arrivals:
        if 0 <= int(q) < q_count and 0 <= int(j) < j_count:
            lam[int(q), int(j)] += 1.0
    lam /= float(periods)
    return lam


def _inventory_diagnostics(view: Any) -> tuple[np.ndarray, float]:
    initial = np.asarray(getattr(view, "initial_S", view.S), dtype=float)
    current = np.asarray(view.S, dtype=float)
    has_initial = hasattr(view, "initial_S")
    if initial.shape != current.shape:
        initial = np.asarray(view.S, dtype=float)
        has_initial = False

    real_initial = initial[1:]
    real_current = current[1:]
    if has_initial:
        with np.errstate(divide="ignore", invalid="ignore"):
            used = (real_initial - real_current) / np.maximum(real_initial, 1.0)
        used = np.nan_to_num(np.clip(used, 0.0, 1.0), nan=0.0, posinf=0.0, neginf=0.0)
    else:
        used = np.zeros_like(real_current, dtype=float)

    mask = real_initial > 0
    if np.any(mask):
        low_stock = float(np.mean((real_current <= 1) & mask))
    else:
        low_stock = 0.0
    return used, low_stock
