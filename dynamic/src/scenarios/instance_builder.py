"""Unified dynamic instance builder.

An instance is a static initial state plus a fixed number ``n_changes`` of
percentage-based demand changes. Change time points are sampled from
``change_seed`` with a minimum gap. The instance stores demand-change
*coefficients* (never absolute demand snapshots); the actual order-arrival
stream is sampled later during simulation using a separate ``seed_order``.

Change types:
- ``city_total``: scale the whole city's demand uniformly (``city_scale``).
- ``region_total``: scale the total demand of one region (``mix_shift``
  column for that region).
- ``region_mix``: redistribute demand among order types within one region,
  keeping the region's total demand constant (renormalized ``mix_shift``).

Patterns are intentionally simple and interpretable:
- ``rise`` / ``fall``: monotonic linear trend.
- ``step_up`` / ``step_down``: single step at the midpoint.
- ``sine``: full-period sinusoidal oscillation.
- ``symmetric``: rise then fall back to baseline.

Heterogeneous generator (``build_hetero_instance``):
- Each change point independently samples *what* to perturb: one large-share
  region up/down (interleaved across regions), an order-type proportion
  shift inside one large region, or (optionally) a city-wide decrease.
- Coefficients ACCUMULATE across change points, so at any time different
  regions sit at different levels ("此消彼长") instead of all moving together.
"""

from __future__ import annotations

import numpy as np

from src.scenarios.dynamic_instance import DynamicInstance
from static.src.scenarios.jasin_sinha import Instance


ChangeType = str  # "city_total" | "region_total" | "region_mix"
Pattern = str     # "rise" | "fall" | "step_up" | "step_down" | "sine" | "symmetric"


def sample_change_periods(
    horizon: int,
    n_changes: int,
    change_seed: int,
    *,
    min_gap: int = 50,
) -> list[int]:
    """Sample ``n_changes`` period indices in ``[1, horizon)`` with minimum gap.

    Uses stratified random sampling: the horizon is split into ``n_changes``
    buckets and one point is drawn from each bucket, while enforcing
    ``min_gap`` from the previously chosen point. The same ``change_seed``
    always produces the same sequence.
    """
    if n_changes <= 0:
        return []
    if n_changes >= horizon:
        raise ValueError(f"n_changes ({n_changes}) must be smaller than horizon ({horizon})")

    rng = np.random.default_rng(change_seed)
    bucket_size = horizon / n_changes
    periods: list[int] = []

    for i in range(n_changes):
        bucket_lo = max(1, int(i * bucket_size) + 1)
        bucket_hi = min(horizon - 1, int((i + 1) * bucket_size))
        if periods:
            lo = max(bucket_lo, periods[-1] + min_gap)
        else:
            lo = bucket_lo
        hi = bucket_hi
        if lo > hi:
            t = lo
        else:
            t = int(rng.integers(lo, hi + 1))
        periods.append(t)

    return periods


def _pattern_scale(pattern: Pattern, progress: float, amplitude: float) -> float:
    """Return a multiplicative scale factor for the given pattern position."""
    if pattern == "rise":
        return 1.0 + amplitude * progress
    if pattern == "fall":
        return 1.0 + amplitude * (1.0 - progress)
    if pattern == "step_up":
        return 1.0 + amplitude if progress >= 0.5 else 1.0
    if pattern == "step_down":
        return 1.0 / (1.0 + amplitude) if progress >= 0.5 else 1.0
    if pattern == "sine":
        return 1.0 + amplitude * np.sin(2.0 * np.pi * progress)
    if pattern == "symmetric":
        return 1.0 + amplitude * np.sin(np.pi * progress)
    raise ValueError(f"Unknown pattern: {pattern!r}")


def _region_mix_column(
    base_col: np.ndarray,
    scale: float,
    source_types: list[int],
    target_types: list[int],
) -> np.ndarray:
    """Order-type redistribution coefficients for one region.

    Source order types are scaled down and target order types scaled up,
    then the column is renormalized so that the region's total demand
    (``sum(base_col * col)``) stays constant.
    """
    alpha = np.clip(scale - 1.0, -0.9, 0.9)

    col = np.ones_like(base_col)
    col[source_types] *= max(0.1, 1.0 - abs(alpha))
    col[target_types] *= 1.0 + abs(alpha)

    base_total = float(base_col.sum())
    new_total = float((base_col * col).sum())
    if base_total > 0 and new_total > 0:
        col *= base_total / new_total
    return col


def build_instance(
    base_inst: Instance,
    *,
    change_type: ChangeType,
    pattern: Pattern,
    n_changes: int = 100,
    change_seed: int = 0,
    amplitude: float = 1.0,
    target_region: int | None = None,
    min_gap: int = 50,
    jitter: float = 0.0,
    seed_order: int | None = None,
) -> DynamicInstance:
    """Build a dynamic instance from a static base instance.

    Parameters
    ----------
    base_inst
        Static initial instance. ``base_inst.T`` is the horizon.
    change_type
        ``"city_total"``, ``"region_total"`` or ``"region_mix"``.
    pattern
        One of ``"rise"``, ``"fall"``, ``"step_up"``, ``"step_down"``,
        ``"sine"``, ``"symmetric"``.
    n_changes
        Number of demand changes (not the horizon). The horizon is
        ``base_inst.T``; changes happen only at the sampled change points.
    change_seed
        Seed for sampling change time points and any structural random
        choices (target region, source/target order types). It is NOT used
        for order-arrival randomness.
    amplitude
        Strength of the change. A value of 1.0 means the affected demand
        approaches double at the end of ``rise`` (peak progress is
        ``n_changes / (n_changes + 1)``).
    target_region
        Specific region index to perturb (``region_*`` types only). If None,
        one is chosen using ``change_seed``.
    min_gap
        Minimum number of periods between two change points.
    jitter
        Relative per-step jitter (e.g. 0.02 = +/-2%). Each change point's
        scale is multiplied by ``1 + jitter * U(-1, 1)`` (sampled from
        ``change_seed``) so the curve wiggles slightly around the clean
        pattern instead of being perfectly smooth. Ignored for the
        ``step_up`` / ``step_down`` patterns to preserve their exact
        step semantics.
    seed_order
        Optional seed for the order-arrival stream, recorded in the instance
        metadata for reproducible simulation. Not used during generation.

    Returns
    -------
    DynamicInstance
        The generated instance, storing percentage coefficients only.
    """
    horizon = int(base_inst.T)
    rng = np.random.default_rng(change_seed)

    if change_type in ("region_total", "region_mix"):
        if target_region is None:
            target_region = int(rng.integers(0, base_inst.n_regions))
        if not (0 <= target_region < base_inst.n_regions):
            raise ValueError(
                f"target_region {target_region} out of range [0, {base_inst.n_regions})"
            )
    elif change_type != "city_total":
        raise ValueError(f"Unknown change_type: {change_type!r}")

    periods = sample_change_periods(horizon, n_changes, change_seed, min_gap=min_gap)

    # For region_mix, choose source and target order-type sets using change_seed.
    source_types: list[int] = []
    target_types: list[int] = []
    if change_type == "region_mix":
        n_types = base_inst.n_order_types
        if n_types < 2:
            raise ValueError("region_mix requires at least 2 order types")
        shuffled = rng.permutation(n_types).tolist()
        split = max(1, n_types // 2)
        source_types = shuffled[:split]
        target_types = shuffled[split:]

    q, j = base_inst.n_order_types, base_inst.n_regions
    city_scale = np.ones(n_changes, dtype=float)
    mix_shift = np.ones((n_changes, q, j), dtype=float)

    for i, _period in enumerate(periods):
        progress = (i + 1) / (n_changes + 1)
        scale = _pattern_scale(pattern, progress, amplitude)
        if jitter > 0 and pattern not in ("step_up", "step_down"):
            scale *= 1.0 + jitter * float(rng.uniform(-1.0, 1.0))

        if change_type == "city_total":
            city_scale[i] = scale
        elif change_type == "region_total":
            mix_shift[i, :, target_region] = scale
        else:  # region_mix
            mix_shift[i, :, target_region] = _region_mix_column(
                base_inst.lam[:, target_region],
                scale,
                source_types,
                target_types,
            )

    meta = {
        "seed_change": change_seed,
        "change_type": change_type,
        "pattern": pattern,
        "amplitude": amplitude,
        "target_region": target_region,
        "min_gap": min_gap,
        "jitter": jitter,
    }
    if change_type == "region_mix":
        meta["source_types"] = source_types
        meta["target_types"] = target_types
    if seed_order is not None:
        meta["seed_order"] = seed_order

    return DynamicInstance(
        initial=base_inst,
        change_periods=np.asarray(periods, dtype=int),
        city_scale=city_scale,
        mix_shift=mix_shift,
        meta=meta,
    )


def _top_regions_by_share(
    lam: np.ndarray,
    top_share: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (region_indices, normalized_weights) for large-share regions.

    Selects the smallest set of regions (at least 2, or all if fewer exist)
    whose combined initial demand share reaches ``top_share``.
    """
    shares = lam.sum(axis=0)
    total = float(shares.sum())
    order = np.argsort(shares)[::-1]
    if total <= 0:
        idx = np.arange(lam.shape[1])
        return idx, np.full(len(idx), 1.0 / len(idx))
    cum = np.cumsum(shares[order]) / total
    n_keep = int(np.searchsorted(cum, top_share, side="left")) + 1
    n_keep = max(2, min(n_keep, len(order)))
    idx = order[:n_keep]
    w = shares[idx] / shares[idx].sum()
    return idx, w


def _order_mix_column_coefs(
    current_col: np.ndarray,
    source_types: list[int],
    target_types: list[int],
    fraction: float,
    coef_bounds: tuple[float, float] = (0.25, 4.0),
) -> np.ndarray | None:
    """Coefficients that shift ``fraction`` of source-type mass to target types.

    The region's total demand is preserved: source types are scaled down by
    ``(1 - fraction)`` and the freed mass is distributed over target types
    in proportion to their current demand. Returns ``None`` if the shift is
    not expressible (no target mass to receive, or no source mass to give).

    The coefficients are clipped to ``coef_bounds`` and then renormalized so
    the column total still matches ``current_col.sum()``.
    """
    eps = 1e-12
    src_mass = float(current_col[source_types].sum())
    tgt_mass = float(current_col[target_types].sum())
    col_total = float(current_col.sum())
    if src_mass <= eps or tgt_mass <= eps or col_total <= eps:
        return None

    new_col = np.array(current_col, dtype=float, copy=True)
    moved = fraction * src_mass
    new_col[source_types] *= 1.0 - fraction
    new_col[target_types] += moved * current_col[target_types] / tgt_mass

    coefs = np.ones_like(current_col)
    np.divide(new_col, current_col, out=coefs, where=current_col > eps)
    coefs = np.clip(coefs, *coef_bounds)
    new_total = float((current_col * coefs).sum())
    if new_total > eps:
        coefs *= col_total / new_total
    return coefs


def build_hetero_instance(
    base_inst: Instance,
    *,
    n_changes: int = 100,
    change_seed: int = 0,
    amplitude: float = 0.5,
    region_weight: float = 0.65,
    order_mix_weight: float = 0.25,
    city_fall_weight: float = 0.10,
    top_share: float = 0.8,
    p_up: float = 0.5,
    coef_bounds: tuple[float, float] = (0.25, 4.0),
    city_floor: float = 0.6,
    min_gap: int = 50,
    seed_order: int | None = None,
) -> DynamicInstance:
    """Build a heterogeneous dynamic instance with interleaved changes.

    Unlike :func:`build_instance` (one global pattern applied to a fixed
    target), each change point here independently samples:

    - ``region_total`` (weight ``region_weight``): one large-share region's
      total demand is scaled up or down (direction and magnitude resampled
      every change; regions interleave, producing rise-while-others-fall
      dynamics);
    - ``order_mix`` (weight ``order_mix_weight``): order-type proportions
      inside one large region are shifted between a source and a target
      group, keeping that region's total demand constant;
    - ``city_fall`` (weight ``city_fall_weight``): the whole city's demand
      is scaled down once; a ``city_floor`` keeps cumulative city scale from
      collapsing (floored draws are converted into region changes instead).

    Coefficients accumulate across change points (change ``i`` starts from
    the state left by change ``i-1``) and are clamped to ``coef_bounds``.

    ``amplitude`` bounds each single change: a region change scales by
    ``1 + m`` (up) or ``1 / (1 + m)`` (down) with
    ``m ~ amplitude * U(0.5, 1)``; an order-mix change shifts a fraction
    ``clip(amplitude * U(0.3, 1), 0, 0.6)`` of source mass.
    """
    horizon = int(base_inst.T)
    rng = np.random.default_rng(change_seed)

    weights = np.array([region_weight, order_mix_weight, city_fall_weight], dtype=float)
    if weights.sum() <= 0:
        raise ValueError("at least one change-kind weight must be positive")
    weights = weights / weights.sum()

    top_regions, top_weights = _top_regions_by_share(base_inst.lam, top_share)
    n_types = base_inst.n_order_types
    if order_mix_weight > 0 and n_types < 2:
        raise ValueError("order_mix changes require at least 2 order types")

    periods = sample_change_periods(horizon, n_changes, change_seed, min_gap=min_gap)

    q, j = base_inst.n_order_types, base_inst.n_regions
    city_scale = np.ones(n_changes, dtype=float)
    mix_shift = np.ones((n_changes, q, j), dtype=float)

    acc_city = 1.0
    acc_mix = np.ones((q, j), dtype=float)
    change_log: list[dict] = []
    prev_region: int | None = None

    for i, period in enumerate(periods):
        kind = int(rng.choice(3, p=weights))

        if kind == 0:  # region_total: one large region up or down
            region = int(rng.choice(top_regions, p=top_weights))
            if region == prev_region and len(top_regions) > 1:
                region = int(rng.choice(top_regions, p=top_weights))
            prev_region = region
            m = amplitude * float(rng.uniform(0.5, 1.0))
            up = bool(rng.random() < p_up)
            factor = 1.0 + m if up else 1.0 / (1.0 + m)
            acc_mix[:, region] = np.clip(acc_mix[:, region] * factor, *coef_bounds)
            change_log.append({
                "period": int(period),
                "kind": "region_total",
                "region": region,
                "direction": "up" if up else "down",
                "magnitude": round(m, 4),
            })
        elif kind == 1:  # order_mix: proportion shift inside one large region
            region = int(rng.choice(top_regions, p=top_weights))
            shuffled = rng.permutation(n_types).tolist()
            split = max(1, n_types // 2)
            source_types = shuffled[:split]
            target_types = shuffled[split:]
            fraction = float(np.clip(amplitude * rng.uniform(0.3, 1.0), 0.0, 0.6))
            current_col = base_inst.lam[:, region] * acc_mix[:, region]
            coefs = _order_mix_column_coefs(
                current_col, source_types, target_types, fraction, coef_bounds
            )
            if coefs is None:
                # Not expressible (zero source/target mass): skip as a no-op.
                city_scale[i] = acc_city
                mix_shift[i] = acc_mix.copy()
                change_log.append({
                    "period": int(period),
                    "kind": "order_mix_skipped",
                    "region": region,
                })
                continue
            acc_mix[:, region] = acc_mix[:, region] * coefs
            change_log.append({
                "period": int(period),
                "kind": "order_mix",
                "region": region,
                "fraction": round(fraction, 4),
                "source_types": [int(t) for t in source_types],
                "target_types": [int(t) for t in target_types],
            })
        else:  # city_fall: whole city down once (floored to keep city alive)
            m = amplitude * float(rng.uniform(0.5, 1.0))
            new_city = acc_city / (1.0 + m)
            if new_city < city_floor:
                # City already low: convert into a region_total change instead.
                region = int(rng.choice(top_regions, p=top_weights))
                m2 = amplitude * float(rng.uniform(0.5, 1.0))
                up = bool(rng.random() < p_up)
                factor = 1.0 + m2 if up else 1.0 / (1.0 + m2)
                acc_mix[:, region] = np.clip(acc_mix[:, region] * factor, *coef_bounds)
                change_log.append({
                    "period": int(period),
                    "kind": "region_total",
                    "region": region,
                    "direction": "up" if up else "down",
                    "magnitude": round(m2, 4),
                })
            else:
                acc_city = float(new_city)
                change_log.append({
                    "period": int(period),
                    "kind": "city_fall",
                    "magnitude": round(m, 4),
                })

        city_scale[i] = acc_city
        mix_shift[i] = acc_mix.copy()

    meta = {
        "seed_change": change_seed,
        "change_type": "hetero",
        "amplitude": amplitude,
        "region_weight": region_weight,
        "order_mix_weight": order_mix_weight,
        "city_fall_weight": city_fall_weight,
        "top_share": top_share,
        "p_up": p_up,
        "coef_bounds": list(coef_bounds),
        "city_floor": city_floor,
        "min_gap": min_gap,
        "top_regions": [int(r) for r in top_regions],
        "change_log": change_log,
    }
    if seed_order is not None:
        meta["seed_order"] = seed_order

    return DynamicInstance(
        initial=base_inst,
        change_periods=np.asarray(periods, dtype=int),
        city_scale=city_scale,
        mix_shift=mix_shift,
        meta=meta,
    )


# Preset registry for convenience.
# Entries either describe a pattern-based instance (change_type + pattern,
# handled by ``build_instance``) or a heterogeneous instance
# (generator="hetero" plus optional parameter overrides,
# handled by ``build_hetero_instance``) or the canonical all-in-one
# stress benchmark (generator="gauntlet_v2", handled by
# ``build_gauntlet_v2_instance``).

# ----------------------------------------------------------------------
# Gauntlet: cumulative, higher-SNR canonical benchmark (canonical T=100000).
#
# - CUMULATIVE: segments do NOT reset to baseline. city_scale goes
#   1.00 -> 1.08 -> 0.70 and then holds; region2's column continues from
#   each segment's end state. Frozen-prior bias accumulates over time.
# - HIGHER SNR: the moving region is region2 (~10.5% share), region rise
#   goes to x2.5; the combined segment moves region1 (~15.1%) to x2.0 and
#   region4 to x0.33 simultaneously.
# ----------------------------------------------------------------------
GAUNTLET_V2_REGION_MAIN = 2
GAUNTLET_V2_REGION_UP = 1
GAUNTLET_V2_REGION_DOWN = 4
GAUNTLET_V2_SEGMENTS: list[tuple[str, int, int, str]] = [
    ("static",           0,     10000,  "基线保持：所有系数恒为 1（总量恒 0.90）"),
    ("city_rise",        10000, 20000,  "city_scale = 1.00+0.08p：全城等比放大至上限（总量 0.90→0.97）"),
    ("city_fall",        20000, 30000,  "city_scale = 1.08−0.38p：从高位跌穿基线至 0.70 并保持到终点（总量 0.97→0.63）"),
    ("region_rise",      30000, 40000,  "city 保持 0.70；mix_shift[:,2] = 1.0+1.5p：region2（份额~10.5%）线性走强至 ×2.5"),
    ("region_fall",      40000, 50000,  "city 0.70；mix_shift[:,2] = 2.5−2.0p：region2 从高位跌至 ×0.5"),
    ("region_step_up",   50000, 60000,  "city 0.70；t=55000 region2 阶跃 ×0.5→×2.5"),
    ("region_step_down", 60000, 70000,  "city 0.70；t=65000 region2 阶跃 ×2.5→×0.5"),
    ("region_sine",      70000, 80000,  "city 0.70；region2 ×(1+1.0·sin(2πp))：0~2× 完整振荡一周"),
    ("mix_shift",        80000, 90000,  "city 0.70；region2 订单类型比例迁移（α→0.9），region2 总量守恒"),
    ("combined",         90000, 100000, "city 0.70；region1 ×(1+1.0p)→×2.0 / region4 ×1/(1+2p)→×0.33 / region2 比例迁移，三管齐下"),
]


def build_gauntlet_v2_instance(
    base_inst: Instance,
    *,
    n_changes: int = 100,
    change_seed: int = 0,
    seed_order: int | None = None,
) -> DynamicInstance:
    """Build the cumulative, higher-SNR gauntlet variant (see GAUNTLET_V2_SEGMENTS).

    Same 10-segment regime schedule as v1 but (a) coefficients carry over
    between segments instead of resetting to baseline, and (b) the moving
    regions are larger-share ones. Change points are stratified evenly
    inside every segment; the first point of each segment is pinned to the
    segment boundary so regime switches take effect exactly on time.
    """
    horizon = int(base_inst.T)
    n_segments = len(GAUNTLET_V2_SEGMENTS)
    canon_T = GAUNTLET_V2_SEGMENTS[-1][2]
    segments = [
        (kind, round(start * horizon / canon_T), round(end * horizon / canon_T), desc)
        for kind, start, end, desc in GAUNTLET_V2_SEGMENTS
    ]
    if segments[0][1] != 0 or segments[-1][2] != horizon or any(
        b <= a for _k, a, b, _d in segments
    ):
        raise ValueError(f"horizon {horizon} incompatible with gauntlet v2 layout")
    if n_changes % n_segments != 0:
        raise ValueError(f"n_changes ({n_changes}) must be divisible by {n_segments}")
    per_seg = n_changes // n_segments

    rng = np.random.default_rng(change_seed)
    q, j = base_inst.n_order_types, base_inst.n_regions

    # Region triple: canonical on the 10-region base; distinct fallback otherwise.
    if j > GAUNTLET_V2_REGION_DOWN:
        region_main, region_up, region_down = (
            GAUNTLET_V2_REGION_MAIN, GAUNTLET_V2_REGION_UP, GAUNTLET_V2_REGION_DOWN,
        )
    elif j >= 3:
        region_main, region_up, region_down = j - 1, 0, j - 2
    else:
        raise ValueError("gauntlet v2 requires at least 3 regions")

    shuffled = rng.permutation(q).tolist()
    split = max(1, q // 2)
    source_types = shuffled[:split]
    target_types = shuffled[split:]

    periods: list[int] = []
    period_seg: list[int] = []  # owning segment per change point (see below)
    for seg_k, (_kind, seg_start, seg_end, _desc) in enumerate(segments):
        seg_len = seg_end - seg_start
        bucket = seg_len / per_seg
        for i in range(per_seg):
            if i == 0:
                periods.append(max(1, seg_start))
                period_seg.append(seg_k)
                continue
            lo = max(seg_start + 1, seg_start + int(i * bucket) + 1)
            hi = min(seg_end - 1, seg_start + int((i + 1) * bucket))
            if lo > hi:
                lo = hi
            periods.append(int(rng.integers(lo, hi + 1)))
            period_seg.append(seg_k)

    lam = base_inst.lam
    city_scale = np.ones(n_changes, dtype=float)
    mix_shift = np.ones((n_changes, q, j), dtype=float)

    for idx, t in enumerate(periods):
        # Use the segment the point was SAMPLED in. Recomputing it from t
        # (t * n_segments // horizon) misassigns pinned boundary points to
        # the previous segment whenever round() scales a boundary down
        # (non-canonical horizons), evaluating them at p=1.0 of the wrong
        # regime instead of p=0 of the right one.
        seg_idx = period_seg[idx]
        kind, seg_start, seg_end, _desc = segments[seg_idx]
        p = (t - seg_start) / (seg_end - seg_start)

        if kind == "static":
            pass
        elif kind == "city_rise":
            city_scale[idx] = 1.00 + 0.08 * p
        elif kind == "city_fall":
            city_scale[idx] = 1.08 - 0.38 * p
        else:
            # All later segments hold the cumulative city level.
            city_scale[idx] = 0.70
            if kind == "region_rise":
                mix_shift[idx, :, region_main] = 1.0 + 1.5 * p
            elif kind == "region_fall":
                mix_shift[idx, :, region_main] = 2.5 - 2.0 * p
            elif kind == "region_step_up":
                mix_shift[idx, :, region_main] = 2.5 if p >= 0.5 else 0.5
            elif kind == "region_step_down":
                mix_shift[idx, :, region_main] = 0.5 if p >= 0.5 else 2.5
            elif kind == "region_sine":
                mix_shift[idx, :, region_main] = 1.0 + 1.0 * float(np.sin(2.0 * np.pi * p))
            elif kind == "mix_shift":
                mix_shift[idx, :, region_main] = _region_mix_column(
                    lam[:, region_main], 1.0 + 0.9 * p, source_types, target_types
                )
            elif kind == "combined":
                mix_shift[idx, :, region_up] = 1.0 + 1.0 * p
                mix_shift[idx, :, region_down] = 1.0 / (1.0 + 2.0 * p)
                mix_shift[idx, :, region_main] = _region_mix_column(
                    lam[:, region_main], 1.0 + 0.9 * p, source_types, target_types
                )
            else:
                raise ValueError(f"Unknown gauntlet v2 segment kind: {kind!r}")

    meta = {
        "seed_change": change_seed,
        "change_type": "gauntlet_v2",
        "pattern": "mixed_cumulative",
        "region_main": region_main,
        "region_up": region_up,
        "region_down": region_down,
        "source_types": source_types,
        "target_types": target_types,
        "cumulative": True,
        "segments": [
            {"index": k, "kind": kind, "start": start, "end": end, "description": desc}
            for k, (kind, start, end, desc) in enumerate(segments)
        ],
    }
    if seed_order is not None:
        meta["seed_order"] = seed_order

    return DynamicInstance(
        initial=base_inst,
        change_periods=np.asarray(periods, dtype=int),
        city_scale=city_scale,
        mix_shift=mix_shift,
        meta=meta,
    )


PRESET_CONFIGS: dict[str, dict] = {
    "gauntlet_v2": {"generator": "gauntlet_v2"},
    "city_rise": {"change_type": "city_total", "pattern": "rise"},
    "city_fall": {"change_type": "city_total", "pattern": "fall"},
    "city_sine": {"change_type": "city_total", "pattern": "sine"},
    "region_rise": {"change_type": "region_total", "pattern": "rise"},
    "region_fall": {"change_type": "region_total", "pattern": "fall"},
    "region_step_up": {"change_type": "region_total", "pattern": "step_up"},
    "region_step_down": {"change_type": "region_total", "pattern": "step_down"},
    "region_sine": {"change_type": "region_total", "pattern": "sine"},
    "region_symmetric": {"change_type": "region_total", "pattern": "symmetric"},
    "mix_shift": {"change_type": "region_mix", "pattern": "rise"},
    "mix_sine": {"change_type": "region_mix", "pattern": "sine"},
    "mix_symmetric": {"change_type": "region_mix", "pattern": "symmetric"},
    # Heterogeneous interleaved presets (recommended main testbed).
    "hetero": {"generator": "hetero"},
    "hetero_region": {
        "generator": "hetero",
        "region_weight": 1.0,
        "order_mix_weight": 0.0,
        "city_fall_weight": 0.0,
    },
    "hetero_mix": {
        "generator": "hetero",
        "region_weight": 0.0,
        "order_mix_weight": 1.0,
        "city_fall_weight": 0.0,
    },
    # Extreme presets: much larger swings, collapses, churn, fast churn.
    # Designed to stress regime specialization (scarcity vs abundance,
    # stable vs rapidly changing) beyond the main testbed.
    "hetero_extreme": {
        "generator": "hetero",
        "amplitude": 1.5,
        "coef_bounds": (0.1, 8.0),
        "region_weight": 0.7,
        "order_mix_weight": 0.2,
        "city_fall_weight": 0.1,
        "top_share": 0.9,
    },
    "city_collapse": {
        "generator": "hetero",
        "amplitude": 1.0,
        "region_weight": 0.2,
        "order_mix_weight": 0.0,
        "city_fall_weight": 0.8,
        "city_floor": 0.3,
    },
    "mix_churn": {
        "generator": "hetero",
        "amplitude": 1.0,
        "region_weight": 0.0,
        "order_mix_weight": 1.0,
        "city_fall_weight": 0.0,
    },
    "hetero_rapid": {
        "generator": "hetero",
        "amplitude": 0.8,
    },
}


def build_from_preset(
    base_inst: Instance,
    preset: str,
    *,
    n_changes: int = 100,
    change_seed: int = 0,
    amplitude: float | None = None,
    target_region: int | None = None,
    min_gap: int = 50,
    jitter: float = 0.0,
    seed_order: int | None = None,
) -> DynamicInstance:
    """Build an instance from a named preset.

    ``amplitude=None`` uses the generator default (1.0 for pattern-based
    presets, 0.5 for heterogeneous presets). ``jitter`` only applies to
    pattern-based presets.
    """
    if preset not in PRESET_CONFIGS:
        raise ValueError(f"Unknown preset: {preset!r}. Available: {list(PRESET_CONFIGS)}")
    cfg = PRESET_CONFIGS[preset]
    if cfg.get("generator") == "gauntlet_v2":
        return build_gauntlet_v2_instance(
            base_inst,
            n_changes=n_changes,
            change_seed=change_seed,
            seed_order=seed_order,
        )
    if cfg.get("generator") == "hetero":
        params = {k: v for k, v in cfg.items() if k != "generator"}
        if amplitude is not None:
            params["amplitude"] = amplitude
        else:
            params.setdefault("amplitude", 0.5)
        return build_hetero_instance(
            base_inst,
            n_changes=n_changes,
            change_seed=change_seed,
            min_gap=min_gap,
            seed_order=seed_order,
            **params,
        )
    return build_instance(
        base_inst,
        change_type=cfg["change_type"],
        pattern=cfg["pattern"],
        n_changes=n_changes,
        change_seed=change_seed,
        amplitude=1.0 if amplitude is None else amplitude,
        target_region=target_region,
        min_gap=min_gap,
        jitter=jitter,
        seed_order=seed_order,
    )
