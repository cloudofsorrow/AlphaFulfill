"""Seeded mixed-demand benchmark, generated from unchanged static instances.

Only amplitude and event count define tiers. Direction and step/ramp shape
are sampled inside each trajectory. No arrival randomness is consumed here.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np

from static.src.scenarios.jasin_sinha import Instance
from .dynamic_instance import DynamicInstance, MAX_ARRIVAL_MASS


GENERATOR_VERSION = "mixed-demand-v2"
TIERS = ("small_few", "small_many", "large_few", "large_many")
AMPLITUDE_FACTORS = {"small": 1.5, "large": 3.0}
EVENT_COUNTS = {"few": 6, "many": 18}
DEFAULT_BASE_NAMES = tuple(f"basic_{i:03d}" for i in range(81, 101))
DEFAULT_CHANGE_SEEDS = (0, 1, 2, 3, 4)
EVENT_KINDS = ("city_total", "region_share", "order_mix")
RAMP_STEPS = 20


def _hash_arrays(arrays, extra) -> str:
    digest = hashlib.sha256(json.dumps(extra, sort_keys=True).encode())
    for value in arrays:
        array = np.ascontiguousarray(value, dtype="<f8")
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def base_fingerprint(base: Instance) -> str:
    """Content identity, independent of directory names and timestamps."""
    return _hash_arrays(
        (base.lam, base.S, base.c, base.b, base.d, base.region_pop),
        {"T": base.T, "order_types": base.order_types},
    )


def trajectory_fingerprint(dyn: DynamicInstance) -> str:
    return _hash_arrays(
        (dyn.change_periods, dyn.city_scale, dyn.mix_shift),
        {"base": base_fingerprint(dyn.initial),
         "generator": dyn.meta.get("generator_version", GENERATOR_VERSION)},
    )


def benchmark_recipe() -> dict:
    return {
        "generator_version": GENERATOR_VERSION,
        "amplitude_factors": dict(AMPLITUDE_FACTORS),
        "event_counts": dict(EVENT_COUNTS),
        "event_kinds": list(EVENT_KINDS),
        "event_kind_sampling": "equal counts, uniformly shuffled",
        "step_probability": 0.5,
        "event_time_fraction": [0.1, 0.9],
        "time_bucket_jitter_fraction": [-0.25, 0.25],
        "ramp_duration_fraction_of_next_gap": 0.5,
        "ramp_steps": RAMP_STEPS,
        "target_sampling": "initial-relative log weights, U(-log(f),log(f))",
        "city_transform": "odds of arrival_mass / 0.99",
        "arrival_mass_ceiling": MAX_ARRIVAL_MASS,
        "rng": "PCG64; SeedSequence(change_seed, base_sha256_words)",
    }


def build_benchmark_instance(
    base: Instance, *, tier: str, change_seed: int = 0,
    amplitude_factor: float | None = None,
) -> DynamicInstance:
    """Build a trajectory without modifying the base or drawing any orders.

    Targets are relative to the initial distribution, not multiplicative
    random walks. For the city component we tilt the odds of a / 0.99;
    this preserves the original a at t=0 and never needs clipping. Region
    and conditional order probabilities are exponentially tilted and then
    normalized. Zero-probability support remains zero.

    Gradual events use up to 20 staircase increments along a linear ramp.
    ``n_events`` counts substantive events; ``n_changes`` includes ramp knots.
    """
    if tier not in TIERS:
        raise ValueError(f"unknown benchmark tier {tier!r}; choose from {TIERS}")
    if not isinstance(change_seed, (int, np.integer)) or change_seed < 0:
        raise ValueError("change_seed must be a nonnegative integer")
    amplitude, frequency = tier.split("_")
    factor, n_events = AMPLITUDE_FACTORS[amplitude], EVENT_COUNTS[frequency]
    # Explicit override is for controlled sensitivity experiments, not an
    # additional benchmark tier. The resolved value is always recorded.
    if amplitude_factor is not None:
        factor = float(amplitude_factor)
        if not np.isfinite(factor) or factor <= 1:
            raise ValueError("amplitude_factor must be finite and > 1")
    if base.T < 10 * (n_events + 1):
        raise ValueError(f"horizon must be >= {10 * (n_events + 1)} for {tier}")
    lam = np.asarray(base.lam, dtype=float)
    a0 = float(lam.sum())
    if not np.all(np.isfinite(lam)) or np.any(lam < 0) or not 0 < a0 < MAX_ARRIVAL_MASS:
        raise ValueError("base demand must be nonnegative with total mass strictly between 0 and 0.99")
    identity = base_fingerprint(base)
    words = [int(identity[i:i + 8], 16) for i in range(0, 64, 8)]
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(change_seed), *words])))
    p0 = lam.sum(axis=0) / a0
    w0 = np.divide(lam, a0 * p0[None, :], out=np.zeros_like(lam), where=p0[None, :] > 0)
    starts = np.floor(base.T * (0.1 + 0.8 * (
        np.arange(n_events) + 0.5 + rng.uniform(-0.25, 0.25, n_events)
    ) / n_events)).astype(int)
    kinds = rng.permutation(np.tile(np.arange(3), n_events // 3))
    shapes = rng.random(n_events) < 0.5
    a, p, w = a0, p0.copy(), w0.copy()
    periods, city, mix, events = [], [], [], []

    def record(t, mass, regions, orders):
        joint = regions[None, :] * orders
        coefficients = np.divide(joint, lam / a0, out=np.ones_like(lam), where=lam > 0)
        periods.append(int(t))
        city.append(float(mass / a0))
        mix.append(coefficients)

    for index, (start, kind, is_step) in enumerate(zip(starts, kinds, shapes)):
        next_start = int(starts[index + 1]) if index + 1 < n_events else base.T
        end = int(start) if is_step else int(start + max(1, (next_start - start) // 2))
        target_a, target_p, target_w = a, p.copy(), w.copy()
        if kind == 0:
            multiplier = float(np.exp(rng.uniform(-1, 1) * np.log(factor)))
            target_a = MAX_ARRIVAL_MASS * a0 * multiplier / (MAX_ARRIVAL_MASS - a0 + a0 * multiplier)
        elif kind == 1:
            target_p = p0 * np.exp(rng.uniform(-1, 1, p0.shape) * np.log(factor))
            target_p /= target_p.sum()
        else:
            target_w = w0 * np.exp(rng.uniform(-1, 1, w0.shape) * np.log(factor))
            totals = target_w.sum(axis=0, keepdims=True)
            target_w = np.divide(target_w, totals, out=np.zeros_like(w0), where=totals > 0)
        before = a * p[None, :] * w
        after = target_a * target_p[None, :] * target_w
        if is_step:
            record(start, target_a, target_p, target_w)
        else:
            # Starts at the current state and reaches the exact target at end.
            for t in np.unique(np.rint(np.linspace(start, end, RAMP_STEPS + 1)).astype(int)):
                alpha = float((t - start) / (end - start))
                record(t, a + alpha * (target_a - a),
                       p + alpha * (target_p - p), w + alpha * (target_w - w))
        events.append({
            "start": int(start), "end": end, "kind": EVENT_KINDS[int(kind)],
            "shape": "step" if is_step else "ramp",
            "mass_before": float(before.sum()), "mass_after": float(after.sum()),
            "total_variation": float((np.abs(after - before).sum() + abs(after.sum() - before.sum())) / 2),
        })
        a, p, w = target_a, target_p, target_w

    return DynamicInstance(
        initial=base, change_periods=np.asarray(periods), city_scale=np.asarray(city),
        mix_shift=np.asarray(mix), meta={
            "generator_version": GENERATOR_VERSION, "benchmark_tier": tier,
            "seed_change": int(change_seed), "base_sha256": identity,
            "n_events": n_events, "amplitude_factor": factor, "events": events,
        },
    )


def resolve_base_names(base_dir: Path, names: Sequence[str] | None = None) -> list[str]:
    selected = list(DEFAULT_BASE_NAMES if names is None else names)
    if not selected or len(selected) != len(set(selected)):
        raise ValueError("base names must be nonempty and unique")
    for name in selected:
        if Path(name).name != name or name in (".", ".."):
            raise ValueError(f"base name must be a directory name: {name!r}")
        for filename in ("meta.json", "arrays.npz"):
            if not (Path(base_dir) / name / filename).is_file():
                raise ValueError(f"missing static base input: {Path(base_dir) / name / filename}")
    return selected


def iter_benchmark_instances(
    base_dir: Path, *, base_names: Sequence[str] | None = None,
    tiers: Sequence[str] = TIERS, change_seeds: Sequence[int] = DEFAULT_CHANGE_SEEDS,
) -> Iterator[tuple[str, DynamicInstance]]:
    """Generate one trajectory at a time; no dynamic dataset is written."""
    names = resolve_base_names(base_dir, base_names)
    if not tiers or len(tiers) != len(set(tiers)) or any(t not in TIERS for t in tiers):
        raise ValueError(f"tiers must be a nonempty unique subset of {TIERS}")
    if not change_seeds or len(change_seeds) != len(set(change_seeds)):
        raise ValueError("change seeds must be nonempty and unique")
    if any(not isinstance(s, (int, np.integer)) or s < 0 for s in change_seeds):
        raise ValueError("change seeds must be nonnegative integers")
    for name in names:
        base = Instance.load(Path(base_dir) / name)
        for tier in tiers:
            for seed in change_seeds:
                dyn = build_benchmark_instance(base, tier=tier, change_seed=seed)
                dyn.meta["base_name"] = name
                yield f"{name}__{tier}__change_{seed}", dyn


def instance_record(name: str, dyn: DynamicInstance) -> dict:
    """Small private run record sufficient to identify/recreate the trajectory."""
    return {"name": name, "base_name": dyn.meta.get("base_sha256", name), **dyn.meta, "horizon": dyn.T,
            "n_coefficient_knots": dyn.n_changes,
            "trajectory_sha256": trajectory_fingerprint(dyn)}
