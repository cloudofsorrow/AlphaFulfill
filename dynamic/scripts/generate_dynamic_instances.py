"""Generate dynamic instances and save them to dynamic/data/instances/."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.scenarios.instance_builder import (
    PRESET_CONFIGS,
    build_from_preset,
    build_hetero_instance,
    build_instance,
)
from static.src.scenarios.jasin_sinha import Instance
from src.scenarios.benchmark import TIERS, build_benchmark_instance


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "instances"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate dynamic instances from a static base instance."
    )
    parser.add_argument(
        "--base",
        type=Path,
        required=True,
        help="Path to a saved static instance directory (containing meta.json).",
    )
    parser.add_argument(
        "--preset",
        type=str,
        default=None,
        help="Named preset (e.g. region_rise, mix_shift). Use --list-presets to see all.",
    )
    parser.add_argument("--benchmark-tier", choices=TIERS,
                        help="Export one mixed-demand benchmark instance (runtime generation normally needs no export).")
    parser.add_argument(
        "--change-type",
        type=str,
        default=None,
        choices=["city_total", "region_total", "region_mix", "hetero"],
        help="Change type (use if not using --preset).",
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="rise",
        choices=["rise", "fall", "step_up", "step_down", "sine", "symmetric"],
        help="Change pattern (use if not using --preset).",
    )
    parser.add_argument(
        "--n-changes",
        type=int,
        default=None,
        help="Number of demand change points (default: 100).",
    )
    parser.add_argument(
        "--change-seed",
        type=int,
        default=0,
        help="Seed for change time points and random change choices.",
    )
    parser.add_argument(
        "--seed-order",
        type=int,
        default=None,
        help="Optional order-arrival seed recorded in meta.json (not used during generation).",
    )
    parser.add_argument(
        "--amplitude",
        type=float,
        default=None,
        help="Change amplitude (default: 1.0 for pattern-based, 0.5 for hetero).",
    )
    parser.add_argument(
        "--target-region",
        type=int,
        default=None,
        help="Specific region index to perturb (default: random).",
    )
    parser.add_argument(
        "--min-gap",
        type=int,
        default=50,
        help="Minimum number of periods between two changes (default: 50).",
    )
    parser.add_argument(
        "--jitter",
        type=float,
        default=0.0,
        help="Relative per-step jitter around the pattern curve, e.g. 0.02 = +/-2%% "
        "(pattern-based instances only; ignored for step patterns).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Where to save the generated dynamic instance.",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Instance directory name (default: auto-generated).",
    )
    parser.add_argument(
        "--list-presets",
        action="store_true",
        help="List available presets and exit.",
    )
    return parser.parse_args(argv)


def make_instance_name(
    base_name: str,
    change_type: str,
    pattern: str,
    n_changes: int,
    change_seed: int,
) -> str:
    return (
        f"{base_name}_dyn_{change_type}_{pattern}_c{n_changes}_s{change_seed}"
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.benchmark_tier and (args.preset or args.change_type):
        raise ValueError("--benchmark-tier cannot be combined with --preset or --change-type")
    if args.benchmark_tier and (args.n_changes is not None or args.amplitude is not None
                               or args.target_region is not None or args.jitter != 0
                               or args.min_gap != 50 or args.pattern != "rise"):
        raise ValueError("--benchmark-tier fixes event counts, amplitudes and sampling; use --change-seed to resample")
    if args.n_changes is None:
        args.n_changes = 100

    if args.list_presets:
        print("Available presets:")
        for name, cfg in PRESET_CONFIGS.items():
            generator = cfg.get("generator")
            if generator == "hetero":
                extras = {k: v for k, v in cfg.items() if k != "generator"}
                suffix = f" ({extras})" if extras else ""
                print(f"  {name}: hetero{suffix}")
            elif generator == "gauntlet_v2":
                print(f"  {name}: canonical stress benchmark (10 segments, cumulative, higher-SNR)")
            else:
                print(f"  {name}: {cfg['change_type']} / {cfg['pattern']}")
        return 0

    # Load base static instance.
    base_inst = Instance.load(args.base)
    base_name = base_inst.meta.get("name", args.base.name)
    horizon = int(base_inst.T)

    # Build instance.
    if args.benchmark_tier:
        dyn_inst = build_benchmark_instance(base_inst, tier=args.benchmark_tier, change_seed=args.change_seed)
        if args.seed_order is not None:
            dyn_inst.meta["seed_order"] = args.seed_order
        change_type, pattern = "benchmark", args.benchmark_tier
    elif args.preset:
        dyn_inst = build_from_preset(
            base_inst,
            args.preset,
            n_changes=args.n_changes,
            change_seed=args.change_seed,
            amplitude=args.amplitude,
            target_region=args.target_region,
            min_gap=args.min_gap,
            jitter=args.jitter,
            seed_order=args.seed_order,
        )
        preset_cfg = PRESET_CONFIGS[args.preset]
        generator = preset_cfg.get("generator")
        if generator == "hetero":
            change_type, pattern = "hetero", "mixed"
        elif generator == "gauntlet_v2":
            change_type, pattern = generator, "mixed"
        else:
            change_type = preset_cfg["change_type"]
            pattern = preset_cfg["pattern"]
    elif args.change_type == "hetero":
        change_type, pattern = "hetero", "mixed"
        dyn_inst = build_hetero_instance(
            base_inst,
            n_changes=args.n_changes,
            change_seed=args.change_seed,
            amplitude=0.5 if args.amplitude is None else args.amplitude,
            min_gap=args.min_gap,
            seed_order=args.seed_order,
        )
    else:
        if args.change_type is None:
            print("Error: either --preset or --change-type must be specified.")
            return 1
        change_type = args.change_type
        pattern = args.pattern
        dyn_inst = build_instance(
            base_inst,
            change_type=change_type,
            pattern=pattern,
            n_changes=args.n_changes,
            change_seed=args.change_seed,
            amplitude=1.0 if args.amplitude is None else args.amplitude,
            target_region=args.target_region,
            min_gap=args.min_gap,
            jitter=args.jitter,
            seed_order=args.seed_order,
        )

    # Save.
    name = args.name or (f"{base_name}__{args.benchmark_tier}__change_{args.change_seed}" if args.benchmark_tier else make_instance_name(
        base_name,
        change_type,
        pattern,
        args.n_changes,
        args.change_seed,
    ))
    out_dir = dyn_inst.save(args.output_dir, name=name)

    # Print summary.
    change_periods = dyn_inst.change_periods.tolist()
    print(f"\nSaved to: {out_dir}")
    print(f"Horizon: {horizon}")
    print(f"Change type: {change_type}, pattern: {pattern}")
    print(f"Change points: {len(change_periods)}")
    if change_periods:
        gaps = np.diff(change_periods)
        print(f"First change: {min(change_periods)}, last change: {max(change_periods)}")
        print(f"Min gap: {int(gaps.min())}, max gap: {int(gaps.max())}, mean gap: {float(gaps.mean()):.1f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
