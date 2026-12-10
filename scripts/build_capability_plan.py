"""Expand a frozen backbone protocol into the immutable run_batch job format."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def build_plan(config: dict, *, smoke: bool = False,
               selected_models: set[str] | None = None) -> dict:
    if config.get("schema_version") != 1:
        raise ValueError("unsupported capability protocol schema")
    models = config.get("models")
    replicates = ["smoke"] if smoke else config.get("replicates")
    base = config.get("smoke_args" if smoke else "common_args")
    if not isinstance(models, list) or not models:
        raise ValueError("protocol must contain models")
    if not isinstance(replicates, list) or not replicates:
        raise ValueError("protocol must contain replicates")
    if not isinstance(base, list) or not all(isinstance(v, str) for v in base):
        raise ValueError("protocol arguments must be strings")

    jobs = []
    for model in models:
        slug = model.get("slug", "")
        model_id = model.get("model", "")
        model_args = model.get("args", [])
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,100}", slug):
            raise ValueError(f"invalid model slug: {slug!r}")
        if not model_id or not all(isinstance(v, str) for v in model_args):
            raise ValueError(f"invalid model entry: {model!r}")
        if selected_models is not None and slug not in selected_models:
            continue
        for replicate in replicates:
            replicate = str(replicate)
            jobs.append({
                "id": f"{slug}-{replicate}",
                "args": [*base, "--model", model_id, *model_args,
                         "--replicate", replicate],
            })
    if not jobs:
        raise ValueError("model selection produced no jobs")
    known = {model["slug"] for model in models}
    if selected_models is not None and selected_models - known:
        raise ValueError(f"unknown model slugs: {sorted(selected_models - known)}")
    return {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "mode": "smoke" if smoke else "formal",
        "jobs": jobs,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--models", nargs="+", help="optional model slugs to include")
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    plan = build_plan(config, smoke=args.smoke,
                      selected_models=set(args.models) if args.models else None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(plan, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
