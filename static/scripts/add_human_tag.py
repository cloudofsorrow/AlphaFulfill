#!/usr/bin/env python3
"""Attach the same human tag to multiple individuals of a v7 run.

Part of the v7 human-on-the-loop workflow: a human tag carries guidance into
the next generation's mutation prompts (tagged individuals get mandatory
mutation slots) and the consistency checker later judges whether the tag was
addressed.

Writes the three places the engine reads on resume:

- ``<run_dir>/summary.json`` population entries (``human_tags`` field),
- ``<run_dir>/individuals/<id>/human_tags.json``,
- the run-level ``<run_dir>/human_tags.json`` index.

If an individual already has an active tag with the same id, its instruction
is refreshed instead of stacking a duplicate.

Usage:
    .venv/bin/python static/scripts/add_human_tag.py <run_dir> \
        (--all | --ids 129,142,...) \
        --tag-id human_simplify_runtime --scope both \
        --title "..." --instruction "..." [--rationale "..."]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from static.src.utils.human_tags import (  # noqa: E402
    HumanTag,
    HumanTagIndex,
    normalize_tags,
    timestamp,
    today,
    write_individual_tags,
)


def upsert_human_tag(
    tags: list[dict] | None,
    *,
    tag_id: str,
    scope: str,
    title: str,
    instruction: str,
    rationale: str,
    source: str,
) -> list[dict]:
    """Create or refresh the human tag with ``tag_id`` in a tag list."""
    canonical = normalize_tags(tags)
    for payload in canonical:
        tag = HumanTag.from_dict(payload)
        if tag.id != tag_id or not tag.is_active:
            continue
        tag.scope = scope
        tag.title = title
        tag.instruction = instruction
        if rationale:
            tag.rationale = rationale
        tag.history.append(
            {"event": "refreshed", "at": timestamp(), "by": source, "instruction": instruction}
        )
        canonical[canonical.index(payload)] = tag.to_dict()
        return canonical
    tag = HumanTag(
        id=tag_id,
        scope=scope,
        title=title,
        instruction=instruction,
        rationale=rationale,
        created_at=today(),
        source=source,
        history=[{"event": "created", "at": timestamp(), "by": source, "instruction": instruction}],
    )
    canonical.append(tag.to_dict())
    return canonical


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--all", action="store_true", help="tag every individual in the population")
    parser.add_argument("--ids", type=str, default=None, help="comma-separated individual ids")
    parser.add_argument("--tag-id", required=True)
    parser.add_argument("--scope", choices=["presolve", "dispatch", "both"], default="both")
    parser.add_argument("--title", default="")
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--rationale", default="")
    parser.add_argument("--source", default="human")
    args = parser.parse_args(argv)

    if not args.all and not args.ids:
        parser.error("one of --all or --ids is required")

    if (args.run_dir / "manifest.json").is_file():
        from scripts.record_review import record_review
        from experiment_store import latest_checkpoint
        summary, _ = latest_checkpoint(args.run_dir)
        ids = [i["id"] for i in summary["population"]] if args.all else [int(x) for x in args.ids.split(",") if x.strip()]
        record_review(args.run_dir, ids, reviewer=args.source, decision="tag", tag_id=args.tag_id,
                      scope=args.scope, title=args.title, instruction=args.instruction, rationale=args.rationale)
        return 0

    summary_path = args.run_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    population = summary.get("population", [])
    if not population:
        raise SystemExit(f"no population in {summary_path}")

    if args.all:
        target_ids = {int(ind["id"]) for ind in population}
    else:
        target_ids = {int(x) for x in args.ids.split(",") if x.strip()}

    touched = []
    for ind in population:
        ind_id = int(ind["id"])
        if ind_id not in target_ids:
            continue
        ind["human_tags"] = upsert_human_tag(
            ind.get("human_tags"),
            tag_id=args.tag_id,
            scope=args.scope,
            title=args.title,
            instruction=args.instruction,
            rationale=args.rationale,
            source=args.source,
        )
        write_individual_tags(
            args.run_dir / "individuals" / f"{ind_id:05d}", ind["human_tags"]
        )
        touched.append(ind_id)
        print(f"tagged individual {ind_id}: {args.tag_id} (scope={args.scope})")

    missing = sorted(target_ids - set(touched))
    if missing:
        print(f"warning: ids not in population: {missing}", file=sys.stderr)

    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    index = HumanTagIndex.from_population(args.run_dir, population)
    index.save()
    print(f"wrote {summary_path} and {index.path} ({len(touched)} individuals tagged)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
