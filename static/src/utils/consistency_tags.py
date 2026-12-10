"""Consistency-issue tag data model and persistence helpers.

Mirrors ``human_tags.py``, but the tag author is the automated consistency
checker instead of a human reviewer.  When the checker judge finds an
intent-vs-implementation inconsistency on an individual, an open tag
carrying the concrete issue list is attached to that individual.  Active
tags are injected into the next generation's presolve/dispatch mutation
prompts — the fix attempt only ADDS offspring (the tagged parent stays in
the population, so a failed fix costs nothing) — and the next checker
round judges whether the issue is resolved and deactivates the tag.

Judge call failures (``parse_ok=False``, e.g. network outages) never
create tags and never deactivate them.
"""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from static.src.utils.human_tags import ACTIVE_STATUSES, timestamp, today


@dataclass
class ConsistencyTag:
    """Checker-raised consistency issue attached to an evolved individual lineage."""

    id: str
    status: str = "open"
    scope: str = "both"  # "presolve" | "dispatch" | "both"
    severity: str = "medium"
    title: str = ""
    instruction: str = ""
    rationale: str = ""
    created_at: str = ""
    source: str = "consistency_checker"
    deactivated_at: str | None = None
    deactivated_by: str | None = None
    deactivation_reason: str | None = None
    history: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ConsistencyTag":
        known = {field.name for field in cls.__dataclass_fields__.values()}
        data = {key: copy.deepcopy(value) for key, value in payload.items() if key in known}
        tag = cls(**data)
        if not tag.created_at:
            tag.created_at = today()
        return tag

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def is_active(self) -> bool:
        return str(self.status or "open").lower() in ACTIVE_STATUSES

    def deactivate(
        self,
        *,
        by: str,
        reason: str,
        at: str | None = None,
    ) -> None:
        if not self.is_active:
            return
        when = at or timestamp()
        self.status = "deactivated"
        self.deactivated_at = when
        self.deactivated_by = by
        self.deactivation_reason = reason
        self.history.append(
            {
                "event": "deactivated",
                "at": when,
                "by": by,
                "reason": reason,
            }
        )


def normalize_tags(tags: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Return canonical tag dictionaries while preserving unknown-free input."""
    return [ConsistencyTag.from_dict(tag).to_dict() for tag in (tags or []) if isinstance(tag, dict)]


def active_tags(tags: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Return active/open tags only."""
    return [tag for tag in normalize_tags(tags) if ConsistencyTag.from_dict(tag).is_active]


def inherit_tags(tags: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Deep-copy canonical tags for offspring inheritance."""
    return normalize_tags(copy.deepcopy(tags or []))


def deactivate_tag_dicts(
    tags: list[dict[str, Any]] | None,
    tag_ids: set[str],
    *,
    by: str,
    reason_by_id: dict[str, str] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Deactivate selected tags in a tag list.

    Returns ``(updated_tags, changed_tag_ids)``.
    """
    updated: list[dict[str, Any]] = []
    changed: list[str] = []
    reasons = reason_by_id or {}
    for payload in tags or []:
        tag = ConsistencyTag.from_dict(payload)
        if tag.id in tag_ids and tag.is_active:
            tag.deactivate(by=by, reason=reasons.get(tag.id, "checker marked issue resolved"))
            changed.append(tag.id)
        updated.append(tag.to_dict())
    return updated, changed


def upsert_issue_tag(
    tags: list[dict[str, Any]] | None,
    *,
    scope: str,
    issues: list[str],
    by: str,
    at: str | None = None,
) -> tuple[list[dict[str, Any]], str, bool]:
    """Create or refresh the individual's single active consistency tag.

    One open tag per individual keeps the mutation prompt compact: repeated
    findings refresh the same tag's issue list instead of piling up tags.

    ``scope`` is widened to "both" when consecutive findings cover different
    stages.  Returns ``(updated_tags, tag_id, created_new)``.
    """
    when = at or timestamp()
    canonical = normalize_tags(tags)
    issue_text = "\n".join(f"- {issue}" for issue in issues if str(issue).strip())
    for payload in canonical:
        tag = ConsistencyTag.from_dict(payload)
        if not tag.is_active:
            continue
        if scope != tag.scope and tag.scope != "both":
            tag.scope = "both"
        tag.instruction = issue_text
        tag.severity = "high" if tag.scope == "both" else "medium"
        tag.history.append({"event": "refreshed", "at": when, "by": by, "issues": list(issues)})
        canonical[canonical.index(payload)] = tag.to_dict()
        return canonical, tag.id, False
    tag = ConsistencyTag(
        id=f"consistency_fix_{len(canonical) + 1:02d}",
        scope=scope,
        severity="high" if scope == "both" else "medium",
        title="checker-flagged intent-vs-implementation inconsistency",
        instruction=issue_text,
        rationale=(
            "Automated consistency audit found the implementation diverges from "
            "its own stated intent (comments / Artifact metadata) or from the "
            "environment semantics; fix the mismatch while preserving the idea."
        ),
        created_at=today(),
        source=by,
        history=[{"event": "created", "at": when, "by": by, "issues": list(issues)}],
    )
    canonical.append(tag.to_dict())
    return canonical, tag.id, True


class ConsistencyTagIndex:
    """Run-level external index table for active and inactive consistency tags."""

    filename = "consistency_tags.json"

    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir)
        self.path = self.run_dir / self.filename
        self.records: list[dict[str, Any]] = []

    @classmethod
    def from_population(cls, run_dir: Path, population: list[Any]) -> "ConsistencyTagIndex":
        index = cls(run_dir)
        records: list[dict[str, Any]] = []
        for ind in population:
            if isinstance(ind, dict):
                ind_id = int(ind.get("id"))
                origin = ind.get("origin", "")
                generation = ind.get("generation")
                tags = ind.get("consistency_tags", [])
            else:
                ind_id = int(getattr(ind, "id"))
                origin = getattr(ind, "origin", "")
                generation = getattr(ind, "generation", None)
                tags = getattr(ind, "consistency_tags", [])
            for tag_payload in normalize_tags(tags):
                tag = ConsistencyTag.from_dict(tag_payload)
                records.append(
                    {
                        "tag": tag.to_dict(),
                        "individual_id": ind_id,
                        "origin": origin,
                        "generation": generation,
                        "active": tag.is_active,
                    }
                )
        index.records = records
        return index

    def save(self) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "updated_at": timestamp(),
            "records": self.records,
        }
        self.path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def load(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"version": 1, "records": []}
        return json.loads(self.path.read_text(encoding="utf-8"))


def write_individual_consistency_tags(individual_dir: Path, tags: list[dict[str, Any]] | None) -> None:
    """Persist an individual's consistency tags beside result.json."""
    individual_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "updated_at": timestamp(),
        "tags": normalize_tags(tags),
    }
    (individual_dir / "consistency_tags.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
