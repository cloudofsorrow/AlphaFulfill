"""Human-on-the-loop tag data model and persistence helpers."""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


ACTIVE_STATUSES = frozenset({"open", "active"})
INACTIVE_STATUSES = frozenset({"deactivated", "resolved", "closed", "done"})


@dataclass
class HumanTag:
    """Persistent human guidance attached to an evolved individual lineage."""

    id: str
    status: str = "open"
    scope: str = "both"
    severity: str = "medium"
    title: str = ""
    instruction: str = ""
    rationale: str = ""
    created_at: str = ""
    source: str = ""
    deactivated_at: str | None = None
    deactivated_by: str | None = None
    deactivation_reason: str | None = None
    history: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "HumanTag":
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


def today() -> str:
    return datetime.now().date().isoformat()


def timestamp() -> str:
    return datetime.now().isoformat(timespec="seconds")


def normalize_tags(tags: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Return canonical tag dictionaries while preserving unknown-free input."""
    return [HumanTag.from_dict(tag).to_dict() for tag in (tags or []) if isinstance(tag, dict)]


def active_tags(tags: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Return active/open tags only."""
    return [tag for tag in normalize_tags(tags) if HumanTag.from_dict(tag).is_active]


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
        tag = HumanTag.from_dict(payload)
        if tag.id in tag_ids and tag.is_active:
            tag.deactivate(by=by, reason=reasons.get(tag.id, "checker marked tag addressed"))
            changed.append(tag.id)
        updated.append(tag.to_dict())
    return updated, changed


class HumanTagIndex:
    """Run-level external index table for active and inactive human tags."""

    filename = "human_tags.json"

    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir)
        self.path = self.run_dir / self.filename
        self.records: list[dict[str, Any]] = []

    @classmethod
    def from_population(cls, run_dir: Path, population: list[Any]) -> "HumanTagIndex":
        index = cls(run_dir)
        records: list[dict[str, Any]] = []
        for ind in population:
            if isinstance(ind, dict):
                ind_id = int(ind.get("id"))
                origin = ind.get("origin", "")
                generation = ind.get("generation")
                review_metadata = ind.get("review_metadata", {})
                if not review_metadata:
                    review_metadata = {
                        "source_run": ind.get("source_run"),
                        "source_id": ind.get("source_id"),
                    }
                tags = ind.get("human_tags", [])
            else:
                ind_id = int(getattr(ind, "id"))
                origin = getattr(ind, "origin", "")
                generation = getattr(ind, "generation", None)
                review_metadata = getattr(ind, "review_metadata", {})
                tags = getattr(ind, "human_tags", [])
            for tag_payload in normalize_tags(tags):
                tag = HumanTag.from_dict(tag_payload)
                records.append(
                    {
                        "tag": tag.to_dict(),
                        "individual_id": ind_id,
                        "origin": origin,
                        "generation": generation,
                        "source_run": review_metadata.get("source_run"),
                        "source_id": review_metadata.get("source_id"),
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


def write_individual_tags(individual_dir: Path, tags: list[dict[str, Any]] | None) -> None:
    """Persist an individual's tags beside result.json."""
    individual_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "updated_at": timestamp(),
        "tags": normalize_tags(tags),
    }
    (individual_dir / "human_tags.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
