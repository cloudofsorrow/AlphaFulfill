"""Archive for deployment-time generated candidates."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class OnlineCandidate:
    """One deployment-time generated candidate."""

    id: int
    created_period: int
    parent_name: str
    name: str
    presolve_code: str
    dispatch_code: str
    origin: str = "online_presolve_mutation"
    context: dict[str, Any] = field(default_factory=dict)
    prompt: str | None = None
    response: str | None = None
    llm_call: dict[str, Any] = field(default_factory=dict)
    llm_finish_reason: str | None = None
    llm_usage: dict[str, Any] = field(default_factory=dict)
    llm_reasoning_content: str = ""
    llm_raw_response: dict[str, Any] = field(default_factory=dict)
    extraction_ok: bool = False
    extraction_message: str = ""
    validation_ok: bool = False
    status: str = "generated"  # generated | rejected | archived | active | blocked
    proxy_eval: dict[str, Any] = field(default_factory=dict)

    def to_pair_name(self) -> str:
        return self.name


class OnlineArchive:
    """In-memory archive with optional on-disk materialization."""

    def __init__(self, archive_dir: Path | str | None = None) -> None:
        self.archive_dir = Path(archive_dir) if archive_dir is not None else None
        self.candidates: list[OnlineCandidate] = []
        self._next_id = 1
        if self.archive_dir is not None:
            self.archive_dir.mkdir(parents=True, exist_ok=True)
            (self.archive_dir / "individuals").mkdir(parents=True, exist_ok=True)
            (self.archive_dir / "llm_raw").mkdir(parents=True, exist_ok=True)
            (self.archive_dir / "extracted").mkdir(parents=True, exist_ok=True)

    def new_id(self) -> int:
        cid = self._next_id
        self._next_id += 1
        return cid

    def add(self, candidate: OnlineCandidate) -> None:
        self.candidates.append(candidate)
        self.save_candidate(candidate)

    def update(self, candidate: OnlineCandidate) -> None:
        self.save_candidate(candidate)

    def summary(self, limit: int = 8) -> list[dict[str, Any]]:
        out = []
        for cand in self.candidates[-limit:]:
            out.append(
                {
                    "id": cand.id,
                    "period": cand.created_period,
                    "parent": cand.parent_name,
                    "name": cand.name,
                    "status": cand.status,
                    "extraction_ok": cand.extraction_ok,
                    "validation_ok": cand.validation_ok,
                    "proxy_eval": cand.proxy_eval,
                }
            )
        return out

    def save_candidate(self, candidate: OnlineCandidate) -> None:
        if self.archive_dir is None:
            return
        idir = self.archive_dir / "individuals" / f"{candidate.id:05d}"
        idir.mkdir(parents=True, exist_ok=True)
        (idir / "presolve.py").write_text(candidate.presolve_code or "", encoding="utf-8")
        (idir / "dispatch.py").write_text(candidate.dispatch_code or "", encoding="utf-8")
        with open(idir / "context.json", "w", encoding="utf-8") as f:
            json.dump(_json_safe(candidate.context), f, indent=2)
        with open(idir / "proxy_eval.json", "w", encoding="utf-8") as f:
            json.dump(_json_safe(candidate.proxy_eval), f, indent=2)
        with open(idir / "result.json", "w", encoding="utf-8") as f:
            json.dump(_json_safe(_individual_record(candidate)), f, indent=2)
        self.save_llm_call(candidate)
        self.save_extraction(candidate)

    def load_candidate(self, candidate_id: int) -> OnlineCandidate:
        if self.archive_dir is None:
            raise ValueError("archive_dir is required to load candidates")
        path = self.archive_dir / "individuals" / f"{candidate_id:05d}" / "result.json"
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return OnlineCandidate(
            id=int(data["id"]),
            created_period=int(data["created_period"]),
            parent_name=str(data["parent_name"]),
            name=str(data["name"]),
            presolve_code=(path.parent / "presolve.py").read_text(encoding="utf-8"),
            dispatch_code=(path.parent / "dispatch.py").read_text(encoding="utf-8"),
            origin=str(data.get("origin", "online_presolve_mutation")),
            context=data.get("context", {}),
            extraction_ok=bool(data.get("extraction_ok", False)),
            extraction_message=str(data.get("extraction_message", "")),
            validation_ok=bool(data.get("validation_ok", False)),
            status=str(data.get("status", "generated")),
            proxy_eval=data.get("proxy_eval", {}),
        )

    def save_llm_call(self, candidate: OnlineCandidate) -> None:
        if self.archive_dir is None:
            return
        phase = candidate.origin
        call_dir = self.archive_dir / "llm_raw" / f"{candidate.id:04d}_{phase}"
        call_dir.mkdir(parents=True, exist_ok=True)
        (call_dir / "prompt.txt").write_text(candidate.prompt or "", encoding="utf-8")
        (call_dir / "response.txt").write_text(candidate.response or "", encoding="utf-8")
        (call_dir / "reasoning.txt").write_text(
            candidate.llm_reasoning_content or "",
            encoding="utf-8",
        )
        if candidate.llm_raw_response:
            with open(call_dir / "raw_response.json", "w", encoding="utf-8") as f:
                json.dump(_json_safe(candidate.llm_raw_response), f, indent=2)
        with open(call_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(_json_safe(_llm_record(candidate)), f, indent=2)

    def save_extraction(self, candidate: OnlineCandidate) -> None:
        if self.archive_dir is None:
            return
        stem = f"{candidate.id:04d}_{candidate.origin}_00"
        out_dir = self.archive_dir / "extracted"
        meta = {
            "call_id": candidate.id,
            "phase": candidate.origin,
            "index": 0,
            "ok": candidate.extraction_ok,
            "message": candidate.extraction_message,
            "code_path": f"{stem}.py" if candidate.presolve_code else None,
        }
        if candidate.presolve_code:
            (out_dir / f"{stem}.py").write_text(candidate.presolve_code, encoding="utf-8")
        with open(out_dir / f"{stem}.json", "w", encoding="utf-8") as f:
            json.dump(_json_safe(meta), f, indent=2)

    def save_report(self, payload: dict[str, Any]) -> None:
        if self.archive_dir is None:
            return
        payload = dict(payload)
        payload["llm_log"] = [_llm_record(c) for c in self.candidates]
        with open(self.archive_dir / "online_archive.json", "w", encoding="utf-8") as f:
            json.dump(_json_safe(payload), f, indent=2)


def _individual_record(candidate: OnlineCandidate) -> dict[str, Any]:
    return {
        "id": candidate.id,
        "origin": candidate.origin,
        "generation": None,
        "parent_ids": [],
        "parent_name": candidate.parent_name,
        "name": candidate.name,
        "created_period": candidate.created_period,
        "status": candidate.status,
        "extraction_ok": candidate.extraction_ok,
        "extraction_message": candidate.extraction_message,
        "validation_ok": candidate.validation_ok,
        "context": candidate.context,
        "proxy_eval": candidate.proxy_eval,
        "result": {
            "status": candidate.status,
            "validation_ok": candidate.validation_ok,
            "proxy_eval": candidate.proxy_eval,
        },
        "llm_call_id": candidate.id,
        "llm_phase": candidate.origin,
    }


def _llm_record(candidate: OnlineCandidate) -> dict[str, Any]:
    return {
        "call_id": candidate.id,
        "iteration": candidate.created_period,
        "phase": candidate.origin,
        "elapsed_sec": round(float(candidate.llm_call.get("elapsed_sec", 0.0)), 2),
        "prompt_length": len(candidate.prompt or ""),
        "response_length": len(candidate.response or ""),
        "reasoning_length": len(candidate.llm_reasoning_content or ""),
        "finish_reason": candidate.llm_finish_reason,
        "usage": candidate.llm_usage,
        "max_tokens": candidate.llm_call.get("max_tokens"),
        "timeout_seconds": candidate.llm_call.get("timeout_seconds"),
        "model": candidate.llm_call.get("model"),
        "backend": candidate.llm_call.get("backend"),
        "error": candidate.llm_call.get("error"),
        "individual_id": candidate.id,
        "parent_name": candidate.parent_name,
        "created_period": candidate.created_period,
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, float):
        if not np.isfinite(value):
            return str(value)
    return value
