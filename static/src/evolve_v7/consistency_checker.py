"""Implementation-consistency checker for v7 presolve/dispatch individuals.

This checker is INDEPENDENT of the hard-rule list (rules.md). It audits
intent-vs-implementation consistency: whether each individual's code actually
implements what its own comments/metadata claim (PRESOLVE_PURPOSE,
ARTIFACT_DATA_SCHEMA, DISPATCH_STRATEGY, Artifact description/form), and
whether its cost/information semantics match the authoritative environment
spec (``env_spec.ENVIRONMENT_SPEC``).

Two layers:

- static AST flags (free, deterministic): dispatch never touches the artifact
  channel, rng API misuse, etc. These are fed to the judge as verified facts.
- LLM judge (``check_population``): an independent model at temperature 0
  audits the whole population in batches after each generation. Called by the
  engine; never consumes the evolution API-call budget.

CLI: ``python -m static.src.evolve_v7.consistency_checker <run_dir>`` scans
every individual of a run directory (static flags only, no LLM) before a
manual review round.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import time
import uuid
from experiment_store import atomic_json

from static.src.evolve_v7.env_spec import ENVIRONMENT_SPEC
from static.src.utils.consistency_tags import active_tags as active_consistency_tags
from static.src.utils.human_tags import active_tags
from static.src.utils.llm_client import get_response, LLMResponse, trace_transport

# Attribute calls that numpy.random.Generator does not provide.
_BAD_RNG_ATTRS = frozenset({"randint", "rand", "randn"})


@dataclass
class StaticFlag:
    check_id: str
    stage: str  # "presolve" | "dispatch"
    message: str


# ---------------------------------------------------------------------------
# Static (AST) flags
# ---------------------------------------------------------------------------


def static_flags(presolve_code: str, dispatch_code: str) -> list[StaticFlag]:
    """Deterministic findings that need only the two source strings."""
    flags: list[StaticFlag] = []
    try:
        tree = ast.parse(dispatch_code)
    except SyntaxError as exc:
        return [StaticFlag("D_PARSE", "dispatch", f"dispatch code does not parse: {exc}")]

    calls_artifact_data = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id == "artifact_data":
                calls_artifact_data = True
            if isinstance(func, ast.Attribute) and func.attr in _BAD_RNG_ATTRS:
                flags.append(
                    StaticFlag(
                        "D_RNG_API",
                        "dispatch",
                        f"rng is a numpy.random.Generator; '.{func.attr}()' does not exist "
                        "(use integers()/random()/standard_normal())",
                    )
                )
    if not calls_artifact_data:
        flags.append(
            StaticFlag(
                "D_NO_ARTIFACT_CHANNEL",
                "dispatch",
                "dispatch never calls artifact_data(); the artifact channel is unused",
            )
        )
    return flags


# ---------------------------------------------------------------------------
# LLM judge
# ---------------------------------------------------------------------------

_JUDGE_INSTRUCTIONS = """\
You are auditing evolved code for an online order-fulfillment simulator.

ENVIRONMENT SPEC (authoritative semantics):
%s

RUNTIME AND IMPORTS (out of scope for this audit):
Both code stages run in a standard scientific-Python environment where the
code may import and use common computational packages freely. Import choices
are not part of this audit: never report the presence, absence, or style of
an import as an inconsistency, and never call code "not executable" over
import-related observations.

For EACH individual below, judge INTENT-VS-IMPLEMENTATION CONSISTENCY ONLY:
1. presolve: does the code implement what its # PRESOLVE_PURPOSE and
   # ARTIFACT_DATA_SCHEMA comments and its Artifact description/form claim?
   Does the returned Artifact.data actually match the documented schema
   (keys, shapes, dtypes, semantics)? Is the computation consistent with the
   environment spec above (cost model, arrival process, inventory dynamics)?
2. dispatch: does the code implement its # DISPATCH_STRATEGY comment? Does it
   read the artifact according to the documented schema (keys, indices,
   offsets)? Is its cost reasoning consistent with the environment spec
   (per-order box fee, per-item variable cost, fallback facility 0 pricing)?

Do NOT judge whether the approach is good, fast, or optimal. Only judge
whether the implementation matches its stated intent and the environment
semantics. When static analysis flags are provided for an individual, they
are verified facts — incorporate them.

Some individuals may also carry HUMAN-ON-THE-LOOP TAGS. These are soft human
suggestions, not hard rules. Judge them separately: deactivate a tag only when
the current presolve/dispatch code clearly addresses the tag's requested
direction. If the code only partially addresses it, or you are unsure, keep it
active.

Some individuals may carry CONSISTENCY-FIX TAGS: concrete inconsistencies
flagged by a previous audit of this lineage (their text is authoritative —
it came from an earlier verdict). Judge them separately via
consistency_tag_verdicts: deactivate a tag only when the issue it describes
is clearly resolved in the current code. If the issue persists, is only
partially fixed, or you are unsure, keep the tag active.

Return exactly one fenced json code block containing a JSON array with one
object per individual, and no prose outside it:
[
  {
    "individual_id": <int>,
    "presolve_consistent": true|false,
    "dispatch_consistent": true|false,
    "presolve_issues": ["<concrete inconsistency, empty if consistent>"],
    "dispatch_issues": ["<concrete inconsistency, empty if consistent>"],
    "human_tag_verdicts": [
      {"tag_id": "<id>", "deactivate": true|false, "reason": "<short reason>"}
    ],
    "consistency_tag_verdicts": [
      {"tag_id": "<id>", "deactivate": true|false, "reason": "<short reason>"}
    ]
  },
  ...
]
"""

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\[.*?\])\s*```", re.DOTALL)


def _build_judge_prompt(batch: list[Any], flags_by_id: dict[int, list[StaticFlag]]) -> str:
    parts = [_JUDGE_INSTRUCTIONS % ENVIRONMENT_SPEC]
    for ind in batch:
        flags = flags_by_id.get(ind.id, [])
        flag_text = (
            "\n".join(f"- [{f.check_id}] ({f.stage}) {f.message}" for f in flags)
            if flags
            else "- none"
        )
        tags = active_tags(getattr(ind, "human_tags", []))
        tag_text = (
            "\n".join(
                "- {id} [{scope}, {severity}]: {title}\n"
                "  Guidance: {instruction}\n"
                "  Rationale: {rationale}".format(
                    id=tag.get("id", ""),
                    scope=tag.get("scope", "both"),
                    severity=tag.get("severity", "medium"),
                    title=tag.get("title", ""),
                    instruction=tag.get("instruction", ""),
                    rationale=tag.get("rationale", ""),
                )
                for tag in tags
            )
            if tags
            else "- none"
        )
        consistency_tags = active_consistency_tags(getattr(ind, "consistency_tags", []))
        consistency_tag_text = (
            "\n".join(
                "- {id} [{scope}, {severity}]: {title}\n"
                "  Issues:\n{issues}".format(
                    id=tag.get("id", ""),
                    scope=tag.get("scope", "both"),
                    severity=tag.get("severity", "medium"),
                    title=tag.get("title", ""),
                    issues="\n".join(
                        f"    {line}"
                        for line in str(tag.get("instruction", "")).splitlines()
                    ),
                )
                for tag in consistency_tags
            )
            if consistency_tags
            else "- none"
        )
        parts.append(
            f"INDIVIDUAL {ind.id}\n"
            f"Static analysis flags (verified facts):\n{flag_text}\n\n"
            f"Active human tags (soft guidance; judge deactivation separately):\n{tag_text}\n\n"
            f"Active consistency-fix tags (previous audit findings; judge resolution separately):\n"
            f"{consistency_tag_text}\n\n"
            f"presolve code:\n```python\n{ind.presolve_code}\n```\n\n"
            f"dispatch code:\n```python\n{ind.dispatch_code}\n```"
        )
    return "\n\n".join(parts)


def _parse_judge_response(response: str) -> list[dict[str, Any]] | None:
    match = _JSON_BLOCK_RE.search(response)
    candidate = match.group(1) if match else response.strip()
    try:
        data = json.loads(candidate)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(data, list):
        return None
    return [item for item in data if isinstance(item, dict)]


def _failed_record(individual_id: int, error: str) -> dict[str, Any]:
    return {
        "individual_id": individual_id,
        "parse_ok": False,
        "presolve_consistent": None,
        "dispatch_consistent": None,
        "presolve_issues": [],
        "dispatch_issues": [],
        "human_tag_verdicts": [],
        "consistency_tag_verdicts": [],
        "static_flags": [],
        "error": error,
    }


def check_population(
    population: list[Any],
    *,
    model: str,
    backend: str = "api",
    batch_size: int = 16,
    timeout: float = 600.0,
    max_tokens: int = 16000,
    trace_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Audit every population individual with the independent checker model.

    Returns one record per individual with keys: individual_id, parse_ok,
    presolve_consistent, dispatch_consistent, presolve_issues,
    dispatch_issues, static_flags, error. LLM failures are captured per
    record (parse_ok=False), never raised.
    """
    individuals = list(population)
    if not individuals:
        return []

    flags_by_id = {
        ind.id: static_flags(ind.presolve_code, ind.dispatch_code) for ind in individuals
    }
    batches = [
        individuals[i : i + max(batch_size, 1)]
        for i in range(0, len(individuals), max(batch_size, 1))
    ]

    def judge_batch(batch: list[Any]) -> list[dict[str, Any]]:
        prompt = _build_judge_prompt(batch, flags_by_id)
        call_dir = trace_dir / uuid.uuid4().hex if trace_dir else None
        if call_dir:
            call_dir.mkdir(parents=True)
            (call_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
            atomic_json(call_dir / "meta.json", {"status": "reserved", "model": model,
                "individual_ids": [ind.id for ind in batch]})
        # The judge is a mechanical auditor: disable thinking on reasoning
        # models so the JSON verdict is not crowded out by reasoning tokens.
        extra: dict[str, Any] = {}
        if model.lower().startswith("deepseek"):
            extra["thinking"] = {"type": "disabled"}
        # Outer retry on top of the client's short retries: one judge call
        # covers the whole batch, and a multi-minute network/proxy outage
        # must not zero out an entire generation's verdicts.
        response: Any = None
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                with trace_transport(call_dir / "transport.jsonl" if call_dir else None):
                    response = get_response(
                        prompt,
                        backend=backend,
                        model=model,
                        temperature=0.0,
                        max_tokens=max_tokens,
                        timeout=timeout,
                        max_retries=3,
                        return_details=True,
                        **extra,
                    )
                if isinstance(response, LLMResponse):
                    if call_dir:
                        atomic_json(call_dir / f"attempt_{attempt + 1}.json", {
                            "usage": response.usage, "raw": response.raw,
                            "finish_reason": response.finish_reason})
                    response = response.content
                if call_dir:
                    (call_dir / "response.txt").write_text(str(response), encoding="utf-8")
                    atomic_json(call_dir / "meta.json", {"status": "completed", "model": model,
                        "individual_ids": [ind.id for ind in batch], "outer_attempts": attempt + 1})
                break
            except Exception as exc:  # noqa: BLE001 - reported per record below
                last_exc = exc
                if call_dir:
                    atomic_json(call_dir / f"attempt_{attempt + 1}_error.json", {"error": str(exc)})
                    atomic_json(call_dir / "meta.json", {"status": "failed", "model": model,
                        "individual_ids": [ind.id for ind in batch], "outer_attempts": attempt + 1, "error": str(exc)})
                if attempt < 2:
                    time.sleep(60.0)
        if response is None:
            return [_failed_record(ind.id, f"judge call failed: {last_exc}") for ind in batch]
        parsed = _parse_judge_response(response if isinstance(response, str) else str(response))
        if parsed is None:
            return [_failed_record(ind.id, "judge response did not parse as JSON") for ind in batch]
        by_id = {}
        for item in parsed:
            try:
                by_id[int(item.get("individual_id"))] = item
            except (TypeError, ValueError):
                continue
        records = []
        for ind in batch:
            item = by_id.get(ind.id)
            if item is None:
                records.append(_failed_record(ind.id, "individual missing in judge response"))
                continue
            records.append(
                {
                    "individual_id": ind.id,
                    "parse_ok": True,
                    "presolve_consistent": item.get("presolve_consistent"),
                    "dispatch_consistent": item.get("dispatch_consistent"),
                    "presolve_issues": list(item.get("presolve_issues") or []),
                    "dispatch_issues": list(item.get("dispatch_issues") or []),
                    "human_tag_verdicts": list(item.get("human_tag_verdicts") or []),
                    "consistency_tag_verdicts": list(item.get("consistency_tag_verdicts") or []),
                    "static_flags": [asdict(f) for f in flags_by_id.get(ind.id, [])],
                    "error": None,
                }
            )
        return records

    records: list[dict[str, Any]] = []
    if len(batches) == 1:
        records = judge_batch(batches[0])
    else:
        with ThreadPoolExecutor(max_workers=len(batches)) as executor:
            future_to_idx = {
                executor.submit(judge_batch, batch): idx
                for idx, batch in enumerate(batches)
            }
            ordered: list[list[dict[str, Any]] | None] = [None] * len(batches)
            for future in as_completed(future_to_idx):
                ordered[future_to_idx[future]] = future.result()
            for batch_records in ordered:
                records.extend(batch_records or [])
    return records


# ---------------------------------------------------------------------------
# CLI: static flags only (no LLM), for pre-review scans of a run directory
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Scan all individuals of a run for static consistency flags (no LLM)."
    )
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--json", type=Path, default=None, help="also write results as JSON")
    args = parser.parse_args(argv)

    ind_dir = args.run_dir / "individuals"
    if not ind_dir.is_dir():
        raise SystemExit(f"no individuals/ directory in {args.run_dir}")

    rows = []
    n_flagged = 0
    for sub in sorted(ind_dir.iterdir()):
        if not (sub / "presolve.py").is_file() or not (sub / "dispatch.py").is_file():
            continue
        flags = static_flags(
            (sub / "presolve.py").read_text(encoding="utf-8"),
            (sub / "dispatch.py").read_text(encoding="utf-8"),
        )
        if flags:
            n_flagged += 1
        rows.append({"individual": sub.name, "flags": [asdict(f) for f in flags]})

    print(f"scanned {len(rows)} individuals; {n_flagged} flagged\n")
    for row in rows:
        if not row["flags"]:
            continue
        print(row["individual"])
        for f in row["flags"]:
            print(f"  [{f['check_id']}] ({f['stage']}) {f['message']}")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2)
        print(f"\nJSON written to {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
