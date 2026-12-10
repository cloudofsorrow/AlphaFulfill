"""LLM-backed deployment-context mutation."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from src.evolve_2sevolve.code_extractor import extract_and_validate_presolve
from src.evolve_2sevolve.deployment_context import WindowDiagnostics, summarize_diagnostics
from src.evolve_2sevolve.online_archive import OnlineCandidate
from src.utils.llm_client import LLMResponse, get_response


@dataclass
class OnlineMutationConfig:
    """LLM settings for deployment-time mutation."""

    backend: str = "api"
    model: str = "gpt-5.5"
    temperature: float = 0.9
    max_tokens: int = 40000
    llm_timeout_seconds: float = 600.0
    max_helpers: int = 5


@dataclass
class MutationResult:
    """Result of one online mutation call."""

    candidate: OnlineCandidate
    api_call_used: bool
    error: str | None = None


class OnlineMutator:
    """Generate regime-specialist presolve mutations."""

    def __init__(self, cfg: OnlineMutationConfig) -> None:
        self.cfg = cfg

    def mutate_presolve(
        self,
        *,
        candidate_id: int,
        period: int,
        parent_name: str,
        parent_presolve_code: str,
        parent_dispatch_code: str,
        diagnostics: WindowDiagnostics,
        archive_summary: list[dict[str, Any]] | None = None,
    ) -> MutationResult:
        prompt = build_online_presolve_mutation_prompt(
            parent_name=parent_name,
            parent_presolve_code=parent_presolve_code,
            diagnostics=diagnostics,
            archive_summary=archive_summary or [],
            max_helpers=self.cfg.max_helpers,
        )
        name = f"online_presolve_from_{parent_name}_t{period}_c{candidate_id:04d}"
        candidate = OnlineCandidate(
            id=candidate_id,
            created_period=period,
            parent_name=parent_name,
            name=name,
            presolve_code="",
            dispatch_code=parent_dispatch_code,
            context=diagnostics.to_prompt_dict(),
            prompt=prompt,
            llm_call={
                "backend": self.cfg.backend,
                "model": self.cfg.model,
                "temperature": self.cfg.temperature,
                "max_tokens": self.cfg.max_tokens,
                "timeout_seconds": self.cfg.llm_timeout_seconds,
                "max_helpers": self.cfg.max_helpers,
            },
        )
        t0 = time.perf_counter()
        try:
            response = get_response(
                prompt,
                backend=self.cfg.backend,
                model=self.cfg.model,
                temperature=self.cfg.temperature,
                max_tokens=self.cfg.max_tokens,
                timeout=self.cfg.llm_timeout_seconds,
                return_details=True,
            )
            candidate.llm_call["elapsed_sec"] = time.perf_counter() - t0
            if isinstance(response, LLMResponse):
                content = response.content
                candidate.llm_finish_reason = response.finish_reason
                candidate.llm_usage = response.usage
                candidate.llm_reasoning_content = response.reasoning_content
                candidate.llm_raw_response = response.raw
            else:
                content = str(response)
            candidate.response = content
            code, msg = extract_and_validate_presolve(
                content,
                max_helpers=self.cfg.max_helpers,
            )
            candidate.extraction_ok = code is not None
            candidate.extraction_message = msg
            if code is not None:
                candidate.presolve_code = code
                candidate.validation_ok = True
                candidate.status = "archived"
            else:
                candidate.status = "rejected"
            return MutationResult(candidate=candidate, api_call_used=True)
        except Exception as exc:
            candidate.llm_call["elapsed_sec"] = time.perf_counter() - t0
            candidate.llm_call["error"] = str(exc)
            candidate.status = "rejected"
            candidate.extraction_message = str(exc)
            return MutationResult(candidate=candidate, api_call_used=True, error=str(exc))


def build_online_presolve_mutation_prompt(
    *,
    parent_name: str,
    parent_presolve_code: str,
    diagnostics: WindowDiagnostics,
    archive_summary: list[dict[str, Any]],
    max_helpers: int,
) -> str:
    """Prompt for a deployment-regime specialist presolve mutation."""
    return f"""\
You are improving a DEPLOYED two-stage online fulfillment policy.

At deployment time, the algorithm sees only static parameters, current
inventory, observed arrivals so far, and prior/empirical demand estimates.
The true future demand distribution is hidden. The dispatcher is already fixed;
your task is to mutate only presolve(inst) so that its Artifact gives the
fixed dispatcher a better pricing/inventory-use posture for the currently
observed regime.

Important design intent:
- Do NOT write a generic all-purpose average-case presolve.
- Write a regime-specialist presolve that is plausible for the observed
  deployment context.
- It may be more aggressive than a static-average policy if the window suggests
  demand downturn, low demand, high fallback pain, mix churn, or inventory
  over-protection.
- It may be more conservative if the window suggests bottleneck items or rising
  demand pressure.
- Keep the Artifact schema clear and bounded.
- Do not use files, network, subprocess, eval, exec, compile, open, input, or
  __import__.

Current active pair: {parent_name}

Observed deployment diagnostics:
{summarize_diagnostics(diagnostics)}

Recent online archive summary:
{archive_summary}

Current presolve:
```python
{parent_presolve_code}
```

Output requirements:
- Return exactly one fenced Python code block.
- Define presolve(inst).
- Begin with these comments:
  # PRESOLVE_PURPOSE: <decision purpose>
  # ARTIFACT_DATA_SCHEMA: <exact runtime schema>
  # DEPLOYMENT_SPECIALIST_FOR: <observed condition this is meant for>
  # RISK: <condition where this specialist may lose and should be rejected>
- Use at most {max_helpers} helper functions/classes.
- Return one Artifact(id=..., description=..., form=..., data=...).
"""
