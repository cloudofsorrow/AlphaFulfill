"""Selection helpers for deployment-time candidates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class OnlineSelectionConfig:
    """Safety and acceptance thresholds for new online candidates."""

    accept_margin: float = 0.001
    reject_if_anchor_worse_by: float = 0.01
    max_online_population: int = 20
    keep_initial_elite: int = 2

    def __post_init__(self) -> None:
        if self.accept_margin < 0:
            raise ValueError("accept_margin cannot be negative")
        if self.reject_if_anchor_worse_by < 0:
            raise ValueError("reject_if_anchor_worse_by cannot be negative")
        if self.max_online_population < 1:
            raise ValueError("max_online_population must be at least 1")
        if self.keep_initial_elite < 0:
            raise ValueError("keep_initial_elite cannot be negative")


@dataclass
class CandidateAcceptance:
    """Acceptance decision for one generated candidate."""

    accepted: bool
    reason: str
    candidate_cost: float
    incumbent_cost: float | None
    anchor_cost: float | None


def decide_candidate_acceptance(
    *,
    candidate_cost: float,
    incumbent_cost: float | None,
    anchor_cost: float | None,
    config: OnlineSelectionConfig,
) -> CandidateAcceptance:
    """Apply a conservative champion/challenger gate."""
    if not np.isfinite(candidate_cost):
        return CandidateAcceptance(
            False, "candidate proxy cost is not finite", candidate_cost, incumbent_cost, anchor_cost
        )

    if incumbent_cost is not None and np.isfinite(incumbent_cost):
        threshold = incumbent_cost * (1.0 - config.accept_margin)
        if candidate_cost > threshold:
            return CandidateAcceptance(
                False,
                f"candidate {candidate_cost:.4f} does not beat incumbent "
                f"{incumbent_cost:.4f} by margin {config.accept_margin:.4f}",
                candidate_cost,
                incumbent_cost,
                anchor_cost,
            )

    if anchor_cost is not None and np.isfinite(anchor_cost):
        threshold = anchor_cost * (1.0 + config.reject_if_anchor_worse_by)
        if candidate_cost > threshold:
            return CandidateAcceptance(
                False,
                f"candidate {candidate_cost:.4f} worse than anchor {anchor_cost:.4f} "
                f"beyond tolerance {config.reject_if_anchor_worse_by:.4f}",
                candidate_cost,
                incumbent_cost,
                anchor_cost,
            )

    return CandidateAcceptance(
        True,
        "candidate passed proxy champion/challenger gate",
        candidate_cost,
        incumbent_cost,
        anchor_cost,
    )
