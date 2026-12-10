"""Jasin & Sinha (2015) — DLP-based correlated rounding for multi-item fulfillment."""

from .dlp import DLPSolution, solve_dlp, verify_solution
from .policies import (
    make_dpfc,
    make_fictitious_only,
    make_ipfc,
    make_myopic,
)
from .simulator import SimResult, regret_ratio, simulate

__all__ = [
    "DLPSolution",
    "solve_dlp",
    "verify_solution",
    "make_ipfc",
    "make_dpfc",
    "make_myopic",
    "make_fictitious_only",
    "SimResult",
    "simulate",
    "regret_ratio",
]
