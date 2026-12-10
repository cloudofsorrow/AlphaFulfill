"""Simple need-evolve gates for deployment-time mutation."""

from __future__ import annotations

from dataclasses import dataclass

from src.evolve_2sevolve.deployment_context import WindowDiagnostics


GATE_OFF = "off"
GATE_ALWAYS = "always"
GATE_SIMPLE = "simple_gate"
SUPPORTED_GATE_MODES = (GATE_OFF, GATE_ALWAYS, GATE_SIMPLE)


@dataclass
class EvolveGateConfig:
    """Configuration for first-version online-evolve triggering."""

    mode: str = GATE_SIMPLE
    min_period: int = 400
    evolve_interval: int = 400
    min_arrivals_window: int = 50
    lam_l1_threshold: float = 0.20
    fallback_units_threshold: int | None = None

    def __post_init__(self) -> None:
        if self.mode not in SUPPORTED_GATE_MODES:
            raise ValueError(f"Unsupported evolve gate mode {self.mode!r}")
        if self.min_period < 0:
            raise ValueError("min_period cannot be negative")
        if self.evolve_interval < 1:
            raise ValueError("evolve_interval must be at least 1")
        if self.min_arrivals_window < 0:
            raise ValueError("min_arrivals_window cannot be negative")
        if self.lam_l1_threshold < 0:
            raise ValueError("lam_l1_threshold cannot be negative")


@dataclass
class GateDecision:
    """Decision and explanation emitted at a segment boundary."""

    should_evolve: bool
    mode: str
    reason: str


def decide_need_evolve(
    diagnostics: WindowDiagnostics,
    config: EvolveGateConfig,
    *,
    last_evolve_period: int | None,
    api_calls_used: int = 0,
    max_api_calls: int | None = None,
) -> GateDecision:
    """Return whether online mutation should be attempted now."""
    if config.mode == GATE_OFF:
        return GateDecision(False, config.mode, "gate off")

    if max_api_calls is not None and api_calls_used >= max_api_calls:
        return GateDecision(False, config.mode, "online API budget exhausted")

    if diagnostics.period < config.min_period:
        return GateDecision(
            False,
            config.mode,
            f"period {diagnostics.period} < min_period {config.min_period}",
        )

    if last_evolve_period is not None:
        gap = diagnostics.period - last_evolve_period
        if gap < config.evolve_interval:
            return GateDecision(
                False,
                config.mode,
                f"only {gap} periods since last evolve < interval {config.evolve_interval}",
            )
    elif diagnostics.period % config.evolve_interval != 0:
        return GateDecision(
            False,
            config.mode,
            f"period {diagnostics.period} is not on evolve interval {config.evolve_interval}",
        )

    if config.mode == GATE_ALWAYS:
        return GateDecision(True, config.mode, "fixed evolve interval reached")

    if diagnostics.n_arrivals < config.min_arrivals_window:
        return GateDecision(
            False,
            config.mode,
            f"window arrivals {diagnostics.n_arrivals} < minimum {config.min_arrivals_window}",
        )

    if diagnostics.lam_l1_distance >= config.lam_l1_threshold:
        return GateDecision(
            True,
            config.mode,
            f"lam_l1_distance {diagnostics.lam_l1_distance:.4f} >= "
            f"{config.lam_l1_threshold:.4f}",
        )

    if (
        config.fallback_units_threshold is not None
        and diagnostics.segment_fallback_units is not None
        and diagnostics.segment_fallback_units >= config.fallback_units_threshold
    ):
        return GateDecision(
            True,
            config.mode,
            f"fallback units {diagnostics.segment_fallback_units} >= "
            f"{config.fallback_units_threshold}",
        )

    return GateDecision(False, config.mode, "no simple mismatch signal")
