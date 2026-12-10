"""Dynamic instance representation with time-leakage-safe views.

Model
-----
A dynamic instance is a static initial state plus ``n_changes`` demand
changes. The horizon (``initial.T``) is the total number of atomic periods;
demand only changes at ``change_periods`` (length ``n_changes``), sampled
inside the horizon by the generator.

Changes are stored as *percentage coefficients*, never as absolute demand
snapshots:

- ``city_scale[i]``: scalar, scales the whole city's demand uniformly.
- ``mix_shift[i]``: ``(n_order_types, n_regions)`` elementwise coefficient,
  adjusts the region / order-type mix.

The ground-truth demand at period ``t`` is::

    i = index of the latest change point <= t   (none -> coefficients = 1)
    lam_t = initial.lam * city_scale[i] * mix_shift[i]
    lam0_t = 1 - lam_t.sum()                    (clamped to a valid simplex)

The full coefficient arrays are the ground truth and are kept private to the
simulator; evolved algorithms only ever see an :class:`InstanceView` built
from the initial state and the observed arrival history.

On-disk format::

    <instance_name>/
        meta.json           # static fields ONLY (algorithm-readable)
        dynamic_meta.json   # PRIVATE: horizon, n_changes,
                            # change_time_points, dynamic metadata (seed_change,
                            # seed_order, segments, change_log, ...)
        arrays.npz          # initial static arrays (lam, S, c, b, d, region_pop)
        changes.json        # PRIVATE: {"city_scale": [...], "mix_shift": [...]}
        README.md

``dynamic_meta.json`` and ``changes.json`` are ground truth. They are never
loaded into ``initial.meta`` and are therefore unreachable from the
algorithm-facing :class:`InstanceView`. Instances saved by older code (which
embedded the dynamic metadata inside ``meta.json``) are still loadable — the
leaked keys are stripped from the view-visible meta on load.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from static.src.scenarios.jasin_sinha import Instance, make_instance

# Upper bound on the total arrival mass in a single period.
MAX_ARRIVAL_MASS = 0.99

# Available demand estimators for InstanceView (see _estimate_demand):
# - "window": padded sliding window over the most recent ``estimate_window``
#   periods; unsampled periods inside the window are filled with the initial
#   demand. Pure empirical once the window is full (exact zeros possible).
# - "blend": windowed empirical frequencies convex-blended with the initial
#   demand prior, w = n_observed / (n_observed + prior_strength); the prior
#   never vanishes, so positive-prior entries stay positive forever.
ESTIMATORS = ("window", "blend")


class InstanceView:
    """A time-limited, future-free view of a DynamicInstance.

    This is the object exposed to presolve/dispatch code. It contains:
    - static parameters of the problem,
    - the inventory state at the requested period index,
    - the *observed* arrival trajectory up to that period,
    - an empirical estimate of the currently active demand derived from the
      observed arrivals.

    The true underlying demand distribution (and the change coefficients) is
    intentionally NOT exposed. The algorithm must adapt based on samples,
    just as in a real online fulfilment problem.

    The default ``lam`` estimate is the padded sliding window (``window``);
    ``blend`` keeps a decaying initial-prior weight (see
    :meth:`_estimate_demand`). Algorithms that prefer their own estimator
    can always use the raw :meth:`observed_arrivals` history instead.
    """

    def __init__(
        self,
        initial: Instance,
        period_index: int,
        S: np.ndarray,
        observed_arrivals: list[tuple[int, int, int]],
        *,
        estimate_window: int | None = 1000,
        estimator: str = "window",
        prior_strength: float = 50.0,
    ) -> None:
        self._initial = initial
        self.period_index = period_index
        self.S = np.array(S, copy=True)
        self._observed_arrivals = list(observed_arrivals)
        if estimate_window is not None and int(estimate_window) < 1:
            raise ValueError(f"estimate_window must be >= 1 or None, got {estimate_window}")
        if estimator not in ESTIMATORS:
            raise ValueError(f"unknown estimator {estimator!r}; choose from {ESTIMATORS}")
        self._estimate_window = estimate_window
        self._estimator = estimator
        self._prior_strength = float(prior_strength)
        self.lam, self.lam0 = self._estimate_demand()

    def _estimate_demand(self) -> tuple[np.ndarray, float]:
        """Demand estimate from observed arrivals (see ``ESTIMATORS``).

        ``window`` (default) — padded sliding window over the most recent
        ``estimate_window`` periods::

            lam = (counts_in_window + (W - n_observed) * initial.lam) / W

        Periods inside the window that have not been sampled yet are
        *padded* with the initial demand (a legitimate stand-in: the initial
        distribution is the current distribution at deployment start). With
        no observations the estimate is exactly the initial demand; once the
        window is full the estimate is the pure empirical frequency — the
        prior contributes nothing beyond filling unobserved periods, so
        entries can legitimately become exactly 0.

        ``blend`` — windowed empirical frequencies convex-blended with the
        initial-demand prior::

            lam = (1 - w) * initial.lam + w * lam_empirical
            w   = n_observed / (n_observed + prior_strength)

        The prior weight decays as observations accumulate but never reaches
        zero, so every entry with positive prior stays positive forever.
        ``prior_strength = 0`` recovers the pure empirical estimate.

        ``n_observed`` counts sampled periods, not arrival records: the
        dispatch-time view is built after the current period's arrival is
        recorded (so period ``t`` counts as sampled iff an arrival at ``t``
        is present); presolve views at an epoch boundary have only sampled
        periods ``[0, t)``.

        If ``estimate_window`` is None the full history is used (``window``
        then degenerates to pure empirical over the full history). ``lam0``
        is the complement.
        """
        arrivals = self._observed_arrivals
        t = self.period_index
        lam_prior = np.asarray(self._initial.lam, dtype=float)

        # Arrivals are appended chronologically, so the last record tells
        # whether the current period has already been sampled.
        has_current = bool(arrivals) and arrivals[-1][0] == t
        n_total = t + 1 if has_current else t

        if self._estimate_window is not None:
            window = int(self._estimate_window)
            end = t + 1 if has_current else t  # exclusive
            t0 = end - window
            if t0 > 0:
                arrivals = [a for a in arrivals if a[0] >= t0]
            n_observed = min(n_total, window)
        else:
            n_observed = n_total

        counts = np.zeros((self.n_order_types, self.n_regions), dtype=float)
        for _t, q, j in arrivals:
            counts[q, j] += 1.0

        if self._estimator == "blend":
            if n_observed > 0:
                lam_emp = counts / n_observed
                w = (
                    n_observed / (n_observed + self._prior_strength)
                    if self._prior_strength > 0
                    else 1.0
                )
            else:
                lam_emp = np.array(lam_prior, copy=True)
                w = 0.0
            lam = (1.0 - w) * lam_prior + w * lam_emp
        elif self._estimate_window is not None:
            lam = (counts + (window - n_observed) * lam_prior) / window
        else:
            lam = counts / n_total if n_total > 0 else np.array(lam_prior, copy=True)

        lam0 = max(0.0, 1.0 - float(lam.sum()))
        return lam, lam0

    # ------------------------------------------------------------------
    # Static parameters forwarded from the initial instance
    # ------------------------------------------------------------------
    @property
    def n_items(self) -> int:
        return self._initial.n_items

    @property
    def n_regions(self) -> int:
        return self._initial.n_regions

    @property
    def n_facilities(self) -> int:
        return self._initial.n_facilities

    @property
    def n_order_types(self) -> int:
        return self._initial.n_order_types

    @property
    def T(self) -> int:
        return self._initial.T

    @property
    def horizon(self) -> int:
        """Full horizon length (== ``T``; named for the remaining-view contract)."""
        return self.T

    @property
    def periods_remaining(self) -> int:
        """Periods from the view's period index to the end of the horizon."""
        return max(1, self.T - self.period_index)

    def remaining_view(self) -> "RemainingHorizonView":
        """The remaining sub-problem as a static-style view.

        Returns a lightweight wrapper where ``T`` equals
        ``periods_remaining`` and everything else (lam, S, costs,
        ``period_index``, ``horizon``, ...) is forwarded unchanged. This is
        the correct object to pass to presolve / ``solve_dlp`` / forward
        simulation: the sub-problem at period ``t`` IS a static problem
        with horizon ``T - t``. Presolve always receives this view.
        """
        return RemainingHorizonView(self)

    def materialize_static_instance(self, T: int | None = None) -> Instance:
        """Materialize this view as a plain static :class:`Instance`.

        The returned instance carries the current demand estimate (``lam``,
        ``lam0``), the current inventory ``S`` and horizon ``T`` (defaults
        to this view's ``T``). Static tooling (v7 ``run_presolve`` /
        ``make_dispatcher``, ``prepare_baseline``) consumes it directly.
        A view never holds dynamic ground truth, so nothing leaks.
        """
        return dataclasses.replace(
            self._initial,
            lam=np.array(self.lam, dtype=float, copy=True),
            lam0=float(self.lam0),
            S=np.array(self.S, copy=True),
            T=int(T if T is not None else self.T),
            meta=dict(self.meta),
        )

    @property
    def order_types(self) -> list[tuple[int, ...]]:
        return self._initial.order_types

    @property
    def c(self) -> np.ndarray:
        return self._initial.c

    @property
    def b(self) -> np.ndarray:
        return self._initial.b

    @property
    def d(self) -> np.ndarray:
        return self._initial.d

    @property
    def region_pop(self) -> np.ndarray:
        return self._initial.region_pop

    @property
    def meta(self) -> dict:
        """Static provenance of the initial instance (a defensive copy).

        Never contains dynamic ground truth: change points, change
        coefficients and ``dynamic_*`` metadata live in ``dynamic_meta.json``
        on disk and on the private :class:`DynamicInstance` object, neither
        of which is reachable from this view.
        """
        return dict(self._initial.meta)

    @property
    def initial_S(self) -> np.ndarray:
        """Initial inventory at period 0 (deployment-start reference)."""
        return self._initial.S

    # ------------------------------------------------------------------
    # Observed trajectory
    # ------------------------------------------------------------------
    def observed_arrivals(
        self,
        *,
        window: int | None = None,
    ) -> list[tuple[int, int, int]]:
        """Return observed (period_index, q, j) arrivals.

        Parameters
        ----------
        window
            If given, return only the most recent ``window`` arrival
            *records*. WARNING: this counts records, NOT periods — with an
            arrival rate below 1 the last ``window`` records span more than
            ``window`` periods. Use the records' ``period_index`` field to
            build period-based windows. Otherwise return all arrivals up to
            ``period_index``.
        """
        arrivals = self._observed_arrivals
        if window is not None:
            arrivals = arrivals[-window:]
        return list(arrivals)

    def arrival_counts(self) -> np.ndarray:
        """Raw counts of observed (q, j) arrivals up to the current period."""
        counts = np.zeros((self.n_order_types, self.n_regions), dtype=float)
        for _t, q, j in self._observed_arrivals:
            counts[q, j] += 1.0
        return counts

    def __repr__(self) -> str:
        return (
            f"InstanceView(period_index={self.period_index}, "
            f"T={self.T}, observed_arrivals={len(self._observed_arrivals)})"
        )


class RemainingHorizonView:
    """Shallow wrapper exposing the remaining sub-problem as a static problem.

    ``T`` is the number of remaining periods; ``period_index`` keeps its
    absolute value (the sub-problem conceptually starts now). All other
    attributes — including ``periods_remaining`` and ``remaining_view()`` —
    are forwarded to the underlying :class:`InstanceView`.
    """

    def __init__(self, view: InstanceView) -> None:
        self._view = view

    @property
    def T(self) -> int:
        return self._view.periods_remaining

    @property
    def periods_remaining(self) -> int:
        return self._view.periods_remaining

    def remaining_view(self) -> "RemainingHorizonView":
        return self

    def materialize_static_instance(self, T: int | None = None) -> Instance:
        """Materialize the remaining sub-problem (``T`` = periods remaining)."""
        return self._view.materialize_static_instance(
            T=int(T if T is not None else self.periods_remaining)
        )

    def __getattr__(self, name: str):
        return getattr(self._view, name)

    def __repr__(self) -> str:
        return f"RemainingHorizonView(T={self.T}, base={self._view!r})"


@dataclass
class DynamicInstance:
    """A dynamic instance: initial state + percentage-change coefficients.

    ``initial.T`` is the horizon (total number of periods). Demand changes
    exactly ``n_changes`` times at ``change_periods``. The coefficient arrays
    are the ground truth; external code must call ``view(period_index, S)``
    to obtain a future-free ``InstanceView``.
    """

    initial: Instance
    change_periods: np.ndarray  # (n_changes,) int, period indices in [1, horizon)
    city_scale: np.ndarray      # (n_changes,) float, city-wide factor
    mix_shift: np.ndarray       # (n_changes, Q, J) float, elementwise factor
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.change_periods = np.asarray(self.change_periods, dtype=int).ravel()
        self.city_scale = np.asarray(self.city_scale, dtype=float).ravel()
        self.mix_shift = np.asarray(self.mix_shift, dtype=float)

        n = self.change_periods.shape[0]
        q, j = self.initial.n_order_types, self.initial.n_regions
        if self.city_scale.shape != (n,):
            raise ValueError(f"city_scale shape {self.city_scale.shape} != ({n},)")
        if n == 0:
            self.mix_shift = self.mix_shift.reshape(0, q, j)
        if self.mix_shift.shape != (n, q, j):
            raise ValueError(
                f"mix_shift shape {self.mix_shift.shape} != ({n}, {q}, {j})"
            )
        if n > 0:
            if np.any(self.change_periods < 1) or np.any(self.change_periods >= self.T):
                raise ValueError("change_periods must lie in [1, horizon)")
            # Keep change points sorted, applying the same permutation to the
            # coefficient arrays.
            order = np.argsort(self.change_periods, kind="stable")
            self.change_periods = self.change_periods[order]
            self.city_scale = self.city_scale[order]
            self.mix_shift = self.mix_shift[order]

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------
    @classmethod
    def from_static(cls, initial: Instance) -> "DynamicInstance":
        """Wrap a static instance as a dynamic instance with zero changes."""
        q, j = initial.n_order_types, initial.n_regions
        return cls(
            initial=initial,
            change_periods=np.zeros(0, dtype=int),
            city_scale=np.ones(0, dtype=float),
            mix_shift=np.ones((0, q, j), dtype=float),
        )

    # ------------------------------------------------------------------
    # Basic properties
    # ------------------------------------------------------------------
    @property
    def T(self) -> int:
        """Total number of periods (same semantics as a static instance)."""
        return self.initial.T

    @property
    def n_changes(self) -> int:
        """Number of demand changes (coefficient entries)."""
        return int(self.change_periods.shape[0])

    # ------------------------------------------------------------------
    # Ground-truth demand (internal / simulator use only)
    # ------------------------------------------------------------------
    def _change_index(self, period_index: int) -> int:
        """Index of the latest change point <= ``period_index`` (-1 if none)."""
        t = max(0, min(int(period_index), self.T - 1))
        return int(np.searchsorted(self.change_periods, t, side="right")) - 1

    def demand_at(self, period_index: int) -> tuple[np.ndarray, float]:
        """Return the ground-truth ``(lam, lam0)`` at the given period index.

        Computed purely from the initial state and the percentage
        coefficients of the latest active change point. The result is clamped
        so that ``lam.sum() + lam0 == 1`` always holds.
        """
        i = self._change_index(period_index)
        lam = np.array(self.initial.lam, copy=True)
        if i >= 0:
            lam = lam * self.city_scale[i] * self.mix_shift[i]

        total = float(lam.sum())
        if total > MAX_ARRIVAL_MASS:
            lam = lam / total * MAX_ARRIVAL_MASS
            total = MAX_ARRIVAL_MASS
        lam0 = 1.0 - total
        return lam, lam0

    def coefficients_at(self, period_index: int) -> tuple[float, np.ndarray]:
        """Return the active ``(city_scale, mix_shift)`` at the given period."""
        i = self._change_index(period_index)
        if i < 0:
            return 1.0, np.ones_like(self.initial.lam)
        return float(self.city_scale[i]), np.array(self.mix_shift[i], copy=True)

    # ------------------------------------------------------------------
    # Future-free view (the only object exposed to algorithms)
    # ------------------------------------------------------------------
    def view(
        self,
        period_index: int,
        S: np.ndarray,
        observed_arrivals: list[tuple[int, int, int]] | None = None,
        *,
        estimate_window: int | None = 1000,
        estimator: str = "window",
        prior_strength: float = 50.0,
    ) -> InstanceView:
        """Return a future-free view at the given period index.

        Parameters
        ----------
        period_index
            Current period index (0-based).
        S
            Current inventory state at this period index.
        observed_arrivals
            List of (period_index, q, j) arrivals observed up to and including
            ``period_index``. The view uses these samples to estimate the
            active demand; the true demand distribution is not exposed.
        estimate_window
            If given, the demand estimate uses the most recent
            ``estimate_window`` periods; None uses the full history.
        estimator
            ``"window"`` (padded sliding window, default) or ``"blend"``
            (windowed empirical blended with the initial-demand prior).
        prior_strength
            Prior weight for the ``blend`` estimator (ignored otherwise).
        """
        t = max(0, min(int(period_index), self.T - 1))
        arrivals = list(observed_arrivals) if observed_arrivals is not None else []
        # Drop any arrivals that are in the future of this view.
        arrivals = [(pt, q, j) for pt, q, j in arrivals if pt <= t]
        return InstanceView(
            self.initial,
            t,
            S,
            arrivals,
            estimate_window=estimate_window,
            estimator=estimator,
            prior_strength=prior_strength,
        )

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, root_dir: str | Path, name: str | None = None) -> Path:
        """Serialize dynamic instance to disk.

        Directory layout::

            <root_dir>/<name>/
                meta.json           # static fields ONLY (algorithm-readable
                                    # via InstanceView.meta — no ground truth)
                dynamic_meta.json   # PRIVATE: horizon, change points,
                                    # dynamic_* metadata (ground truth; never
                                    # exposed to algorithms)
                arrays.npz          # initial static instance arrays
                changes.json        # PRIVATE: percentage coefficients
                README.md
        """
        root = Path(root_dir)
        out_dir = root / name if name else root
        out_dir.mkdir(parents=True, exist_ok=True)

        # Static arrays + static-only meta.json.
        self.initial.save(root, name=name)

        changes_payload = {
            "city_scale": self.city_scale.tolist(),
            "mix_shift": self.mix_shift.tolist(),
        }
        with open(out_dir / "changes.json", "w", encoding="utf-8") as f:
            json.dump(changes_payload, f, default=str)

        # Ground truth lives in a separate private file so that the static
        # meta.json (which becomes InstanceView.meta) can never leak it.
        dynamic_payload = {
            "horizon": self.T,
            "n_changes": self.n_changes,
            "change_time_points": self.change_periods.tolist(),
            "meta": {k: v for k, v in self.meta.items()},
        }
        with open(out_dir / "dynamic_meta.json", "w", encoding="utf-8") as f:
            json.dump(dynamic_payload, f, indent=2, default=str)

        readme = [
            f"# Dynamic Instance: `{name or out_dir.name}`",
            "",
            f"- Horizon (total periods): {self.T}",
            f"- Number of demand changes: {self.n_changes}",
        ]
        if self.n_changes:
            readme.append(
                f"- Change periods: {self.change_periods.tolist()}"
            )
        for key, value in self.meta.items():
            readme.append(f"- {key}: {value}")

        segments = self.meta.get("segments")
        if segments:
            if self.meta.get("cumulative"):
                boundary_note = (
                    "系数在段间连续传递（累积式设计）：每段从上段的结束状态"
                    "继续演化，不重置回基线。"
                )
            else:
                boundary_note = (
                    "每段段首系数重置回基线，段间边界是文档化的阶跃。"
                )
            readme += [
                "",
                "## 分段 regime 表（gauntlet）",
                "",
                "需求模型：`lam_t = initial.lam × city_scale[i] × mix_shift[i]`，",
                "其中 `city_scale` 是全城等比缩放标量，`mix_shift[:, r]` 是 region r",
                f"内各订单类型的逐类型系数。{boundary_note}",
                "按 `[start, end)` 切片即可按段归因算法表现。",
                "",
                "| 段 | 区间 | regime | 变化内容 |",
                "|---|---|---|---|",
            ]
            for s in segments:
                readme.append(
                    f"| {s['index']} | [{s['start']}, {s['end']}) | {s['kind']} | {s['description']} |"
                )
        readme += [
            "",
            "Files:",
            "- `arrays.npz`: initial static instance arrays",
            "- `meta.json`: static fields only (algorithm-readable)",
            "- `dynamic_meta.json`: PRIVATE dynamic metadata (ground truth)",
            "- `changes.json`: PRIVATE percentage coefficients per change point",
            "",
            "Ground-truth demand at period `t`:",
            "`lam_t = initial.lam * city_scale[i] * mix_shift[i]` where `i` is",
            "the latest change point <= t. `changes.json` and `dynamic_meta.json`",
            "are ground truth and must NOT be exposed to evolved algorithms.",
        ]
        (out_dir / "README.md").write_text("\n".join(readme), encoding="utf-8")

        return out_dir

    @classmethod
    def load(cls, instance_dir: str | Path) -> "DynamicInstance":
        """Load a previously saved dynamic instance.

        Ground-truth metadata (change points, ``dynamic_*`` fields) is read
        from the private ``dynamic_meta.json`` into the :class:`DynamicInstance`
        object — never into ``initial.meta``, which algorithms can read via
        ``InstanceView.meta``. Instances saved by older code stored everything
        inside ``meta.json``; those keys are stripped from ``initial.meta``
        on load so legacy instances are leak-free too.
        """
        dpath = Path(instance_dir)
        if not (dpath / "changes.json").is_file():
            raise ValueError(
                f"Not a dynamic instance directory (missing changes.json): {dpath}. "
                "Generate one with scripts/generate_dynamic_instances.py."
            )
        initial = Instance.load(dpath)

        dynamic_meta_path = dpath / "dynamic_meta.json"
        if dynamic_meta_path.is_file():
            with open(dynamic_meta_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            change_time_points = payload["change_time_points"]
            dynamic_meta = dict(payload.get("meta", {}))
        else:
            # Old layout: dynamic fields embedded in meta.json.
            with open(dpath / "meta.json", "r", encoding="utf-8") as f:
                meta = json.load(f)
            change_time_points = meta.get("change_time_points", [])
            dynamic_meta = {
                k[len("dynamic_"):]: v
                for k, v in meta.items()
                if k.startswith("dynamic_")
            }
            # Sanitize the view-visible meta: purge every key that encodes
            # dynamic ground truth so these instances are leak-free too.
            for key in ("version", "horizon", "n_changes", "change_time_points"):
                initial.meta.pop(key, None)
            for key in [k for k in initial.meta if k.startswith("dynamic_")]:
                initial.meta.pop(key, None)

        with open(dpath / "changes.json", "r", encoding="utf-8") as f:
            raw_changes = json.load(f)

        return cls(
            initial=initial,
            change_periods=np.asarray(change_time_points, dtype=int),
            city_scale=np.asarray(raw_changes["city_scale"], dtype=float),
            mix_shift=np.asarray(raw_changes["mix_shift"], dtype=float),
            meta=dynamic_meta,
        )


def make_step_change_instance(
    *,
    seed: int = 3001,
    n_regions: int = 4,
    n_facilities: int = 3,
    n_items: int = 6,
    theta: int = 5,
    T: int = 1000,
    change_at: int = 500,
    lam_scale: float = 1.5,
) -> DynamicInstance:
    """Create a simple dynamic instance with one step-change in demand.

    ``T`` is the total number of periods (same as a static instance).
    ``change_at`` is the period index at which the whole city's demand is
    scaled by ``lam_scale`` (a single ``city_scale`` change).

    The static base is generated with base horizon ``T // theta`` so the
    initial inventory is sized for exactly ``T`` periods of demand — ``T``
    must be divisible by ``theta``.
    """
    if T % theta != 0:
        raise ValueError(f"T ({T}) must be divisible by theta ({theta})")
    inst = make_instance(
        n_regions=n_regions,
        n_facilities=n_facilities,
        n_items=n_items,
        theta=theta,
        T=T // theta,
        seed=seed,
    )
    assert inst.T == T

    return DynamicInstance(
        initial=inst,
        change_periods=np.array([change_at], dtype=int),
        city_scale=np.array([lam_scale], dtype=float),
        mix_shift=np.ones((1, inst.n_order_types, inst.n_regions), dtype=float),
        meta={"change_type": "city_total", "pattern": "step_up", "seed_change": seed},
    )
