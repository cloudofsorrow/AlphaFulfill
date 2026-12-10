"""Correlated-rounding primitives from Ma (2023)."""

from __future__ import annotations

import numpy as np


def _weighted_pair(weights: np.ndarray, rng: np.random.Generator) -> tuple[int, int]:
    """Sample a ``(row, column)`` pair from a non-negative matrix."""
    flat = np.clip(np.asarray(weights, dtype=float), 0.0, None).reshape(-1)
    total = float(flat.sum())
    if total <= 1e-15:
        raise ValueError("cannot sample from zero weights")
    idx = int(rng.choice(flat.size, p=flat / total))
    return divmod(idx, weights.shape[1])


def independent_round(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Independently draw one facility for each item from its DLP marginal."""
    if x.ndim != 2:
        raise ValueError("x must be a facility-by-item matrix")
    chosen = np.zeros(x.shape[1], dtype=int)
    for i in range(x.shape[1]):
        probs = np.clip(x[:, i], 0.0, None)
        total = float(probs.sum())
        chosen[i] = 0 if total <= 1e-15 else int(rng.choice(x.shape[0], p=probs / total))
    return chosen


def dilate_round(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply DILATE rounding to one facility-by-item marginal matrix."""
    if x.ndim != 2:
        raise ValueError("x must be a facility-by-item matrix")
    opening_times = rng.exponential(size=x.shape[0])
    scores = np.full_like(x, np.inf, dtype=float)
    np.divide(opening_times[:, None], x, out=scores, where=x > 0)
    chosen = np.argmin(scores, axis=0).astype(int)
    chosen[np.isinf(scores).all(axis=0)] = 0
    return chosen


def force_open_round(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply Algorithm 2 (ForceOpen) exactly as in Ma's Julia repository."""
    if x.ndim != 2:
        raise ValueError("x must be a facility-by-item matrix")
    opening_times = rng.exponential(size=x.shape[0])
    scores = np.full_like(x, np.inf, dtype=float)
    np.divide(opening_times[:, None], x, out=scores, where=x > 0)

    for i in range(x.shape[1]):
        m = int(np.argmax(x[:, i]))
        u = float(x[m, i])
        if u <= 0:
            continue
        denominator = 1.0 - u + u * np.exp(1.0 / u) - np.e
        hide_probability = 0.0 if abs(denominator) <= 1e-15 else (1.0 - u) / denominator
        if rng.random() < float(np.clip(hide_probability, 0.0, 1.0)):
            scores[m, i] = 1.0 / u
        else:
            scores[m, i] = min(opening_times[m], 1.0) / u

    chosen = np.argmin(scores, axis=0).astype(int)
    chosen[np.isinf(scores).all(axis=0)] = 0
    return chosen


def js_round(x: np.ndarray, rng: np.random.Generator, epsilon: float = 1e-12) -> np.ndarray:
    """Port the repository's Jasin--Sinha three-step correlated rounding."""
    if x.ndim != 2:
        raise ValueError("x must be a facility-by-item matrix")
    K, n = x.shape
    if n == 0:
        return np.zeros(0, dtype=int)

    # Step 1: DECOMPOSE. Index m=1..n; index 0 is unused.
    tilde = np.zeros((n + 1, K, n), dtype=float)
    for k in range(K):
        v = np.clip(x[k], 0.0, None).copy()
        for m in range(n, 0, -1):
            mask = v > epsilon
            count = int(mask.sum())
            if count > m:
                raise ValueError(f"invalid decomposition: {count} positive entries at m={m}")
            level = float(v[mask].min()) if count == m else 0.0
            if level > 0:
                tilde[m, k, mask] = level
                v[mask] -= level
                v[np.abs(v) <= epsilon] = 0.0

    # Step 2: interval lengths |H_km| = (m/n) M_km.
    maxima = tilde.max(axis=2)
    lengths = np.zeros((K, n), dtype=float)
    for k in range(K):
        for m in range(1, n + 1):
            lengths[k, m - 1] = maxima[m, k] * m / n

    # Step 3: subtract the primary interval share and sample a shared (k,m).
    reduced = tilde.copy()
    for m in range(1, n + 1):
        for k in range(K):
            positive = reduced[m, k] > epsilon
            reduced[m, k, positive] -= lengths[k, m - 1]
            reduced[m, k, np.abs(reduced[m, k]) <= epsilon] = 0.0
            if np.any(reduced[m, k] < -epsilon):
                raise ValueError("negative JS residual weight")

    try:
        primary_k, primary_m0 = _weighted_pair(lengths, rng)
    except ValueError:
        return independent_round(x, rng)
    primary_m = primary_m0 + 1

    chosen = np.zeros(n, dtype=int)
    for i in range(n):
        if tilde[primary_m, primary_k, i] > epsilon:
            chosen[i] = primary_k
        else:
            residual_weights = reduced[1:, :, i].T  # rows k, columns m=1..n
            try:
                chosen[i], _ = _weighted_pair(residual_weights, rng)
            except ValueError:
                chosen[i] = independent_round(x[:, i:i + 1], rng)[0]
    return chosen
