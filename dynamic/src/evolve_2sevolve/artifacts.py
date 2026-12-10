"""Artifact validation, fingerprinting, and counterfactual perturbations."""

from __future__ import annotations

import copy
import hashlib
import pickle
from dataclasses import asdict, is_dataclass
from typing import Any

import numpy as np

from src.evolve_2sevolve.types import Artifact


DEFAULT_MAX_ARTIFACT_BYTES = 2_000_000


def normalize_artifact(obj: Any, *, max_bytes: int = DEFAULT_MAX_ARTIFACT_BYTES) -> Artifact:
    """Normalize an evolved return object into an ``Artifact`` and validate it."""
    if isinstance(obj, Artifact):
        artifact = obj
    elif is_dataclass(obj):
        payload = asdict(obj)
        artifact = _artifact_from_mapping(payload)
    elif isinstance(obj, dict):
        artifact = _artifact_from_mapping(obj)
    else:
        artifact = Artifact(
            id="artifact",
            description=f"Raw {type(obj).__name__} artifact",
            form=type(obj).__name__,
            data=obj,
        )

    if not isinstance(artifact.id, str) or not artifact.id.strip():
        raise ValueError("Artifact.id must be a non-empty string")
    if not isinstance(artifact.description, str) or not artifact.description.strip():
        raise ValueError("Artifact.description must be a non-empty string")
    if not isinstance(artifact.form, str) or not artifact.form.strip():
        raise ValueError("Artifact.form must be a non-empty string")

    size = serialized_size(artifact)
    if size > max_bytes:
        raise ValueError(f"Artifact serialized size {size} exceeds limit {max_bytes}")
    return artifact


def _artifact_from_mapping(payload: dict[str, Any]) -> Artifact:
    required = {"id", "description", "form", "data"}
    missing = required - set(payload)
    if missing:
        raise ValueError(f"Artifact mapping missing fields: {sorted(missing)}")
    return Artifact(
        id=str(payload["id"]),
        description=str(payload["description"]),
        form=str(payload["form"]),
        data=payload["data"],
    )


def serialized_size(obj: Any) -> int:
    """Return pickle size in bytes, raising when the object is not pickleable."""
    return len(pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL))


def stable_digest(obj: Any, *, max_bytes: int = 4096) -> str:
    """Stable digest of a pickleable object, truncating payload for speed."""
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    return hashlib.sha256(payload[:max_bytes]).hexdigest()[:16]


def artifact_fingerprint(artifact: Artifact | None) -> dict[str, Any]:
    """Summarize artifact shape/content for diagnostics and coarse dedupe."""
    if artifact is None:
        return {"kind": "none"}
    data = artifact.data
    fp: dict[str, Any] = {
        "kind": type(data).__name__,
        "id": artifact.id,
        "form": artifact.form,
        "size_bytes": serialized_size(artifact),
        "digest": stable_digest(artifact),
    }
    fp.update(_summarize_value(data, depth=0))
    return fp


def artifact_contains_nan(artifact: Artifact | None) -> bool:
    """True if any numeric array/scalar inside the artifact data contains NaN.

    inf is allowed: it is a legitimate sentinel in this codebase (e.g. the
    fallback facility's unlimited stock).  NaN never is — it means the
    presolve's arithmetic broke (0/0 etc.), and downstream consumers
    (dispatch, proxy simulations, LP solvers) would silently corrupt or hang.
    """
    if artifact is None:
        return False
    return _contains_nan(artifact.data)


def _contains_nan(value: Any, _depth: int = 0) -> bool:
    if _depth > 20:
        return False
    if isinstance(value, np.ndarray):
        return bool(
            np.issubdtype(value.dtype, np.number) and np.isnan(value).any()
        )
    if isinstance(value, float):
        return value != value  # NaN check
    if isinstance(value, dict):
        return any(_contains_nan(v, _depth + 1) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_nan(v, _depth + 1) for v in value)
    return False


def randomize_artifact(artifact: Artifact | None, rng: np.random.Generator | None = None) -> Artifact | None:
    """Return a shape-preserving randomized artifact where possible."""
    if artifact is None:
        return None
    rng = rng or np.random.default_rng(0)
    data = _randomize_value(artifact.data, rng)
    return Artifact(
        id=f"{artifact.id}_random",
        description=f"Randomized counterfactual for {artifact.description}",
        form=artifact.form,
        data=data,
    )


def simplify_artifact(artifact: Artifact | None) -> Artifact | None:
    """Return a coarser artifact that preserves broad scale but removes detail."""
    if artifact is None:
        return None
    data = _simplify_value(artifact.data)
    return Artifact(
        id=f"{artifact.id}_simple",
        description=f"Simplified counterfactual for {artifact.description}",
        form=artifact.form,
        data=data,
    )


def _summarize_value(value: Any, *, depth: int) -> dict[str, Any]:
    if isinstance(value, np.ndarray):
        finite = value[np.isfinite(value)] if np.issubdtype(value.dtype, np.number) else np.array([])
        summary: dict[str, Any] = {
            "shape": tuple(int(x) for x in value.shape),
            "dtype": str(value.dtype),
        }
        if finite.size:
            summary.update(
                {
                    "min": float(np.min(finite)),
                    "max": float(np.max(finite)),
                    "mean": float(np.mean(finite)),
                    "std": float(np.std(finite)),
                }
            )
        return summary
    if isinstance(value, dict):
        keys = list(value.keys())
        summary = {"keys": [repr(k) for k in keys[:20]], "n_keys": len(keys)}
        if depth < 1 and keys:
            summary["sample_values"] = [
                _summarize_value(value[k], depth=depth + 1) for k in keys[:3]
            ]
        return summary
    if isinstance(value, (list, tuple)):
        summary = {"length": len(value)}
        if depth < 1 and value:
            summary["sample_values"] = [
                _summarize_value(v, depth=depth + 1) for v in value[:3]
            ]
        return summary
    if isinstance(value, (int, float, np.number)):
        return {"value": float(value)}
    return {"repr": repr(value)[:200]}


def _randomize_value(value: Any, rng: np.random.Generator) -> Any:
    if isinstance(value, np.ndarray):
        arr = np.array(value, copy=True)
        if arr.size == 0:
            return arr
        flat = arr.reshape(-1)
        if np.issubdtype(arr.dtype, np.number):
            finite = flat[np.isfinite(flat)]
            if finite.size:
                shuffled = np.array(flat, copy=True)
                rng.shuffle(shuffled)
                noise_scale = float(np.std(finite)) * 0.05
                if noise_scale > 0:
                    shuffled = shuffled + rng.normal(0.0, noise_scale, size=shuffled.shape)
                return shuffled.reshape(arr.shape)
        shuffled = np.array(flat, copy=True)
        rng.shuffle(shuffled)
        return shuffled.reshape(arr.shape)
    if isinstance(value, dict):
        out = {}
        vals = [_randomize_value(v, rng) for v in value.values()]
        rng.shuffle(vals)
        for key, val in zip(value.keys(), vals, strict=False):
            out[key] = val
        return out
    if isinstance(value, list):
        vals = [_randomize_value(v, rng) for v in value]
        rng.shuffle(vals)
        return vals
    if isinstance(value, tuple):
        vals = [_randomize_value(v, rng) for v in value]
        rng.shuffle(vals)
        return tuple(vals)
    if isinstance(value, (int, float, np.number)):
        scale = abs(float(value)) or 1.0
        return float(value) + float(rng.normal(0.0, 0.25 * scale))
    try:
        return copy.deepcopy(value)
    except Exception:
        return None


def _simplify_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        arr = np.array(value, copy=True)
        if arr.size == 0 or not np.issubdtype(arr.dtype, np.number):
            return np.zeros_like(arr)
        finite = arr[np.isfinite(arr)]
        fill = float(np.mean(finite)) if finite.size else 0.0
        return np.full_like(arr, fill, dtype=float)
    if isinstance(value, dict):
        return {key: _simplify_value(val) for key, val in value.items()}
    if isinstance(value, list):
        return [_simplify_value(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_simplify_value(v) for v in value)
    if isinstance(value, (int, float, np.number)):
        return float(value)
    return None

