"""Unified LLM client for vLLM and ChatGPT-compatible APIs.

Both backends share the same OpenAI chat-completion format under the hood;
only the endpoint and authentication differ.

When called without explicit endpoint / credential arguments the functions
fall back to the values defined in ``src.config``.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

import requests

try:
    from src.config import CONFIG
except ImportError:
    # Allow standalone usage (e.g. when the parent ``src`` package is not on
    # ``sys.path``) by silently skipping the config fallback.
    CONFIG = None  # type: ignore[misc]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LLMResponse:
    """Structured chat-completion response, including thinking metadata."""

    content: str
    reasoning_content: str
    finish_reason: str | None
    usage: dict[str, Any]
    raw: dict[str, Any]

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _is_deepseek(model: str | None) -> bool:
    """Check whether a model identifier belongs to the DeepSeek family."""
    return model is not None and model.lower().startswith("deepseek")


def _resolve_api_config(
    model: str | None,
    url: str | None,
    api_key: str | None,
) -> tuple[str, str, str]:
    """Resolve endpoint, credential and model, auto-switching for DeepSeek.

    When the effective model name starts with ``deepseek`` we fall back to
    ``CONFIG.deepseek`` for any credential that was not explicitly supplied.
    Explicit ``url`` / ``api_key`` arguments always take precedence.
    """
    cfg = CONFIG
    if cfg is None:
        return url or "", api_key or "", model or ""

    _model = model if model is not None else cfg.api.model

    if _is_deepseek(_model):
        _url = url if url is not None else cfg.deepseek.url
        _api_key = api_key if api_key is not None else cfg.deepseek.api_key
    else:
        _url = url if url is not None else cfg.api.url
        _api_key = api_key if api_key is not None else cfg.api.api_key

    return _url, _api_key, _model


def _build_payload(
    prompt: str,
    model: str | None,
    temperature: float,
    max_tokens: int,
    **extra: Any,
) -> dict[str, Any]:
    """Build the JSON payload for a chat-completion request."""
    payload: dict[str, Any] = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
    }
    thinking = extra.get("thinking")
    thinking_enabled = isinstance(thinking, dict) and thinking.get("type") == "enabled"
    if not (_is_deepseek(model) and thinking_enabled):
        payload["temperature"] = temperature
    if model is not None:
        payload["model"] = model
    payload.update(extra)
    return payload


def _extract_response(response_json: dict[str, Any]) -> LLMResponse:
    """Extract final content and preserve reasoning/termination diagnostics."""
    choices = response_json.get("choices", [])
    if not choices:
        raise ValueError(f"Empty choices in response: {response_json}")

    choice = choices[0]
    message = choice.get("message", {}) or {}
    content = message.get("content") or ""

    # Some older vLLM builds return "text" instead of "message.content"
    if content == "":
        content = choice.get("text") or ""

    reasoning_content = message.get("reasoning_content") or ""
    usage = response_json.get("usage") or {}
    return LLMResponse(
        content=str(content),
        reasoning_content=str(reasoning_content),
        finish_reason=choice.get("finish_reason"),
        usage=usage if isinstance(usage, dict) else {},
        raw=response_json,
    )


def _extract_text(response_json: dict[str, Any]) -> str:
    """Extract final assistant content and reject silent thinking-only output."""
    response = _extract_response(response_json)
    if not response.content.strip():
        raise ValueError(
            "LLM returned empty final content "
            f"(finish_reason={response.finish_reason!r}, "
            f"reasoning_chars={len(response.reasoning_content)})"
        )

    return response.content


def _post_with_retry(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    max_retries: int = 10,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """POST with fixed back-off on transient network errors.

    Retries on HTTP 429/502/503/504, timeouts, and low-level
    connection errors (ConnectionReset, ProxyError, etc.).
    """
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
            resp.raise_for_status()
            return resp.json()
        except requests.exceptions.HTTPError as exc:
            # Rate-limit or server overload → retry
            if exc.response is not None and exc.response.status_code in (429, 502, 503, 504):
                wait = 5.0
                logger.warning("HTTP %s on attempt %d/%d, retrying in %.0fs …",
                               exc.response.status_code, attempt, max_retries, wait)
                time.sleep(wait)
                continue
            raise
        except (
            requests.exceptions.ConnectionError,
            requests.exceptions.Timeout,
            requests.exceptions.ChunkedEncodingError,
        ) as exc:
            if attempt < max_retries:
                wait = 5.0
                logger.warning("%s on attempt %d/%d, retrying in %.0fs …",
                               type(exc).__name__, attempt, max_retries, wait)
                time.sleep(wait)
                continue
            raise
    raise RuntimeError(f"Failed after {max_retries} retries")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def get_response_vllm(
    prompt: str,
    base_url: str | None = None,
    model: str | None = None,
    *,
    temperature: float = 0.7,
    max_tokens: int = 2048,
    api_key: str | None = None,
    timeout: float = 120.0,
    max_retries: int = 3,
    return_details: bool = False,
    **extra_kwargs: Any,
) -> str | LLMResponse:
    """Send a chat-completion request to a vLLM OpenAI-compatible server.

    Parameters
    ----------
    prompt:
        The raw user prompt.
    base_url:
        Root URL of the vLLM server (e.g. ``http://localhost:8000/v1``).
        Falls back to ``CONFIG.vllm.base_url`` when *None*.
    model:
        Model name registered in vLLM.  Falls back to
        ``CONFIG.vllm.model`` when *None*; if still empty the server uses
        its default loaded model.
    temperature:
        Sampling temperature.
    max_tokens:
        Maximum number of tokens to generate.
    api_key:
        Optional API key.  Falls back to ``CONFIG.vllm.api_key`` when *None*.
    timeout:
        Request timeout in seconds.
    max_retries:
        Number of retries on transient errors.
    **extra_kwargs:
        Extra fields forwarded to the JSON payload (e.g. ``top_p=0.9``).

    Returns
    -------
    str
        The *full* generated text, verbatim.  Downstream code can parse it
        with its own prompt-specific extraction logic.
    """
    _base_url = (
        base_url
        if base_url is not None
        else (CONFIG.vllm.base_url if CONFIG is not None else "")
    )
    if not _base_url:
        _base_url = "http://localhost:8000/v1"

    _model = (
        model
        if model is not None
        else (CONFIG.vllm.model if CONFIG is not None else None)
    )
    _model = _model or None  # turn empty string → None

    _api_key = (
        api_key
        if api_key is not None
        else (CONFIG.vllm.api_key if CONFIG is not None else None)
    )
    _api_key = _api_key or None

    url = _base_url.rstrip("/") + "/chat/completions"
    headers: dict[str, str] = {"Content-Type": "application/json"}
    if _api_key is not None:
        headers["Authorization"] = f"Bearer {_api_key}"

    payload = _build_payload(
        prompt=prompt,
        model=_model,
        temperature=temperature,
        max_tokens=max_tokens,
        **extra_kwargs,
    )

    response_json = _post_with_retry(url, headers, payload, max_retries, timeout)
    if return_details:
        return _extract_response(response_json)
    return _extract_text(response_json)


def get_response_chatgpt(
    prompt: str,
    url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    *,
    temperature: float = 0.7,
    max_tokens: int = 2048,
    timeout: float = 120.0,
    max_retries: int = 3,
    return_details: bool = False,
    **extra_kwargs: Any,
) -> str | LLMResponse:
    """Send a chat-completion request to a ChatGPT-compatible proxy / relay.

    The remote endpoint is expected to expose the standard OpenAI
    ``/chat/completions`` format.

    Parameters
    ----------
    prompt:
        The raw user prompt.
    url:
        Full URL of the chat-completion endpoint
        (e.g. ``https://api.example.com/v1/chat/completions``).
        Falls back to ``CONFIG.api.url`` when *None*; if the effective model
        starts with ``deepseek``, falls back to ``CONFIG.deepseek.url``
        unless ``url`` was explicitly supplied.
    api_key:
        API key for the relay service.  Falls back to
        ``CONFIG.api.api_key`` when *None*; if the effective model
        starts with ``deepseek``, falls back to ``CONFIG.deepseek.api_key``
        unless ``api_key`` was explicitly supplied.
    model:
        Model identifier.  Falls back to ``CONFIG.api.model`` when *None*.
    temperature:
        Sampling temperature.
    max_tokens:
        Maximum number of tokens to generate.
    timeout:
        Request timeout in seconds.
    max_retries:
        Number of retries on transient errors.
    **extra_kwargs:
        Extra fields forwarded to the JSON payload (e.g. ``top_p=0.9``,
        ``frequency_penalty=0.5``).

    Returns
    -------
    str
        The *full* generated text, verbatim.
    """
    _url, _api_key, _model = _resolve_api_config(model, url, api_key)
    if not _url:
        raise ValueError(
            "API URL 未提供。请在调用时传入 ``url`` 参数，"
            "或在 ``src.config`` / 环境变量 ``LLM_API_URL`` / ``LLM_DEEPSEEK_URL`` 中配置。"
        )

    if not _api_key:
        raise ValueError(
            "API key 未提供。请在调用时传入 ``api_key`` 参数，"
            "或在 ``src.config`` / 环境变量 ``LLM_API_KEY`` / ``LLM_DEEPSEEK_API_KEY`` 中配置。"
        )

    headers: dict[str, str] = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {_api_key}",
    }

    payload = _build_payload(
        prompt=prompt,
        model=_model,
        temperature=temperature,
        max_tokens=max_tokens,
        **extra_kwargs,
    )

    endpoint = _url.rstrip("/") + "/chat/completions"
    response_json = _post_with_retry(endpoint, headers, payload, max_retries, timeout)
    if return_details:
        return _extract_response(response_json)
    return _extract_text(response_json)


def get_response(
    prompt: str,
    backend: str = "vllm",
    *,
    temperature: float = 0.7,
    max_tokens: int = 2048,
    return_details: bool = False,
    **kwargs: Any,
) -> str | LLMResponse:
    """Dispatch to the appropriate LLM backend based on ``backend``.

    Parameters
    ----------
    prompt:
        The raw user prompt.
    backend:
        Either ``"vllm"`` or ``"api"`` (case-insensitive).
    temperature:
        Sampling temperature.
    max_tokens:
        Maximum number of tokens to generate.
    **kwargs:
        Extra arguments forwarded to the underlying function
        (e.g. ``model=...``, ``api_key=...``, ``timeout=60``).

    Returns
    -------
    str
        The *full* generated text, verbatim.

    Examples
    --------
    >>> get_response("Hello", backend="vllm", temperature=0.0)
    >>> get_response("Hello", backend="api", model="gpt-4o-mini")
    """
    be = backend.lower().strip()
    if be == "vllm":
        return get_response_vllm(
            prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            return_details=return_details,
            **kwargs,
        )
    if be == "api":
        return get_response_chatgpt(
            prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            return_details=return_details,
            **kwargs,
        )
    raise ValueError(
        f"Unknown backend: {backend!r}. "
        f"Expected 'vllm' or 'api'."
    )
