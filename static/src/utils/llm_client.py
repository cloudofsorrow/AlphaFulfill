"""Unified LLM client for vLLM and ChatGPT-compatible APIs.

Both backends share the same OpenAI chat-completion format under the hood;
only the endpoint and authentication differ.

When called without explicit endpoint / credential arguments the functions
fall back to the values defined in ``src.config``.
"""

from __future__ import annotations

import json
import logging
import time
import contextlib
import contextvars
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
from experiment_store import append_jsonl, text_hash
from dataclasses import dataclass
from typing import Any

import requests

try:
    from static.src.config import CONFIG
except ImportError:
    # Allow standalone usage (e.g. when the parent ``src`` package is not on
    # ``sys.path``) by silently skipping the config fallback.
    CONFIG = None  # type: ignore[misc]

logger = logging.getLogger(__name__)


class EmptyResponseError(ValueError):
    """The server completed a request without final assistant text."""


_TRACE = contextvars.ContextVar("llm_transport_trace", default=None)


@contextlib.contextmanager
def trace_transport(path: Path | None):
    token = _TRACE.set(path)
    try:
        yield
    finally:
        _TRACE.reset(token)


def _transport_event(kind, **record):
    path = _TRACE.get()
    if path is not None:
        append_jsonl(path, {"type": kind, **record})


def _recorded_post(url, **kwargs):
    parsed = urlsplit(url)
    endpoint = urlunsplit((parsed.scheme, parsed.netloc.rsplit("@", 1)[-1], parsed.path, "", ""))
    payload = kwargs.get("json") or {}
    _transport_event("http_started", endpoint=endpoint, model=payload.get("model"),
                     stream=bool(kwargs.get("stream")),
                     payload_sha256=text_hash(json.dumps(payload, sort_keys=True)))
    start = time.perf_counter()
    try:
        response = requests.post(url, **kwargs)
    except Exception as exc:
        _transport_event("http_failed", error_type=type(exc).__name__, elapsed_sec=time.perf_counter() - start)
        raise
    record = {"status_code": response.status_code, "elapsed_sec": time.perf_counter() - start}
    if not kwargs.get("stream") and response.status_code < 400:
        try:
            data = response.json()
            record["usage"] = data.get("usage", {})
            record["response_id"] = data.get("id")
        except (ValueError, AttributeError):
            pass
    _transport_event("http_received", **record)
    return response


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
    # GPT-5.5 and GPT-6 count reasoning tokens against max_completion_tokens
    # and reject sampling temperature while reasoning is enabled.
    is_gpt_reasoning = bool(model and model.lower().startswith(("gpt-5.5", "gpt-6")))
    payload: dict[str, Any] = {
        "messages": [{"role": "user", "content": prompt}],
        "max_completion_tokens" if is_gpt_reasoning else "max_tokens": max_tokens,
    }
    thinking = extra.get("thinking")
    thinking_enabled = isinstance(thinking, dict) and thinking.get("type") == "enabled"
    if not (_is_deepseek(model) and thinking_enabled) and not is_gpt_reasoning:
        payload["temperature"] = temperature
    if model is not None:
        payload["model"] = model
    payload.update(extra)
    return payload


def _extract_response(response_json: dict[str, Any]) -> LLMResponse:
    """Extract final content and preserve reasoning/termination diagnostics."""
    choices = response_json.get("choices", [])
    if not choices:
        raise EmptyResponseError("LLM returned empty final content (no choices)")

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
        raise EmptyResponseError(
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

    Retries on HTTP 408/429/502/503/504/524, timeouts, and low-level
    connection errors (ConnectionReset, ProxyError, etc.).
    """
    if max_retries < 1:
        raise ValueError("max_retries must be at least 1")
    # Gateway failures and rate limits may be transient. A request that timed
    # out might have been billed upstream; callers must retain attempt logs.
    retryable_statuses = {408, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524}
    for attempt in range(1, max_retries + 1):
        try:
            resp = _recorded_post(url, headers=headers, json=payload, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            _extract_text(data)  # Validate even when the caller requests details.
            return data
        except EmptyResponseError:
            _transport_event("empty_response", attempt=attempt,
                             max_attempts=max_retries, retry_wait_seconds=5 if attempt < max_retries else None)
            if attempt == max_retries:
                raise
            logger.warning("Empty response on attempt %d/%d; retrying in 5s", attempt, max_retries)
            time.sleep(5)
        except requests.exceptions.HTTPError as exc:
            if (
                attempt < max_retries
                and exc.response is not None
                and exc.response.status_code in retryable_statuses
            ):
                wait = _retry_wait(attempt, exc.response)
                exc.response.close()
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
                wait = _retry_wait(attempt)
                logger.warning("%s on attempt %d/%d, retrying in %.0fs …",
                               type(exc).__name__, attempt, max_retries, wait)
                time.sleep(wait)
                continue
            raise
    raise RuntimeError(f"Failed after {max_retries} retries")


def _retry_wait(attempt: int, response: requests.Response | None = None) -> float:
    """Bound retry delays, honoring numeric Retry-After for rate limits."""
    if response is not None:
        raw = response.headers.get("Retry-After", "")
        try:
            return min(30.0, max(0.0, float(raw)))
        except ValueError:
            pass
    return float(min(2 ** (attempt - 1), 16))


def _open_stream_with_retry(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout: tuple[float, float],
    max_retries: int,
) -> requests.Response:
    """Retry only before receiving stream data, never after partial output."""
    if max_retries < 1:
        raise ValueError("max_retries must be at least 1")
    retryable_statuses = {408, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524}
    for attempt in range(1, max_retries + 1):
        try:
            response = _recorded_post(
                url, headers=headers, json=payload, stream=True, timeout=timeout
            )
            try:
                response.raise_for_status()
            except requests.exceptions.HTTPError:
                if attempt < max_retries and response.status_code in retryable_statuses:
                    wait = _retry_wait(attempt, response)
                    response.close()
                    logger.warning("Stream HTTP %s on attempt %d/%d; retrying", response.status_code, attempt, max_retries)
                    time.sleep(wait)
                    continue
                response.close()
                raise
            return response
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as exc:
            if attempt >= max_retries:
                raise
            logger.warning("Stream %s on attempt %d/%d; retrying", type(exc).__name__, attempt, max_retries)
            time.sleep(_retry_wait(attempt))
    raise RuntimeError(f"Failed to open stream after {max_retries} attempts")


def _parse_sse_line(line: bytes) -> dict[str, Any] | None:
    """Parse one Server-Sent Events line into a JSON object."""
    text = line.decode("utf-8", errors="replace").strip()
    if not text or text.startswith(":"):
        return None
    if not text.startswith("data:"):
        return None
    payload = text[len("data:"):].strip()
    if payload == "[DONE]":
        return None
    try:
        return json.loads(payload)
    except json.JSONDecodeError:
        return None


def _post_stream_once(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout: float = 120.0,
    max_retries: int = 3,
) -> LLMResponse:
    """Send a streaming chat-completion request and aggregate the response.

    Streaming avoids gateway origin-timeouts for long-thinking models: the
    relay receives (and forwards) tokens as they are generated, so the
    connection stays alive.
    """
    # Separate connect and read timeouts; read timeout here is the maximum
    # idle time between two consecutive chunks.
    timeout_tuple = (30.0, timeout)
    headers = {**headers, "Accept": "text/event-stream"}
    payload["stream"] = True

    resp = _open_stream_with_retry(url, headers, payload, timeout_tuple, max_retries)

    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    finish_reason: str | None = None
    usage: dict[str, Any] = {}
    raw_chunks: list[dict[str, Any]] = []

    try:
        for line in resp.iter_lines():
            if line.lstrip().startswith(b"data:") and line.split(b":", 1)[1].strip() == b"[DONE]":
                break
            chunk = _parse_sse_line(line)
            if chunk is None:
                continue
            raw_chunks.append(chunk)
            if "usage" in chunk:
                usage = chunk["usage"] or {}
            choices = chunk.get("choices") or []
            if not choices:
                if "usage" in chunk:
                    usage = chunk["usage"]
                continue
            delta = choices[0].get("delta", {}) or {}
            finish_reason = choices[0].get("finish_reason") or finish_reason
            if "content" in delta and delta["content"]:
                content_parts.append(str(delta["content"]))
            if "reasoning_content" in delta and delta["reasoning_content"]:
                reasoning_parts.append(str(delta["reasoning_content"]))
    finally:
        resp.close()
        _transport_event("stream_closed", usage=usage, finish_reason=finish_reason,
                         content_chars=sum(map(len, content_parts)), reasoning_chars=sum(map(len, reasoning_parts)))

    content = "".join(content_parts)
    if not content.strip():
        raise EmptyResponseError(
            "LLM returned empty final content "
            f"(finish_reason={finish_reason!r}, "
            f"reasoning_chars={sum(len(p) for p in reasoning_parts)})"
        )

    # Reconstruct a raw response shape similar to the non-streaming endpoint.
    raw: dict[str, Any] = {
        "object": "chat.completion",
        "choices": [
            {
                "message": {
                    "content": content,
                    "reasoning_content": "".join(reasoning_parts),
                },
                "finish_reason": finish_reason,
            }
        ],
        "usage": usage,
    }
    if raw_chunks:
        raw["_stream_first_chunk"] = raw_chunks[0]

    return LLMResponse(
        content=content,
        reasoning_content="".join(reasoning_parts),
        finish_reason=finish_reason,
        usage=usage,
        raw=raw,
    )


def _post_stream(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout: float = 120.0,
    max_retries: int = 3,
) -> LLMResponse:
    """Retry a completed but empty stream; preserve transport retries too."""
    if max_retries < 1:
        raise ValueError("max_retries must be at least 1")
    for attempt in range(1, max_retries + 1):
        try:
            return _post_stream_once(
                url, headers, payload, timeout=timeout,
                max_retries=max_retries if attempt == 1 else 1,
            )
        except EmptyResponseError:
            _transport_event("empty_response", attempt=attempt,
                             max_attempts=max_retries, retry_wait_seconds=5 if attempt < max_retries else None)
            if attempt == max_retries:
                raise
            wait = 5
            logger.warning(
                "Empty stream on attempt %d/%d; retrying in %.0fs …",
                attempt, max_retries, wait,
            )
            time.sleep(wait)
    raise RuntimeError(f"Empty stream after {max_retries} attempts")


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

    base = _url.rstrip("/")
    endpoint = base if base.endswith("/chat/completions") else base + "/chat/completions"
    if payload.get("stream"):
        response = _post_stream(endpoint, headers, payload, timeout=timeout, max_retries=max_retries)
        if return_details:
            return response
        return response.content
    response_json = _post_with_retry(endpoint, headers, payload, max_retries, timeout)
    if return_details:
        return _extract_response(response_json)
    return _extract_text(response_json)


def get_response_chatgpt_stream(
    prompt: str,
    url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    *,
    temperature: float = 0.7,
    max_tokens: int = 2048,
    timeout: float = 120.0,
    return_details: bool = False,
    **extra_kwargs: Any,
) -> str | LLMResponse:
    """Convenience wrapper that forces ``stream=True`` for the API backend."""
    return get_response_chatgpt(
        prompt,
        url=url,
        api_key=api_key,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
        return_details=return_details,
        stream=True,
        **extra_kwargs,
    )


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
