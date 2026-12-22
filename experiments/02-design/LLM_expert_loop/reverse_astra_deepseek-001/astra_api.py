"""OpenAI Responses transport used by the experiment and its API smoke test."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

import httpx
from openai import OpenAI

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parents[3]))
from static.src.utils.llm_client import LLMResponse, _transport_event

TEMPLATE = BASE.parent / "reverse_astra_deepseek"
API_FILE = TEMPLATE / "astra_api.local.json"
READ_TIMEOUT = 2400
EFFORT = "high"


class AstraUnavailable(RuntimeError):
    pass


@dataclass(frozen=True, repr=False)
class Settings:
    base_url: str
    model: str
    keys: tuple[str, ...]


def read_settings(path=API_FILE, *, require_keys=True):
    try:
        raw = json.loads(path.read_text())
    except (OSError, ValueError):
        raise ValueError(f"cannot read API settings at {path}") from None
    if not isinstance(raw, dict):
        raise ValueError("API settings must be a JSON object")
    url, model, keys = (raw.get(name) for name in ("base_url", "model", "api_keys"))
    if not isinstance(url, str) or not isinstance(model, str) or not model.strip():
        raise ValueError("base_url and model must be strings")
    parts = urlsplit(url)
    if (parts.scheme, parts.netloc, parts.path.rstrip("/")) != ("https", "api.openai.com", "/v1") or parts.query or parts.fragment:
        raise ValueError("base_url must be https://api.openai.com/v1 for the official API")
    if not isinstance(keys, list) or not keys or not all(isinstance(key, str) for key in keys):
        raise ValueError("api_keys must be a nonempty list of strings")
    if require_keys and not all(key.strip() for key in keys):
        raise ValueError(f"fill each API key slot in {path}")
    return Settings(url.rstrip("/"), model.strip(), tuple(key.strip() for key in keys))


class AstraClient:
    def __init__(self, settings, *, timeout=READ_TIMEOUT, effort=EFFORT, factory=OpenAI):
        self.settings = settings
        self.effort = effort
        self._clients = [
            factory(base_url=settings.base_url, api_key=key, max_retries=0,
                    timeout=httpx.Timeout(timeout, connect=30.0))
            for key in settings.keys
        ]
        self._lock = Lock()
        self._preferred = 0
        self.failure = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for client in self._clients:
            client.close()

    def generate(self, prompt, *, model, **kwargs):
        if model != self.settings.model:
            raise ValueError("generator differs from frozen Astra model")
        with self._lock:
            if self.failure:
                raise AstraUnavailable(self.failure)
            preferred = self._preferred
        endpoint = self.settings.base_url + "/responses"
        failures = []
        for offset in range(len(self._clients)):
            index = (preferred + offset) % len(self._clients)
            _transport_event("http_started", endpoint=endpoint, model=model, stream=True, key_slot=index + 1)
            try:
                response = self._generate(self._clients[index], model, prompt)
            except Exception as exc:
                status = getattr(exc, "status_code", None)
                code = getattr(exc, "code", None)
                detail = type(exc).__name__
                if isinstance(status, int):
                    detail += f" HTTP {status}"
                if code in {"insufficient_quota", "rate_limit_exceeded", "model_not_found", "invalid_api_key", "credit_balance_exhausted"}:
                    detail += f" {code}"
                permanent = (
                    code in {"credit_balance_exhausted", "insufficient_quota", "rate_limit_exceeded",
                             "model_not_found", "invalid_api_key"}
                    or (isinstance(status, int) and status in {401, 402, 403, 429})
                )
                failures.append((f"slot {index + 1}: {detail}", permanent))
                _transport_event("http_failed", endpoint=endpoint, model=model,
                                 key_slot=index + 1, status_code=status, error=detail)
            else:
                _transport_event("stream_finished", endpoint=endpoint, model=model,
                                 key_slot=index + 1, finish_reason=response.finish_reason)
                with self._lock:
                    self._preferred = index
                return response
        message = "ASTRA_ALL_KEYS_FAILED (" + "; ".join(label for label, _ in failures) + ")"
        # A transient error (network reset, proxy drop) on some slot while the
        # rest are out of quota must remain retryable: only make the client
        # permanently unavailable when EVERY slot failed with a permanent error.
        if failures and all(permanent for _, permanent in failures):
            with self._lock:
                self.failure = message
        raise AstraUnavailable(message)

    def _generate(self, client, model, prompt):
        with client.responses.create(model=model, input=prompt, stream=True, store=False,
                                     reasoning={"effort": self.effort}) as stream:
            for event in stream:
                if event.type == "response.completed":
                    response = event.response
                    if not response.output_text.strip():
                        raise ValueError("empty final text")
                    usage = response.usage.model_dump(mode="json") if response.usage else {}
                    if usage:
                        usage.update(prompt_tokens=usage["input_tokens"], completion_tokens=usage["output_tokens"])
                    return LLMResponse(response.output_text, "", "stop", usage, {
                        "id": response.id, "model": response.model, "status": response.status, "usage": usage,
                    })
                if event.type in {"response.failed", "response.incomplete", "error"}:
                    raise ValueError(event.type)
        raise ValueError("Astra stream ended before completion")
