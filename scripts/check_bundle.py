"""Small offline migration check: local imports, one scenario, and API framing.

No network call or experiment run is made by this script.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import requests


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dynamic.src.scenarios.dynamic_instance import DynamicInstance  # noqa: E402
from static.src.evolve_v7 import run_eoh_v7  # noqa: E402
from static.src.scenarios.jasin_sinha import Instance  # noqa: E402
from static.src.utils.llm_client import (  # noqa: E402
    _build_payload,
    _post_stream,
    _post_with_retry,
)


def _response(status: int, body: dict) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response._content = json.dumps(body).encode("utf-8")
    response.headers["Retry-After"] = "0"
    response.raw = Mock()
    response.url = "https://example.invalid/chat/completions"
    return response


class _StreamResponse:
    status_code = 200
    headers: dict[str, str] = {}

    def __init__(self) -> None:
        self.closed = False

    def raise_for_status(self) -> None:
        pass

    def iter_lines(self):
        yield b'data: {"choices":[{"delta":{"content":"OK"},"finish_reason":"stop"}]}'
        yield b"data: [DONE]"

    def close(self) -> None:
        self.closed = True


def main() -> int:
    assert Path(run_eoh_v7.__file__).resolve().is_relative_to(ROOT)
    assert DynamicInstance.__module__.startswith("dynamic.src.")
    instance = Instance.load(ROOT / "static/data/instances/basic_20/basic_001")
    assert instance is not None

    gpt_payload = _build_payload(
        "return OK", "gpt-6.1-sol", 0.9, 128, reasoning_effort="high"
    )
    assert "temperature" not in gpt_payload
    assert gpt_payload["max_completion_tokens"] == 128
    assert gpt_payload["reasoning_effort"] == "high"
    gpt55_payload = _build_payload(
        "return OK", "gpt-5.5", 0.9, 40000, reasoning_effort="low"
    )
    assert "temperature" not in gpt55_payload
    assert "max_tokens" not in gpt55_payload
    assert gpt55_payload["max_completion_tokens"] == 40000
    assert gpt55_payload["reasoning_effort"] == "low"
    deepseek_payload = _build_payload(
        "return OK", "deepseek-v4-pro", 0.9, 128,
        thinking={"type": "enabled"}, reasoning_effort="high"
    )
    assert "temperature" not in deepseek_payload
    assert deepseek_payload["max_tokens"] == 128

    retry = _response(429, {"error": "rate limited"})
    ok = _response(200, {"choices": [{"message": {"content": "OK"}}]})
    with patch("requests.post", side_effect=[retry, ok]) as post, patch("time.sleep"):
        body = _post_with_retry("https://example.invalid/chat/completions", {}, {}, max_retries=2)
    assert post.call_count == 2 and body == ok.json()

    stream = _StreamResponse()
    with patch("requests.post", return_value=stream):
        answer = _post_stream("https://example.invalid/chat/completions", {}, {}, max_retries=1)
    assert answer.content == "OK" and stream.closed

    empty = _StreamResponse()
    empty.iter_lines = lambda: iter([b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}', b'data: [DONE]'])
    recovered = _StreamResponse()
    with patch("requests.post", side_effect=[empty, recovered]) as post, patch("time.sleep"):
        answer = _post_stream("https://example.invalid/chat/completions", {}, {}, max_retries=2)
    assert answer.content == "OK" and post.call_count == 2 and empty.closed

    print("bundle check passed: copied imports, scenario load, API payload/retry/stream")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
