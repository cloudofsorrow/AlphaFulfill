"""Test the standard bundle's configured API through SDK and V7 wrapper.

The selected route and credential source are shown before calling. A hidden
prompt permits an override; credentials are never printed or saved here.
"""

from __future__ import annotations

import argparse
import getpass
import os
import sys
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit


STANDARD_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STANDARD_ROOT))

PROMPT = "Reply with exactly: Hello world"


def _input_or_default(label: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    value = input(f"{label}{suffix}: ").strip()
    return value or default


def _base_url(value: str) -> str:
    parts = urlsplit(value.strip().rstrip("/"))
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        raise ValueError("URL 必须是 http(s) 地址，例如 https://host/v1")
    if parts.username or parts.password or parts.query or parts.fragment:
        raise ValueError("URL 不能包含用户名、密码、查询参数或片段；请单独输入 key")
    if parts.scheme == "http" and (parts.hostname or "").lower() not in {
        "localhost", "127.0.0.1", "::1"
    }:
        raise ValueError("非本机 API 必须使用 HTTPS，以免泄露 key")
    path = parts.path
    if path.endswith("/chat/completions"):
        path = path[: -len("/chat/completions")]
    if path.endswith("/responses"):
        raise ValueError("请输入兼容 chat/completions 的 base URL，不是 /responses 地址")
    return urlunsplit((parts.scheme, parts.netloc, path.rstrip("/"), "", ""))


def _error_summary(exc: Exception) -> str:
    # Do not print exception text: some gateways echo request headers or URLs.
    response = getattr(exc, "response", None)
    status = getattr(exc, "status_code", None) or getattr(response, "status_code", None)
    return f"{type(exc).__name__}" + (f" (HTTP {status})" if status else "")


def _preview(content: str) -> str:
    return repr(content.strip()[:160])


def main() -> int:
    parser = argparse.ArgumentParser(
        description="同一组 URL/model/key：先测 OpenAI SDK，再测 standard 的鲁棒封装。"
    )
    parser.add_argument("--url", help="OpenAI-compatible base URL；也接受完整 /chat/completions URL")
    parser.add_argument("--model", help="服务商提供的实际模型 ID")
    parser.add_argument(
        "--use-config", action="store_true",
        help="不交互，直接使用 standard/static/src/config.py 或 LLM_* 环境变量中的 URL/key",
    )
    args = parser.parse_args()

    try:
        from static.src.config import CONFIG

        model = args.model or (
            CONFIG.api.model if args.use_config else _input_or_default("模型名", CONFIG.api.model)
        )
        if not model:
            raise ValueError("模型名不能为空；请传入 --model 或填写 standard/static/src/config.py 的 api.model")
        deepseek = model.lower().startswith("deepseek")
        route_name = "deepseek" if deepseek else "api"
        route = CONFIG.deepseek if deepseek else CONFIG.api
        url_var = "LLM_DEEPSEEK_URL" if deepseek else "LLM_API_URL"
        key_var = "LLM_DEEPSEEK_API_KEY" if deepseek else "LLM_API_KEY"
        url = args.url or (route.url if args.use_config else _input_or_default("API URL", route.url))
        base_url = _base_url(url)
        saved_key = route.api_key
        key_source = key_var if os.getenv(key_var) else f"standard/static/src/config.py::{route_name}.api_key"
        print(f"配置路线：{route_name}；模型：{model}；key 来源：{key_source}")
        key_hint = f"（隐藏输入；直接回车复用 {key_source}）" if saved_key else "（隐藏输入）"
        key = saved_key if args.use_config else (getpass.getpass(f"API key{key_hint}: ") or saved_key)
        if not key.strip():
            raise ValueError("API key 不能为空")
    except (EOFError, KeyboardInterrupt):
        print("\n已取消；没有发出请求。", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"配置错误：{exc}；没有发出请求。", file=sys.stderr)
        return 2

    try:
        from openai import OpenAI
    except ImportError:
        print("缺少 openai SDK。请先运行：pip install -r requirements-api.txt", file=sys.stderr)
        return 2

    print("将依次发出两次简短请求；每条路径遇到瞬时故障时最多尝试 3 次。")
    sdk_ok = False
    try:
        client = OpenAI(api_key=key, base_url=base_url, timeout=90.0, max_retries=2)
        response = client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": PROMPT}]
        )
        content = response.choices[0].message.content or ""
        sdk_ok = bool(content.strip())
        print(f"[1/2] SDK 直调：{'成功' if sdk_ok else '连接成功，但回答为空'} {_preview(content)}")
    except Exception as exc:
        print(f"[1/2] SDK 直调失败：{_error_summary(exc)}", file=sys.stderr)

    wrapped_ok = False
    try:
        from static.src.utils.llm_client import get_response_chatgpt

        result = get_response_chatgpt(
            PROMPT,
            url=base_url,
            api_key=key,
            model=model,
            max_tokens=256,
            timeout=90.0,
            max_retries=3,
            return_details=True,
        )
        wrapped_ok = bool(result.content.strip())
        print(
            f"[2/2] 项目封装：{'成功' if wrapped_ok else '连接成功，但回答为空'} "
            f"{_preview(result.content)}"
        )
    except Exception as exc:
        print(f"[2/2] 项目封装失败：{_error_summary(exc)}", file=sys.stderr)

    if sdk_ok and wrapped_ok:
        print("两条调用路径均可用。此脚本不保存新输入；运行实验时请明确指定 --model。")
        return 0
    print("至少一条路径未通过。请检查 URL、模型名、key 和服务商的 chat/completions 兼容性。")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
