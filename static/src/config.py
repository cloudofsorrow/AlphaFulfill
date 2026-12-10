"""LLM configuration loaded from ``LLM_*`` environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass
class VLLMConfig:
    """vLLM service configuration."""

    base_url: str = ""
    model: str = ""
    api_key: str = ""


@dataclass
class APIConfig:
    """OpenAI-compatible chat-completions endpoint configuration."""

    url: str = ""
    api_key: str = ""
    model: str = ""


@dataclass
class DeepSeekConfig:
    """DeepSeek endpoint configuration."""

    url: str = "https://api.deepseek.com"
    api_key: str = ""
    model: str = "deepseek-v4-pro"


@dataclass
class LLMConfig:
    """Combined LLM configuration."""

    vllm: VLLMConfig = field(default_factory=VLLMConfig)
    api: APIConfig = field(default_factory=APIConfig)
    deepseek: DeepSeekConfig = field(default_factory=DeepSeekConfig)


VLLM_BASE_URL = os.getenv("LLM_VLLM_BASE_URL", "")
VLLM_MODEL = os.getenv("LLM_VLLM_MODEL", "")
VLLM_API_KEY = os.getenv("LLM_VLLM_API_KEY", "")

API_URL = os.getenv("LLM_API_URL", "")
API_API_KEY = os.getenv("LLM_API_KEY", "")
API_MODEL = os.getenv("LLM_API_MODEL", "")

DEEPSEEK_URL = os.getenv("LLM_DEEPSEEK_URL", "https://api.deepseek.com")
DEEPSEEK_API_KEY = os.getenv("LLM_DEEPSEEK_API_KEY", "")
DEEPSEEK_MODEL = os.getenv("LLM_DEEPSEEK_MODEL", "deepseek-v4-pro")

CONFIG = LLMConfig(
    vllm=VLLMConfig(
        base_url=VLLM_BASE_URL,
        model=VLLM_MODEL,
        api_key=VLLM_API_KEY,
    ),
    api=APIConfig(
        url=API_URL,
        api_key=API_API_KEY,
        model=API_MODEL,
    ),
    deepseek=DeepSeekConfig(
        url=DEEPSEEK_URL,
        api_key=DEEPSEEK_API_KEY,
        model=DEEPSEEK_MODEL,
    ),
)


def _validate_config(cfg: LLMConfig) -> None:
    """Reject a completely unconfigured installation during import."""
    all_empty = (
        not cfg.vllm.base_url
        and not cfg.vllm.model
        and not cfg.vllm.api_key
        and not cfg.api.url
        and not cfg.api.api_key
        and not cfg.deepseek.url
        and not cfg.deepseek.api_key
    )
    if all_empty:
        raise ValueError(
            "LLM configuration is missing. Set the LLM_* environment variables "
            "documented in README.md before making model calls."
        )


_validate_config(CONFIG)
