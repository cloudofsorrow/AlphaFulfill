"""LLM configuration for the dynamic package.

The static evolution code already owns the project-level LLM configuration.
Dynamic deployment reuses that configuration so API/vLLM credentials and model
defaults stay in one place. Environment variables consumed by
``static.src.config`` keep their existing priority.
"""

from __future__ import annotations

import sys
from pathlib import Path


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from static.src.config import (  # noqa: E402,F401
    APIConfig,
    CONFIG,
    DeepSeekConfig,
    LLMConfig,
    VLLMConfig,
)

