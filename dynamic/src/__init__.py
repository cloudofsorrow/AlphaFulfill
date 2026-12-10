"""Dynamic-track package.

Ensures the repository root is importable so that the static track's
single-source modules (``static.src.*``) can be reused directly instead of
maintaining duplicated copies inside ``dynamic/``.
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
