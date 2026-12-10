"""Portable entry point for the copied V7 engine.

All relative paths are resolved from the standard bundle, never the original
repository. Additional arguments pass through to run_eoh_v7 unchanged.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


STANDARD_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STANDARD_ROOT))
os.chdir(STANDARD_ROOT)

from static.src.evolve_v7.run_eoh_v7 import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

