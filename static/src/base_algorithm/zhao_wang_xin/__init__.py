"""Zhao, Wang & Xin (2025) two-layer RDC--FDC myopic policy."""

from static.src.base_algorithm.zhao_wang_xin.policies import (
    make_zhao_myopic_pair_policy,
    make_zhao_myopic_policy,
)

__all__ = ["make_zhao_myopic_policy", "make_zhao_myopic_pair_policy"]
