"""Compatibility interface for standalone OrthRAMP window selection."""

from __future__ import annotations

import numpy as np

__all__ = ["select_orthramp_windows"]


def select_orthramp_windows(
    wavelength,
    normal_response,
    centers,
    *,
    half_width: float,
    count: int = 1,
    nuisance=None,
    guard: float = 0.0,
    max_gap: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Select disjoint spectral windows with ``orthramp.select_orthramp_windows``."""
    from .information import _require_orthramp

    return _require_orthramp().select_orthramp_windows(
        wavelength,
        normal_response,
        centers,
        half_width=half_width,
        count=count,
        nuisance=nuisance,
        guard=guard,
        max_gap=max_gap,
    )
