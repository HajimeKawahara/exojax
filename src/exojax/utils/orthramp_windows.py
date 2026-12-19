"""Choose spectral windows from an OrthRAMP response at a reference model."""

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
    """Greedily select disjoint windows for one candidate without using residuals.

    Supply increasing wavelengths and one column of OrthRAMP's whitened
    ``normal_responses`` evaluated at a fixed reference. Optional ``nuisance``
    columns (one row per pixel) must be whitened in the same way. Their
    coefficients are free in each window. In particular, pass the continuum
    and wavelength derivatives divided by the pixel errors.

    Score each center by the squared response norm after removing the local
    nuisance span. Guards on both sides count toward coverage and separation,
    but contribute no score. Set ``max_gap`` to reject gaps in the sampling.
    All lengths use the wavelength units. This NumPy selection step runs
    outside JIT on variable-length windows.

    Return up to ``count`` centers and their positive scores in descending
    order, breaking ties by input order. Scores have inverse squared amplitude
    units. Compare windows for the same candidate and reference model.
    """
    wave, g, centers = map(np.asarray, (wavelength, normal_response, centers))
    if wave.ndim != 1 or wave.size < 2 or g.shape != wave.shape or centers.ndim != 1:
        raise ValueError(
            "Expected matching wavelength and response vectors and 1D centers."
        )
    arrays = [wave, g, centers]
    if nuisance is not None:
        nuisance = np.asarray(nuisance)
        if nuisance.ndim != 2 or nuisance.shape[0] != wave.size:
            raise ValueError("nuisance must have shape (nobs, nmodes).")
        arrays.append(nuisance)
    if any(np.iscomplexobj(x) or not np.isfinite(x).all() for x in arrays):
        raise ValueError("Window inputs must be real and finite.")
    wave, g, centers = (a.astype(float, copy=False) for a in (wave, g, centers))
    if np.any(np.diff(wave) <= 0):
        raise ValueError("wavelength must be strictly increasing.")
    if not isinstance(count, (int, np.integer)) or count < 1:
        raise ValueError("count must be a positive integer.")
    radius = half_width + guard
    if not np.isfinite(radius) or half_width <= 0 or guard < 0:
        raise ValueError("Use a positive half_width and a nonnegative guard.")
    if max_gap is not None and (not np.isfinite(max_gap) or max_gap <= 0):
        raise ValueError("max_gap must be positive and finite.")

    scores = np.zeros(centers.size)
    for i, c in enumerate(centers):
        if c - radius < wave[0] or c + radius > wave[-1]:
            continue
        if max_gap is not None:
            left = np.searchsorted(wave, c - radius, side="right") - 1
            right = np.searchsorted(wave, c + radius)
            if np.any(np.diff(wave[left : right + 1]) > max_gap):
                continue
        lo = np.searchsorted(wave, c - half_width)
        hi = np.searchsorted(wave, c + half_width, side="right")
        if lo == hi:
            continue
        response = g[lo:hi]
        if nuisance is not None:
            design = nuisance[lo:hi].astype(float, copy=False)
            tol = 10 * max(design.shape) * np.finfo(float).eps
            u, s, _ = np.linalg.svd(design, full_matrices=False)
            basis = u[:, s > tol * s.max(initial=0)]
            projected = response - basis @ (basis.T @ response)
            if np.linalg.norm(projected) <= tol * np.linalg.norm(response):
                continue
            response = projected
        scores[i] = response @ response

    chosen = []
    for i in np.argsort(-scores, kind="stable"):
        if scores[i] == 0 or len(chosen) == count:
            break
        if all(abs(centers[i] - centers[j]) > 2 * radius for j in chosen):
            chosen.append(i)
    return centers[chosen], scores[chosen]
