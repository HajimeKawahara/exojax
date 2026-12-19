"""Check wavelength selection independently of the observed residual."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from exojax.utils.information import orthramp
from exojax.utils.orthramp_windows import select_orthramp_windows


def test_ranking_removes_local_modes_even_when_dependent():
    # A large, locally constant response loses to a weaker resolved feature.
    w = np.arange(10)
    g = np.array([0, 9, 9, 9, 0, 0, 1, -2, 1, 0])
    args = dict(wavelength=w, normal_response=g, centers=[2, 7], half_width=1)
    assert_array_equal(select_orthramp_windows(**args)[0], [2])
    centers, scores = select_orthramp_windows(
        **args, nuisance=np.ones((10, 2)), count=2
    )
    assert_array_equal(centers, [7])
    assert_allclose(scores, [6])


def test_scores_match_whitened_local_least_squares():
    w = np.arange(11)
    sigma = 1.0 + w / 10
    jac = np.column_stack([np.ones_like(w), w])
    response = np.cos(w)[:, None]
    modes = jac / sigma[:, None]
    expected = []
    for residual in (w, -(w**2)):
        g = orthramp(residual, jac, response, sigma)["normal_responses"][:, 0]
        centers, scores = select_orthramp_windows(
            w, g, [2, 8], half_width=2, count=2, nuisance=modes
        )
        for center, score in zip(centers, scores, strict=True):
            use = abs(w - center) <= 2
            design = modes[use]
            fit = design @ np.linalg.lstsq(design, g[use], rcond=None)[0]
            assert_allclose(score, np.sum((g[use] - fit) ** 2))
        expected.append((centers, scores))
    assert_allclose(expected[0], expected[1])


def test_guards_exclude_gaps_edges_and_neighbors_without_adding_power():
    w = np.r_[0:10, 13:24]
    g = np.ones_like(w)
    g[np.isin(w, [0, 1, 9, 14, 23])] = 100
    centers, scores = select_orthramp_windows(
        w, g, [1, 3, 5, 8, 14, 17, 22], half_width=1, count=4, guard=1, max_gap=1
    )
    # Center 8 has a gap in its guard. Tied overlapping windows keep input order.
    assert_array_equal(centers, [3, 17])
    assert_allclose(scores, [3, 3])


@pytest.mark.parametrize(
    "change",
    [
        {"wavelength": [0, 2, 1]},
        {"normal_response": [0, np.nan, 1]},
        {"nuisance": np.ones((2, 1))},
        {"half_width": 0},
        {"guard": -1},
        {"count": 0},
        {"max_gap": -1},
    ],
)
def test_invalid_window_inputs(change):
    args = dict(
        wavelength=[0, 1, 2], normal_response=[1, 2, 3], centers=[1], half_width=1
    )
    with pytest.raises(ValueError):
        select_orthramp_windows(**(args | change))
