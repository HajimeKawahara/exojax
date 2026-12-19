"""Check wavelength selection independently of the observed residual."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from exojax.utils.orthramp_windows import select_orthramp_windows


def test_ranking_projects_whitened_modes_even_when_dependent():
    # A large, locally constant response loses to a weaker resolved feature.
    w = np.arange(10)
    sigma = np.ones(10)
    sigma[[2, 7]] = 0.5
    g = np.array([0, 9, 9, 9, 0, 0, 1, -2, 1, 0]) / sigma
    args = dict(wavelength=w, normal_response=g, centers=[2, 7], half_width=1)
    assert_array_equal(select_orthramp_windows(**args)[0], [2])
    modes = np.ones((10, 2)) / sigma[:, None]
    centers, scores = select_orthramp_windows(**args, nuisance=modes, count=2)
    assert_array_equal(centers, [7])
    # Projecting [1, -4, 1] off [1, 2, 1] leaves [2, -2, 2].
    assert_allclose(scores, [12])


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
