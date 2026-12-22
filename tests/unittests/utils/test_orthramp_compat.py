"""Check the ExoJAX entry points with and without the standalone package."""

import sys
from types import ModuleType

import jax
import numpy as np
import pytest
from numpy.testing import assert_allclose

from exojax.utils.information import (
    linear_gaussian_diagnostics,
    normal_space_diagnostics,
    orthramp,
    orthramp_compare,
    orthramp_gaussian,
)
from exojax.utils.orthramp_windows import select_orthramp_windows


@pytest.mark.parametrize(
    "module", [None, ModuleType("orthramp")], ids=["missing", "namespace"]
)
def test_only_orthramp_calls_require_the_optional_package(monkeypatch, module):
    monkeypatch.setitem(sys.modules, "orthramp", module)
    forecast = linear_gaussian_diagnostics([[1.0]], [1.0], [1.0])
    assert_allclose(forecast["posterior_cov"], [[0.5]])
    assert normal_space_diagnostics is orthramp
    with pytest.raises(
        ModuleNotFoundError, match="pip install .*HajimeKawahara/orthramp"
    ):
        orthramp([1], [[1]], [[1]], [1])
    with pytest.raises(
        ModuleNotFoundError, match="pip install .*HajimeKawahara/orthramp"
    ):
        select_orthramp_windows([1, 2], [1, 2], [1], half_width=1)


def test_legacy_scores_and_window_selection():
    pytest.importorskip("orthramp")
    args = ([1.0, -1, 0], np.ones((3, 1)), [[1, -1], [-1, 1], [0, 0]], np.ones(3))
    stats = jax.jit(orthramp)(*args, nonnegative=True)
    assert_allclose(stats["delta_chi2"], [2, 0])
    cases = orthramp_compare(
        *args,
        parameter_names=["offset"],
        scenarios={"free": ["offset"]},
        nonnegative=True,
    )
    assert_allclose(cases["free"]["delta_chi2"], [2, 0])
    prior = orthramp_gaussian(
        *args, gaussian_modes=[[1], [-1], [0]], mode_mean=[0.25], nonnegative=True
    )
    assert_allclose(prior["delta_objective"], [0.375, 0])
    centers, scores = select_orthramp_windows(
        np.arange(5),
        [0, 1, -1, 0, 0],
        [1, 2, 3],
        half_width=1,
        guard=1,
        nuisance=np.ones((5, 1)),
        max_gap=1,
        count=2,
    )
    assert_allclose(centers, [2])
    assert_allclose(scores, [2])
