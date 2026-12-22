"""Test the Luhman 16B search with a synthetic line pair and no opacity data."""

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest


def test_search_predicts_the_withheld_line(monkeypatch, isolated_test_environment):
    pytest.importorskip("orthramp")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4] / "examples"))
    from luh16_orthramp import search

    def model(params):
        level, pair, single = params
        return (
            level
            - pair * jnp.array([0, 1, 0, 0, 2])
            - single * jnp.array([0, 0, 1, 0, 0])
        )

    flux = np.array([1.0, 0.8, 1.0, 1.0, 0.6])
    train = np.array([True, True, True, True, False])
    result = search(model, [0.9], flux, np.full(5, 0.1), train)
    np.testing.assert_allclose(result["amplitude"], [0.2, 0.0], atol=1e-10)
    np.testing.assert_allclose(result["delta_chi2"], [3.0, 0.0], atol=1e-10)
    np.testing.assert_allclose(result["predictions"][0], flux, atol=1e-10)
