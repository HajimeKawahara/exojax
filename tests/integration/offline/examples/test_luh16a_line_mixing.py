"""Offline checks for the Luhman 16A comparison."""

from pathlib import Path

import numpy as np
import pytest
from scipy.stats import multivariate_normal


@pytest.fixture
def example(monkeypatch, isolated_test_environment):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4] / "examples"))
    import luh16a_line_mixing

    return luh16a_line_mixing


def test_chip_and_bandhead_masks(example):
    nu, flux, error = example.observations()
    assert nu.shape == flux.shape == error.shape == (965,)
    assert np.all(error > 0)
    assert np.sum((nu < 4357) | (nu > 4363)) == 711
    assert np.sum((nu >= 4358) & (nu <= 4362)) == 169


def test_gp_likelihood_and_conditional_prediction(example):
    # Nonzero cross-covariance tests the conditioning even for a narrow gap.
    r = np.array([0.013, -0.006, 0.002])
    wave = np.array([22936.0, 22936.1, 22936.2])
    err = np.array([0.005, 0.007, 0.006])
    noise = np.log10([0.0001, 0.2])
    cov = 0.0001 * np.exp(-0.5 * np.subtract.outer(wave, wave) ** 2 / 0.2**2)
    cov += np.diag(err**2)
    full = example.gp_deviance(r, wave, err, noise)
    train = example.gp_deviance(r[:2], wave[:2], err[:2], noise)
    weights = np.linalg.solve(cov[:2, :2], cov[:2, 2])
    mean = weights @ r[:2]
    variance = cov[2, 2] - weights @ cov[:2, 2]
    np.testing.assert_allclose(-0.5 * full, multivariate_normal.logpdf(r, cov=cov))
    np.testing.assert_allclose(
        -0.5 * (full - train), multivariate_normal.logpdf(r[2], mean, variance)
    )
