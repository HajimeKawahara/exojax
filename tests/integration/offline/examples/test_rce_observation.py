"""Check flux units, stellar weighting and derivatives on synthetic pixels."""

import importlib
from pathlib import Path

from astropy import units as u
import jax
import jax.numpy as jnp
import numpy as np
import pytest


@pytest.fixture
def observation_module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4] / "examples"))
    return importlib.import_module("_rce_observation")


@pytest.fixture
def weights():
    return np.array([[1., 1., 0., 0., 0.], [0., 0., 1., 0., 1.]])


def test_ratio_preserves_constant_and_uses_stellar_flux_weights(observation_module, weights):
    star = np.arange(1., 6.)
    ratio = observation_module.pixel_flux_ratio
    np.testing.assert_allclose(ratio(weights, 0.2 * star, star, 0.01), 0.002)
    planet = np.arange(5., 0., -1.)
    expected = 0.01 * np.array([(5 + 4) / (1 + 2), (3 + 1) / (3 + 5)])
    result = ratio(weights, planet, star, 0.01)
    np.testing.assert_allclose(result, expected, rtol=1e-14)
    mean_ratios = 0.01 * (weights @ (planet / star)) / weights.sum(axis=1)
    assert not np.allclose(result, mean_ratios)
    # A common Fnu unit scale (e.g. Jy to MJy) cancels before ppm display conversion.
    np.testing.assert_allclose(ratio(weights, planet * 1e-6, star * 1e-6, 0.01), result)
    np.testing.assert_allclose(result * 1e6, expected * 1e6)


@pytest.mark.parametrize("length_unit", ["um", "nm", "angstrom", "cm", "m"])
def test_flambda_conversion_matches_independent_spectral_density_equivalency(observation_module, length_unit):
    wave = np.array([0.9, 1.5, 2.8])
    flux = np.array([1., 2., 4.])
    expected = (flux * u.erg / u.s / u.cm**2 / u.Unit(length_unit)).to_value(
        u.erg / u.s / u.cm**2 / u.Hz, equivalencies=u.spectral_density(wave * u.um))
    converted = observation_module.flambda_to_fnu(wave, flux, per_wavelength=length_unit)
    np.testing.assert_allclose(converted, expected, rtol=1e-14)


def test_flambda_conversion_precedes_binning_and_supports_jit_grad(observation_module, weights):
    wave = np.array([1., 1.5, 2., 2.5, 3.])
    planet = jnp.arange(5., 0., -1.)
    star = jnp.arange(1., 6.)
    convert = observation_module.flambda_to_fnu
    ratio = observation_module.pixel_flux_ratio

    def model(scale):
        return ratio(weights, convert(wave, scale * planet), convert(wave, star), 0.01)

    expected = 0.01 * (weights @ (np.asarray(planet) * wave**2)) / (
        weights @ (np.asarray(star) * wave**2))
    np.testing.assert_allclose(jax.jit(model)(1.), expected, rtol=1e-14)
    assert not np.allclose(expected, ratio(weights, planet, star, 0.01))
    value, tangent = jax.jit(lambda x: jax.jvp(model, (x,), (1.,)))(2.)
    np.testing.assert_allclose(value, 2 * expected, rtol=1e-14)
    np.testing.assert_allclose(tangent, expected, rtol=1e-14)
    derivative = jax.jit(jax.grad(lambda x: jnp.sum(model(x))))(2.)
    np.testing.assert_allclose(derivative, expected.sum(), rtol=1e-14)


def test_operator_rejects_ambiguous_shapes_and_units(observation_module):
    with pytest.raises(ValueError, match="pixel spectra"):
        observation_module.pixel_flux_ratio(np.ones((2, 3)), np.ones(2), np.ones(2), 0.01)
    with pytest.raises(ValueError, match="unsupported"):
        observation_module.flambda_to_fnu(np.ones(3), np.ones(3), per_wavelength="Hz")
