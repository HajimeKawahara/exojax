"""Value and derivative checks for variable-width Gaussian sampling."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exojax.postproc.response import ipgauss_variable_sampling
from exojax.utils.constants import c


def _dense_response(nusd, nus, spectrum, beta, rv):
    velocity = c * jnp.log(nusd[:, None] / nus[None, :]) + rv
    kernel = jnp.exp(-0.5 * (velocity / beta[:, None]) ** 2)
    return (kernel / kernel.sum(axis=1, keepdims=True)) @ spectrum


def _weighted_response(response, *args):
    values = response(*args)
    return jnp.linspace(0.5, 1.5, values.size, dtype=values.dtype) @ values


@pytest.mark.parametrize("dtype, amplitude", [(np.float32, 1e38), (np.float64, 1e308)])
@pytest.mark.parametrize("sign", [-1, 1])
def test_variable_gaussian_normalizes_before_accumulating_large_spectra(
    dtype, amplitude, sign,
):
    nus = jnp.linspace(4000., 4010., 128, dtype=dtype)
    actual = ipgauss_variable_sampling(
        jnp.array([4002., 4005., 4008.], dtype=dtype),
        nus,
        jnp.full(nus.shape, sign * amplitude, dtype=dtype),
        jnp.full(3, 20., dtype=dtype),
        jnp.asarray(0., dtype=dtype),
    )
    assert np.all(np.isfinite(actual))
    np.testing.assert_allclose(actual, sign * amplitude, rtol=1e-6)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("rv", [-5.0, 5.0])
def test_variable_gaussian_values_and_gradients(dtype, rv):
    rng = np.random.default_rng(0)
    args = tuple(jnp.asarray(value, dtype=dtype) for value in (
        np.geomspace(4000.0, 4010.0, 51),
        np.geomspace(4000.0, 4010.0, 1000),
        rng.uniform(0.5, 1.0, 1000),
        np.linspace(2.0, 3.0, 51),
        rv,
    ))
    # Compare the same represented inputs in double precision, including the
    # observation-grid edges where the discrete normalization matters.
    reference_args = tuple(value.astype(jnp.float64) for value in args)
    expected = _dense_response(*reference_args)
    actual = ipgauss_variable_sampling(*args)
    tolerance = 2.0e-6 if dtype == np.float32 else 2.0e-11
    assert actual.dtype == dtype
    np.testing.assert_allclose(actual, expected, rtol=tolerance, atol=tolerance)

    argnums = (2, 3, 4)  # Spectrum, Gaussian widths, and radial velocity.
    expected_grad = jax.grad(
        lambda *values: _weighted_response(_dense_response, *values),
        argnums=argnums,
    )(*reference_args)
    actual_grad = jax.jit(jax.grad(
        lambda *values: _weighted_response(ipgauss_variable_sampling, *values),
        argnums=argnums,
    ))(*args)
    for actual_component, expected_component in zip(actual_grad, expected_grad):
        np.testing.assert_allclose(
            actual_component, expected_component,
            rtol=10.0 * tolerance, atol=10.0 * tolerance,
        )


@pytest.mark.parametrize("promoted_argument", [0, 1, 3])
def test_variable_gaussian_mixed_precision_coordinates(promoted_argument):
    rng = np.random.default_rng(0)
    args = [jnp.asarray(value, dtype=jnp.float32) for value in (
        np.geomspace(4003.0, 4007.0, 51),
        np.geomspace(4000.0, 4010.0, 1000),
        rng.uniform(0.5, 1.0, 1000),
        np.linspace(2.0, 3.0, 51),
        5.0,
    )]
    args[promoted_argument] = args[promoted_argument].astype(jnp.float64)
    expected = _dense_response(*(value.astype(jnp.float64) for value in args))
    actual = ipgauss_variable_sampling(*args)
    assert actual.dtype == jnp.float64
    np.testing.assert_allclose(actual, expected, rtol=2.0e-11, atol=2.0e-11)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_variable_gaussian_wide_grid_has_finite_coordinate_gradients(dtype):
    args = tuple(jnp.asarray(value, dtype=dtype) for value in (
        [1.0e-10, 1.0, 1.0e10],
        np.geomspace(1.0e-10, 1.0e10, 5),
        np.arange(1.0, 6.0),
        np.array([10.0, 20.0, 30.0]) * c,
        0.0,
    ))
    reference_args = tuple(value.astype(jnp.float64) for value in args)
    np.testing.assert_allclose(
        ipgauss_variable_sampling(*args), _dense_response(*reference_args),
        rtol=2.0e-6,
    )
    expected_grad = jax.grad(
        lambda *values: _weighted_response(_dense_response, *values),
        argnums=(0, 1),
    )(*reference_args)
    actual_grad = jax.grad(
        lambda *values: _weighted_response(ipgauss_variable_sampling, *values),
        argnums=(0, 1),
    )(*args)
    for actual_component, expected_component in zip(actual_grad, expected_grad):
        assert np.all(np.isfinite(actual_component))
        np.testing.assert_allclose(
            actual_component, expected_component, rtol=2.0e-5, atol=1.0e-14,
        )
