"""Check padded FFT convolution against direct sums and their derivatives."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.signal import convolve

from exojax.signal.convolve import convolve_same


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("input_length, kernel_length", [
    (40, 13), (41, 13), (42, 13), (32, 10), (33, 1), (32, 2),
    (1, 1), (1, 7), (7, 11), (12, 12),
])
def test_padded_convolution_matches_direct(input_length, kernel_length, dtype):
    rng = np.random.default_rng(202612)
    signal = rng.normal(size=input_length).astype(dtype)
    kernel = rng.normal(size=kernel_length).astype(dtype)
    kernel /= np.sum(np.abs(kernel))
    expected = convolve(signal, kernel, mode="same", method="direct")
    tolerance = 2e-6 if dtype == np.float32 else 1e-12

    for apply in (convolve_same, jax.jit(convolve_same)):
        actual = apply(signal, kernel)
        assert actual.shape == signal.shape
        assert actual.dtype == dtype
        np.testing.assert_allclose(actual, expected, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("input_length, kernel_length", [
    (40, 13), (41, 13), (32, 10), (7, 11), (1, 1),
])
def test_padded_convolution_input_and_kernel_gradients(
    input_length, kernel_length, dtype
):
    rng = np.random.default_rng(202613)
    signal = rng.normal(size=input_length).astype(dtype)
    kernel = rng.normal(size=kernel_length).astype(dtype)
    weights = rng.normal(size=input_length).astype(dtype)
    loss = lambda x, k: jnp.dot(convolve_same(x, k), weights)
    value, gradients = jax.jit(jax.value_and_grad(loss, argnums=(0, 1)))(signal, kernel)

    expected_value = convolve(signal, kernel, mode="same", method="direct") @ weights
    expected_signal = np.array([
        convolve(basis, kernel, mode="same", method="direct") @ weights
        for basis in np.eye(input_length, dtype=dtype)
    ])
    expected_kernel = np.array([
        convolve(signal, basis, mode="same", method="direct") @ weights
        for basis in np.eye(kernel_length, dtype=dtype)
    ])
    tolerance = 5e-6 if dtype == np.float32 else 1e-12
    for actual, expected in zip((value, *gradients),
                                (expected_value, expected_signal, expected_kernel)):
        np.testing.assert_allclose(actual, expected, rtol=tolerance, atol=tolerance)


def test_padded_convolution_vmap():
    signal = jnp.arange(3 * 41, dtype=jnp.float64).reshape((3, 41)) / 100
    kernel = jnp.array([0.1, 0.2, 0.3, 0.4])
    actual = jax.jit(jax.vmap(convolve_same, in_axes=(0, None)))(signal, kernel)
    expected = np.array([
        convolve(row, np.asarray(kernel), mode="same", method="direct")
        for row in np.asarray(signal)
    ])
    assert actual.shape == signal.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
