import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exojax.rt.gray import cloud_weights, emission_basis
from exojax.rt.rtransfer import (
    initialize_gaussian_quadrature,
    rtrun_emis_pureabs_ibased,
)


def test_two_layer_cloud_tops():
    # Gas transmits 1/2 and 1/4 along the ray. Each cloud transmits 1/2.
    gas = np.log([[2.0], [4.0]]) / 2
    clouds = np.log([[2.0, 2.0]]) / 2
    basis = emission_basis(gas, [[1.0], [4.0]], [0.5], [1.0])
    weights = cloud_weights(clouds, [0.5])
    np.testing.assert_allclose(basis, [[1.0], [2.5], [2.0]])
    np.testing.assert_allclose(weights, [[0.5, 0.25, 0.25]])
    np.testing.assert_allclose(weights @ basis, [[1.625]])


def test_flux_and_gradients_match_ibased():
    rng = np.random.default_rng(981)
    source = rng.random((7, 9))
    gas = rng.random(source.shape) ** 5
    clouds = np.vstack([np.zeros(7), rng.random((4, 7)), np.full(7, 500.0)])
    mus, w = initialize_gaussian_quadrature(8)

    def direct(gas, source, clouds):
        def column(c):
            return rtrun_emis_pureabs_ibased(gas + c[:, None], source, mus, w)

        return jax.vmap(column)(clouds)

    def factored(gas, source, clouds):
        return cloud_weights(clouds, mus) @ emission_basis(gas, source, mus, w)

    weights = cloud_weights(clouds, mus).reshape(6, 4, 8)
    assert np.all(weights >= 0)
    assert np.all(emission_basis(gas, source, mus, w) >= 0)
    np.testing.assert_allclose(weights.sum(axis=-1), 1.0, rtol=1e-14)
    flux, backward = jax.vjp(jax.jit(factored), gas, source, clouds)
    expected, reference = jax.vjp(direct, gas, source, clouds)
    np.testing.assert_allclose(flux, expected, rtol=1e-12, atol=1e-14)
    cotangent = rng.normal(size=flux.shape)
    for actual, target in zip(backward(cotangent), reference(cotangent), strict=True):
        np.testing.assert_allclose(actual, target, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_optically_thin_slab(dtype):
    gas = jnp.array([[0.0, 1e-20]], dtype=dtype)
    clouds = gas.T
    mus = jnp.array([0.5], dtype=dtype)
    basis = emission_basis(gas, jnp.ones_like(gas), mus, jnp.ones_like(mus))
    flux = cloud_weights(clouds, mus) @ basis
    assert flux.dtype == dtype
    rtol = 1e-6 if dtype == jnp.float32 else 1e-14
    np.testing.assert_allclose(flux, [[0.0, 2e-20], [2e-20, 4e-20]], rtol=rtol, atol=0)


def test_incompatible_shapes():
    gas = jnp.ones((2, 3))
    with pytest.raises(ValueError, match="source_matrix"):
        emission_basis(gas, gas.T, [0.5], [1.0])
    with pytest.raises(ValueError, match="weights"):
        emission_basis(gas, gas, [0.5], [0.5, 0.5])
    with pytest.raises(ValueError, match="dtau_gray"):
        cloud_weights(jnp.ones(2), [0.5])
