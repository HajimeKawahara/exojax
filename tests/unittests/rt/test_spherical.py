"""Checks of shell geometry, formal transfer and the internal radiation field."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exojax.rt import spherical_shell_paths, spherical_shell_transfer
from exojax.rt.chord import chord_geometric_matrix, chord_geometric_matrix_lower
from exojax.rt.rtransfer import rtrun_emis_pureabs_ibased_intensity_surface


def test_order_core_tangency_and_misses():
    radius = jnp.array([5.0, 4.0, 2.0])
    paths = spherical_shell_paths(radius, jnp.array([0.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
    np.testing.assert_array_equal(paths.layer, [0, 1, 1, 0])
    np.testing.assert_array_equal(
        paths.hits_core, [True, False, False, False, False, False]
    )
    np.testing.assert_allclose(paths.length[0], [0, 0, 2, 1])
    np.testing.assert_allclose(paths.length[1].sum(), 2 * np.sqrt(21))
    z = np.sqrt(7)
    np.testing.assert_allclose(paths.length[2], [4 - z, z, z, 4 - z])
    np.testing.assert_allclose(paths.length[3], [3, 0, 0, 3])
    np.testing.assert_array_equal(paths.length[4:], 0)


def test_paths_recover_both_chord_matrices():
    radius = jnp.array([1.65, 1.4, 1.2, 1.1, 1.0])
    lower, height = radius[1:], -jnp.diff(radius)
    for impact, matrix in [
        (lower, chord_geometric_matrix_lower),
        (lower + height / 2, chord_geometric_matrix),
    ]:
        lengths = spherical_shell_paths(radius, impact).length
        far, near = jnp.split(lengths, 2, axis=1)
        np.testing.assert_allclose(
            (far + near[:, ::-1]) / height, matrix(height, lower), rtol=1e-12
        )


def test_geometry_gradients():
    def distance(b):
        return spherical_shell_paths(jnp.array([5.0, 4.0, 2.0]), b).length.sum()

    # The square-root convention at exact tangencies is finite. Only the
    # off-tangent derivative at b=3 is compared to the analytic derivative.
    impact = jnp.array([3.0, 4.0, 5.0, 6.0])
    gradient = jax.jit(jax.grad(distance))(impact)
    assert np.isfinite(gradient).all()
    np.testing.assert_allclose(gradient, jax.jacfwd(distance)(impact))
    np.testing.assert_allclose(gradient[0], -1.5)


def test_one_chord_and_unsampled_shell():
    paths = spherical_shell_paths(jnp.array([5.0, 2.0, 1.0]), jnp.array([3.0, 6.0]))
    left = jnp.array([[1.0], [7.0]])
    right = jnp.array([[0.0], [9.0]])
    result = spherical_shell_transfer(
        paths, np.full((2, 1), 1 / 8), np.zeros((2, 1)), left, right, jnp.ones(2)
    )
    np.testing.assert_allclose(result.volume, [8.0, 0.0])
    np.testing.assert_allclose(result.outgoing_right[:, 0], [np.exp(-1), 7.0])
    np.testing.assert_allclose(result.outgoing_left[:, 0], [0.0, 9.0])
    np.testing.assert_allclose(result.mean_intensity[:, 0], [(1 - np.exp(-1)) / 2, 0.0])
    np.testing.assert_allclose(
        result.local_response[:, 0], [4 * (1 - 2 * (1 - np.exp(-0.5))) / 0.5, 0.0]
    )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_transparent_emission_and_derivatives(dtype):
    paths = spherical_shell_paths(jnp.array([3.0, 1.0], dtype), jnp.zeros(1, dtype))
    one = jnp.ones((1, 1), dtype)

    def solve(tau):
        result = spherical_shell_transfer(
            paths, tau * one / 2, 0.75 * one, 3 * one, one, one[0]
        )
        return jnp.array(
            [
                result.outgoing_right[0, 0],
                result.mean_intensity[0, 0],
                result.local_response[0, 0],
            ]
        )

    # One segment of length 2. At zero extinction I grows linearly by 1.5.
    np.testing.assert_allclose(solve(dtype(0)), [4.5, 2.75, 1.0])
    np.testing.assert_allclose(jax.jacrev(solve)(dtype(0)), [-3.75, -1.25, -1 / 3])
    np.testing.assert_allclose(solve(dtype(-1e-8)), [4.5, 2.75, 1.0])


def test_two_way_spectral_balance_and_radial_limit():
    paths = spherical_shell_paths(
        jnp.array([5.0, 4.0, 2.0]), jnp.array([0.0, 2.0, 3.0, 4.0])
    )
    weights = jnp.array([2.0, 1.0, 3.0, 4.0])
    alpha = jnp.array([[0.2, -0.01, 500.0], [1.3, 0.0, 0.05]])
    emission = jnp.array([[0.1, 0.3, 2.0], [0.8, 0.2, 0.1]])
    left = 1 + jnp.arange(12.0).reshape(4, 3)
    right = 1 + left / 2
    result = spherical_shell_transfer(paths, alpha, emission, left, right, weights)
    net = weights @ (left + right - result.outgoing_left - result.outgoing_right)
    absorbed = 2 * result.volume @ (alpha * result.mean_intensity - emission)
    np.testing.assert_allclose(net, absorbed, rtol=1e-12, atol=1e-12)

    # On a radial path the first spectral channel reduces to the existing
    # constant-source slab solution with a prescribed surface intensity.
    depth = alpha[:, :1] * jnp.array([[1.0], [2.0]])
    source = emission[:, :1] / alpha[:, :1]
    for step, incoming, outgoing in [
        (1, left, result.outgoing_right),
        (-1, right, result.outgoing_left),
    ]:
        slab = rtrun_emis_pureabs_ibased_intensity_surface(
            depth[::step], source[::step], incoming[0, :1], jnp.ones(1)
        )
        np.testing.assert_allclose(outgoing[0, 0], slab[0, 0])


def test_vacuum_core_illumination():
    # Integrate in b^2 on either side of the core. Spherical symmetry gives
    # two equivalent intervals for each core hit and one full chord otherwise.
    nodes, weights = np.polynomial.legendre.leggauss(48)
    b2 = jnp.array(np.concatenate([2 * (nodes + 1), 4 + 10.5 * (nodes + 1)]))
    paths = spherical_shell_paths(jnp.array([5.0, 2.0]), jnp.sqrt(b2))
    area = jnp.pi * jnp.array(np.concatenate([2 * weights, 10.5 * weights]))
    zeros = jnp.zeros((1, 1))
    result = spherical_shell_transfer(
        paths,
        zeros,
        zeros,
        paths.hits_core[:, None].astype(float),
        jnp.zeros((b2.size, 1)),
        area * jnp.where(paths.hits_core, 2, 1),
    )
    # Volume average of the core's solid angle divided by 4 pi.
    np.testing.assert_allclose(result.volume, 4 * np.pi * (125 - 8) / 3, rtol=2e-6)
    expected = (1 - 21**1.5 / (125 - 8)) / 2
    np.testing.assert_allclose(result.mean_intensity, expected, rtol=2e-6)
