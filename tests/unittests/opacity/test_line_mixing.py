"""Independent checks of the small-group line mixing correction."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad_vec
from scipy.special import voigt_profile

from exojax.opacity.line_mixing import delta_xsvector, meg_coupling
from exojax.utils.constants import hcperk


pytestmark = pytest.mark.usefixtures("isolated_test_environment")


def test_meg_detailed_balance():
    # Deliberately put the higher-energy state first.
    T, P = 1300.0, 2.0
    E = np.array([5055.6, 4862.7])
    g = np.array([103, 101])
    x = hcperk * E / T
    rho = g * np.exp(-x)
    down = P * 0.003 * ((1 + x[0]) / (1 + 2 * x[0])) ** 2 * np.exp(x[1] - x[0])
    C = np.asarray(meg_coupling(T, P, E, g, 0.003, a2=2, a4=2))
    rates = -C * np.sqrt(rho[:, None] / rho[None, :])
    np.testing.assert_allclose(rates, [[0, down * rho[0] / rho[1]], [down, 0]])
    np.testing.assert_array_equal(C, C.T)


def pair_reference(nu, centers, amp, sigma, gamma, c):
    """Integrate the explicit two-line inverse on the real velocity axis."""

    def response(u):
        d, e = gamma[:, None] + 1j * (centers[:, None] + sigma[:, None] * u - nu)
        mixed = (amp[0] ** 2 * e + amp[1] ** 2 * d - 2 * c * np.prod(amp)) / (
            d * e - c**2
        )
        return np.real(mixed) * np.exp(-0.5 * u**2) / (np.pi * np.sqrt(2 * np.pi))

    profile, _ = quad_vec(response, -12, 12, epsabs=1e-12, epsrel=1e-12)
    voigt = voigt_profile(nu - centers[:, None], sigma[:, None], gamma[:, None])
    return profile - amp**2 @ voigt


def test_pair_and_permutation():
    grid = np.linspace(-0.15, 0.15, 39)
    centers = np.array([-0.01, 0.02])
    amp = np.array([1.0, -0.7])
    sigma = np.array([0.01, 0.013])
    gamma = np.array([0.02, 0.005])
    C = np.array([[0, -0.003], [-0.003, 0]])
    reference = pair_reference(grid, centers, amp, sigma, gamma, C[0, 1])
    for ix in (slice(None), slice(None, None, -1)):
        result = delta_xsvector(
            grid, centers[ix], amp[ix], sigma[ix], gamma[ix], C[ix, ix]
        )
        np.testing.assert_allclose(result, reference, atol=1e-9)


def test_zero_coupling_and_invalid_damping():
    grid = jnp.arange(4.0)
    a = jnp.ones(2)
    zero = jnp.zeros((2, 2))
    single = jnp.ones(1)
    np.testing.assert_array_equal(
        delta_xsvector(grid, single, single, single, single, zero[:1, :1]), 0
    )
    for width in (a, 0 * a):
        np.testing.assert_array_equal(delta_xsvector(grid, a, a, a, width, zero), 0)
    for bad in (jnp.eye(2), jnp.array([[0, 2], [2, 0]]), jnp.array([[0, 0], [1, 0]])):
        assert np.isnan(delta_xsvector(grid, a, a, a, a, bad)).all()


def test_area_and_narrow_line_convergence():
    # Compactify the whole wavenumber axis using nu = tan(theta).
    t, weights = np.polynomial.legendre.leggauss(128)
    grid = np.tan(0.5 * np.pi * t)
    args = (
        grid,
        np.array([-0.4, 0.6]),
        np.array([1.0, 0.7]),
        np.array([0.2, 0.3]),
        np.array([0.5, 0.4]),
        np.array([[0.0, -0.1], [-0.1, 0.0]]),
    )
    delta = delta_xsvector(*args)
    assert np.max(np.abs(delta)) > 0.01
    assert abs(0.5 * np.pi * weights @ (delta * (1 + grid**2))) < 1e-10
    narrow = (*args[:4], args[4] * 1e-5, args[5] * 1e-5)
    np.testing.assert_allclose(
        delta_xsvector(*narrow), delta_xsvector(*narrow, order=64), atol=1e-12
    )


def test_gradients_and_zero_scale_response():
    lines = jnp.array([4360.090596, 4360.101307])
    energy = jnp.array([4862.74, 5055.60])

    def signal(params):
        T, P, f = params
        C = meg_coupling(T, P, energy, jnp.array([101, 103]), f)
        gamma = jnp.full(2, P * 0.02)
        return delta_xsvector(
            lines, lines, jnp.array([1.0, 0.9]), lines * 6e-8 * jnp.sqrt(T), gamma, C
        ).sum()

    point = jnp.array([1300.0, 1.0, 0.002])
    steps = np.array([0.01, 1e-5, 1e-7])
    grad = jax.jit(jax.grad(signal))
    expected = [
        (signal(point + h) - signal(point - h)) / (2 * h.sum()) for h in np.diag(steps)
    ]
    np.testing.assert_allclose(grad(point), expected, rtol=1e-6)
    assert abs(grad(point.at[2].set(0.0))[2]) > 1.0
