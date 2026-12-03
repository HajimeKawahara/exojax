"""Check fixed-grid CIA lookup against direct sums and the uncached API."""

from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exojax.database.core.abscoeff import interp_logacia_matrix
from exojax.opacity import OpaCIA


pytestmark = pytest.mark.usefixtures("isolated_test_environment")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("mode", ["interp", "digitize"])
@pytest.mark.parametrize("nt, nnu", [(3, 4), (1, 4), (3, 1), (1, 1)])
def test_cached_lookup_matches_numpy(dtype, mode, nt, nnu):
    temperatures = np.array([100, 200, 275, 400, 575, 800, 900], dtype=dtype)
    grid = np.array([700, 1000, 1030, 1100, 1700, 2500, 2800, np.nan], dtype=dtype)
    cdb = SimpleNamespace(
        tcia=np.array([200, 400, 800][:nt], dtype=dtype),
        nucia=np.array([1000, 1100, 1500, 2500][:nnu], dtype=dtype),
        logac=(-45 + 0.5 * np.arange(nt * nnu)).reshape(nt, nnu).astype(dtype),
    )
    opacity = OpaCIA(cdb, grid, wavenumber_interpolation=mode)
    table = cdb.logac.astype(np.float64)
    if mode == "interp":
        table = 10.0 ** table
    at_temperature = np.array([
        [np.interp(t, cdb.tcia, column) for column in table.T]
        for t in temperatures
    ])
    if mode == "digitize":
        indices = np.clip(np.digitize(grid, cdb.nucia), 0, nnu - 1)
        expected = at_temperature[:, indices]
    else:
        expected = np.array([
            np.full(grid.shape, row[0]) if nnu == 1 else np.interp(grid, cdb.nucia, row)
            for row in at_temperature
        ])
        expected = np.log10(expected)
    tolerance = 1e-5 if dtype == np.float32 else 2e-13
    for apply in (opacity.logacia_matrix, jax.jit(opacity.logacia_matrix),
                  jax.jit(jax.vmap(opacity.logacia_vector))):
        actual = apply(temperatures)
        assert actual.shape == expected.shape
        assert actual.dtype == dtype
        np.testing.assert_allclose(actual, expected, rtol=0, atol=tolerance)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("mode", ["interp", "digitize"])
def test_cached_lookup_preserves_temperature_gradients(dtype, mode):
    # Opposite large dynamic ranges exercise endpoint JVP clipping. Reordering
    # the temperature and wavenumber interpolations would change these gradients.
    cdb = SimpleNamespace(
        tcia=jnp.array([200, 300, 500], dtype=dtype),
        nucia=jnp.array([1000, 2000], dtype=dtype),
        logac=jnp.array([[-100, -40], [-40, -100], [-41, -101]], dtype=dtype),
    )
    grid = jnp.array([500, 1000, 1500, 2000, 2500], dtype=dtype)
    temperatures = jnp.array([100, 200, 250, 300, 450, 500, 600], dtype=dtype)
    opacity = OpaCIA(cdb, grid, wavenumber_interpolation=mode)

    def uncached(t):
        return interp_logacia_matrix(t, grid, cdb.nucia, cdb.tcia, cdb.logac, mode)

    tangent = jnp.linspace(0.2, 0.8, temperatures.size, dtype=dtype)
    before = jax.jit(lambda t: jax.jvp(uncached, (t,), (tangent,)))(temperatures)
    tolerance = 2e-5 if dtype == np.float32 else 2e-13
    for evaluate in (opacity.logacia_matrix, jax.vmap(opacity.logacia_vector)):
        after = jax.jit(lambda t: jax.jvp(evaluate, (t,), (tangent,)))(temperatures)
        for actual, expected in zip(after, before):
            assert np.all(np.isfinite(actual))
            np.testing.assert_allclose(actual, expected, rtol=tolerance, atol=tolerance)
    weights = jnp.arange(temperatures.size * grid.size, dtype=dtype).reshape(
        temperatures.size, grid.size
    ) / 100
    before_grad = jax.jit(jax.grad(
        lambda t: jnp.sum(uncached(t) * weights)))(temperatures)
    after_grad = jax.jit(jax.grad(
        lambda t: jnp.sum(opacity.logacia_matrix(t) * weights)))(temperatures)
    np.testing.assert_allclose(after_grad, before_grad, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("mode", ["interp", "digitize"])
def test_cached_lookup_handles_nan_temperature_and_zero_coefficients(mode):
    cdb = SimpleNamespace(tcia=jnp.array([200., 400.]), nucia=jnp.array([1000., 2000.]),
                          logac=jnp.array([[-jnp.inf, -40.], [-jnp.inf, -41.]]))
    grid = jnp.array([500., 1000., 1500., 2000., 2500.])
    temperatures = jnp.array([100., 200., 300., 400., 500., jnp.nan])
    opacity = OpaCIA(cdb, grid, wavenumber_interpolation=mode)
    expected = interp_logacia_matrix(
        temperatures, grid, cdb.nucia, cdb.tcia, cdb.logac, mode
    )
    np.testing.assert_allclose(opacity.logacia_matrix(temperatures), expected)


@pytest.mark.parametrize("mode", ["interp", "digitize"])
def test_lookup_can_be_prepared_inside_jit_and_coefficients_remain_dynamic(mode):
    cdb = SimpleNamespace(tcia=jnp.array([200., 400.]), nucia=jnp.array([1000., 2000.]),
                          logac=jnp.array([[-45., -44.], [-43., -42.]]))

    def evaluate(grid, logac):
        database = SimpleNamespace(tcia=cdb.tcia, nucia=cdb.nucia, logac=logac)
        return OpaCIA(database, grid, wavenumber_interpolation=mode).logacia_vector(300.)

    grid = jnp.array([1200., 1700.])

    def uncached(grid, logac):
        return interp_logacia_matrix(
            jnp.array([300.]), grid, cdb.nucia, cdb.tcia, logac, mode
        )[0]

    expected = uncached(grid, cdb.logac)
    np.testing.assert_allclose(jax.jit(evaluate)(grid, cdb.logac), expected)
    before = jax.jit(jax.jacrev(uncached, argnums=(0, 1)))(grid, cdb.logac)
    after = jax.jit(jax.jacrev(evaluate, argnums=(0, 1)))(grid, cdb.logac)
    for actual, reference in zip(after, before):
        np.testing.assert_allclose(actual, reference, rtol=1e-12, atol=1e-12)
    opacity = OpaCIA(cdb, grid, wavenumber_interpolation=mode)
    cdb.logac = cdb.logac + 1
    np.testing.assert_allclose(opacity.logacia_vector(300.), expected + 1)
