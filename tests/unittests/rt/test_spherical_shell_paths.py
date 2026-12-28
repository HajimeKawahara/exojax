import jax
import jax.numpy as jnp
import numpy as np

from exojax.rt import spherical_shell_paths
from exojax.rt.chord import chord_geometric_matrix, chord_geometric_matrix_lower


def test_shell_visits_and_opaque_core():
    radius = jnp.array([20., 13., 10.])
    paths = spherical_shell_paths(radius, jnp.array([12., 0., 10., 13., 20., 21.]))
    np.testing.assert_array_equal(paths.layer, [0, 1, 1, 0])
    np.testing.assert_array_equal(
        paths.hits_core, [False, True, False, False, False, False]
    )
    np.testing.assert_allclose(paths.length[:2], [[11, 5, 5, 11], [0, 0, 3, 7]])
    np.testing.assert_allclose(paths.length[2].sum(), 2 * np.sqrt(300))
    np.testing.assert_allclose(paths.length[3], [np.sqrt(231), 0, 0, np.sqrt(231)])
    np.testing.assert_array_equal(paths.length[4:], 0)


def test_shell_visits_recover_both_chord_matrices():
    radius = jnp.array([1.65, 1.4, 1.2, 1.1, 1.0])
    height, lower = -jnp.diff(radius), radius[1:]
    for impact, matrix in [
        (lower, chord_geometric_matrix_lower),
        (lower + height / 2, chord_geometric_matrix),
    ]:
        paths = spherical_shell_paths(radius, impact)
        far, near = jnp.split(paths.length, 2, axis=1)
        np.testing.assert_allclose(
            (far + near[:, ::-1]) / height, matrix(height, lower), rtol=1e-12
        )


def test_shell_gradients_at_turns_and_misses():
    def total(b):
        return spherical_shell_paths(jnp.array([20., 13., 10.]), b).length.sum()

    b = jnp.array([12., 13., 20., 21.])
    slope = jax.jit(jax.grad(total))(b)
    assert np.isfinite(slope).all()
    np.testing.assert_allclose(slope, jax.jacfwd(total)(b))
    # Compare to the analytic derivative only away from tangencies.
    np.testing.assert_allclose(slope[0], -2 * 12 / 16)


def test_thin_shell_float32():
    outer = 1 + 2**-20
    radius = jnp.array([outer, 1., 0.], dtype=jnp.float32)

    def length(b):
        return spherical_shell_paths(radius, b[None]).length[0, 0]

    # Direct subtraction in float64 resolves this float32 shell.
    value, slope = jax.value_and_grad(length)(jnp.float32(0.5))
    z = np.sqrt(np.array([outer, 1.])**2 - 0.25)
    np.testing.assert_allclose(value, z[0] - z[1], rtol=5e-7)
    np.testing.assert_allclose(slope, 0.5 * (1 / z[1] - 1 / z[0]), rtol=5e-7)
