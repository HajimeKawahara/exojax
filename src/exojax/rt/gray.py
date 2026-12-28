"""Reuse pure-absorption emission across columns with different gray clouds.

Gas and clouds share a constant source within each layer. All columns have
the same gas, sources and rays, with no radiation incident from below.
"""

# Adapted from exodepot/methods/gray_emission under the MIT license.
# Copyright (c) 2026 exodepot contributors
# Copyright (c) 2026 Hajime Kawahara

import jax.numpy as jnp
from jax import jit


@jit
def emission_basis(dtau_gas, source_matrix, mus, weights):
    """Compute the flux contributions for each opaque cloud top and clear sky.

    Args:
        dtau_gas: Nonnegative vertical gas optical depths (layers, wavenumbers),
            ordered from the top down.
        source_matrix: Layer sources in the same shape, e.g. piBarr output.
        mus: Positive direction cosines (rays,).
        weights: Quadrature weights for mus on [0, 1].

    Returns:
        An array of shape (rays * (layers + 1), wavenumbers). Each ray has
        one row per opaque layer, then a clear row. All rows include 2 mu w.
    """
    dtau_gas, source_matrix = map(jnp.asarray, (dtau_gas, source_matrix))
    mus, weights = map(jnp.asarray, (mus, weights))
    if dtau_gas.ndim != 2 or source_matrix.shape != dtau_gas.shape:
        raise ValueError("dtau_gas and source_matrix must match (layers, wavenumbers).")
    if mus.ndim != 1 or weights.shape != mus.shape:
        raise ValueError("mus and weights must be matching vectors.")

    mu = mus[:, None, None]
    tau = jnp.cumulative_sum(dtau_gas, axis=0, include_initial=True)
    opaque = source_matrix * jnp.exp(-tau[:-1] / mu)
    emitted = opaque * -jnp.expm1(-dtau_gas / mu)
    above = jnp.cumulative_sum(emitted, axis=1, include_initial=True)
    # Add the attenuated cloud top to the gas emission above it. The final
    # row already contains all the clear gas emission.
    rows = above.at[:, :-1].add(opaque)
    return (rows * (2 * mus * weights)[:, None, None]).reshape(-1, dtau_gas.shape[1])


@jit
def cloud_weights(dtau_gray, mus):
    """Weight the rows of emission_basis for each gray cloud profile.

    Args:
        dtau_gray: Nonnegative vertical gray absorption depths (columns, layers),
            ordered from the top down.
        mus: The same direction cosines in the same order as in emission_basis.

    Returns:
        Weights of shape (columns, rays * (layers + 1)). Each ray's weights
        sum to one. Multiply by the basis with @ to get the flux per column.
    """
    dtau_gray, mus = map(jnp.asarray, (dtau_gray, mus))
    if dtau_gray.ndim != 2 or mus.ndim != 1:
        raise ValueError("Expected dtau_gray (columns, layers) and mus (rays,).")

    tau = jnp.cumulative_sum(dtau_gray, axis=1, include_initial=True)
    transmission = jnp.exp(-tau[:, None, :] / mus[:, None])
    # Compute the loss directly so thin clouds retain their contribution.
    loss = -jnp.expm1(-dtau_gray[:, None, :] / mus[:, None])
    blocked = transmission[..., :-1] * loss
    rows = jnp.concatenate((blocked, transmission[..., -1:]), axis=-1)
    return rows.reshape(dtau_gray.shape[0], -1)
