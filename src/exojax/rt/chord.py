from typing import NamedTuple

import jax.numpy as jnp
from jax import Array, custom_jvp, jit


@custom_jvp
def safe_sqrt(x):
    """Element-wise square root with a *safe* derivative.

    The custom JVP sets the gradient to zero
    where x <= 0 to avoid divide-by-zero during autodiff.

    Args:
        x (jnp.ndarray): Input array.
    Returns:
        jnp.ndarray: Element-wise square root of the input array.

    Notes:
        * The zero derivative at a tangent is a numerical convention.
        * Added in PR #598.
    """
    return jnp.sqrt(x)


@safe_sqrt.defjvp
def _(primals, tangents):
    (x,), (t,) = primals, tangents
    y = safe_sqrt(x)
    # A masked zero cotangent must also have a finite divisor in reverse mode.
    denominator = jnp.where(x > 0, 2 * y, 1.0)
    dx = jnp.where(x > 0, t / denominator, 0.0)
    return y, dx


class ShellPaths(NamedTuple):
    """Shell visits in travel order, with one row of lengths per ray."""

    layer: Array
    length: Array
    hits_core: Array


@jit
def spherical_shell_paths(radius: Array, impact: Array) -> ShellPaths:
    """Trace straight rays through concentric shells toward an observer.

    Args:
        radius: Strictly decreasing nonnegative shell edges (N + 1,), outermost first.
        impact: Nonnegative impact parameters (R,) in the same length unit.

    Returns:
        Layer indices (2N,), segment lengths (R, 2N) in the input unit and
        a core hit mask (R,). Missed or hidden segments have zero length.
        A ray crossing the opaque core starts at its near surface. A tangent
        retains both halves. Differentiate only at fixed intersections.
    """
    if radius.ndim != 1 or radius.size < 2 or impact.ndim != 1:
        raise ValueError("Expected at least two radial edges and a vector of impacts")

    radius = radius.astype(jnp.result_type(radius, impact, 1.0))
    b = impact[:, None]
    z = safe_sqrt(jnp.maximum((radius - b) * (radius + b), 0.0))
    outer, inner = z[:, :-1], z[:, 1:]

    # Rationalize outer - inner for thin shells. A ray that turns in the
    # shell travels from the outer edge to the point of closest approach.
    delta = (radius[:-1] - radius[1:]) * (radius[:-1] + radius[1:])
    denominator = jnp.where(inner > 0, outer + inner, 1.0)
    half = jnp.where(inner > 0, delta / denominator, outer)

    # The far half runs inward, the near half outward. Mask only the far
    # visits behind the core, keeping the same segment order for every ray.
    n = radius.size - 1
    layer = jnp.arange(n)
    length = jnp.concatenate((half, half[:, ::-1]), axis=1)
    hits_core = impact < radius[-1]
    far = jnp.arange(2 * n) < n
    return ShellPaths(
        jnp.concatenate((layer, layer[::-1])),
        jnp.where(hits_core[:, None] & far, 0.0, length),
        hits_core,
    )


@jit
def chord_geometric_matrix_lower(height, radius_lower):
    """compute chord geometric matrix

    Args:
        height (1D array): (normalized) height of the layers from top atmosphere, Nlayer
        radius_lower (1D array): (normalized) radius at the lower boundary from top to bottom (R0), (Nlayer)

    Returns:
        2D array: chord geometric matrix (Nlayer, Nlayer), lower triangle matrix

    Notes:
        Our definitions of the radius_lower and height (and radius_top, internally defined) are as follows:
        n=0,1,...,N-1
        radius_lower[N-1] = radius_btm (i.e. R0)
        radius_lower[n-1] = radius_lower[n] + height[n]

    """
    radius_upper = radius_lower + height
    fac_left = jnp.tril(radius_upper[None, :] ** 2 - radius_lower[:, None] ** 2)
    fac_right = jnp.tril(radius_lower[None, :] ** 2 - radius_lower[:, None] ** 2, k=-1)
    raw_matrix = 2.0 * (safe_sqrt(fac_left) - safe_sqrt(fac_right)) / height
    return raw_matrix


@jit
def chord_geometric_matrix(height, radius_lower):
    """compute chord geometric matrix

    Args:
        height (1D array): (normalized) height of the layers from top atmosphere, Nlayer
        radius_lower (1D array): (normalized) radius at the lower boundary from top to bottom (R0), (Nlayer)

    Returns:
        2D array: chord geometric matrix (Nlayer, Nlayer), lower triangle matrix

    Notes:
        Our definitions of the radius_lower and height (and radius_top, internally defined) are as follows:
        n=0,1,...,N-1
        radius_lower[N-1] = radius_btm (i.e. R0)
        radius_lower[n-1] = radius_lower[n] + height[n]
        radius_top = radius_lower[0] + height[0]

    """
    radius_upper = radius_lower + height
    radius_midpoint = radius_lower + height / 2.0

    fac_left = jnp.tril(radius_upper[None, :] ** 2 - radius_midpoint[:, None] ** 2)
    fac_right = jnp.tril(
        radius_lower[None, :] ** 2 - radius_midpoint[:, None] ** 2, k=-1
    )
    raw_matrix = 2.0 * (safe_sqrt(fac_left) - safe_sqrt(fac_right)) / height
    return raw_matrix


@jit
def chord_optical_depth(chord_geometric_matrix, dtau):
    """chord optical depth vector from a chord geometric matrix and dtau

    Args:
        chord_geometric_matrix (jnp array): chord geometric matrix (Nlayer, Nlayer), lower triangle matrix
        dtau (jnp array): layer optical depth matrix, dtau (Nlayer, N_wavenumber)

    Returns: chord optical depth (tauchord) matrix (Nlayer, N_wavenumber)

    """
    return jnp.dot(chord_geometric_matrix, dtau)
