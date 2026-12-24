import jax.numpy as jnp
from jax import custom_jvp, jit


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
        * Without @jit on functions such as ``chord_geometric_matrix_lower``
          or ``chord_geometric_matrix``, both branches of jnp.where may
          execute and still cause a divide-by-zero.
        * Added in PR #598.
    """
    return jnp.sqrt(x)


@safe_sqrt.defjvp
def _(primals, tangents):
    (x,), (t,) = primals, tangents
    y = safe_sqrt(x)
    # The transposed JVP must also avoid dividing a zero cotangent by zero.
    denominator = jnp.where(x > 0, 2 * y, 1.0)
    dx = jnp.where(x > 0, t / denominator, 0.0)
    return y, dx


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
