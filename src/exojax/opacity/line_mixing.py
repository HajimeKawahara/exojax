"""Direct LTE line mixing for a small, explicitly selected group of lines."""

import jax.numpy as jnp
import numpy as np
from jax import lax

from exojax.utils.constants import hcperk


def meg_coupling(T, P, elower, g_lower, a1, *, a2=1.0, a3=1.0, a4=0.0):
    """Symmetric off-diagonal relaxation matrix for one collision partner.

    Supply temperature (K), partial pressure (bar), lower energies relative to
    the band origin (cm^-1), lower weights and a1(T) (cm^-1/bar, including any
    mixing scale). The dimensionless shape parameters default to the simple
    exponential gap law. Sum partner matrices before calling delta_xsvector.

    The downward rate uses the higher lower-state energy in the modified
    exponential gap law (Lee et al. 2020, JQSRT 253, 107135, Eq. 13).
    For transfer j -> i, K_ij rho_j = K_ji rho_i. In the population-symmetric
    basis the coupling is -K_ij sqrt(rho_j/rho_i), in cm^-1. The model
    assumes distinct lower levels within one branch.
    """
    if jnp.ndim(elower) != 1 or jnp.shape(elower) != jnp.shape(g_lower):
        raise ValueError("Provide a lower energy and statistical weight per line.")
    x = hcperk * jnp.asarray(elower) / T
    log_rho = jnp.log(g_lower) - x
    hi = jnp.maximum(x[:, None], x[None, :])
    gap = x[:, None] - x[None, :]
    log_ratio = jnp.sign(gap) * (log_rho[:, None] - log_rho[None, :])
    shape = ((1 + a4 * hi / a2) / (1 + a4 * hi)) ** 2
    coupling = -P * a1 * shape * jnp.exp(-a3 * jnp.abs(gap) + 0.5 * log_ratio)
    return jnp.fill_diagonal(coupling, 0.0, inplace=False)


def delta_xsvector(nu_grid, nu_lines, amplitude, sigmaD, gammaL, coupling, *, order=32):
    """Doppler-averaged mixed minus isolated cross section (cm^2/molecule).

    All wavenumbers and widths are in cm^-1. For N lines supply N centers,
    signed square roots of LTE strengths (cm/molecule), Doppler standard
    deviations, Lorentz half widths and an (N, N) real symmetric coupling
    with zero diagonal. Use consistent amplitude and coupling signs.
    Add the result to a baseline containing these lines once, before RT.

    Use JAX x64. The quadrature order is static. Invalid damping matrices
    return NaN, except that zero pressure gives zero correction.
    """
    nu_lines = jnp.asarray(nu_lines)
    n = len(nu_lines)
    if n == 0 or any(
        jnp.shape(v) != (n,) for v in (nu_lines, amplitude, sigmaD, gammaL)
    ):
        raise ValueError("Line parameters must be nonempty vectors of the same length.")
    if jnp.shape(coupling) != (n, n):
        raise ValueError("Provide a square coupling matrix with one row per line.")
    coupling = jnp.asarray(coupling)
    if jnp.iscomplexobj(coupling):
        raise ValueError("This solver requires real relaxation coefficients.")
    gammaL = jnp.asarray(gammaL)
    sigmaD = jnp.asarray(sigmaD)
    damping = jnp.diag(gammaL) + coupling
    valid = (
        jnp.all(sigmaD > 0)
        & jnp.all(coupling == coupling.T)
        & jnp.all(jnp.diag(coupling) == 0)
        & (jnp.all(damping == 0) | (jnp.linalg.eigvalsh(damping)[0] > 0))
    )
    # Shift the standard-normal integral to u = t - 2i. This adds 2 sigmaD
    # to the real diagonal without crossing poles, even for narrow lines.
    t, w = np.polynomial.hermite_e.hermegauss(order)
    u = jnp.asarray(t - 2j)
    weight = jnp.asarray(w * np.exp(2 + 2j * t) / np.sqrt(2 * np.pi))
    c = coupling.astype(u.dtype)
    rhs = jnp.broadcast_to(jnp.asarray(amplitude, dtype=u.dtype), (order, n))

    def at_nu(nu):
        d = gammaL + 1j * ((nu_lines - nu) + u[:, None] * sigmaD)
        matrix = c + d[:, :, None] * jnp.eye(n)
        y = jnp.linalg.solve(matrix, rhs[..., None])[..., 0]
        # A^-1 - D^-1 = -D^-1 C A^-1. Use a transpose without conjugation.
        change = jnp.sum((rhs / d) * (y @ c.T), axis=-1)
        return -jnp.real(weight @ change) / jnp.pi

    return jnp.where(valid, lax.map(at_nu, nu_grid, batch_size=32), jnp.nan)
