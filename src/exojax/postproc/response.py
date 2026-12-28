"""Response

* input nus/wav should be spaced evenly on a log scale (ESLOG).
* response is a response operation for the wavenumber grid spaced evenly on a log scale.

"""

import jax.numpy as jnp
from jax import jit
from jax.lax import scan

from exojax.signal.convolve import convolve_same
from exojax.signal.ola import generate_zeropad, ola_lengths, olaconv
from exojax.utils.constants import c


@jit
def ipgauss_ola_sampling(nusd, nus, folded_spectrum, beta, RV, varr_kernel):
    """Apply the Gaussian IP response using OLA + sampling to a spectrum F.


    Args:
        nusd: sampling wavenumber
        nus: input wavenumber, evenly log-spaced
        folded_spectrum: original spectrum (F0) folded to (ndiv, div_length) form
        beta: STD of a Gaussian broadening (IP+microturbulence)
        RV: radial velocity (km/s)
        varr_kernel: velocity array for the rotational kernel

    Return:
        response-applied spectrum (F)
    """
    Fgauss = ipgauss_ola(folded_spectrum, varr_kernel, beta)
    return sampling(nusd, nus, Fgauss, RV)


@jit
def ipgauss_ola(folded_spectrum, varr_kernel, beta):
    """Apply the Gaussian IP response to a spectrum F using OLA.

    Args:
        folded_spectrum: original spectrum (F0) folded to (ndiv, div_length) form
        varr_kernel: velocity array for the rotational kernel
        beta: STD of a Gaussian broadening (IP+microturbulence)

    Return:
        response-applied spectrum (F)
    """
    x = varr_kernel / beta
    kernel = jnp.exp(-x * x / 2.0)
    kernel = kernel / jnp.sum(kernel, axis=0)

    ndiv, div_length, filter_length = ola_lengths(folded_spectrum, kernel)
    F0_hat, kernel_hat = generate_zeropad(folded_spectrum, kernel)
    ola = olaconv(F0_hat, kernel_hat, ndiv, div_length, filter_length)

    edge = int((len(kernel) - 1) / 2)
    F = ola[edge:-edge]

    return F


@jit
def ipgauss_sampling(nusd, nus, spectrum, beta, RV, varr_kernel):
    """Apply the Gaussian IP response + sampling to a spectrum F.


    Args:
        nusd: sampling wavenumber
        nus: input wavenumber, evenly log-spaced
        spectrum: original spectrum (F0)
        beta: STD of a Gaussian broadening (IP+microturbulence)
        RV: radial velocity (km/s)
        varr_kernel: velocity array for the rotational kernel

    Return:
        response-applied spectrum (F)
    """
    Fgauss = ipgauss(spectrum, varr_kernel, beta)
    return sampling(nusd, nus, Fgauss, RV)


@jit
def ipgauss(spectrum, varr_kernel, beta):
    """Apply the Gaussian IP response to a spectrum F.

    Args:
        spectrum: original spectrum (F0)
        varr_kernel: velocity array for the rotational kernel
        beta: STD of a Gaussian broadening (IP+microturbulence)

    Return:
        response-applied spectrum (F)
    """
    x = varr_kernel / beta
    kernel = jnp.exp(-x * x / 2.0)
    kernel = kernel / jnp.sum(kernel, axis=0)
    # F = jnp.convolve(F0, kernel, mode='same')
    F = convolve_same(spectrum, kernel)

    return F


@jit
def sampling(nusd, nus, F, RV):
    """Sampling w/ RV.

    Args:
        nusd: sampling wavenumber
        nus: input wavenumber
        F: input spectrum
        RV: radial velocity (km/s)

    Returns:
        sampled spectrum
    """
    return jnp.interp(nusd * (1.0 + RV / c), nus, F)


@jit
def sampling_band_integral(nus, F, wavd_min, wavd_max):
    """Sampling w/ band integral.

    Args:
        nus: input wavenumber (cm-1)
        F: input spectrum
        wavd_min: minimum wavelength (AA)
        wavd_max: maximum wavelength (AA)

    Returns:
        sampled spectrum w/ band integral
    """
    # wav ascending order
    wav = jnp.asarray(1.0e8 / nus[::-1])
    F_wav = jnp.asarray(F[::-1])

    dwav = jnp.diff(wav)
    dF_wav = 0.5 * (F_wav[:-1] + F_wav[1:]) * dwav
    # add 0 for the first point
    cumlative = jnp.concatenate([jnp.zeros((1,), dtype=F_wav.dtype), jnp.cumsum(dF_wav)])

    F_min = jnp.interp(wavd_min, wav, F_wav)
    F_max = jnp.interp(wavd_max, wav, F_wav)

    k_min = jnp.searchsorted(wav, wavd_min)
    k_max = jnp.searchsorted(wav, wavd_max) - 1

    F_int = 0.0
    F_int += 0.5 * (F_min + F_wav[k_min]) * (wav[k_min] - wavd_min)
    F_int += cumlative[k_max] - cumlative[k_min]
    F_int += 0.5 * (F_wav[k_max] + F_max) * (wavd_max - wav[k_max])

    F_band_integral = F_int / (wavd_max - wavd_min)

    return F_band_integral


@jit
def ipgauss_variable_sampling(nusd, nus, spectrum, beta_variable, RV):
    """Apply the variable Gaussian IP response + sampling to a spectrum F.

    Notes:
        STD is a function of nusd

    Args:
        nusd: sampling wavenumber
        nus: input wavenumber, evenly log-spaced
        spectrum: original spectrum (F0)
        beta_variable (1D array): STD of a Gaussian broadening, shape=(len(nusd),)
        RV: radial velocity (km/s)
    Return:
        response-applied spectrum (F)
    """

    dtype = jnp.result_type(nusd, nus, beta_variable)
    nusd, nus, beta_variable = (
        jnp.asarray(value, dtype=dtype) for value in (nusd, nus, beta_variable)
    )
    nu_ref = nus[len(nus) // 2]

    def log_coordinate(nu):
        # Keep nearby coordinates accurate in float32. For distant points,
        # avoid rounding (nu - nu_ref) / nu_ref to -1 before taking log1p.
        nearby = jnp.abs(nu - nu_ref) < 0.5 * nu_ref
        offset = jnp.where(nearby, nu - nu_ref, 0.0) / nu_ref
        return jnp.where(
            nearby, jnp.log1p(offset), jnp.log(nu) - jnp.log(nu_ref)
        )

    log_nus = log_coordinate(nus)
    log_nusd = log_coordinate(nusd)

    def convolve_ipgauss_scan(carry, arr):
        log_nusd_each, beta_each = arr
        dvgrid = c * (log_nusd_each - log_nus)
        kernel = jnp.exp(-((dvgrid + RV) ** 2) / (2.0 * beta_each**2))
        kernel = kernel / jnp.sum(kernel)
        return carry, kernel @ spectrum

    _, F_convolved = scan(convolve_ipgauss_scan, 0, (log_nusd, beta_variable))
    return F_convolved
