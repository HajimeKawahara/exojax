"""Line profile computation using PremoDIT = Precomputation of LSD version of MODIT

Notes:
    calc_xsection_from_lsd_scanfft has been replace to calc_xsection_from_lsd_zeroscan since 2.0 #577

"""

from functools import partial

import jax.numpy as jnp
import numpy as np
from jax import jit, vmap

from exojax.database.core.broadening import normalized_doppler_sigma
from exojax.opacity.premodit.lbd import lbd_coefficients
from exojax.opacity._common.lsd import npadd3D_direct1D, npadd3D_multi_index

# from exojax.opacity._common.profconv import calc_xsection_from_lsd_scanfft
from exojax.opacity._common.profconv import (
    calc_open_nu_xsection_from_lsd_zeroscan,
    calc_xsection_from_lsd_zeroscan,
)
from exojax.opacity._common.set_ditgrid import (
    ditgrid_linear_interval,
    ditgrid_log_interval,
)
from exojax.utils.constants import Tref_original, hcperk
from exojax.utils.indexing import npgetix, uniqidx_neibouring


@partial(jit, static_argnums=14)
def xsvector_open_zeroth(
    T,
    P,
    nsigmaD,
    lbd_coeff,
    Tref,
    R,
    nu_grid,
    elower_grid,
    multi_index_uniqgrid,
    ngamma_ref_grid,
    n_Texp_grid,
    qt,
    Tref_broadening,
    nu_grid_extended,
    filter_length_oneside,
    Twt=None,
):
    """compute cross section vector, with scan+fft, using the zero-th Taylor expansion

    Args:
        T (_type_): temperature in Kelvin
        P (_type_): pressure in bar
        nsigmaD: normalized doplar STD
        lbd_coeff (_type_): log biased line shape density (LBD) coefficient
        Tref: reference temperature used to compute lbd_zeroth in Kelvin
        R (_type_): spectral resolution
        nu_grid (_type_): wavenumber grid
        elower_grid (_type_): E lower grid
        multi_index_uniqgrid (_type_): multi index of unique broadening parameter grid
        ngamma_ref_grid (_type_): normalized pressure broadening half-width
        n_Texp_grid (_type_): temperature exponent grid
        qt (_type_): partirion function ratio
        Tref_broadening: reference temperature for broadening in Kelvin
        nu_grid_extended: extended wavenumber grid to aliasing parts
        filter_length_oneside: one side length of the wavenumber grid of lpffilter
        Twt: not used
    Returns:
        jnp.array: cross section in cgs vector
    """
    xs = xsvector_nu_open_zeroth(
        T,
        P,
        nsigmaD,
        lbd_coeff,
        Tref,
        R,
        nu_grid,
        elower_grid,
        multi_index_uniqgrid,
        ngamma_ref_grid,
        n_Texp_grid,
        qt,
        Tref_broadening,
        filter_length_oneside,
    )
    return xs / nu_grid_extended


@partial(jit, static_argnums=13)
def xsvector_nu_open_zeroth(
    T,
    P,
    nsigmaD,
    lbd_coeff,
    Tref,
    R,
    nu_grid,
    elower_grid,
    multi_index_uniqgrid,
    ngamma_ref_grid,
    n_Texp_grid,
    qt,
    Tref_broadening,
    filter_length_oneside,
    Twt=None,
):
    """compute nu sigma (wavenumber x cross section) vector, with scan+fft, using the zero-th Taylor expansion

    Args:
        T (_type_): temperature in Kelvin
        P (_type_): pressure in bar
        nsigmaD: normalized doplar STD
        lbd_coeff (_type_): log biased line shape density (LBD) coefficient
        Tref: reference temperature used to compute lbd_zeroth in Kelvin
        R (_type_): spectral resolution
        nu_grid (_type_): wavenumber grid
        elower_grid (_type_): E lower grid
        multi_index_uniqgrid (_type_): multi index of unique broadening parameter grid
        ngamma_ref_grid (_type_): normalized pressure broadening half-width
        n_Texp_grid (_type_): temperature exponent grid
        qt (_type_): partirion function ratio
        Tref_broadening: reference temperature for broadening in Kelvin
        filter_length_oneside: one side length of the wavenumber grid of lpffilter
        Twt: not used
    Returns:
        jnp.array: nu sigma (nu_grid_extended x cross section) in cgs vector
    """
    Slsd = unbiased_lsd_zeroth(lbd_coeff[0], T, Tref, nu_grid, elower_grid, qt)
    ngamma_grid = unbiased_ngamma_grid(
        T, P, ngamma_ref_grid, n_Texp_grid, multi_index_uniqgrid, Tref_broadening
    )
    log_ngammaL_grid = jnp.log(ngamma_grid)

    xs = calc_open_nu_xsection_from_lsd_zeroscan(
        Slsd, R, nsigmaD, log_ngammaL_grid, filter_length_oneside
    )

    return xs


@partial(jit, static_argnums=14)
def xsvector_open_first(
    T,
    P,
    nsigmaD,
    lbd_coeff,
    Tref,
    R,
    nu_grid,
    elower_grid,
    multi_index_uniqgrid,
    ngamma_ref_grid,
    n_Texp_grid,
    qt,
    Tref_broadening,
    nu_grid_extended,
    filter_length_oneside,
    Twt,
):
    """compute cross section vector, with scan+fft, using the first Taylor expansion

    Args:
        T (_type_): temperature in Kelvin
        P (_type_): pressure in bar
        nsigmaD: normalized doplar STD
        lbd_zeroth (_type_): log biased line shape density (LBD), zeroth coefficient
        lbd_first (_type_): log biased line shape density (LBD), first coefficient
        Tref: reference temperature used to compute lbd_zeroth and lbd_first in Kelvin
        R (_type_): spectral resolution
        nu_grid (_type_): wavenumber grid
        elower_grid (_type_): E lower grid
        multi_index_uniqgrid (_type_): multi index of unique broadening parameter grid
        ngamma_ref_grid (_type_): normalized pressure broadening half-width
        n_Texp_grid (_type_): temperature exponent grid
        qt (_type_): partirion function ratio
        Tref_broadening: reference temperature for broadening in Kelvin
        nu_grid_extended: extended wavenumber grid to aliasing parts
        filter_length_oneside: one side length of the wavenumber grid of lpffilter
        Twt: temperature used in the weight point

    Returns:
        jnp.array: cross section in cgs vector
    """
    xs = xsvector_nu_open_first(
        T,
        P,
        nsigmaD,
        lbd_coeff,
        Tref,
        R,
        nu_grid,
        elower_grid,
        multi_index_uniqgrid,
        ngamma_ref_grid,
        n_Texp_grid,
        qt,
        Tref_broadening,
        filter_length_oneside,
        Twt,
    )
    return xs / nu_grid_extended


@partial(jit, static_argnums=13)
def xsvector_nu_open_first(
    T,
    P,
    nsigmaD,
    lbd_coeff,
    Tref,
    R,
    nu_grid,
    elower_grid,
    multi_index_uniqgrid,
    ngamma_ref_grid,
    n_Texp_grid,
    qt,
    Tref_broadening,
    filter_length_oneside,
    Twt,
):
    """compute nu sigma (wavenumber x cross section) vector, with scan+fft, using the first Taylor expansion

    Args:
        T (_type_): temperature in Kelvin
        P (_type_): pressure in bar
        nsigmaD: normalized doplar STD
        lbd_coeff (_type_): log biased line shape density (LBD) coefficient
        Tref: reference temperature used to compute lbd_zeroth in Kelvin
        R (_type_): spectral resolution
        nu_grid (_type_): wavenumber grid
        elower_grid (_type_): E lower grid
        multi_index_uniqgrid (_type_): multi index of unique broadening parameter grid
        ngamma_ref_grid (_type_): normalized pressure broadening half-width
        n_Texp_grid (_type_): temperature exponent grid
        qt (_type_): partirion function ratio
        Tref_broadening: reference temperature for broadening in Kelvin
        filter_length_oneside: one side length of the wavenumber grid of lpffilter
        Twt: temperature used in the weight point

    Returns:
        jnp.array: nu sigma (nu_grid_extended x cross section) in cgs vector
    """
    Slsd = unbiased_lsd_first(lbd_coeff, T, Tref, Twt, nu_grid, elower_grid, qt)
    ngamma_grid = unbiased_ngamma_grid(
        T, P, ngamma_ref_grid, n_Texp_grid, multi_index_uniqgrid, Tref_broadening
    )
    log_ngammaL_grid = jnp.log(ngamma_grid)
    xs = calc_open_nu_xsection_from_lsd_zeroscan(
        Slsd, R, nsigmaD, log_ngammaL_grid, filter_length_oneside
    )

    return xs


@partial(jit, static_argnums=14)
def xsvector_open_second(
    T,
    P,
    nsigmaD,
    lbd_coeff,
    Tref,
    R,
    nu_grid,
    elower_grid,
    multi_index_uniqgrid,
    ngamma_ref_grid,
    n_Texp_grid,
    qt,
    Tref_broadening,
    nu_grid_extended,
    filter_length_oneside,
    Twt,
):
    """compute open cross section vector, with scan+fft, using the second Taylor expansion

    Args:
        T (_type_): temperature in Kelvin
        P (_type_): pressure in bar
        nsigmaD: normalized doplar STD
        lbd_coeff (_type_): log biased line shape density (LBD), coefficient
        Tref: reference temperature used to compute lbd_zeroth and lbd_first in Kelvin
        R (_type_): spectral resolution
        nu_grid (_type_): wavenumber grid
        elower_grid (_type_): E lower grid
        multi_index_uniqgrid (_type_): multi index of unique broadening parameter grid
        ngamma_ref_grid (_type_): normalized pressure broadening half-width
        n_Texp_grid (_type_): temperature exponent grid
        qt (_type_): partirion function ratio
        Tref_broadening: reference temperature for broadening in Kelvin
        nu_grid_extended: extended wavenumber grid to aliasing parts
        filter_length_oneside: one side length of the wavenumber grid of lpffilter
        Twt: temperature used in the weight point

    Returns:
        jnp.array: cross section in cgs vector
    """
    xs = xsvector_nu_open_second(
        T,
        P,
        nsigmaD,
        lbd_coeff,
        Tref,
        R,
        nu_grid,
        elower_grid,
        multi_index_uniqgrid,
        ngamma_ref_grid,
        n_Texp_grid,
        qt,
        Tref_broadening,
        filter_length_oneside,
        Twt,
    )
    return xs / nu_grid_extended


@partial(jit, static_argnums=13)
def xsvector_nu_open_second(
    T,
    P,
    nsigmaD,
    lbd_coeff,
    Tref,
    R,
    nu_grid,
    elower_grid,
    multi_index_uniqgrid,
    ngamma_ref_grid,
    n_Texp_grid,
    qt,
    Tref_broadening,
    filter_length_oneside,
    Twt,
):
    """compute nu sigma (wavenumber x cross section) vector, with scan+fft, using the second Taylor expansion

    Args:
        T (_type_): temperature in Kelvin
        P (_type_): pressure in bar
        nsigmaD: normalized doplar STD
        lbd_coeff (_type_): log biased line shape density (LBD) coefficient
        Tref: reference temperature used to compute lbd_zeroth in Kelvin
        R (_type_): spectral resolution
        nu_grid (_type_): wavenumber grid
        elower_grid (_type_): E lower grid
        multi_index_uniqgrid (_type_): multi index of unique broadening parameter grid
        ngamma_ref_grid (_type_): normalized pressure broadening half-width
        n_Texp_grid (_type_): temperature exponent grid
        qt (_type_): partirion function ratio
        Tref_broadening: reference temperature for broadening in Kelvin
        filter_length_oneside: one side length of the wavenumber grid of lpffilter
        Twt: temperature used in the weight point

    Returns:
        jnp.array: nu sigma (nu_grid_extended x cross section) in cgs vector
    """
    Slsd = unbiased_lsd_second(lbd_coeff, T, Tref, Twt, nu_grid, elower_grid, qt)
    ngamma_grid = unbiased_ngamma_grid(
        T, P, ngamma_ref_grid, n_Texp_grid, multi_index_uniqgrid, Tref_broadening
    )
    log_ngammaL_grid = jnp.log(ngamma_grid)
    xs = calc_open_nu_xsection_from_lsd_zeroscan(
        Slsd, R, nsigmaD, log_ngammaL_grid, filter_length_oneside
    )

    return xs


@partial(jit, static_argnums=14)
def xsmatrix_open_zeroth(
    Tarr,
    Parr,
    Tref,
    R,
    lbd_coeff,
    nu_grid,
    ngamma_ref_grid,
    n_Texp_grid,
    multi_index_uniqgrid,
    elower_grid,
    Mmol,
    qtarr,
    Tref_broadening,
    nu_grid_extended,
    filter_length_oneside,
    Twt=None,
):
    """compute open cross section matrix given atmospheric layers, for diffmode=0, with scan+fft

    Args:
        Tarr (array): temperature layers
        Parr (array): pressure layers
        Tref: reference temperature in K
        R (float): spectral resolution
        lbd_coeff (arrau):
        nu_grid (array): wavenumber grid
        ngamma_ref_grid (array): normalized half-width grid
        n_Texp_grid (array): temperature exponent grid
        multi_index_uniqgrid (array): multi index for uniq broadpar grid
        elower_grid (array): Elower grid
        Mmol (float): molecular mass
        qtarr (array): partition function ratio layers
        Tref_broadening: reference temperature for broadening in Kelvin
        nu_grid_extended: extended wavenumber grid to aliasing parts
        filter_length_oneside: one side length of the wavenumber grid of lpffilter
        Twt: not used

    Returns:
        jnp.array : cross section matrix (Nlayer, N_wavenumber)
    """
    xsm = xsmatrix_nu_open_zeroth(
        Tarr,
        Parr,
        Tref,
        R,
        lbd_coeff,
        nu_grid,
        ngamma_ref_grid,
        n_Texp_grid,
        multi_index_uniqgrid,
        elower_grid,
        Mmol,
        qtarr,
        Tref_broadening,
        filter_length_oneside,
    )
    return xsm / nu_grid_extended


@partial(jit, static_argnums=13)
def xsmatrix_nu_open_zeroth(
    Tarr,
    Parr,
    Tref,
    R,
    lbd_coeff,
    nu_grid,
    ngamma_ref_grid,
    n_Texp_grid,
    multi_index_uniqgrid,
    elower_grid,
    Mmol,
    qtarr,
    Tref_broadening,
    filter_length_oneside,
    Twt=None,
):
    """compute nu sigma (wavenumber x cross section)  matrix, with scan+fft, using the zero-th Taylor expansion

    Args:
        Tarr (array): temperature layers
        Parr (array): pressure layers
        Tref: reference temperature in K
        R (float): spectral resolution
        lbd_coeff (arrau):
        nu_grid (array): wavenumber grid
        ngamma_ref_grid (array): normalized half-width grid
        n_Texp_grid (array): temperature exponent grid
        multi_index_uniqgrid (array): multi index for uniq broadpar grid
        elower_grid (array): Elower grid
        Mmol (float): molecular mass
        qtarr (array): partition function ratio layers
        Tref_broadening: reference temperature for broadening in Kelvin
        nu_grid_extended: extended wavenumber grid to aliasing parts
        filter_length_oneside: one side length of the wavenumber grid of lpffilter
        Twt: not used

    Returns:
        jnp.array: nu sigma (nu_grid_extended x cross section) in cgs matrix
    """

    nsigmaD = vmap(normalized_doppler_sigma, (0, None, None), 0)(Tarr, Mmol, R)
    Slsd = vmap(unbiased_lsd_zeroth, (None, 0, None, None, None, 0), 0)(
        lbd_coeff[0], Tarr, Tref, nu_grid, elower_grid, qtarr
    )
    ngamma_grid = vmap(unbiased_ngamma_grid, (0, 0, None, None, None, None), 0)(
        Tarr, Parr, ngamma_ref_grid, n_Texp_grid, multi_index_uniqgrid, Tref_broadening
    )
    log_ngammaL_grid = jnp.log(ngamma_grid)
    xsm = vmap(calc_open_nu_xsection_from_lsd_zeroscan, (0, None, 0, 0, None), 0)(
        Slsd, R, nsigmaD, log_ngammaL_grid, filter_length_oneside
    )

    return xsm


@partial(jit, static_argnums=14)
def xsmatrix_open_first(
    Tarr,
    Parr,
    Tref,
    R,
    lbd_coeff,
    nu_grid,
    ngamma_ref_grid,
    n_Texp_grid,
    multi_index_uniqgrid,
    elower_grid,
    Mmol,
    qtarr,
    Tref_broadening,
    nu_grid_extended,
    filter_length_oneside,
    Twt,
):
    """compute open cross section matrix given atmospheric layers, for diffmode=1, with scan+fft

    Args:
        Tarr (_type_): temperature layers
        Parr (_type_): pressure layers
        Tref: reference temperature in K
        R (float): spectral resolution
        lbd_coeff (_type_): LBD coefficient
        nu_grid (_type_): wavenumber grid
        ngamma_ref_grid (_type_): normalized half-width grid
        n_Texp_grid (_type_): temperature exponent grid
        multi_index_uniqgrid (_type_): multi index for uniq broadpar grid
        elower_grid (_type_): Elower grid
        Mmol (_type_): molecular mass
        qtarr (_type_): partition function ratio layers
        Tref_broadening: reference temperature for broadening in Kelvin
        nu_grid_extended: extended wavenumber grid to aliasing parts
        filter_length_oneside: one side length of the wavenumber grid of lpffilter
        Twt: weight temperature in K

    Returns:
        jnp.array : cross section matrix (Nlayer, N_wavenumber)
    """
    xsm = xsmatrix_nu_open_first(
        Tarr,
        Parr,
        Tref,
        R,
        lbd_coeff,
        nu_grid,
        ngamma_ref_grid,
        n_Texp_grid,
        multi_index_uniqgrid,
        elower_grid,
        Mmol,
        qtarr,
        Tref_broadening,
        filter_length_oneside,
        Twt,
    )
    return xsm / nu_grid_extended


@partial(jit, static_argnums=13)
def xsmatrix_nu_open_first(
    Tarr,
    Parr,
    Tref,
    R,
    lbd_coeff,
    nu_grid,
    ngamma_ref_grid,
    n_Texp_grid,
    multi_index_uniqgrid,
    elower_grid,
    Mmol,
    qtarr,
    Tref_broadening,
    filter_length_oneside,
    Twt,
):
    """compute nu sigma (wavenumber x cross section)  matrix, with scan+fft, using the first Taylor expansion

    Args:
        Tarr (array): temperature layers
        Parr (array): pressure layers
        Tref: reference temperature in K
        R (float): spectral resolution
        lbd_coeff (arrau):
        nu_grid (array): wavenumber grid
        ngamma_ref_grid (array): normalized half-width grid
        n_Texp_grid (array): temperature exponent grid
        multi_index_uniqgrid (array): multi index for uniq broadpar grid
        elower_grid (array): Elower grid
        Mmol (float): molecular mass
        qtarr (array): partition function ratio layers
        Tref_broadening: reference temperature for broadening in Kelvin
        nu_grid_extended: extended wavenumber grid to aliasing parts
        filter_length_oneside: one side length of the wavenumber grid of lpffilter
        Twt: temperature used in the weight point

    Returns:
        jnp.array: nu sigma (nu_grid_extended x cross section) in cgs matrix
    """
    nsigmaD = vmap(normalized_doppler_sigma, (0, None, None), 0)(Tarr, Mmol, R)
    Slsd = vmap(unbiased_lsd_first, (None, 0, None, None, None, None, 0), 0)(
        lbd_coeff, Tarr, Tref, Twt, nu_grid, elower_grid, qtarr
    )
    ngamma_grid = vmap(unbiased_ngamma_grid, (0, 0, None, None, None, None), 0)(
        Tarr, Parr, ngamma_ref_grid, n_Texp_grid, multi_index_uniqgrid, Tref_broadening
    )
    log_ngammaL_grid = jnp.log(ngamma_grid)
    xsm = vmap(calc_open_nu_xsection_from_lsd_zeroscan, (0, None, 0, 0, None), 0)(
        Slsd, R, nsigmaD, log_ngammaL_grid, filter_length_oneside
    )

    return xsm


@partial(jit, static_argnums=14)
def xsmatrix_open_second(
    Tarr,
    Parr,
    Tref,
    R,
    lbd_coeff,
    nu_grid,
    ngamma_ref_grid,
    n_Texp_grid,
    multi_index_uniqgrid,
    elower_grid,
    Mmol,
    qtarr,
    Tref_broadening,
    nu_grid_extended,
    filter_length_oneside,
    Twt,
):
    """compute open cross section matrix given atmospheric layers, for diffmode=1, with scan+fft

    Args:
        Tarr (_type_): temperature layers
        Parr (_type_): pressure layers
        Tref: reference temperature in K
        R (float): spectral resolution
        pmarray (_type_): pmarray
        lbd_coeff (_type_): LBD coefficient
        nu_grid (_type_): wavenumber grid
        ngamma_ref_grid (_type_): normalized half-width grid
        n_Texp_grid (_type_): temperature exponent grid
        multi_index_uniqgrid (_type_): multi index for uniq broadpar grid
        elower_grid (_type_): Elower grid
        Mmol (_type_): molecular mass
        qtarr (_type_): partition function ratio layers
        Tref_broadening: reference temperature for broadening in Kelvin
        nu_grid_extended: extended wavenumber grid to aliasing parts
        filter_length_oneside: one side length of the wavenumber grid of lpffilter
        Twt: weight temperature in K

    Returns:
        jnp.array : cross section matrix (Nlayer, N_wavenumber)
    """
    xsm = xsmatrix_nu_open_second(
        Tarr,
        Parr,
        Tref,
        R,
        lbd_coeff,
        nu_grid,
        ngamma_ref_grid,
        n_Texp_grid,
        multi_index_uniqgrid,
        elower_grid,
        Mmol,
        qtarr,
        Tref_broadening,
        filter_length_oneside,
        Twt,
    )
    return xsm / nu_grid_extended


@partial(jit, static_argnums=13)
def xsmatrix_nu_open_second(
    Tarr,
    Parr,
    Tref,
    R,
    lbd_coeff,
    nu_grid,
    ngamma_ref_grid,
    n_Texp_grid,
    multi_index_uniqgrid,
    elower_grid,
    Mmol,
    qtarr,
    Tref_broadening,
    filter_length_oneside,
    Twt,
):
    """compute nu sigma (wavenumber x cross section)  matrix, with scan+fft, using the second Taylor expansion

    Args:
        Tarr (array): temperature layers
        Parr (array): pressure layers
        Tref: reference temperature in K
        R (float): spectral resolution
        lbd_coeff (arrau):
        nu_grid (array): wavenumber grid
        ngamma_ref_grid (array): normalized half-width grid
        n_Texp_grid (array): temperature exponent grid
        multi_index_uniqgrid (array): multi index for uniq broadpar grid
        elower_grid (array): Elower grid
        Mmol (float): molecular mass
        qtarr (array): partition function ratio layers
        Tref_broadening: reference temperature for broadening in Kelvin
        nu_grid_extended: extended wavenumber grid to aliasing parts
        filter_length_oneside: one side length of the wavenumber grid of lpffilter
        Twt: temperature used in the weight point

    Returns:
        jnp.array: nu sigma (nu_grid_extended x cross section) in cgs matrix
    """
    nsigmaD = vmap(normalized_doppler_sigma, (0, None, None), 0)(Tarr, Mmol, R)
    Slsd = vmap(unbiased_lsd_second, (None, 0, None, None, None, None, 0), 0)(
        lbd_coeff, Tarr, Tref, Twt, nu_grid, elower_grid, qtarr
    )
    ngamma_grid = vmap(unbiased_ngamma_grid, (0, 0, None, None, None, None), 0)(
        Tarr, Parr, ngamma_ref_grid, n_Texp_grid, multi_index_uniqgrid, Tref_broadening
    )
    log_ngammaL_grid = jnp.log(ngamma_grid)
    xsm = vmap(calc_open_nu_xsection_from_lsd_zeroscan, (0, None, 0, 0, None), 0)(
        Slsd, R, nsigmaD, log_ngammaL_grid, filter_length_oneside
    )

    return xsm


@partial(jit, static_argnames=("profile_kernel",))
def xsvector_zeroth(
    T,
    P,
    nsigmaD,
    lbd_coeff,
    Tref,
    R,
    pmarray,
    nu_grid,
    elower_grid,
    multi_index_uniqgrid,
    ngamma_ref_grid,
    n_Texp_grid,
    qt,
    Tref_broadening,
    Twt=None,
    *,
    profile_kernel="analytic",
):
    """compute cross section vector, with scan+fft, using the zero-th Taylor expansion

    Args:
        T (_type_): temperature in Kelvin
        P (_type_): pressure in bar
        nsigmaD: normalized doplar STD
        lbd_coeff (_type_): log biased line shape density (LBD) coefficient
        Tref: reference temperature used to compute lbd_zeroth in Kelvin
        R (_type_): spectral resolution
        pmarray: (+1,-1) array whose length of len(nu_grid)+1
        nu_grid (_type_): wavenumber grid
        elower_grid (_type_): E lower grid
        multi_index_uniqgrid (_type_): multi index of unique broadening parameter grid
        ngamma_ref_grid (_type_): normalized pressure broadening half-width
        n_Texp_grid (_type_): temperature exponent grid
        qt (_type_): partirion function ratio
        Tref_broadening: reference temperature for broadening in Kelvin
        Twt: not used
        profile_kernel: "analytic" or "real_space" Voigt kernel
    Returns:
        jnp.array: cross section in cgs vector
    """
    Slsd = unbiased_lsd_zeroth(lbd_coeff[0], T, Tref, nu_grid, elower_grid, qt)
    ngamma_grid = unbiased_ngamma_grid(
        T, P, ngamma_ref_grid, n_Texp_grid, multi_index_uniqgrid, Tref_broadening
    )
    log_ngammaL_grid = jnp.log(ngamma_grid)
    # xs = calc_xsection_from_lsd_scanfft(
    #    Slsd, R, pmarray, nsigmaD, nu_grid, log_ngammaL_grid
    # )
    xs = calc_xsection_from_lsd_zeroscan(
        Slsd,
        R,
        pmarray,
        nsigmaD,
        nu_grid,
        log_ngammaL_grid,
        profile_kernel=profile_kernel,
    )
    return xs


@partial(jit, static_argnames=("profile_kernel",))
def xsvector_first(
    T,
    P,
    nsigmaD,
    lbd_coeff,
    Tref,
    R,
    pmarray,
    nu_grid,
    elower_grid,
    multi_index_uniqgrid,
    ngamma_ref_grid,
    n_Texp_grid,
    qt,
    Tref_broadening,
    Twt,
    *,
    profile_kernel="analytic",
):
    """compute cross section vector, with scan+fft, using the first Taylor expansion

    Args:
        T (_type_): temperature in Kelvin
        P (_type_): pressure in bar
        nsigmaD: normalized doplar STD
        lbd_zeroth (_type_): log biased line shape density (LBD), zeroth coefficient
        lbd_first (_type_): log biased line shape density (LBD), first coefficient
        Tref: reference temperature used to compute lbd_zeroth and lbd_first in Kelvin
        R (_type_): spectral resolution
        pmarray (_type_): (+1,-1) array whose length of len(nu_grid)+1
        nu_grid (_type_): wavenumber grid
        elower_grid (_type_): E lower grid
        multi_index_uniqgrid (_type_): multi index of unique broadening parameter grid
        ngamma_ref_grid (_type_): normalized pressure broadening half-width
        n_Texp_grid (_type_): temperature exponent grid
        qt (_type_): partirion function ratio
        Tref_broadening: reference temperature for broadening in Kelvin
        Twt: temperature used in the weight point
        profile_kernel: "analytic" or "real_space" Voigt kernel

    Returns:
        jnp.array: cross section in cgs vector
    """
    Slsd = unbiased_lsd_first(lbd_coeff, T, Tref, Twt, nu_grid, elower_grid, qt)
    ngamma_grid = unbiased_ngamma_grid(
        T, P, ngamma_ref_grid, n_Texp_grid, multi_index_uniqgrid, Tref_broadening
    )
    log_ngammaL_grid = jnp.log(ngamma_grid)
    # xs = calc_xsection_from_lsd_scanfft(
    #    Slsd, R, pmarray, nsigmaD, nu_grid, log_ngammaL_grid
    # )
    xs = calc_xsection_from_lsd_zeroscan(
        Slsd,
        R,
        pmarray,
        nsigmaD,
        nu_grid,
        log_ngammaL_grid,
        profile_kernel=profile_kernel,
    )
    return xs


@partial(jit, static_argnames=("profile_kernel",))
def xsvector_second(
    T,
    P,
    nsigmaD,
    lbd_coeff,
    Tref,
    R,
    pmarray,
    nu_grid,
    elower_grid,
    multi_index_uniqgrid,
    ngamma_ref_grid,
    n_Texp_grid,
    qt,
    Tref_broadening,
    Twt,
    *,
    profile_kernel="analytic",
):
    """compute cross section vector, with scan+fft, using the second Taylor expansion

    Args:
        T (_type_): temperature in Kelvin
        P (_type_): pressure in bar
        nsigmaD: normalized doplar STD
        lbd_coeff (_type_): log biased line shape density (LBD), coefficient
        Tref: reference temperature used to compute lbd_zeroth and lbd_first in Kelvin
        R (_type_): spectral resolution
        pmarray (_type_): (+1,-1) array whose length of len(nu_grid)+1
        nu_grid (_type_): wavenumber grid
        elower_grid (_type_): E lower grid
        multi_index_uniqgrid (_type_): multi index of unique broadening parameter grid
        ngamma_ref_grid (_type_): normalized pressure broadening half-width
        n_Texp_grid (_type_): temperature exponent grid
        qt (_type_): partirion function ratio
        Tref_broadening: reference temperature for broadening in Kelvin
        Twt: temperature used in the weight point
        profile_kernel: "analytic" or "real_space" Voigt kernel

    Returns:
        jnp.array: cross section in cgs vector
    """
    Slsd = unbiased_lsd_second(lbd_coeff, T, Tref, Twt, nu_grid, elower_grid, qt)
    ngamma_grid = unbiased_ngamma_grid(
        T, P, ngamma_ref_grid, n_Texp_grid, multi_index_uniqgrid, Tref_broadening
    )
    log_ngammaL_grid = jnp.log(ngamma_grid)
    # xs = calc_xsection_from_lsd_scanfft(Slsd, R, pmarray, nsigmaD, nu_grid,
    #                                    log_ngammaL_grid)
    xs = calc_xsection_from_lsd_zeroscan(
        Slsd,
        R,
        pmarray,
        nsigmaD,
        nu_grid,
        log_ngammaL_grid,
        profile_kernel=profile_kernel,
    )
    return xs


@partial(jit, static_argnames=("profile_kernel",))
def xsmatrix_zeroth(
    Tarr,
    Parr,
    Tref,
    R,
    pmarray,
    lbd_coeff,
    nu_grid,
    ngamma_ref_grid,
    n_Texp_grid,
    multi_index_uniqgrid,
    elower_grid,
    Mmol,
    qtarr,
    Tref_broadening,
    Twt=None,
    *,
    profile_kernel="analytic",
):
    """compute cross section matrix given atmospheric layers, for diffmode=0, with scan+fft

    Args:
        Tarr (_type_): temperature layers
        Parr (_type_): pressure layers
        Tref: reference temperature in K
        R (float): spectral resolution
        pmarray (_type_): pmarray
        lbd_coeff (_type_):
        nu_grid (_type_): wavenumber grid
        ngamma_ref_grid (_type_): normalized half-width grid
        n_Texp_grid (_type_): temperature exponent grid
        multi_index_uniqgrid (_type_): multi index for uniq broadpar grid
        elower_grid (_type_): Elower grid
        Mmol (_type_): molecular mass
        qtarr (_type_): partition function ratio layers
        Tref_broadening: reference temperature for broadening in Kelvin
        Twt: not used
        profile_kernel: "analytic" or "real_space" Voigt kernel

    Returns:
        jnp.array : cross section matrix (Nlayer, N_wavenumber)
    """
    nsigmaD = vmap(normalized_doppler_sigma, (0, None, None), 0)(Tarr, Mmol, R)
    Slsd = vmap(unbiased_lsd_zeroth, (None, 0, None, None, None, 0), 0)(
        lbd_coeff[0], Tarr, Tref, nu_grid, elower_grid, qtarr
    )
    ngamma_grid = vmap(unbiased_ngamma_grid, (0, 0, None, None, None, None), 0)(
        Tarr, Parr, ngamma_ref_grid, n_Texp_grid, multi_index_uniqgrid, Tref_broadening
    )
    log_ngammaL_grid = jnp.log(ngamma_grid)
    # v1.6
    # xsm = vmap(calc_xsection_from_lsd_scanfft, (0, None, None, 0, None, 0),
    #           0)(Slsd, R, pmarray, nsigmaD, nu_grid, log_ngammaL_grid)
    convolve = partial(calc_xsection_from_lsd_zeroscan, profile_kernel=profile_kernel)
    xsm = vmap(convolve, (0, None, None, 0, None, 0), 0)(
        Slsd, R, pmarray, nsigmaD, nu_grid, log_ngammaL_grid
    )
    return xsm


@partial(jit, static_argnames=("profile_kernel",))
def xsmatrix_first(
    Tarr,
    Parr,
    Tref,
    R,
    pmarray,
    lbd_coeff,
    nu_grid,
    ngamma_ref_grid,
    n_Texp_grid,
    multi_index_uniqgrid,
    elower_grid,
    Mmol,
    qtarr,
    Tref_broadening,
    Twt,
    *,
    profile_kernel="analytic",
):
    """compute cross section matrix given atmospheric layers, for diffmode=1, with scan+fft

    Args:
        Tarr (_type_): temperature layers
        Parr (_type_): pressure layers
        Tref: reference temperature in K
        R (float): spectral resolution
        pmarray (_type_): pmarray
        lbd_coeff (_type_): LBD coefficient
        nu_grid (_type_): wavenumber grid
        ngamma_ref_grid (_type_): normalized half-width grid
        n_Texp_grid (_type_): temperature exponent grid
        multi_index_uniqgrid (_type_): multi index for uniq broadpar grid
        elower_grid (_type_): Elower grid
        Mmol (_type_): molecular mass
        qtarr (_type_): partition function ratio layers
        Tref_broadening: reference temperature for broadening in Kelvin
        Twt: weight temperature in K
        profile_kernel: "analytic" or "real_space" Voigt kernel

    Returns:
        jnp.array : cross section matrix (Nlayer, N_wavenumber)
    """
    nsigmaD = vmap(normalized_doppler_sigma, (0, None, None), 0)(Tarr, Mmol, R)
    Slsd = vmap(unbiased_lsd_first, (None, 0, None, None, None, None, 0), 0)(
        lbd_coeff, Tarr, Tref, Twt, nu_grid, elower_grid, qtarr
    )
    ngamma_grid = vmap(unbiased_ngamma_grid, (0, 0, None, None, None, None), 0)(
        Tarr, Parr, ngamma_ref_grid, n_Texp_grid, multi_index_uniqgrid, Tref_broadening
    )
    log_ngammaL_grid = jnp.log(ngamma_grid)
    # v1.6
    # xsm = vmap(calc_xsection_from_lsd_scanfft, (0, None, None, 0, None, 0), 0)(
    #    Slsd, R, pmarray, nsigmaD, nu_grid, log_ngammaL_grid
    # )
    convolve = partial(calc_xsection_from_lsd_zeroscan, profile_kernel=profile_kernel)
    xsm = vmap(convolve, (0, None, None, 0, None, 0), 0)(
        Slsd, R, pmarray, nsigmaD, nu_grid, log_ngammaL_grid
    )
    return xsm


@partial(jit, static_argnames=("profile_kernel",))
def xsmatrix_second(
    Tarr,
    Parr,
    Tref,
    R,
    pmarray,
    lbd_coeff,
    nu_grid,
    ngamma_ref_grid,
    n_Texp_grid,
    multi_index_uniqgrid,
    elower_grid,
    Mmol,
    qtarr,
    Tref_broadening,
    Twt,
    *,
    profile_kernel="analytic",
):
    """compute cross section matrix given atmospheric layers, for diffmode=1, with scan+fft

    Args:
        Tarr (_type_): temperature layers
        Parr (_type_): pressure layers
        Tref: reference temperature in K
        R (float): spectral resolution
        pmarray (_type_): pmarray
        lbd_coeff (_type_): LBD coefficient
        nu_grid (_type_): wavenumber grid
        ngamma_ref_grid (_type_): normalized half-width grid
        n_Texp_grid (_type_): temperature exponent grid
        multi_index_uniqgrid (_type_): multi index for uniq broadpar grid
        elower_grid (_type_): Elower grid
        Mmol (_type_): molecular mass
        qtarr (_type_): partition function ratio layers
        Tref_broadening: reference temperature for broadening in Kelvin
        Twt: weight temperature in K
        profile_kernel: "analytic" or "real_space" Voigt kernel

    Returns:
        jnp.array : cross section matrix (Nlayer, N_wavenumber)
    """
    nsigmaD = vmap(normalized_doppler_sigma, (0, None, None), 0)(Tarr, Mmol, R)
    Slsd = vmap(unbiased_lsd_second, (None, 0, None, None, None, None, 0), 0)(
        lbd_coeff, Tarr, Tref, Twt, nu_grid, elower_grid, qtarr
    )
    ngamma_grid = vmap(unbiased_ngamma_grid, (0, 0, None, None, None, None), 0)(
        Tarr, Parr, ngamma_ref_grid, n_Texp_grid, multi_index_uniqgrid, Tref_broadening
    )
    log_ngammaL_grid = jnp.log(ngamma_grid)
    # v1.6
    # xsm = vmap(calc_xsection_from_lsd_scanfft, (0, None, None, 0, None, 0), 0)(
    #    Slsd, R, pmarray, nsigmaD, nu_grid, log_ngammaL_grid
    # )
    convolve = partial(calc_xsection_from_lsd_zeroscan, profile_kernel=profile_kernel)
    xsm = vmap(convolve, (0, None, None, 0, None, 0), 0)(
        Slsd, R, pmarray, nsigmaD, nu_grid, log_ngammaL_grid
    )
    return xsm


def parallel_merge_grids(grid1, grid2):
    """Merge two different grids into one grid in parallel, in a C-contiguous RAM mapping.

    Args:
        grid1: grid 1
        grid2: grid 2

    Returns:
        merged grid (len(grid1),2)

    """
    if len(grid1) != len(grid2):
        raise ValueError("lengths for grid1 and grid2 are different.")

    merged_grid = np.ascontiguousarray(np.vstack([grid1, grid2]).T)
    return merged_grid


def make_broadpar_grid(
    ngamma_ref,
    n_Texp,
    Tmax,
    Tmin,
    Tref_broadening,
    dit_grid_resolution=0.2,
    twod_factor=4.0 / 3.0,
    adopt=True,
):
    """make grids of normalized half-width at reference and temperature exoponent

    Args:
        ngamma_ref (nd array): n_Texp: temperature exponent (n_Texp, n_air, etc)
        n_Texp (nd array): temperature exponent (n_Texp, n_air, etc)
        Tmax: maximum temperature in Kelvin (**NOT** weight temperature)
        Tmin: minimum temperature in Kelvin (**NOT** weight temperature)
        Tref_broadening: reference temperature for broadening in Kelvin
        dit_grid_resolution (float, optional): DIT grid resolution. Defaults to 0.2.
        twod_factor: conversion factor of the grid resolution from 1D to 2D. default 3.0/4.0. See Issue #366.
        adopt (bool, optional): if True, min, max grid points are used at min and max values of x. In this case, the grid width does not need to be dit_grid_resolution exactly.  Defaults to True.

    Returns:
        nd array: ngamma_ref_grid, grid of normalized half-width at reference
        nd array: n_Texp_grid, grid of temperature exponent (n_Texp, n_air, etc)

    """
    ngamma_ref_grid = ditgrid_log_interval(
        ngamma_ref, dit_grid_resolution=dit_grid_resolution / twod_factor, adopt=adopt
    )
    weight = np.max(
        [
            np.abs(np.log(Tmax) - np.log(Tref_broadening)),
            np.abs(np.log(Tmin) - np.log(Tref_broadening)),
        ]
    )
    n_Texp_grid = ditgrid_linear_interval(
        n_Texp,
        dit_grid_resolution=dit_grid_resolution / twod_factor,
        weight=weight,
        adopt=adopt,
    )
    return ngamma_ref_grid, n_Texp_grid


def reference_temperature_broadening_at_midpoint(Tmin, Tmax):
    """compute Tref_broadening at the logarithmic midpoint of Tmin and Tmax

    Args:
        Tmin (float): minimum temperature
        Tmax (float): maximum temperature

    Returns:
        float: Tref_broadening at the logarithmic midpoint of Tmin and Tmax
    """
    return np.exp((np.log(Tmax) + np.log(Tmin)) / 2.0)


def broadpar_getix(ngamma_ref, ngamma_ref_grid, n_Texp, n_Texp_grid):
    """get indices and contribution of broadpar

    Args:
        ngamma_ref: normalized half-width at reference
        ngamma_ref_grid: grid of normalized half-width at reference
        n_Texp: temperature exponent (n_Texp, n_air, etc)
        n_Texp_grid: grid of temperature exponent (n_Texp, n_air, etc)

    Returns:
        multi_index_lines
        multi_cont_lines
        uidx_lines
        neighbor_uidx
        multi_index_uniqgrid
        number of broadpar grid

    Examples:

        >>> multi_index_lines, multi_cont_lines, uidx_lines, neighbor_uidx, multi_index_uniqgrid, Ng = broadpar_getix(
        >>> ngamma_ref, ngamma_ref_grid, n_Texp, n_Texp_grid)
        >>> iline_interest = 1 # we wanna investiget this line
        >>> print(multi_index_lines[iline_interest]) # multi index from a line
        >>> print(multi_cont_lines[iline_interest]) # multi contribution from a line
        >>> print(uidx_lines[iline_interest]) # uniq index of a line
        >>> print(multi_index_uniqgrid[uniq_qr_interp_numpyindex]) # multi index from uniq_index
        >>> ui,uj,uk=neighbor_uidx[uniq_index, :] # neighbour uniq index
    """
    cont_ngamma_ref, index_ngamma_ref = npgetix(ngamma_ref, ngamma_ref_grid)
    cont_n_Texp, index_n_Texp = npgetix(n_Texp, n_Texp_grid)
    multi_index_lines = parallel_merge_grids(index_ngamma_ref, index_n_Texp)
    multi_cont_lines = parallel_merge_grids(cont_ngamma_ref, cont_n_Texp)
    uidx_lines, neighbor_indices, multi_index_uniqgrid = uniqidx_neibouring(
        multi_index_lines
    )

    status = check_multi_index_uniqgrid_shape(
        ngamma_ref_grid, n_Texp_grid, multi_index_uniqgrid
    )

    if status == 1:
        error_diagnositcs(status, multi_index_uniqgrid, ngamma_ref, ngamma_ref_grid)
    elif status == 2:
        error_diagnositcs(status, multi_index_uniqgrid, n_Texp, n_Texp_grid)

    ngrid_broadpar = len(multi_index_uniqgrid)

    return (
        multi_index_lines,
        multi_cont_lines,
        uidx_lines,
        neighbor_indices,
        multi_index_uniqgrid,
        ngrid_broadpar,
    )


def check_multi_index_uniqgrid_shape(
    ngamma_ref_grid, n_Texp_grid, multi_index_uniqgrid
):
    """checks the shape of multi_index_uniqgrid. See #586

    Args:
        ngamma_ref_grid (array): normalized half-width at reference grid
        n_Texp_grid (array): temperature exponent grid
        multi_index_uniqgrid (array): multi index of unique broadening parameter grid [nbroad,2]

    Returns:
        status (int): 0=pass, 1=ngamma_ref_grid error, 2=n_Texp_grid error

    """

    if np.max(multi_index_uniqgrid[:, 0]) >= len(ngamma_ref_grid):
        return 1
    elif np.max(multi_index_uniqgrid[:, 1]) >= len(n_Texp_grid):
        return 2

    return 0


def error_diagnositcs(status, multi_index_uniqgrid, val, val_grid):
    print("****** ERROR Diagnostics ******")
    valname = ["ngamma_ref_grid", "n_Texp_grid"]
    index = status - 1
    msg = (
        "max np.max(multi_index_uniqgrid[:,"
        + str(index)
        + "]) = "
        + str(np.max(multi_index_uniqgrid[:, index]))
        + " should be smaller than len("
        + valname[index]
        + ") = "
        + str(len(val_grid))
    )
    print(msg)

    msgtell = "If you see this error, please contact @HajimeKawahara via github ExoJAX page! (#586)"
    raise ValueError(msgtell)


def compute_dElower(T, interval_contrast=0.1):
    """compute a grid interval of Elower given the grid interval of line strength

    Args:
        T: temperature in Kelvin
        interval_contrast: putting c = grid_interval_line_strength, then, the contrast of line strength between the upper and lower of the grid becomes c-order of magnitude.

    Returns:
        Required dElower
    """
    return interval_contrast * np.log(10.0) * T / hcperk


def make_elower_grid(elower, dE):
    """compute E_lower grid given dE or interval_contrast of line strength

    Args:
        elower: E_lower
        dE: elower interval in cm-1

    Returns:
        grid of E_lower given interval_contrast

    """
    min_elower = np.min(elower)
    max_elower = np.max(elower)
    Ng_elower = int((max_elower - min_elower) / dE) + 2
    return min_elower + np.arange(Ng_elower) * dE


def generate_lbd(
    line_strength_ref,
    nu_lines,
    nu_grid,
    ngamma_ref,
    ngamma_ref_grid,
    n_Texp,
    n_Texp_grid,
    elower,
    elower_grid,
    Twt,
    Tref=Tref_original,
    diffmode=0,
    *,
    _line_map=None,
):
    """generate log-biased line shape density (LBD)

    Args:
        line_strength_ref: line strength at reference temperature 296K, Sij0
        nu_lines (_type_): _description_
        nu_grid (_type_): _description_
        ngamma_ref (_type_): _description_
        ngamma_ref_grid (_type_): normalized gamma at reference grid
        n_Texp (_type_):
        n_Texp_grid (_type_): normalized temperature exponent grid
        elower (_type_): _description_
        elower_grid (_type_): _description_
        Twt: temperature used for the weight coefficient computation
        Tref: reference temperature in Kelvin, default is 296.0 K
        diffmode (int): i-th Taylor expansion is used for the weight, default is 1.

    Notes:
        When len(ngamma_ref_grid) = 1 and len(n_Texp_grid) = 1, the single broadening parameter mode is applied.

    Returns:
        [jnp array]: the list of the n-th coeffs of line shape density (LBD)
        jnp.array: multi_index_uniqgrid (number of unique broadpar, 2)

    Examples:

        >>> lbd_coeff, multi_index_uniqgrid = generate_lbd(mdb.Sij0, mdb.nu_lines, nu_grid, ngamma_ref,
        >>>               ngamma_ref_grid, mdb.n_Texp, n_Texp_grid, mdb.elower,
        >>>               elower_grid, Twp)
        >>> ngamma_ref = ngamma_ref_grid[multi_index_uniqgrid[:,0]] # ngamma ref for the unique broad par
        >>> n_Texp = n_Texp_grid[multi_index_uniqgrid[:,0]] # temperature exponent for the unique broad par

    """
    _print_grids(0, ngamma_ref, ngamma_ref_grid)
    _print_grids(1, n_Texp, n_Texp_grid)

    cont_nu, index_nu = npgetix(nu_lines, nu_grid)
    single_broadening = _check_single_broadening(ngamma_ref_grid, n_Texp_grid)

    if single_broadening:
        multi_index_uniqgrid = jnp.array([[0, 0]])
        Ng_broadpar = 1
    else:
        (
            multi_index_lines,
            multi_cont_lines,
            uidx_bp,
            neighbor_uidx,
            multi_index_uniqgrid,
            Ng_broadpar,
        ) = broadpar_getix(ngamma_ref, ngamma_ref_grid, n_Texp, n_Texp_grid)

    # We extend the LBD grid to +1 along nu direction.
    # Ng_nu = len(nu_grid)
    Ng_nu_plus_one = len(nu_grid) + 1

    # We extend the LBD grid to +1 along elower direction. See Issue #273
    Ng_elower_plus_one = len(elower_grid) + 1

    coeff_elower, index_elower = lbd_coefficients(
        elower, elower_grid, Tref, Twt, diffmode
    )
    if _line_map is not None:
        strength = np.asarray(line_strength_ref, dtype=np.float64)
        if not np.isfinite(strength).all() or np.any(strength <= 0):
            raise ValueError("Retained line strengths must be finite and positive.")
        _line_map.update(
            strength=strength,
            nu_index=index_nu,
            nu_fraction=cont_nu,
            energy_index=index_elower,
            energy_weights=tuple(np.asarray(w) for w in coeff_elower[: diffmode + 1]),
            broadening=None if single_broadening else (
                uidx_bp, multi_cont_lines, neighbor_uidx
            ),
        )

    lbd_coeff = []
    for idiff in range(diffmode + 1):
        # The energy weights sum to one, so their derivatives sum to zero.
        sumz = 1.0 if idiff == 0 else 0.0
        lbd_diff = np.zeros(
            (Ng_nu_plus_one, Ng_broadpar, Ng_elower_plus_one), dtype=np.float64
        )

        if single_broadening:
            lbd_diff = npadd3D_direct1D(
                lbd_diff,
                line_strength_ref,
                cont_nu,
                index_nu,
                1.0,
                0,
                coeff_elower[idiff],
                index_elower,
                sumz=sumz,
            )
        else:
            lbd_diff = npadd3D_multi_index(
                lbd_diff,
                line_strength_ref,
                cont_nu,
                index_nu,
                coeff_elower[idiff],
                index_elower,
                uidx_bp,
                multi_cont_lines,
                neighbor_uidx,
                sumz=sumz,
            )
        if _line_map is not None:
            if not (np.isfinite(lbd_diff.min()) and np.isfinite(lbd_diff.max())):
                raise ValueError("Nonfinite line deposit in the retained LBD.")
            # convert_to_jnplog currently maps both zero and one to -inf.
            if idiff == 0 and np.any(lbd_diff[:-1, :, :-1] == 1.0):
                raise ValueError("Unit density is ambiguous in the stored log LBD.")
        if idiff == 0:
            lbd_diff = convert_to_jnplog(lbd_diff)
        else:
            lbd_diff = np.array(lbd_diff[:, :, 0:-1])

        lbd_coeff.append(lbd_diff[:-1, :, :])
        # [:-1,:,:] is to remove the mostright bin of nu direction (check Ng_nu_plus_one)

    lbd_coeff = np.array(lbd_coeff)

    return lbd_coeff, multi_index_uniqgrid


def _print_grids(index, val, val_grid):
    valname = ["ngamma_ref_grid", "n_Texp_grid"]
    print("max value of ", valname[index], ":", np.max(val))
    print("min value of ", valname[index], ":", np.min(val))
    print(valname[index], "grid :", val_grid)


def _check_single_broadening(ngamma_ref_grid, n_Texp_grid):
    """check if the single broadening parameter mode is applied

    Args:
        ngamma_ref_grid (_type_): normalized gamma at reference grid
        n_Texp_grid (_type_): normalized temperature exponent grid

    Returns:
        bool: single_broadening_parameter
    """
    if len(ngamma_ref_grid) == 1 and len(n_Texp_grid) == 1:
        print(
            "Single broadening parameter: ngamma_ref=",
            ngamma_ref_grid[0],
            "n_Texp=",
            n_Texp_grid[0],
        )
        single_broadening = True
    else:
        single_broadening = False
    return single_broadening


def convert_to_jnplog(lbd_nth):
    """compute log and convert to jnp

    Notes:
        This function is used to avoid an overflow when using FP32 in JAX

    Args:
        lbd_nth (ndarray): n-th coefficient (non-log) LBD

    Returns:
        jnp.array: log form of n-th coefficient LBD
    """
    logmin = -np.inf
    lbd_nth[lbd_nth > 0.0] = np.log(lbd_nth[lbd_nth > 0.0])
    lbd_nth[lbd_nth == 0.0] = logmin
    # Removing the extended grid of elower. See Issue #273
    lbd_nth = jnp.array(lbd_nth[:, :, 0:-1])
    return lbd_nth


def logf_bias(elower_in, T, Tref):
    """logarithm f bias function

    Args:
        elower_in: Elower in cm-1
        T: temperature for unbiasing in Kelvin
        Tref: reference temperature in Kelvin

    Returns:
        logarithm of bias f function

    """
    return -hcperk * elower_in * (1.0 / T - 1.0 / Tref)


def g_bias(nu_in, T, Tref):
    """
    Args:
        nu_in: wavenumber in cm-1
        T: temperature for unbiasing in Kelvin
        Tref: reference temperature in Kelvin

    Returns:
        bias g function

    """
    # return jnp.expm1(-hcperk*nu_in/T) / jnp.expm1(-hcperk*nu_in/Tref)
    return (1.0 - jnp.exp(-hcperk * nu_in / T)) / (
        1.0 - jnp.exp(-hcperk * nu_in / Tref)
    )


def unbiased_lsd_zeroth(lbd_zeroth, T, Tref, nu_grid, elower_grid, qt):
    """unbias the biased LSD

    Args:
        lbd_zeroth: the zeroth coeff of log-biased line shape density (LBD)
        T: temperature for unbiasing in Kelvin
        Tref: reference temperature in Kelvin
        nu_grid: wavenumber grid in cm-1
        elower_grid: Elower grid in cm-1
        qt: partition function ratio Q(T)/Q(Tref)

    Returns:
        LSD (0th), shape = (number_of_wavenumber_bin, number_of_broadening_parameters)

    """
    Slsd = jnp.sum(jnp.exp(logf_bias(elower_grid, T, Tref) + lbd_zeroth), axis=-1)
    return (Slsd.T * g_bias(nu_grid, T, Tref) / qt).T


def unbiased_lsd_first(lbd_coeff, T, Tref, Twt, nu_grid, elower_grid, qt):
    """unbias the biased LSD, first order

    Args:
        lbd_coeff: the zeroth/first coeff of log-biased line shape density (LBD)
        T: temperature for unbiasing in Kelvin
        Tref: reference temperature in Kelvin
        Twt: Temperature at the weight point
        nu_grid: wavenumber grid in cm-1
        elower_grid: Elower grid in cm-1
        qt: partition function ratio Q(T)/Q(Tref)

    Returns:
        LSD, shape = (number_of_wavenumber_bin, number_of_broadening_parameters)

    """
    lfb = logf_bias(elower_grid, T, Tref)
    unbiased_coeff = jnp.exp(lfb) * lbd_coeff[1] * (1.0 / T - 1.0 / Twt)  # f*w1
    ##if take log as lbd_coeff
    # dt = (1.0 / T - 1.0 / Twt)
    # logdt = jnp.log(dt)
    # unbiased_coeff = jnp.exp(lfb + lbd_coeff[1] + logdt)
    Slsd = jnp.sum(
        jnp.exp(lfb + lbd_coeff[0]) + unbiased_coeff, axis=-1
    )  # 0th term + sum_l[ f*w1(t-twt) ]
    return (Slsd.T * g_bias(nu_grid, T, Tref) / qt).T


def unbiased_lsd_second(lbd_coeff, T, Tref, Twt, nu_grid, elower_grid, qt):
    """unbias the biased LSD, second order

    Args:
        lbd_coeff: the zeroth/first/second coeff of log-biased line shape density (LBD)
        T: temperature for unbiasing in Kelvin
        Tref: reference temperature in Kelvin
        Twt: Temperature at the weight point
        nu_grid: wavenumber grid in cm-1
        elower_grid: Elower grid in cm-1
        qt: partition function ratio Q(T)/Q(Tref)

    Returns:
        LSD, shape = (number_of_wavenumber_bin, number_of_broadening_parameters)

    """
    lfb = logf_bias(elower_grid, T, Tref)
    dt = 1.0 / T - 1.0 / Twt
    unbiased_coeff = jnp.exp(lfb) * (lbd_coeff[1] * dt + 0.5 * lbd_coeff[2] * dt**2)
    ##if take log as lbd_coeff
    # logdt = jnp.log(dt)
    # unbiased_coeff = jnp.exp(lfb + lbd_coeff[1] + logdt)
    # + jnp.exp(lfb + lbd_coeff[1] + 2*logdt * jnp.log(0.5))
    Slsd = jnp.sum(jnp.exp(lfb + lbd_coeff[0]) + unbiased_coeff, axis=-1)
    return (Slsd.T * g_bias(nu_grid, T, Tref) / qt).T


def unbiased_ngamma_grid(
    T, P, ngamma_ref_grid, n_Texp_grid, multi_index_uniqgrid, Tref_broadening
):
    """compute unbiased ngamma grid

    Args:
        T: temperature in Kelvin
        P: pressure in bar
        ngamma_ref_grid : pressure broadening half width at Tref_broadening
        n_Texp_grid : temperature exponent at reference
        multi_index_uniqgrid: multi index of unique broadening parameter
        Tref_broadening: reference temperature in Kelvin for broadening

    Returns:
        pressure broadening half width at temperature T and pressure P

    Notes:
        It should be noted that the gamma is not affected by changing Tref.

    """
    ngamma_ref_g = ngamma_ref_grid[multi_index_uniqgrid[:, 0]]
    n_Texp_g = n_Texp_grid[multi_index_uniqgrid[:, 1]]
    return ngamma_ref_g * (T / Tref_broadening) ** (-n_Texp_g) * P
