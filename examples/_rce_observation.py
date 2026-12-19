"""Flux conversion and pixel binning for synthetic emission spectra."""

import jax.numpy as jnp


def pixel_flux_ratio(weights, planet_fnu, star_fnu, area_ratio):
    """Return dimensionless Fp/Fstar as area ratio times pixel Fnu sum ratio.

    Inputs are one surface flux density per input pixel, in matching units.
    Evaluate both spectra at the diagnostic wavelengths before calling. Fluxes
    must be finite and stellar bin sums positive; physical validity is the
    forward model's responsibility. ``weights`` must contain nonempty bins.
    The same ratio applies to two spectra per cm^-1 because their common
    conversion to per Hz cancels. Convert F_lambda explicitly before binning.
    """
    weights = jnp.asarray(weights)
    planet_fnu, star_fnu = jnp.asarray(planet_fnu), jnp.asarray(star_fnu)
    if (weights.ndim != 2 or planet_fnu.shape != (weights.shape[1],)
            or star_fnu.shape != planet_fnu.shape or jnp.ndim(area_ratio) != 0):
        raise ValueError("expected (bin, pixel) weights, pixel spectra and scalar area_ratio")
    return area_ratio * (weights @ planet_fnu) / (weights @ star_fnu)


def flambda_to_fnu(wavelength_um, flux_lambda, *, per_wavelength="um"):
    """Convert F_lambda per specified length unit to Fnu per Hz, using JAX.

    Wavelengths are always in micrometers. Energy, area and time units are
    unchanged. For example, erg/s/cm^2/um becomes erg/s/cm^2/Hz. The keyword
    (``um``, ``nm``, ``angstrom``, ``cm`` or ``m``) is static under JIT.
    """
    length_cm = {"um": 1e-4, "nm": 1e-7, "angstrom": 1e-8, "cm": 1.0, "m": 100.0}
    if per_wavelength not in length_cm:
        raise ValueError("unsupported F_lambda wavelength unit")
    wavelength_cm = jnp.asarray(wavelength_um) * 1e-4
    return jnp.asarray(flux_lambda) * wavelength_cm**2 / (2.99792458e10 * length_cm[per_wavelength])
