"""Use OrthRAMP to find a missing absorber in Luhman 16B
=====================================================

Start with CO, H2O and CH4 in the model of ``luh16_write_spectrum.py``
(adapted from Yama et al., https://arxiv.org/abs/2511.23018). Exclude
23360-23373 Angstrom around the strongest HF feature from both ranking
and fitting. Compare the two extensions on those pixels without refitting.
Fixed T(P), bulk composition, gravity and independent pixel errors make
this a conditional model search. The scores do not give detection significance.

In examples/, install the standalone OrthRAMP package with
``python -m pip install -r requirements-orthramp.txt``.
Run ``python luh16_write_spectrum.py`` to prepare the four
PreMODIT caches and H2-H2 and H2-He CIA files. Export CO2 isotope 1
over 4262-4373 cm^-1 in HITRAN .par format from https://hitran.org/lbl/.
Then run ``python luh16_orthramp.py /path/to/CO2.par``.
The fitted parameters, responses and predictions go to
``results/luh16_orthramp/search.npz``.
"""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import jax
import jax.numpy as jnp
import numpy as np
from orthramp import orthramp
from scipy.optimize import least_squares

from exojax.database import MdbHitemp
from exojax.database.cia.api import CdbCIA
from exojax.opacity import OpaCIA, OpaPremodit
from exojax.postproc.response import ipgauss_sampling
from exojax.postproc.spin_rotation import convolve_rigid_rotation
from exojax.rt import ArtEmisPure
from exojax.utils.grids import velocity_grid, wavenumber_grid
from exojax.utils.instfunc import resolution_to_gaussian_std

HERE = Path(__file__).resolve().parent
CANDIDATES = ("HF", "CO2")


def search(model, initial, data, sigma, train):
    """Rank additions on the fitting pixels and check each with a nonlinear fit."""
    spectrum = jax.jit(model)
    jacobian = jax.jit(jax.jacfwd(model))
    n = len(initial)
    lower = np.r_[np.full(n, -np.inf), np.zeros(len(CANDIDATES))]

    def fit(start, active):
        # Inactive molecular abundances remain exactly zero.
        def full(x):
            params = np.zeros_like(lower)
            params[active] = x
            return params

        result = least_squares(
            lambda x: ((spectrum(full(x)) - data) / sigma)[train],
            start,
            jac=lambda x: (jacobian(full(x))[train][:, active] / sigma[train, None]),
            bounds=(lower[active], np.inf),
            x_scale="jac",
            ftol=1e-10,
        )
        if not result.success:
            raise RuntimeError(result.message)
        return full(result.x)

    # Project both proposed derivatives against the same fitted baseline.
    base = fit(initial, np.arange(n))
    residual = data - spectrum(base)
    jac = jacobian(base)
    stats = orthramp(
        residual[train], jac[train, :n], jac[train, n:], sigma[train], nonnegative=True
    )
    local = np.asarray(stats["delta_chi2"])
    best = CANDIDATES[local.argmax()] if local.max() > 0 else "none"
    chi2 = (residual / sigma) ** 2
    print(
        f"Baseline CO + H2O + CH4: {train.sum()} pixels, rank {stats['rank']}, "
        f"chi2 = {chi2[train].sum():.3f}"
    )
    print(f"Withheld: {(~train).sum()} pixels, chi2 = {chi2[~train].sum():.3f}")
    print(f"OrthRAMP proposes {best} (abundances in ppm by mass)")
    print(
        "Gas         q    eta        Z    ppm_loc  ppm_fit   dchi2_loc  dchi2_fit  dchi2_test"
    )
    # Check the local prediction by fitting each extended model separately.
    fits, predictions = [], []
    for i, name in enumerate(CANDIDATES):
        amplitude = stats["amplitude"][i]
        compensated = base[:n] - amplitude * stats["absorption"][:, i]
        refit = fit(np.r_[compensated, amplitude], np.r_[:n, n + i])
        prediction = spectrum(refit)
        gain = chi2 - ((data - prediction) / sigma) ** 2
        print(
            f"{name:4} {stats['q'][i]:8.2g} {stats['eta'][i]:6.3f} {stats['z'][i]:8.2f}"
            f" {amplitude:10.4f} {refit[n+i]:8.4f} {local[i]:11.3f}"
            f" {gain[train].sum():10.3f} {gain[~train].sum():11.3f}"
        )
        fits.append(refit)
        predictions.append(prediction)
    return dict(
        base=base,
        fits=np.array(fits),
        residual=residual,
        jacobian=jac,
        predictions=np.array(predictions),
        **stats,
    )


def observations():
    """Apply the same wavelength cuts as luh16_write_spectrum.py."""
    wave, flux, error = np.loadtxt(
        HERE / "luhman16b_spectra.csv", delimiter=",", skiprows=1, unpack=True
    )
    wave *= 1e4
    keep = (22880 < wave) & (wave < 23500)
    for lo, hi in [
        (22898, 22900.5),
        (23074.5, 23076),
        (23285, 23285.5),
        (23402.5, 23404),
    ]:
        keep &= (wave < lo) | (wave > hi)
    return wave[keep], flux[keep], error[keep]


def make_model(wave, co2_par, database, strict):
    """Precompute layer optical depths at fixed T(P), gravity and bulk composition."""
    grid, _, resolution = wavenumber_grid(
        wave.min() - 5, wave.max() + 5, 4500, unit="AA", xsmode="premodit"
    )
    art = ArtEmisPure(pressure_top=1e-4, pressure_btm=1e2, nlayer=101, nu_grid=grid)
    temperature = jnp.asarray(np.loadtxt(HERE / "tarr.dat"))
    p = np.loadtxt(HERE / "parameters.dat")
    gravity, vsini = 10 ** p[4], p[5]
    cloud, width, h2, he, rv, mmw, u1, u2 = p[10:]
    velocities = velocity_grid(resolution, 100.0)
    beta = resolution_to_gaussian_std(1e5)

    def optical_depth(opa, mmr):
        xs = opa.xsmatrix(temperature, art.pressure)
        return art.opacity_profile_xs(xs, mmr, opa.molmass, gravity)

    # Use linear ppm by mass for both new species. Ignore the supplied HF MMR.
    layers = []
    for name, mmr in zip(("CO", "H2O", "CH4", "HF"), [*p[:3], 1e-6]):
        opa = OpaPremodit.from_saved_opa(HERE / f"opa{name}.zarr", strict=strict)
        if not np.allclose(opa.nu_grid, grid, rtol=1e-12, atol=0):
            raise ValueError(f"Wrong wavenumber grid for {name}")
        layers.append(optical_depth(opa, mmr))

    # Use the HITEMP reader's local HITRAN-format parser. RADIS caches beside
    # the input file, so work on a temporary copy of the CO2 control list.
    with TemporaryDirectory() as tmp:
        path = copyfile(co2_par, Path(tmp) / "CO2.par")
        db = MdbHitemp(
            Path(tmp) / "CO2", grid, parfile=str(path), isotope=1, engine="pytables"
        )
        opa = OpaPremodit(
            db,
            grid,
            auto_trange=(210, 3500),
            broadening_resolution={"mode": "manual", "value": 1.0},
        )
        layers.append(optical_depth(opa, 1e-6))
    layers = jnp.stack(layers)

    cia = 0.0
    for pair, vmr in (("H2-H2", h2), ("H2-He", he)):
        cdb = CdbCIA(str(database / f"{pair}_2011.cia"), grid)
        logac = OpaCIA(cdb, grid).logacia_matrix(temperature)
        cia += art.opacity_profile_cia(logac, temperature, h2, vmr, mmw, gravity)

    def spectrum(x):
        # Three ln MMR offsets, log10 cloud pressure, RV, vsini, four ln norms.
        mix = jnp.concatenate([jnp.exp(x[:3]), x[10:]])
        height = (jnp.log10(art.pressure) - x[3]) / width
        dust = 500 * jnp.exp(-0.5 * height**2) / (jnp.sqrt(2 * jnp.pi) * width)
        dtau = cia + dust[:, None] + jnp.einsum("i,ijk->jk", mix, layers)
        chips = art.run(dtau, temperature).reshape(4, -1)
        normalized = chips / chips.mean(axis=1, keepdims=True) / jnp.exp(x[6:10, None])
        rotated = convolve_rigid_rotation(normalized.ravel(), velocities, x[5], u1, u2)
        return ipgauss_sampling(1e8 / wave, grid, rotated, beta, x[4], velocities)

    return spectrum, np.r_[np.zeros(3), cloud, rv, vsini, np.log(p[6:10])]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("co2_par", type=Path)
    parser.add_argument(
        "--database", type=Path, default=Path.home() / "data_mol/.database"
    )
    parser.add_argument(
        "--allow-version-mismatch",
        action="store_true",
        help="Allow PreMODIT caches saved by other ExoJAX versions (unsupported).",
    )
    args = parser.parse_args()
    if not args.co2_par.is_file():
        parser.error("Supply a local HITRAN-format CO2 line list.")
    jax.config.update("jax_enable_x64", True)
    wave, data, sigma = observations()
    model, initial = make_model(
        wave, args.co2_par, args.database, not args.allow_version_mismatch
    )
    train = (wave < 23360) | (wave > 23373)
    results = search(model, initial, data, sigma, train)
    output = HERE.parent / "results/luh16_orthramp"
    output.mkdir(parents=True, exist_ok=True)
    np.savez(
        output / "search.npz",
        wave=wave,
        data=data,
        sigma=sigma,
        train=train,
        candidates=CANDIDATES,
        **results,
    )


if __name__ == "__main__":
    main()
