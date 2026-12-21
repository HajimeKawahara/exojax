"""Predict the CO bandhead of Luhman 16A with and without line mixing.

Run ``python examples/luh16a_line_mixing.py DATABASE`` with ExoMol
CO/12C-16O/Li2015 and H2O/1H2-16O/POKAZATEL, their H2 broadening files,
and HITRAN H2-H2_2011.cia and H2-He_2011.cia in DATABASE. Use a fresh
CO cache with optional quantum states. The fits are conditional on the
temperature profile and on an illustrative exponential gap law. The
separate all-pixel fit includes the bandhead and cannot test prediction.
"""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import least_squares

from exojax.database import MdbExomol
from exojax.database.cia.api import CdbCIA
from exojax.database.core.broadening import doppler_sigma, gamma_exomol
from exojax.database.core.line_strength import line_strength
from exojax.opacity import OpaCIA, OpaPremodit
from exojax.opacity.line_mixing import delta_xsvector, meg_coupling
from exojax.postproc.response import ipgauss_sampling
from exojax.postproc.spin_rotation import convolve_rigid_rotation
from exojax.rt import ArtEmisPure
from exojax.test.emulate_spec import sample_emission_spectrum
from exojax.utils.constants import Tref_original
from exojax.utils.grids import velocity_grid, wavenumber_grid
from exojax.utils.instfunc import resolution_to_gaussian_std

SCALES = np.array([0.025, 0.05, 0.075, 0.1])


def co_group(mdb, first=40, last=65):
    """Index the active 2 <- 0 R branch in lower-J order across the turnover."""
    df = mdb.df[mdb.df_load_mask]
    keep = (
        (df.v_l == 0)
        & (df.v_u == 2)
        & (df.jupper == df.jlower + 1)
        & (df.jlower >= first)
        & (df.jlower <= last)
    ).values
    idx = np.flatnonzero(keep)
    idx = idx[np.argsort(mdb.jlower[idx])]
    ids = np.stack([df.i_upper.values, df.i_lower.values], axis=1)
    if (
        not np.array_equal(mdb.jlower[idx], np.arange(first, last + 1))
        or len(np.unique(ids[idx], axis=0)) != len(idx)
        or not np.array_equal(df.nu_lines.values, mdb.nu_lines)
    ):
        raise ValueError("Expected each CO transition exactly once in the active list.")
    return idx


def correction(grid, mdb, idx, temperature, pressure, f, workers=1, order=32):
    """Return a signed cross section correction at fixed T(P)."""
    centers = jnp.asarray(mdb.nu_lines[idx])
    energy = jnp.asarray(mdb.elower[idx])
    weights = 2 * mdb.jlower[idx] + 1  # lower degeneracy of 12C-16O

    @jax.jit
    def layer(T, P):
        strength = line_strength(
            T,
            mdb.logsij0[idx],
            centers,
            energy,
            mdb.qr_interp(T, Tref_original),
            Tref_original,
        )
        gamma = gamma_exomol(P, T, mdb.n_Texp[idx], mdb.alpha_ref[idx])
        # Use the H2 width law as a trial rate scale, with no measured rates assumed.
        a1 = f * 0.0688 * (Tref_original / T) ** 0.65
        coupling = meg_coupling(T, P, energy, weights, a1)
        return delta_xsvector(
            grid,
            centers,
            jnp.sqrt(strength),
            doppler_sigma(centers, T, mdb.molmass),
            gamma,
            coupling,
            order=order,
        )

    with ThreadPoolExecutor(workers) as pool:
        rows = pool.map(lambda t, p: np.asarray(layer(t, p)), temperature, pressure)
        result = np.stack(list(rows))
    if not np.isfinite(result).all():
        raise ValueError("Invalid relaxation matrix or line data.")
    return result


def atmosphere(grid):
    art = ArtEmisPure(pressure_top=1e-4, pressure_btm=1e2, nlayer=40, nu_grid=grid)
    return art, 1293.0 * art.pressure**0.098


def load_co(database, grid):
    return MdbExomol(
        str(database / "CO/12C-16O/Li2015"),
        grid,
        gpu_transfer=False,
        optional_quantum_states=True,
        inherit_dataframe=True,
        broadf_download=False,
    )


def background(database, grid, art, temperature, co):
    """Independent line cross sections and CIA optical depth at log g = 5."""

    def lines(mdb):
        opa = OpaPremodit(
            mdb,
            grid,
            auto_trange=(500.0, 2100.0),
            diffmode=1,
            broadening_resolution={"mode": "manual", "value": 0.2},
        )
        return opa.xsmatrix(temperature, art.pressure)

    water = MdbExomol(
        str(database / "H2O/1H2-16O/POKAZATEL"),
        grid,
        gpu_transfer=False,
        broadf_download=False,
        crit=1e-29,
        Ttyp=1800.0,
    )
    cia = 0.0
    for pair, vmr in (("H2-H2", 6 / 7), ("H2-He", 1 / 7)):
        cdb = CdbCIA(str(database / f"{pair}_2011.cia"), grid)
        logac = OpaCIA(cdb, grid).logacia_matrix(temperature)
        cia += art.opacity_profile_cia(logac, temperature, 6 / 7, vmr, 2.3, 1e5)
    return lines(co), lines(water), cia


def fit(grid, resolution, art, temperature, xs_co, xs_water, cia, table):
    """Fit both models outside the guarded window and predict its flux."""
    nu, flux, err, *_ = sample_emission_spectrum(noise=None)
    train = (nu < 4357) | (nu > 4363)
    test = (nu >= 4358) & (nu <= 4362)
    velocity = velocity_grid(resolution, 45.0)
    beta = resolution_to_gaussian_std(1e5)
    # Interpolate only the correction in f. There is no constant term so
    # f = 0 returns the original PreMODIT calculation exactly.
    powers = np.arange(1, len(SCALES) + 1)
    matrix = (SCALES[:, None] / SCALES[-1]) ** powers
    coeff = np.linalg.solve(matrix, table.reshape(len(SCALES), -1)).reshape(table.shape)

    def spectrum(x, delta):
        co, water, logg, rv, vsini, norm, slope = x
        xs = 10**co * (xs_co + delta) + 10**water * xs_water
        dtau = art.opacity_profile_xs(xs, 1.0, 2.3, 10**logg) + cia * 10 ** (5 - logg)
        emitted = art.run(dtau, temperature)
        rotated = convolve_rigid_rotation(emitted, velocity, vsini)
        sampled = ipgauss_sampling(nu, grid, rotated, beta, rv, velocity)
        return sampled / jnp.mean(sampled[train]) * (norm + slope * (nu - 4360) / 12)

    def model(x):
        delta = jnp.einsum("i,ijk->jk", (x[-1] / SCALES[-1]) ** powers, coeff)
        return spectrum(x[:-1], delta)

    predict = jax.jit(model)
    jac = jax.jit(jax.jacfwd(model))
    lower = [-5, -5, 4, 24, 10, 0.7, -0.2, 0.0]
    upper = [-2, -2, 6, 32, 22, 1.3, 0.2, SCALES[-1]]

    def optimize(x0, mask, fixed=None):
        n = len(x0)

        def params(x):
            return x if fixed is None else np.r_[x, fixed]

        result = least_squares(
            lambda x: ((np.asarray(predict(params(x))) - flux) / err)[mask],
            x0,
            jac=lambda x: (np.asarray(jac(params(x)))[:, :n] / err[:, None])[mask],
            bounds=(lower[:n], upper[:n]),
            x_scale="jac",
            ftol=1e-11,
            xtol=1e-11,
        )
        if not result.success:
            raise RuntimeError(result.message)
        return params(result.x), result.active_mask[-1]

    def compare(mask):
        start = [-2.83, -3.06, 4.9, 28.1, 16.2, flux[mask].mean(), 0.0]
        base, _ = optimize(start, mask, fixed=0.0)
        mixed, bound = optimize(np.r_[base[:-1], SCALES[0]], mask)
        if bound == -1:
            # The nested models coincide here. Avoid scoring optimizer roundoff.
            mixed = base.copy()
        elif bound == 1:
            mixed, _ = optimize(mixed[:-1], mask, fixed=SCALES[-1])
        return base, mixed

    base, mixed = compare(train)
    # Profile the other parameters at the direct solves on the fit pixels.
    profile = np.stack([optimize(base[:-1], train, fixed=f)[0] for f in SCALES])
    all_base, all_mixed = compare(np.ones_like(train))
    return dict(
        nu=nu,
        flux=flux,
        error=err,
        train=train,
        test=test,
        base=base,
        mixed=mixed,
        profile=profile,
        trials=np.stack([predict(x) for x in profile]),
        all_base=all_base,
        all_mixed=all_mixed,
        all_independent=np.asarray(predict(all_base)),
        all_interpolated=np.asarray(predict(all_mixed)),
        independent=np.asarray(predict(base)),
        interpolated=np.asarray(predict(mixed)),
    ), jax.jit(spectrum)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("luh16a_line_mixing.npz"))
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    grid, _, resolution = wavenumber_grid(4342.0, 4376.0, 16384, xsmode="premodit")
    art, temperature = atmosphere(grid)
    co = load_co(args.database, grid)
    idx = co_group(co)
    xs_co, xs_water, cia = background(args.database, grid, art, temperature, co)

    def direct(f):
        delta = correction(grid, co, idx, temperature, art.pressure, f, args.workers)
        if np.min(xs_co + delta) < 0:
            raise ValueError(
                "Negative corrected CO opacity. Check the grid and coupling."
            )
        return delta

    table = np.stack([direct(f) for f in SCALES])
    result, spectrum = fit(
        grid, resolution, art, temperature, xs_co, xs_water, cia, table
    )
    # Score the direct solutions. The endpoints are already available.
    error = result["error"]
    print("log10 VMR(CO), log10 VMR(H2O), log g, RV, vsini, norm, slope, f")
    for prefix in ("", "all_"):
        x = result[prefix + "mixed"]
        if x[-1] == 0:
            delta = np.zeros_like(xs_co)
        elif x[-1] == SCALES[-1]:
            delta = table[-1]
        else:
            delta = direct(x[-1])
        prediction = np.asarray(spectrum(x[:-1], delta))
        result[prefix + "prediction"] = prediction
        print(prefix + "independent", result[prefix + "base"])
        print(prefix + "mixed", x)
        difference = (prediction - result[prefix + "interpolated"]) / error
        print("Max interpolation error in pixel sigma", np.max(np.abs(difference)))
    train = result["train"]
    for params, trial in zip(result["profile"], result["trials"]):
        residual = ((result["flux"] - trial) / error)[train]
        print("Fixed f", params[-1], "fit chi-square", residual @ residual)
    for label in ("train", "test", "all"):
        mask = result[label] if label != "all" else np.ones_like(train)
        prefix = "all_" if label == "all" else ""
        chi2 = [
            np.sum(((result["flux"] - result[prefix + key]) / error)[mask] ** 2)
            for key in ("independent", "prediction")
        ]
        print(label, mask.sum(), "chi-square", *chi2, "reduction", chi2[0] - chi2[1])
    np.savez(args.output, **result)


if __name__ == "__main__":
    main()
