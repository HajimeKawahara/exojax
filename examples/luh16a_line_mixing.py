"""Compare two CO bandhead models on Luhman 16A, CRIRES detector 1.

Adapt the power-law ExoMol CO case of Yama et al. (2026), Tables 1 and 2,
https://arxiv.org/abs/2511.23018. Fix T(P) to the published median and
optimize the posterior on this chip. The trial transfer scale f has no
laboratory calibration. The separate whole-chip fits include the bandhead.

Run python examples/luh16a_line_mixing.py DATABASE with ExoMol Li2015 CO
(include optional quantum states), POKAZATEL water, Coxon-Hajig HF, their
H2 widths and HITRAN H2-H2_2011.cia and H2-He_2011.cia in DATABASE. Supply
the MM methane PreMODIT cache built by examples/luh16_write_spectrum.py.
"""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import solve_triangular
from scipy.optimize import minimize

from exojax.database import MdbExomol, molinfo
from exojax.database.cia.api import CdbCIA
from exojax.database.core.broadening import doppler_sigma, gamma_exomol
from exojax.database.core.line_strength import line_strength
from exojax.opacity import OpaCIA, OpaDirect, OpaPremodit
from exojax.opacity.line_mixing import delta_xsvector, meg_coupling
from exojax.postproc.limb_darkening import ld_kipping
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


def load_co(database, grid):
    return MdbExomol(
        str(database / "CO/12C-16O/Li2015"),
        grid,
        gpu_transfer=False,
        optional_quantum_states=True,
        inherit_dataframe=True,
        broadf_download=False,
    )


def background(database, grid, art, temperature, co, methane):
    """Line cross sections and CIA at unit abundances, unit mass and log g = 5."""

    def lines(mdb):
        opa = OpaPremodit(
            mdb,
            grid,
            auto_trange=(450.0, 2200.0),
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
    hf = MdbExomol(
        str(database / "HF/1H-19F/Coxon-Hajig"),
        grid,
        gpu_transfer=False,
        broadf_download=False,
        elower_max=2e4,
    )
    # Require coverage of the sampled chip including Doppler and rotation margins.
    nu, _, _ = observations()
    if methane.nu_grid[0] > nu.min() - 0.5 or methane.nu_grid[-1] < nu.max() + 0.9:
        raise ValueError("The methane cache needs to cover the padded detector.")
    # Small negative Fourier sidelobes occur in the low-pressure methane cache.
    ch4 = np.maximum(methane.xsmatrix(temperature, art.pressure), 0)
    ch4 = np.stack([np.interp(grid, methane.nu_grid, row) for row in ch4])
    xs = np.stack(
        [
            lines(co),
            lines(water),
            ch4,
            OpaDirect(hf, grid).xsmatrix(temperature, art.pressure),
        ]
    )
    masses = np.array(
        [
            co.molmass,
            water.molmass,
            methane.molmass,
            hf.molmass,
            molinfo.molmass_isotope("H2"),
            molinfo.molmass_isotope("He", db_HIT=False),
        ]
    )
    cia = []
    for pair in ("H2-H2", "H2-He"):
        cdb = CdbCIA(str(database / f"{pair}_2011.cia"), grid)
        logac = OpaCIA(cdb, grid).logacia_matrix(temperature)
        cia.append(art.opacity_profile_cia(logac, temperature, 1.0, 1.0, 1.0, 1e5))
    return xs, np.stack(cia), masses


def observations():
    """Chip 1 of the bundled Luhman 16A data with the cuts in luh16_write_spectrum."""
    nu, flux, error, *_ = sample_emission_spectrum(noise=None)
    wave = 1e8 / nu
    keep = (wave > 22880) & ((wave < 22898) | (wave > 22900.5))
    return nu[keep], flux[keep], error[keep]


def gp_deviance(residual, wave, error, noise):
    """Twice the negative log likelihood with the RBF covariance of Eqs. 11–13."""
    variance, length = 10**noise
    distance = (wave[:, None] - wave[None, :]) / length
    cov = variance * jnp.exp(-0.5 * distance**2) + jnp.diag(error**2)
    chol = jnp.linalg.cholesky(cov)
    z = solve_triangular(chol, residual, lower=True)
    return z @ z + 2 * jnp.log(jnp.diag(chol)).sum() + len(z) * jnp.log(2 * jnp.pi)


def fit(grid, resolution, art, temperature, lines, cia, table, masses):
    """Fit the two physical spectra on identical pixels, with independent GP fits."""
    nu, flux, error = observations()
    train = (nu < 4357) | (nu > 4363)
    test = (nu >= 4358) & (nu <= 4362)
    velocity = velocity_grid(resolution, 45.0)
    beta = resolution_to_gaussian_std(1e5)
    # Interpolate only Delta sigma in f, including an exact zero intercept.
    powers = np.arange(1, len(SCALES) + 1)
    matrix = (SCALES[:, None] / SCALES[-1]) ** powers
    coeff = np.linalg.solve(matrix, table.reshape(len(SCALES), -1)).reshape(table.shape)
    bulk = np.array([0.74, 0.25]) / masses[-2:]
    bulk = bulk / bulk.sum()

    def spectrum(x, delta):
        logg, rv, vsini, log_pc, q1, q2, norm = x[4:11]
        vmr = 10 ** x[:4]
        h2, he = (1 - vmr.sum()) * bulk
        mmw = vmr @ masses[:4] + h2 * masses[4] + he * masses[5]
        xs = jnp.einsum("i,ijk->jk", vmr, lines) + vmr[0] * delta
        dtau = art.opacity_profile_xs(xs, 1.0, mmw, 10**logg)
        dtau += (h2 * cia[0] + he * cia[1]) * h2 * 10 ** (5 - logg) / mmw
        # Gaussian cloud optical depth per layer (Eq. 6).
        height = (jnp.log10(art.pressure) - log_pc) / 0.3
        cloud = 500 * jnp.exp(-0.5 * height**2) / (jnp.sqrt(2 * jnp.pi) * 0.3)
        emitted = art.run(dtau + cloud[:, None], temperature)
        rotated = convolve_rigid_rotation(emitted, velocity, vsini, *ld_kipping(q1, q2))
        sampled = ipgauss_sampling(nu, grid, rotated, beta, rv, velocity)
        # Only the model enters the detector mean (Eq. 8).
        return sampled / (norm * sampled.mean())

    def model(x):
        delta = jnp.einsum("i,ijk->jk", (x[-1] / SCALES[-1]) ** powers, coeff)
        return spectrum(x, delta)

    # Tables 1 and 2. Each row gives two starts, an optimizer scale and bounds.
    # fmt: off
    start, other, step, lower, upper = np.array([
        [-3.20, -3.20, 0.02,  -6, -1],  # log10 VMRs of CO, H2O, CH4 and HF
        [-3.47, -3.47, 0.02,  -6, -1],
        [-5.17, -5.17, 0.15,  -6, -1],
        [-7.27, -7.27, 0.20, -10, -5],
        [ 4.93,  4.93, 0.03, 4.66, 5.20],  # log g
        [28.13, 28.13, 0.10,   20, 30],    # RV
        [16.21, 17.80, 0.30,   10, 20],    # v sin i
        [ 1.66,  1.60, 0.02,   -2,  2],    # log Pc
        [ 0.82,  0.60, 0.15, 1e-8,  1],    # q1, q2
        [ 0.43,  0.60, 0.15,    0,  1],
        [ 1.14,  1.10, 0.001,   1,  1.2],  # A1
        [-3.96, -4.10, 0.04, -4.5,  2],    # log GP variance
        [-1.27, -0.68, 0.07, -1.5,  0.5],  # log GP length in Angstrom
        [ 0.00, 0.075, 0.03,    0, SCALES[-1]],  # f
    ]).T
    # fmt: on
    bounds = np.column_stack(((lower - start) / step, (upper - start) / step))
    predict = jax.jit(model)
    result = dict(
        nu=nu, wavelength_um=1e4 / nu, flux=flux, error=error, train=train, test=test
    )
    for prefix, mask in (("", train), ("all_", np.ones_like(train))):

        def objective(z):
            x = start + step * z
            r = (flux - model(x))[mask]
            prior = ((x[4] - 4.93) / 0.09) ** 2
            return 0.5 * (gp_deviance(r, 1e8 / nu[mask], error[mask], x[11:13]) + prior)

        loss = jax.jit(jax.value_and_grad(objective))

        def optimize(initial, fixed):
            limits = bounds.copy()
            if fixed:
                limits[-1] = 0
            opt = minimize(
                loss,
                (initial - start) / step,
                jac=True,
                bounds=limits,
                method="L-BFGS-B",
                options={"ftol": 1e-12, "maxls": 40},
            )
            if not opt.success:
                raise RuntimeError(opt.message)
            return opt

        base_fit = min(
            optimize(start, True), optimize(other, True), key=lambda r: r.fun
        )
        base = start + step * base_fit.x
        warm = np.r_[base[:-1], SCALES[0]]
        # The independent optimum is an admissible f = 0 solution.
        best = min(
            base_fit, optimize(warm, False), optimize(other, False), key=lambda r: r.fun
        )
        mixed = start + step * best.x
        print(prefix + "independent", base)
        print(prefix + "mixed", mixed)
        result[prefix + "base"] = base
        result[prefix + "mixed"] = mixed
        result[prefix + "independent"] = np.asarray(predict(base))
        result[prefix + "interpolated"] = np.asarray(predict(mixed))
    return result, jax.jit(spectrum)


def score(result):
    """Score the physical spectra with the fitted noise models, keeping the log determinant."""
    train, test = result["train"], result["test"]
    for label, mask in (("train", train), ("test", test), ("all", np.ones_like(train))):
        prefix = "all_" if label == "all" else ""
        wave = 1e8 / result["nu"]
        error = result["error"]
        scores = []
        for model, params in (("independent", "base"), ("prediction", "mixed")):
            r = result["flux"] - result[prefix + model]
            noise = result[prefix + params][11:13]

            def dev(keep):
                return float(gp_deviance(r[keep], wave[keep], error[keep], noise))

            # p(test | train) = p(test, train) / p(train), excluding the guards.
            value = dev(train | test) - dev(train) if label == "test" else dev(mask)
            scores.append(value)
            print(
                label,
                model,
                "log L",
                -0.5 * value,
                "flux RMS",
                np.sqrt(np.mean(r[mask] ** 2)),
            )
        print(label, mask.sum(), "twice the log likelihood gain", scores[0] - scores[1])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument(
        "--methane", type=Path, default=Path(__file__).with_name("opaCH4.zarr")
    )
    parser.add_argument(
        "--allow-version-mismatch",
        action="store_true",
        help="Allow a methane cache from another ExoJAX version.",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--output",
        type=Path,
        help="Optionally save the fit arrays for plotting or rescoring (.npz).",
    )
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    grid, _, resolution = wavenumber_grid(4345.0, 4373.0, 8192, xsmode="premodit")
    art = ArtEmisPure(pressure_top=1e-4, pressure_btm=1e2, nlayer=101, nu_grid=grid)
    temperature = 1293.0 * art.pressure**0.109
    co = load_co(args.database, grid)
    idx = co_group(co)
    methane = OpaPremodit.from_saved_opa(
        args.methane, strict=not args.allow_version_mismatch
    )
    lines, cia, masses = background(args.database, grid, art, temperature, co, methane)
    del methane

    def direct(f):
        print("Direct CO correction at f =", f)
        delta = correction(grid, co, idx, temperature, art.pressure, f, args.workers)
        if np.min(lines[0] + delta) < 0:
            raise ValueError(
                "Negative corrected CO opacity. Check the grid and coupling."
            )
        return delta

    table = np.stack([direct(f) for f in SCALES])
    print(
        "log10 VMR (CO, water, methane, HF), log g, RV, vsini, log Pc, q1, q2, A1, log GP variance, log GP length, f"
    )
    result, spectrum = fit(
        grid, resolution, art, temperature, lines, cia, table, masses
    )
    # Score the direct solves, reusing the tabulated endpoints.
    for prefix in ("", "all_"):
        x = result[prefix + "mixed"]
        if x[-1] == 0:
            delta = np.zeros_like(lines[0])
        elif x[-1] == SCALES[-1]:
            delta = table[-1]
        else:
            delta = direct(x[-1])
        prediction = np.asarray(spectrum(x, delta))
        result[prefix + "prediction"] = prediction
        difference = (prediction - result[prefix + "interpolated"]) / result["error"]
        print("Max interpolation error in pixel sigma", np.max(np.abs(difference)))
    score(result)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.output, **result)


if __name__ == "__main__":
    main()
