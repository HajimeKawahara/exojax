"""Rank HF and NH3 windows from reference responses, then check held-out fits."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from exojax.utils.orthramp_windows import select_orthramp_windows

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "mceg/evidence/orthramp"


def calibration(wave, baseline, rv, sigma):
    """Whiten the local continuum and wavelength derivatives."""
    t = (wave - wave.mean()) / np.ptp(wave)
    return (
        np.column_stack([baseline, baseline * t, rv, baseline * t * t]) / sigma[:, None]
    )


def select(wave, sigma, reference):
    """Use model derivatives and uncertainties only."""
    response, baseline, rv = reference.T
    return select_orthramp_windows(
        wave,
        response,
        np.arange(22880, 23454, 0.5),
        half_width=5,
        count=3,
        guard=3,
        max_gap=0.2,
        nuisance=calibration(wave, baseline, rv, sigma),
    )


def shapes(wave, flux, sigma, predictions, center, half_width):
    """Project both shapes off the same calibration span from the training fit."""
    use = abs(wave - center) <= half_width
    x = wave[use]
    selected = abs(predictions[:, 0] - center) <= half_width
    test, base, extended, rv = predictions[selected].T
    np.testing.assert_array_equal(test, x)
    modes = calibration(x, base, rv, sigma[use])
    signals = np.column_stack([base - flux[use], base - extended]) / sigma[use, None]
    obs, model = (signals - modes @ np.linalg.lstsq(modes, signals, rcond=None)[0]).T
    gain = obs @ obs - (obs - model) @ (obs - model)
    return x, obs, model, gain


def main():
    wavelength, flux, error = np.loadtxt(
        ROOT / "examples/luhman16b_spectra.csv", delimiter=",", skiprows=1, unpack=True
    )
    wavelength = np.round(wavelength * 1e4, 3)
    checks = np.genfromtxt(
        EVIDENCE / "diagnostic_windows.csv",
        delimiter=",",
        names=True,
        dtype=None,
        encoding="utf-8",
    )
    with np.load(EVIDENCE / "window_models.npz") as archive:
        w = archive["wave_A"]
        idx = np.searchsorted(wavelength, w)
        np.testing.assert_array_equal(wavelength[idx], w)
        s = error[idx]
        choices = {
            gas: select(w, s, archive[f"{gas}_reference"]) for gas in ("HF", "NH3")
        }
        predictions = {gas: archive[f"{gas}_predictions"] for gas in choices}

    fig, axes = plt.subplots(2, 3, figsize=(11.8, 6.2))
    fig.subplots_adjust(
        left=0.087, right=0.975, top=0.79, bottom=0.13, wspace=0.18, hspace=0.54
    )
    ink, accent = "#253951", "#008279"
    fig.text(
        0.025,
        0.938,
        "Do the other wavelengths predict the absorption pattern?",
        fontsize=17,
        weight="bold",
        color=ink,
    )
    for i, (gas, label) in enumerate([("HF", "HF"), ("NH3", "NH₃")]):
        centers, information = choices[gas]
        rows = checks[checks["gas"] == gas]
        np.testing.assert_array_equal(centers, rows["center_A"])
        np.testing.assert_allclose(
            information, rows["information_per_ppm_squared"], rtol=1e-8
        )
        for ax, c, row in zip(axes[i], centers, rows, strict=True):
            rank = row["rank"]
            profiles = {
                width: shapes(w, flux[idx], s, predictions[gas], c, width / 2)
                for width in (8, 10, 12)
            }
            for width, (_, _, _, gain) in profiles.items():
                np.testing.assert_allclose(
                    gain, row[f"gain_{width}A"], atol=1e-4, rtol=0
                )
            x, obs, model, gain = profiles[10]
            np.testing.assert_equal(len(x), row["n_pixels"])
            print(f"{gas} rank {rank}, {c:.1f} Å, projected delta chi2 = {gain:+.1f}")
            ax.set_title(
                f"{label}   ·   Rank {rank}      Δχ² = {gain:+,.1f}",
                size=11,
                loc="left",
                weight="bold",
                color=ink,
                pad=7,
            )
            ax.axhline(0, color="#90a1ad", lw=0.8)
            ax.plot(x, obs, ".", color=ink, ms=4.7, alpha=0.85, label="CRIRES residual")
            ax.plot(
                x,
                model,
                color=accent,
                lw=2.4,
                label="Prediction from the remaining wavelengths",
            )
            ax.set_xlim(c - 5, c + 5)
            ax.set_xticks(int(c) + np.arange(-4, 5, 2))
            ax.ticklabel_format(style="plain", axis="x", useOffset=False)
            ax.tick_params(colors=ink, labelsize=9, length=2.7)
            ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))
            ax.grid(axis="y", color="#e2eaf0", lw=0.7)
            ax.set_axisbelow(True)
            ax.spines[["right", "top"]].set_visible(False)
            for side in ("bottom", "left"):
                ax.spines[side].set_color("#90a1ad")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.01, 0.926),
        ncol=2,
        frameon=False,
        fontsize=11,
        labelcolor=ink,
        markerscale=1.5,
    )
    fig.text(
        0.022,
        0.45,
        "Projected absorption (pixel σ)",
        fontsize=11,
        color=ink,
        rotation=90,
        va="center",
    )
    fig.text(
        0.54, 0.058, "Observed wavelength (Å)", fontsize=11, color=ink, ha="center"
    )
    fig.text(
        0.54,
        0.012,
        "Both models are fit outside all three windows in each row. Local continuum and wavelength shifts are projected out.",
        color="#486078",
        ha="center",
        fontsize=10,
    )
    fig.savefig(Path(__file__).with_suffix(".png"), dpi=154)
    plt.close(fig)


if __name__ == "__main__":
    main()
