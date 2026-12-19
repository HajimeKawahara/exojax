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
    signals = np.column_stack([flux[use] - base, extended - base]) / sigma[use, None]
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

    ink, without, with_gas = "#1b3149", "#bb501c", "#00796f"
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.5))
    fig.subplots_adjust(
        left=0.084, right=0.977, top=0.743, bottom=0.156, wspace=0.20, hspace=0.53
    )
    fig.text(
        0.035,
        0.931,
        "Which model fits the Luhman 16B data better?",
        fontsize=18,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.036,
        0.874,
        "Compare both lines with the dots. A lower χ² means a closer match across the whole window.",
        fontsize=12,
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
            before = obs @ obs
            change = abs(100 * gain / before)
            direction = "lower" if gain > 0 else "higher"
            ax.set_title(
                f"{label}   {c:,.1f} Å",
                loc="left",
                size=12,
                weight="bold",
                color=ink,
                pad=10,
            )
            ax.set_title(
                f"χ² {change:.0f}% {direction}",
                loc="right",
                size=11,
                weight="bold",
                color=with_gas if gain > 0 else without,
                pad=10,
            )
            ax.axhline(
                0, color=without, lw=2, ls="--", label="Without the molecule (baseline)"
            )
            ax.plot(x, model, color=with_gas, lw=2.5, label="With the molecule")
            ax.plot(x, obs, ".", color=ink, ms=5, alpha=0.85, label="CRIRES data")
            ax.set_xlim(c - 5, c + 5)
            ax.set_xticks(int(c) + np.arange(-4, 5, 2))
            ax.ticklabel_format(style="plain", axis="x", useOffset=False)
            ax.tick_params(colors=ink, labelsize=9.8, length=2.7)
            ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))
            ax.grid(axis="y", color="#dfe6ef", lw=0.7)
            ax.set_axisbelow(True)
            ax.spines[["right", "top"]].set_visible(False)
            ax.spines[["bottom", "left"]].set_color("#97a6b4")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.52, 0.859),
        ncol=3,
        frameon=False,
        fontsize=12,
        handlelength=2.8,
        labelcolor=ink,
        markerscale=1.4,
    )
    fig.supylabel(
        "Flux difference from baseline (σ)", x=0.014, y=0.455, fontsize=12, color=ink
    )
    fig.text(
        0.53, 0.087, "Observed wavelength (Å)", fontsize=12, color=ink, ha="center"
    )
    fig.text(
        0.5,
        0.026,
        "Each row uses fits outside all three windows. We removed local continuum and wavelength shifts from the comparison.",
        fontsize=10.4,
        color=ink,
        ha="center",
    )
    fig.savefig(Path(__file__).with_suffix(".png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
