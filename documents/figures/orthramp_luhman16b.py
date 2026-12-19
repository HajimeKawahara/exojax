"""Check both held-out NH3 predictions and plot them against the CRIRES data."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "mceg/evidence/orthramp"


def main():
    wave, flux, error = np.loadtxt(
        ROOT / "examples/luhman16b_spectra.csv", delimiter=",", skiprows=1, unpack=True
    )
    wave = np.round(wave * 1e4, 3)  # Recorded precision in Angstrom.
    test, base, extended = np.loadtxt(
        EVIDENCE / "nh3_windows.csv", delimiter=",", skiprows=1, unpack=True
    )
    checks = np.genfromtxt(
        EVIDENCE / "shapes.csv", delimiter=",", names=True, dtype=None, encoding="utf-8"
    )
    joint = checks[checks["holdout"] == "joint"]
    use = np.any(abs(wave[:, None] - joint["wave_A"]) <= 5, axis=1)
    np.testing.assert_array_equal(wave[use], test)
    data, sigma = flux[use], error[use]
    gains = ((data - base) / sigma) ** 2 - ((data - extended) / sigma) ** 2

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(10, 4.8),
        sharex="col",
        gridspec_kw={"height_ratios": [1.55, 1], "hspace": 0.12, "wspace": 0.17},
    )
    fig.subplots_adjust(left=0.09, right=0.98, top=0.82, bottom=0.15)
    for (top, bottom), row in zip(axes.T, joint):
        center = row["wave_A"]
        mask = abs(test - center) <= 5
        gain = gains[mask].sum()
        np.testing.assert_allclose(gain, row["raw_gain"], atol=1e-4, rtol=0)
        print(f"{center:.3f} Angstrom, {mask.sum()} pixels, delta chi2 = {gain:.3f}")
        x = test[mask]
        top.set_title(rf"{center:,.1f} Å     $\Delta\chi^2 = {gain:+.1f}$", pad=9)
        top.plot(x, data[mask], ".", color="#1e354b", ms=4, label="CRIRES", zorder=3)
        bottom.axhline(0, color="#526375", lw=0.8)
        for model, color, style, label in [
            (base, "#b94718", "--", r"CO + H$_2$O + CH$_4$ + HF"),
            (extended, "#007a71", "-", r"With NH$_3$"),
        ]:
            top.plot(x, model[mask], ls=style, color=color, lw=2, label=label)
            bottom.plot(x, ((data - model) / sigma)[mask], ls=style, color=color)
        bottom.set_ylim(-12, 4)
        bottom.set_xlabel("Observed wavelength (Å)")
        bottom.ticklabel_format(axis="x", useOffset=False)
        for ax in (top, bottom):
            ax.set_xlim(center - 5, center + 5)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#dbe4eb", lw=0.6)
            ax.set_axisbelow(True)
    axes[0, 0].set_ylabel("Normalized flux")
    axes[1, 0].set_ylabel(r"$(F_{\rm obs}-F_{\rm model})/\sigma$")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper center",
        ncol=3,
        frameon=False,
        fontsize=11,
    )
    fig.savefig(Path(__file__).with_suffix(".png"), dpi=150)


if __name__ == "__main__":
    main()
