"""Check the HF and NH3 model predictions and plot them against the CRIRES data."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "mceg/evidence/orthramp"


def plot_windows(table, windows, labels, residual_limits, output):
    """Compare the two fits on the exact CRIRES pixels in each window."""
    wave, flux, error = np.loadtxt(
        ROOT / "examples/luhman16b_spectra.csv", delimiter=",", skiprows=1, unpack=True
    )
    wave = np.round(wave * 1e4, 3)  # Recorded precision in Angstrom.
    wave_model, base, extended = np.loadtxt(
        EVIDENCE / table, delimiter=",", skiprows=1, unpack=True
    )
    use = np.logical_or.reduce([(lo <= wave) & (wave <= hi) for lo, hi, *_ in windows])
    np.testing.assert_array_equal(wave[use], wave_model)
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
    for (top, bottom), (lo, hi, title, expected) in zip(axes.T, windows, strict=True):
        mask = (lo <= wave_model) & (wave_model <= hi)
        gain = gains[mask].sum()
        np.testing.assert_allclose(gain, expected, atol=1e-4, rtol=0)
        print(f"{title}, {mask.sum()} pixels, delta chi2 = {gain:.3f}")
        x = wave_model[mask]
        top.set_title(rf"{title}     $\Delta\chi^2 = {gain:+.1f}$", pad=9)
        top.plot(x, data[mask], ".", color="#1e354b", ms=4, label="CRIRES", zorder=3)
        bottom.axhline(0, color="#526375", lw=0.8)
        for model, color, style, label in [
            (base, "#b94718", "--", labels[0]),
            (extended, "#007a71", "-", labels[1]),
        ]:
            top.plot(x, model[mask], ls=style, color=color, lw=2, label=label)
            bottom.plot(x, ((data - model) / sigma)[mask], ls=style, color=color)
        bottom.set_ylim(*residual_limits)
        bottom.set_xlabel("Observed wavelength (Å)")
        bottom.ticklabel_format(axis="x", useOffset=False)
        for ax in (top, bottom):
            ax.set_xlim(lo, hi)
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
    fig.savefig(Path(__file__).with_name(output), dpi=150)
    plt.close(fig)


def main():
    baseline = r"CO + H$_2$O + CH$_4$"
    # The first interval is a subset of the 3,872 fitting pixels.
    plot_windows(
        "hf_windows.csv",
        [
            (23246, 23252, "Used in fit", 447.322815),
            (23360, 23373, "Held out", 3015.789677),
        ],
        (baseline, "With HF"),
        (-22, 7),
        "orthramp_luhman16b_hf.png",
    )
    checks = np.genfromtxt(
        EVIDENCE / "shapes.csv", delimiter=",", names=True, dtype=None, encoding="utf-8"
    )
    joint = checks[checks["holdout"] == "joint"]
    plot_windows(
        "nh3_windows.csv",
        [
            (center - 5, center + 5, f"{center:,.1f} Å", gain)
            for center, gain in zip(joint["wave_A"], joint["raw_gain"])
        ],
        (baseline + " + HF", r"With NH$_3$"),
        (-12, 4),
        "orthramp_luhman16b.png",
    )


if __name__ == "__main__":
    main()
