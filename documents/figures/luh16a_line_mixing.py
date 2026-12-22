"""Show both physical models before any GP residual correction."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter, MultipleLocator


def plot(data):
    # Increasing observed wavelength runs opposite to the internal wavenumber grid.
    ix = np.flatnonzero(data["test"])[::-1]
    wave = 1e4 / data["nu"][ix]
    flux, error = data["flux"][ix], data["error"][ix]
    fig, axes = plt.subplots(
        3,
        2,
        figsize=(11, 6.4),
        sharex=True,
        sharey="row",
        height_ratios=(2.2, 1, 1),
    )
    fig.subplots_adjust(
        top=0.82, bottom=0.115, left=0.10, right=0.98, wspace=0.07, hspace=0.12
    )
    fig.text(0.10, 0.945, "Luhman 16A    CO bandhead", size=15, weight="bold")
    for col, prefix in enumerate(("", "all_")):
        top, mid, bottom = axes[:, col]
        title = (
            f"Prediction from {data['train'].sum()} surrounding pixels"
            if col == 0
            else f"Fit to all {len(data['nu'])} selected pixels"
        )
        top.set_title(title, loc="left", fontsize=12, pad=10)
        f = data[prefix + "mixed"][-1]
        top.set_title(rf"$f={f:.2f}$", loc="right", fontsize=11, pad=10)
        independent = data[prefix + "independent"][ix]
        mixed = data[prefix + "prediction"][ix]
        obs = top.errorbar(
            wave,
            flux,
            error,
            fmt=".",
            ms=3.5,
            lw=0.65,
            color="0.28",
            ecolor="0.62",
            label="CRIRES",
        )
        for ax in (mid, bottom):
            ax.axhline(0, color="0.55", lw=0.8, zorder=0)
        styles = [
            dict(color="#195990", lw=2.2, label="Without line mixing"),
            dict(color="#d04713", lw=1.8, ls="--", label="With line mixing"),
        ]
        models = []
        for y, style in zip((independent, mixed), styles):
            models.extend(top.plot(wave, y, **style))
            mid.plot(wave, 100 * (flux - y), **{**style, "lw": 1.35})
        bottom.plot(wave, 100 * (mixed - independent), color="#147362", lw=1.7)
        bottom.set_xlabel(r"Observed wavelength ($\mu$m)")
        bottom.xaxis.set_major_locator(MultipleLocator(0.0005))
        bottom.xaxis.set_major_formatter(FormatStrFormatter("%.4f"))
        bottom.set_xlim(1e4 / 4362, 1e4 / 4358)
    fig.legend(
        handles=[obs, *models],
        loc="upper right",
        bbox_to_anchor=(0.99, 0.99),
        ncol=3,
        handlelength=3,
        frameon=False,
        fontsize=10.5,
    )
    axes[0, 0].set_ylabel("Relative flux")
    axes[1, 0].set_ylabel("Data − model\n" + r"($\times 10^{-2}$)")
    axes[2, 0].set_ylabel("With − without\n" + r"($\times 10^{-2}$)")
    for ax in axes.flat:
        ax.spines[["right", "top"]].set_visible(False)
        ax.tick_params(direction="out")
    return fig


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "fit", type=Path, nargs="?", default=root / "results/line_mixing/fit.npz"
    )
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).with_suffix(".png")
    )
    args = parser.parse_args()
    with np.load(args.fit) as data:
        plot(data).savefig(args.output, dpi=180)
