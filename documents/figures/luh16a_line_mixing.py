"""Plot the held-out prediction and the separate all-pixel fit of Luhman 16A."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot(data):
    ix = data["test"]
    nu, flux, err = (data[key][ix] for key in ("nu", "flux", "error"))
    fig, (top, mid, bottom) = plt.subplots(
        3, 1, sharex=True, height_ratios=(2, 1, 1), figsize=(8, 6), layout="constrained"
    )
    top.set_title("Luhman 16A    CO bandhead    169 reserved pixels", loc="left")
    top.errorbar(nu, flux, err, fmt=".", ms=4, lw=0.7, color="0.35", label="CRIRES")
    top.plot(nu, data["prediction"][ix], color="#157565", lw=1.7, label="Prediction")
    top.set_ylabel("Relative flux")
    top.legend(frameon=False, loc="lower right")

    def residual(key):
        return (flux - data[key][ix]) / err

    mid.set_title(
        "Fit outside the bandhead    Both models give $f=0$", loc="left", size=11
    )
    mid.plot(nu, residual("prediction"), color="#157565", lw=1.4)
    bottom.set_title("Separate fit to all 1013 pixels", loc="left", size=11)
    bottom.plot(
        nu, residual("all_independent"), color="#205579", lw=1.5, label="Independent"
    )
    bottom.plot(
        nu,
        residual("all_prediction"),
        color="#cf592a",
        ls="--",
        lw=1.5,
        label=rf"Mixed  $f={data['all_mixed'][-1]:.2f}$",
    )
    bottom.legend(frameon=False, ncol=2, loc="upper right")
    for ax in (mid, bottom):
        ax.axhline(0, color="0.55", lw=0.8, zorder=0)
        ax.set_ylim(-5, 11)
        ax.set_ylabel("Residual / error")
    bottom.set_xlabel(r"Observed wavenumber (cm$^{-1}$)")
    bottom.set_xlim(4358, 4362)
    bottom.ticklabel_format(useOffset=False)
    for ax in (top, mid, bottom):
        ax.spines[["right", "top"]].set_visible(False)
    return fig


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    with np.load(root / "mceg/evidence/line_mixing/fit.npz") as data:
        plot(data).savefig(Path(__file__).with_suffix(".png"), dpi=180)
