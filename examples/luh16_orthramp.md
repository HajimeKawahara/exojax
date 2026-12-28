# Which absorber should we add to Luhman 16B?

**NH₃ was the strongest new candidate once the model included HF.** The two
ammonia templates ranked first and second among [65 templates](../mceg/evidence/orthramp/candidates.csv).
The next useful check was the line data for CH₄, a molecule already in the fit.

OrthRAMP (Orthogonal Residual Analysis for Model Proposals) asks how much of
the residual a new component could explain after the existing parameters
readjust. It projects the weighted residual and each candidate response off
the fitted model's Jacobian, then estimates the reduction in χ² for one
addition at a time. Positive Δχ² means improvement.

## Install OrthRAMP

The HF search and model-based window selection use the separate
[OrthRAMP package](https://pypi.org/project/orthramp/). If ExoJAX is
already installed, add the version tested here with

```sh
python -m pip install orthramp==0.0.1
```

To install both packages together from the root of this ExoJAX checkout, run

```sh
python -m pip install ".[orthramp]"
```

Import the functions directly from `orthramp`. Existing imports from
`exojax.utils.information` and `exojax.utils.orthramp_windows` also work
with the package installed. The separate `linear_gaussian_diagnostics`
forecast stays in ExoJAX and requires no additional installation.

## Can OrthRAMP recover HF when its strongest feature is hidden?

The [runnable HF example](luh16_orthramp.py) adapts the model of
[Yama et al.](https://arxiv.org/abs/2511.23018) to the bundled
[VLT/CRIRES spectrum](luhman16b_spectra.csv). Start with CO, H₂O and CH₄.
Leave HF out of the model and exclude 23,360–23,373 Å from both ranking and
fitting. On the remaining 3,872 pixels OrthRAMP predicts a χ² reduction of
750.7 for HF and zero for the weak CO₂ control. A nonlinear refit with HF
gives 758.1 and an HF abundance of 0.534 ppm by mass.

![CRIRES flux and residuals before and after adding HF in a fitted region and the withheld window](../documents/figures/orthramp_luhman16b_hf.png)

**Left** shows 52 of the fitting pixels near 23,249 Å. Their gain of 447.3
is part of the full 758.1. **Right** shows all 117 withheld pixels with no
further adjustment. The HF model predicts the dip near 23,366 Å and lowers
χ² from 3,793.7 to 777.9, although the predicted dip is still too shallow.
We chose this window after inspecting the spectrum, so the test measures
recovery of a known absorber.

## What does OrthRAMP propose after adding HF?

The [follow-up analysis](../mceg/evidence/orthramp/scan.txt) fits HF in the
baseline and uses all 3,989 pixels. It screens 39 molecular templates,
including isotopologues and alternative line lists, and 26 neutral elements.
The [candidate tables](luh16_orthramp_candidates.md) compare these results
with results for selected ions and seven further nonlinear fits.
The last row below checks the leading candidate with individual Voigt
profiles for 1,487 HITRAN lines.

| Addition | Fitting pixels | OrthRAMP Δχ² | Nonlinear refit Δχ² | Held-out Δχ² |
| --- | ---: | ---: | ---: | ---: |
| [HF](../mceg/evidence/orthramp/run.txt) | 3,872 | 750.7 | 758.1 | 3,015.8 |
| NH₃, grouped HITRAN widths | 3,989 | 2,809.1 | 2,812.2 | 2,185.6 |
| NH₃, ExoMolHR | 3,989 | 2,679.1 | 2,668.9 | 2,001.4 |
| NH₃, individual HITRAN widths | 3,989 | 2,815.0 | 2,823.5 | 2,215.2 |

The HF row uses one withheld feature. The NH₃ rows sum five separate
prediction tests. Assign successive 12 Å bins cyclically to five groups,
refit both models outside each group and its 3 Å guards, and score each
pixel once. With individual widths, all four detectors improved in the full
fit, but only three of five held-out groups improved. The two losses were
concentrated on detector 4.

## Which features support NH₃?

In a separate check, exclude both windows below at once. Fit 3,733 pixels
outside ±8 Å of each center and predict the inner ±5 Å. The other wavelengths
alone give an NH₃ mass fraction of 15.8 ppm.

![CRIRES flux and residuals for both withheld regions with and without ammonia](../documents/figures/orthramp_luhman16b.png)

The larger gain near 23,347 Å is sensitive to calibration. After projecting
out a common local continuum level, slope, curvature and wavelength shift,
the [two gains](../mceg/evidence/orthramp/shapes.csv) change from +350.5 to
**+67.9** near 23,057 Å and from +722.3 to **−0.2** near 23,347 Å. The first
feature gives better support from its shape. This projection can also remove
real broad absorption.

## Where would HF or NH₃ be easiest to distinguish?

The two windows above had large residuals. We can also choose wavelengths
using only the model and the pixel errors. This lets us test predictions
even where a candidate might make the fit worse.

At a fixed reference atmosphere, take one whitened normal response
$g_\perp$ from OrthRAMP. Within each window $W$, project out the local
calibration modes and rank by the squared norm that remains,

$$I(W) = \left\|P_W^\perp (g_\perp)_W\right\|^2.$$

The score measures sensitivity to the candidate in inverse squared amplitude
units. Compare windows for one molecule at a time. The following example
allows a quadratic continuum and a velocity shift in each window.

```python
import numpy as np
from orthramp import orthramp, select_orthramp_windows

# Evaluate all derivatives at the reference model, with the candidate absent.
stats = orthramp(np.zeros_like(wave), jacobian, responses, sigma)
t = (wave - wave.mean()) / np.ptp(wave)
modes = np.column_stack([baseline, baseline * t, baseline * t**2, dflux_drv])
centers, information = select_orthramp_windows(
    wave, stats["normal_responses"][:, 0], np.arange(22880, 23454, 0.5),
    half_width=5, guard=3, count=3, max_gap=0.2, nuisance=modes / sigma[:, None],
)
```

The selector considers 672 fully sampled 10 Å windows per molecule and
greedily keeps three with disjoint 3 Å guards. For each row below, we
exclude all three windows and guards together and refit both models on the
remaining wavelengths. The HF test starts with CO, H₂O and CH₄. The NH₃
test includes HF in the baseline and uses the **ExoMolHR** ammonia template.

**Compare the dots with both lines.** We subtract the model without the named
molecule, so it appears as the dashed orange line at zero. The dark dots show
the CRIRES data and the green line shows the prediction with the molecule,
both relative to that baseline. A dip below zero means less flux than the
baseline predicts. We divide by the pixel errors and remove the same local
continuum and wavelength modes from both differences.

![HF lowers the projected chi-square by 84%, 60% and 66%. NH₃ lowers it by 22% and 24% and raises it by 9%.](../documents/figures/orthramp_luhman16b_windows.png)

- **Top left.** Near 23,366 Å the dots dip below the orange line. The green
  curve predicts that dip. Across the window, projected χ² drops from 1,601
  to 252, an 84% reduction.
- **Bottom right.** Near 23,201 Å the green curve predicts a dip that the
  data largely lack. Across the window, χ² rises from 222 to 243, a 9%
  increase.

Within each row, predicted sensitivity decreases from left to right.
The percentages compare projected χ² with and without the molecule.
The [absolute gains](../mceg/evidence/orthramp/diagnostic_windows.csv)
show the largest NH₃ improvement in the **second** window (+163.0).
The direction of each change persists at 8 and 12 Å with the fits fixed.

## What changed the ranking?

* **Available material.** After fitting NH₃, an unrestricted Cr III template
  predicts Δχ² ≈ 1,598 but requires about 3 × 10¹⁶ times the solar chromium
  inventory. With up to one solar inventory assigned entirely to each trial
  ion, Ce III leads [46 ions](../mceg/evidence/orthramp/ion_scores.csv) at
  just 0.041. The [thermal ionization check](../mceg/evidence/orthramp/ions.txt)
  gives still smaller gains. No neutral element exceeded 0.022 in the
  corresponding check before adding NH₃.
* **Line data.** Allowing a second CH₄ opacity from HITEMP alongside the
  original one after adding NH₃ improves the fit by 537 and the held-out sum by 616.
  Adding ¹³CH₄ instead improves the fit by 40 but loses 102 on held-out
  pixels. Check CH₄ line strengths and widths before proposing another gas.

For a nonnegative candidate with a physical upper bound, use the returned
score and information to evaluate the gain at the allowed amplitude.
The caller supplies the bound in the same units as the candidate amplitude.

```python
import jax.numpy as jnp
from orthramp import orthramp

stats = orthramp(residual, jacobian, responses, sigma, nonnegative=True)
a = jnp.minimum(stats["amplitude"], upper_bound)
gain = a * (2 * stats["score"] - a * stats["q"])
```

The temperature profile, gravity and bulk composition were fixed. The main
fits assume independent errors. The candidate search and the prediction
tests use the same spectrum, so these checks guide model selection
and cannot establish detection significance. [Ishikawa et al. (2025, §4.2.5)](https://academic.oup.com/mnras/article/539/2/1088/8096645)
previously reported NH₃ in IGRINS data.

## Reproduce the checks

From the repository root, run the following with NumPy and Matplotlib.
It recomputes all four window gains from the saved [HF](../mceg/evidence/orthramp/hf_windows.csv)
and [NH₃](../mceg/evidence/orthramp/nh3_windows.csv) predictions and
regenerates both figures without any opacity downloads.

```sh
python documents/figures/orthramp_luhman16b.py
```

To repeat the model-based selection and verify the 18 projected gains at
three widths, use OrthRAMP with NumPy and Matplotlib. This reads the
[saved responses and predictions](../mceg/evidence/orthramp/windows.txt)
and regenerates the six panels without recomputing the opacities.

```sh
python documents/figures/orthramp_luhman16b_windows.py
```

To run the HF comparison, follow the cache, CIA and HITRAN CO₂ instructions
in [the example](luh16_orthramp.py). The broader screens used supplementary
local scripts and external line lists. The [MCEG record](../mceg/contracts/orthramp.yaml)
links their inputs, methods, scores and limitations.
