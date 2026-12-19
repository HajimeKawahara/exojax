# Which other absorbers did OrthRAMP test on Luhman 16B?

**NH₃ leads with both line lists.** Once the fit includes NH₃, a second
CH₄ line list gives the largest remaining predicted gain among the molecular
templates. The [nonlinear fits](#which-predictions-survived-refitting) check
seven of those proposals.

## Molecular templates

Each row tests one change at a time on 3,989 pixels. The values are predicted
reductions in χ². Higher values favor the change. A zero means the optimum
is at zero added abundance. A dash means the comparison does not apply.

- **Free** starts from CO, H₂O, CH₄ and HF and permits any nonnegative addition.
- **Capped** uses the same baseline and limits each candidate to its solar
  reference element inventory. This generous ceiling ignores isotope ratios
  and competition for the same element. It is particularly loose for ²⁵MgH.
- **Capped after NH₃** repeats the calculation with NH₃ already fitted using
  individual HITRAN widths. A second list adds opacity for an existing gas.

The 39 rows are ordered by the capped gain before adding NH₃. The HITRAN
NH₃ row uses grouped widths in this screen. The [main example](luh16_orthramp.md)
also checks individual widths.

| Candidate | Line list | Lines | Free Δχ² | Capped Δχ² | Capped after NH₃ |
| --- | --- | ---: | ---: | ---: | ---: |
| NH₃ | HITRAN | 1,487 | 2,809.1 | 2,809.1 | — |
| NH₃ | ExoMolHR | 2,427 | 2,679.1 | 2,679.1 | — |
| CH₄ (second list) | HITEMP 2020 | 447,023 | 431.5 | 431.5 | 513.5 |
| H₂¹⁷O | HITRAN | 91 | 306.9 | 306.9 | 28.6 |
| ²⁵MgH | ExoMolHR | 10 | 503.8 | 145.4 | 110.9 |
| H₂O (second list) | HITEMP 2010 | 821,872 | 93.1 | 93.1 | 15.3 |
| H₂CO | ExoMolHR | 468 | 81.9 | 81.9 | 3.0 |
| CN | ExoMolHR | 271 | 79.8 | 79.8 | 20.3 |
| H₂CO | HITRAN | 6,673 | 63.3 | 63.3 | 9.1 |
| AlO | ExoMolHR | 665 | 42.2 | 42.2 | 51.1 |
| HCN | HITRAN | 272 | 38.4 | 36.1 | 14.5 |
| OH | HITRAN | 252 | 32.5 | 23.9 | 20.9 |
| H₂S | ExoMolHR | 4 | 17.7 | 1.5 | 3.1 |
| H₂S | HITRAN | 129 | 7.5 | 1.4 | 3.6 |
| PH₃ | HITRAN | 1,692 | 62.6 | 0.762 | 0.708 |
| CH₃D | HITEMP 2020 | 645 | 0.465 | 0.465 | 0 |
| ¹³CH₄ | HITRAN | 1,387 | 0.392 | 0.392 | 39.7 |
| H₂¹⁸O | HITRAN | 146 | 0.276 | 0.276 | 5.9 |
| HCl | HITRAN | 80 | 171.3 | 0.002 | <0.001 |
| H₂ | HITRAN | 33 | 121.4 | <0.001 | <0.001 |
| HBr | HITRAN | 38 | 24.7 | <0.001 | 0 |
| NO | HITRAN | 1,575 | 164.2 | <0.001 | <0.001 |
| C¹⁸O | HITEMP 2019 | 736 | 31.1 | <0.001 | <0.001 |
| ¹²CO (second list) | HITEMP 2019 | 863 | 0 | 0 | 0 |
| ¹³CH₄ | HITEMP 2020 | 339 | 0 | 0 | 0 |
| ¹³CO | HITEMP 2019 | 769 | 0 | 0 | 0 |
| AlH | ExoMolHR | 9 | 0 | 0 | 0.691 |
| C¹⁷O | HITEMP 2019 | 808 | 0 | 0 | 0.001 |
| C₂ | ExoMolHR | 78 | 0 | 0 | 0 |
| CH₃D | HITRAN | 767 | 0 | 0 | 0 |
| CO₂ | HITEMP 2024 | 1,676,302 | 0 | 0 | 0 |
| CaH | ExoMolHR | 1 | 0 | 0 | 0 |
| HD | HITRAN | 83 | 0 | 0 | 0 |
| HDO | HITRAN | 797 | 0 | 0 | 0 |
| N₂O | HITRAN | 5,805 | 0 | 0 | 0 |
| NiH | ExoMolHR | 57 | 0 | 0 | 0 |
| OCS | HITRAN | 3,515 | 0 | 0 | 0 |
| OH | ExoMolHR | 3 | 0 | 0 | 5.0 |
| ZrO | ExoMolHR | 56 | 0 | 0 | 0 |

## Which predictions survived refitting?

Each comparison here starts from the model **with HF and NH₃**. The refit
optimizes all free parameters under the same abundance ceiling. The last
column sums five held-out wavelength groups. A dash indicates no five-fold
test. The [refit and fold results](../mceg/evidence/orthramp/after_nh3.csv)
include the fitted abundances in ppm by mass.

| Candidate | Line list | Capped prediction | Refit Δχ² | Held-out Δχ² |
| --- | --- | ---: | ---: | ---: |
| CH₄ (second list) | HITEMP 2020 | 513.5 | 537.4 | 616.2 |
| ¹³CH₄ | HITRAN | 39.7 | 39.9 | −101.5 |
| H₂¹⁷O | HITRAN | 28.6 | 29.1 | — |
| CN | ExoMolHR | 20.3 | 20.1 | — |
| H₂S | HITRAN | 3.6 | 3.6 | — |
| H₂S | ExoMolHR | 3.1 | 3.1 | — |
| ¹³CH₄ | HITEMP 2020 | 0 | <0.001 | — |

Adding the HITEMP CH₄ opacity improves prediction overall, although one fold
worsens. Adding HITRAN ¹³CH₄ improves the full fit but worsens prediction.
These two tests probe different changes to the model.

## Neutral atoms and ions

The largest capped gains for the [26 neutral atoms](../mceg/evidence/orthramp/candidates.csv)
and [46 positive ions](../mceg/evidence/orthramp/ion_scores.csv) are below 0.05.
The entries below include the leading species and examples where an
unconstrained amplitude exaggerates the gain. Ion scores use the nominal
width and allow the entire element inventory in the trial ion.

| Candidate | Lines | Capped before NH₃ | Free after NH₃ | Capped after NH₃ |
| --- | ---: | ---: | ---: | ---: |
| Y I | 33 | 0.021 | 0 | 0 |
| Rb I | 1 | <0.001 | 3.7 | <0.001 |
| Cu I | 14 | <0.001 | 704.9 | <0.001 |
| Fe I | 648 | <0.001 | 59.2 | <0.001 |
| Ce III | 1 | 0.022 | 1.0 | 0.041 |
| Ti II | 41 | <0.001 | 77.2 | <0.001 |
| Cr III | 15 | <0.001 | 1,598.2 | <0.001 |

For the [molecular and neutral screen](../mceg/evidence/orthramp/scan.txt),
multiply each free gain by $f(2-f)$, where $f$ is the fraction of the
optimal amplitude allowed by the ceiling. The [ion screen](../mceg/evidence/orthramp/ions.txt)
reports capped values directly. All gains depend on the baseline, fixed
atmosphere and error model. They do not measure detection significance.
