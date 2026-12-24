# ExoJAX model records

These optional MCEG records describe ExoJAX's scientific choices, quantity
conventions and the scope of their evidence. The [native inventory](models.yaml)
surveys the packaged source tree, including data. Six initial contracts follow
the main path from a local line opacity to an emission or transmission spectrum
and its observation operator. Line mixing adds a correction for a coupled group.
The RCE contract adds the thermal equilibrium
conditions and implicit response. OrthRAMP ranks candidate additions to a
retrieval model. Known uncovered families remain visible.

| Contract | Initial scope | Important convention |
| --- | --- | --- |
| [Planck](contracts/planck.yaml) | Ordinary-frequency and wavenumber Planck intensity and hemispheric flux | `piB` and `piBarr` return flux per inverse centimetre; use the kernel's actual effective constants. |
| [LTE line opacity](contracts/lte_line_opacity.yaml) | LTE line-strength scaling, line widths, normalized profiles and a line contribution | Per-absorber cross sections differ from volume extinction. LPF, MODIT and PreMODIT have distinct numerical approximations and evidence scopes. |
| [Line mixing](contracts/line_mixing.yaml) | Couple a small group of LTE lines | Add the signed difference to the full independent cross section before radiative transfer. |
| [Atmospheric columns](contracts/atmospheric_columns.yaml) | Cross section times absorber column, pressure columns, CIA and hydrostatic conventions | Mass and volume mixing ratios have different denominators. The CIA pair convention introduces no extra factor of one half. |
| [Thermal emission](contracts/thermal_emission.yaml) | Plane-parallel pure absorption, a supplied source and boundary conditions | When `ArtEmisPure` supplies `piBarr`, internal intensity is pi-scaled and angular flux integration uses a factor of two. |
| [Transmission](contracts/transmission.yaml) | Spherical chords, blocked area and radius normalization | `ArtTransPure.run` returns `(R_transit / R_bottom)**2`; stellar normalization for transit depth is a separate step. |
| [Spectral observation](contracts/spectral_observation.yaml) | Gaussian response, rotation, limb darkening and RV sampling | `response.sampling` uses `wavenumber * (1 + RV/c)`, with velocities in km/s; finite grids and edge rules belong to the implementation. |
| [Radiative-convective equilibrium](contracts/radiative_convective_equilibrium.yaml) | Flux balance, alternative stability criteria, fixed-mask residuals and conditional implicit derivatives | Connection i selects flux interface i+1; the top is always radiative. Entropy and temperature-gradient excesses are distinct conventions. |
| [OrthRAMP](contracts/orthramp.yaml) | Predict the improvement from adding one component at a time | The [Luhman 16B analysis](../examples/luh16_orthramp.md) covers HF recovery, ammonia predictions and elemental limits on atomic absorption. |

The inventory also records continuum prescriptions, atomic and molecular data
policies, scattering/reflection closures, correlated-k methods, RCE and cloud
microphysics. An empty contract link or pending boundary review is a coverage
gap, not an absence of the numerical implementation. Priors, likelihoods and
study-specific model choices belong to their applications. A model inventory
does not certify that every scientific assumption has been discovered.

The [initial coverage report](evidence/coverage.json) links 23 of 65 variants
to six contracts. The RCE contract adds five links covering the host and device
solvers, both implicit derivative implementations and the likelihood adapter.
OrthRAMP, line mixing and spherical shell transfer each add one model.
The shell transfer link covers only the pure-absorption chord depth.
In total, 31 of 68 variants have a contract and 37 have none. Contract coverage alone
cannot establish scientific support.

The [RCE comparisons](evidence/rce_samples.json) cover ten synthetic
float64 cases. The [admission tests](evidence/rce_admission.json) check how
the likelihood adapter handles prior exclusions, numerical failures and
invalid derivatives. Atmospheric choices and retrieval decisions belong
in the application that supplies them.

## Line mixing at the CO bandhead

The [contract](contracts/line_mixing.yaml) imports the
[Planetlib equations](https://github.com/HajimeKawahara/planetlib/blob/9a56596e96954953fddd508efda43809c63cc0af/catalog/spectroscopy/line_mixing.yaml)
through an [import lock](imports/line_mixing.lock.json). The [template](templates/line_mixing.yaml)
records the ExoJAX bindings, velocity quadrature and observational checks. The first case uses the 26 transitions R(40) through R(65) of the
$^{12}\mathrm{C}^{16}\mathrm{O}$ first overtone ($v=0\to2$) and reserves the
bandhead in Luhman 16A detector 1 for prediction.

Keep the entire line list in PreMODIT. For each layer, add the change in
cross section on the same fine grid before computing optical depth.

$$
\sigma_{\rm total}=\sigma_{\rm PreMODIT}
+\left(\sigma_{\rm group}^{\rm mix}-\sigma_{\rm group}^{\rm independent}\right).
$$

The CO example selects transitions by quantum numbers. A separate collision
model builds the off-diagonal terms from lower-state energy gaps and detailed
balance. Both profiles share the same diagonal widths and Doppler velocities.
The resolvent identity gives the difference with one complex solve per
velocity and wavenumber. Other bands can supply their own lines and couplings.

The [example](../examples/luh16a_line_mixing.py) fixes the temperature
profile at the ExoMol CO power-law medians of
[Yama et al. (2026)](https://arxiv.org/html/2511.23018v2). Each model
fits 711 surrounding pixels with a Gaussian process for correlated noise.
On 169 reserved pixels at 2.29253–2.29463 μm, mixing reduces the relative
flux RMS from 0.01591 to 0.01349. Twice the conditional log likelihood
gain is 35.08. A separate fit to all 965 pixels gives an in-sample gain
of 29.25 on the same scale. Both mixed fits reach the upper limit
$f=0.10$. This exploratory comparison cannot determine a collision rate.

The [run record](evidence/line_mixing/run.txt) and [figure](../documents/figures/luh16a_line_mixing.png)
are the published outputs. The metadata checks verify both files, source
hashes, the nine equations and their bindings. The provider test compares
the catalog population transform with the JAX routine. The earlier
[local equations and reviews](https://github.com/HajimeKawahara/exojax/blob/21c8734321cbafeb15e5cdff1ef2a38d07050f37/mceg/contracts/line_mixing.yaml)
remain available at their original revision.

```sh
python -m mceg check mceg/contracts/line_mixing.yaml --decision exojax.lm.integration --root .
python -m pytest -q --confcutdir=tests/mceg_metadata tests/mceg_metadata/test_records.py -k line_mixing
```

### Optional fit arrays

The example prints the fitted parameters and scores without writing arrays.
To rescore the spectra or redraw the figure, pass
`--output results/line_mixing/fit.npz` when fitting. The ignored `results/`
directory keeps the arrays local. To redraw the published figure without
line databases, restore the original arrays from Git in a checkout with
the PR history. The run record gives their SHA-256.

```sh
mkdir -p results/line_mixing
git show 21c8734321cbafeb15e5cdff1ef2a38d07050f37:mceg/evidence/line_mixing/fit.npz > results/line_mixing/original.npz
python documents/figures/luh16a_line_mixing.py results/line_mixing/original.npz --output results/line_mixing/redraw.png
```

For a local [MCEG trial](https://github.com/HajimeKawahara/mceg/blob/11c80c1c37a1b58cd3bba16d52a5a76a93556f78/docs/en/trials.md#limit-storage-for-large-local-files),
`trial begin --max-object-bytes 0` records file references without copying
the arrays. Keep the original files and pass `--work` to `trial verify`.
A reference alone cannot restore the spectra. The published checks work
without an array archive or trial store.

## Separable inspection

The dependency runs from this companion to the provider. Installing, importing,
building and running ordinary ExoJAX tests or documentation requires neither
MCEG nor Planetlib. No runtime registration, decorator or package import is
added for these records. The existing Python protocols in
`src/exojax/opacity/contracts.py` retain their runtime responsibility.

The dedicated workflow checks three independent environments:

1. MCEG and SymPy read contracts, inspect source ASTs and compare hashes without
   installing or importing ExoJAX or JAX.
2. The provider environment runs explicitly selected correspondence tests.
3. A provider-only environment builds and exercises ExoJAX with the companion
   removed and without MCEG or Planetlib installed.

Metadata-only checks live in `tests/mceg_metadata/` and run explicitly with
`--confcutdir=tests/mceg_metadata` to exclude `tests/conftest.py`, which imports
JAX. Provider comparisons live in `tests/model_contracts/`.
The ordinary pytest target remains `tests/unittests`.
Standard Sphinx and wheel builds do not generate or validate MCEG records.

The [MCEG record-directory policy](https://github.com/HajimeKawahara/mceg/blob/11c80c1c37a1b58cd3bba16d52a5a76a93556f78/docs/en/initialization.md#record-directory-layout)
reserves `mceg/` for declarative records, documentation and evidence data. Python
tests, tools and source snapshots belong outside it. The optional metadata suite
uses MCEG's native layout check; a layout PASS alone does not prove dependency
separation.

## Definition and implementation ownership

The six initial contracts, RCE and line mixing use shared equations from
Planetlib's catalog `Equation.sympy` fields. Import locks fix both
catalog-file bytes and native model digests.
ExoJAX authors local choices, source mappings, Claims and Assessments in
`templates/`. `contracts/` contains generated standalone native contracts;
do not independently edit their copied mathematical definitions. Reading those
contracts needs no Planetlib checkout. Rebuilding requires the fixed checkout
selected by the dedicated workflow.

**OrthRAMP** (Orthogonal Residual Analysis for Model Proposals) has a standalone
local contract. The current ExoJAX entry points forward calls to the
[OrthRAMP package](https://github.com/HajimeKawahara/orthramp).
The [example](../examples/luh16_orthramp.md#install-orthramp) explains how
to install it. The original name `normal_space_diagnostics` remains an alias.
The assessments below cover the historical ExoJAX revisions in the contract.
Checking them requires no OrthRAMP installation.
The [OrthRAMP run](evidence/orthramp/run.txt) and the
[original run](evidence/normal_space/run.txt) share a claim and observing
context. Each assessment retains its own implementation revision and evidence.

The [additional absorption screen](evidence/orthramp/scan.txt) fits HF in the
baseline and compares [65 templates](evidence/orthramp/candidates.csv).
It records how local calibration affects the [window predictions](evidence/orthramp/shapes.csv).
The [candidate tables](../examples/luh16_orthramp_candidates.md) compare the
scores with [seven further refits](evidence/orthramp/after_nh3.csv).

The [window selection test](evidence/orthramp/windows.txt) ranks fixed
reference responses before evaluating the [held-out gains](evidence/orthramp/diagnostic_windows.csv).

The [ion screen](evidence/orthramp/ions.txt) compares [46 positive atomic ions](evidence/orthramp/ion_scores.csv)
before and after adding ammonia, with a separate thermal ionization check.

To check all five OrthRAMP assessments, run the following in the pinned MCEG
environment. The tests restore each recorded revision of the example, tests
and plotting code, then check the evidence files in the current checkout.

```sh
python -m pytest -q --confcutdir=tests/mceg_metadata tests/mceg_metadata/test_records.py -k orthramp
```

All eight locks rebuild from Planetlib
[`9a56596e`](https://github.com/HajimeKawahara/planetlib/tree/9a56596e96954953fddd508efda43809c63cc0af).
The original six locks and the RCE lock still select the same files and
model digests. [Planetlib PR #6](https://github.com/HajimeKawahara/planetlib/pull/6)
adds the line mixing model. Importing a model keeps its definition evidence
and leaves the scientific assessments with each adopter.

The original Planck selection at Planetlib commit
`a83b3fb255c7a383c6a8ef502328266f4dd16bff` remains identifiable in its existing
Context and Evidence. Its historical lock is retained at
`planetlib/imports.lock.json`. Moving the current materialized contract does
not renew that review or change its equation/model revisions.

Bindings declare directly representable arguments and scalar results. Array
components, internal pi scaling, tuple fields, numerical differentiation and
implicit return conversions need explicit descriptions and scoped comparisons.
Native AST inspection does not establish mathematical equivalence. Source
manifests identify selected files rather than an exhaustive transitive lock.

## Native formats and checks

The contracts use MCEG schema `0.6`; the inventory independently uses
`inventory_version: '0.1'`. The optional requirements pin MCEG 0.2.3 at
`11c80c1c37a1b58cd3bba16d52a5a76a93556f78`. Historical reviews keep their
recorded revisions. The ten RCE samples were repeated with the new pin.
The [prior execution](https://github.com/HajimeKawahara/exojax/blob/93595afd054eb2e0cdf3e3d28f53389953387cfd/mceg/evidence/rce_samples.json)
used MCEG 0.2.1.

The native specifications define [symbolic source precedence](https://github.com/HajimeKawahara/mceg/blob/11c80c1c37a1b58cd3bba16d52a5a76a93556f78/docs/en/symbolic.md),
[model connections](https://github.com/HajimeKawahara/mceg/blob/11c80c1c37a1b58cd3bba16d52a5a76a93556f78/docs/en/mathematical_models.md),
[bindings and review pins](https://github.com/HajimeKawahara/mceg/blob/11c80c1c37a1b58cd3bba16d52a5a76a93556f78/docs/en/equations.md),
[coverage](https://github.com/HajimeKawahara/mceg/blob/11c80c1c37a1b58cd3bba16d52a5a76a93556f78/docs/en/coverage.md)
and [assessment history](https://github.com/HajimeKawahara/mceg/blob/11c80c1c37a1b58cd3bba16d52a5a76a93556f78/docs/en/assessment_lifecycle.md).
MCEG supplies `load_contract`, `to_sympy`, native record serialization,
`mathematical_model_digest`, `check_contract`, `Inventory` and `check_coverage`.
Planetlib's existing build command supplies pinned external-definition selection.
There is no local formula registry, parser or replacement scientific schema.

MCEG's coverage exit code 1 includes both known gaps and new breakages. The
local policy test compares native issue identities with a reviewed baseline;
it does not accept every exit code 1. Changes to reviewed files, missing
symbols, broken contracts and additional unreviewed files require attention.
The comparison ignores the unreviewed-file entry for the editable build's
`src/exojax/ExoJAX_version.py` only when it has the vcs-versioning header.
The baseline comparison is local policy because MCEG does not provide it.
Inspect inventory scope reductions and removed variants explicitly: a file
hash cannot discover a scientific option omitted from an authored inventory.

From the repository root, in the appropriate optional environment:

```sh
python -m pip install -r mceg/requirements.txt
python -m pytest -q --confcutdir=tests/mceg_metadata tests/mceg_metadata
python -m mceg check .
python -m mceg coverage . --json
```

Inspect one complete record directly:

```sh
python -m mceg mceg/contracts/planck.yaml
python -m mceg explain mceg/contracts/planck.yaml \
  --assessment exojax.planetlib.planck.pending
```

Verify the RCE sample assessment against the working tree. The file hashes
can match while `source_audit` remains unknown for an incomplete source trace.

```sh
python -m mceg check mceg/contracts/radiative_convective_equilibrium.yaml \
  --assessment exojax.radiative_convective_equilibrium.cpu_samples.reviewed --root .
```

In a provider environment with the optional requirements installed, run the
additional numerical comparisons explicitly:

```sh
PYTHONPATH=src JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 \
  python -m pytest -q tests/model_contracts
```

## Evidence and maintenance

The [initial execution record](evidence/initial_review/README.md) retains the selected command, test identities,
source and fixture hashes, definitions, Python/dependency versions, backend,
precision, result log and JUnit output. This is a provider-owned execution
artifact, not another MCEG schema or an automatic scientific assessor.
Future CI checks do not overwrite that receipt or its recorded judgments.

For decisive execution assessments, the local guard requires native selected-file
and artifact-hash checks to pass. A missing hash remains unknown in MCEG and is
insufficient for this provider policy. A recorded contradiction is allowed only
as the native `recorded_support` outcome; structural, binding, source or artifact
failures still fail CI.

For the six initial contracts, OrthRAMP and line mixing, checks restore the
recorded `src/` files, `pyproject.toml` when referenced, and each Subject's
selected files from its recorded Git revision. These
include the OrthRAMP example, tests and plotting code. Retained execution
artifacts and Git-restored sources remain subject to their recorded
hashes. The two legacy `source_snapshot/` paths and the recorded optional
requirements are reconstructed only in a temporary root from commit
`b3e1dc822b4be28f9189910305ae4bb91c666349`, as
documented in the [snapshot retention record](evidence/initial_review/source_snapshot/README.md).
Their historical references, receipts and review pins are unchanged. Run these
checks from a checkout containing the recorded commits; the companion CI fetches
full history. Missing revisions fail the check. The native layout check inspects
the current record directory; historical hash checks reconstruct the earlier
paths without executing the restored Python. Current source coverage and
provider comparisons continue to inspect the working checkout.

Source correspondence, sampled numerical comparisons, derivative checks and
physical applicability have distinct Claims and scopes. A passed test is not
an empirical validation or an all-input correctness proof. Shared tests are
not counted as independent scientific evidence. Unknown Assessments have
concrete FollowUps; earlier judgments remain bound to their original Subjects
and Contexts.

Preserve published Quantity, Equation and MathematicalModel IDs/revisions.
Add a new revision or explicit variant when meanings or connections change.
Retain original Assessments, retrievable source revisions and execution
artifacts. A new source hash, import lock or successful structural check does not renew a
judgment. Review the affected model choices and record a new execution before
claiming that previous numerical evidence applies to a changed implementation.
