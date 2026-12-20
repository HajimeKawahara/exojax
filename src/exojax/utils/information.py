"""Linear-Gaussian forecasts and OrthRAMP model proposals."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import jax.numpy as jnp
import numpy as np
from jax.core import Tracer

__all__ = [
    "linear_gaussian_diagnostics",
    "orthramp",
    "orthramp_compare",
    "orthramp_gaussian",
    "normal_space_diagnostics",
]


def _check_inputs(**arrays):
    for name, value in arrays.items():
        if jnp.issubdtype(value.dtype, jnp.complexfloating):
            raise ValueError(f"{name} must be real.")
        if not isinstance(value, Tracer):
            concrete = np.asarray(value)
            if not np.all(np.isfinite(concrete)):
                raise ValueError(f"{name} must be finite.")
            if name in ("noise_std", "prior_std") and np.any(concrete <= 0):
                raise ValueError(f"{name} must be strictly positive.")


def linear_gaussian_diagnostics(jacobian, noise_std, prior_std):
    """Forecast parameter constraints from an observation-space Jacobian.

    The observation covariance is fixed and diagonal, and the prior is an
    independent Gaussian in the same parameter coordinates as the Jacobian.
    Compute the Jacobian of the complete forward model, including instrumental
    response and binning, at the reference state before calling this function.
    This is a local forecast, not a posterior sampler or a Gaussian fit to an
    existing retrieval.

    Args:
        jacobian (array): Finite real derivatives with shape ``(nobs, npar)``.
        noise_std (array): Positive finite observational standard deviations,
            shape ``(nobs,)``, in the units of the forward model's output.
        prior_std (array): Positive finite Gaussian prior standard deviations,
            shape ``(npar,)``. For log10 parameters these are in dex; a uniform
            prior's width is not a Gaussian standard deviation.

    Returns:
        dict: JAX arrays with the following keys:

        * ``fisher``: Data-only Fisher matrix, shape ``(npar, npar)``.
        * ``posterior_cov``: Local posterior covariance in input parameter units.
        * ``posterior_std``: Square root of its diagonal, shape ``(npar,)``.
        * ``averaging_kernel``: Posterior covariance times the data Fisher
          matrix. Its diagonal measures data influence; the matrix need not
          be symmetric in the input parameter coordinates.
        * ``degrees_of_freedom``: Trace of the averaging kernel.
        * ``information_bits``: Gaussian prior-to-posterior entropy reduction.
        * ``singular_values``: Descending singular values of the noise-whitened,
          prior-scaled Jacobian, padded with zeros if ``nobs < npar``.
        * ``parameter_modes``: Orthonormal right singular vectors as rows,
          shape ``(npar, npar)``, in coordinates ``delta_x / prior_std``.
          Small singular values identify weakly constrained combinations.
          Signs and bases within degenerate subspaces are not unique.

    Raises:
        ValueError: Inputs have invalid shapes, complex values, nonfinite
            concrete values, or nonpositive concrete standard deviations.

    Notes:
        Uses an SVD to retain prior uncertainty in unconstrained directions
        without inverting a potentially singular Fisher matrix. No observation
        covariance matrix is materialized. JIT compilation is supported; value
        checks are skipped for traced inputs, which must satisfy the same
        finite/positive preconditions. Prefer JAX 64-bit precision for forecasts
        with very different sensitivity scales. Differentiation through these
        diagnostics is not guaranteed: full-matrix SVD and degenerate singular
        modes impose additional restrictions.

        These diagnostics assume local linearity and Gaussian distributions.
        They do not capture multimodal posteriors or upper limits. Parameters
        controlling the noise covariance require additional Fisher terms and
        are outside this function's scope.

    References:
        Batalha & Wogan (2026), https://arxiv.org/abs/2609.22634, equations
        (7)--(9). Information is returned in bits, including division by ln(2).
    """
    jacobian = jnp.asarray(jacobian)
    noise_std = jnp.asarray(noise_std)
    prior_std = jnp.asarray(prior_std)
    if jacobian.ndim != 2 or min(jacobian.shape) == 0:
        raise ValueError("jacobian must have nonempty shape (nobs, npar).")
    nobs, npar = jacobian.shape
    if noise_std.shape != (nobs,):
        raise ValueError("noise_std must have shape (nobs,).")
    if prior_std.shape != (npar,):
        raise ValueError("prior_std must have shape (npar,).")
    _check_inputs(jacobian=jacobian, noise_std=noise_std, prior_std=prior_std)

    whitened = jacobian / noise_std[:, None]
    scaled = whitened * prior_std[None, :]
    # Full parameter modes for a wide Jacobian, without a large nobs-by-nobs U.
    _, singular_values, modes = jnp.linalg.svd(scaled, full_matrices=nobs < npar)
    if nobs < npar:
        singular_values = jnp.pad(singular_values, (0, npar - nobs))

    # log(1 + s**2) without overflowing s**2 or losing weak-mode information.
    log_precision = jnp.logaddexp(0.0, 2.0 * jnp.log(singular_values))
    mode_variance = jnp.exp(-log_precision)
    mode_gain = -jnp.expm1(-log_precision)
    scaled_cov = (modes.T * mode_variance) @ modes
    scaled_kernel = (modes.T * mode_gain) @ modes
    posterior_cov = prior_std[:, None] * scaled_cov * prior_std[None, :]
    averaging_kernel = prior_std[:, None] * scaled_kernel / prior_std[None, :]
    return {
        "fisher": whitened.T @ whitened,
        "posterior_cov": posterior_cov,
        "posterior_std": jnp.sqrt(jnp.diag(posterior_cov)),
        "averaging_kernel": averaging_kernel,
        "degrees_of_freedom": jnp.sum(mode_gain),
        "information_bits": jnp.sum(log_precision) / (2.0 * jnp.log(2.0)),
        "singular_values": singular_values,
        "parameter_modes": modes,
    }


def orthramp(residual, jacobian, responses, noise_std, *, nonnegative: bool = False):
    """Predict the chi-square improvement from each proposed model extension.

    OrthRAMP (Orthogonal Residual Analysis for Model Proposals) projects
    the whitened residual and candidate responses onto the normal space
    of the fitted model. Rank candidates by decreasing ``delta_chi2``.

    Each column is a separate proposed addition to the same baseline. Include
    the observation operator in both derivatives. Existing parameters are
    locally unconstrained. See ``orthramp_gaussian`` for Gaussian constraints
    on baseline parameters. For fixed correlated noise, prewhiten all three
    inputs with the same factor and pass unit standard deviations.

    The thin SVD discards singular values below a relative tolerance of
    10 * max(nobs, npar) * machine epsilon. The same tolerance applies to
    each normal response relative to its unprojected norm. Use float64 and
    physically scaled parameter coordinates for large or ill-conditioned fits.

    Args:
        residual: Data minus baseline prediction, shape (nobs,).
        jacobian: Derivatives of the free baseline parameters, shape (nobs, npar).
            Use shape (nobs, 0) for a fixed baseline. See ``orthramp_compare``
            to compare several choices of free parameters.
        responses: Derivatives at zero candidate amplitude, shape (nobs, ncand).
        noise_std: Fixed positive independent standard deviations, shape (nobs,).
        nonnegative: Constrain each new amplitude to be nonnegative.

    Returns:
        A dict with numerical rank, whitened normal residual and responses,
        and absorption coefficients (J+ G in whitened coordinates). Per column,
        q is the efficient information, score is the profile likelihood slope,
        eta is the fraction of response power in the normal space, z is the
        signed standardized score, and amplitude and delta_chi2 give the local
        optimum and improvement. A numerically tangent candidate has zero
        improvement and amplitude by convention, with undefined z (NaN).
        A zero response also has undefined eta (NaN).
    """
    r, j, g = _whiten_orthramp(residual, jacobian, responses, noise_std)
    return _project_orthramp(r, j, g, nonnegative)


def _whiten_orthramp(residual, jacobian, responses, noise_std):
    residual, jacobian, responses, noise_std = map(
        jnp.asarray, (residual, jacobian, responses, noise_std)
    )
    if jacobian.ndim != 2 or not jacobian.shape[0]:
        raise ValueError("jacobian must have shape (nobs, npar) with nobs > 0.")
    nobs = jacobian.shape[0]
    if residual.shape != (nobs,) or noise_std.shape != (nobs,):
        raise ValueError("residual and noise_std must have shape (nobs,).")
    if responses.ndim != 2 or responses.shape[0] != nobs or not responses.shape[1]:
        raise ValueError("responses must have nonempty shape (nobs, ncand).")
    _check_inputs(
        residual=residual, jacobian=jacobian, responses=responses, noise_std=noise_std
    )
    r = residual / noise_std
    j = jacobian / noise_std[:, None]
    g = responses / noise_std[:, None]
    return r, j, g


def _project_orthramp(r, j, g, nonnegative):
    # Mask discarded modes to keep static shapes under jit. Never form I - J J+.
    u, s, vt = jnp.linalg.svd(j, full_matrices=False)
    tol = 10 * max(j.shape) * jnp.finfo(s.dtype).eps
    keep = s > tol * s.max(initial=0)
    basis = u * keep
    coordinates = basis.T @ g
    normal = g - basis @ coordinates
    r_perp = r - basis @ (basis.T @ r)
    b = vt.T @ (coordinates / jnp.where(keep, s, 1)[:, None])

    # Reject projection roundoff relative to each candidate's own scale.
    power = jnp.sum(g**2, axis=0)
    q = jnp.sum(normal**2, axis=0)
    resolved = q > tol**2 * power
    normal = jnp.where(resolved, normal, 0)
    q = jnp.where(resolved, q, 0)
    score = normal.T @ r_perp
    safe_q = jnp.where(resolved, q, 1)
    allowed_score = jnp.where(nonnegative, jnp.maximum(score, 0), score)
    amplitude = allowed_score / safe_q
    return {
        "rank": keep.sum(),
        "normal_residual": r_perp,
        "normal_responses": normal,
        "absorption": b,
        "q": q,
        "score": score,
        "eta": jnp.where(power > 0, q / power, jnp.nan),
        "z": jnp.where(resolved, score / jnp.sqrt(safe_q), jnp.nan),
        "amplitude": amplitude,
        "delta_chi2": amplitude * allowed_score,
    }


# Preserve the original public import for existing analyses.
normal_space_diagnostics = orthramp


def orthramp_compare(
    residual,
    jacobian,
    responses,
    noise_std,
    *,
    parameter_names: Sequence[str],
    scenarios: Mapping[str, Sequence[str]],
    nonnegative: bool = False,
):
    """Compare OrthRAMP proposals under different choices of free parameters.

    Give each Jacobian column a unique name in ``parameter_names``. Each
    scenario lists the parameters allowed to adjust. Omitted parameters
    stay fixed and an empty list fixes the entire baseline.

    For example, with ``parameter_names=["amplitude", "rv"]``, use
    ``scenarios={"absolute": ["rv"], "shape": ["rv", "amplitude"]}``.
    The result maps each scenario to its ``orthramp`` result, with rows of
    ``absorption`` in the order listed for that scenario.

    All scenarios share one reference state. If a baseline refit changes
    that state, recompute the residual, Jacobian and candidate responses
    and call ``orthramp`` separately for that fit.
    """

    def check_names(names, field):
        if (
            isinstance(names, str)
            or not isinstance(names, Sequence)
            or any(not isinstance(name, str) or not name.strip() for name in names)
        ):
            raise ValueError(f"{field} must be a sequence of nonempty names.")
        if len(set(names)) != len(names):
            raise ValueError(f"{field} contains duplicate parameter names.")

    check_names(parameter_names, "parameter_names")
    jacobian = jnp.asarray(jacobian)
    if jacobian.ndim != 2 or jacobian.shape[1] != len(parameter_names):
        raise ValueError("parameter_names must contain one name per Jacobian column.")
    if not isinstance(scenarios, Mapping) or not scenarios:
        raise ValueError("scenarios must be a nonempty mapping.")

    index = {name: i for i, name in enumerate(parameter_names)}
    results = {}
    for label, free in scenarios.items():
        if not isinstance(label, str) or not label.strip():
            raise ValueError("Scenario labels must be nonempty strings.")
        check_names(free, f"Scenario {label!r}")
        try:
            columns = [index[name] for name in free]
        except KeyError as exc:
            raise ValueError(f"Unknown parameter {exc} in scenario {label!r}.") from exc
        results[label] = orthramp(
            residual,
            jacobian[:, columns],
            responses,
            noise_std,
            nonnegative=nonnegative,
        )
    return results


def orthramp_gaussian(
    residual,
    jacobian,
    responses,
    noise_std,
    *,
    gaussian_modes,
    mode_mean=None,
    nonnegative: bool = False,
):
    """Score each proposal after fitting free and Gaussian baseline parameters.

    The baseline can change by ``jacobian @ x + gaussian_modes @ u``. The
    coefficients x are free and u has mean ``mode_mean`` and unit covariance.
    For each response g, fit both sets at amplitude zero and again with a
    free candidate amplitude a. The objective is the sum of squared terms
    ``(residual - jacobian @ x - gaussian_modes @ u - a*g) / noise_std``
    and ``u - mode_mean``.

    Args:
        residual: Data minus the reference prediction, shape (nobs,).
        jacobian: Free baseline derivatives only, shape (nobs, nfree).
            Use (nobs, 0) when all adjustments have Gaussian priors.
        responses: Candidate derivatives, shape (nobs, ncand).
        noise_std: Positive observation standard deviations, shape (nobs,).
        gaussian_modes: Baseline responses per standard deviation before
            noise weighting, shape (nobs, nmodes). Use ``J * prior_std``
            for independent parameters or ``J @ L`` for covariance
            ``L @ L.T``. The factor L may be rectangular.
        mode_mean: Prior mean relative to the reference in standardized
            mode coordinates, shape (nmodes,). Defaults to zero.
        nonnegative: Constrain each new amplitude to be nonnegative.

    Returns:
        The ``orthramp`` diagnostics with ``delta_chi2`` renamed to
        ``delta_objective``. Its two signed parts are ``delta_chi2_data``
        and ``delta_chi2_prior``. Positive values indicate a decrease.
        Projection diagnostics use the augmented space. The final nmodes
        rows of the normal residual and responses are prior rows. Rows of
        ``absorption`` follow the free parameters, then the Gaussian modes.
    """
    r, j, g = _whiten_orthramp(residual, jacobian, responses, noise_std)
    modes = jnp.asarray(gaussian_modes)
    if modes.ndim != 2 or modes.shape[0] != r.size:
        raise ValueError("gaussian_modes must have shape (nobs, nmodes).")
    n = modes.shape[1]
    mean = jnp.zeros(n, dtype=r.dtype) if mode_mean is None else jnp.asarray(mode_mean)
    if mean.shape != (n,):
        raise ValueError("mode_mean must have shape (nmodes,).")
    _check_inputs(gaussian_modes=modes, mode_mean=mean)

    # Each extra row contributes (mean_i - u_i)^2 to the objective.
    modes = modes / jnp.asarray(noise_std)[:, None]
    design = jnp.block(
        [
            [j, modes],
            [jnp.zeros((n, j.shape[1]), j.dtype), jnp.eye(n, dtype=modes.dtype)],
        ]
    )
    result = _project_orthramp(
        jnp.concatenate([r, mean]), design, jnp.pad(g, ((0, n), (0, 0))), nonnegative
    )
    # Difference of squares without subtracting two large residual norms.
    change = result["normal_responses"] * result["amplitude"]
    gain = change * (2 * result["normal_residual"][:, None] - change)
    result["delta_chi2_data"] = gain[: r.size].sum(axis=0)
    result["delta_chi2_prior"] = gain[r.size :].sum(axis=0)
    result["delta_objective"] = result.pop("delta_chi2")
    return result
