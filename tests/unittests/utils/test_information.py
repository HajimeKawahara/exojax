"""Check Gaussian forecasts and OrthRAMP against linear inference identities."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from exojax.utils.information import (
    linear_gaussian_diagnostics,
    orthramp,
    orthramp_compare,
    orthramp_gaussian,
)


def test_correlated_linear_gaussian_posterior():
    jacobian = np.array([[1.0, 2.0], [0.5, -1.0], [-0.5, 1.5]])
    noise_std = np.array([0.3, 0.5, 0.7])
    prior_std = np.array([0.4, 2.0])
    result = linear_gaussian_diagnostics(jacobian, noise_std, prior_std)

    fisher = jacobian.T @ np.diag(noise_std**-2) @ jacobian
    precision = fisher + np.diag(prior_std**-2)
    covariance = np.linalg.solve(precision, np.eye(2))
    averaging_kernel = covariance @ fisher
    information_bits = (
        2.0 * np.log(prior_std).sum() - np.linalg.slogdet(covariance)[1]
    ) / (2.0 * np.log(2.0))

    assert_allclose(result["fisher"], fisher, rtol=1e-12)
    assert_allclose(result["posterior_cov"], covariance, rtol=1e-12)
    assert_allclose(result["posterior_std"], np.sqrt(np.diag(covariance)), rtol=1e-12)
    assert_allclose(result["averaging_kernel"], averaging_kernel, rtol=1e-12)
    assert_allclose(
        result["degrees_of_freedom"], np.trace(averaging_kernel), rtol=1e-12
    )
    assert_allclose(result["information_bits"], information_bits, rtol=1e-12)


def test_scalar_information_is_in_bits():
    result = linear_gaussian_diagnostics([[2.0]], [2.0], [np.sqrt(3.0)])

    assert_allclose(result["posterior_cov"], [[0.75]], rtol=1e-12)
    assert_allclose(result["averaging_kernel"], [[0.75]], rtol=1e-12)
    assert_allclose(result["degrees_of_freedom"], 0.75, rtol=1e-12)
    assert_allclose(result["information_bits"], 1.0, rtol=1e-12)


@pytest.mark.parametrize("row_weights", [(1.0,), (1.0, -2.0, 0.5, 0.0)])
def test_rank_deficient_model_preserves_unconstrained_modes(row_weights):
    row_weights = np.asarray(row_weights)
    jacobian = row_weights[:, None] * np.array([[1.0, 2.0, 0.0]])
    noise_std = np.full(len(row_weights), 2.0)
    prior_std = np.array([2.0, 3.0, 4.0])
    result = linear_gaussian_diagnostics(jacobian, noise_std, prior_std)

    # The Sherman-Morrison formula gives the covariance for a rank-one update.
    direction = np.array([1.0, 3.0, 0.0])
    strength = row_weights @ row_weights
    expected = np.eye(3) - (
        strength * np.outer(direction, direction)
        / (1.0 + strength * (direction @ direction))
    )
    normalized_cov = result["posterior_cov"] / np.outer(prior_std, prior_std)
    assert_allclose(normalized_cov, expected, rtol=1e-12, atol=1e-12)

    singular_values = np.asarray(result["singular_values"])
    modes = np.asarray(result["parameter_modes"])
    assert singular_values.shape == (3,)
    assert modes.shape == (3, 3)
    assert_allclose(singular_values, [np.sqrt(10.0 * strength), 0.0, 0.0], atol=1e-12)
    assert_allclose(modes @ modes.T, np.eye(3), atol=1e-12)
    whitened = jacobian * prior_std[None, :] / noise_std[:, None]
    assert_allclose(whitened @ modes[1:].T, 0.0, atol=1e-12)
    assert_allclose(normalized_cov @ modes[1:].T, modes[1:].T, atol=1e-12)
    assert_allclose(result["posterior_std"][2], prior_std[2], rtol=1e-12)


def test_no_sensitivity_returns_the_prior():
    prior_std = np.array([0.1, 2.0, 5.0])
    result = linear_gaussian_diagnostics(np.zeros((2, 3)), [1.0, 2.0], prior_std)

    assert_allclose(result["posterior_cov"], np.diag(prior_std**2), atol=1e-12)
    assert_allclose(result["posterior_std"], prior_std, atol=1e-12)
    for name in (
        "fisher",
        "averaging_kernel",
        "degrees_of_freedom",
        "information_bits",
        "singular_values",
    ):
        assert_allclose(result[name], 0.0, atol=1e-12)
    modes = result["parameter_modes"]
    assert_allclose(modes @ modes.T, np.eye(3), atol=1e-12)


def test_parameter_and_observation_units_do_not_change_information():
    jacobian = np.array([[1.0, 2.0], [-0.5, 3.0], [2.0, -1.0]])
    noise_std = np.array([0.5, 1.0, 2.0])
    prior_std = np.array([2.0, 0.2])
    result = linear_gaussian_diagnostics(jacobian, noise_std, prior_std)

    # Re-express each parameter in a different unit and the data in a new unit.
    parameter_scale = np.array([1000.0, 0.01])
    data_scale = 1e6
    rescaled = linear_gaussian_diagnostics(
        data_scale * jacobian / parameter_scale,
        data_scale * noise_std,
        parameter_scale * prior_std,
    )
    for name in ("degrees_of_freedom", "information_bits", "singular_values"):
        assert_allclose(rescaled[name], result[name], rtol=1e-12)
    assert_allclose(
        rescaled["posterior_cov"],
        result["posterior_cov"] * np.outer(parameter_scale, parameter_scale),
        rtol=1e-12,
    )
    assert_allclose(
        rescaled["posterior_std"],
        result["posterior_std"] * parameter_scale,
        rtol=1e-12,
    )
    assert_allclose(
        rescaled["averaging_kernel"],
        result["averaging_kernel"]
        * parameter_scale[:, None]
        / parameter_scale[None, :],
        rtol=1e-12,
    )


def test_independent_observation_adds_information():
    prior_std = np.array([1.0, 2.0])
    initial = linear_gaussian_diagnostics([[1.0, 1.0]], [0.5], prior_std)
    extended = linear_gaussian_diagnostics(
        [[1.0, 1.0], [1.0, -1.0]], [0.5, 0.5], prior_std
    )

    assert np.all(np.asarray(extended["posterior_std"]) < initial["posterior_std"])
    assert extended["information_bits"] > initial["information_bits"]
    assert extended["degrees_of_freedom"] > initial["degrees_of_freedom"]
    covariance_reduction = initial["posterior_cov"] - extended["posterior_cov"]
    assert np.linalg.eigvalsh(covariance_reduction).min() >= -1e-12


def test_jit_with_automatically_differentiated_model():
    def spectrum(theta):
        return jnp.array([theta[0] * theta[1], jnp.exp(theta[0]), theta[1] ** 2])

    theta = jnp.array([0.2, 0.5])
    jacobian = jax.jacfwd(spectrum)(theta)
    noise_std = jnp.array([0.1, 0.2, 0.3])
    prior_std = jnp.array([0.5, 1.0])
    eager = linear_gaussian_diagnostics(jacobian, noise_std, prior_std)
    compiled = jax.jit(linear_gaussian_diagnostics)(jacobian, noise_std, prior_std)

    for name in eager:
        assert_allclose(compiled[name], eager[name], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "jacobian, noise_std, prior_std",
    [
        ([1.0, 2.0], [1.0, 1.0], [1.0]),
        (np.ones((2, 2)), [1.0], [1.0, 1.0]),
        (np.ones((2, 2)), [1.0, 1.0], [1.0]),
        (np.ones((2, 2)), [[1.0, 1.0]], [1.0, 1.0]),
        (np.ones((2, 2)), [1.0, 1.0], [[1.0, 1.0]]),
        (np.empty((0, 2)), [], [1.0, 1.0]),
        (np.empty((2, 0)), [1.0, 1.0], []),
    ],
)
def test_invalid_shapes_raise(jacobian, noise_std, prior_std):
    with pytest.raises(ValueError):
        linear_gaussian_diagnostics(jacobian, noise_std, prior_std)


@pytest.mark.parametrize("argument", ["jacobian", "noise_std", "prior_std"])
@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_nonfinite_inputs_raise(argument, invalid_value):
    inputs = {
        "jacobian": np.ones((2, 2)),
        "noise_std": np.ones(2),
        "prior_std": np.ones(2),
    }
    inputs[argument].flat[0] = invalid_value
    with pytest.raises(ValueError):
        linear_gaussian_diagnostics(**inputs)


@pytest.mark.parametrize("argument", ["noise_std", "prior_std"])
@pytest.mark.parametrize("invalid_value", [0.0, -1.0])
def test_nonpositive_standard_deviations_raise(argument, invalid_value):
    inputs = {
        "jacobian": np.ones((2, 2)),
        "noise_std": np.ones(2),
        "prior_std": np.ones(2),
    }
    inputs[argument][0] = invalid_value
    with pytest.raises(ValueError):
        linear_gaussian_diagnostics(**inputs)


@pytest.mark.parametrize("argument", ["jacobian", "noise_std", "prior_std"])
def test_complex_inputs_raise(argument):
    inputs = {
        "jacobian": np.ones((2, 2)),
        "noise_std": np.ones(2),
        "prior_std": np.ones(2),
    }
    inputs[argument] = inputs[argument].astype(complex)
    with pytest.raises((TypeError, ValueError)):
        linear_gaussian_diagnostics(**inputs)


def test_orthramp_three_bins():
    # Section 5 of the normal-space note. The mean absorption shifts the intercept.
    jac = np.array([[1, -1], [1, 0], [1, 1]])
    g = np.array([[-1], [-3], [-1]])
    out = orthramp([0.5, -1, 0.5], jac, g, [1, 1, 1])
    assert_allclose(out["normal_responses"][:, 0], [2 / 3, -4 / 3, 2 / 3])
    assert_allclose(out["absorption"][:, 0], [-5 / 3, 0], atol=1e-14)
    assert_allclose(out["q"], [8 / 3])
    assert_allclose(out["eta"], [8 / 33])
    assert_allclose(out["score"], [2])
    assert_allclose(out["z"], [np.sqrt(1.5)])
    assert_allclose(out["amplitude"], [0.75])
    assert_allclose(out["delta_chi2"], [1.5])


def test_orthramp_matches_independent_weighted_refits():
    # A rank-deficient baseline and a residual with a nonzero tangent component.
    jac = np.array([[1, 2], [2, 4], [1, 2], [0, 0]])
    candidates = np.array([[2, 0], [1, -1], [0, 2], [1, 2]])
    sigma = np.array([1.0, 0.5, 2.0, 0.2])
    residual = np.array([0.1, -0.4, 2.0, -0.3])
    out = jax.jit(orthramp)(residual, jac, candidates, sigma)
    j, g, r = jac / sigma[:, None], candidates / sigma[:, None], residual / sigma
    normal = out["normal_responses"]
    assert out["rank"] == 1
    assert_allclose(j.T @ normal, 0, atol=1e-13)
    assert_allclose(j @ out["absorption"] + normal, g, atol=1e-13)
    r0 = r - j @ np.linalg.lstsq(j, r, rcond=None)[0]
    assert_allclose(out["normal_residual"], r0)
    for i, column in enumerate(g.T):
        model = np.column_stack([j, column])
        solution = np.linalg.lstsq(model, r, rcond=None)[0]
        r1 = r - model @ solution
        assert_allclose(out["amplitude"][i], solution[-1])
        assert_allclose(out["delta_chi2"][i], r0 @ r0 - r1 @ r1)


def test_orthramp_nonnegative_rejects_wrong_sign_and_degenerate_candidates():
    g = np.array([1.0, -1.0, 0.0])
    candidates = np.column_stack([g, -2 * g, np.ones(3), np.zeros(3)])
    out = orthramp(g, np.ones((3, 1)), candidates, np.ones(3), nonnegative=True)
    assert_allclose(out["q"], [2, 8, 0, 0])
    assert_allclose(out["z"], [np.sqrt(2), -np.sqrt(2), np.nan, np.nan])
    assert_allclose(out["eta"], [1, 1, 0, np.nan])
    assert_allclose(out["amplitude"], [1, 0, 0, 0])
    assert_allclose(out["delta_chi2"], [2, 0, 0, 0])


@pytest.mark.parametrize(
    "field, value",
    [
        ("residual", [[1], [1]]),
        ("jacobian", [1, 1]),
        ("responses", [1, 1]),
        ("responses", [[1], [np.inf]]),
        ("noise_std", [1, 0]),
    ],
)
def test_orthramp_invalid_inputs(field, value):
    inputs = dict(
        residual=[1, 1], jacobian=[[1], [1]], responses=[[1], [1]], noise_std=[1, 1]
    )
    inputs[field] = value
    with pytest.raises(ValueError, match=field):
        orthramp(**inputs)


def test_orthramp_compare_matches_named_refits():
    amplitude = np.array([1.0, 2.0, 1.0])
    rv = np.array([-1.0, 0.0, 1.0])
    jac = np.column_stack([amplitude, rv])
    residual = amplitude + rv
    responses = np.column_stack([amplitude, -amplitude, rv])
    sigma = np.array([1.0, 2.0, 1.0])

    @jax.jit
    def compare(j):
        return orthramp_compare(
            residual,
            j,
            responses,
            sigma,
            parameter_names=["amplitude", "rv"],
            scenarios={"fixed": [], "absolute": ["rv"], "shape": ["rv", "amplitude"]},
            nonnegative=True,
        )

    results = compare(jac)
    assert results["fixed"]["rank"] == 0
    assert results["fixed"]["absorption"].shape == (0, 3)
    assert_allclose(results["fixed"]["delta_chi2"], [3, 0, 2])
    assert_allclose(results["absolute"]["delta_chi2"], [3, 0, 0])
    assert_allclose(results["shape"]["delta_chi2"], [0, 0, 0])
    for label, columns in [("absolute", [1]), ("shape", [1, 0])]:
        expected = orthramp(
            residual, jac[:, columns], responses, sigma, nonnegative=True
        )
        for key in expected:
            assert_allclose(results[label][key], expected[key], atol=1e-13)


@pytest.mark.parametrize(
    "names, scenarios",
    [
        (["rv"], {"test": ["rv"]}),
        (["rv", "rv"], {"test": ["rv"]}),
        (["rv", "width"], {}),
        (["rv", "width"], {"test": ["missing"]}),
        (["rv", "width"], {"test": ["rv", "rv"]}),
        (["rv", "width"], {"test": "rv"}),
    ],
)
def test_orthramp_compare_rejects_invalid_names(names, scenarios):
    with pytest.raises(ValueError):
        orthramp_compare(
            [1, 2],
            np.eye(2),
            [[1], [1]],
            [1, 1],
            parameter_names=names,
            scenarios=scenarios,
        )


def test_orthramp_gaussian_line_strength():
    # A line of strength 8 with unit prior width is measured as 10 +/- 1.
    out = orthramp_gaussian(
        [2.0],
        np.empty((1, 0)),
        [[1.0, -1.0]],
        [1.0],
        gaussian_modes=[[1.0]],
        nonnegative=True,
    )
    assert_allclose(out["q"], [0.5, 0.5])
    assert_allclose(out["z"], [np.sqrt(2), -np.sqrt(2)])
    assert_allclose(out["amplitude"], [2, 0])
    assert_allclose(out["delta_chi2_data"], [1, 0])
    assert_allclose(out["delta_chi2_prior"], [1, 0])
    assert_allclose(out["delta_objective"], [2, 0])


def test_orthramp_gaussian_matches_correlated_noise_refits():
    residual = np.array([1.0, -2.0, 0.5, 3.0, -0.6])
    jac = np.ones((5, 1))
    modes = np.array([[1, 1], [0, 1], [1, 1], [0, -0.5], [1, 0]])
    mean = np.array([0.5, -0.25])
    responses = np.array([[1, -0.5], [1, 1], [0, 0.25], [-1, 0.8], [0.1, 1]])
    sigma = np.array([0.5, 1.0, 2.0, 1.5, 0.75])
    out = jax.jit(orthramp_gaussian)(
        residual, jac, responses, sigma, gaussian_modes=modes, mode_mean=mean
    )

    # Independently eliminate the Gaussian coefficients using the data covariance.
    y = residual - modes @ mean
    cov = np.diag(sigma**2) + modes @ modes.T

    def refit(design):
        weighted = np.linalg.solve(cov, design)
        coeff = np.linalg.solve(weighted.T @ design, weighted.T @ y)
        r = y - design @ coeff
        shift = modes.T @ np.linalg.solve(cov, r)
        data = (r - modes @ shift) / sigma
        return coeff, data @ data, shift @ shift

    _, data0, prior0 = refit(jac)
    for i, response in enumerate(responses.T):
        coeff, data, prior = refit(np.column_stack([jac, response]))
        assert_allclose(out["amplitude"][i], coeff[-1])
        assert_allclose(out["delta_chi2_data"][i], data0 - data)
        assert_allclose(out["delta_chi2_prior"][i], prior0 - prior)
        assert_allclose(out["delta_objective"][i], data0 + prior0 - data - prior)
    assert np.all(out["delta_chi2_prior"] < 0)


def test_orthramp_gaussian_without_modes_recovers_orthramp():
    args = ([1, -1], [[1], [1]], [[1, 1], [-1, 1]], [1, 2])
    out = orthramp_gaussian(*args, gaussian_modes=np.empty((2, 0)))
    expected = orthramp(*args)
    assert_allclose(out["delta_objective"], expected.pop("delta_chi2"))
    assert_allclose(out["delta_chi2_data"], out["delta_objective"])
    assert_allclose(out["delta_chi2_prior"], 0)
    for key in expected:
        assert_allclose(out[key], expected[key])


@pytest.mark.parametrize(
    "modes, mean, field",
    [
        ([1, 2], None, "gaussian_modes"),
        ([[1]], None, "gaussian_modes"),
        ([[1], [np.nan]], None, "gaussian_modes"),
        ([[1], [1]], [0, 0], "mode_mean"),
        ([[1], [1]], [np.inf], "mode_mean"),
    ],
)
def test_orthramp_gaussian_invalid_inputs(modes, mean, field):
    with pytest.raises(ValueError, match=field):
        orthramp_gaussian(
            [1, 2],
            np.empty((2, 0)),
            [[1], [1]],
            [1, 1],
            gaussian_modes=modes,
            mode_mean=mean,
        )
