"""Finite RCE correspondence checks against the shared native definitions.

The small radiation and entropy callbacks below are synthetic fixtures. They
exercise interfaces and local derivatives, not opacity, a real atmosphere,
global convergence or differentiability across a convective switch.
"""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytest.importorskip("mceg.schema_v06")
sp = pytest.importorskip("sympy")
from mceg import load_contract, to_sympy

from exojax.atm.rce import rce_residual, solve_rce
from exojax.atm.rce_device import (
    ColumnEvaluation, _scaled_residual, make_device_rce_solver,
    make_gradient_evaluator,
)
from exojax.atm.rce_implicit import make_implicit_rce_solver
from exojax.atm.rce_device_implicit import (
    DerivativeStatus, make_device_implicit_rce_solver,
)

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = load_contract(ROOT / "mceg/contracts/radiative_convective_equilibrium.yaml")
RELATIONS = {item.id.rsplit(".", 1)[-1]: to_sympy(item.sympy)
             for item in CONTRACT.equations}
PRESSURE = np.array([1., 4., 16.])
BOUNDARIES = np.array([.5, 2., 16.])


@pytest.fixture(autouse=True)
def precision(isolated_test_environment):
    yield


def evaluate(expression, **values):
    arguments = sorted(expression.free_symbols, key=lambda symbol: symbol.name)
    return sp.lambdify(arguments, expression, "numpy")(
        *(values[symbol.name] for symbol in arguments))


def rhs(name, **values):
    return evaluate(RELATIONS[name].rhs, **values)


def flux(temperature, bottom, parameters):
    """Synthetic radiation with dimensionless parameter coordinates.

    The first three coordinates are numerical flux/coefficient magnitudes
    divided by 1 erg s^-1 cm^-2; the fourth is the dimensionless gradient.
    """
    values = jnp.log(jnp.append(temperature, bottom))
    return jnp.concatenate(((temperature[:1] / 300.)**4,
                            parameters[1:3] * jnp.diff(values)))


def options():
    return dict(pressure_bar=PRESSURE[:-1], pressure_boundaries_bar=BOUNDARIES,
                temperature_initial=np.array([250., 350.]), bottom_temperature_initial=400.,
                internal_flux=lambda parameters: parameters[0],
                flux_atol=1.e-10, flux_rtol=0.)


def temperatures(state):
    return jnp.append(state.temperature, state.bottom_temperature)


@pytest.mark.parametrize("mask", [[False, False], [False, True], [True, False]])
def test_gradient_and_asymmetric_fixed_mask_residuals(mask):
    parameters = jnp.array([1.7, 4., .8, .25])
    values = jnp.log(jnp.array([320., 410., 590.]))
    scale, stability_scale = .3, .07
    critical = lambda t, tb: parameters[3] + .02 * t / 300.
    radiation = lambda t, tb: flux(t, tb, parameters)
    reference_gradient = rhs("gradient_excess", T_upper=np.exp(values[:-1]),
        T_lower=np.exp(values[1:]), P_upper=PRESSURE[:-1], P_lower=PRESSURE[1:],
        nabla_neutral=critical(np.exp(values[:-1]), np.exp(values[-1])))
    radiative = np.asarray(radiation(np.exp(values[:-1]), np.exp(values[-1])))
    expected = np.r_[rhs("top_residual", F_rad_top=radiative[0], F_int=parameters[0], flux_scale=scale),
        rhs("fixed_mask_residual", m=np.asarray(mask, dtype=int), g=reference_gradient,
            stability_scale=stability_scale, F_rad=radiative[1:], F_int=parameters[0], flux_scale=scale)]
    column = make_gradient_evaluator(PRESSURE[:-1], PRESSURE[-1], flux,
        lambda t, tb, p: critical(t, tb))(np.exp(values[:-1]), np.exp(values[-1]), parameters)
    np.testing.assert_allclose(column.stability_excess, reference_gradient, atol=1.e-14)
    np.testing.assert_allclose(_scaled_residual(column, jnp.array(mask), parameters[0], scale,
        stability_scale), expected, atol=1.e-13)
    function = lambda u: rce_residual(u, PRESSURE[:-1], PRESSURE[-1], parameters[0],
        radiation, critical, jnp.array(mask), scale, stability_scale)
    np.testing.assert_allclose(function(values), expected, atol=1.e-13)
    direction = jnp.array([.13, -.07, .04])
    tangent = jax.jvp(function, (values,), (direction,))[1]
    h = 1.e-5
    np.testing.assert_allclose(tangent, (function(values+h*direction)-function(values-h*direction))/(2*h),
        rtol=2.e-8, atol=2.e-9)


def assert_complementarity(state, parameters):
    rad, conv = np.asarray(state.radiative_flux), np.asarray(state.convective_flux)
    excess = np.asarray(state.stability_residual if hasattr(state, "stability_residual")
                        else state.gradient_residual)
    balance = RELATIONS["flux_balance"]
    np.testing.assert_allclose(evaluate(balance.lhs-balance.rhs, F_rad=rad, F_conv=conv,
        F_int=parameters[0]), 0., atol=1.e-9)
    np.testing.assert_allclose(evaluate(RELATIONS["top_convection"].lhs, F_conv_top=conv[0]), 0.)
    expected = rhs("convective_flux_recovery", m=np.asarray(state.convective_mask, dtype=int),
        F_int=parameters[0], F_rad=rad[1:])
    np.testing.assert_allclose(conv[1:], expected, atol=1.e-10)
    # Test the catalog inequalities at the declared numerical tolerance.
    assert np.all(conv[1:] >= -1.e-10) and np.all(excess <= 1.e-10)
    np.testing.assert_allclose(conv[1:] * excess, 0., atol=1.e-10)


def test_shared_complementarity_accepts_only_the_admissible_exact_branches():
    for convection, excess, admissible in (
        (2., 0., True), (0., -.3, True), (-2., 0., False),
        (2., -.3, False), (0., .3, False),
    ):
        assert bool(evaluate(RELATIONS["complementarity"], F_conv=convection, g=excess)) == admissible


def test_host_and_device_mixed_equilibrium_preserve_flux_and_signs():
    parameters = jnp.array([1., 4., 1., .25])
    device = make_device_rce_solver(**options(), stability_atol=1.e-10,
        evaluate_column=make_gradient_evaluator(PRESSURE[:-1], PRESSURE[-1], flux,
            lambda t, tb, p: p[3]))(parameters)
    host_options = dict(options(), internal_flux=float(parameters[0]))
    host = solve_rce(**host_options, gradient_atol=1.e-10,
        radiative_flux=lambda t, tb: flux(t, tb, parameters), neutral_gradient=parameters[3])
    assert host.converged and device.converged
    np.testing.assert_array_equal(device.convective_mask, [False, True])
    np.testing.assert_array_equal(host.convective_mask, device.convective_mask)
    np.testing.assert_allclose(temperatures(host), temperatures(device), rtol=2.e-12)
    for state in (host, device):
        assert_complementarity(state, parameters)


def load_entropy_adapter():
    path = ROOT / "examples/_rce_entropy.py"
    spec = importlib.util.spec_from_file_location("rce_contract_entropy", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("entropy_scale", [1000., 13000.])
def test_actual_entropy_adapter_uses_mass_specific_scale_and_bottom_connection(entropy_scale):
    module = load_entropy_adapter()
    parameter = jnp.array([1., 4., 1., .25])
    values = jnp.array([310., 405., 570.])
    chemistry = SimpleNamespace(pressure_bar=jnp.asarray(PRESSURE))

    def entropy(temperature, metal, co):
        # A smooth synthetic mass-specific entropy in J kg^-1 K^-1.
        specific = 9000.*jnp.log(temperature/300.)-2500.*jnp.log(chemistry.pressure_bar)
        return module.EquilibriumEntropyState(None, specific, jnp.ones(3, dtype=bool), jnp.zeros(3, dtype=int))

    prepared = module.PreparedEquilibriumEntropy(chemistry, None, entropy_scale, entropy)
    evaluator = module.make_entropy_evaluator(prepared,
        lambda t, tb, p, chemistry: flux(t, tb, p), lambda p: (0., 0.))
    actual = evaluator(values[:-1], values[-1], parameter)
    specific = entropy(values, 0., 0.).specific_entropy
    expected = rhs("entropy_excess", s_upper=specific[:-1], s_lower=specific[1:],
        s_ref=entropy_scale, P_upper=PRESSURE[:-1], P_lower=PRESSURE[1:])
    assert actual.physics_valid
    np.testing.assert_allclose(actual.stability_excess, expected, atol=1.e-14)
    np.testing.assert_allclose(actual.net_flux, flux(values[:-1], values[-1], parameter), atol=1.e-14)


def implicit_solver(kind):
    if kind == "host":
        return make_implicit_rce_solver(**options(), radiative_flux=flux,
            neutral_gradient=lambda t, tb, p: p[3], gradient_atol=1.e-10)
    return make_device_implicit_rce_solver(**options(),
        evaluate_column=make_gradient_evaluator(PRESSURE[:-1], PRESSURE[-1], flux,
            lambda t, tb, p: p[3]), stability_atol=1.e-10)


@pytest.mark.parametrize("kind", ["host", "device"])
def test_strict_branch_implicit_jvp_vjp_and_shared_tangent_equation(kind):
    solve = implicit_solver(kind)
    parameter = jnp.array([1., 4., 1., .25])
    direction = jnp.array([.13, .07, -.11, .003])
    result = solve(parameter)
    state = result if kind == "host" else result.state
    assert state.converged
    if kind == "device":
        assert result.derivative_valid and result.derivative_status == DerivativeStatus.VALID
    np.testing.assert_array_equal(state.convective_mask, [False, True])

    def function(p):
        output = solve(p)
        return jnp.log(temperatures(output if kind == "host" else output.state))

    values, tangent = jax.jvp(function, (parameter,), (direction,))
    residual = lambda u, p: rce_residual(u, PRESSURE[:-1], PRESSURE[-1], p[0],
        lambda t, tb: flux(t, tb, p), p[3], state.convective_mask)
    a = np.asarray(jax.jacfwd(residual, argnums=0)(values, parameter))
    b = np.asarray(jax.jacfwd(residual, argnums=1)(values, parameter))
    d = np.asarray(jax.jacfwd(function)(parameter))
    equation = RELATIONS["implicit_tangent"]
    # Evaluate the imported component equation for every row and parameter.
    names = {symbol.name: symbol for symbol in equation.free_symbols}
    for i in range(3):
        for k in range(4):
            expression = (equation.lhs-equation.rhs).subs({names["i"]: i, names["a"]: k, names["N"]: 2}).doit()
            numeric = expression.replace(lambda item: item.is_Function,
                lambda item: sp.Float({"A": a, "B": b, "D": d}[item.func.__name__][tuple(map(int, item.args))]))
            assert abs(float(numeric)) < 1.e-11
    h = 1.e-4
    np.testing.assert_allclose(tangent, (function(parameter+h*direction)-function(parameter-h*direction))/(2*h),
        rtol=2.e-7, atol=2.e-9)
    weights = jnp.array([.4, -.3, 1.2])
    vjp = jax.grad(lambda p: jnp.dot(weights, function(p)))(parameter)
    np.testing.assert_allclose(jnp.dot(vjp, direction), jnp.dot(weights, tangent), atol=1.e-12)


def test_primal_convergence_at_a_switch_does_not_certify_a_derivative():
    def column(t, tb, parameter):
        return ColumnEvaluation(jnp.array([t[0]/300., tb/(300.*4.**.25)]),
            jnp.array([jnp.log(tb/t[0])/jnp.log(4.)-.25]), True, 0)
    solve = make_device_implicit_rce_solver([1.], [.5, 4.], [300.], 300.*4.**.25,
        lambda p: p, column, flux_atol=1.e-10, flux_rtol=0., stability_atol=1.e-10)
    result = solve(jnp.array(1.))
    assert result.state.converged
    assert not result.derivative_valid
    assert result.derivative_status == DerivativeStatus.CONVECTIVE_SWITCH
    _, derivative = jax.jvp(lambda p: solve(p).state.temperature,
                            (jnp.array(1.),), (jnp.array(1.),))
    assert np.all(np.isnan(derivative))
