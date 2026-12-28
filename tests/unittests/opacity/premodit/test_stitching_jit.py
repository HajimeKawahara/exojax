"""Stitched opacity values, derivatives, and reuse of compiled kernels."""

from __future__ import annotations

from copy import copy

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exojax.database.contracts import Lines, MDBMeta, MDBSnapshot
from exojax.opacity import OpaPremodit


@pytest.fixture
def make_opa():
    def build(diffmode=0, nstitch=2):
        snapshot = MDBSnapshot(
            meta=MDBMeta(
                dbtype="exomol",
                molmass=28.0,
                T_gQT=np.array([200.0, 600.0, 900.0, 1500.0]),
                gQT=np.array([50.0, 150.0, 260.0, 550.0]),
            ),
            lines=Lines(
                nu_lines=np.array([1000.4, 1001.1, 1002.2, 1003.8]),
                elower=np.array([40.0, 170.0, 350.0, 800.0]),
                line_strength_ref_original=np.array([1e-23, 2e-23, 3e-23, 1e-23]),
            ),
            n_Texp=np.array([0.4, 0.5, 0.6, 0.7]),
            alpha_ref=np.array([0.04, 0.05, 0.07, 0.08]),
        )
        opa = OpaPremodit.from_snapshot(
            snapshot,
            np.geomspace(1000.0, 1004.0, 64),
            diffmode=diffmode,
            nstitch=nstitch,
            cutwing=0.25,
            allow_32bit=True,
            broadening_resolution={"mode": "minmax", "value": None},
        )
        opa.manual_setting(100.0, 800.0, 1000.0, Tmin=700.0, Tmax=1200.0)
        return opa

    return build


@pytest.mark.parametrize("enable_x64", [False, True])
@pytest.mark.parametrize("diffmode", [0, 1, 2])
@pytest.mark.parametrize("nstitch", [2, 4])
def test_stitched_values_and_temperature_pressure_gradients(
    make_opa, enable_x64, diffmode, nstitch
):
    jax.config.update("jax_enable_x64", enable_x64)
    opa = make_opa(diffmode, nstitch)
    parameters = jnp.array([[0.85, 1.1], [0.3, 1.0]])
    weights = jnp.linspace(0.5, 1.5, len(opa.nu_grid))

    def matrix(parameters):
        return opa.xsmatrix(1000.0 * parameters[0], parameters[1])

    def vectors(parameters):
        return jnp.stack([
            opa.xsvector(1000.0 * t, p)
            for t, p in zip(parameters[0], parameters[1])
        ])

    tolerance = 1e-11 if enable_x64 else 2e-5
    actual = np.asarray(matrix(parameters))
    expected = np.asarray(vectors(parameters))
    absolute_tolerance = 1e-32
    if not enable_x64:
        # Float32 FFT roundoff in faint wings scales with each layer's peak,
        # not its local opacity. Keep the relative check for stronger features.
        scale = np.max(np.abs(expected), axis=-1, keepdims=True)
        actual, expected = actual / scale, expected / scale
        absolute_tolerance = 4 * np.finfo(expected.dtype).eps
    np.testing.assert_allclose(
        actual, expected, rtol=tolerance, atol=absolute_tolerance
    )

    def objective(parameters):
        return jnp.sum(matrix(parameters) * weights) / 1e-22

    gradient = jax.jit(jax.grad(objective))(parameters)
    vector_gradient = jax.jit(jax.grad(
        lambda p: jnp.sum(vectors(p) * weights) / 1e-22
    ))(parameters)
    assert np.all(np.isfinite(gradient))
    np.testing.assert_allclose(
        gradient, vector_gradient,
        rtol=1e-11 if enable_x64 else 1e-4, atol=tolerance
    )

    direction = jnp.array([[0.2, -0.3], [0.1, 0.2]])
    step = 1e-4 if enable_x64 else 1e-2
    finite_difference = (
        objective(parameters + step * direction)
        - objective(parameters - step * direction)
    ) / (2 * step)
    np.testing.assert_allclose(
        jnp.sum(gradient * direction), finite_difference,
        rtol=3e-5 if enable_x64 else 5e-3, atol=1e-6,
    )


@pytest.mark.parametrize("method", ["xsvector", "xsmatrix"])
def test_stitching_reuses_trace_and_reads_changed_arrays(make_opa, method):
    opa = make_opa()
    kernels = getattr(opa, method + "_stitch")
    kernel = kernels[opa.diffmode]
    traces = []

    def counted_kernel(*args):
        traces.append(None)
        return kernel(*args)

    kernels[opa.diffmode] = counted_kernel
    temperature, pressure = jnp.asarray(850.0), jnp.asarray(0.3)
    if method == "xsmatrix":
        temperature = jnp.array([850.0, 1100.0])
        pressure = jnp.array([0.3, 1.0])
    evaluate = getattr(opa, method)
    first = evaluate(temperature, pressure).block_until_ready()
    assert len(traces) == 1
    changed = evaluate(temperature + 10.0, pressure).block_until_ready()
    assert len(traces) == 1
    assert not np.array_equal(first, changed)

    # Same-shaped tables must be runtime inputs, even across calculator copies.
    other = copy(opa)
    other.lbd_coeff_reshaped = opa.lbd_coeff_reshaped + np.log(2.0)
    doubled = getattr(other, method)(temperature, pressure).block_until_ready()
    assert len(traces) == 1
    np.testing.assert_allclose(doubled, 2.0 * first, rtol=1e-12, atol=1e-34)
    np.testing.assert_array_equal(evaluate(temperature, pressure), first)


def test_transformed_matrix_keeps_sequential_checkpointed_stitches(make_opa):
    """Guard the memory contract without a backend-specific byte threshold."""
    opa = make_opa(nstitch=4)
    jaxpr = jax.make_jaxpr(opa.xsmatrix)(
        jnp.array([850.0, 1100.0]), jnp.array([0.3, 1.0])
    ).jaxpr
    # The stitch scan must stay directly visible to the enclosing transform.
    # A nested JIT can stage extra LBD residuals before compilation on the GPU.
    scans = [eqn for eqn in jaxpr.eqns if eqn.primitive.name == "scan"]
    assert len(scans) == 2  # Opacity evaluation, then overlap-and-add.
    assert scans[0].params["length"] == opa.nstitch
    assert scans[0].params["unroll"] == 1
    body = scans[0].params["jaxpr"].jaxpr
    remat = [eqn for eqn in body.eqns if eqn.primitive.name == "remat2"]
    assert len(remat) == 1
    assert remat[0].params["policy"] is (
        jax.checkpoint_policies.dots_with_no_batch_dims_saveable
    )
