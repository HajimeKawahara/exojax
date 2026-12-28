"""Compare synchronized variable Gaussian timings with the original scan.

Run with PYTHONPATH=src and JAX_PLATFORMS=cpu or cuda. Compilation is excluded
from the alternating steady-state timings; inputs need no external datasets.
"""

from __future__ import annotations

import argparse
import json
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from exojax.postproc.response import ipgauss_variable_sampling
from exojax.utils.constants import c


@jax.jit
def original_response(nusd, nus, spectrum, beta_variable, rv):
    """Preserve the pre-optimization implementation for the comparison."""
    def step(carry, arr):
        nusd_each, beta_each = arr
        dvgrid = c * jnp.log(nusd_each / nus)
        kernel = jnp.exp(-((dvgrid + rv) ** 2) / (2.0 * beta_each**2))
        kernel = kernel / jnp.sum(kernel)
        return carry, kernel @ spectrum

    mat = jnp.vstack([nusd, beta_variable]).T
    return jax.lax.scan(step, 0, mat)[1]


def with_gradients(response):
    def loss(*args):
        result = response(*args)
        return jnp.linspace(0.5, 1.5, result.size, dtype=result.dtype) @ result

    return jax.jit(jax.value_and_grad(loss, argnums=(2, 3, 4)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-size", type=int, default=10000)
    parser.add_argument("--output-size", type=int, default=2500)
    parser.add_argument("--repeat", type=int, default=24)
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    options = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    dtype = np.dtype(options.dtype)
    rng = np.random.default_rng(0)
    args = tuple(jnp.asarray(value, dtype=dtype) for value in (
        np.geomspace(4003.0, 4007.0, options.output_size),
        np.geomspace(4000.0, 4010.0, options.input_size),
        rng.uniform(0.5, 1.0, options.input_size),
        np.linspace(2.0, 3.0, options.output_size),
        5.0,
    ))
    report = {
        **vars(options),
        "jax": jax.__version__,
        "device": str(jax.devices()[0]),
        "device_kind": jax.devices()[0].device_kind,
        "warmup": 3,
        "measurements": {},
    }
    for mode in ("forward", "value_and_grad"):
        compiled, results, measurements = {}, {}, {}
        for name, response in (
            ("original", original_response),
            ("optimized", ipgauss_variable_sampling),
        ):
            function = response if mode == "forward" else with_gradients(response)
            start = perf_counter()
            compiled[name] = function.lower(*args).compile()
            compile_seconds = perf_counter() - start
            memory = compiled[name].memory_analysis()
            measurements[name] = {
                "compile_seconds": compile_seconds,
                "temporary_bytes": memory.temp_size_in_bytes,
                "samples_ms": [],
            }
            for _ in range(report["warmup"]):
                results[name] = jax.block_until_ready(compiled[name](*args))

        for iteration in range(options.repeat):
            names = ("original", "optimized")
            if iteration % 2:
                names = names[::-1]
            for name in names:
                start = perf_counter()
                jax.block_until_ready(compiled[name](*args))
                measurements[name]["samples_ms"].append(
                    1000.0 * (perf_counter() - start)
                )
        for values in measurements.values():
            values["median_ms"] = float(np.median(values["samples_ms"]))
        measurements["speedup"] = (
            measurements["original"]["median_ms"]
            / measurements["optimized"]["median_ms"]
        )
        measurements["max_abs_differences"] = [
            float(np.max(np.abs(np.asarray(old) - np.asarray(new))))
            for old, new in zip(
                jax.tree.leaves(results["original"]),
                jax.tree.leaves(results["optimized"]),
            )
        ]
        report["measurements"][mode] = measurements
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
