"""Compare cached CIA wavenumber lookup with the uncached public functions.

Run with PYTHONPATH=src and JAX_PLATFORMS=cpu or cuda. Synthetic tables require
no downloads. Timings exclude initialization and compilation, synchronize every
call, and alternate the before/after order. This measures interpolation only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from exojax.database.core.abscoeff import interp_logacia_matrix, interp_logacia_vector
from exojax.opacity import OpaCIA


def compare(before, after, argument, repeat):
    functions = (before, after)
    outputs = [jax.block_until_ready(function(argument)) for function in functions]
    errors = []
    for old, new in zip(jax.tree.leaves(outputs[0]), jax.tree.leaves(outputs[1])):
        old, new = np.asarray(old), np.asarray(new)
        assert old.shape == new.shape
        assert np.all(np.isfinite(old)) and np.all(np.isfinite(new))
        errors.append({
            "shape": list(old.shape), "max_abs": float(np.max(np.abs(new - old))),
            "relative_l2": float(np.linalg.norm(new - old)
                                 / max(np.linalg.norm(old), np.finfo(old.dtype).tiny)),
        })
    for _ in range(3):
        for function in functions:
            jax.block_until_ready(function(argument))
    samples = [[], []]
    for index in range(repeat):
        for side in ((0, 1) if index % 2 == 0 else (1, 0)):
            start = perf_counter()
            jax.block_until_ready(functions[side](argument))
            samples[side].append((perf_counter() - start) * 1000)
    before_ms, after_ms = (float(np.median(values)) for values in samples)
    return {"before_ms": before_ms, "after_ms": after_ms,
            "speedup": before_ms / after_ms, "samples_ms": samples,
            "output_errors": errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    parser.add_argument("--points", type=int, default=10000)
    parser.add_argument("--native-points", type=int, default=2001)
    parser.add_argument("--layers", type=int, default=64)
    parser.add_argument("--repeat", type=int, default=24)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    if min(options.points, options.native_points, options.layers, options.repeat) < 1:
        parser.error("sizes and repeat must be positive")
    jax.config.update("jax_enable_x64", True)
    dtype = np.dtype(options.dtype)
    native = np.linspace(4000, 6000, options.native_points, dtype=dtype)
    temperatures = np.linspace(100, 3000, 24, dtype=dtype)
    logac = (-46 + np.sin(native[None, :] / 100)
             + temperatures[:, None] / 2000).astype(dtype)
    cdb = SimpleNamespace(nucia=jnp.asarray(native), tcia=jnp.asarray(temperatures),
                          logac=jnp.asarray(logac))
    grid = jnp.asarray(np.geomspace(4001, 5999, options.points).astype(dtype))
    scalar = jnp.asarray(1234.5, dtype=dtype)
    profile = jnp.asarray(np.linspace(450, 2200, options.layers, dtype=dtype))
    weights = jnp.asarray(np.random.default_rng(202612).normal(
        size=(options.layers, options.points)).astype(dtype))
    jax.block_until_ready((cdb.nucia, cdb.tcia, cdb.logac, grid, profile, weights))
    result = {"jax": jax.__version__, "numpy": np.__version__,
              "device": str(jax.devices()[0]), "device_kind": jax.devices()[0].device_kind,
              "dtype": options.dtype, "points": options.points,
              "native_points": options.native_points, "layers": options.layers,
              "native_temperatures": 24, "repeat": options.repeat, "cases": []}
    for mode in ("interp", "digitize"):
        start = perf_counter()
        opacity = OpaCIA(cdb, grid, wavenumber_interpolation=mode)
        jax.block_until_ready(opacity._wavenumber_lookup)
        setup_ms = (perf_counter() - start) * 1000
        cache_bytes = sum(value.nbytes for value in jax.tree.leaves(opacity._wavenumber_lookup))

        def vector(t):
            return interp_logacia_vector(t, grid, cdb.nucia, cdb.tcia, cdb.logac, mode)

        def matrix(t):
            return interp_logacia_matrix(t, grid, cdb.nucia, cdb.tcia, cdb.logac, mode)

        before_grad = jax.jit(jax.value_and_grad(lambda t: jnp.mean(matrix(t) * weights)))
        after_grad = jax.jit(jax.value_and_grad(
            lambda t: jnp.mean(opacity.logacia_matrix(t) * weights)))
        comparisons = (
            ("vector_eager", vector, opacity.logacia_vector, scalar),
            ("matrix_eager", matrix, opacity.logacia_matrix, profile),
            ("vector_jit", jax.jit(vector), jax.jit(opacity.logacia_vector), scalar),
            ("matrix_jit", jax.jit(matrix), jax.jit(opacity.logacia_matrix), profile),
            ("matrix_value_grad_jit", before_grad, after_grad, profile),
        )
        for name, before, after, argument in comparisons:
            row = {"mode": mode, "name": name, "setup_ms": setup_ms,
                   "cache_bytes": cache_bytes, **compare(before, after, argument, options.repeat)}
            result["cases"].append(row)
            print(json.dumps({key: row[key] for key in
                              ("mode", "name", "before_ms", "after_ms", "speedup")}), flush=True)
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
