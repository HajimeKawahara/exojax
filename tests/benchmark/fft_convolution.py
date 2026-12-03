"""Compare exact and padded FFT lengths with synchronized, interleaved timings.

Example::

    PYTHONPATH=src JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
        python tests/benchmark/fft_convolution.py --dtype float64 \
        --output results/fft-gpu-float64.json

The reference uses the same input-length crop and the original exact FFT length.
Synthetic data require no downloads. Compilation is excluded; results cover
convolution and rotation followed by Gaussian IP, not a complete retrieval.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import scipy
from scipy.fft import next_fast_len

from exojax.postproc.response import ipgauss
from exojax.postproc.spin_rotation import (
    _normalized_rotkernel,
    convolve_rigid_rotation,
)
from exojax.signal.convolve import convolve_same


def exact_convolution(signal, kernel):
    length = signal.size + kernel.size - 1
    result = jnp.fft.irfft(
        jnp.fft.rfft(signal, n=length) * jnp.fft.rfft(kernel, n=length),
        n=length,
    )
    offset = (kernel.size - 1) // 2
    return result[offset:offset + signal.size]


def exact_response(signal, velocity, beta, vsini):
    rotation = _normalized_rotkernel(velocity, vsini, 0.1, 0.1)
    rotated = exact_convolution(signal, rotation)
    x = velocity / beta
    gaussian = jnp.exp(-x * x / 2.0)
    gaussian /= jnp.sum(gaussian)
    return exact_convolution(rotated, gaussian)


def response(signal, velocity, beta, vsini):
    rotated = convolve_rigid_rotation(signal, velocity, vsini, 0.1, 0.1)
    return ipgauss(rotated, velocity, beta)


def weighted_value_grad(function, weights, argnums):
    def loss(*args):
        return jnp.mean(function(*args) * weights)

    return jax.value_and_grad(loss, argnums=argnums)


def compare(before, after, args, repeat):
    compiled = []
    compile_seconds = []
    for function in (before, after):
        start = perf_counter()
        compiled.append(jax.jit(function).lower(*args).compile())
        compile_seconds.append(perf_counter() - start)
    values = [jax.block_until_ready(function(*args)) for function in compiled]
    errors = []
    for old, new in zip(jax.tree.leaves(values[0]), jax.tree.leaves(values[1])):
        old, new = np.asarray(old), np.asarray(new)
        assert old.shape == new.shape
        assert np.all(np.isfinite(old)) and np.all(np.isfinite(new))
        errors.append({
            "shape": list(old.shape),
            "max_abs": float(np.max(np.abs(new - old))),
            "relative_l2": float(np.linalg.norm(new - old)
                                 / max(np.linalg.norm(old), np.finfo(old.dtype).tiny)),
        })
    for _ in range(3):
        for function in compiled:
            jax.block_until_ready(function(*args))
    samples = [[], []]
    for index in range(repeat):
        for side in ((0, 1) if index % 2 == 0 else (1, 0)):
            start = perf_counter()
            jax.block_until_ready(compiled[side](*args))
            samples[side].append((perf_counter() - start) * 1000)
    medians = [float(np.median(sample)) for sample in samples]
    return {
        "before_ms": medians[0], "after_ms": medians[1],
        "speedup": medians[0] / medians[1], "samples_ms": samples,
        "compile_seconds": compile_seconds, "output_errors": errors,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    parser.add_argument("--repeat", type=int, default=24)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    if options.repeat < 1:
        parser.error("repeat must be positive")
    jax.config.update("jax_enable_x64", True)
    dtype = np.dtype(options.dtype)
    rng = np.random.default_rng(202612)
    result = {
        "jax": jax.__version__, "scipy": scipy.__version__,
        "device": str(jax.devices()[0]), "device_kind": jax.devices()[0].device_kind,
        "dtype": options.dtype, "repeat": options.repeat, "cases": [],
    }
    for n, k in ((100000, 1369), (100000, 501), (99872, 129)):
        signal = jnp.asarray(rng.uniform(0.5, 1.5, n).astype(dtype))
        velocity = jnp.asarray(np.linspace(-50, 50, k, dtype=dtype))
        beta, vsini = jnp.asarray(3.2, dtype=dtype), jnp.asarray(17.3, dtype=dtype)
        kernel = jnp.exp(-0.5 * (velocity / beta) ** 2)
        kernel /= jnp.sum(kernel)
        weights = jnp.asarray(rng.normal(size=n).astype(dtype))
        conv_args = (signal, kernel)
        response_args = (signal, velocity, beta, vsini)
        jax.block_until_ready((conv_args, response_args, weights))
        comparisons = (
            ("convolution", exact_convolution, convolve_same, conv_args),
            ("convolution_value_grad",
             weighted_value_grad(exact_convolution, weights, (0, 1)),
             weighted_value_grad(convolve_same, weights, (0, 1)), conv_args),
            ("rotation_ip", exact_response, response, response_args),
            ("rotation_ip_value_grad",
             weighted_value_grad(exact_response, weights, (0, 2, 3)),
             weighted_value_grad(response, weights, (0, 2, 3)), response_args),
        )
        for name, before, after, args in comparisons:
            row = {"name": name, "input_length": n, "kernel_length": k,
                   "fft_before": n + k - 1,
                   "fft_after": next_fast_len(n + k - 1, real=True),
                   **compare(before, after, args, options.repeat)}
            result["cases"].append(row)
            print(json.dumps({key: row[key] for key in (
                "name", "input_length", "kernel_length", "before_ms", "after_ms", "speedup"
            )}), flush=True)
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
