"""Measure stitching in a fresh process per revision, stitch count, and mode.

Example (run against each checkout using its src directory on PYTHONPATH)::

    PYTHONPATH=src JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
        python tests/benchmark/premodit_stitch_memory.py --nstitch 4 \
        --mode grad --output results/stitch4-grad.json

GPU allocator peaks are process-wide, including construction and compilation.
Compiled buffer estimates are reported separately. Results use synthetic lines,
require no downloads, and do not measure a full retrieval. The adjacent NPZ
stores values/gradients for comparison between revisions with identical options.
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from exojax.database.contracts import Lines, MDBMeta, MDBSnapshot
from exojax.opacity import OpaPremodit


def build_opa(nnu, nstitch):
    rng = np.random.default_rng(202612)
    nline = 256
    snapshot = MDBSnapshot(
        meta=MDBMeta(
            dbtype="exomol", molmass=28.0,
            T_gQT=np.array([200.0, 600.0, 900.0, 1500.0]),
            gQT=np.array([50.0, 150.0, 260.0, 550.0]),
        ),
        lines=Lines(
            nu_lines=np.sort(rng.uniform(1000.01, 1009.99, nline)),
            elower=rng.uniform(0.0, 8000.0, nline),
            line_strength_ref_original=rng.uniform(1e-25, 1e-23, nline),
        ),
        n_Texp=rng.uniform(0.3, 0.8, nline),
        alpha_ref=rng.uniform(0.02, 0.1, nline),
    )
    opa = OpaPremodit.from_snapshot(
        snapshot, np.geomspace(1000.0, 1010.0, nnu),
        diffmode=1, nstitch=nstitch, cutwing=0.125,
        broadening_resolution={"mode": "minmax", "value": None},
    )
    opa.manual_setting(1000.0, 800.0, 1000.0, Tmin=700.0, Tmax=1200.0)
    return opa


def memory_stats():
    stats = jax.devices()[0].memory_stats() or {}
    return {key: stats[key] for key in (
        "bytes_in_use", "peak_bytes_in_use", "pool_bytes", "peak_pool_bytes"
    ) if key in stats}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nstitch", type=int, default=4)
    parser.add_argument("--nu-grid-size", type=int, default=32768)
    parser.add_argument("--nlayer", type=int, default=8)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--mode", choices=("eager", "jit", "grad"), default="eager")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.nstitch, args.nu_grid_size, args.nlayer, args.repeat) < 1:
        parser.error("Sizes and repeat count must be positive.")
    if args.nu_grid_size % args.nstitch:
        parser.error("nu-grid-size must be divisible by nstitch.")

    jax.config.update("jax_enable_x64", True)
    with redirect_stdout(sys.stderr):
        opa = build_opa(args.nu_grid_size, args.nstitch)
    temperatures = jnp.linspace(750.0, 1150.0, args.nlayer)
    pressures = jnp.geomspace(0.01, 1.0, args.nlayer)
    weights = jnp.linspace(0.5, 1.5, args.nu_grid_size)
    jax.block_until_ready((temperatures, pressures, weights))
    result = {
        "jax": jax.__version__, "device": str(jax.devices()[0]),
        "options": {**vars(args), "output": str(args.output)},
        "lbd_shape": list((opa.lbd_coeff_reshaped if args.nstitch > 1
                           else opa.lbd_coeff).shape),
        "after_setup": memory_stats(),
    }
    evaluate = opa.xsmatrix
    if args.mode == "grad":
        evaluate = jax.value_and_grad(
            lambda t, p: jnp.mean(opa.xsmatrix(t, p) * weights) / 1e-22,
            argnums=(0, 1),
        )
    if args.mode != "eager":
        start = perf_counter()
        evaluate = jax.jit(evaluate).lower(temperatures, pressures).compile()
        result["compile_s"] = perf_counter() - start
        analysis = evaluate.memory_analysis()
        if analysis is not None:
            result["compiled_memory"] = {
                field: getattr(analysis, field) for field in (
                    "argument_size_in_bytes", "output_size_in_bytes",
                    "temp_size_in_bytes", "alias_size_in_bytes",
                )
            }
    result["after_compile"] = memory_stats()
    start = perf_counter()
    value = jax.block_until_ready(evaluate(temperatures, pressures))
    result["first_call_s"] = perf_counter() - start
    result["after_first_call"] = memory_stats()
    del value
    elapsed = []
    for _ in range(args.repeat):
        start = perf_counter()
        value = jax.block_until_ready(evaluate(temperatures, pressures))
        elapsed.append(perf_counter() - start)
        del value
    result["repeat_s"] = elapsed
    result["median_s"] = float(np.median(elapsed))
    result["after_repeats"] = memory_stats()
    value = jax.block_until_ready(evaluate(temperatures, pressures))
    leaves = jax.tree.leaves(value)
    result["finite"] = all(bool(np.all(np.isfinite(leaf))) for leaf in leaves)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output.with_suffix(".npz"), *map(np.asarray, leaves))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
