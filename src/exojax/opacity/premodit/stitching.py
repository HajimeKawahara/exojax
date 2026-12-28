"""JIT boundaries for sequential PreMODIT stitching.

Keep scans over stitches: batching them would materialize the large profile
intermediates for all segments at once.
"""

from __future__ import annotations

from functools import partial, wraps

import jax.numpy as jnp
from jax import checkpoint, checkpoint_policies, jit
from jax.core import Tracer
from jax.lax import dynamic_slice, scan

from exojax.signal.ola import overlap_and_add, overlap_and_add_matrix


def _jit_eager(function):
    """Cache direct calls while preserving the original transformed scan.

    Nesting a JIT boundary inside autodiff can stage additional LBD residuals
    and increase device memory during tracing. Let the enclosing transform
    handle the scan directly when any array or scalar argument is traced.
    """
    compiled = jit(
        function,
        static_argnames=(
            "kernel", "div_length", "filter_length_oneside", "output_length"
        ),
    )

    @wraps(function)
    def evaluate(*args, **kwargs):
        if any(isinstance(arg, Tracer) for arg in args):
            return function(*args, **kwargs)
        return compiled(*args, **kwargs)

    return evaluate


@_jit_eager
def xsvector_stitch(
    T, P, nsigmaD, lbd_coeff_reshaped, Tref, R, nu_grid, elower_grid,
    multi_index_uniqgrid, ngamma_ref_grid, n_Texp_grid, qt,
    Tref_broadening, Twt, nu_grid_extended_array, *, kernel,
    div_length, filter_length_oneside, output_length,
):
    """Evaluate and assemble stitches without capturing calculator state."""

    def floop(icarry, lbd_coeff):
        nu_grid_each = dynamic_slice(
            nu_grid, (icarry * div_length,), (div_length,)
        )
        xsv_nu = kernel(
            T, P, nsigmaD, lbd_coeff, Tref, R, nu_grid_each, elower_grid,
            multi_index_uniqgrid, ngamma_ref_grid, n_Texp_grid, qt,
            Tref_broadening, filter_length_oneside, Twt,
        )
        return icarry + 1, xsv_nu

    _, xsv_matrix = scan(floop, 0, lbd_coeff_reshaped)
    xsv_matrix = xsv_matrix / nu_grid_extended_array
    stitched = overlap_and_add(xsv_matrix, output_length, div_length)
    return stitched[filter_length_oneside:-filter_length_oneside]


@_jit_eager
def xsmatrix_stitch(
    Tarr, Parr, Tref, R, lbd_coeff_reshaped, nu_grid, ngamma_ref_grid,
    n_Texp_grid, multi_index_uniqgrid, elower_grid, molmass, qtarr,
    Tref_broadening, Twt, nu_grid_extended_array, *, kernel,
    div_length, filter_length_oneside, output_length,
):
    """Keep per-stitch intermediates sequential and rematerialize for gradients.

    Arrays are dynamic arguments, including the LBD, so the compilation cache
    does not retain a calculator or embed its tables as constants.
    """

    @partial(
        checkpoint, policy=checkpoint_policies.dots_with_no_batch_dims_saveable
    )
    def floop(icarry, lbd_coeff):
        nu_grid_each = dynamic_slice(
            nu_grid, (icarry * div_length,), (div_length,)
        )
        xsm_nu = kernel(
            Tarr, Parr, Tref, R, lbd_coeff, nu_grid_each, ngamma_ref_grid,
            n_Texp_grid, multi_index_uniqgrid, elower_grid, molmass, qtarr,
            Tref_broadening, filter_length_oneside, Twt,
        )
        return icarry + 1, xsm_nu

    _, xsm_matrix = scan(floop, 0, lbd_coeff_reshaped)
    xsm_matrix = xsm_matrix / nu_grid_extended_array[:, jnp.newaxis, :]
    stitched = overlap_and_add_matrix(xsm_matrix, output_length, div_length)
    return stitched[:, filter_length_oneside:-filter_length_oneside]
