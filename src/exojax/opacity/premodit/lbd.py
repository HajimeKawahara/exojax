from dataclasses import dataclass

import numpy as np

from exojax.opacity._common.lsd import _broadening_neighbors
from exojax.utils.constants import hcperk
from exojax.utils.indexing import npgetix


@dataclass(frozen=True)
class _LineMap:
    """Sparse deposits backed by NumPy arrays or open HDF5 datasets."""

    size: int
    rows: np.ndarray
    strength: np.ndarray
    nu_index: np.ndarray
    nu_fraction: np.ndarray
    energy_index: np.ndarray
    energy_weights: tuple[np.ndarray, ...]
    broadening: tuple[np.ndarray, np.ndarray, np.ndarray] | None

    def _deposits(self, s, shape):
        """Read each column once per block, before looping over neighbors."""
        a = self.nu_fraction[s]
        nu = self.nu_index[s]
        energy = self.energy_index[s]
        strength = self.strength[s]
        weights = [w[s] for w in self.energy_weights]
        if (
            nu.min() < 0 or nu.max() >= shape[1]
            or energy.min() < -1 or energy.max() >= shape[3]
        ):
            raise ValueError("LineMap index outside the LBD grid.")
        if not (0 <= a.min() <= a.max() <= 1 and 0 < strength.min()
                and np.isfinite(strength.max()) and all(np.isfinite(w).all() for w in weights)):
            raise ValueError("Invalid LineMap strength or interpolation weight.")
        if self.broadening is None:
            bins = ((np.zeros_like(nu), 1.0),)
        else:
            base, fractions, neighbors = self.broadening
            base, fractions = base[s], fractions[s]
            if base.min() < 0 or base.max() >= len(neighbors):
                raise ValueError("Invalid LineMap broadening index.")
            if not 0 <= fractions.min() <= fractions.max() <= 1:
                raise ValueError("Invalid LineMap broadening fraction.")
            bins = _broadening_neighbors(base, fractions, neighbors)

        for j, wy in bins:
            for di, wx in enumerate((1.0 - a, a)):
                i = nu + di
                scaled = strength * wx * wy
                for order, b in enumerate(weights):
                    lower = 1.0 - b if order == 0 else -b
                    for dk, wz in enumerate((lower, b)):
                        yield order, i, j, energy + dk, scaled * wz

    def pullback(self, coeff, coeff_bar, block_size=65536, out=None):
        """Transpose the cropped scatter, including the log encoding of order zero."""
        if (
            isinstance(block_size, bool)
            or not isinstance(block_size, (int, np.integer))
            or block_size <= 0
        ):
            raise ValueError("block_size must be a positive integer.")
        block_size = int(block_size)
        bar = np.asarray(coeff_bar)
        if bar.shape != coeff.shape:
            raise ValueError("coeff_bar must have the same shape as lbd_coeff.")
        # Reductions avoid allocating a Boolean array the size of the LBD.
        if bar.dtype != np.float64 or not (np.isfinite(bar.min()) and np.isfinite(bar.max())):
            raise ValueError("coeff_bar must contain finite float64 values.")

        if out is None:
            out = np.empty(self.size)
        elif (
            not isinstance(out, np.ndarray) or out.shape != (self.size,)
            or out.dtype != np.float64 or not out.flags.writeable
            or np.may_share_memory(out, coeff) or np.may_share_memory(out, bar)
        ):
            raise ValueError("out must be a separate writable float64 vector of input size.")
        cursor = 0
        for start in range(0, self.rows.size, block_size):
            s = slice(start, start + block_size)
            rows = self.rows[s]
            if rows[0] < cursor or rows[-1] >= self.size or np.any(rows[1:] <= rows[:-1]):
                raise ValueError("LineMap rows must be increasing and within the input list.")
            grad = np.zeros(len(rows))
            for order, i, j, k, deposit in self._deposits(s, coeff.shape):
                # Discard the forward padding, including the wrapped index -1.
                keep = (i < coeff.shape[1]) & (k >= 0) & (k < coeff.shape[3])
                cell = (order, i[keep], j[keep], k[keep])
                share = deposit[keep]
                if order == 0:
                    density = np.exp(coeff[cell])
                    share = np.divide(
                        share, density, out=np.zeros_like(share), where=density > 0
                    )
                grad[keep] += share * bar[cell]
            # Fill gaps as we go to avoid a separate pass over a mapped output.
            stop = int(rows[-1]) + 1
            if stop - cursor == len(rows):
                out[cursor:stop] = grad
            else:
                out[cursor:stop] = 0
                out[rows] = grad
            cursor = stop
        out[cursor:] = 0
        return out


def lbd_log_strength_vjp_from_file(
    lbd_coeff, coeff_bar, line_map_path, *, block_size=65536, out=None
):
    """Pull back a stored LBD cotangent through a separate LineMap file.

    Supply the original float64 coefficients, e.g. from ``load_lbd``. Read at
    most ``block_size`` retained rows per step. The returned float64 vector has
    one entry per original input row. Pass a writable NumPy array or memmap
    as ``out`` to reuse its storage. Discard its contents if reading fails.
    """
    from exojax.opacity.premodit.lbd_io import _open_line_map

    coeff = np.asarray(lbd_coeff)
    with _open_line_map(line_map_path, coeff) as line_map:
        return line_map.pullback(coeff, coeff_bar, block_size, out)


def lbd_coefficients(elower_lines,
                     elower_grid,
                     Tref,
                     Twt,
                     diffmode=2,
                     conversion_dtype=np.float64):
    """compute the LBD zeroth and first coefficients
    
    Args:
        elower_lines: Line's Elower 
        elower_grid: Elower grid for LBD
        Tref: reference tempreature to be used for the line strength S0
        Twt: temperature used for the weight coefficient computation 
        diffmode (int): i-th Taylor expansion is used for the weight, default is 2.
        converted_dtype: data type for conversion. Needs enough large because this code uses exp.
        
    Returns:
        the zeroth coefficient at Point 2
        the first coefficient at Point 2
        index

    Note:
        Twp (Temperature at the weight point) corresponds to Ttyp, but not typical temparture at all.  
        zeroth and first coefficients are at Point 2, i.e. for i=index+1. 
        1 - zeroth_coefficient gives the zeroth coefficient at Point 1, i.e. for i=index.
        - first_coefficient gives the first coefficient at Point 1.   
    """

    xl = np.array(elower_lines, dtype=conversion_dtype)
    xi = np.array(elower_grid, dtype=conversion_dtype)

    if Twt == Tref:
        print("Premodit: Twt = Tref = ", Twt, "K")
    else:
        print("Premodit: Twt=", Twt, "K Tref=", Tref, "K")
        xl = np.exp(-hcperk * xl * (1.0 / Twt - 1.0 / Tref))
        xi = np.exp(-hcperk * xi * (1.0 / Twt - 1.0 / Tref))

    _check_overflow(conversion_dtype, xl, xi)

    if Twt < Tref:
        xi = xi[::-1]

    zeroth_coeff, index = npgetix(xl, xi)
    index = index.astype(int)

    if Twt < Tref:
        zeroth_coeff = 1.0 - zeroth_coeff
        # zeroth_coeff = (xl - x1) / dx should give the same values
        index = len(xi) - index - 2
        xi = xi[::-1]

    if diffmode == 0:
        return [zeroth_coeff, None, None], index

    x1 = xi[index]
    x2 = xi[index + 1]
    E1 = elower_grid[index]
    E2 = elower_grid[index + 1]
    dx = x2 - x1

    # first derivative of x/(-c2)
    xp1 = E1 * x1
    xp2 = E2 * x2
    xpl = elower_lines * xl
    dxp = xp2 - xp1
    dr = xl - x1
    drp = xpl - xp1
    fac1 = (drp * dx - dr * dxp)
    first_coeff = -hcperk * fac1 / dx**2
    if diffmode == 1:
        return [zeroth_coeff, first_coeff, None], index

    # second derivative of (x/c2**2)
    dxpp = E2 * xp2 - E1 * xp1
    drpp = elower_lines * xpl - E1 * xp1
    #second_coeff = (drpp * dx + drp * dxp - drp * dxp - dr * dxpp) / dx**2 - fac1 * 2.0 * dx * dxp / dx**4
    second_coeff = drpp / dx - dr * dxpp / dx**2 - 2.0 * fac1  * dxp / dx**3
    second_coeff = hcperk**2 * second_coeff
    if diffmode == 2:
        return [zeroth_coeff, first_coeff, second_coeff], index
    
    raise ValueError("diffmode > 2 is not compatible yet.")

def _check_overflow(conversion_dtype, x_, xv_):
    if np.isinf(np.max(x_)) or np.isinf(np.max(xv_)):
        print("\n conversion_dtype = ", conversion_dtype, "\n")
        raise ValueError("Use larger conversion_dtype.")


def weight(T, Twt, zeroth_coeff, first_coeff):
    """construct lbd from zeroth and first terms in the first Taylor approximation

    Args:
        Tref: reference tempreature to be used for the line strength S0
        Twt: temperature used for the weight coefficient computation 
        
        T (float): _description_
        Twt (float): _description_
        zeroth_coeff (ndarray): zeroth coefficient of the Taylor expansion of the weight at Twt
        first_coeff (ndarray): first coefficient of the Taylor expansion of the weight at Twt

    Returns:
        ndarray: weight at the points 1 and 2
    """
    weight1 = (1.0 - zeroth_coeff) - first_coeff * (1.0 / T - 1.0 / Twt)
    weight2 = zeroth_coeff + first_coeff * (1.0 / T - 1.0 / Twt)

    return weight1, weight2
