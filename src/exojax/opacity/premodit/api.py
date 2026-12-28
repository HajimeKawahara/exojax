"""API for Pre-computed Modified Discrete Integral Transform (PreMODIT) opacity calculations.

This module provides the OpaPremodit class for high-performance opacity calculations
using pre-computed grids. PreMODIT offers the fastest computation speed by using
optimized parameter grids and efficient memory management.
"""

from copy import copy
import logging
from typing import Optional, Union, Literal, Dict, Any, Tuple, List
from jax import config
import jax.numpy as jnp
import numpy as np
from exojax.opacity.base import OpaCalc
from exojax.opacity.premodit.stitching import xsmatrix_stitch, xsvector_stitch
from exojax.opacity import initspec
from exojax.opacity.premodit.lbd import _LineMap, lbd_log_strength_vjp_from_file
from exojax.opacity.premodit.lbderror import optimal_params
from exojax.opacity.premodit.info import PreMODITInfo
from exojax.utils.checkarray import is_outside_range
from exojax.utils.constants import Tref_original
from exojax.utils.grids import nu2wav
from exojax.utils.grids import wavenumber_grid
from exojax.utils.instfunc import nx_even_from_resolution_eslog
from exojax.utils.instfunc import resolution_eslog
from exojax.utils.jaxstatus import check_jax64bit
from exojax.opacity.premodit.core import _select_broadening_mode
from exojax.database.core.line_strength import line_strength_numpy
from exojax.opacity.contracts import PartitionFunctionProvider
from exojax.opacity.contracts import BroadeningStrategy
from exojax.opacity.providers import ExomolPartitionProvider
from exojax.opacity.providers import HitranPartitionProvider
from exojax.opacity.providers import ExomolBroadening
from exojax.opacity.providers import HitranBroadening
from exojax.database.contracts import MDBSnapshot
from exojax.opacity.policies import MemoryPolicy
from exojax.opacity.io.mdblike_adapter import _MDBLikeFromSnapshot
from exojax.opacity.io.serialization import (
    _load,
    _validate_schema,
    _ensure_compatible_versions,
    _require,
)

logger = logging.getLogger(__name__)
class OpaPremodit(OpaCalc):
    """Opacity Calculator Class for Pre-computed Modified Discrete Integral Transform (PreMODIT).

    PreMODIT provides the fastest opacity calculations by using pre-computed parameter grids
    and optimized memory management. It achieves high performance through efficient grid
    interpolation and reduced computational overhead.

    Attributes:
        method: Always "premodit" for this calculator
        mdb: Molecular database instance
        wavelength_order: Order of wavelength grid
        opainfo: Pre-computed opacity information and grids
        diffmode: Differentiation mode for optimization
        broadening_parameter_resolution: Broadening parameter resolution configuration
        single_broadening: Whether using single broadening mode
        ngrid_broadpar: Number of broadening parameter grid points
        profile_kernel: ``"analytic"`` or ``"real_space"`` Voigt kernel.
        aux: User-specified auxiliary metadata persisted through save/load
    """

    def __init__(
        self,
        mdb,
        nu_grid: Union[np.ndarray, jnp.ndarray],
        diffmode: int = 0,
        broadening_resolution: Dict[str, Any] = {"mode": "manual", "value": 0.2},
        auto_trange: Optional[Tuple[float, float]] = None,
        manual_params: Optional[Tuple[float, float, float]] = None,
        dit_grid_resolution: Optional[float] = None,
        allow_32bit: bool = False,
        nstitch: int = 1,
        cutwing: float = 1.0,
        wavelength_order: Literal["ascending", "descending"] = "descending",
        version_auto_trange: int = 2,
        memory_policy: Optional[MemoryPolicy] = None,
        *,
        delete_mdb_after_init: bool = True,
        profile_kernel: Optional[Literal["analytic", "real_space"]] = None,
        retain_line_map: bool = False,
    ) -> None:
        """Initialize OpaPremodit opacity calculator.

        Note:
            If neither auto_trange nor manual_params are provided, use manual_setting()
            or provide self.dE, self.Twt and call self.apply_params().

        Args:
            mdb: Molecular database (mdbExomol, mdbHitemp, mdbHitran)
            nu_grid: Wavenumber grid in cm⁻¹
            diffmode: Differentiation mode for optimization
            broadening_resolution: Broadening parameter resolution configuration.
                - "manual": Use specified resolution value (higher memory usage)
                - "minmax": Use min/max values from database (medium memory)
                - "single": Use single broadening parameters (lowest memory)
            auto_trange: Temperature range [Tl, Tu] for 1% line strength precision
            manual_params: Manual PreMODIT parameter set [dE, Tref, Twt]
            dit_grid_resolution: Deprecated - use broadening_resolution instead
            allow_32bit: If True, allow 32-bit mode of JAX
            nstitch: Number of frequency domain stitching segments
            cutwing: Wing cut for convolution when nstitch > 1
            wavelength_order: Wavelength grid order
            version_auto_trange: Version of default elower grid trange file

        Keyword Args:
            memory_policy: Optional policy object to override ``allow_32bit``,
                ``nstitch``, and ``cutwing``. When provided, values in the policy
                take precedence over the corresponding constructor params.
            delete_mdb_after_init: Drop the local reference to the provided mdb
                inside ``__init__`` to encourage early GC. External references are
                unaffected. Defaults to True (same as prior behavior).
            retain_line_map: Keep the per-line deposits in host memory for
                ``lbd_log_strength_vjp``. Requires FP64 and nstitch=1.
                Use ``save_line_map`` to persist it separately from the opacity.
            profile_kernel: Closed-mode Voigt kernel: ``"analytic"`` uses the
                existing Fourier expression; ``"real_space"`` FFTs the sampled
                LPF Voigt. None preserves the existing defaults: analytic for
                nstitch=1, real_space for stitching. Stitching requires
                real_space.

        Raises:
            ValueError: If no molecular lines are within the wavenumber grid
        """
        super().__init__(nu_grid)

        # Resolve memory/runtime knobs (policy takes precedence over ctor values)
        _allow_32bit = allow_32bit
        _nstitch = nstitch
        _cutwing = cutwing
        if memory_policy is not None:
            if memory_policy.allow_32bit is not None:
                _allow_32bit = memory_policy.allow_32bit
            if memory_policy.nstitch is not None:
                _nstitch = memory_policy.nstitch
            if memory_policy.cutwing is not None:
                _cutwing = memory_policy.cutwing

        check_jax64bit(_allow_32bit)
        self.profile_kernel = self._resolve_profile_kernel(profile_kernel, _nstitch)

        # default setting
        self.method = "premodit"
        self.aux: Dict[str, Any] = {}
        self.diffmode = diffmode
        self.warning = True
        self.wavelength_order = wavelength_order
        self.wav = nu2wav(
            self.nu_grid, wavelength_order=self.wavelength_order, unit="AA"
        )
        self.resolution = resolution_eslog(nu_grid)

        self.dbtype = mdb.dbtype
        self.molmass = mdb.molmass
        self.T_gQT = mdb.T_gQT
        self.gQT = mdb.gQT
        self.line_strength_ref_original = mdb.line_strength_ref_original

        if self.dbtype == "hitran":
            self.isotope = mdb.isotope
            self.uniqiso = mdb.uniqiso
            self.n_air = mdb.n_air
            self.gamma_air = mdb.gamma_air
        elif self.dbtype == "exomol":
            self.n_Texp = mdb.n_Texp
            self.alpha_ref = mdb.alpha_ref
        else:
            raise ValueError(
                f"Unknown database type: '{self.dbtype}'. Supported types: hitran, exomol"
            )

        self.nu_lines = mdb.nu_lines
        self.elower = mdb.elower
        # Set default providers if not overridden later
        if self.dbtype == "exomol":
            self.pf_provider: PartitionFunctionProvider = ExomolPartitionProvider(
                self.T_gQT, self.gQT
            )
            self.broadening_strategy: BroadeningStrategy = ExomolBroadening(
                self.n_Texp, self.alpha_ref
            )
        elif self.dbtype == "hitran":
            self.pf_provider = HitranPartitionProvider(
                self.isotope, self.uniqiso, self.T_gQT, self.gQT
            )
            self.broadening_strategy = HitranBroadening(self.n_air, self.gamma_air)

        if delete_mdb_after_init:
            logger.info("OpaPremodit: delete mdb to save memory")
            del mdb

        self.ngrid_broadpar = None
        self.version_auto_trange = version_auto_trange
        # check if the mdb lines are in nu_grid
        if is_outside_range(self.nu_lines, self.nu_grid[0], self.nu_grid[-1]):
            raise ValueError("None of the lines in mdb are within nu_grid.")

        (
            self.broadening_parameter_resolution,
            self.dit_grid_resolution,
            self.single_broadening,
            self.single_broadening_parameters,
        ) = _select_broadening_mode(broadening_resolution, dit_grid_resolution)
        self._retain_line_map = retain_line_map
        self._line_map = None
        if retain_line_map:
            if not config.jax_enable_x64:
                raise ValueError("retain_line_map requires JAX 64-bit mode.")
            if _nstitch != 1:
                raise ValueError("retain_line_map requires nstitch=1.")

        if auto_trange is not None:
            self.auto_setting(auto_trange[0], auto_trange[1])
        elif manual_params is not None:
            self.manual_setting(manual_params[0], manual_params[1], manual_params[2])
        else:
            logger.info("OpaPremodit: initialization without parameters setting")
            logger.info("Call self.apply_params() to complete the setting.")

        self.nstitch = _nstitch
        self.cutwing = _cutwing
        self.memory_policy = memory_policy

        if self.nstitch > 1:
            logger.info("OpaPremodit: Stitching mode is used: nstitch = %s", self.nstitch)
            self.check_nu_grid_reducible()
            self.alias = "open"
        else:
            self.alias = "close"
        self.set_aliasing()

        self._sets_capable_opacalculators()
        # Only reshape here if parameters were already applied (lbd_coeff exists)
        if self.nstitch > 1 and hasattr(self, "lbd_coeff"):
            self.reshape_lbd_coeff()

    @classmethod
    def from_snapshot(
        cls,
        mdb_snapshot: MDBSnapshot,
        nu_grid: Union[np.ndarray, jnp.ndarray],
        pf_provider: Optional[PartitionFunctionProvider] = None,
        broadening_strategy: Optional[BroadeningStrategy] = None,
        **kwargs,
    ) -> "OpaPremodit":
        """Build OpaPremodit from a data-only MDBSnapshot.

        This constructor avoids a hard dependency on concrete mdb classes
        by adapting the snapshot to the minimal attribute surface expected
        by the legacy ``__init__``.
        """
        mdb_like = _MDBLikeFromSnapshot.from_snapshot(mdb_snapshot)
        opa = cls(mdb_like, nu_grid, **kwargs)
        if pf_provider is not None:
            opa.pf_provider = pf_provider
        if broadening_strategy is not None:
            opa.broadening_strategy = broadening_strategy
        return opa

    @classmethod
    def from_mdb(
        cls,
        mdb,
        nu_grid: Union[np.ndarray, jnp.ndarray],
        pf_provider: Optional[PartitionFunctionProvider] = None,
        broadening_strategy: Optional[BroadeningStrategy] = None,
        **kwargs,
    ) -> "OpaPremodit":
        """Back-compat helper: snapshotize the mdb before constructing.

        Example:
            mdb = MdbExomol(".../CO/12C-16O/Li2015", nu_grid)
            opa = OpaPremodit.from_mdb(mdb, nu_grid, manual_params=(5.0, 1000.0, 1200.0))
        """
        if not hasattr(mdb, "to_snapshot"):
            raise TypeError("mdb must implement .to_snapshot()")
        snap = mdb.to_snapshot()
        return cls.from_snapshot(
            snap,
            nu_grid,
            pf_provider=pf_provider,
            broadening_strategy=broadening_strategy,
            **kwargs,
        )
    
    @classmethod
    def from_saved_opa(cls, path: str, *, strict: bool=True,
                       allow_downgrade: bool=False) -> "OpaPremodit":
        from exojax.opacity.io.serialization import _sha256_array

        arrays, meta = _load(path)
        _validate_schema(meta["schema_version"], allow_downgrade)
        if strict:
            _ensure_compatible_versions(meta["exojax_version"])
        _require(
            arrays,
            [
                "nu_grid",
                "multi_index_uniqgrid",
                "elower_grid",
                "ngamma_ref_grid",
                "n_Texp_grid",
                "R",
                "pmarray",
                "gamma_ref",
                "n_Texp",
            ],
        )
        layout = meta.get("lbd_layout")
        if layout == "reshaped":
            _require(arrays, ["lbd_coeff_reshaped"])
        elif layout == "flat":
            _require(arrays, ["lbd_coeff"])
        else:
            raise ValueError(
                "Missing layout metadata for lbd_coeff. Got: "
                f"{layout!r}. Saved file may be corrupted."
            )
        if "nu_grid_digest" in meta:
            digest = _sha256_array(np.asarray(arrays["nu_grid"]))
            if digest != meta["nu_grid_digest"]:
                raise ValueError("nu_grid digest mismatch. Saved file may be corrupted.")
        obj = cls.__new__(cls)
        obj._init_from_arrays_and_meta(arrays, meta)
        return obj

    def _init_from_arrays_and_meta(self, arrays, meta) -> None:
        """Internal helper to rebuild state from serialized payload."""
        nu_grid = np.asarray(arrays["nu_grid"])
        OpaCalc.__init__(self, nu_grid)
        self.aux = dict(meta.get("aux", {}))
        self._line_map = None

        state = meta.get("opa_state", {})
        self.method = state.get("method", "premodit")
        self.dbtype = state["dbtype"]
        self.molmass = float(state["molmass"])
        self.diffmode = int(state["diffmode"])
        self.warning = bool(state.get("warning", True))
        self.wavelength_order = state["wavelength_order"]
        self.wav = nu2wav(
            self.nu_grid, wavelength_order=self.wavelength_order, unit="AA"
        )
        self.resolution = resolution_eslog(self.nu_grid)
        self.version_auto_trange = int(state["version_auto_trange"])
        self.single_broadening = bool(state["single_broadening"])
        sb_params = state.get("single_broadening_parameters")
        self.single_broadening_parameters = (
            tuple(None if p is None else float(p) for p in sb_params)
            if sb_params is not None else None
        )
        self.dE = float(state["dE"])
        self.Tref = float(state["Tref"])
        self.Twt = float(state["Twt"])
        self.Tmax = float(state["Tmax"])
        self.Tmin = float(state["Tmin"])
        self.Tref_broadening = float(state["Tref_broadening"])
        self.dit_grid_resolution = state.get("dit_grid_resolution")
        if self.dit_grid_resolution is not None:
            self.dit_grid_resolution = float(self.dit_grid_resolution)
        self.cutwing = float(state["cutwing"])
        self.nstitch = int(state["nstitch"])
        if "profile_kernel" in state and state["profile_kernel"] not in (
            "analytic", "real_space"
        ):
            raise ValueError("Invalid saved PreMODIT profile_kernel.")
        self.profile_kernel = self._resolve_profile_kernel(
            state.get("profile_kernel"), self.nstitch
        )
        self.alias = state["alias"]
        self.ngrid_broadpar = int(state["ngrid_broadpar"])
        self.ngrid_elower = int(state["ngrid_elower"])

        self.multi_index_uniqgrid = np.asarray(arrays["multi_index_uniqgrid"])
        self.elower_grid = np.asarray(arrays["elower_grid"])
        self.ngamma_ref_grid = np.asarray(arrays["ngamma_ref_grid"])
        self.n_Texp_grid = np.asarray(arrays["n_Texp_grid"])
        self.R = np.asarray(arrays["R"])
        self.pmarray = np.asarray(arrays["pmarray"])
        self.pre_modit_info = PreMODITInfo(
            multi_index_uniqgrid=self.multi_index_uniqgrid,
            elower_grid=self.elower_grid,
            ngamma_ref_grid=self.ngamma_ref_grid,
            n_Texp_grid=self.n_Texp_grid,
            R=self.R,
            pmarray=self.pmarray,
        )
        self.opainfo = self.pre_modit_info.as_tuple()

        self.gamma_ref = np.asarray(arrays["gamma_ref"])
        self.n_Texp = np.asarray(arrays["n_Texp"])

        contracts = meta.get("provider_contracts", {})
        partition_contract = contracts.get("partition")
        broadening_contract = contracts.get("broadening")
        if partition_contract is None or broadening_contract is None:
            raise ValueError("Provider contracts missing from serialized opa.")

        pf_provider, pf_state = _restore_partition_provider(partition_contract, arrays)
        self.pf_provider = pf_provider
        self.T_gQT = pf_state["T_gQT"]
        self.gQT = pf_state["gQT"]
        self.isotope = pf_state.get("isotope")
        self.uniqiso = pf_state.get("uniqiso")

        self.broadening_strategy = _restore_broadening_strategy(
            broadening_contract, arrays
        )
        layout = meta.get("lbd_layout")
        if layout == "reshaped":
            self.lbd_coeff_reshaped = np.asarray(arrays["lbd_coeff_reshaped"])
        else:
            self.lbd_coeff = np.asarray(arrays["lbd_coeff"])

        self.memory_policy = None
        self.set_aliasing()
        self._sets_capable_opacalculators()
        if self.nstitch > 1:
            if hasattr(self, "lbd_coeff_reshaped"):
                pass
            elif hasattr(self, "lbd_coeff"):
                self.reshape_lbd_coeff()
            else:
                raise ValueError("Serialized opa missing lbd coefficients for stitching mode.")
        self.ready = True

    @staticmethod
    def _resolve_profile_kernel(profile_kernel, nstitch):
        if profile_kernel is None:
            return "real_space" if nstitch > 1 else "analytic"
        if profile_kernel not in ("analytic", "real_space"):
            raise ValueError("profile_kernel must be 'analytic' or 'real_space'.")
        if nstitch > 1 and profile_kernel != "real_space":
            raise ValueError("Stitching requires profile_kernel='real_space'.")
        return profile_kernel

    def with_profile_kernel(self, profile_kernel):
        """Return a calculator with another kernel, sharing precomputed arrays.

        The original calculator is unchanged. No line-density rebuild is needed;
        the selected kernel applies to both vector and matrix evaluations.
        """
        result = copy(self)
        result.profile_kernel = self._resolve_profile_kernel(
            profile_kernel, self.nstitch
        )
        return result

    def __eq__(self, other: object) -> bool:
        """Check equality with another OpaPremodit instance.

        Args:
            other: Object to compare with

        Returns:
            True if instances are equivalent, False otherwise
        """
        if not isinstance(other, OpaPremodit):
            return False

        eq_attributes = (
            (self.dbtype == other.dbtype)
            and (self.molmass == other.molmass)
            and np.array_equal(self.T_gQT, other.T_gQT)
            and np.array_equal(self.gQT, other.gQT)
            and (self.diffmode == other.diffmode)
            and (
                self._resolve_profile_kernel(
                    getattr(self, "profile_kernel", None), self.nstitch
                )
                == self._resolve_profile_kernel(
                    getattr(other, "profile_kernel", None), other.nstitch
                )
            )
            and (self.ngrid_broadpar == other.ngrid_broadpar)
            and (self.wavelength_order == other.wavelength_order)
            and (self.version_auto_trange == other.version_auto_trange)
            and np.array_equal(self.nu_grid, other.nu_grid)
        )
        if (
            getattr(self, "opainfo", None) is not None
            and getattr(other, "opainfo", None) is not None
        ):
            eq_attributes = (
                eq_attributes
                and np.array_equal(self.opainfo[0], other.opainfo[0])
                and np.array_equal(self.opainfo[1], other.opainfo[1])
                and np.array_equal(self.opainfo[2], other.opainfo[2])
                and np.array_equal(self.opainfo[3], other.opainfo[3])
                and (self.opainfo[4] == other.opainfo[4])
                and np.array_equal(self.opainfo[5], other.opainfo[5])
            )
        eq_attributes = self._if_exist_check_eq(other, "dE", eq_attributes)
        eq_attributes = self._if_exist_check_eq(other, "Tref", eq_attributes)
        eq_attributes = self._if_exist_check_eq(other, "Twt", eq_attributes)
        eq_attributes = self._if_exist_check_eq(other, "Tmax", eq_attributes)
        eq_attributes = self._if_exist_check_eq(other, "Tmin", eq_attributes)
        eq_attributes = self._if_exist_check_eq(other, "Tref_broadening", eq_attributes)

        return eq_attributes

    def _if_exist_check_eq(
        self, other: object, attribute: str, eq_attributes: bool
    ) -> bool:
        """Check equality of optional attributes if they exist."""
        if hasattr(self, attribute) and hasattr(other, attribute):
            return eq_attributes and getattr(self, attribute) == getattr(
                other, attribute
            )
        elif not hasattr(self, attribute) and not hasattr(other, attribute):
            return eq_attributes
        else:
            return False

    def __ne__(self, other: object) -> bool:
        """Check inequality with another OpaPremodit instance."""
        return not self.__eq__(other)

    def auto_setting(self, Tl: float, Tu: float) -> None:
        """Automatically set PreMODIT parameters for given temperature range.

        Args:
            Tl: Lower temperature limit in K
            Tu: Upper temperature limit in K
        """
        logger.info("OpaPremodit: params automatically set.")
        self.dE, self.Tref, self.Twt = optimal_params(
            Tl, Tu, self.diffmode, self.version_auto_trange
        )
        self.Tmax = Tu
        self.Tmin = Tl
        self.apply_params()

    def manual_setting(
        self,
        dE: float,
        Tref: float,
        Twt: float,
        Tmax: Optional[float] = None,
        Tmin: Optional[float] = None,
    ) -> None:
        """setting PreMODIT parameters by manual

        Args:
            dE (float): E lower grid interval (cm-1)
            Tref (float): reference temperature (K)
            Twt (float): Temperature for weight (K)
            Tmax (float/None): max temperature (K) for braodening grid
            Tmin (float/None): min temperature (K) for braodening grid
        """
        logger.info("OpaPremodit: params manually set.")
        self.Twt = Twt
        self.Tref = Tref
        self.dE = dE
        if Tmax is None:
            Tmax = np.max([Twt, Tref])
        if Tmin is None:
            Tmin = np.min([Twt, Tref])

        self.Tmax = Tmax
        self.Tmin = Tmin
        self.apply_params()

    def set_nu_grid(self, x0, x1, unit, resolution=700000, Nx=None):
        if Nx is None:
            Nx = nx_even_from_resolution_eslog(x0, x1, resolution)
        self.nu_grid, self.wav, self.resolution = wavenumber_grid(
            x0, x1, Nx, unit=unit, xsmode="premodit"
        )

    def set_Tref_broadening_to_midpoint(self) -> None:
        """Set self.Tref_broadening using log midpoint of Tmax and Tmin."""
        from exojax.opacity.premodit.premodit import (
            reference_temperature_broadening_at_midpoint,
        )

        self.Tref_broadening = reference_temperature_broadening_at_midpoint(
            self.Tmin, self.Tmax
        )
        logger.info("OpaPremodit: Tref_broadening is set to %s K", self.Tref_broadening)

    def apply_params(self) -> None:
        """Apply parameters to the class and compute pre-computed grids.

        Defines self.lbd_coeff and self.opainfo for opacity calculations.
        """
        # line strength at Tref
        qr = self.pf_provider.qr_single(self.Tref, Tref_original)
        self.line_strength_Tref = line_strength_numpy(
            self.Tref, self.line_strength_ref_original, self.nu_lines, self.elower, qr
        )
        del self.line_strength_ref_original

        # sets the broadening reference temperature
        if self.single_broadening:
            logger.info("OpaPremodit: a single broadening parameter set is used.")
            self.Tref_broadening = Tref_original
        else:
            self.set_Tref_broadening_to_midpoint()

        # self.n_Texp, self.gamma_ref are defined with the reference temperature of Tref_broadening
        self.n_Texp, self.gamma_ref = self.broadening_strategy.compute(
            self.Tref_broadening
        )
        # Drop heavy arrays that are no longer needed after computing gamma_ref
        if hasattr(self, "n_air"):
            del self.n_air
        if hasattr(self, "gamma_air"):
            del self.gamma_air
        if hasattr(self, "alpha_ref"):
            del self.alpha_ref

        # comment-1: gamma_ref at Tref_broadening (is not necessary for Tref_original)
        # comment-2: line strength at Tref (is not necessary for Tref_original), should be np.float64

        tracking = {"_line_map": {}} if self._retain_line_map else {}
        (
            self.lbd_coeff,
            multi_index_uniqgrid,
            elower_grid,
            ngamma_ref_grid,
            n_Texp_grid,
            R,
            pmarray,
        ) = initspec.init_premodit(
            self.nu_lines,
            self.nu_grid,
            self.elower,
            self.gamma_ref,  # comment-1
            self.n_Texp,
            self.line_strength_Tref,  # comment-2
            self.Twt,
            Tref=self.Tref,
            Tref_broadening=self.Tref_broadening,
            Tmax=self.Tmax,
            Tmin=self.Tmin,
            dE=self.dE,
            dit_grid_resolution=self.dit_grid_resolution,
            diffmode=self.diffmode,
            single_broadening=self.single_broadening,
            single_broadening_parameters=self.single_broadening_parameters,
            warning=self.warning,
            **tracking,
        )
        if self._retain_line_map:
            self._line_map = _LineMap(**tracking["_line_map"])
        del self.nu_lines
        del self.elower
        del self.line_strength_Tref
        # legacy tuple remains for backward compatibility
        self.opainfo = (
            multi_index_uniqgrid,
            elower_grid,
            ngamma_ref_grid,
            n_Texp_grid,
            R,
            pmarray,
        )
        # new immutable VO mirrors opainfo
        self.pre_modit_info = PreMODITInfo(
            multi_index_uniqgrid=multi_index_uniqgrid,
            elower_grid=elower_grid,
            ngamma_ref_grid=ngamma_ref_grid,
            n_Texp_grid=n_Texp_grid,
            R=R,
            pmarray=pmarray,
        )
        self.ready = True

        self.ngrid_broadpar = len(multi_index_uniqgrid)
        self.ngrid_elower = len(elower_grid)
        if self.nstitch > 1:
            self.reshape_lbd_coeff()

    def _get_info_tuple(self):
        """Return (multi_index_uniqgrid, elower_grid, ngamma_ref_grid, n_Texp_grid, R, pmarray).

        Prefer the immutable PreMODITInfo if available; fall back to legacy self.opainfo.
        """
        if hasattr(self, "pre_modit_info") and self.pre_modit_info is not None:
            return self.pre_modit_info.as_tuple()
        return self.opainfo

    def _sets_capable_opacalculators(self):
        """sets capable opacalculators"""
        # opa calculators for PreMODIT
        from exojax.opacity.premodit.premodit import (
            xsmatrix_first,
            xsmatrix_nu_open_first,
            xsmatrix_nu_open_second,
            xsmatrix_nu_open_zeroth,
            xsmatrix_second,
            xsmatrix_zeroth,
            xsvector_first,
            xsvector_nu_open_first,
            xsvector_nu_open_second,
            xsvector_nu_open_zeroth,
            xsvector_second,
            xsvector_zeroth,
        )

        self.xsvector_close = {
            0: xsvector_zeroth,
            1: xsvector_first,
            2: xsvector_second,
        }
        self.xsmatrix_close = {
            0: xsmatrix_zeroth,
            1: xsmatrix_first,
            2: xsmatrix_second,
        }
        self.xsvector_stitch = {
            0: xsvector_nu_open_zeroth,
            1: xsvector_nu_open_first,
            2: xsvector_nu_open_second,
        }
        self.xsmatrix_stitch = {
            0: xsmatrix_nu_open_zeroth,
            1: xsmatrix_nu_open_first,
            2: xsmatrix_nu_open_second,
        }

    def reshape_lbd_coeff(self):
        """reshape lbd_coeff for stitching mode
        this method deletes self.lbd_coeff and creates self.lbd_coeff_reshaped
        self.lbd_coeff_reshaped has a dimension of (self.nstitch, diffmode+1, self.div_length, N_broadening, len(elower_grid))
        """

        shape_lbd = self.lbd_coeff.shape
        lbd_coeff_reshaped = np.zeros(
            (
                self.nstitch,
                shape_lbd[0],
                self.div_length,
                shape_lbd[2],  # N_broadening
                shape_lbd[3],  # N_Elower
            )
        )
        for i in range(self.nstitch):
            lbd_coeff_reshaped[i, ...] = self.lbd_coeff[
                :, i * self.div_length : (i + 1) * self.div_length, ...
            ]
        self.lbd_coeff_reshaped = np.array(lbd_coeff_reshaped)
        del self.lbd_coeff

    def xsvector(self, T: float, P: float) -> jnp.ndarray:
        """Compute cross section vector for given temperature and pressure.

        Args:
            T: Temperature in Kelvin
            P: Pressure in bar

        Returns:
            Cross section vector in cm²
        """
        from exojax.database.core.broadening import normalized_doppler_sigma

        (
            multi_index_uniqgrid,
            elower_grid,
            ngamma_ref_grid,
            n_Texp_grid,
            R,
            pmarray,
        ) = self._get_info_tuple()
        nsigmaD = normalized_doppler_sigma(T, self.molmass, R)

        qt = self.pf_provider.qr_single(T, self.Tref)

        if self.nstitch > 1:

            xsv = xsvector_stitch(
                T, P, nsigmaD, self.lbd_coeff_reshaped, self.Tref, R,
                self.nu_grid, elower_grid, multi_index_uniqgrid,
                ngamma_ref_grid, n_Texp_grid, qt, self.Tref_broadening,
                self.Twt, self.nu_grid_extended_array,
                kernel=self.xsvector_stitch[self.diffmode],
                div_length=self.div_length,
                filter_length_oneside=self.filter_length_oneside,
                output_length=self.output_length,
            )

        elif self.nstitch == 1:
            xsvector_func = self.xsvector_close[self.diffmode]
            xsv = xsvector_func(
                T,
                P,
                nsigmaD,
                self.lbd_coeff,
                self.Tref,
                R,
                pmarray,
                self.nu_grid,
                elower_grid,
                multi_index_uniqgrid,
                ngamma_ref_grid,
                n_Texp_grid,
                qt,
                self.Tref_broadening,
                self.Twt,
                profile_kernel=getattr(self, "profile_kernel", "analytic"),
            )
        else:
            raise ValueError("nstitch should be integer and larger than 1.")

        return xsv

    def xsmatrix(
        self,
        Tarr: Union[np.ndarray, jnp.ndarray],
        Parr: Union[np.ndarray, jnp.ndarray],
        *,
        lbd_coeff: Optional[Union[np.ndarray, jnp.ndarray]] = None,
    ) -> jnp.ndarray:
        """Compute cross section matrix for temperature and pressure arrays.

        Args:
            Tarr: Temperature array in K
            Parr: Pressure array in bar
            lbd_coeff: Optional explicit coefficients for JAX differentiation
                with nstitch=1. Defaults to the stored coefficients.

        Returns:
            Cross section matrix with shape (Nlayer, N_wavenumber) in cm²

        Raises:
            ValueError: If nstitch configuration is invalid
        """

        (
            multi_index_uniqgrid,
            elower_grid,
            ngamma_ref_grid,
            n_Texp_grid,
            R,
            pmarray,
        ) = self._get_info_tuple()

        if lbd_coeff is not None:
            if self.nstitch != 1:
                raise ValueError("Explicit lbd_coeff requires nstitch=1.")
            if lbd_coeff.shape != self.lbd_coeff.shape:
                raise ValueError("lbd_coeff must match the stored coefficient shape.")

        qtarr = jnp.asarray(self.pf_provider.qr_vector(Tarr, self.Tref))

        if self.nstitch > 1:

            return xsmatrix_stitch(
                Tarr, Parr, self.Tref, R, self.lbd_coeff_reshaped,
                self.nu_grid, ngamma_ref_grid, n_Texp_grid,
                multi_index_uniqgrid, elower_grid, self.molmass, qtarr,
                self.Tref_broadening, self.Twt, self.nu_grid_extended_array,
                kernel=self.xsmatrix_stitch[self.diffmode],
                div_length=self.div_length,
                filter_length_oneside=self.filter_length_oneside,
                output_length=self.output_length,
            )

        elif self.nstitch == 1:
            xsmatrix_func = self.xsmatrix_close[self.diffmode]
            xsm = xsmatrix_func(
                Tarr,
                Parr,
                self.Tref,
                R,
                pmarray,
                self.lbd_coeff if lbd_coeff is None else lbd_coeff,
                self.nu_grid,
                ngamma_ref_grid,
                n_Texp_grid,
                multi_index_uniqgrid,
                elower_grid,
                self.molmass,
                qtarr,
                self.Tref_broadening,
                self.Twt,
                profile_kernel=getattr(self, "profile_kernel", "analytic"),
            )
        else:
            raise ValueError("nstitch should be integer and larger than 1.")
        return xsm

    def lbd_log_strength_vjp(
        self, coeff_bar, *, line_map_path=None, block_size=65536, out=None
    ) -> np.ndarray:
        """Return the derivative of a scalar with respect to each log line strength.

        Build with ``retain_line_map=True`` or pass the matching HDF5 file from
        ``save_line_map`` as ``line_map_path``, including on restored calculators.
        An explicit file takes precedence over the in-memory map. Read up to
        ``block_size`` retained lines at a time. Optional ``out`` is a writable
        float64 vector or memmap of input size. Discard it if a read fails.

        Supply the float64 cotangent of the stored LBD coefficients evaluated
        at this calculator's original state.
        For example, given a scalar function ``score`` of the cross sections::

            def objective(c):
                return score(opa.xsmatrix(T, P, lbd_coeff=c))

            bar = jax.grad(objective)(jnp.asarray(opa.lbd_coeff))
            slopes = opa.lbd_log_strength_vjp(bar)

        The host NumPy result follows the input line list, with zeros outside
        the grid. Each perturbation multiplies one reference strength by exp(u)
        at fixed line data and grid. Call this method outside JAX transforms.
        """
        if line_map_path is not None:
            if self.nstitch != 1:
                raise ValueError("A LineMap requires nstitch=1.")
            return lbd_log_strength_vjp_from_file(
                self.lbd_coeff, coeff_bar, line_map_path, block_size=block_size, out=out
            )
        if self._line_map is None:
            raise ValueError("Pass line_map_path or rebuild with retain_line_map=True.")
        return self._line_map.pullback(self.lbd_coeff, coeff_bar, block_size, out)

    def plot_broadening_parameters(self, figname="broadpar_grid.png", crit=300000):
        """plot broadening parameters and grids

        Args:
            figname (str, optional): output image file. Defaults to "broadpar_grid.png".
            crit (int, optional): sampling criterion. Defaults to 300000. when the number of lines is huge and if it exceeded ~ crit, we sample the lines to reduce the computation.
        """
        from exojax.plot.opaplot import plot_broadening_parameters_grids

        _, _, ngamma_ref_grid, n_Texp_grid, _, _ = self.opainfo
        gamma_ref_in = self.gamma_ref
        n_Texp_in = self.n_Texp
        plot_broadening_parameters_grids(
            ngamma_ref_grid,
            n_Texp_grid,
            self.nu_grid,
            self.resolution,
            gamma_ref_in,
            n_Texp_in,
            crit,
            figname,
        )


def _restore_partition_provider(contract: Dict[str, Any], arrays: Dict[str, np.ndarray]):
    kind = contract.get("kind")
    if kind == "exomol":
        _require(arrays, ["pf_T_gQT", "pf_gQT"])
        T_gQT = np.asarray(arrays["pf_T_gQT"])
        gQT = np.asarray(arrays["pf_gQT"])
        provider = ExomolPartitionProvider(T_gQT, gQT)
        return provider, {"T_gQT": T_gQT, "gQT": gQT}
    if kind == "hitran":
        _require(arrays, ["pf_T_gQT", "pf_gQT"])
        isotope = contract.get("isotope")
        if isotope is None:
            raise ValueError("Hitran partition provider missing isotope metadata.")
        T_gQT = np.asarray(arrays["pf_T_gQT"])
        gQT = np.asarray(arrays["pf_gQT"])
        uniqiso = (
            np.asarray(arrays["pf_uniqiso"]) if "pf_uniqiso" in arrays else None
        )
        provider = HitranPartitionProvider(isotope, uniqiso, T_gQT, gQT)
        return provider, {"T_gQT": T_gQT, "gQT": gQT, "isotope": isotope, "uniqiso": uniqiso}
    raise ValueError(f"Unsupported partition provider kind: {kind}")


def _restore_broadening_strategy(contract: Dict[str, Any], arrays: Dict[str, np.ndarray]):
    kind = contract.get("kind")
    if kind == "exomol":
        _require(arrays, ["broadening_n_Texp_template", "broadening_alpha_ref"])
        n_Texp = np.asarray(arrays["broadening_n_Texp_template"])
        alpha_ref = np.asarray(arrays["broadening_alpha_ref"])
        strategy = ExomolBroadening(n_Texp, alpha_ref)
        return strategy
    if kind == "hitran":
        _require(arrays, ["broadening_n_air", "broadening_gamma_air"])
        n_air = np.asarray(arrays["broadening_n_air"])
        gamma_air = np.asarray(arrays["broadening_gamma_air"])
        strategy = HitranBroadening(n_air, gamma_air)
        return strategy
    raise ValueError(f"Unsupported broadening strategy kind: {kind}")
