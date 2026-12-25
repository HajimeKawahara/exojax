# src/exojax/opacity/__init__.py
"""
Public interface for opacity algorithms.

Heavy sub-modules are imported lazily so that
`import exojax.opacity` stays lightweight.
"""

from __future__ import annotations
import importlib
import sys
from types import ModuleType
from typing import Final

# --------------------------------------------------------------------
# Mapping: public name  →  "module.path:attribute"
# --------------------------------------------------------------------
_ALIAS: Final[dict[str, str]] = {
    "build_premodit": "exojax.opacity.multimol:build_premodit",
    "validate_opacity_grids": "exojax.opacity.multimol:validate_opacity_grids",
    "OpaPremodit": "exojax.opacity.premodit.api:OpaPremodit",
    "OpaDiffgrid": "exojax.opacity.diffgrid.api:OpaDiffgrid",
    "OpaDirect":   "exojax.opacity.lpf.api:OpaDirect",
    "OpaAlkali":   "exojax.opacity.alkali:OpaAlkali",
    "OpaAlkaliTable": "exojax.opacity.allard:OpaAlkaliTable",
    "OpaModit":    "exojax.opacity.modit.api:OpaModit",
    "OpaCKD":      "exojax.opacity.ckd.api:OpaCKD",
    "OpaCIA": "exojax.opacity.opacont:OpaCIA",
    "OpaRayleigh": "exojax.opacity.opacont:OpaRayleigh",
    "OpaHminus": "exojax.opacity.opacont:OpaHminus",
    "OpaMie": "exojax.opacity.opacont:OpaMie", 
    "saveopa": "exojax.opacity.io.ioopa:saveopa",
    "save_lbd": "exojax.opacity.premodit.lbd_io:save_lbd",
    "load_lbd": "exojax.opacity.premodit.lbd_io:load_lbd",
    "save_line_map": "exojax.opacity.premodit.lbd_io:save_line_map",
    "lbd_log_strength_vjp_from_file": "exojax.opacity.premodit.lbd:lbd_log_strength_vjp_from_file",
    "collect_lbd_metadata": "exojax.opacity.premodit.lbd_io:collect_lbd_metadata",
}

__all__ = list(_ALIAS)          # tab completion & help()

# --------------------------------------------------------------------
# Lazy loader
# --------------------------------------------------------------------
def __getattr__(name: str):  # noqa: D401
    """Resolve public classes on first access (lazy import)."""
    target = _ALIAS.get(name)
    if target is None:
        raise AttributeError(f"{__name__!r} has no attribute {name!r}")

    module_path, _, attr = target.partition(":")
    module: ModuleType = importlib.import_module(module_path)
    obj = getattr(module, attr)

    # Cache the resolved object so future look-ups are fast
    globals()[name] = obj
    return obj
