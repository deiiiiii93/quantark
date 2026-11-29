"""Deprecated 0.16 module paths of QUAD V1, kept as aliases until 0.18.0.

0.17.0 moved every non-V2 QUAD module into ``quad/v1/``. Each old module file calls :func:`alias`, which warns and
replaces itself in ``sys.modules`` with the new module object, so both spellings name ONE module: a monkeypatch through
either is seen through the other, and module state (the adapter registry, the first-step matrix pool) is never
duplicated. A re-exporting shim (``from new import *``) would split that identity.
"""
from __future__ import annotations

import importlib
import sys
import warnings

REMOVED_IN = "0.18.0"

#: 0.16 module name under ``quad`` -> its 0.17 module under ``quad.v1``. Each key has an alias file beside this one.
MOVED = {
    "snowball_quad_engine": "snowball",
    "phoenix_quad_engine": "phoenix",
    "ko_reset_snowball_quad_engine": "ko_reset",
    "european_quad_engine": "european",
    "discrete_quad_engine": "discrete",
    "quad_core": "core",
    "quad_math": "quad_math",
    "quad_adapters": "adapters",
    "term_inputs": "term_inputs",
    "first_step": "first_step",
    "local_step": "local_step",
    "v1_adjoint": "adjoint",
    "v1_coupons_forward": "coupons_forward",
    "v1_statistics": "statistics",
}


def alias(old: str, new: str) -> None:
    """Make the module being imported as ``old`` the already-canonical module ``new``.

    Called from the old module's own body; the import system returns ``sys.modules[old]`` after the body runs and
    binds that object on the parent package, so the caller receives the ``new`` module itself.
    """
    warnings.warn(
        f"{old} is deprecated; import {new} instead (the old path is removed in {REMOVED_IN})",
        DeprecationWarning,
        stacklevel=2,
    )
    sys.modules[old] = importlib.import_module(new)
