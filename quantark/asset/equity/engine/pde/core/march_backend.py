"""Which march advances a 1D PDE problem's plain time steps (``PDEParams.march_backend``).

``PDEMarchBackend.PYTHON`` is the default arithmetic. Long autocalls with implicit defaults may batch the
same solves when the optional kernel matches the platform LAPACK. Explicit PYTHON never does. ``NUMBA`` hands every
run of plain steps to one compiled kernel (``core.segment``); its prices and engine greeks match PYTHON to the
pricing gate (``rel 1e-9``), not bit for bit, so it is opt-in.

A ``PDEParams`` whose ``march_backend`` is unset (``None``) uses the process default: the environment variable
``QUANTARK_PDE_MARCH_BACKEND`` ("python" | "numba"; unset = PYTHON). ``set_default_march_backend`` and the
``default_march_backend`` context manager write that variable, so every worker process started after it is set
(spawn, fork, subprocess, the execution framework's process backend) inherits the same switch; it can also be
exported in the shell. The 2D Heston / SLV solvers never take the process default.

numba is the optional ``accel`` extra: asking for NUMBA without it raises ``ValidationError``.
"""
from __future__ import annotations

import importlib.util
import os
from contextlib import contextmanager
from typing import Optional, Union

from quantark.util.enum.engine_enums import PDEMarchBackend
from quantark.util.exceptions import ValidationError

__all__ = ["ENV_VAR", "coerce", "default_march_backend", "get_default_march_backend", "numba_available", "require_numba",
           "resolve", "set_default_march_backend"]

#: The process default's single source of truth, inherited by worker processes (adopt-numba spec A15).
ENV_VAR = "QUANTARK_PDE_MARCH_BACKEND"
_INSTALL = 'pip install "quantark[accel]"'


def numba_available() -> bool:
    """Whether numba can be imported (looked up, not imported: the compile is lazy)."""
    return importlib.util.find_spec("numba") is not None


def require_numba() -> None:
    """Raise ``ValidationError`` naming the extra when numba is not installed."""
    if not numba_available():
        raise ValidationError(
            f"march_backend=NUMBA needs numba, which is the optional accel extra: {_INSTALL}")


def coerce(value: Union[PDEMarchBackend, str, None]) -> Optional[PDEMarchBackend]:
    """``value`` as a ``PDEMarchBackend`` (lower-case strings coerce); ``None`` stays ``None``."""
    if value is None or isinstance(value, PDEMarchBackend):
        return value
    if isinstance(value, str):
        try:
            return PDEMarchBackend(value.lower())
        except ValueError:
            pass
    raise ValidationError(
        f"march_backend must be None or one of {[b.value for b in PDEMarchBackend]}, got {value!r}")


def set_default_march_backend(backend: Union[PDEMarchBackend, str]) -> None:
    """Set the process default (``QUANTARK_PDE_MARCH_BACKEND``) used by every ``PDEParams`` whose
    ``march_backend`` is unset, in this process and in every worker process started afterwards."""
    resolved = coerce(backend)
    if resolved is None:
        raise ValidationError("the default march backend cannot be None; use PDEMarchBackend.PYTHON")
    if resolved is PDEMarchBackend.NUMBA:
        require_numba()
    os.environ[ENV_VAR] = resolved.value


def get_default_march_backend() -> PDEMarchBackend:
    """The process default: ``QUANTARK_PDE_MARCH_BACKEND`` (unset or empty = PYTHON)."""
    raw = os.environ.get(ENV_VAR, "")
    if not raw:
        return PDEMarchBackend.PYTHON
    try:
        return PDEMarchBackend(raw.strip().lower())
    except ValueError:
        raise ValidationError(
            f"{ENV_VAR}={raw!r} must be one of {[b.value for b in PDEMarchBackend]}") from None


@contextmanager
def default_march_backend(backend: Union[PDEMarchBackend, str]):
    """Set the process default for the ``with`` block; the previous value (or its absence) is restored on exit."""
    previous = os.environ.get(ENV_VAR)
    set_default_march_backend(backend)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(ENV_VAR, None)
        else:
            os.environ[ENV_VAR] = previous


def resolve(params, adapter=None) -> PDEMarchBackend:
    """The backend a march of ``params`` runs: the explicit field, else the process default. A 2D route
    (``adapter.route == "2D"``) always resolves PYTHON: its explicit NUMBA is refused by the route rules."""
    if adapter is not None and getattr(adapter, "route", None) == "2D":
        return PDEMarchBackend.PYTHON
    explicit = getattr(params, "march_backend", None)
    return explicit if explicit is not None else get_default_march_backend()
