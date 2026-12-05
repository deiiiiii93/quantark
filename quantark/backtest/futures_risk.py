"""Deprecated alias of :mod:`quantark.hedging.futures_risk` (same module object)."""

import sys
import warnings

import quantark.hedging.futures_risk as _new

warnings.warn(
    "quantark.backtest.futures_risk moved to quantark.hedging.futures_risk; "
    "import from quantark.hedging instead",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = _new
