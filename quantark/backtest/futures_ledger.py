"""Deprecated alias of :mod:`quantark.hedging.futures_ledger` (same module object)."""

import sys
import warnings

import quantark.hedging.futures_ledger as _new

warnings.warn(
    "quantark.backtest.futures_ledger moved to quantark.hedging.futures_ledger; "
    "import from quantark.hedging instead",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = _new
