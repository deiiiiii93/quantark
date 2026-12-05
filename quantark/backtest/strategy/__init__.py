"""Deprecated alias of :mod:`quantark.hedging.strategy`.

The strategy package moved to ``quantark.hedging.strategy``. This module
registers the new package and every one of its submodules under the old
dotted names in ``sys.modules`` so both spellings yield the *same* module
objects (no duplicate classes, no ``isinstance`` split). It deliberately
contains no submodule files: a real ``quantark/backtest/strategy/x.py`` would
be found by ``PathFinder`` and executed a second time.
"""

import importlib
import pkgutil
import sys
import warnings

import quantark.hedging.strategy as _new

warnings.warn(
    "quantark.backtest.strategy moved to quantark.hedging.strategy; "
    "import from quantark.hedging instead",
    DeprecationWarning,
    stacklevel=2,
)

for _info in pkgutil.iter_modules(_new.__path__):
    _mod = importlib.import_module(f"{_new.__name__}.{_info.name}")
    sys.modules[f"quantark.backtest.strategy.{_info.name}"] = _mod

# Swap the package itself; the import machinery returns sys.modules[name].
sys.modules["quantark.backtest.strategy"] = _new
