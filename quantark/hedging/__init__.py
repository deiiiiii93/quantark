"""Hedging: strategies, the futures hedge ledger and futures book risk.

Relocated from ``quantark.backtest`` (strategy package, ``futures_ledger``,
``futures_risk``). This package depends on neither the backtest engine nor the
execution kernel nor ``quantark-workstation``; they depend on it.
"""

from quantark.hedging.strategy import *  # noqa: F401,F403
from quantark.hedging.strategy import __all__ as _strategy_all
from quantark.hedging.futures_ledger import (
    FuturesHedgeBook,
    FuturesHedgePosition,
    FuturesRollPolicy,
    LegState,
    NextQuarterRollPolicy,
    apply_trade,
)
from quantark.hedging.futures_risk import (
    CarryRiskSettings,
    FuturesBookRisk,
    FuturesBucket,
    bucket_contract_equivalent,
    gross_contractual_notional,
    gross_of,
    held_book_risk,
    parallel_of,
    rhoq_bp_per_1pct,
    spot_1pct_bp,
    spot_delta_hands,
)

__all__ = list(_strategy_all) + [
    "FuturesHedgeBook",
    "FuturesHedgePosition",
    "FuturesRollPolicy",
    "LegState",
    "NextQuarterRollPolicy",
    "apply_trade",
    "CarryRiskSettings",
    "FuturesBookRisk",
    "FuturesBucket",
    "bucket_contract_equivalent",
    "gross_contractual_notional",
    "gross_of",
    "held_book_risk",
    "parallel_of",
    "rhoq_bp_per_1pct",
    "spot_1pct_bp",
    "spot_delta_hands",
]
