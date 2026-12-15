"""
Strategy framework for backtesting.

Includes abstract base strategy and concrete implementations for:
- Equity: delta-neutral, Whalley-Wilmott band, minimum-variance delta,
  and multi-Greek (delta+gamma, delta+vega, delta+gamma+vega) hedging
- Fixed Income: DV01-neutral and convexity-neutral hedging
"""

from quantark.hedging.strategy.base_strategy import (
    BaseStrategy,
    AssetClass,
    HedgingTarget,
    passes_frequency_gate,
)
from quantark.hedging.strategy.futures_delta_strategy import (
    AutocallableDeltaHedgeStrategy,
    ProportionalFuturesDeltaHedgeStrategy,
)
from quantark.hedging.strategy.futures_bucket_strategy import (
    HEDGE_OBJECTIVES,
    FuturesBucketHedgeStrategy,
    FuturesHedgeTargets,
    ideal_targets,
)
from quantark.hedging.strategy.hand_rounding import HandLeg, hands_within_limit, round_down_hands
from quantark.hedging.strategy.delta_neutral_strategy import DeltaNeutralStrategy
from quantark.hedging.strategy.dv01_neutral_strategy import DV01NeutralStrategy
from quantark.hedging.strategy.convexity_neutral_strategy import ConvexityNeutralStrategy
from quantark.hedging.strategy.fx_delta_neutral_strategy import FXDeltaNeutralStrategy
from quantark.hedging.strategy.credit_spread_neutral_strategy import CreditSpreadNeutralStrategy
from quantark.hedging.strategy.hedge_optimizer import HedgeOptimizer, HedgeTarget
from quantark.hedging.strategy.hedge_instruments import (
    BaseHedgeInstrument,
    SpotHedgeInstrument,
    FuturesHedgeInstrument,
    OptionHedgeInstrument,
)
from quantark.hedging.strategy.multi_greek_strategy import (
    MultiGreekHedgeStrategy,
    DeltaGammaNeutralStrategy,
    DeltaVegaNeutralStrategy,
    DeltaGammaVegaNeutralStrategy,
)
from quantark.hedging.strategy.whalley_wilmott_strategy import WhalleyWilmottStrategy
from quantark.hedging.strategy.min_variance_delta_strategy import (
    MinimumVarianceDeltaStrategy,
)
from quantark.hedging.strategy.scenarios import (
    MarketScenario,
    apply_scenario,
    instrument_scenario_pnl,
    portfolio_scenario_pnl,
)
from quantark.hedging.strategy.scenario_hedge_strategy import ScenarioHedgeStrategy
from quantark.hedging.strategy.semi_static_strategy import SemiStaticHedgeStrategy
from quantark.hedging.strategy.barrier_trigger_strategy import (
    BarrierTriggerHedgeStrategy,
)
from quantark.hedging.strategy.triggered_hedge_strategy import (
    HedgeTrigger,
    TriggeredHedgeStrategy,
)

__all__ = [
    'AutocallableDeltaHedgeStrategy',
    'ProportionalFuturesDeltaHedgeStrategy',
    # Multi-leg futures carry hedging
    'FuturesBucketHedgeStrategy',
    'FuturesHedgeTargets',
    'HEDGE_OBJECTIVES',
    'ideal_targets',
    # Whole-hand rounding
    'HandLeg',
    'hands_within_limit',
    'round_down_hands',
    # Base
    'BaseStrategy',
    'AssetClass',
    'HedgingTarget',
    'passes_frequency_gate',
    # Equity strategies
    'DeltaNeutralStrategy',
    'WhalleyWilmottStrategy',
    'MinimumVarianceDeltaStrategy',
    # Multi-Greek hedging
    'HedgeOptimizer',
    'HedgeTarget',
    'BaseHedgeInstrument',
    'SpotHedgeInstrument',
    'FuturesHedgeInstrument',
    'OptionHedgeInstrument',
    'MultiGreekHedgeStrategy',
    'DeltaGammaNeutralStrategy',
    'DeltaVegaNeutralStrategy',
    'DeltaGammaVegaNeutralStrategy',
    # Event/scenario/barrier hedging
    'MarketScenario',
    'apply_scenario',
    'instrument_scenario_pnl',
    'portfolio_scenario_pnl',
    'ScenarioHedgeStrategy',
    'SemiStaticHedgeStrategy',
    'BarrierTriggerHedgeStrategy',
    'HedgeTrigger',
    'TriggeredHedgeStrategy',
    # Fixed Income strategies
    'DV01NeutralStrategy',
    'ConvexityNeutralStrategy',
    # FX strategies
    'FXDeltaNeutralStrategy',
    # Credit strategies
    'CreditSpreadNeutralStrategy',
]
