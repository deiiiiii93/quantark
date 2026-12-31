"""Foreign Exchange add-on calculator for SA-CCR.

Reference: Basel Committee SA-CCR document, paragraphs 170-171.

Methodology: group trades by currency pair (hedging set); full offset within a
pair; AddOn = SF x |effective notional|; sum across pairs (no cross-pair offset).

``EUR/USD`` and ``USD/EUR`` are the same FX rate, so they belong to the SAME hedging set, whose
key is the pair with its legs in alphabetical order. ``LONG`` is long the first currency of the
pair as the trade states it, so a trade stated the other way round enters with the opposite sign:
long EUR/USD and short USD/EUR are both long EUR and add up. A volatility trade is not turned
round: a pair's volatility has no direction.

The supervisory delta of an option depends on the ordering of the pair (a EUR/USD call and the same
contract as a USD/EUR put have different deltas), and one ordering must be used per pair (CRE52.59,
FAQ1), so a hedging set with options on both orderings is refused. Inputs are in ``"CCY1/CCY2"``
form (enforced by ``SACCRTrade``).
"""

from collections import defaultdict
from typing import Dict, List, Tuple

from quantark.saccr.engines.addons.base import BaseAddOn
from quantark.saccr.engines.maths import supervisory_delta
from quantark.saccr.models.enums import AssetClass, TransactionType
from quantark.saccr.models.netting_set import SACCRNettingSet
from quantark.saccr.models.trade import SACCRTrade
from quantark.saccr.parameters.supervisory import SupervisoryParameters
from quantark.util.exceptions import ValidationError


class FXAddOn(BaseAddOn):
    """Foreign Exchange add-on (paragraphs 170-171)."""

    ASSET_CLASS = AssetClass.FX
    LABEL = "FX"

    def _hedging_sets(
        self,
        trades: List[SACCRTrade],
        netting_set: SACCRNettingSet,
        transaction_type: TransactionType,
    ) -> Dict[str, float]:
        """One hedging set per currency pair (paragraph 161)."""
        trades_by_pair: Dict[str, List[SACCRTrade]] = defaultdict(list)
        for trade in trades:
            trades_by_pair[self._normalize_currency_pair(trade.currency_pair)].append(trade)
        return {
            f"{self.LABEL}:{pair}": self._calculate_pair_addon(pair_trades, netting_set, transaction_type)
            for pair, pair_trades in trades_by_pair.items()
        }

    def _calculate_pair_addon(
        self,
        trades: List[SACCRTrade],
        netting_set: SACCRNettingSet,
        transaction_type: TransactionType = TransactionType.REGULAR,
    ) -> float:
        """Add-on for a single currency-pair hedging set (paragraph 171)."""
        if transaction_type == TransactionType.REGULAR:
            quoted = sorted({trade.currency_pair for trade in trades if trade.is_option})
            if len(quoted) > 1:
                raise ValidationError(
                    f"FX options are stated on both {quoted[0]} and {quoted[1]}; their supervisory delta depends on "
                    "the ordering, so state them all on one (CRE52.59, FAQ1): swap call and put, invert the "
                    "underlying and strike prices, and keep the position")
        effective_notional = 0.0
        for trade in trades:
            # the notional is already in domestic currency (paragraph 171)
            effective_notional += self._effective_notional(trade, netting_set)
        return self._supervisory_factor(trades[0], transaction_type) * abs(effective_notional)

    def _effective_notional(self, trade: SACCRTrade, netting_set: SACCRNettingSet) -> float:
        """``delta_i x d_i x MF_i`` in the direction of the hedging set's pair."""
        value = super()._effective_notional(trade, netting_set)
        if (trade.transaction_type == TransactionType.REGULAR
                and trade.currency_pair != self._normalize_currency_pair(trade.currency_pair)):
            return -value
        return value

    @staticmethod
    def _delta(trade: SACCRTrade) -> float:
        return supervisory_delta(
            position=trade.position,
            is_option=trade.is_option,
            option_type=trade.option_type,
            underlying_price=trade.underlying_price,
            strike_price=trade.strike_price,
            exercise_date=trade.exercise_date,
            supervisory_volatility=(
                SupervisoryParameters.get_option_volatility(AssetClass.FX)
                if trade.is_option else None
            ),
        )

    @staticmethod
    def _normalize_currency_pair(pair: str) -> str:
        """Normalize a canonical ``CCY1/CCY2`` pair to a sorted hedging-set key."""
        legs = pair.split("/")
        if len(legs) == 2:
            legs.sort()
            return f"{legs[0]}/{legs[1]}"
        return pair
