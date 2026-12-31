"""Base class for asset-class add-on calculators.

Reference: Basel Committee SA-CCR document, paragraphs 150-165 and 184.

Hedging sets of one asset class (paragraphs 161-163):

- the regular trades form the class's own hedging sets (one per currency, currency pair, ...);
- volatility transactions form separate hedging sets built the same way (paragraph 163), with the
  supervisory factor times 5;
- basis transactions form one separate hedging set per pair of risk factors (paragraph 162), with the
  supervisory factor times one-half; long and short are with respect to the basis.

Each hedging set follows the aggregation rules of its asset class, and nothing offsets across hedging sets.
"""

from abc import ABC, abstractmethod
from typing import Dict, Hashable, List, Tuple

from quantark.saccr.engines.maths import (
    maturity_factor_unmargined,
    maturity_factor_margined,
)
from quantark.saccr.models.enums import AssetClass, TransactionType
from quantark.saccr.models.netting_set import SACCRNettingSet
from quantark.saccr.models.trade import SACCRTrade
from quantark.saccr.parameters.supervisory import SupervisoryParameters
from quantark.util.exceptions import ValidationError


class BaseAddOn(ABC):
    """Abstract base class for asset-class add-on calculators.

    The primary contract is :meth:`calculate_with_breakdown`, which returns the
    total add-on for the asset class plus a per-hedging-set breakdown used to
    populate :class:`~quantark.saccr.results.result.SACCRResult`. :meth:`calculate`
    is a convenience returning just the total.
    """

    #: the asset class this calculator handles
    ASSET_CLASS: AssetClass
    #: first part of every hedging-set label
    LABEL: str

    def calculate_with_breakdown(
        self,
        trades: List[SACCRTrade],
        netting_set: SACCRNettingSet,
    ) -> Tuple[float, Dict[str, float]]:
        """Return ``(total_addon, {hedging_set_label: addon})`` for this asset class.

        Labels: the class's own sets as before (``IR:USD``, ``EQUITY``); volatility sets with ``:VOLATILITY``
        appended; basis sets ``<class>[:currency]:BASIS:<factor>/<factor>``.
        """
        by_type: Dict[TransactionType, List[SACCRTrade]] = {tt: [] for tt in TransactionType}
        for trade in trades:
            if trade.asset_class == self.ASSET_CLASS:
                by_type[trade.transaction_type].append(trade)

        breakdown: Dict[str, float] = {}
        for transaction_type, suffix in ((TransactionType.REGULAR, ""), (TransactionType.VOLATILITY, ":VOLATILITY")):
            if by_type[transaction_type]:
                for label, addon in self._hedging_sets(
                        by_type[transaction_type], netting_set, transaction_type).items():
                    breakdown[label + suffix] = addon

        basis_sets: Dict[Hashable, List[SACCRTrade]] = {}
        for trade in by_type[TransactionType.BASIS]:
            basis_sets.setdefault((self._basis_scope(trade), tuple(sorted(trade.basis_pair))), []).append(trade)
        for (scope, pair), set_trades in basis_sets.items():
            label = ":".join([self.LABEL, *scope, "BASIS", "/".join(pair)])
            breakdown[label] = self._basis_hedging_set(set_trades, netting_set)

        total = 0.0
        for addon in breakdown.values():
            total += addon
        return total, breakdown

    @abstractmethod
    def _hedging_sets(
        self,
        trades: List[SACCRTrade],
        netting_set: SACCRNettingSet,
        transaction_type: TransactionType,
    ) -> Dict[str, float]:
        """``{label: addon}`` of the class's hedging sets (paragraph 161) over ``trades``, all of
        ``transaction_type`` (REGULAR or VOLATILITY), which scales the supervisory factor."""

    def _basis_scope(self, trade: SACCRTrade) -> Tuple[str, ...]:
        """What separates two basis sets on the same pair of factors besides the pair (IR: the currency)."""
        return ()

    def _basis_hedging_set(self, trades: List[SACCRTrade], netting_set: SACCRNettingSet) -> float:
        """Add-on of one basis hedging set: every trade is on the same single factor (the basis), so long and short
        offset in full and one supervisory factor applies. Interest rates override it (maturity buckets)."""
        factors = {self._supervisory_factor(t, TransactionType.BASIS) for t in trades}
        if len(factors) != 1:
            raise ValidationError(
                f"Basis hedging set {'/'.join(sorted(trades[0].basis_pair))}: trades carry different supervisory "
                f"factors {sorted(factors)}; state the same rating, index flag or commodity type on each")
        effective_notional = 0.0
        for trade in trades:
            effective_notional += self._effective_notional(trade, netting_set)
        return factors.pop() * abs(effective_notional)

    def _effective_notional(self, trade: SACCRTrade, netting_set: SACCRNettingSet) -> float:
        """``delta_i x d_i x MF_i``. A basis trade is long the FIRST factor of ``basis_pair`` against the second, so
        the sign flips when the pair is stated against the hedging set's (sorted) order."""
        value = self._delta(trade) * self._adjusted_notional(trade) * self.get_maturity_factor(trade, netting_set)
        if trade.transaction_type == TransactionType.BASIS and tuple(sorted(trade.basis_pair)) != trade.basis_pair:
            return -value
        return value

    def _adjusted_notional(self, trade: SACCRTrade) -> float:
        """Trade-level adjusted notional ``d_i`` (paragraph 157); IR and credit scale by the supervisory duration."""
        return trade.notional

    @staticmethod
    @abstractmethod
    def _delta(trade: SACCRTrade) -> float:
        """Supervisory delta (paragraph 159)."""

    def _supervisory_factor(self, trade: SACCRTrade, transaction_type: TransactionType) -> float:
        """The trade's supervisory factor (Table 2), scaled for its transaction type (paragraph 184)."""
        return SupervisoryParameters.get_supervisory_factor(
            self.ASSET_CLASS,
            credit_rating=trade.credit_rating,
            index_grade=trade.index_grade,
            is_index=trade.is_index,
            commodity_type=trade.commodity_type,
            transaction_type=transaction_type,
        )

    def calculate(
        self,
        trades: List[SACCRTrade],
        netting_set: SACCRNettingSet,
    ) -> float:
        """Return the total add-on for this asset class."""
        total, _ = self.calculate_with_breakdown(trades, netting_set)
        return total

    def get_maturity_factor(
        self,
        trade: SACCRTrade,
        netting_set: SACCRNettingSet,
    ) -> float:
        """Maturity factor for a trade (paragraph 164).

        Margined netting sets use the MPOR-based factor; unmargined sets use the
        trade-maturity factor.
        """
        if netting_set.is_margined:
            return maturity_factor_margined(netting_set.mpor_years)
        return maturity_factor_unmargined(trade.maturity)
