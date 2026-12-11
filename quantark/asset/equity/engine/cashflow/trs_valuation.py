"""Risk-stack bridge for Total Return Swaps.

The realized-cashflow :class:`TotalReturnSwapEngine` prices a TRS from an observed
price path and returns a per-period cashflow table. The risk modules (Position,
VaR, stress, dynamic scenario, backtest) speak a different language: a
mark-to-market value as a function of a :class:`PricingEnvironment`, plus
bump-revaluation greeks.

:class:`TRSValuationEngine` bridges the two. It maps a ``PricingEnvironment``'s
spot (and, opt-in, funding rate) onto the *valuation-date slice* of the TRS price
path, re-runs the cashflow engine, and reads the valuation-date ``present_value``
as the swap mark-to-market. A TRS is delta-one on its float leg, so spot delta is
recovered by bumping that valuation-date observation and re-pricing, funding-rate
exposure by bumping ``fix_leg.rate``, and dividend-yield carry sensitivity
(``dividend_rho`` / ``rhoq``) analytically from the forward equity leg.

Two measures, by design. The mark-to-market is the ACCOUNTING value (unrealized
spot MTM plus accrued interest) and does not move with the dividend yield. The
desk is exposed to the forward the equity leg settles on, so ``dividend_rho`` is
the forward sensitivity of the dividends the receiver does NOT get
(``1 - float_leg.dividend_deliver_ratio``), not d(mark_to_market)/dq.

Because the bridge consumes a standard ``PricingEnvironment``, the revaluation
machinery in VaR / stress / dynamic-scenario operates on a swap position with no
changes to those engines.
"""

from dataclasses import replace
from datetime import datetime
import math
from typing import Dict, Optional

from quantark.priceenv import PricingEnvironment
from quantark.priceenv.clock_validation import declared_time_map, is_clock_wrapped
from quantark.asset.equity.product.swap.trs_params import PricingParams, TRSParams
from quantark.asset.equity.engine.cashflow.total_return_swap_engine import (
    TotalReturnSwapEngine,
)
from quantark.util.calendar import Calendar, calculate_year_fraction
from quantark.util.exceptions import MarketDataError, ValidationError
from quantark.util.numerical import is_zero

# Present value is extracted at high precision so finite-difference greeks are not
# swamped by the engine's display rounding.
_PV_PRECISION = 10


class TRSValuationEngine:
    """Marks a single-asset TRS to market under a :class:`PricingEnvironment`.

    Args:
        base_params: The contractual TRS parameters (observed path, legs, events,
            margin, valuation date).
        funding_rate_ref: Reference funding rate the contractual ``fix_leg.rate``
            was struck against. When ``None`` (default) the financing leg is a
            fixed contractual rate and env rate shocks do not move the base MtM
            (``rho`` is still available by directly bumping ``fix_leg.rate``).
            When supplied, the financing leg floats: ``financing(env) =
            fix_leg.rate + (env.get_rate(tenor) - funding_rate_ref)``.
    """

    def __init__(
        self, base_params: TRSParams, *, funding_rate_ref: Optional[float] = None
    ) -> None:
        if base_params.pricing is None:
            raise ValidationError("TRS pricing parameters must be provided")
        self._base = base_params
        self._engine = TotalReturnSwapEngine()
        self._funding_rate_ref = funding_rate_ref
        self._val_date = base_params.pricing.valuation_date
        if self._val_date not in base_params.asset.asset_prices.index:
            raise ValidationError(
                f"valuation date {self._val_date!r} is not an observed price date; "
                "spot revaluation requires the valuation date to be a path pivot"
            )

    # ------------------------------------------------------------------ #
    # Parameter cloning / pricing
    # ------------------------------------------------------------------ #
    def _clone(
        self, spot: Optional[float] = None, financing_rate: Optional[float] = None
    ) -> TRSParams:
        """Return a TRS parameter copy with the valuation-date spot and/or the
        financing rate overridden. Calendars/events/margin are shared (never
        mutated); only the price series and fixed-leg rate are replaced."""
        prices = self._base.asset.asset_prices.copy()
        if spot is not None:
            prices.loc[self._val_date] = spot
        new_asset = replace(self._base.asset, asset_prices=prices)

        fix_leg = self._base.fix_leg
        if financing_rate is not None:
            fix_leg = replace(self._base.fix_leg, rate=financing_rate)

        return replace(self._base, asset=new_asset, fix_leg=fix_leg)

    def _present_value(self, params: TRSParams) -> float:
        """Run the cashflow engine and read the valuation-date present value."""
        pricing: PricingParams = params.pricing  # type: ignore[assignment]
        params = replace(params, pricing=replace(pricing, output_mode="spot"))
        df = self._engine.price(params, precision=_PV_PRECISION)
        pv = df.iloc[-1]["present_value"]
        if isinstance(pv, str):
            raise MarketDataError(
                "TRS present_value is non-numeric at the valuation date; "
                "the valuation-date row produced no priced cashflow"
            )
        return float(pv)

    # ------------------------------------------------------------------ #
    # Public mark-to-market / greeks
    # ------------------------------------------------------------------ #
    def remaining_tenor(self) -> float:
        """Year fraction from the valuation date to contract maturity (ACT/365)."""
        end = max(self._base.fix_leg.end_date, self._base.float_leg.end_date)
        start = datetime.strptime(self._val_date, "%Y-%m-%d")
        finish = datetime.strptime(end, "%Y-%m-%d")
        return max((finish - start).days / 365.0, 0.0)

    def _financing_rate(self, pricing_env: Optional[PricingEnvironment]) -> Optional[float]:
        """Financing rate implied by the env, or ``None`` to keep contractual."""
        if self._funding_rate_ref is None or pricing_env is None:
            return None
        env_rate = pricing_env.get_rate(self.remaining_tenor())
        return self._base.fix_leg.rate + (env_rate - self._funding_rate_ref)

    def mark_to_market(
        self,
        pricing_env: Optional[PricingEnvironment] = None,
        *,
        spot: Optional[float] = None,
        financing_rate: Optional[float] = None,
    ) -> float:
        """Mark-to-market value (valuation-date present value) of one swap.

        Spot is taken from ``pricing_env`` unless ``spot`` is given explicitly;
        the financing rate follows the funding-flow-through rule unless overridden.
        """
        if spot is None and pricing_env is not None:
            spot = pricing_env.spot
        if financing_rate is None:
            financing_rate = self._financing_rate(pricing_env)
        return self._present_value(self._clone(spot=spot, financing_rate=financing_rate))

    def _active_shares(self) -> float:
        """Active asset share count (``N / S_0``) on the contract valuation date.

        Returns ``float_leg.initial_notional / asset_initial_price`` directly when
        no redemption or share-dividend events exist; otherwise reads the active
        ``asset_quantity`` at ``self._val_date`` from the notional schedule so
        carry risk stays aligned with spot ``delta``.
        """
        s0 = float(self._base.asset.asset_initial_price)
        if not math.isfinite(s0) or s0 <= 0.0 or is_zero(s0):
            raise ValidationError(
                f"asset_initial_price must be positive and finite, got {s0!r}"
            )
        events = self._base.events.events or {}
        if not events.get("redm") and not events.get("div_share"):
            return float(self._base.float_leg.initial_notional) / s0

        schedule = self._engine.create_notional_schedule(self._base)
        for row in schedule:
            if row["date"] == self._val_date:
                return float(row["asset_quantity"])
        return float(self._base.float_leg.initial_notional) / s0

    def dividend_rho(self, pricing_env: PricingEnvironment) -> float:
        """Desk dividend-yield sensitivity (``rhoq``) per +1% shift in ``q``.

        The desk's forward view, not a derivative of :meth:`mark_to_market` (the
        accounting value is flat in ``q``). From the forward equity return leg,
        on the share of future cash dividends the receiver does not get:

            Rhoq_swap = -(1 - delta) * (eta * N / S_0) * D_pay * F * T_q

        reported in standard ``EquityGreek`` units (PV change per +1% change in
        dividend yield, i.e. scaled by ``0.01``):

            dividend_rho = -0.01 * (1 - delta) * (eta * N / S_0) * D_pay * F * T_q

        where:
            - ``delta`` is ``float_leg.dividend_deliver_ratio``: 1.0 (a
              total-return swap, the default) returns exactly ``0.0``; 0.0 is a
              price-return swap
            - ``eta`` is ``float_leg.direction`` (+1 long equity return, -1 short)
            - ``N / S_0`` is the active asset share count on the valuation date
            - ``F = (S / DF(T)) * exp(-q(T) * T)`` is the forward price at
              ``float_leg.end_date``
            - ``D_pay = DF(T_pay)`` discounts from the payment date
              (``float_leg.end_date`` shifted by ``float_leg.payment_lag``
              business days)
            - ``T_q`` is the dividend-yield tenor on the dividend curve's clock
              (calendar inner time when ``TradingClock``-wrapped or declared
              ``CALENDAR_YEAR`` on ``BUSINESS_DAYS``, else ``T``)
        """
        retained = 1.0 - self._base.float_leg.dividend_deliver_ratio
        if is_zero(retained):
            return 0.0

        spot = float(pricing_env.spot)
        if not math.isfinite(spot) or spot <= 0.0 or is_zero(spot):
            raise ValidationError("spot must be positive to compute swap greeks")

        payment_lag = int(self._base.float_leg.payment_lag)
        if payment_lag < 0:
            raise ValidationError(
                f"float_leg.payment_lag must be non-negative, got {payment_lag}"
            )

        signed_shares = float(self._base.float_leg.direction) * self._active_shares()

        end_dt = datetime.strptime(self._base.float_leg.end_date, "%Y-%m-%d")
        contract_val_dt = datetime.strptime(self._val_date, "%Y-%m-%d")
        val_dt = Calendar._normalize_date(pricing_env.valuation_date)
        if val_dt >= end_dt or contract_val_dt >= end_dt:
            return 0.0

        env_cal = (
            getattr(pricing_env, "calendar", None)
            or self._base.float_leg.payment_calendar
            or self._base.fix_leg.payment_calendar
        )
        T = calculate_year_fraction(
            val_dt,
            end_dt,
            pricing_env.day_count_convention,
            pricing_env.bus_days_in_year,
            calendar=env_cal,
        )
        if T <= 0.0 or is_zero(T):
            return 0.0

        if payment_lag == 0:
            T_pay = T
        else:
            pay_cal = (
                self._base.float_leg.payment_calendar
                or self._base.fix_leg.payment_calendar
                or getattr(pricing_env, "calendar", None)
            )
            if pay_cal is None:
                raise ValidationError(
                    "float_leg.payment_lag > 0 requires a payment_calendar "
                    "or pricing_env.calendar"
                )
            pay_dt = pay_cal.add_business_days(end_dt, payment_lag)
            T_pay = calculate_year_fraction(
                val_dt,
                pay_dt,
                pricing_env.day_count_convention,
                pricing_env.bus_days_in_year,
                calendar=env_cal,
            )

        D_pay = (
            1.0
            if is_zero(T_pay)
            else float(pricing_env.get_discount_factor(T_pay))
        )
        if not math.isfinite(D_pay) or D_pay <= 0.0:
            raise ValidationError(
                f"Discount factor must be positive and finite at T_pay={T_pay}, got {D_pay!r}"
            )

        df_end = float(pricing_env.get_discount_factor(T))
        if not math.isfinite(df_end) or df_end <= 0.0:
            raise ValidationError(
                f"Discount factor must be positive and finite at T={T}, got {df_end!r}"
            )
        q = float(pricing_env.get_div_yield(T))
        forward = (spot / df_end) * math.exp(-q * T)

        if is_clock_wrapped(pricing_env.div_yield):
            T_q = float(pricing_env.div_yield.to_inner_time(T))
        elif pricing_env.div_yield is None:
            t_map = declared_time_map(pricing_env, "div_yield")
            T_q = float(t_map.to_calendar(T)) if t_map is not None else float(T)
        else:
            T_q = float(T)

        return -0.01 * retained * signed_shares * D_pay * forward * T_q

    def greeks(
        self,
        pricing_env: PricingEnvironment,
        *,
        spot_bump: float = 0.01,
        rate_bump: float = 1e-4,
    ) -> Dict[str, float]:
        """Per-contract greeks by central finite differences plus analytical ``dividend_rho``.

        ``spot_bump`` is a fractional shift of spot; ``rate_bump`` is an absolute
        shift of the financing rate. Returns the equity core-greek keys (vega and
        theta are zero — a TRS has no volatility dependence; ``rho`` is per unit
        of financing rate; ``dividend_rho`` is per +1% dividend-yield shift).
        """
        spot = pricing_env.spot
        fin = self._financing_rate(pricing_env)
        base = self._present_value(self._clone(spot=spot, financing_rate=fin))

        h = spot * spot_bump
        if h <= 0.0:
            raise ValidationError("spot must be positive to compute swap greeks")
        up = self._present_value(self._clone(spot=spot + h, financing_rate=fin))
        down = self._present_value(self._clone(spot=spot - h, financing_rate=fin))
        delta = (up - down) / (2.0 * h)
        gamma = (up - 2.0 * base + down) / (h * h)

        # Rho: bump the financing rate directly (available even when the env
        # funding flow-through is off, i.e. funding_rate_ref is None).
        fin_base = fin if fin is not None else self._base.fix_leg.rate
        rho_up = self._present_value(
            self._clone(spot=spot, financing_rate=fin_base + rate_bump)
        )
        rho_down = self._present_value(
            self._clone(spot=spot, financing_rate=fin_base - rate_bump)
        )
        rho = (rho_up - rho_down) / (2.0 * rate_bump)

        return {
            "price": base,
            "delta": delta,
            "gamma": gamma,
            "vega": 0.0,
            "theta": 0.0,
            "rho": rho,
            "dividend_rho": self.dividend_rho(pricing_env),
        }
