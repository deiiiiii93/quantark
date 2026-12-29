"""
Configuration objects for OTC autocallable backtests.
"""

from collections.abc import MutableMapping
from dataclasses import InitVar, dataclass, field
from datetime import datetime
import math
from typing import Any, Literal, Optional

import pandas as pd

from quantark.asset.equity.engine.quad.engine_switch import QuadEngineChoice, validate_quad_engine_fields
from quantark.asset.equity.param import MCParams, PDEParams, QuadParams
from quantark.asset.equity.param.quad_v2_params import QuadV2Params
from quantark.backtest.transaction_costs import TransactionCostModel, ZeroCostModel
from quantark.util.enum.engine_enums import EngineType
from quantark.util.exceptions import ValidationError
from quantark.util.numerical import is_valid_number

from .carry_context import SUPPORTED_EXTRAPOLATIONS
from .dividend_source import EXTRAPOLATIONS, require_anchorable
from .market import FLAT_CARRY_CONVENTIONS, AutocallableMarketDataSet
from .strategy_state import AutocallableDeltaHedgeStrategy


# Canonical home: quantark.hedging.futures_ledger (re-exported here).
from quantark.hedging.futures_ledger import FuturesRollPolicy  # noqa: F401,E402


# VolModelCalibrationConfig lives in quantark.volcalibration.config: the
# vol-calibration engine must not depend on the backtest package config shape.
from quantark.volcalibration.config import VolModelCalibrationConfig  # noqa: E402

from quantark.priceenv.curve_quoting import CurveQuotingBasis  # noqa: E402
from quantark.util.calendar import BusinessDayConvention, Calendar  # noqa: E402


@dataclass(frozen=True)
class TradingClockConfig:
    """Price every replay day on a BUSINESS_DAYS trading clock (run 7, .ship/2026-11-26-replay-business-day-clock D1).

    Set as ``AutocallableEngineConfig.trading_clock``; ``None`` (the default) keeps the calendar-day replay.

    - ``calendar``: the quantark ``Calendar`` whose business days the clock counts (required). Every env of a run
      holds this very object (the env's clock checks compare calendar identity).
    - ``bus_days_in_year``: the annualisation denominator D (252 by default; 244 for SSE).
    - ``holiday_time_adjustment``: where a holiday of ``calendar`` sits on the clock (PRECEDING by default;
      UNADJUSTED is refused: on a business-day clock a holiday has no time of its own).
    - ``vol_quoting``: how the day's vol is quoted. ``CALENDAR_YEAR`` (default; the market convention of replay's
      vol column and the IV-surface artifacts) wraps it in ``CalendarQuotedVolSurface`` (exact total variance at every
      business date); ``TRADING_YEAR`` uses it as is, read at trading time.

    The cash curves (flat rate, implied / term dividend, basis) are always declared ``CALENDAR_YEAR``: replay's market
    data is calendar-quoted, and the environment wraps them on its own trading clock.
    """

    calendar: Calendar
    bus_days_in_year: int = 252
    holiday_time_adjustment: BusinessDayConvention = BusinessDayConvention.PRECEDING
    vol_quoting: CurveQuotingBasis = CurveQuotingBasis.CALENDAR_YEAR

    def __post_init__(self) -> None:
        if not isinstance(self.calendar, Calendar):
            raise ValidationError(
                f"TradingClockConfig.calendar must be a quantark Calendar, got {type(self.calendar).__name__}"
            )
        days = self.bus_days_in_year
        if isinstance(days, bool) or not isinstance(days, int) or days <= 0:
            raise ValidationError(
                f"TradingClockConfig.bus_days_in_year must be a positive integer, got {days!r}"
            )
        if not isinstance(self.holiday_time_adjustment, BusinessDayConvention):
            raise ValidationError(
                "TradingClockConfig.holiday_time_adjustment must be a BusinessDayConvention, "
                f"got {self.holiday_time_adjustment!r}"
            )
        if self.holiday_time_adjustment is BusinessDayConvention.UNADJUSTED:
            raise ValidationError(
                "TradingClockConfig.holiday_time_adjustment=UNADJUSTED is not a placement: on a business-day clock "
                "a holiday has no time of its own (use PRECEDING or FOLLOWING)"
            )
        if not isinstance(self.vol_quoting, CurveQuotingBasis):
            raise ValidationError(
                f"TradingClockConfig.vol_quoting must be a CurveQuotingBasis, got {self.vol_quoting!r}"
            )


def _refuse_trading_clock_with(engine_config, feature: str, why: str) -> None:
    """Refuse ``feature`` on a run whose engine config carries a trading clock (run 7 D7)."""
    if getattr(engine_config, "trading_clock", None) is not None:
        raise ValidationError(
            f"{feature} is not supported with engine_config.trading_clock (replay on a business-day clock): {why}"
        )


def validate_engine_config_trading_clock(engine_config) -> None:
    """The engine-config refusals of a replay business-day clock (run 7 D7; run 8 D5, R7).

    Run by ``AutocallableEngineConfig.__post_init__`` and again by ``ReplayBacktestEngine.__init__``: the engine
    config is a mutable dataclass, so ``vol_model`` / ``vol_source`` / ``trading_clock`` may change after it is built.
    """
    clock = getattr(engine_config, "trading_clock", None)
    if clock is None:
        return
    vol_model = getattr(engine_config, "vol_model", "bsm")
    if vol_model != "bsm":
        # TODO(run 7 D7): LV / Heston / SLV on the replay business-day clock -- the vol-model engines gate on
        # GridVolSurface and calibrate on ACT/365 artifact times; the trading-clock support is BSM-only.
        _refuse_trading_clock_with(
            engine_config, f"vol_model={vol_model!r}",
            "the vol-model engines are calibrated and priced on the calendar clock; use vol_model='bsm'",
        )
    trading_year = clock.vol_quoting is CurveQuotingBasis.TRADING_YEAR
    if trading_year and getattr(engine_config, "vol_source", "scalar") == "surface":
        # TODO(run 8 D5): a trading-year-quoted IV surface channel -- the surface artifacts are calendar-quoted ACT/365
        # and flat_atm_remaining samples them at the calendar tenor, so reading them per trading year mixes clocks.
        raise ValidationError(
            "engine_config.trading_clock.vol_quoting=TRADING_YEAR is not supported with vol_source='surface': the "
            "IV-surface artifacts are calendar-quoted (ACT/365) and sampled at the calendar tenor; use "
            "vol_quoting=CALENDAR_YEAR, or vol_source='scalar' for a trading-year vol column"
        )


_REMOVED_UNSET: Any = object()


@dataclass
class AutocallableEngineConfig:
    """
    Engine selection for pricing, surfaces, and event stats.

    ``vol_source`` selects the daily vol channel used by
    ``ProductReplay.build_env``:

    - ``"scalar"`` (default): historical behavior — one flat vol from the
      market ``volatility`` column.
    - ``"surface"``: reprice daily against the admitted IV-surface artifact
      (requires ``market_data.surface_history``); ``surface_vol_mode`` picks
      the vol object built from the artifact:

      - ``"flat_atm_remaining"``: ATM term structure sampled at the product's
        remaining maturity, wrapped in a flat surface (refreshed daily).
      - ``"term_structure"``: ATM pillar term structure (strike-independent).
      - ``"full_grid"``: full strike x maturity smile grid.

    ``vol_model`` selects the daily pricing model (Task 2.3):

    - ``"bsm"`` (default): the classic factory engine (``pricing_engine_type``).
    - ``"localvol"`` / ``"heston"`` / ``"heston_slv"``: the day's pricing
      engine is a per-day calibrated vol-model snowball engine
      (``create_vol_model_engine``), calibrated once per surface artifact
      (sha-keyed cache) and used for both the base price and the
      bumped-greek reprices of that day.  Requires ``vol_source="surface"``
      and forces ``surface_vol_mode="full_grid"``: the LV variants consume
      the full smile grid, and the Heston variants price from their own
      model dynamics (the env vol object is unused by those engines, so
      full_grid keeps the recorded provenance consistent).
      ``pricing_engine_type`` still drives the surface/event-stats engines.

    ``method`` belongs to ``pricing_engine_type`` (a ``MonteCarloMethod`` for
    MC, ...; PDE takes no method since 0.6.0) and is also what the surface and
    event-stats engines receive.  A vol-model MC route needs its OWN method
    (e.g. ``MonteCarloMethod.RANDOMIZED_QUASI``) which is generally NOT valid
    for ``pricing_engine_type``: a run that prices Heston on RQMC while
    keeping the deterministic PDE surface/event-stats engines cannot express
    both through one field.  ``vol_model_mc_method`` is that second slot; it
    falls back to ``method`` when unset, so existing configurations are
    unchanged.

    ``dividend_source`` selects the daily dividend/carry channel:

    - ``None`` (default): the historical behaviour — scalar vol mode prices
      off ONE flat yield implied from the active hedge contract (simple
      compounding, floored at zero); surface vol mode prices off the
      artifact's option-implied forward pillars.
    - ``"active_contract"``: the scalar-mode flat yield, explicitly.
    - ``"futures_curve"``: every listed contract on the day with at least
      ``futures_curve_min_tenor_days`` calendar days to expiry inverted
      through ``IndexFuturesCurve`` — continuous compounding, signed, linear
      in nodal q.  Beyond the last listed tenor ``futures_curve_extrapolation``
      picks ``"flat_q"`` (the endpoint zero yield is held) or
      ``"flat_q_log_linear"`` (the endpoint zero yield is held too, but
      between contracts the FORWARD q is flat instead of the zero q linear;
      the only convention that takes ``futures_curve_tail_anchor_days``) or
      ``"flat_forward_carry"`` (the last segment's forward carry continues,
      via a log-linear ``CarryCurve``) or ``"surface_forward_carry"`` (the chain is
      held in log-forward space and continued past its last contract with
      the admitted IV-surface artifact's option-implied FORWARD carry, level
      matched at the join, then flat forward carry; needs
      ``market_data.surface_history``) or ``"surface_long_slope_carry"`` (the
      same curve up to the artifact's last option pillar, then the average
      forward carry from the last-but-one contract to that pillar; at least
      two eligible contracts, or the day fails closed) or
      ``"surface_slope_only_carry"`` (that average carry straight from the last
      contract: options set the slope and are not points on the curve; two
      eligible contracts as well).  The minimum tenor (default one week,
      at least one day: a contract expiring today has no defined yield)
      drops delivery-week contracts, whose annualised basis is noise (a 1%
      basis two days out reads as a 180% yield); a day left with ONE eligible
      contract prices off that node as a flat continuous signed yield — the
      exact one-node limit of the extrapolation conventions — and a day
      with none fails closed.  The state row's ``pricing_q`` is the term
      yield at the product's remaining maturity (for a multi-product book:
      the FIRST product's; pricing itself samples each product's own).
      ``futures_curve_tail_anchor_days`` (calendar days from the valuation)
      pins one extra zero q beyond the last contract at the day's own last
      zero q.  Prices do not change; a futures bump of the last contract
      then fades to zero at the anchor instead of moving the whole tail, so
      the last bucket of a long trade is materially smaller (about 40% at
      one year with a 225-day last contract and a 5000-day anchor).  Each
      day anchors afresh; an anchor inside the listed chain fails that day.
    - ``"surface_forwards"``: the admitted IV-surface artifact's parity
      forward pillars as a ``DividendCurve``, usable with the
      scalar vol channel (requires ``market_data.surface_history``).

    The two term sources are incompatible with ``fixed_dividend_yield`` and
    with the flat-q surface grid (``calculate_surfaces``); both are rejected
    at config time rather than silently swapping the model.

    ``quad_engine`` (0.19.1) picks the autocallable QUAD family wherever a
    QUADRATURE engine is built (pricing, surfaces -- including the QUADRATURE
    surface engine of an MC run --, event stats, the dashboard snapshots and
    the simulation pricers): ``"v2"`` (default) builds QUAD V2 per product
    (``SnowballQuadEngineV2`` / ``PhoenixQuadEngineV2`` /
    ``KOResetSnowballQuadEngineV2`` / ``DCNQuadEngineV2``; V1 has no DCN
    engine) from ``quad_v2_params`` (default
    ``QuadV2Params()``); ``"v1"`` builds QUAD V1 from ``quad_params``.
    ``quad_params`` also configures European QUAD (``EuropeanQuadEngine``; V2
    has no European engine) under either switch. Building an autocallable
    QUAD engine with the other family's controls set raises
    ``ValidationError`` naming the switch. A ``ValidationError`` raised inside
    a QUAD V2 call stops the replay with a hint naming ``quad_engine='v1'``;
    the replay never retries on V1.
    """

    pricing_engine_type: EngineType = EngineType.PDE
    method: Optional[Any] = None
    vol_model_mc_method: Optional[Any] = None
    pde_params: Optional[PDEParams] = None
    mc_params: Optional[MCParams] = None
    quad_params: Optional[QuadParams] = None
    surface_engine_type: Optional[EngineType] = None
    event_stats_engine_type: Optional[EngineType] = None
    vol_source: Literal["scalar", "surface"] = "scalar"
    surface_vol_mode: Literal[
        "flat_atm_remaining", "term_structure", "full_grid"
    ] = "flat_atm_remaining"
    vol_model: Literal["bsm", "localvol", "heston", "heston_slv"] = "bsm"
    vol_model_solver: Literal["pde", "mc"] = "pde"
    vol_model_calibration: Optional[VolModelCalibrationConfig] = None
    vol_model_engine_options: dict[str, Any] = field(default_factory=dict)
    # Removed in 0.19.1: passing it raises (see ``__post_init__``). The sentinel default tells "not passed" from any value.
    event_stats_fallback: InitVar[Any] = _REMOVED_UNSET
    dividend_source: Optional[
        Literal["active_contract", "futures_curve", "surface_forwards"]
    ] = None
    futures_curve_extrapolation: Literal[
        "flat_q", "flat_forward_carry", "surface_forward_carry", "surface_long_slope_carry",
        "surface_slope_only_carry", "flat_q_log_linear"
    ] = "flat_q"
    futures_curve_min_tenor_days: int = 7
    # Run 7 (replay on a business-day clock, D1): None keeps today's calendar-day envs, byte-identical.
    trading_clock: Optional[TradingClockConfig] = None
    # 0.19.1 (#4 option B): the autocallable QUAD family; appended so positional construction is unchanged.
    quad_engine: QuadEngineChoice = "v2"
    quad_v2_params: Optional[QuadV2Params] = None
    # Tail anchor of ``flat_q_log_linear`` in calendar days; None leaves the last zero q free to move with the quotes.
    futures_curve_tail_anchor_days: Optional[float] = None
    # How the flat carry channel inverts its contract: "simple" (floored at zero, the historical form) or "continuous".
    flat_carry_convention: Literal["simple", "continuous"] = "simple"

    def uses_term_dividend_source(self) -> bool:
        """True when the day's dividend object is a term structure chosen by
        ``dividend_source`` (as opposed to the legacy scalar channel)."""
        return self.dividend_source in ("futures_curve", "surface_forwards")

    def __post_init__(self, event_stats_fallback: Any = _REMOVED_UNSET) -> None:
        if event_stats_fallback is not _REMOVED_UNSET:
            raise ValidationError(
                "AutocallableEngineConfig(event_stats_fallback=...) was removed in 0.19.1: event statistics an "
                "engine cannot produce are now reported as unsupported (event_stats_engine='unsupported', NaN "
                "probabilities, one warning per product, listed in get_summary()['event_stats_unsupported']) "
                "and the replay continues; there is no MC fallback"
            )
        supported = {
            EngineType.ANALYTICAL,
            EngineType.PDE,
            EngineType.MONTE_CARLO,
            EngineType.QUADRATURE,
        }
        if self.pricing_engine_type not in supported:
            raise ValidationError(
                "pricing_engine_type must be ANALYTICAL, PDE, MONTE_CARLO, or QUADRATURE"
            )
        if self.surface_engine_type is not None and self.surface_engine_type not in supported:
            raise ValidationError(
                "surface_engine_type must be ANALYTICAL, PDE, MONTE_CARLO, or QUADRATURE"
            )
        if (
            self.event_stats_engine_type is not None
            and self.event_stats_engine_type not in supported
        ):
            raise ValidationError(
                "event_stats_engine_type must be PDE, MONTE_CARLO, or QUADRATURE"
            )
        validate_quad_engine_fields(
            self.quad_engine, self.quad_params, self.quad_v2_params, owner="AutocallableEngineConfig"
        )
        if self.vol_source not in ("scalar", "surface"):
            raise ValidationError("vol_source must be 'scalar' or 'surface'")
        if self.surface_vol_mode not in (
            "flat_atm_remaining",
            "term_structure",
            "full_grid",
        ):
            raise ValidationError(
                "surface_vol_mode must be 'flat_atm_remaining', "
                "'term_structure', or 'full_grid'"
            )
        if self.vol_model not in ("bsm", "localvol", "heston", "heston_slv"):
            raise ValidationError(
                "vol_model must be 'bsm', 'localvol', 'heston', or 'heston_slv'"
            )
        if self.vol_model_solver not in ("pde", "mc"):
            raise ValidationError("vol_model_solver must be 'pde' or 'mc'")
        if self.trading_clock is not None and not isinstance(self.trading_clock, TradingClockConfig):
            raise ValidationError(
                f"trading_clock must be a TradingClockConfig or None, got {type(self.trading_clock).__name__}"
            )
        validate_engine_config_trading_clock(self)
        if self.dividend_source not in (
            None,
            "active_contract",
            "futures_curve",
            "surface_forwards",
        ):
            raise ValidationError(
                "dividend_source must be None, 'active_contract', "
                "'futures_curve', or 'surface_forwards'"
            )
        if self.flat_carry_convention not in FLAT_CARRY_CONVENTIONS:
            raise ValidationError(
                f"flat_carry_convention must be one of {FLAT_CARRY_CONVENTIONS}, got {self.flat_carry_convention!r}"
            )
        if self.flat_carry_convention != "simple" and (
            self.uses_term_dividend_source() or self.vol_source == "surface"
        ):
            raise ValidationError(
                "flat_carry_convention applies to the flat carry channel; a term dividend_source or "
                "vol_source='surface' builds its own carry curve and would ignore it"
            )
        if self.futures_curve_extrapolation not in EXTRAPOLATIONS:
            raise ValidationError(f"futures_curve_extrapolation must be one of {EXTRAPOLATIONS}")
        if self.futures_curve_tail_anchor_days is not None:
            require_anchorable(self.futures_curve_extrapolation)
            try:
                anchor_days = float(self.futures_curve_tail_anchor_days)
            except (TypeError, ValueError):
                anchor_days = math.nan
            if not (is_valid_number(anchor_days) and anchor_days > 0.0):
                raise ValidationError("futures_curve_tail_anchor_days must be finite and positive, got "
                                      f"{self.futures_curve_tail_anchor_days!r}")
            self.futures_curve_tail_anchor_days = anchor_days
        if int(self.futures_curve_min_tenor_days) < 1:
            # a contract expiring today has T = 0 and no defined yield
            raise ValidationError("futures_curve_min_tenor_days must be at least 1")
        if self.vol_model_calibration is None:
            self.vol_model_calibration = VolModelCalibrationConfig()
        elif not isinstance(self.vol_model_calibration, VolModelCalibrationConfig):
            raise ValidationError(
                "vol_model_calibration must be a VolModelCalibrationConfig"
            )
        if self.vol_model != "bsm":
            if self.vol_source != "surface":
                raise ValidationError(
                    "vol_model != 'bsm' requires vol_source='surface' "
                    "(per-day calibration is keyed by surface artifact sha)"
                )
            # Vol-model engines consume either the full smile grid (LV) or
            # their own model dynamics (Heston/SLV); forcing full_grid keeps
            # the env vol object consistent for the daily record.
            self.surface_vol_mode = "full_grid"

    def resolve_vol_model_mc_method(self) -> Optional[Any]:
        """MC method for the vol-model engines (falls back to ``method``)."""
        if self.vol_model_mc_method is not None:
            return self.vol_model_mc_method
        return self.method

    def resolve_surface_engine_type(self) -> EngineType:
        if self.surface_engine_type is not None:
            return self.surface_engine_type
        if self.pricing_engine_type == EngineType.MONTE_CARLO:
            return EngineType.QUADRATURE
        return self.pricing_engine_type

    def resolve_event_stats_engine_type(self) -> EngineType:
        if self.event_stats_engine_type is not None:
            return self.event_stats_engine_type
        return self.pricing_engine_type


def _validate_term_dividend_source(
    engine_config: AutocallableEngineConfig,
    *,
    fixed_dividend_yield: Optional[float],
    calculate_surfaces: bool,
    dividend_roll_policy: Optional[FuturesRollPolicy] = None,
    hedge_kind: str = "futures",
) -> None:
    """Reject run options that would silently flatten a term dividend source.

    ``fixed_dividend_yield`` is a scalar override of the active-contract
    yield, and the spot x q surface grid reprices on flat ``q`` nodes around a
    scalar centre; under ``futures_curve`` / ``surface_forwards`` either one
    would swap the pricing model behind the recorded provenance.
    """
    if engine_config.flat_carry_convention != "simple" and (
        fixed_dividend_yield is not None or hedge_kind != "futures" or calculate_surfaces
    ):
        raise ValidationError(
            "flat_carry_convention='continuous' gives a signed yield read from the hedge contract; "
            "fixed_dividend_yield and a spot hedge replace that yield, and calculate_surfaces floors its q grid at zero "
            "(set calculate_surfaces=False)"
        )
    if not engine_config.uses_term_dividend_source():
        return
    source = engine_config.dividend_source
    if fixed_dividend_yield is not None:
        raise ValidationError(
            f"fixed_dividend_yield cannot be combined with dividend_source="
            f"{source!r}; the term structure IS the dividend input"
        )
    if calculate_surfaces:
        raise ValidationError(
            f"calculate_surfaces is not supported with dividend_source={source!r}: "
            "the spot x q surface grid prices on flat q nodes"
        )
    if dividend_roll_policy is not None:
        raise ValidationError(
            f"dividend_roll_policy cannot be combined with dividend_source="
            f"{source!r}: a term source reads the WHOLE chain, so naming one "
            "contract for the carry would be silently ignored"
        )


CARRY_AUDIT_MODES = ("none", "sampled", "daily")

#: BumpConfig.spot_bump's own default: the relative spot bump the pricing
#: engines use when a run names none.
DEFAULT_SPOT_BUMP_REL = 0.01


@dataclass(frozen=True)
class CarryRecordingPlan:
    """What a run actually decided to record, after resolution.

    Recording is on when it was asked for, OR a bucket strategy is in use, OR
    an audit mode was requested.  A non-``none`` audit with the flag left off
    turns recording ON here rather than disappearing, so an artifact never
    claims an audit it could not have produced.
    """

    record: bool
    audit_mode: str
    audit_dates: tuple
    settings: Optional[Any]
    reference_notional: Optional[float]

    def audits_on(self, date) -> bool:
        if self.audit_mode == "none":
            return False
        if self.audit_mode == "daily":
            return True
        return date in self.audit_dates

    def as_metadata(self) -> dict:
        return {
            "record_carry_exposure": self.record,
            "carry_audit_mode": self.audit_mode,
            "carry_audit_dates": [str(d) for d in self.audit_dates],
            "reference_notional": self.reference_notional,
        }


def _normalise_audit_dates(dates) -> tuple:
    stamps = tuple(dates or ())
    for stamp in stamps:
        if not hasattr(stamp, "year"):
            raise ValidationError(
                f"carry_audit_dates must hold date-like values, got {stamp!r}"
            )
    return tuple(sorted(set(stamps)))


def _gross_contractual_notional(entries) -> Optional[float]:
    """``sum |Q_p| * initial_price_p * contract_multiplier_p`` for the book.

    ``None`` when a product does not document both an initial price and a
    contract multiplier: an undocumented notional must be supplied explicitly
    rather than guessed from a signed PV, the current spot or the remaining
    alive notional.
    """
    from quantark.hedging.futures_risk import gross_contractual_notional

    rows = []
    for quantity, product in entries:
        initial_price = getattr(product, "initial_price", None)
        multiplier = getattr(product, "contract_multiplier", None)
        if initial_price is None or multiplier is None:
            return None
        rows.append((float(quantity), float(initial_price), float(multiplier)))
    if not rows:
        return None
    return gross_contractual_notional(rows)


def _validate_carry_hedge(
    strategy,
    *,
    hedge_kind: str,
    engine_config: AutocallableEngineConfig,
    dividend_roll_policy,
    pnl_explain,
    record_carry_exposure: bool,
    carry_audit_mode: str,
    carry_audit_dates,
    carry_risk_settings,
    products,
    delta_bump_size=None,
) -> CarryRecordingPlan:
    """Accept a bucket hedge only where its risk coordinates actually exist.

    Every coordinate a bucket policy sizes against must be an ACTUAL tradable
    futures contract with a quote, an expiry and a multiplier.  A flat carry
    channel has no nodes at all, and an option-implied forward is a different
    instrument from the future the hedge trades, so neither can inherit these
    formulas without a separate quote Jacobian and basis reporting.
    """
    from quantark.hedging.futures_risk import CarryRiskSettings
    from quantark.hedging.strategy.futures_bucket_strategy import (
        FuturesBucketHedgeStrategy,
    )

    if carry_audit_mode not in CARRY_AUDIT_MODES:
        raise ValidationError(
            f"carry_audit_mode must be one of {CARRY_AUDIT_MODES}, "
            f"got {carry_audit_mode!r}"
        )
    audit_dates = _normalise_audit_dates(carry_audit_dates)
    if carry_risk_settings is not None and not isinstance(
        carry_risk_settings, CarryRiskSettings
    ):
        raise ValidationError(
            "carry_risk_settings must be a CarryRiskSettings instance"
        )

    is_bucket = isinstance(strategy, FuturesBucketHedgeStrategy)
    if is_bucket:
        if hedge_kind != "futures":
            raise ValidationError("bucket hedge requires futures instruments")
        if engine_config.dividend_source != "futures_curve":
            raise ValidationError(
                "bucket hedge requires actual futures_curve quotes"
            )
        if engine_config.futures_curve_extrapolation not in SUPPORTED_EXTRAPOLATIONS:
            raise ValidationError(
                "bucket hedge does not support external tail coordinates"
            )
        if dividend_roll_policy is not None or pnl_explain is not None:
            raise ValidationError(
                "bucket hedge is incompatible with dividend rolls and "
                "single-leg explain"
            )

    record = bool(record_carry_exposure) or is_bucket or carry_audit_mode != "none"
    if not record:
        # Nothing new is enabled: do not impose a notional requirement on a
        # legacy caller that never asked for a risk report.
        return CarryRecordingPlan(
            record=False,
            audit_mode="none",
            audit_dates=(),
            settings=None,
            reference_notional=None,
        )

    seen = [pid for pid in (getattr(p, "position_id", None) for p in products)]
    if len(set(seen)) != len(seen):
        raise ValidationError(
            f"an audited risk book needs unique position ids, got {seen}"
        )
    for entry in products:
        quantity = float(getattr(entry, "quantity", 0.0))
        if not math.isfinite(quantity):
            raise ValidationError(
                "an audited risk book needs finite signed quantities"
            )

    settings = carry_risk_settings or CarryRiskSettings()
    notional = settings.reference_notional
    if notional is None:
        notional = _gross_contractual_notional(
            [(getattr(p, "quantity", 0.0), getattr(p, "product", None)) for p in products]
        )
    if notional is None:
        raise ValidationError(
            "carry recording needs a reference notional: this book holds a "
            "product without a documented initial price and contract "
            "multiplier, so set carry_risk_settings.reference_notional"
        )
    # The audit's spot bump follows the run's EFFECTIVE pricing bump, so the
    # direct D_F is measured the same way the day's delta is, and the
    # resolved value is recorded rather than the request to infer one.
    spot_bump = settings.audit_spot_bump_rel
    if spot_bump is None:
        spot_bump = (
            float(delta_bump_size)
            if delta_bump_size is not None
            else DEFAULT_SPOT_BUMP_REL
        )
    settings = settings.resolved(
        reference_notional=notional, audit_spot_bump_rel=spot_bump
    )
    return CarryRecordingPlan(
        record=True,
        audit_mode=carry_audit_mode,
        audit_dates=audit_dates,
        settings=settings,
        reference_notional=float(notional),
    )


@dataclass
class SurfaceGridConfig:
    """Compact surface grid configuration."""

    spot_nodes: int = 5
    spot_width: float = 0.05
    q_nodes: int = 3
    q_width: float = 0.01

    def __post_init__(self) -> None:
        if self.spot_nodes < 3:
            raise ValidationError("spot_nodes must be at least 3")
        if self.q_nodes < 1:
            raise ValidationError("q_nodes must be positive")
        if self.spot_width <= 0:
            raise ValidationError("spot_width must be positive")
        if self.q_width < 0:
            raise ValidationError("q_width must be non-negative")


@dataclass
class AutocallableBacktestConfig:
    """
    Full configuration for an OTC autocallable historical hedge replay.
    """

    product: Any
    market_data: AutocallableMarketDataSet
    engine_config: AutocallableEngineConfig = field(
        default_factory=AutocallableEngineConfig
    )
    strategy: Optional[Any] = None
    roll_policy: FuturesRollPolicy = field(default_factory=FuturesRollPolicy)
    transaction_cost_model: TransactionCostModel = field(default_factory=ZeroCostModel)
    product_quantity: float = -1.0
    underlying: str = "equity_index"
    start_date: Optional[datetime] = None
    end_date: Optional[datetime] = None
    initial_product_price: Optional[float] = None
    fixed_dividend_yield: Optional[float] = None
    delta_bump_size: Optional[float] = None
    gamma_bump_size: Optional[float] = None
    surface_config: SurfaceGridConfig = field(default_factory=SurfaceGridConfig)
    calculate_surfaces: bool = True
    calculate_event_probabilities: bool = True
    terminate_on_lifecycle_end: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)
    # Appended AFTER metadata so existing positional construction keeps its slots.
    pnl_explain: Optional[Any] = None   # PnLExplainConfig; None = no explain, no behaviour change
    # Which contract the FLAT carry channel is inverted from.  None (default)
    # = the contract the hedge holds, which is the historical behaviour: the
    # engine hands one selected row to both the hedge trade and build_env.
    # Set it to price the carry off a contract the hedge does not trade, e.g.
    # read from the longest listed contract while the delta sits in the front
    # month.  A term dividend_source reads the WHOLE chain and would ignore
    # it, so that combination is rejected rather than silently dropped.
    dividend_roll_policy: Optional[FuturesRollPolicy] = None
    # Carry risk recording, appended after dividend_roll_policy so existing
    # positional construction keeps its slots.  All default to off: a legacy
    # run prices nothing extra and resolves no notional.
    record_carry_exposure: bool = False
    carry_audit_mode: str = "none"
    carry_audit_dates: tuple = ()
    carry_risk_settings: Optional[Any] = None  # CarryRiskSettings

    def __post_init__(self) -> None:
        if self.product is None:
            raise ValidationError("product is required")
        if self.market_data is None:
            raise ValidationError("market_data is required")
        if self.product_quantity == 0:
            raise ValidationError("product_quantity must be non-zero")
        if self.fixed_dividend_yield is not None and not math.isfinite(
            float(self.fixed_dividend_yield)
        ):
            raise ValidationError("fixed_dividend_yield must be finite")
        if self.pnl_explain is not None:
            # TODO(run 7 D7): PnL explain on the business-day clock -- the recorder ages and decomposes on ACT/365
            # day times (unverified on a trading clock).
            _refuse_trading_clock_with(
                self.engine_config, "pnl_explain", "the explain recorder measures day times on ACT/365"
            )
        _validate_term_dividend_source(
            self.engine_config,
            fixed_dividend_yield=self.fixed_dividend_yield,
            calculate_surfaces=self.calculate_surfaces,
            dividend_roll_policy=self.dividend_roll_policy,
        )
        self.carry_recording = _validate_carry_hedge(
            self.strategy,
            hedge_kind="futures",
            engine_config=self.engine_config,
            dividend_roll_policy=self.dividend_roll_policy,
            pnl_explain=self.pnl_explain,
            record_carry_exposure=self.record_carry_exposure,
            carry_audit_mode=self.carry_audit_mode,
            carry_audit_dates=self.carry_audit_dates,
            carry_risk_settings=self.carry_risk_settings,
            delta_bump_size=self.delta_bump_size,
            products=[
                ReplayProduct(
                    product=self.product,
                    quantity=self.product_quantity,
                    position_id=0,
                    has_lifecycle=True,
                    initial_price=self.initial_product_price,
                )
            ],
        )
        self.carry_audit_dates = self.carry_recording.audit_dates
        for field_name in ("delta_bump_size", "gamma_bump_size"):
            bump = getattr(self, field_name)
            if bump is None:
                continue
            bump_value = float(bump)
            if not math.isfinite(bump_value) or bump_value <= 0.0:
                raise ValidationError(f"{field_name} must be a positive finite value")


@dataclass
class ReplayProduct:
    """One replayed trade.

    ``cash_legs`` (times in years from the contract's clock origin: its ``initial_date`` when set, else the run
    start) and ``entry_trade_value`` (the signed trade total at entry, legs included) are read only in trade mode
    (``ReplayBacktestConfig.trade_value``; spec 2026-10-23 portfolio-trade-value D9). Appended after
    ``initial_price`` so positional construction keeps its slots.

    ``entry_date`` issues the trade during the run (a rolling book): before that market day it is not priced, not
    hedged and has no events, cash or value; on it the trade enters at ``initial_price`` (its model price when None),
    and a contract without its own dates starts its clock there. None (default) enters on the run's first day.
    """

    product: Any
    quantity: float
    position_id: int
    has_lifecycle: bool
    initial_price: Optional[float] = None
    cash_legs: list = field(default_factory=list)
    entry_trade_value: Optional[float] = None
    entry_date: Optional[datetime] = None

    def __post_init__(self):
        if self.product is None:
            raise ValidationError("ReplayProduct.product is required")
        if self.quantity == 0:
            raise ValidationError("ReplayProduct.quantity must be non-zero")
        if self.entry_date is not None:
            try:
                entry = pd.Timestamp(self.entry_date)
            except (TypeError, ValueError) as exc:
                raise ValidationError(f"ReplayProduct.entry_date is not a date: {self.entry_date!r}") from exc
            if pd.isna(entry):
                raise ValidationError(f"ReplayProduct.entry_date is not a date: {self.entry_date!r}")
            self.entry_date = entry.normalize()
        if self.entry_trade_value is not None and not is_valid_number(self.entry_trade_value):
            raise ValidationError(
                f"ReplayProduct.entry_trade_value must be a finite number, got {self.entry_trade_value!r}"
            )


@dataclass
class HedgeSpec:
    kind: str = "futures"
    multiplier: float = 1.0
    roll_policy: Optional[FuturesRollPolicy] = None

    def __post_init__(self):
        if self.kind not in ("futures", "spot"):
            raise ValidationError(f"HedgeSpec.kind must be futures|spot, got {self.kind}")
        if self.kind == "futures" and self.roll_policy is None:
            self.roll_policy = FuturesRollPolicy()


@dataclass
class ReplayBacktestConfig:
    products: list[ReplayProduct]
    market_data: AutocallableMarketDataSet
    hedge: HedgeSpec = field(default_factory=HedgeSpec)
    engine_config: AutocallableEngineConfig = field(default_factory=AutocallableEngineConfig)
    strategy: Any = None
    transaction_cost_model: TransactionCostModel = field(default_factory=ZeroCostModel)
    underlying: str = "equity_index"
    start_date: Optional[datetime] = None
    end_date: Optional[datetime] = None
    fixed_dividend_yield: Optional[float] = None
    delta_bump_size: Optional[float] = None
    gamma_bump_size: Optional[float] = None
    surface_config: SurfaceGridConfig = field(default_factory=SurfaceGridConfig)
    calculate_surfaces: bool = False
    calculate_event_probabilities: bool = True
    terminate_on_lifecycle_end: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)
    # Appended AFTER metadata so existing positional construction keeps its slots.
    pnl_explain: Optional[Any] = None   # PnLExplainConfig; None = no explain, no behaviour change
    # Which contract the FLAT carry channel is inverted from.  None (default)
    # = the contract the hedge holds, which is the historical behaviour: the
    # engine hands one selected row to both the hedge trade and build_env.
    # Set it to price the carry off a contract the hedge does not trade, e.g.
    # read from the longest listed contract while the delta sits in the front
    # month.  A term dividend_source reads the WHOLE chain and would ignore
    # it, so that combination is rejected rather than silently dropped.
    dividend_roll_policy: Optional[FuturesRollPolicy] = None
    # Carry risk recording, appended after dividend_roll_policy so existing
    # positional construction keeps its slots.  All default to off: a legacy
    # run prices nothing extra and resolves no notional.
    record_carry_exposure: bool = False
    carry_audit_mode: str = "none"
    carry_audit_dates: tuple = ()
    carry_risk_settings: Optional[Any] = None  # CarryRiskSettings
    # Trade mode (spec 2026-10-23 portfolio-trade-value D9), appended last so positional construction keeps its
    # slots: a product carrying cash legs is marked at its trade value and its leg cash is booked by a
    # LegCashBook. Off (default), or a product without legs: the product-only replay, unchanged.
    trade_value: bool = False

    def __post_init__(self):
        if not self.products:
            raise ValidationError("ReplayBacktestConfig.products must be non-empty")
        if self.market_data is None:
            raise ValidationError("market_data is required")
        if self.strategy is None:
            self.strategy = AutocallableDeltaHedgeStrategy()
        if self.pnl_explain is not None:
            # TODO(run 7 D7): PnL explain on the business-day clock -- the recorder ages and decomposes on ACT/365
            # day times (unverified on a trading clock).
            _refuse_trading_clock_with(
                self.engine_config, "pnl_explain", "the explain recorder measures day times on ACT/365"
            )
        if self.trade_value:
            # TODO(run 7 D7): trade value on the business-day clock -- the leg books time their cash legs in
            # ACT/365 years from the contract origin (unverified on a trading clock).
            _refuse_trading_clock_with(
                self.engine_config, "trade_value=True", "the cash-leg books time their legs on ACT/365"
            )
        _validate_term_dividend_source(
            self.engine_config,
            fixed_dividend_yield=self.fixed_dividend_yield,
            calculate_surfaces=self.calculate_surfaces,
            dividend_roll_policy=self.dividend_roll_policy,
            hedge_kind=self.hedge.kind,
        )
        if self.hedge.kind != "futures" and getattr(self.strategy, "rounding", "nearest") != "nearest":
            raise ValidationError("rounding='down' and delta_limit size whole futures hands; the hedge must be futures")
        self._validate_entry_dates()
        self.carry_recording = _validate_carry_hedge(
            self.strategy,
            hedge_kind=self.hedge.kind,
            engine_config=self.engine_config,
            dividend_roll_policy=self.dividend_roll_policy,
            pnl_explain=self.pnl_explain,
            record_carry_exposure=self.record_carry_exposure,
            carry_audit_mode=self.carry_audit_mode,
            carry_audit_dates=self.carry_audit_dates,
            carry_risk_settings=self.carry_risk_settings,
            delta_bump_size=self.delta_bump_size,
            products=self.products,
        )
        self.carry_audit_dates = self.carry_recording.audit_dates
        _validate_rebased_providers(self)
        if self.engine_config.vol_model != "bsm":
            # create_vol_model_engine builds Snowball engines only; pricing a
            # Phoenix/European with one would be silently wrong (fail-closed).
            from quantark.asset.equity.product.option.snowball_option import (
                SnowballOption,
            )

            from quantark.asset.equity.product.option.ko_reset_snowball_option import (
                KnockOutResetSnowballOption,
            )

            from quantark.asset.equity.product.option.dcn_option import DCNOption

            for bp in self.products:
                if isinstance(bp.product, DCNOption):
                    # the DCN's local-vol / Heston MC and PDE engines (create_vol_model_engine, A6); no SLV route
                    if self.engine_config.vol_model == "heston_slv":
                        raise ValidationError(
                            f"position_id={bp.position_id}: no DCN engine for vol_model='heston_slv'"
                        )
                    continue
                if not isinstance(bp.product, SnowballOption):
                    raise ValidationError(
                        "vol_model != 'bsm' supports SnowballOption products "
                        f"only; position_id={bp.position_id} holds "
                        f"{type(bp.product).__name__}. Wire the corresponding "
                        "vol-model engines before booking other product types."
                    )
                if (
                    isinstance(bp.product, KnockOutResetSnowballOption)
                    and self.engine_config.vol_model_solver != "mc"
                ):
                    # Measured 2026-10-08: the LV / Heston / SLV PDE snowball solvers price a knocked-in
                    # KO-reset on schedule 1 (21-26% off the knocked-in snowball on schedule 2); the
                    # vol-model MC engines take its KO-reset route and match it exactly.
                    raise ValidationError(
                        f"position_id={bp.position_id}: a KO-reset snowball under vol_model="
                        f"{self.engine_config.vol_model!r} needs vol_model_solver='mc'; the vol-model PDE "
                        "solvers ignore its second schedule"
                    )

    def _validate_entry_dates(self) -> None:
        """Refuse an ``entry_date`` the run cannot honour."""
        dated = [bp for bp in self.products if bp.entry_date is not None]
        if not dated:
            return
        # TODO(rolling book): the PnL explain recorder and the cash-leg books open on the run's first day.
        if self.pnl_explain is not None or self.trade_value:
            raise ValidationError("ReplayProduct.entry_date is not supported with pnl_explain or trade_value")
        ec = self.engine_config
        if ec.vol_source == "surface" and ec.surface_vol_mode == "flat_atm_remaining":
            raise ValidationError(
                "ReplayProduct.entry_date is not supported with surface_vol_mode='flat_atm_remaining': the day's one "
                "vol is read at the first product's remaining maturity; use 'term_structure' or 'full_grid'"
            )
        dates = self.market_data.dates
        if self.start_date is not None:
            dates = dates[dates >= pd.Timestamp(self.start_date).normalize()]
        if self.end_date is not None:
            dates = dates[dates <= pd.Timestamp(self.end_date).normalize()]
        for bp in dated:
            if bp.entry_date not in dates:
                raise ValidationError(
                    f"position_id={bp.position_id}: entry_date {bp.entry_date.date()} is not a market day of the run"
                )


def _validate_rebased_providers(config: "ReplayBacktestConfig") -> None:
    """An un-knocked REBASED KO-reset prices on Monte Carlo only, on every engine the replay builds for it
    (spec 2026-10-08 section 6a), refused here rather than on its first un-knocked day."""
    from quantark.asset.equity.lifecycle.providers import require_rebased_provider

    ec = config.engine_config
    pricing = (
        EngineType.MONTE_CARLO if ec.vol_model != "bsm" and ec.vol_model_solver == "mc" else ec.pricing_engine_type
    )
    engines = {"pricing": pricing}
    if config.calculate_surfaces:
        engines["surface"] = ec.resolve_surface_engine_type()
    if config.calculate_event_probabilities:
        engines["event_stats"] = ec.resolve_event_stats_engine_type()
    for bp in config.products:
        require_rebased_provider(bp.product, engines=engines, consumer="ReplayBacktestConfig",
                                 position=bp.position_id)


# Compatible aliases (canonical names above).
BookProduct = ReplayProduct
BookAutocallableBacktestConfig = ReplayBacktestConfig
