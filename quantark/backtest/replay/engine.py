"""Per-underlying multi-product net-delta hedging backtest (autocallable lifecycle aware)."""
from __future__ import annotations
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any, Optional
import copy
import math
import time

import pandas as pd

from quantark.util.exceptions import ValidationError
from quantark.util.fixings import freeze_missing_fixings
from .config import (
    AutocallableEngineConfig,
    HedgeSpec,
    ReplayBacktestConfig,
    ReplayProduct,
    SurfaceGridConfig,
    validate_engine_config_trading_clock,
)
from .dropped_quotes import QUOTE_DROPPED, HandRule, KeptLeg, counted_holdings, net_of_kept_legs
from .market import AutocallableMarketDataSet
from quantark.asset.equity.product.option.ko_reset_snowball_option import KnockOutResetSnowballOption

from .strategy_state import AutocallableDeltaHedgeStrategy, AutocallableLifecycleState, FuturesHedgePosition
from quantark.hedging.futures_ledger import FuturesHedgeBook
from quantark.hedging.strategy.futures_bucket_strategy import (
    FuturesBucketHedgeStrategy,
)
from quantark.hedging.strategy.futures_delta_strategy import (
    ProportionalFuturesDeltaHedgeStrategy,
)
from quantark.backtest.transaction_costs import TransactionCostModel, ZeroCostModel
from .engine_factory import (
    create_event_stats_engine,
    create_pricing_engine,
    create_surface_engine,
    create_vol_model_engine,
)
from quantark.volcalibration.calibrate import VolModelCalibrator
from quantark.asset.equity.engine.quad.engine_switch import quad_v2_refusal_hint
from .product_replay import ProductReplay, _env_with, trading_clock_horizon
from quantark.priceenv.clock_validation import apply_declared_quoting
from .results import BookBacktestResults


def _book_price_callback(alive_specs, env):
    """``price_at(spot, dividend)`` for the whole SIGNED product book.

    Each product is priced by its own resolved engine and weighted by its own
    quantity, exactly once, so the audit's scenario value is the same book
    the risk was aggregated from.
    """
    # The day's contract carries every fixing the run has recorded (product_for_date); this freeze finds nothing
    # strictly past, and a fixing dated today stays live under the carry bumps (D1).
    alive_specs = [
        (quantity, replay, engine, freeze_missing_fixings(product, env, warn=False), delta, price, position)
        for quantity, replay, engine, product, delta, price, position in alive_specs
    ]

    def price_at(spot: float, dividend) -> float:
        total = 0.0
        for quantity, replay, engine, product, _delta, _price, position in alive_specs:
            scenario = _env_with(env, spot=float(spot), div_yield=dividend, underlying=replay.underlying)
            if position is not None:
                # a trade with cash legs is its trade value (product x quantity + legs; spec 2026-10-23 D9)
                trade = copy.copy(position)
                trade.product, trade.engine = product, engine
                with quad_v2_refusal_hint(engine):
                    total += float(trade.get_trade_value(scenario))
            else:
                with quad_v2_refusal_hint(engine):
                    total += quantity * float(engine.price(product, scenario))
        return total

    return price_at


@dataclass(frozen=True)
class _PlannedTrade:
    """One validated leg trade, priced and costed BEFORE the ledger moves."""

    date: Any
    contract: str
    quantity_delta: float
    price: float
    multiplier: float
    notional: float
    cost: float
    trade_type: str
    reason: str

    def to_row(self) -> dict:
        return {
            "date": self.date,
            "trade_type": self.trade_type,
            "instrument_type": "futures",
            "contract": self.contract,
            "quantity": self.quantity_delta,
            "price": self.price,
            "multiplier": self.multiplier,
            "notional": self.notional,
            "transaction_cost": self.cost,
            "reason": self.reason,
        }


class ReplayBacktestEngine:
    """
    Per-underlying multi-product net-delta hedging backtest engine.

    Mirrors :class:`AutocallableBacktestEngine` but loops over a *book* of
    products that share a single underlying (hence a single per-day
    ``PricingEnvironment``, which is product-independent) and a single futures
    (or spot) hedge.  Per-product work (lifecycle, pricing, greeks, event
    probabilities) runs once per product per day; hedging and daily recording
    run once per day on the aggregated net position.

    A book of a single product is byte-identical to the equivalent single
    :class:`AutocallableBacktestEngine` run.
    """

    def __init__(self, config: ReplayBacktestConfig):
        # run 8 D5 / R7: the engine config is mutable -- re-check the business-day clock refusals it ran when built
        validate_engine_config_trading_clock(config.engine_config)
        self.config = config
        self.strategy = config.strategy
        self.hedge = config.hedge
        # One book holds every leg.  Single-contract strategies keep at most
        # one open leg in it, so their arithmetic and goldens are unchanged.
        self.hedge_book = FuturesHedgeBook()
        self._is_bucket = isinstance(config.strategy, FuturesBucketHedgeStrategy)
        self._carry_recording = getattr(config, "carry_recording", None)
        self._hedge_infeasibility: Optional[dict[str, Any]] = None
        # today's quotes left out of the futures curve, ``contract -> (record, multiplier)``, and every day's rows
        self._dropped_today: dict[str, tuple] = {}
        self._dropped_quotes: list[dict[str, Any]] = []
        self._carry_recorder = None
        if self._carry_recording is not None and self._carry_recording.record:
            from .carry_recorder import CarryExposureRecorder
            from .carry_stress import shape_scenario, tail_scenario

            settings = self._carry_recording.settings
            scenarios = tuple(
                tail_scenario(shift) for shift in settings.tail_shifts
            )
            self._carry_recorder = CarryExposureRecorder(
                settings=settings,
                record=True,
                audit_mode=self._carry_recording.audit_mode,
                audit_dates=self._carry_recording.audit_dates,
                scenarios=scenarios,
                stress_dates=settings.stress_dates,
            )
            self._shape_shifts = tuple(settings.shape_shifts)

        self._states: list[dict[str, Any]] = []
        self._greeks: list[dict[str, Any]] = []
        self._rebalances: list[dict[str, Any]] = []
        self._trades: list[dict[str, Any]] = []
        self._actions: list[dict[str, Any]] = []
        self._surfaces: list[dict[str, Any]] = []
        self._daily_event_summary: list[dict[str, Any]] = []
        self._event_probabilities: list[dict[str, Any]] = []
        # Carry risk rows: empty unless the run resolved recording on.
        self._hedge_legs: list[dict[str, Any]] = []
        self._hedge_attribution: list[dict[str, Any]] = []
        self._hedge_stresses: list[dict[str, Any]] = []

        self._initial_book_value: Optional[float] = None
        self._transaction_costs: float = 0.0
        self._start_date: Optional[pd.Timestamp] = None

        self._calibration_records: list[dict[str, Any]] = []
        # Per-product per-day rows (position_id-ordered within each day);
        # the single-product wrapper builds its legacy frames from these.
        self._product_daily: list[dict[str, Any]] = []
        # Per-day vol-model calibration (mirrors the single engine): the
        # calibrator is keyed by surface artifact sha; each priced day swaps
        # every replay's pricing engine for a fresh vol-model engine wired to
        # that day's calibrated model.
        self._calibrator = None
        if config.engine_config.vol_model != "bsm":
            if getattr(config.market_data, "surface_history", None) is None:
                raise ValidationError(
                    "vol_model != 'bsm' requires market_data.surface_history "
                    "(per-day vol-model calibration is keyed by surface artifact)"
                )
            self._calibrator = VolModelCalibrator(
                config.engine_config.vol_model_calibration
            )

        # None = the flat carry channel follows the hedge contract.
        self._dividend_roll_policy = getattr(config, "dividend_roll_policy", None)

        self._replays: list[ProductReplay] = []
        self._quantities: list[float] = []
        # Pricing engines are resolved by the ENGINE and passed explicitly to
        # every pricing call; vol-model days swap this list wholesale.
        self._pricing_engines: list[Any] = []
        for bp in config.products:
            # Every product starts from its own carried state: the tracker builds it (a KO-reset's and a DCN's from
            # their lifecycle fields, a Snowball's / Phoenix's from ``knocked_in_at_valuation``; an unflagged one starts
            # not knocked in, as before). 0.16.0 run 6: passing a fresh state here overwrote the flag.
            lifecycle = None
            self._pricing_engines.append(
                create_pricing_engine(
                    bp.product,
                    config.engine_config,
                    delta_bump_size=config.delta_bump_size,
                    gamma_bump_size=config.gamma_bump_size,
                )
            )
            surface_engine = create_surface_engine(bp.product, config.engine_config)
            event_stats_engine = create_event_stats_engine(
                bp.product, config.engine_config
            )
            replay = ProductReplay(
                product=bp.product,
                product_quantity=bp.quantity,
                has_lifecycle=bp.has_lifecycle,
                lifecycle=lifecycle,
                surface_engine=surface_engine,
                event_stats_engine=event_stats_engine,
                engine_config=config.engine_config,
                market_data=config.market_data,
                start_date=None,
                underlying=config.underlying,
                position_id=bp.position_id,
                fixed_dividend_yield=config.fixed_dividend_yield,
                surface_config=config.surface_config,
                actions_sink=self._actions,
                event_prob_sink=self._event_probabilities,
                daily_event_sink=self._daily_event_summary,
                surfaces_sink=self._surfaces,
            )
            self._replays.append(replay)
            self._quantities.append(float(bp.quantity))
        # Business-day clock (run 7 D4): ONE horizon per run, covering every product of the book -- the day env is
        # built through the first replay and shared by all of them.
        self._trading_clock = getattr(config.engine_config, "trading_clock", None)
        if self._trading_clock is not None:
            horizon = trading_clock_horizon(config.market_data, [bp.product for bp in config.products],
                                            self._trading_clock.calendar)
            for replay in self._replays:
                replay.trading_clock_horizon = horizon

        # Trade mode (spec 2026-10-23 portfolio-trade-value D9): a product with cash legs is marked at its trade
        # value and its leg cash is booked by one LegCashBook (built on the run's first day). Leg cash is part of
        # the book's paid cash / pending receivable PV and is also kept on its own: ``leg_paid_cash`` (cumulative),
        # ``leg_paid_today``, ``leg_receivable_pv``.
        self._trade_value = bool(getattr(config, "trade_value", False))
        self._leg_books: dict[int, Any] = {}
        self._leg_positions: dict[int, Any] = {}
        self._leg_receivables: dict[int, float] = {}
        self.leg_paid_cash: float = 0.0
        self.leg_paid_today: float = 0.0
        self.leg_receivable_pv: float = 0.0
        self.leg_live_pv: float = 0.0
        # the legs' delta / gamma the day's hedge includes (trade mode with legs)
        self.leg_delta: float = 0.0
        self.leg_gamma: float = 0.0
        self._leg_calculators: dict[tuple, tuple] = {}
        if self._trade_value:
            self._validate_trade_legs()

        # Optional daily PnL explain (quantark.pnlexplain); None changes nothing
        self._explain_recorder = None
        self._explain_frames = None
        if getattr(config, "pnl_explain", None) is not None:
            from quantark.asset.equity.lifecycle.dcn import refuse_dcn_pnl_explain
            from quantark.pnlexplain.equity.recorder import ReplayPnLExplainRecorder

            refuse_dcn_pnl_explain([bp.product for bp in config.products], "replay")
            self._explain_recorder = ReplayPnLExplainRecorder(config.pnl_explain)
            for replay in self._replays:
                replay.record_events = True

    @property
    def hedge_position(self) -> FuturesHedgePosition:
        """The legacy one-leg VIEW of the hedge book.

        It raises for a multi-leg book on purpose: a bucket path that reached
        for this would silently report one contract as if it were the hedge.
        Bucket code uses ``hedge_book`` and selected-leg quantities directly.
        """
        return self.hedge_book.single_leg

    def _live_replays(self) -> list[ProductReplay]:
        """The trades issued so far (every trade, from the first day, unless an ``entry_date`` says otherwise)."""
        return [replay for replay, entered in zip(self._replays, self._entered) if entered]

    def _selected_contracts(self, selected) -> float:
        """Quantity held in the SELECTED reference contract.

        This is what the legacy scalar columns have always meant.  Under a
        bucket strategy it stays the selected leg, not the whole hedge, and
        the new risk frame is the authoritative joint measurement.
        """
        if selected is None:
            return 0.0
        return self.hedge_book.quantity(str(selected["contract"]))

    # ------------------------------------------------------------------
    # Quotes left out of the day's futures curve
    # ------------------------------------------------------------------

    def _note_dropped_quotes(self, date, market) -> None:
        """Record the day's quotes beyond 100 % implied yield, before any roll, price or trade."""
        _, dropped = self._replays[0].curve_quotes(date, market)
        rows = self._chain_rows(self.config.market_data.get_futures_slice(date)) if dropped else {}
        self._dropped_today = {d.contract: (d, float(rows[d.contract]["multiplier"])) for d in dropped}
        self._dropped_quotes.extend(
            {"date": date, "contract": d.contract, "futures_price": d.price, "maturity": d.maturity, "spot": d.spot,
             "implied_yield": d.implied_yield, "held": self.hedge_book.quantity(d.contract)}
            for d in dropped)

    def _kept_contract(self, contract: Optional[str]) -> Optional[str]:
        """``contract`` when the hedge holds it and its quote was left out today, else ``None``."""
        held = contract is not None and self.hedge_book.quantity(contract) != 0.0
        return contract if held and contract in self._dropped_today else None

    def _kept_legs(self, carried) -> dict:
        """The carried legs whose quote was left out today."""
        return {
            contract: KeptLeg(float(quantity), record.maturity, record.price, multiplier)
            for contract, quantity in carried.items() if quantity
            for record, multiplier in ([self._dropped_today[contract]] if contract in self._dropped_today else ())
        }

    def _chain_rows(self, futures_slice) -> dict:
        """Today's whole chain as ``contract -> row``."""
        return {
            str(row["contract"]): row for _, row in futures_slice.iterrows()
        }

    def _hedge_marks(self, selected, chain_rows) -> dict:
        """Marks for every OPEN leg.

        Bucket mode requires each leg's own quote.  The single-leg path keeps
        the historical behaviour of marking the open leg at the selected
        contract's price, which is the same number because the roll has
        already moved the position onto that contract.
        """
        open_legs = self.hedge_book.contracts()
        if not open_legs:
            return {}
        if self._is_bucket:
            missing = [c for c in open_legs if c not in chain_rows]
            if missing:
                raise ValidationError(
                    f"missing futures mark for held leg(s) {missing}; a stale "
                    "price is never substituted"
                )
            return {c: float(chain_rows[c]["futures_price"]) for c in open_legs}
        price = float(selected["futures_price"])
        return {c: price for c in open_legs}

    def run(self) -> "BookBacktestResults":
        dates = self._backtest_dates()
        if len(dates) == 0:
            raise ValidationError("No common market-data dates for backtest")
        self._start_date = pd.Timestamp(dates[0]).normalize()
        for bp, replay in zip(self.config.products, self._replays):
            # a rolling book's trade starts its run on its own entry date
            replay.start_date = self._start_date if bp.entry_date is None else bp.entry_date
        self._entered = [False] * len(self._replays)
        self._eligible_contracts: Optional[frozenset] = None

        current_contract: Optional[str] = None
        # The carry leg rolls on its OWN policy when the run decouples it.
        current_dividend_contract: Optional[str] = None
        self._days_replayed = 0
        self._days_in_contract = int(len(dates))
        self._terminated_all_settled = False
        for date in dates:
            date = pd.Timestamp(date).normalize()
            # PnL explain: every trade from here on (rolls included) belongs to this day
            trades_before = len(self._trades)
            market = self.config.market_data.get_market_row(date)

            self._note_dropped_quotes(date, market)
            waiting = None
            if self.hedge.kind == "futures":
                futures_slice = self.config.market_data.get_futures_slice(date)
                selected = self.hedge.roll_policy.select_contract(
                    futures_slice, date, current_contract
                )
                # decided before the roll: a contract rolled into today is not one the hedge was holding
                waiting = None if self._is_bucket else self._kept_contract(current_contract)
                if waiting is not None:
                    # no order in a contract the curve left out, so a roll out of it waits too
                    selected = futures_slice[futures_slice["contract"] == waiting].iloc[0]
                if current_contract != str(selected["contract"]):
                    # A bucket hedge holds several legs and closes a retired
                    # one through the validated rebalance plan.  The legacy
                    # roll trades BEFORE pricing and has a missing-old-quote
                    # fallback, so selecting a reference contract must not
                    # drag a multi-leg book through it.
                    if not self._is_bucket:
                        self._roll_contract(
                            date, selected, futures_slice, current_contract
                        )
                    current_contract = str(selected["contract"])
                if self._dividend_roll_policy is not None:
                    dividend_row = self._dividend_roll_policy.select_contract(
                        futures_slice, date, current_dividend_contract
                    )
                    current_dividend_contract = str(dividend_row["contract"])
                else:
                    dividend_row = None
            else:
                selected = self._spot_selected(date, market)
                dividend_row = None

            multiplier = float(selected["multiplier"])

            # env is product-independent: build it once from any replay.
            #
            # A bucket run whose whole book is already dead still has to
            # settle known cash and discount a pending receivable, and that
            # needs spot, rates and the date -- not live carry quotes.  On
            # such a day, and only then, a chain with no eligible contract
            # falls back to the flat carry channel.  A day with a live
            # product always requires the proper curve; substituting a zero
            # initial PV to evade missing data is never acceptable.
            entering = [
                index for index, replay in enumerate(self._replays)
                if not self._entered[index] and replay.start_date <= date
            ]
            already_dead = self._is_bucket and not entering and not any(r.lifecycle.alive for r in self._live_replays())
            env, basis_yield, implied_q, futures_ttm = self._replays[0].build_env(
                date,
                market,
                selected,
                dividend_row,
                allow_flat_carry_fallback=already_dead,
            )
            if self.hedge.kind == "spot":
                # For spot hedges, build_env synthesises a 100-year future
                # (futures_price == spot), which collapses implied_q ≈ rate.
                # That is economically wrong: override with an explicit dividend
                # yield so the pricer receives a dividend, not the risk-free rate.
                # A term dividend source never touched that synthetic future,
                # so it keeps its curve; only the recorded scalar is reset.
                implied_q = (
                    float(self.config.fixed_dividend_yield)
                    if self.config.fixed_dividend_yield is not None
                    else 0.0
                )
                basis_yield = 0.0
                if not self._replays[0].uses_term_dividend_source():
                    env.div_yield = self._replays[0].flat_dividend(implied_q)
                    # a field assigned after construction follows the env's declaration (business-day clock: wrapped
                    # onto its trading clock; calendar-day env: left as assigned)
                    apply_declared_quoting(env, "div_yield")
            pricing_q = self._replays[0].recorded_pricing_q(
                env, date, market, implied_q
            )

            # Vol-model variants: calibrate once per surface artifact and swap
            # every replay's engine before ANY pricing of the day (initial
            # price, base price, bumped greeks) so the whole day is
            # model-consistent. Skipped once all products are dead.
            day_calibration_record = None
            if self._calibrator is not None and (
                entering or any(r.lifecycle.alive for r in self._live_replays())
            ):
                day_calibration_record = self._calibrate_day(date)
            pricing_started = time.perf_counter()

            # PnL explain: capture today's alive contracts and engines BEFORE lifecycle events
            if self._explain_recorder is not None:
                self._explain_recorder.begin_day(self, date, env)

            # Initial book value: priced BEFORE lifecycle on a trade's entry
            # day (the run's first day unless it has an entry_date), mirroring
            # the single engine's pre-lifecycle initial value.
            first_day = self._initial_book_value is None
            if first_day or entering:
                if first_day and self._trade_value:
                    self._register_leg_books(env)
                initial_book_value = 0.0 if first_day else self._initial_book_value
                for index in entering:
                    bp, replay, engine = (
                        self.config.products[index], self._replays[index], self._pricing_engines[index]
                    )
                    self._entered[index] = True
                    if replay.retire_if_matured_before_run(env):
                        # matured before the run (user ruling 2026-10-09): no cash, zero value every day
                        initial_price = 0.0
                    elif index in self._leg_books:
                        # a trade with cash legs enters at its trade value (signed, legs absolute)
                        initial_book_value += self._entry_trade_value(index, bp, replay, engine, date, env)
                        continue
                    elif bp.initial_price is not None:
                        initial_price = float(bp.initial_price)
                    else:
                        # before the first close: a record due today is still pending (spec 2026-10-08 4a)
                        product = replay.product_for_date(date, env, initial=True)
                        with quad_v2_refusal_hint(engine):
                            initial_price = float(engine.price(product, env))
                    initial_book_value += float(bp.quantity) * initial_price
                self._initial_book_value = initial_book_value

            net_position_delta = 0.0
            net_position_gamma = 0.0
            book_product_mtm = 0.0
            book_cashflows = 0.0
            # Each surviving product's own resolved engine, priced product and
            # unit delta, so the carry measurement uses the SAME calibrated
            # engine as the day's pricing rather than the factory default.
            alive_specs: list[tuple] = []
            self.leg_paid_today = 0.0
            self.leg_live_pv = 0.0
            self.leg_delta = 0.0
            self.leg_gamma = 0.0

            for index, (bp, quantity, replay, engine) in enumerate(zip(
                self.config.products, self._quantities, self._replays,
                self._pricing_engines,
            )):
                if not self._entered[index]:
                    continue
                if index in self._leg_books:
                    # the day's lifecycle events decide the legs' termination (one buffer per date)
                    replay.events_today = []
                lifecycle_product = replay.product_for_lifecycle()
                replay.apply_lifecycle_events(
                    date, lifecycle_product, env, market["spot"]
                )
                if replay.has_run_fixings and replay.lifecycle.alive:
                    # A run-fixings participant steps today's fixings FIRST and settles a maturity due today on
                    # that run-fixed copy, the maturity day's own fixing at today's spot, or at the previous run
                    # instant's when the run's clock skipped the maturity date (spec 2026-10-13 I7 / A3, W6 gap
                    # rule). Any other product keeps the order below.
                    run_fixed = replay.settle_run_fixings_maturity(
                        date, lifecycle_product, env, market["spot"]
                    )
                else:
                    run_fixed = None
                    replay.settle_maturity_if_due(
                        date, lifecycle_product, env, market["spot"]
                    )
                replay.settle_pending_if_due(date)
                if index in self._leg_books:
                    self._book_legs(index, replay, date, env)

                price = 0.0
                greeks: dict[str, float] = {"price": 0.0, "delta": 0.0, "gamma": 0.0}
                if replay.lifecycle.alive:
                    product = run_fixed if run_fixed is not None else replay.product_for_date(date, env)
                    with quad_v2_refusal_hint(engine):
                        price = float(engine.price(product, env))
                    greeks = replay.calculate_greeks(product, env, engine=engine)
                    if self.config.calculate_event_probabilities:
                        replay.record_event_probabilities(date, product, env, price=price)
                    if self.config.calculate_surfaces:
                        replay.record_surfaces(
                            date,
                            product,
                            env,
                            market["spot"],
                            replay.pricing_dividend_yield(implied_q),
                        )
                    net_position_delta += float(greeks.get("delta", 0.0)) * quantity
                    net_position_gamma += float(greeks.get("gamma", 0.0)) * quantity
                    unit_delta, unit_price, spec_position = float(greeks.get("delta", 0.0)), price, None
                    if index in self._leg_books:
                        # trade value: the product's npv x quantity plus its live rolled legs on the engine's
                        # event distribution (EquityPosition.get_trade_value, the portfolio's own function)
                        position = self._leg_positions[index]
                        position.product = product
                        position.engine = engine
                        with quad_v2_refusal_hint(engine):
                            trade_value = float(position.get_trade_value(env))
                        book_product_mtm += trade_value
                        # the legs' part of the mark, against the price the explain values the product at
                        self.leg_live_pv += trade_value - quantity * price
                        # the hedge covers the whole trade (user decision 2026-10-23): the legs' delta / gamma are
                        # the trade-risk total less the product's, from one frozen-grid bump loop, on top of the
                        # engine's own product Greeks
                        leg_delta, leg_gamma = self._leg_greeks(position, env, engine)
                        net_position_delta += leg_delta
                        net_position_gamma += leg_gamma
                        self.leg_delta += leg_delta
                        self.leg_gamma += leg_gamma
                        # the bucket hedge and the carry audit measure the whole trade: unit delta and price of the
                        # trade value per unit of quantity (the aggregation scales back by quantity), priced from a
                        # snapshot of today's position (the legs list is replaced, not mutated, on the next roll)
                        unit_delta += leg_delta / quantity
                        unit_price = trade_value / quantity
                        spec_position = copy.copy(position)
                    else:
                        book_product_mtm += quantity * price
                    alive_specs.append((quantity, replay, engine, product, unit_delta, unit_price, spec_position))

                provenance = getattr(replay, "last_surface_provenance", None)
                self._product_daily.append(
                    {
                        "date": date,
                        "position_id": bp.position_id,
                        "price": price,
                        "greeks": dict(greeks),
                        "alive": replay.lifecycle.alive,
                        "knocked_in": replay.lifecycle.knocked_in,
                        "knocked_out": replay.lifecycle.knocked_out,
                        "matured": replay.lifecycle.matured,
                        "realized_cashflows": replay.lifecycle.realized_cashflows,
                        "provenance": dict(provenance) if provenance else None,
                    }
                )

                book_cashflows += replay.lifecycle.realized_cashflows

            any_alive = any(replay.lifecycle.alive for replay in self._live_replays())
            book_receivable_pv = 0.0
            for replay in self._live_replays():
                book_receivable_pv += replay.pending_receivable_pv(env, date)
            if self._leg_books:
                # leg cash is part of the book's cash totals (spec 2026-10-23 D9/D15)
                self.leg_receivable_pv = float(sum(self._leg_receivables.values()))
                book_cashflows += self.leg_paid_cash
                book_receivable_pv += self.leg_receivable_pv

            if day_calibration_record is not None:
                day_calibration_record["pricing_seconds"] = (
                    time.perf_counter() - pricing_started
                )
                self._calibration_records.append(day_calibration_record)

            chain_rows = (
                self._chain_rows(futures_slice)
                if self.hedge.kind == "futures"
                else {}
            )
            # Carried holdings, captured BEFORE any rebalance: the day's P&L
            # belongs to what the book actually held overnight.
            carried_holdings = dict(self.hedge_book.holdings())
            pre_hedge_contracts = self._selected_contracts(selected)
            day_risk = None
            hedge_targets = None
            context = self._replays[0].last_carry_context
            if any_alive and context is not None and (
                self._is_bucket or self._carry_recorder is not None
            ):
                # With recording on, a single-contract control is measured by
                # exactly the same daily risk call as a bucket run, so their
                # exposure columns are comparable rather than differently
                # derived.
                day_risk = self._measure_book_carry_risk(
                    date, env, context, alive_specs
                )
            if self._is_bucket:
                hedge_targets = self._rebalance_buckets(
                    date=date,
                    selected=selected,
                    chain_rows=chain_rows,
                    risk=day_risk,
                    any_alive=any_alive,
                    carried=carried_holdings,
                )
            else:
                self._rebalance(
                    date,
                    selected,
                    net_position_delta,
                    multiplier,
                    any_alive,
                    spot=float(market["spot"]),
                    quote_dropped=waiting is not None,
                )
            self._record_day(
                date=date,
                selected=selected,
                chain_rows=chain_rows,
                carried_holdings=carried_holdings,
                dividend_row=dividend_row,
                market=market,
                basis_yield=basis_yield,
                implied_q=implied_q,
                pricing_q=pricing_q,
                futures_ttm=futures_ttm,
                net_position_delta=net_position_delta,
                net_position_gamma=net_position_gamma,
                book_product_mtm=book_product_mtm,
                book_cashflows=book_cashflows,
                pre_hedge_contracts=pre_hedge_contracts,
                multiplier=multiplier,
                any_alive=any_alive,
                receivable_pv=book_receivable_pv,
            )
            if self._carry_recorder is not None:
                self._record_carry_day(
                    date=date,
                    env=env,
                    risk=day_risk,
                    context=context,
                    targets=hedge_targets,
                    carried=carried_holdings,
                    chain_rows=chain_rows,
                    alive_specs=alive_specs,
                    net_position_gamma=net_position_gamma,
                    state_row=self._states[-1],
                )
            # PnL explain: close the day against the recorded state
            if self._explain_recorder is not None:
                self._explain_recorder.end_day(
                    self, date, env, market, selected, self._trades[trades_before:], self._states[-1],
                )
            self._days_replayed += 1
            if self.config.terminate_on_lifecycle_end and self._all_settled():
                # Terminal cash has landed for every product: the replay ends
                # on the later of observation and settlement (study spec §6).
                self._terminated_all_settled = True
                break

        self._explain_frames = (
            self._explain_recorder.frames() if self._explain_recorder is not None else None
        )
        return BookBacktestResults(
            config=self.config,
            explain_frames=self._explain_frames,
            calibration_records=self._calibration_records,
            run_info=self._run_info(),
            states=self._states,
            greeks=self._greeks,
            rebalances=self._rebalances,
            trades=self._trades,
            actions=self._actions,
            daily_event_summary=self._daily_event_summary,
            event_probabilities=self._event_probabilities,
            surfaces=self._surfaces,
            hedge_legs=self._hedge_legs,
            hedge_attribution=self._hedge_attribution,
            hedge_stresses=self._hedge_stresses,
            dropped_quotes=self._dropped_quotes,
            products_meta=[
                {
                    "position_id": bp.position_id,
                    "underlying": self.config.underlying,
                    "has_lifecycle": bp.has_lifecycle,
                    "quantity": bp.quantity,
                }
                for bp in self.config.products
            ],
        )

    def carry_cost(self) -> dict:
        """Measured wall clock and price counts by stage, or an empty dict."""
        if self._carry_recorder is None:
            return {}
        return dict(self._carry_recorder.cost)

    def _run_info(self) -> dict[str, Any]:
        """Termination provenance for the summary (study spec §6).

        Outcome labels (ko / ki_termination / ki_maturity / maturity) apply only when every
        leg actually settled inside the data window; a run that exhausted
        market data with an open receivable is "data_end" — anything else
        would hide truncated settlement exposure.
        """
        all_settled = self._all_settled()
        if not all_settled:
            reason = "data_end"
        elif any(r.lifecycle.knocked_out for r in self._replays):
            reason = "ko"
        elif any(getattr(r.lifecycle, "terminated_at_knock_in", False) for r in self._replays):
            reason = "ki_termination"           # a knock-in-termination snowball settled at its knock-in
        elif all(r.lifecycle.matured for r in self._replays) and any(
            r.lifecycle.knocked_in for r in self._replays
        ):
            reason = "ki_maturity"
        elif all(r.lifecycle.matured for r in self._replays):
            reason = "maturity"
        else:
            reason = "data_end"
        info = {
            "termination_reason": reason,
            "days_replayed": int(self._days_replayed),
            "days_in_contract": int(self._days_in_contract),
            "all_settled": bool(all_settled),
            "outstanding_receivable": self._outstanding_receivable(),
        }
        unsupported = [
            r.position_id for r in self._replays if r.event_stats_unsupported_signal is not None
        ]
        if unsupported:
            info["event_stats_unsupported"] = unsupported
        if self._trading_clock is not None:
            info["trading_clock"] = self._trading_clock_info()
        anchor_days = getattr(self.config.engine_config, "futures_curve_tail_anchor_days", None)
        if anchor_days is not None:             # an anchored run's last bucket is a different hedge
            info["futures_curve_tail_anchor_days"] = anchor_days
        return info

    def _trading_clock_info(self) -> dict[str, Any]:
        """The run's business-day clock, recorded with the results (run 7 D5): every engine time of the run is on
        this clock, in trading years of ``bus_days_in_year`` business days."""
        clock = self._trading_clock
        horizon = self._replays[0].trading_clock_horizon
        return {
            "day_count_convention": "BUSINESS_DAYS",
            "calendar": getattr(clock.calendar, "name", str(clock.calendar)),
            "bus_days_in_year": int(clock.bus_days_in_year),
            "holiday_time_adjustment": clock.holiday_time_adjustment.name,
            "vol_quoting": clock.vol_quoting.name,
            "cash_curve_quoting": "CALENDAR_YEAR",
            "trading_clock_horizon": horizon.date().isoformat(),
        }

    def _all_settled(self) -> bool:
        """Every product's terminal cash has landed, and every leg book's termination receivables have paid."""
        return all(r.lifecycle.settled for r in self._replays) and all(
            book.settled for book in self._leg_books.values()
        )

    def _outstanding_receivable(self) -> float:
        outstanding = float(
            sum(
                r.lifecycle.pending_settlement_cashflow
                for r in self._replays
            )
        )
        if self._leg_books:
            outstanding += float(sum(book.unpaid_receivables for book in self._leg_books.values()))
        return outstanding

    # ------------------------------------------------------------------
    # Trade mode: cash legs (spec 2026-10-23 portfolio-trade-value D9, D11-D15)
    # ------------------------------------------------------------------

    def _validate_trade_legs(self) -> None:
        """Refuse, before the run, cash legs the replay has no booking rule for (D13, C6).

        Raises:
            CapabilityError: Legs on a product whose termination has no leg rule (only a Snowball, a KO-reset
                snowball or a Phoenix ends by a mapped knock-out or maturity; a knock-in-termination snowball, a
                Snowball subclass, also by its knock-in termination, ``RealizedOutcome.ki_termination``), or on a
                replay that does not observe
                its lifecycle (``has_lifecycle=False``: no realized knock-out or knock-in to book against).
            ValidationError: A product with legs entered at a per-unit ``initial_price`` and no
                ``entry_trade_value`` (the legs' entry value cannot be derived from a product price).
        """
        from quantark.asset.equity.product.option.phoenix_option import PhoenixOption
        from quantark.asset.equity.product.option.snowball_option import SnowballOption
        from quantark.execution.errors import CapabilityError

        for bp in self.config.products:
            if not bp.cash_legs:
                continue
            if not isinstance(bp.product, (SnowballOption, PhoenixOption)):
                raise CapabilityError(
                    f"position_id={bp.position_id}: cash legs on a {type(bp.product).__name__} have no multi-day "
                    "booking rule for its termination events"
                )
            if not bp.has_lifecycle:
                raise CapabilityError(
                    f"position_id={bp.position_id}: cash legs need the replay to observe the product's lifecycle "
                    "(has_lifecycle=True); without it no realized knock-out or knock-in decides the legs"
                )
            if bp.entry_trade_value is None and bp.initial_price is not None:
                raise ValidationError(
                    f"position_id={bp.position_id} carries cash legs: a per-unit initial_price cannot price them; "
                    "give entry_trade_value (the signed trade total at entry, legs included)"
                )

    def _leg_greeks_calculators(self, pricing_engine):
        """``(delta, gamma)`` calculators on the pricing engine's own effective bumps: ``spot_bump`` for delta,
        ``gamma_spot_bump`` (else ``spot_bump``) for gamma, as the engine bumps the product."""
        from dataclasses import astuple, replace as _replace

        # keyed on the bump sizes, not the engine object: engines are rebuilt per day and ids recycle
        bumps = pricing_engine.params.get_effective_bump_config()
        key = astuple(bumps)
        if key not in self._leg_calculators:
            from quantark.asset.equity.param import EngineParams
            from quantark.asset.equity.riskmeasures import GreeksCalculator

            gamma_bump = bumps.gamma_spot_bump if bumps.gamma_spot_bump is not None else bumps.spot_bump
            self._leg_calculators[key] = (
                GreeksCalculator(EngineParams(bump_config=_replace(bumps, spot_bump=bumps.spot_bump))),
                GreeksCalculator(EngineParams(bump_config=_replace(bumps, spot_bump=gamma_bump))),
            )
        return self._leg_calculators[key]

    def _leg_greeks(self, position, env, pricing_engine) -> tuple:
        """The legs' delta and gamma for the hedge (user decision 2026-10-23): the trade-risk total less the
        product's, from one frozen-grid bump loop per bump size."""
        delta_gc, gamma_gc = self._leg_greeks_calculators(pricing_engine)
        if delta_gc._bump_config.spot_bump == gamma_gc._bump_config.spot_bump:
            with quad_v2_refusal_hint(pricing_engine):
                risk = position.get_trade_risk(env, delta_gc, greeks=["delta", "gamma"])
            return (risk.total["delta"] - risk.product["delta"], risk.total["gamma"] - risk.product["gamma"])
        with quad_v2_refusal_hint(pricing_engine):
            d = position.get_trade_risk(env, delta_gc, greeks=["delta"])
            g = position.get_trade_risk(env, gamma_gc, greeks=["gamma"])
        return d.total["delta"] - d.product["delta"], g.total["gamma"] - g.product["gamma"]

    def _register_leg_books(self, env) -> None:
        """One LegCashBook per product with cash legs, on the run's first day (before its first valuation).

        The anchor is the tracker's clock origin (the contract's ``initial_date`` when set, else the run start; user
        ruling 2026-10-23), leg times are snapped with the tracker's rule (D14), and flows paid before the run start
        are history. A product matured before the run books nothing (user ruling 2026-10-09).
        """
        from quantark.asset.equity.lifecycle.snapping import snap_time
        from quantark.cashleg.booking import LegCashBook, LegClock, refuse_floating_notional
        from quantark.portfolio.equity.position import EquityPosition

        for index, (bp, replay, engine) in enumerate(
            zip(self.config.products, self._replays, self._pricing_engines)
        ):
            if not bp.cash_legs or replay.retire_if_matured_before_run(env):
                continue
            refuse_floating_notional(bp.cash_legs, replay.tracker.product)
            position = EquityPosition(
                product=replay.tracker.product, quantity=float(bp.quantity), entry_price=0.0,
                underlying=self.config.underlying, engine=engine,
                entry_timestamp=self._start_date.to_pydatetime(), position_id=str(bp.position_id),
                cash_legs=list(bp.cash_legs),
            )
            book = LegCashBook(
                list(bp.cash_legs),
                position._get_unit_notional(env),
                pd.Timestamp(replay.tracker.clock_origin).normalize(),
                snap=snap_time,
                terminable=True,
                run_start=self._start_date,
            )
            position.cash_legs = list(book.legs_at_run_start())
            # the book rolls the legs from here on: they are on the valuation clock (user decision 2026-10-24)
            position.cash_legs_clock = LegClock.VALUATION
            replay.record_events = True
            self._leg_books[index] = book
            self._leg_positions[index] = position
            self._leg_receivables[index] = 0.0

    def _entry_trade_value(self, index, bp, replay, engine, date, env) -> float:
        """The trade's entry value: ``entry_trade_value`` when given, else its trade value before the first close
        (the replay's own convention for a product without ``initial_price``: priced at the start)."""
        if bp.entry_trade_value is not None:
            return float(bp.entry_trade_value)
        position = self._leg_positions[index]
        # before the first close: a record due today is still pending (spec 2026-10-08 4a)
        position.product = replay.product_for_date(date, env, initial=True)
        position.engine = engine
        with quad_v2_refusal_hint(engine):
            return float(position.get_trade_value(env))

    def _book_legs(self, index, replay, date, env) -> None:
        """Book the day's leg cash after the product's lifecycle step (the lifecycle manager's rule, D12/D15).

        The day the product ends, its book terminates with the realized outcome (a flow due that day is decided
        once, by it); afterwards the receivables roll until they pay; while it lives the legs roll and the pricing
        position carries the live rolled legs.
        """
        from quantark.asset.equity.lifecycle.manager import realized_leg_outcome

        book = self._leg_books[index]
        events = replay.events_today
        if not book.terminated and any(event.terminates_position for event in events):
            outcome = realized_leg_outcome(replay.tracker, book, events, date, env, base_date=self._start_date)
            day = book.terminate(outcome, date, env)
        elif book.terminated:
            day = book.roll(date, env)
        elif not replay.lifecycle.alive:
            raise ValidationError(
                f"position_id={self.config.products[index].position_id}: the product ended without a lifecycle "
                "termination; its cash legs cannot be booked"
            )
        else:
            day = book.roll(date, env)
            self._leg_positions[index].cash_legs = list(day.live_legs)
        self.leg_paid_today += day.paid_cash
        self.leg_paid_cash += day.paid_cash
        self._leg_receivables[index] = day.receivable_pv

    def _calibrate_day(self, date: pd.Timestamp) -> dict[str, Any]:
        """Calibrate the day's vol model and swap in per-replay day engines.

        One calibration per day (the surface artifact is shared across the
        book); each replay gets a fresh engine built from the same frozen
        CalibratedVolModel — engine construction is cheap, calibration is the
        cached expensive step. Any failure propagates (fail-closed).
        """
        engine_config = self.config.engine_config
        artifact = self.config.market_data.surface_history.surface_for(date)
        calibrated = self._calibrator.calibrate(engine_config.vol_model, artifact)
        self._pricing_engines = [
            create_vol_model_engine(
                vol_model=engine_config.vol_model,
                solver=engine_config.vol_model_solver,
                calibrated=calibrated,
                pde_params=engine_config.pde_params,
                mc_params=engine_config.mc_params,
                mc_method=engine_config.resolve_vol_model_mc_method(),
                engine_options=engine_config.vol_model_engine_options,
                delta_bump_size=self.config.delta_bump_size,
                gamma_bump_size=self.config.gamma_bump_size,
                product=replay.product,     # the factory routes by type (DCN, N1)
            )
            for replay in self._replays
        ]
        record = dict(calibrated.record)
        record["date"] = pd.Timestamp(date).date().isoformat()
        return record

    def _backtest_dates(self) -> pd.DatetimeIndex:
        dates = self.config.market_data.dates
        if self.config.start_date is not None:
            dates = dates[dates >= pd.Timestamp(self.config.start_date).normalize()]
        if self.config.end_date is not None:
            dates = dates[dates <= pd.Timestamp(self.config.end_date).normalize()]
        return dates

    def _spot_selected(self, date: pd.Timestamp, market: dict[str, float]) -> dict[str, Any]:
        """Synthesize a contract-like row for spot hedging."""
        return {
            "contract": "SPOT",
            "futures_price": float(market["spot"]),
            "multiplier": float(self.hedge.multiplier),
            "expiry_date": pd.Timestamp(date).normalize() + pd.Timedelta(days=36500),
        }

    def _rebalance(
        self,
        date: pd.Timestamp,
        selected,
        net_position_delta: float,
        multiplier: float,
        any_alive: bool,
        spot: float = 0.0,
        quote_dropped: bool = False,
    ) -> None:
        is_spot = self.hedge.kind == "spot"
        # Guarded single-contract path: at most one leg is ever open here.
        current_contracts = self.hedge_position.quantity
        target = 0.0
        reason = "inside_band"
        trade_type = "hedge_rebalance"
        if any_alive:
            if is_spot:
                # Spot mode: always target full delta-neutral; strategy.hedge_ratio
                # and target_delta are not applied — only delta_threshold (band) is.
                target = -float(net_position_delta)
            elif isinstance(self.strategy, ProportionalFuturesDeltaHedgeStrategy):
                # The S/F control needs both prices; the legacy strategy's
                # call signature below is deliberately left alone.
                target = self.strategy.target_contracts(
                    product_delta=float(net_position_delta),
                    product_quantity=1.0,
                    futures_multiplier=multiplier,
                    spot=float(spot),
                    futures_price=float(selected["futures_price"]),
                    current_contracts=current_contracts,
                )
            else:
                target = self.strategy.target_contracts(
                    product_delta=float(net_position_delta),
                    product_quantity=1.0,
                    futures_multiplier=multiplier,
                )
            should_rebalance = self.strategy.should_rebalance(
                current_contracts, target
            )
            if quote_dropped:
                target, should_rebalance, reason = current_contracts, False, QUOTE_DROPPED
            if should_rebalance:
                reason = "delta_rebalance"
        else:
            should_rebalance = abs(current_contracts) > 1e-12
            if should_rebalance:
                reason = "product_terminated"
                trade_type = "hedge_close"

        trade_contracts = target - current_contracts
        if should_rebalance and abs(trade_contracts) > 1e-12:
            self._execute_hedge_trade(
                date=date,
                selected=selected,
                quantity_delta=trade_contracts,
                trade_type=trade_type,
                reason=reason,
                instrument_type="spot" if is_spot else "futures",
            )

        self._rebalances.append(
            {
                "date": date,
                "active_contract": str(selected["contract"]),
                # Historical quirk, preserved: the decision above uses the
                # PRE-trade quantity, but this column has always recorded the
                # POST-trade one, because the row was built after the trade.
                "current_contracts": self.hedge_position.quantity,
                "target_contracts": target,
                "trade_contracts": trade_contracts if should_rebalance else 0.0,
                "should_rebalance": should_rebalance,
                "threshold_status": (
                    "outside_band" if should_rebalance else "inside_band"
                ),
                "no_trade_reason": (
                    None if should_rebalance else QUOTE_DROPPED if reason == QUOTE_DROPPED else "inside_band"),
                "reason": reason,
            }
        )

    # ------------------------------------------------------------------
    # Multi-leg bucket path
    # ------------------------------------------------------------------

    def _measure_book_carry_risk(self, date, env, context, alive_specs):
        """Aggregate the book's signed carry risk on today's coordinates.

        The context is passed EXPLICITLY to every product.  The shared
        environment is built through replay zero alone, so reading
        ``last_carry_context`` off each replay would leave every product but
        the first without buckets.
        """
        from .carry_risk import aggregate_book_risk

        if context is None:
            raise ValidationError(
                f"bucket hedge needs a futures carry context on {date.date()}; "
                "the day's dividend source produced none"
            )
        if not alive_specs:
            raise ValidationError("no live product to measure carry risk for")
        settings = self._carry_recording.settings
        points = float(settings.futures_bump_points)
        started = time.perf_counter()
        entries = []
        for quantity, replay, engine, product, unit_delta, price, position in alive_specs:
            entries.append(
                (
                    quantity,
                    replay.measure_carry_risk(
                        product,
                        env,
                        context=context,
                        engine=engine,
                        delta_q=unit_delta,
                        points=points,
                        base_price=price,
                        position=position,
                        quantity=quantity,
                    ),
                )
            )
        if self._carry_recorder is not None:
            self._carry_recorder.cost["bucket_seconds"] = (
                self._carry_recorder.cost.get("bucket_seconds", 0.0)
                + time.perf_counter()
                - started
            )
            self._carry_recorder.cost["bucket_price_calls"] = (
                self._carry_recorder.cost.get("bucket_price_calls", 0.0)
                + sum(float(risk.price_calls) for _, risk in entries)
            )
            self._carry_recorder.cost["bucket_dates"] = (
                self._carry_recorder.cost.get("bucket_dates", 0.0) + 1.0
            )
        return aggregate_book_risk(entries)

    def _bucket_targets(self, date, risk, carried, any_alive):
        """Today's leg plan, or all-zero targets once the book is dead."""
        if not any_alive or risk is None:
            # No feasibility question to ask and no pricer to invoke: a dead
            # book closes whatever it holds, even with one eligible node.
            return None, {c: 0.0 for c in carried}
        # Opening, reopening, or a curve that gained or lost a node: a delta-limited hedge takes its whole plan that
        # day, as a single-contract hedge rolls; on other days only the delta limit trades it.
        # A quote left out for the day is not a lost node: its leg is kept.
        kept = self._kept_legs(carried)
        nodes = frozenset(risk.contracts) | frozenset(kept)
        whole_plan = not any(carried.values()) or self._eligible_contracts != nodes
        self._eligible_contracts = nodes
        fractional = HandRule(side=-math.copysign(1.0, risk.delta_q))
        rule = replace(
            fractional, whole=bool(getattr(self.strategy, "round_contracts", False)),
            down=getattr(self.strategy, "rounding", "nearest") == "down")
        try:
            targets = self.strategy.target_legs(
                buckets=risk.buckets,
                delta_q=risk.delta_q,
                spot=risk.spot,
                held_contracts=counted_holdings(carried, kept, risk.buckets, rule) if kept else carried,
                rebalance_to_plan=whole_plan,
            )
        except ValidationError as error:
            self._hedge_infeasibility = {
                "date": str(date),
                "objective": getattr(self.strategy, "objective", None),
                "correction_pair": getattr(self.strategy, "correction_pair", None),
                "eligible_contracts": list(risk.contracts),
                "cause": str(error),
            }
            raise ValidationError(
                f"bucket hedge infeasible on {date.date()}: "
                f"objective={getattr(self.strategy, 'objective', None)!r}, "
                f"eligible={list(risk.contracts)}: {error}"
            ) from error
        if kept:
            held = {contract: leg.quantity for contract, leg in kept.items()}
            targets = replace(
                targets,
                scaled={**net_of_kept_legs(targets.scaled, carried, kept, risk.buckets, fractional), **held},
                rounded={**net_of_kept_legs(targets.rounded, carried, kept, risk.buckets, rule), **held},
            )
        return targets, dict(targets.rounded)

    def _rebalance_buckets(
        self, *, date, selected, chain_rows, risk, any_alive, carried
    ):
        """Plan the WHOLE rebalance, validate it, then commit it at once.

        Nothing touches the ledger, the cost accumulator or the trade log
        until every mark, multiplier and transaction cost for every leg has
        been produced.  A cost model that raises on the second leg leaves no
        first-leg trade behind.
        """
        targets, planned = self._bucket_targets(date, risk, carried, any_alive)
        eligible = set(risk.contracts) if risk is not None else set()
        contracts = sorted(set(planned) | set(carried))

        def order_key(contract):
            row = chain_rows.get(contract)
            expiry = row["expiry_date"] if row is not None else pd.Timestamp.max
            # Retired closes first, then eligible rebalances; both by expiry.
            return (0 if contract not in eligible else 1, expiry, contract)

        plan: list[_PlannedTrade] = []
        decisions: list[dict[str, Any]] = []
        for contract in sorted(contracts, key=order_key):
            current = float(carried.get(contract, 0.0))
            target = float(planned.get(contract, 0.0))
            delta = target - current
            retired = contract not in eligible
            reason = "delta_rebalance"
            trade_type = "hedge_rebalance"
            if not any_alive:
                # A dead book has no eligible universe at all, so this test
                # comes FIRST: every leg closes because the product ended,
                # not because it left a curve nobody is looking at.
                reason = "product_terminated"
                trade_type = "hedge_close"
            elif retired:
                reason = "bucket_leg_retired"
                trade_type = "hedge_close"
            kept = any_alive and contract in self._dropped_today and current != 0.0
            if kept:
                reason, trade_type = QUOTE_DROPPED, "hedge_rebalance"
            should = abs(delta) > 1e-12 and not kept
            if should and not retired and any_alive:
                # A retired close and a terminated book both bypass the band.
                should = self.strategy.should_rebalance(current, target)
            if should and abs(delta) > 1e-12:
                row = chain_rows.get(contract)
                if row is None:
                    raise ValidationError(
                        f"no tradable mark for {contract!r} on {date.date()}; "
                        "a bucket rebalance never substitutes a stale price"
                    )
                price = float(row["futures_price"])
                multiplier = float(row["multiplier"])
                if not (price > 0.0 and multiplier > 0.0):
                    raise ValidationError(
                        f"invalid mark for {contract!r} on {date.date()}: "
                        f"price={price}, multiplier={multiplier}"
                    )
                notional = abs(delta * price * multiplier)
                cost = float(
                    self.config.transaction_cost_model.calculate_cost(
                        quantity=delta,
                        price=price,
                        notional=notional,
                        instrument_type="futures",
                        trade_type=trade_type,
                    )
                )
                if not math.isfinite(cost):
                    raise ValidationError(
                        f"transaction cost for {contract!r} is not finite: {cost}"
                    )
                plan.append(
                    _PlannedTrade(
                        date=date,
                        contract=contract,
                        quantity_delta=delta,
                        price=price,
                        multiplier=multiplier,
                        notional=notional,
                        cost=cost,
                        trade_type=trade_type,
                        reason=reason,
                    )
                )
            decisions.append(
                {
                    "date": date,
                    "active_contract": contract,
                    "current_contracts": current,
                    "target_contracts": target,
                    "trade_contracts": delta if should else 0.0,
                    "should_rebalance": bool(should),
                    "threshold_status": (
                        "outside_band" if should else "inside_band"
                    ),
                    "no_trade_reason": None if should else (QUOTE_DROPPED if kept else "inside_band"),
                    "reason": reason,
                }
            )
        self._commit_bucket_trades(plan)
        # A skipped trade still leaves a decision row, so the no-trade error
        # stays measurable against the target the policy actually planned.
        self._rebalances.extend(decisions)
        return targets

    def _record_carry_day(
        self,
        *,
        date,
        env,
        risk,
        context,
        targets,
        carried,
        chain_rows,
        alive_specs,
        net_position_gamma,
        state_row,
    ) -> None:
        """Hand the recorder explicit day data, then drain its rows.

        The pricing closure is built for TODAY only and released with the
        day: it is never serialised into a CSV and never retained across the
        fleet.  With no live product there is no closure at all, and the
        recorder writes a holdings-only row.
        """
        price_at = None
        if alive_specs and context is not None:
            price_at = _book_price_callback(alive_specs, env)
        self._carry_recorder.record_day(
            date=date,
            risk=risk,
            context=context,
            targets=targets,
            carried=carried,
            held=self.hedge_book.holdings(),
            chain_prices={
                c: float(row["futures_price"]) for c, row in chain_rows.items()
            },
            chain_multipliers={
                c: float(row["multiplier"]) for c, row in chain_rows.items()
            },
            chain_expiries={
                c: row["expiry_date"] for c, row in chain_rows.items()
            },
            # Daily product P&L is the DIFFERENCE of this cumulative field,
            # which already carries paid cash and the pending receivable; it
            # is not merely the change in product_mtm.
            product_pnl=float(state_row.get("product_pnl", float("nan"))),
            transaction_costs=float(self._transaction_costs),
            gamma=float(net_position_gamma),
            objective=getattr(self.strategy, "objective", ""),
            carry_family=(
                getattr(self.config.engine_config, "futures_curve_extrapolation", "")
                if context is not None
                else "none"
            ),
            price_at=price_at,
            dropped=tuple(self._dropped_today),
        )
        self._hedge_legs = self._carry_recorder.legs
        self._hedge_attribution = self._carry_recorder.attribution
        self._hedge_stresses = self._carry_recorder.stresses

    def _commit_bucket_trades(self, planned_trades) -> None:
        trial = self.hedge_book.copy()
        next_costs = self._transaction_costs
        rows = []
        for trade in planned_trades:
            trial.trade(
                trade.contract, trade.quantity_delta, trade.price, trade.multiplier
            )
            next_costs += trade.cost
            rows.append(trade.to_row())
        self.hedge_book = trial
        self._transaction_costs = next_costs
        self._trades.extend(rows)

    def _roll_contract(
        self,
        date: pd.Timestamp,
        selected,
        futures_slice: pd.DataFrame,
        current_contract: Optional[str],
    ) -> None:
        if self.hedge.kind == "spot":
            return
        position = self.hedge_position
        if abs(position.quantity) < 1e-12:
            return
        old_contract = position.contract or current_contract
        if old_contract is None:
            return
        old_rows = futures_slice[futures_slice["contract"] == old_contract]
        close_reason = "futures_roll"
        if old_rows.empty:
            old = selected.copy()
            old["contract"] = old_contract
            close_reason = "futures_roll_missing_old_contract"
        else:
            old = old_rows.iloc[0]
        qty = position.quantity
        self._execute_hedge_trade(
            date=date,
            selected=old,
            quantity_delta=-qty,
            trade_type="roll_close",
            reason=close_reason,
            instrument_type="futures",
        )
        self._execute_hedge_trade(
            date=date,
            selected=selected,
            quantity_delta=qty,
            trade_type="roll_open",
            reason=close_reason,
            instrument_type="futures",
        )

    def _execute_hedge_trade(
        self,
        *,
        date: pd.Timestamp,
        selected,
        quantity_delta: float,
        trade_type: str,
        reason: str,
        instrument_type: str = "futures",
    ) -> None:
        price = float(selected["futures_price"])
        multiplier = float(selected["multiplier"])
        contract = str(selected["contract"])
        notional = abs(float(quantity_delta) * price * multiplier)
        cost = self.config.transaction_cost_model.calculate_cost(
            quantity=float(quantity_delta),
            price=price,
            notional=notional,
            instrument_type=instrument_type,
            trade_type=trade_type,
        )
        self.hedge_book.trade(contract, quantity_delta, price, multiplier)
        self._transaction_costs += float(cost)
        self._trades.append(
            {
                "date": date,
                "trade_type": trade_type,
                "instrument_type": instrument_type,
                "contract": contract,
                "quantity": float(quantity_delta),
                "price": price,
                "multiplier": multiplier,
                "notional": notional,
                "transaction_cost": float(cost),
                "reason": reason,
            }
        )

    def _record_day(
        self,
        *,
        date: pd.Timestamp,
        selected,
        market: dict[str, float],
        chain_rows: Optional[dict] = None,
        carried_holdings: Optional[dict] = None,
        dividend_row=None,
        basis_yield: float,
        implied_q: float,
        pricing_q: float,
        futures_ttm: float,
        net_position_delta: float,
        net_position_gamma: float,
        book_product_mtm: float,
        book_cashflows: float,
        pre_hedge_contracts: float,
        multiplier: float,
        any_alive: bool,
        receivable_pv: float = 0.0,
    ) -> None:
        futures_price = float(selected["futures_price"])
        spot = float(market["spot"])
        chain_rows = chain_rows or {}
        # Bucket mode marks every open leg at its OWN quote; one selected
        # price must never be used to mark several contracts.
        hedge_mtm = self.hedge_book.mark_to_market(
            self._hedge_marks(selected, chain_rows)
        )
        selected_contracts = self._selected_contracts(selected)
        # book_product_mtm already only sums alive products.
        product_mtm = book_product_mtm
        # A pending terminal receivable (delayed KO settlement) is carried at
        # its discounted value in BOTH portfolio value and marked P&L — else
        # P&L would drop at observation and jump at settlement (phantom P&L).
        # Zero under T+0 settlement (golden-invariant). Identity preserved:
        # total_pnl == portfolio_value - initial_book_value.
        product_pnl = (
            product_mtm
            + receivable_pv
            + book_cashflows
            - float(self._initial_book_value or 0.0)
        )
        total_pnl = product_pnl + hedge_mtm - self._transaction_costs
        cash = book_cashflows - self._transaction_costs
        portfolio_value = product_mtm + hedge_mtm + cash + receivable_pv
        product_position_delta = float(net_position_delta)
        product_position_gamma = float(net_position_gamma)
        if self._is_bucket:
            carried = carried_holdings or {}
            pre_hedge_futures_delta = sum(
                float(carried.get(c, 0.0))
                * float(chain_rows[c]["multiplier"])
                * float(chain_rows[c]["futures_price"])
                / spot
                for c in carried
                if c in chain_rows
            )
        else:
            pre_hedge_futures_delta = float(pre_hedge_contracts) * multiplier
        if self._is_bucket:
            # The complete book's currency spot sensitivity, sum h_i m_i F_i/S.
            # It cannot be reconstructed from one selected multiplier and
            # count; the hedge_legs frame is the authoritative measurement.
            post_hedge_futures_delta = self.hedge_book.spot_delta(
                self._hedge_marks(selected, chain_rows), spot
            )
        else:
            # Unchanged single-contract approximation for the legacy rows.
            post_hedge_futures_delta = selected_contracts * multiplier
        pre_hedge_delta = product_position_delta + pre_hedge_futures_delta
        post_hedge_delta = product_position_delta + post_hedge_futures_delta
        pre_hedge_gamma = product_position_gamma
        post_hedge_gamma = product_position_gamma
        one_percent_spot_move = spot * 0.01
        pre_hedge_delta_cash_1pct = pre_hedge_delta * one_percent_spot_move
        post_hedge_delta_cash_1pct = post_hedge_delta * one_percent_spot_move
        pre_hedge_gamma_cash_1pct = pre_hedge_gamma * spot**2 / 100.0
        post_hedge_gamma_cash_1pct = post_hedge_gamma * spot**2 / 100.0

        # Book-level aggregates: alive=ANY product alive (hedge-control field);
        # knocked_out/matured=ALL products in that terminal state (book is only
        # fully exited when every leg has terminated).
        knocked_in = any(r.lifecycle.knocked_in for r in self._live_replays())
        knocked_out = all(r.lifecycle.knocked_out for r in self._replays)
        matured = all(r.lifecycle.matured for r in self._replays)

        self._states.append(
            {
                "date": date,
                "portfolio_value": portfolio_value,
                "product_mtm": product_mtm,
                "hedge_mtm": hedge_mtm,
                "cash": cash,
                "cashflows": book_cashflows,
                "transaction_costs": self._transaction_costs,
                "product_pnl": product_pnl,
                "hedge_pnl": hedge_mtm,
                "total_pnl": total_pnl,
                "spot": market["spot"],
                "volatility": market["volatility"],
                "rate": market["rate"],
                "basis_yield": basis_yield,
                "implied_q": implied_q,
                "pricing_q": pricing_q,
                "active_contract": str(selected["contract"]),
                "futures_price": futures_price,
                "futures_ttm": futures_ttm,
                "futures_multiplier": multiplier,
                "futures_contracts": selected_contracts,
                "alive": any_alive,
                "knocked_in": knocked_in,
                "knocked_out": knocked_out,
                "matured": matured,
                # Settlement decomposition (appended so the schema prefix is
                # stable): product_mtm keeps its historical contingent-only
                # meaning; the receivable rides in product_pnl/portfolio_value.
                "contingent_product_mtm": book_product_mtm,
                "pending_receivable_pv": receivable_pv,
                "paid_cash": book_cashflows,
                # Appended last, matching STATE_COLUMNS: the contract the flat
                # carry was inverted from (== active_contract by default).
                "dividend_contract": str(
                    (dividend_row if dividend_row is not None else selected)["contract"]
                ),
            }
        )
        if self._leg_books:
            # trade mode with cash legs: the leg share of paid_cash / pending_receivable_pv (spec 2026-10-23 D9)
            self._states[-1]["leg_paid_cash"] = self.leg_paid_cash
            self._states[-1]["leg_receivable_pv"] = self.leg_receivable_pv
            self._states[-1]["leg_delta"] = self.leg_delta
            self._states[-1]["leg_gamma"] = self.leg_gamma
        self._greeks.append(
            {
                "date": date,
                "delta": product_position_delta,
                "gamma": product_position_gamma,
                "product_position_delta": product_position_delta,
                "product_position_gamma": product_position_gamma,
                "pre_hedge_contracts": float(pre_hedge_contracts),
                "post_hedge_contracts": selected_contracts,
                "futures_multiplier": multiplier,
                "pre_hedge_futures_delta": pre_hedge_futures_delta,
                "post_hedge_futures_delta": post_hedge_futures_delta,
                "pre_hedge_delta": pre_hedge_delta,
                "post_hedge_delta": post_hedge_delta,
                "pre_hedge_gamma": pre_hedge_gamma,
                "post_hedge_gamma": post_hedge_gamma,
                "pre_hedge_delta_cash_1pct": pre_hedge_delta_cash_1pct,
                "post_hedge_delta_cash_1pct": post_hedge_delta_cash_1pct,
                "pre_hedge_gamma_cash_1pct": pre_hedge_gamma_cash_1pct,
                "post_hedge_gamma_cash_1pct": post_hedge_gamma_cash_1pct,
                "delta_cash_1pct": post_hedge_delta_cash_1pct,
                "gamma_cash_1pct": post_hedge_gamma_cash_1pct,
            }
        )


# Compatible alias (canonical name above).
BookAutocallableBacktestEngine = ReplayBacktestEngine
