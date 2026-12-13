"""The vectorised daily loop (spec 4.3, 8).

One pass over the calendar, every per-path quantity an array.  The order of
operations inside a day, the accounting identity and the hedge rule are
``ReplayBacktestEngine``'s; the conformance oracle checks that claim on a
real path.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from quantark.asset.equity.lifecycle import AutocallableLifecycleTracker, tracker_for
from quantark.asset.equity.lifecycle.ko_reset import KOResetCalendarSchedule
from quantark.asset.equity.lifecycle.state import AutocallableLifecycleState
from quantark.asset.equity.product.option.ki_termination_snowball_option import KnockInTerminationSnowballOption
from quantark.backtest.replay.market import derive_implied_dividend_yield
from quantark.param import FlatRateCurve, FlatVolSurface, SpotQuote
from quantark.priceenv import PricingEnvironment
from quantark.util.exceptions import ValidationError
from quantark.util.numerical import is_zero

from .carry import day_chain
from .config import EnsembleConfig
from .dividends import dividend_yield_for_day
from .hedge import (
    POSITION_EPS,
    VectorHedgeLedger,
    day_active_contract,
    should_rebalance_vector,
    target_contracts_vector,
)
from .ko_reset_lifecycle import KOResetVectorLifecycle
from .lifecycle import LifecycleRecord, VectorLifecycle, receivable_pv
from .paths.market_path import MarketPath
from .pricing.base import DayStates, GateFailure, GateReport, GateScale, row_keys, state_row
from .pricing.cache import LIBRARY_VERSION, StateCache
from .pricing.repricing import RepricingPricer
from .pricing.surface import LifeSurfacePricer
from .results import (  # noqa: F401  (re-exported: plan 1-3 callers import them from here)
    BOOL_COLUMNS,
    EVENT_COLUMNS,
    FLOAT_COLUMNS,
    TRADE_COLUMNS,
    EnsembleResults,
    StateCube,
)

class EnsembleBacktestEngine:
    """Runs a book of snowballs over a batch of simulated paths."""

    def __init__(self, config: EnsembleConfig) -> None:
        self.config = config
        self.quantities = config.quantities

    def run(self, paths: MarketPath) -> EnsembleResults:
        """Walk the calendar once over every path in ``paths``."""
        cfg = self.config
        started = time.perf_counter()
        n_paths, n_days = paths.n_paths, paths.n_days
        dates = paths.dates
        multiplier = float(cfg.hedge.multiplier)

        cache = StateCache(cfg.pricing.cache)
        pricers = self._make_pricers(cache, dates)
        gate_reports: List[GateReport] = []
        schedule_env = self._schedule_env(dates[0])
        trackers = [self._tracker(bp, dates[0]) for bp in cfg.products]
        for tracker in trackers:
            tracker.retire_if_matured_before_run(schedule_env)     # warns once for a contract matured before the run
        schedules = [tracker.resolve_calendar_schedule(dates, schedule_env) for tracker in trackers]
        self._matured = [bool(s.matured_before_run) for s in schedules]
        self._check_calendar(schedules, n_days)

        lifecycle_cls = (KOResetVectorLifecycle if any(isinstance(s, KOResetCalendarSchedule) for s in schedules)
                         else VectorLifecycle)
        lifecycle = lifecycle_cls(schedules, self.quantities, n_paths=n_paths)
        self._rebased = [bool(getattr(s, "rebased", False)) for s in schedules]
        ledger = VectorHedgeLedger(n_paths)
        cube = StateCube(dates, n_paths)
        trades: List[Dict[str, Any]] = []
        events: List[LifecycleRecord] = []
        costs = np.zeros(n_paths)
        initial_book_value: Optional[np.ndarray] = None
        settled_day = np.full(n_paths, -1, dtype=np.int64)
        current_contract: Optional[str] = None
        dividend_builds = 0
        last_executed = n_days - 1

        for d in range(n_days):
            day = pd.Timestamp(dates[d])
            spot, vol, rate = paths.spot[:, d], paths.atm_vol[:, d], paths.rate[:, d]

            chain = day_chain(paths, d, multiplier=multiplier)
            code, column = day_active_contract(chain, cfg.hedge.roll_policy, current_contract)
            futures_price = chain.prices[:, column]
            if current_contract is not None and code != current_contract:
                self._roll(ledger, chain, code, column, current_contract, d, day, trades, costs)
            current_contract = code
            cube.active_contract.append(code)

            env_key, div_yield, basis, implied_q, builds = self._day_market(
                paths, d, chain, column, code, rate
            )
            dividend_builds += builds
            q_T = self._pricing_q(pricers[0], day, div_yield, implied_q, rate)

            if d == 0:
                # Day 0's states are gated BEFORE the run prices anything:
                # a provider that cannot hold its budget at the start state
                # fails the cell up front, not after a day of work.
                everyone = np.arange(n_paths)
                for bp, pricer, matured in zip(cfg.products, pricers, self._matured):
                    if matured:
                        continue                # never priced: zero value on every day
                    states = self._states_for(day, d, everyone, np.zeros(n_paths, dtype=bool),
                                              spot, vol, rate, q_T, div_yield, basis, env_key, initial=True)
                    gate_reports.append(pricer.verify(
                        [state_row(states, n) for n in range(len(states))],
                        cfg.pricing.gate, self._gate_scale(bp),
                    ))
                    # ... and against states the run may never visit. Whether
                    # a path ever comes to rest beside the knock-in is luck;
                    # a risk tool has to hold its budget there regardless.
                    if hasattr(pricer, "barrier_stress_cases"):
                        designed = pricer.barrier_stress_cases(
                            vol=float(vol[0]), rate=float(rate[0]), q=float(q_T[0]))
                        if designed:
                            gate_reports.append(pricer.verify_stress(
                                designed, cfg.pricing.gate, self._gate_scale(bp)))
                if not all(r.passed for r in gate_reports):
                    raise GateFailure(GateReport.combine(gate_reports))

            if initial_book_value is None:
                initial_book_value = self._initial_book_value(
                    pricers, day, d, spot, vol, rate, q_T, div_yield, basis, env_key
                )

            events += lifecycle.step(
                d, spot,
                lambda p, idx, ki, tenors=None, day=day, spot=spot, vol=vol, rate=rate,
                       div_yield=div_yield, basis=basis: self._payoffs(
                    pricers[p], day, idx, ki, spot, vol, rate, div_yield, basis, tenors=tenors
                ),
            )

            product_mtm, net_delta, net_gamma = self._price_book(
                pricers, lifecycle, day, d, spot, vol, rate, q_T, div_yield, basis, env_key
            )
            receivable = self._receivable_pv(lifecycle, rate, d, schedules)
            cashflows = lifecycle.realized.sum(axis=0)
            flags = lifecycle.book_flags()

            pre_hedge = ledger.quantity.copy()
            self._rebalance(ledger, net_delta, flags["alive"], futures_price, code,
                            multiplier, d, day, trades, costs)

            hedge_mtm = ledger.mark_to_market(futures_price)
            product_pnl = product_mtm + receivable + cashflows - initial_book_value
            total_pnl = product_pnl + hedge_mtm - costs
            cash = cashflows - costs
            portfolio_value = product_mtm + hedge_mtm + cash + receivable

            self._record(
                cube, d, spot=spot, vol=vol, rate=rate, q_T=q_T, implied_q=implied_q, basis=basis,
                futures_price=futures_price, pre_hedge=pre_hedge, contracts=ledger.quantity,
                product_mtm=product_mtm, receivable=receivable, cashflows=cashflows, costs=costs,
                product_pnl=product_pnl, hedge_mtm=hedge_mtm, total_pnl=total_pnl, cash=cash,
                portfolio_value=portfolio_value, delta=net_delta, gamma=net_gamma, flags=flags,
            )

            newly = flags["settled"] & (settled_day < 0)
            settled_day[newly] = d
            last_executed = d
            if flags["settled"].all():
                cube.freeze_from(d)
                break

        gate_reports += [
            pricer.verify(pricer.sample_visited(), cfg.pricing.gate, self._gate_scale(bp))
            for bp, pricer in zip(cfg.products, pricers)
        ]
        gate = GateReport.combine(gate_reports)
        if not gate.passed:
            raise GateFailure(gate)
        cache.flush()

        last_day = np.where(settled_day >= 0, settled_day, last_executed)
        manifest = self._manifest(paths, pricers, cache, dividend_builds, lifecycle, started,
                                  days_run=last_executed + 1, gate=gate)
        return EnsembleResults(cube=cube, trades=trades, events=events, manifest=manifest,
                               last_day=last_day, initial_book_value=initial_book_value)

    # -- setup ---------------------------------------------------------

    def _make_pricers(self, cache: StateCache, dates: pd.DatetimeIndex) -> List[Any]:
        """One provider per product, of the kind ``config.pricing`` names."""
        cfg = self.config
        out: List[Any] = []
        for bp in cfg.products:
            if cfg.pricing.provider == "life_surface":
                out.append(LifeSurfacePricer(
                    bp.product, engine_config=cfg.engine_config, start_date=dates[0], dates=dates,
                    underlying=cfg.underlying, vol_step=cfg.pricing.vol_step, q_step=cfg.pricing.q_step,
                    surface_cache_bytes=cfg.pricing.surface_cache_bytes, gate=cfg.pricing.gate,
                    delta_bump_size=cfg.delta_bump_size, gamma_bump_size=cfg.gamma_bump_size,
                    cache=cache,
                ))
            else:
                out.append(RepricingPricer(
                    bp.product, engine_config=cfg.engine_config, start_date=dates[0], underlying=cfg.underlying,
                    dates=dates,
                    cache=cache, delta_bump_size=cfg.delta_bump_size, gamma_bump_size=cfg.gamma_bump_size,
                    spot_step=cfg.pricing.spot_step, vol_step=cfg.pricing.vol_step, q_step=cfg.pricing.q_step,
                    gate=cfg.pricing.gate,
                ))
        return out

    def _gate_scale(self, bp) -> GateScale:
        """bp of the product's unit notional; hands of the hedge per unit delta."""
        product = bp.product
        return GateScale(
            unit_notional=float(product.initial_price) * float(getattr(product, "contract_multiplier", 1.0)),
            hands_per_unit_delta=abs(float(bp.quantity)) / float(self.config.hedge.multiplier),
        )

    def _tracker(self, bp, start_date) -> AutocallableLifecycleTracker:
        return tracker_for(
            bp.product, quantity=float(bp.quantity), has_lifecycle=True,
            lifecycle=AutocallableLifecycleState(), start_date=start_date,
        )

    def _schedule_env(self, day) -> PricingEnvironment:
        """A throwaway environment carrying only the date, for schedule work."""
        return PricingEnvironment(
            spot_quote=SpotQuote(spot=1.0, asset_name=self.config.underlying),
            vol_surface=FlatVolSurface(volatility=0.2), rate_curve=FlatRateCurve(rate=0.0),
            valuation_date=pd.Timestamp(day).to_pydatetime(),
        )

    def _check_calendar(self, schedules, n_days: int) -> None:
        short = [schedule for schedule in schedules if schedule.terminal_settlement_day < 0
                 or (schedule.ki_settlement_day is not None
                     and np.any((schedule.ki_due_day >= 0) & (schedule.ki_settlement_day < 0)))]
        if short and not self.config.allow_data_end:
            raise ValidationError(
                f"the path calendar of {n_days} days ends before {len(short)} product(s) "
                "settle; extend the paths or set allow_data_end=True"
            )

    # -- the day's market ----------------------------------------------

    def _day_market(self, paths, d, chain, column, code, rate):
        """Dividend object, basis and legacy scalar yield per distinct state.

        Mathematically none of the three depends on spot: the chain is
        ``F_j = S exp(B_j)`` and every consumer takes the ratio ``F_j / S``.
        Bitwise they do -- ``calculate_basis_yield`` evaluates ``(F - S) / S``
        and the curve inverts ``ln(F_j / S)``, neither of which reduces to
        ``exp(B_j) - 1`` exactly -- and a one-ulp difference in ``q`` moves a
        PDE price by ~1e-11, which the oracle sees.  So the key that
        identifies the environment carries the spot too: one build serves
        every path with the same ``(rate, spot, carry row)`` (all of them on
        day 0; each on its own afterwards), never a path with another spot.
        """
        n_paths = paths.n_paths
        # The active contract is in the key because ``dividend_yield_for_day``
        # inverts THAT contract: two cells whose roll policies differ price
        # different dividends off one market row, and a shared disk cache
        # would otherwise serve one cell's states to the other.
        env_key = row_keys(np.column_stack([rate, paths.spot[:, d], paths.carry[:, d, :]]),
                           salt=str(code).encode())
        div_yield: List[Any] = [None] * n_paths
        basis = np.zeros(n_paths)
        implied_q = np.zeros(n_paths)
        tenor = float(chain.tenors[column])
        if tenor <= 0.0:
            # The roll policy only ever selects a contract with expiry after
            # the day, so this cannot happen; fail closed rather than divide.
            raise ValidationError(
                f"active contract {code} has no time to expiry on {chain.date.date()}"
            )
        builds = 0
        for first in np.unique(env_key, return_index=True)[1]:
            i = int(first)
            same = env_key == env_key[i]
            div = dividend_yield_for_day(
                chain, i, spot=float(paths.spot[i, d]), rate=float(rate[i]),
                engine_config=self.config.engine_config, active_contract=code,
                curve_tenors=paths.tenor_grid, curve_carry=paths.carry[i, d, :],
            )
            for j in np.flatnonzero(same):
                div_yield[int(j)] = div
            # The replay's own arithmetic (``ProductReplay.build_env``), so
            # the recorded basis and implied_q agree with it bit for bit.
            b, q = derive_implied_dividend_yield(
                rate=float(rate[i]), spot=float(paths.spot[i, d]),
                futures_price=float(chain.prices[i, column]), time_to_maturity=tenor,
            )
            basis[same] = b
            implied_q[same] = q
            builds += 1
        return env_key, tuple(div_yield), basis, implied_q, builds

    def _pricing_q(self, pricer, day, div_yield, implied_q, rate) -> np.ndarray:
        """The scalar the cube records, per ``ProductReplay.recorded_pricing_q``.

        A legacy channel records the flat yield the pricer received; a term
        source has no single number, so the row carries the zero yield at
        the first product's remaining maturity -- the dividend view under the
        path's own flat rate (the rate the day env prices with).
        """
        source = getattr(self.config.engine_config, "dividend_source", None)
        if source not in ("futures_curve", "surface_forwards"):
            return implied_q.copy()
        probe = self._schedule_env(day)
        try:
            product = pricer.aged_product(day, knocked_in=False)
            remaining = float(product.get_maturity(probe))
        except ValidationError:
            remaining = 1e-8      # on/after a date-based maturity: the replay's shortest pillar
        else:
            if is_zero(remaining) and getattr(product, "exercise_date", None) is not None:
                remaining = 1e-8  # ON it (0.0 since 2026-10-09, it used to raise): the same pillar, readout unchanged
        return np.array([float(div.dividend_yield(remaining, FlatRateCurve(rate=float(r))))
                         for div, r in zip(div_yield, rate)])

    # -- pricing -------------------------------------------------------

    def _states_for(self, day, d, idx, knocked_in, spot, vol, rate, q_T, div_yield, basis, env_key,
                    initial=False, knock_in_day=None):
        return DayStates(
            day_index=d, date=day, path_index=idx, spot=spot[idx], vol=vol[idx], rate=rate[idx],
            q_T=q_T[idx], div_yield=tuple(div_yield[int(i)] for i in idx),
            basis_yield=basis[idx], env_key=env_key[idx], knocked_in=knocked_in,
            initial=initial, knock_in_day=knock_in_day,
        )

    def _initial_book_value(self, pricers, day, d, spot, vol, rate, q_T, div_yield, basis, env_key):
        """Day 0's book value, priced BEFORE any lifecycle event, like the replay.

        A ``ReplayProduct`` that states an ``initial_price`` uses it (that is
        how a paired study books the traded price); otherwise the day-0 PV
        stands in, with no knock-in, because nothing has happened yet.
        """
        total = np.zeros(spot.size)
        everyone = np.arange(spot.size)
        for bp, quantity, pricer, matured in zip(self.config.products, self.quantities, pricers, self._matured):
            if matured:
                continue                        # matured before the run: zero value (user ruling 2026-10-09)
            if bp.initial_price is not None:
                total += float(quantity) * float(bp.initial_price)
                continue
            # before the first close: a record due today is still pending (spec 2026-10-08 4a)
            states = self._states_for(day, d, everyone, np.zeros(spot.size, dtype=bool),
                                      spot, vol, rate, q_T, div_yield, basis, env_key, initial=True)
            pv, _, _ = pricer.price_day(states)
            total += float(quantity) * pv
        return total

    def _price_book(self, pricers, lifecycle, day, d, spot, vol, rate, q_T, div_yield, basis, env_key):
        """Mark every alive product-path; a dead one contributes nothing."""
        n_paths = spot.size
        product_mtm = np.zeros(n_paths)
        net_delta = np.zeros(n_paths)
        net_gamma = np.zeros(n_paths)
        for p, pricer in enumerate(pricers):
            idx = np.flatnonzero(lifecycle.alive[p])
            if idx.size == 0:
                continue
            # a knocked-in REBASED path prices the contract its knock-in day made (spec 2026-10-08 6)
            knock_in_day = lifecycle.knock_in_day[p][idx] if self._rebased[p] else None
            states = self._states_for(day, d, idx, lifecycle.knocked_in[p][idx], spot, vol, rate,
                                      q_T, div_yield, basis, env_key, knock_in_day=knock_in_day)
            pv, delta, gamma = pricer.price_day(states)
            quantity = float(self.quantities[p])
            product_mtm[idx] += quantity * pv
            net_delta[idx] += quantity * delta
            net_gamma[idx] += quantity * gamma
        return product_mtm, net_delta, net_gamma

    def _payoffs(self, pricer, day, idx, knocked_in, spot, vol, rate, div_yield, basis, tenors=None):
        """``product.get_payoff`` per path, each in its own environment.

        A KO-reset (``tenors`` given) pays V0 on schedule 1's tenor or V1 on the path's knocked-in tenor, on the
        snapped contract, as its tracker books them.
        """
        if tenors is not None:
            return self._ko_reset_payoffs(pricer.product, day, idx, knocked_in, spot, vol, rate, div_yield,
                                          basis, tenors)
        product = pricer.aged_product(day, knocked_in=False)
        out = np.empty(idx.size)
        for n, i in enumerate(idx):
            i = int(i)
            env = PricingEnvironment(
                spot_quote=SpotQuote(spot=float(spot[i]), asset_name=self.config.underlying),
                vol_surface=FlatVolSurface(volatility=float(vol[i])),
                rate_curve=FlatRateCurve(rate=float(rate[i])),
                div_yield=div_yield[i],
                valuation_date=pd.Timestamp(day).to_pydatetime(),
            )
            if knocked_in[n] and isinstance(pricer.product, KnockInTerminationSnowballOption):
                out[n] = pricer.product.get_knock_in_settlement(float(spot[i]), env)
            else:
                out[n] = float(product.get_payoff(float(spot[i]), env, knocked_in=bool(knocked_in[n])))
        return out

    def _ko_reset_payoffs(self, product, day, idx, knocked_in, spot, vol, rate, div_yield, basis, tenors):
        out = np.empty(idx.size)
        for n, i in enumerate(idx):
            i = int(i)
            env = PricingEnvironment(
                spot_quote=SpotQuote(spot=float(spot[i]), asset_name=self.config.underlying),
                vol_surface=FlatVolSurface(volatility=float(vol[i])),
                rate_curve=FlatRateCurve(rate=float(rate[i])),
                div_yield=div_yield[i],
                valuation_date=pd.Timestamp(day).to_pydatetime(),
            )
            pay = product.get_maturity_payoff_v1 if bool(knocked_in[n]) else product.get_maturity_payoff_v0
            tenor = float(tenors[n])
            # NaN: the contract reads no tenor (not annualized); every annualized leg carries a resolved one
            out[n] = float(pay(float(spot[i]), env, contract_tenor=None if np.isnan(tenor) else tenor))
        return out

    def _receivable_pv(self, lifecycle, rate, d, schedules) -> np.ndarray:
        """``ProductReplay.pending_receivable_pv`` per path, both clocks (see ``receivable_pv``)."""
        return receivable_pv(lifecycle, rate, d)

    def _rebalance(self, ledger, net_delta, any_alive, futures_price, code, multiplier,
                   d, day, trades, costs) -> None:
        """Target the book delta while alive; close out once it is dead."""
        strategy = self.config.strategy
        target = np.where(any_alive, target_contracts_vector(strategy, net_delta, multiplier), 0.0)
        should = np.where(
            any_alive,
            should_rebalance_vector(strategy, ledger.quantity, target),
            np.abs(ledger.quantity) > POSITION_EPS,
        )
        trade_size = np.where(should, target - ledger.quantity, 0.0)
        trade_size[np.abs(trade_size) <= POSITION_EPS] = 0.0
        if not np.any(trade_size):
            return
        trade_type = np.where(any_alive, "hedge_rebalance", "hedge_close")
        reason = np.where(any_alive, "delta_rebalance", "product_terminated")
        self._execute(ledger, trade_size, futures_price, code, multiplier, d, day,
                      trade_type, reason, trades, costs)

    def _roll(self, ledger, chain, code, column, old_contract, d, day, trades, costs) -> None:
        """Close the old lane and reopen in the new contract, both legs costed."""
        qty = ledger.quantity.copy()
        if not np.any(np.abs(qty) > POSITION_EPS):
            return
        if old_contract in chain.contracts:
            old_price = chain.prices[:, chain.contracts.index(old_contract)]
            reason = "futures_roll"
        else:
            # The replay closes at the NEW contract's price when the old one
            # is no longer listed, and records that in the reason.
            old_price = chain.prices[:, column]
            reason = "futures_roll_missing_old_contract"
        reasons = np.full(qty.size, reason)
        self._execute(ledger, -qty, old_price, old_contract, chain.multiplier, d, day,
                      np.full(qty.size, "roll_close"), reasons, trades, costs)
        self._execute(ledger, qty, chain.prices[:, column], code, chain.multiplier, d, day,
                      np.full(qty.size, "roll_open"), reasons, trades, costs)

    def _execute(self, ledger, quantity_delta, price, contract, multiplier, d, day,
                 trade_type, reason, trades, costs) -> None:
        """Book a per-path trade and its cost, one log row per trading path."""
        for i in np.flatnonzero(np.abs(quantity_delta) > POSITION_EPS):
            i = int(i)
            qty, px = float(quantity_delta[i]), float(price[i])
            notional = abs(qty * px * float(multiplier))
            cost = float(self.config.transaction_cost_model.calculate_cost(
                quantity=qty, price=px, notional=notional,
                instrument_type="futures", trade_type=str(trade_type[i]),
            ))
            costs[i] += cost
            trades.append({
                "path": i, "day": d, "date": day, "trade_type": str(trade_type[i]),
                "contract": contract, "quantity": qty, "price": px,
                "multiplier": float(multiplier), "notional": notional,
                "transaction_cost": cost, "reason": str(reason[i]),
            })
        ledger.trade(quantity_delta, price, contract, multiplier)

    # -- recording -----------------------------------------------------

    def _record(self, cube, d, *, spot, vol, rate, q_T, implied_q, basis, futures_price,
                pre_hedge, contracts, product_mtm, receivable, cashflows, costs, product_pnl,
                hedge_mtm, total_pnl, cash, portfolio_value, delta, gamma, flags) -> None:
        """Write the day's column of the state cube."""
        columns = {
            "portfolio_value": portfolio_value, "product_mtm": product_mtm, "hedge_mtm": hedge_mtm,
            "cash": cash, "cashflows": cashflows, "transaction_costs": costs,
            "product_pnl": product_pnl, "hedge_pnl": hedge_mtm, "total_pnl": total_pnl,
            "spot": spot, "volatility": vol, "rate": rate, "pricing_q": q_T,
            "implied_q": implied_q, "basis_yield": basis, "futures_price": futures_price,
            "futures_contracts": contracts, "pre_hedge_contracts": pre_hedge,
            "delta": delta, "gamma": gamma, "pending_receivable_pv": receivable,
        }
        for name, values in columns.items():
            getattr(cube, name)[:, d] = values
        for name in BOOL_COLUMNS:
            getattr(cube, name)[:, d] = flags[name]

    def _manifest(self, paths, pricers, cache, dividend_builds, lifecycle, started, days_run, gate):
        return {
            "path_fingerprint": paths.fingerprint(),
            "days_run": int(days_run),
            "path_meta": dict(paths.meta),
            "engine_fingerprint": pricers[0].fingerprint(),
            "product_fingerprints": [p.product_fingerprint for p in pricers],
            "ki_termination_products": [index for index, schedule in enumerate(lifecycle.schedules)
                                        if schedule.ki_settlement_day is not None],
            "provider": self.config.pricing.provider,
            "mode": self.config.pricing.mode,
            "gate": gate.as_dict(),
            "engine_calls": sum(p.stats()["engine_calls"] for p in pricers),
            "solves": sum(int(p.stats().get("solves", 0)) for p in pricers),
            "surface_cache": [p.stats()["surface_cache"] for p in pricers if "surface_cache" in p.stats()],
            "cache": cache.stats().as_dict(),
            "dividend_builds": dividend_builds,
            "data_end_paths": int(np.count_nonzero(~lifecycle.settled.all(axis=0))),
            "underlying": self.config.underlying,
            "seconds": time.perf_counter() - started,
            "metadata": dict(self.config.metadata),
            "library_version": LIBRARY_VERSION,
            "book_notional": self._book_notional(),
        }

    def _book_notional(self) -> float:
        """``sum |quantity| * initial_price * contract_multiplier`` over the book (the summary's bp base)."""
        return float(sum(
            abs(float(bp.quantity)) * float(bp.product.initial_price)
            * float(getattr(bp.product, "contract_multiplier", 1.0))
            for bp in self.config.products
        ))
