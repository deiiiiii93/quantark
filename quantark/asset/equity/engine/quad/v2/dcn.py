"""QUAD V2 for the digital-coupon autocallable (``DCNOption``): the contract compiler and the engine.

The contract is two states on the DCN's own daily grid (``build_dcn_grid_context``), never knocked in and knocked in.
At each date, in the path kernel's order (``engine/mc/dcn_payoff.py``):

* knock-in: a close at or below the knock-in level moves the note to the knocked-in state for good;
* knock-out (either state): a close at or above the knock-out level pays the knock-out coupon and ends the note;
* fixed coupon: paid when not knocked out, NOT knocked in (today's knock-in included) and at or above the coupon level;
* the final date: a knocked-in survivor pays ``(N / S0) x participation x max(K_loss - S, 0)``.

Between dates the shared V2 core integrates the exact Gaussian log increment, so the price carries no time-step or
sampling error, only the quadrature's.

The row observed at the valuation instant is decided at the spot before the recursion and is never one of its events
(``dcn_valuation``, the DCN PDE's rule): a knock-out today or the final row is settled cash, a knock-in today picks the
starting state, a coupon today is added as cash. Greeks therefore differentiate the continuation and never bump the
spot across a barrier observed today.

Flat and term-structure volatility only, as every V2 engine (a smile or a local-vol surface is refused).
"""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass, replace
from typing import Optional

import numpy as np

from quantark.asset.equity.engine.dcn_statistics import (
    DCNRows,
    dcn_statistics,
    decided_row_statistics,
    terminated_dcn_statistics,
)
from quantark.asset.equity.engine.dcn_valuation import (
    DCNStateValuation,
    DCNValuationRow,
    bind_dcn_fold,
    folded_row_cash,
    observe_valuation_row,
    refuse_terminal_fold,
    resolve_dcn_lifecycle_state,
    settled_row_delta,
)
from quantark.asset.equity.engine.event_stats import ReceivablesTable
from quantark.asset.equity.engine.settlement_support import validate_settlement_capability
from quantark.asset.equity.product.option.dcn_grid import DCNGridContext, build_dcn_grid_context
from quantark.asset.equity.product.option.dcn_option import DCNOption
from quantark.priceenv.term_sampling import make_df_fn
from quantark.util.exceptions import NumericalError, ValidationError

from .adjoint import forward_pass
from .context import price_channel
from .contract import Action, CompiledContract, Event
from .engine import AutocallableQuadEngineV2

__all__ = ["DCNQuadEngineV2", "compile_dcn_contract"]

#: the two states, never knocked in and knocked in (the names the forward pass reads)
_STATES = ("alive:0", "ki:0")
_COMPONENTS = ("total", "ko", "coupon", "terminal")
#: a statistics context: one column per kind of outcome, split per date by the forward pass
_STATISTICS = ("total", "ko_probability:rows", "coupon_probability:rows", "terminal_alive_probability",
               "terminal_ki_probability", "terminal_ki_cash")


@dataclass(frozen=True)
class _Decided:
    """A DCN at the valuation instant: its grid, today's row and its lifecycle state."""

    product: DCNOption                     # the priced view (post-close under ``event_phase="after"``)
    ctx: Optional[DCNGridContext]          # None for a terminal lifecycle state: no grid is needed
    row: Optional[DCNValuationRow]
    state: Optional[DCNStateValuation]

    @property
    def terminated(self) -> bool:
        return self.state is not None and self.state.terminal

    @property
    def settled(self) -> bool:
        """Nothing is left to integrate: a terminal lifecycle state, or today's row ends the contract."""
        return self.terminated or (self.row is not None and self.row.ends_contract)

    @property
    def cash(self) -> float:
        """Signed PV of cash decided at or before the valuation: receivables and today's row."""
        pending = 0.0 if self.state is None else self.state.pending_pv
        return float(pending) + (0.0 if self.row is None or self.terminated else self.row.pv)

    def starts_knocked_in(self, spot: float) -> bool:
        return bool(self.product.knocked_in_at_valuation) or (
            self.ctx.valuation_monitored and spot <= self.product.ki_barrier)

    def receivables(self) -> ReceivablesTable:
        if self.state is None:
            return ReceivablesTable.empty()
        return self.state.receivables_table(self.product.schedule.valuation_date)


def _phase_view(product: DCNOption, event_phase: str) -> DCNOption:
    """``event_phase="after"``: the schedule's own post-close view (``DCNSchedule.without_observed_through``)."""
    if event_phase not in {"before", "after"}:
        raise ValidationError("event_phase must be before or after")
    if event_phase == "before":
        return product
    if product.event_times is not None:
        raise ValidationError("a DCN placed by explicit event_times has no event_phase='after' view: pass the "
                              "post-close product")
    view = copy(product)
    view.schedule = product.schedule.without_observed_through(product.schedule.valuation_date)
    return view


def compile_dcn_contract(product, env, params, *, ctx=None, knocked_in=False, components=False, fold=None):
    """The DCN's events after the valuation instant as V2 state maps.

    Args:
        ctx: the product's grid context on ``env`` (built when omitted).
        knocked_in: the state the recursion starts from (today's knock-in test included).
        components: ``False`` the price alone; ``True`` its knock-out, coupon and terminal parts; ``"events"`` the
            statistics columns (undiscounted-to-valuation unit claims, buyer view).
        fold: a bound ``DCNFoldCash`` (buyer-view cash per event), or ``None``.
    """
    ctx = build_dcn_grid_context(product, env) if ctx is None else ctx
    times = [float(t) for t in ctx.times[1:]]
    if len(times) > params.max_events:
        raise NumericalError("QUAD V2 event count exceeds max_events")
    if params.event_time_tolerance > 0 and np.any(np.diff(ctx.times) <= params.event_time_tolerance):
        # TODO(owner): merge near-coincident DCN dates under the tolerance, as the snowball compiler does
        raise ValidationError("event_time_tolerance would merge two DCN observation dates; a DCN decides each instant "
                              "of its environment's clock on its own")
    statistics = components == "events"
    channels = _STATISTICS if statistics else _COMPONENTS if components else _COMPONENTS[:1]
    column = {name: i for i, name in enumerate(channels)}
    zeros = (0.0,) * len(channels)
    df, sign = make_df_fn(env), float(product.direction_sign)
    part, notional = product.participation, product.notional
    ko_cash = part * product.ko_coupon_rate * ctx.ko_accruals * notional
    coupon_cash = part * product.coupon_rate * ctx.coupon_accruals * notional
    if fold is not None:
        ko_cash = ko_cash + fold.ko
    units = part * notional / product.initial_price
    log_ki, log_ko, log_coupon, log_loss = (
        float(np.log(level)) for level in (product.ki_barrier, product.ko_barrier, product.coupon_barrier,
                                           product.k_loss))
    row_at = {int(col): j for j, col in enumerate(ctx.obs_cols)}
    last = len(ctx.times) - 1

    def amounts(**values):
        out = list(zeros)
        for name, value in values.items():
            if name in column:
                out[column[name]] = float(value)
        return tuple(out)

    def action(state, x, col):
        """The date's rule for ``state`` at log spot ``x``."""
        hit = state == 1 or x <= log_ki
        j, t = row_at.get(col), float(ctx.times[col])
        unit = 1.0 / float(df(t))
        if j is not None and ctx.obs_is_ko[j] and x >= log_ko:
            cash = sign * ko_cash[j] * float(df(ctx.ko_pay_times[j])) * unit
            return Action(cash=amounts(total=cash, ko=cash, **{"ko_probability:rows": unit}), asset=zeros)
        paid = coupon_unit = 0.0
        if j is not None and ctx.obs_is_coupon[j] and not hit and x >= log_coupon:
            paid = sign * coupon_cash[j] * float(df(ctx.coupon_pay_times[j])) * unit
            coupon_unit = unit
        coupon = {"coupon": paid, "coupon_probability:rows": coupon_unit}
        if col < last:
            return Action(terms=((int(hit), 1.0),), cash=amounts(total=paid, **coupon), asset=zeros)
        settle = float(df(ctx.loss_pay_time)) * unit
        in_loss = hit and x < log_loss
        loss, slope = (-units * product.k_loss * settle, units * settle) if in_loss else (0.0, 0.0)
        folded = 0.0 if fold is None else (fold.ki if hit else fold.no_ki) * settle
        return Action(
            cash=amounts(total=paid + sign * (loss + folded), terminal=sign * (loss + folded), terminal_ki_cash=loss,
                         terminal_ki_probability=unit if hit else 0.0,
                         terminal_alive_probability=0.0 if hit else unit, **coupon),
            asset=amounts(total=sign * slope, terminal=sign * slope, terminal_ki_cash=slope),
        )

    events, knock_in_only = [], None
    for col in range(1, last + 1):
        j, t = row_at.get(col), float(ctx.times[col])
        if j is None and knock_in_only is not None:       # a plain daily knock-in date: one map, shared
            events.append(Event(t, knock_in_only.breaks, knock_in_only.rows, knock_in_only.boundary_rows))
            continue
        levels = {log_ki}
        if j is not None:
            levels |= ({log_ko} if ctx.obs_is_ko[j] else set()) | ({log_coupon} if ctx.obs_is_coupon[j] else set())
        if col == last:
            levels.add(log_loss)
        breaks = tuple(sorted(levels))
        inside = [breaks[0] - 1.0] + [(a + b) / 2 for a, b in zip(breaks, breaks[1:])] + [breaks[-1] + 1.0]
        event = Event(t, breaks, tuple(tuple(action(s, x, col) for x in inside) for s in (0, 1)),
                      tuple(tuple(action(s, b, col) for b in breaks) for s in (0, 1)))
        events.append(event)
        if j is None:
            knock_in_only = event
    return CompiledContract(
        tuple(events), _STATES, int(bool(knocked_in)), channels, float(product.initial_price), ki_pairs=((0, 1),),
        metadata={"product": type(product).__name__, "maturity": times[-1], "statistics": statistics, "n_memory": 1},
    )


def _settled_contract(product, channels):
    """No event left: the price is the decided cash alone."""
    zeros = (0.0,) * len(channels)
    return CompiledContract((Event(0.0, (), ((Action(cash=zeros, asset=zeros),),)),), ("terminated",), 0, channels,
                            float(product.initial_price))


class DCNQuadEngineV2(AutocallableQuadEngineV2):
    """QUAD V2 for ``DCNOption``: price, Greeks, event statistics, folded cash legs and ``DCNLifecycleState``.

    See the module docstring for the contract rules. ``event_phase="after"`` prices the schedule's post-close view.
    QUAD V1 has no DCN engine.
    """

    product_type = DCNOption

    # -- the hooks of the shared V2 engine ------------------------------------------------------------------------
    def _reference_strike(self, product) -> float:
        return float(product.initial_price)       # the DCN engines read a term volatility at the initial price

    def _is_terminated(self, product, pricing_env, lifecycle_state) -> bool:
        state = resolve_dcn_lifecycle_state(product, pricing_env, lifecycle_state)
        return state is not None and state.terminal

    def _decided(self, product, pricing_env, lifecycle_state, event_phase="before") -> _Decided:
        self._check_product(product)
        validate_settlement_capability(self, product, lifecycle_state)
        state = resolve_dcn_lifecycle_state(product, pricing_env, lifecycle_state)
        if state is not None and state.terminal:
            return _Decided(product, None, None, state)
        view = _phase_view(product, event_phase)
        ctx = build_dcn_grid_context(view, pricing_env)
        return _Decided(view, ctx, observe_valuation_row(view, pricing_env, ctx), state)

    def _compile(self, product, pricing_env, components, event_phase, lifecycle_state, fold=None):
        now = self._decided(product, pricing_env, lifecycle_state, event_phase)
        if now.settled:
            if now.terminated and fold is not None:
                refuse_terminal_fold()
            return _settled_contract(product, _COMPONENTS if components else _COMPONENTS[:1])
        bound = None if fold is None else bind_dcn_fold(fold, now.ctx)
        return compile_dcn_contract(now.product, pricing_env, self.params, ctx=now.ctx,
                                    knocked_in=now.starts_knocked_in(float(pricing_env.spot)),
                                    components=components, fold=bound)

    def _decided_cash(self, product, pricing_env, lifecycle_state, event_phase, fold=None) -> float:
        now = self._decided(product, pricing_env, lifecycle_state, event_phase)
        cash = now.cash
        if fold is not None and now.settled and not now.terminated:
            cash += now.product.direction_sign * folded_row_cash(
                now.row, bind_dcn_fold(fold, now.ctx), now.ctx, make_df_fn(pricing_env))
        return cash

    # -- Greeks: a settled contract has its row's own slope, never a bump across today's barriers --------------------
    def _settled_greeks(self, product, pricing_env, lifecycle_state, event_phase):
        now = self._decided(product, pricing_env, lifecycle_state, event_phase)
        if not now.settled:
            return None
        final = not now.terminated and now.row.is_final
        return {"price": now.cash, "delta": settled_row_delta(now.product, pricing_env, now.row) if final else 0.0,
                "gamma": 0.0}

    def calculate_greeks(self, product, pricing_env, *, lifecycle_state=None, event_phase="before"):
        settled = self._settled_greeks(product, pricing_env, lifecycle_state, event_phase)
        return settled if settled is not None else super().calculate_greeks(
            product, pricing_env, lifecycle_state=lifecycle_state, event_phase=event_phase)

    def calculate_point_greeks(self, product, pricing_env, *, lifecycle_state=None, event_phase="before"):
        settled = self._settled_greeks(product, pricing_env, lifecycle_state, event_phase)
        return settled if settled is not None else super().calculate_point_greeks(
            product, pricing_env, lifecycle_state=lifecycle_state, event_phase=event_phase)

    def _decided_alike(self, product, pricing_env, spots, lifecycle_state, event_phase) -> bool:
        """Whether today's row reads the same at every spot, so one context serves them all."""
        def key(spot):
            now = self._decided(product, _at_spot(pricing_env, spot), lifecycle_state, event_phase)
            return (now.settled, None if now.settled else now.starts_knocked_in(float(spot)), now.cash)

        keys = {key(s) for s in [float(pricing_env.spot), *spots]}
        return len(keys) == 1 and not next(iter(keys))[0]

    def calculate_spot_greeks_curve(self, product, pricing_env, spot_levels, *, lifecycle_state=None,
                                    event_phase="before"):
        spots = [float(s) for s in np.asarray(spot_levels, dtype=float).reshape(-1)]
        if any(not np.isfinite(s) or s <= 0 for s in spots):
            raise ValidationError("spot levels must be positive and finite")
        if not spots or self._decided_alike(product, pricing_env, spots, lifecycle_state, event_phase):
            return super().calculate_spot_greeks_curve(product, pricing_env, spots, lifecycle_state=lifecycle_state,
                                                       event_phase=event_phase)
        return [dict(spot=s, **self.calculate_point_greeks(product, _at_spot(pricing_env, s),
                                                          lifecycle_state=lifecycle_state, event_phase=event_phase),
                     calculation_mode="quad_v2_point") for s in spots]

    def price_components(self, product, pricing_env, *, lifecycle_state=None, event_phase="before"):
        """The knock-out, coupon and terminal parts (today's row in its own part) and the pending receivables."""
        out = super().price_components(product, pricing_env, lifecycle_state=lifecycle_state, event_phase=event_phase)
        now = self._decided(product, pricing_env, lifecycle_state, event_phase)
        if now.row is not None:
            sign = now.row.direction_sign
            out["ko"] += sign * now.row.ko_pv
            out["coupon"] += sign * now.row.coupon_pv
            out["terminal"] += sign * now.row.loss_pv
            out["pending"] = 0.0 if now.state is None else now.state.pending_pv
            out["reconciliation_error"] = out["price"] - sum(out[k] for k in ("ko", "coupon", "terminal", "pending"))
        return out

    # -- event statistics -------------------------------------------------------------------------------------------
    def calculate_event_stats(self, product, pricing_env, *, lifecycle_state=None, streams=None, event_phase="before"):
        """The DCN's ``EventStatistics`` (family ``"dcn"``; ``pv`` is ``price()``): every outcome and the per-date
        knock-in table from the forward pass over the price's own recursion. ``None`` for a knocked-out or matured
        lifecycle state with nothing left unpaid. ``streams`` is accepted and nothing is pruned (one pass yields every
        outcome, as the DCN PDE engine).

        Raises:
            AdjointUnavailable: an interval of zero variance after the valuation, which the pass does not transpose.
        """
        now = self._decided(product, pricing_env, lifecycle_state, event_phase)
        if now.terminated:
            return terminated_dcn_statistics(product, now.state, pv=now.cash, provenance=self._provenance())
        if now.settled:
            return decided_row_statistics(now.product, pricing_env, now.ctx, now.row, pv=now.cash,
                                          receivables=now.receivables(), provenance=self._provenance())
        return super().calculate_event_stats(now.product, pricing_env, lifecycle_state=lifecycle_state, streams=streams)

    def calculate_event_stats_at_spots(self, product, pricing_env, spot_levels, *, lifecycle_state=None, streams=None,
                                       event_phase="before"):
        spots = [float(s) for s in np.asarray(spot_levels, dtype=float).reshape(-1)]
        options = dict(lifecycle_state=lifecycle_state, streams=streams)
        if spots and self._decided_alike(product, pricing_env, spots, lifecycle_state, event_phase):
            return super().calculate_event_stats_at_spots(_phase_view(product, event_phase), pricing_env, spots,
                                                          **options)
        return [self.calculate_event_stats(product, _at_spot(pricing_env, s), event_phase=event_phase, **options)
                for s in spots]

    def _statistics_at(self, product, pricing_env, context, spot, lifecycle_state, streams, price=None):
        env = pricing_env if spot == float(pricing_env.spot) else _at_spot(pricing_env, spot)
        now = self._decided(product, env, lifecycle_state)
        pv = float(price_channel(context).evaluate([spot])["price"][0]) if price is None else float(price)
        result = forward_pass(context._march, spot)
        channels = context.channels
        ko, coupon, no_ki, ki, ki_cash = (channels.index(name) for name in _STATISTICS[1:])
        rows = DCNRows(now.product, env, now.ctx)
        by_col = np.zeros((now.ctx.times.size, len(channels)))         # column 0 is today's row: decided, never an event
        for i, entries in enumerate(result.actions):
            for _, act, m0, m1 in entries:
                by_col[i + 1] += m0 * np.asarray(act.cash) + m1 * np.asarray(act.asset)
        unit = 1.0 / np.array([float(rows.df(t)) for t in now.ctx.times[1:]])
        first_ki = np.r_[0.0, result.first_knock_in * unit]
        clean_ko = np.r_[0.0, result.clean_knock_out * unit]
        cols = now.ctx.obs_cols
        coupons = by_col[cols, coupon].copy()
        if now.row is not None and now.row.coupon_paid:
            coupons[0] = 1.0
        return dcn_statistics(
            rows, pv=pv, ko_probability=by_col[cols, ko], coupon_probability=coupons,
            maturity_probability=by_col[-1, no_ki], ki_settlement_probability=by_col[-1, ki],
            ki_settlement_cash=by_col[-1, ki_cash], ki_row_probability=first_ki[rows.first_ki_col:],
            clean_ko_probability=clean_ko[cols], knocked_out_now=False, receivables=now.receivables(),
            provenance=self._provenance(),
        )


def _at_spot(pricing_env, spot):
    """``pricing_env`` at another spot (everything else, the wrapped curves included, unchanged)."""
    return replace(pricing_env, spot_quote=replace(pricing_env.spot_quote, spot=float(spot)))
