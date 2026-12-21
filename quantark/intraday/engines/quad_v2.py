"""QUAD V2 autocallable route: exact Gaussian interval moments on the intraday clock."""
from __future__ import annotations


import numpy as np

from quantark.intraday.engines.base import (TERMINATED_POINT_GREEKS, EnginePriceOutcome, IntradayEventStatistics,
                                            PointGreeks, decided_at_valuation, decided_knock_out, decided_point_greeks,
                                            decided_price_outcome, ko_regime_in_force, next_ko_events,
                                            point_greeks_from_estimates)
from quantark.util.exceptions import PricingError
from quantark.util.numerical import Tolerance, is_close

#: Table row times and timeline taus are the same float-time axis (the twin's); rows match their event to this.
_ROW_TIME_TOL = Tolerance.ZERO
_TERMINATED = "terminated: the lifecycle state is not alive; no event is left to decide"
_DECIDED = ("decided at the valuation instant: every remaining event is at this instant and is decided on the spot; "
            "the route calls no engine")
_NO_KO_LEFT = "no KO event of the schedule in force is left"

_DIAGNOSTIC_KEYS = ("nodes", "cells", "events", "states", "model", "backends", "continuous")


class QuadV2Route:
    def price(self, ctx, engine) -> EnginePriceOutcome:
        num = ctx.numerical
        if num.terminated:
            return EnginePriceOutcome(0.0, "terminated", {"reason": "lifecycle state is not alive; only the ledger remains"}, {},
                                      exact=True)
        if decided_at_valuation(ctx):
            # QUAD V2's contract compiler has no zero-maturity twin (the product validates a positive maturity)
            return decided_price_outcome(ctx)
        components = engine.price_components(num.product, ctx.pricing_env, lifecycle_state=num.lifecycle_state,
                                             event_phase=ctx.phase.value)
        pending = float(components.get("pending", 0.0))
        contingent = float(components["price"]) - pending
        numerical = {"reconciliation_error": float(components.get("reconciliation_error", 0.0))}
        # price_components leaves the context it just evaluated in the engine's prepared cache
        prepared = getattr(engine, "_prepared", None)
        diagnostics = dict(getattr(prepared, "diagnostics", {}) or {})
        numerical.update({k: diagnostics[k] for k in _DIAGNOSTIC_KEYS if k in diagnostics})
        backends = diagnostics.get("backends", ())
        method = "quad_v2_fft" if any("fft" in str(b) for b in backends) else "quad_v2_direct"
        return EnginePriceOutcome(contingent, method, numerical,
                                  {k: float(components[k]) for k in ("ko", "coupon", "terminal") if k in components})

    def point_greeks(self, ctx, engine, priced: "EnginePriceOutcome | None" = None) -> PointGreeks:
        """The kernel's analytic spot derivatives of the discretised continuation value.

        Differentiating the quadrature exactly does not remove its discretisation error; how close
        this derivative is to the true one at a given ``cells_per_sd`` is measured offline. ``priced`` is unused:
        the kernel's derivatives are their own call.
        """
        num = ctx.numerical
        if num.terminated:
            return TERMINATED_POINT_GREEKS
        if decided_at_valuation(ctx):
            return decided_point_greeks(ctx)
        res = engine.calculate_point_greeks(num.product, ctx.pricing_env, lifecycle_state=num.lifecycle_state,
                                            event_phase=ctx.phase.value)
        return point_greeks_from_estimates(float(res["delta"]), float(res["gamma"]), "kernel_derivative")

    def event_statistics(self, ctx, engine) -> IntradayEventStatistics:
        """The engine's ``EventStatistics`` of the twin and P(KO at the next open KO event | the state now).

        Computed on a FRESH engine of the same class and parameters, so the caller's engine keeps the prepared
        context its price and Greeks read. The probability is the observation table's row (rows summed where a dated
        schedule repeats the instant); a KO event at the valuation instant under ``before`` is decided on the spot,
        exactly 0 or 1, and must agree with the product's own decision.
        """
        num = ctx.numerical
        if num.terminated:
            return IntradayEventStatistics(None, None, None, _TERMINATED)
        if decided_at_valuation(ctx):
            events = next_ko_events(ctx, ko_regime_in_force(ctx, at_instant=True))
            if not events or num.event_taus[events[0].event_id] != 0.0:
                return IntradayEventStatistics(None, None, None, f"{_DECIDED}; {_NO_KO_LEFT}")
            return IntradayEventStatistics(None, 1.0 if decided_knock_out(ctx) else 0.0, events[0].event_id, _DECIDED)
        fresh = type(engine)(engine.params)
        stats = fresh.calculate_event_stats(num.product, ctx.pricing_env, lifecycle_state=num.lifecycle_state,
                                            event_phase=ctx.phase.value)
        if stats is None:
            raise PricingError(f"{type(engine).__name__} returned no event statistics for an alive claim")
        at_instant = any(t == 0.0 for t in num.event_taus.values())
        events = next_ko_events(ctx, ko_regime_in_force(ctx, at_instant=at_instant))
        if not events:
            return IntradayEventStatistics(stats, None, None, _NO_KO_LEFT)
        tau = float(num.event_taus[events[0].event_id])
        probability = _row_probability(stats.observations, tau, events[0].regime)
        if tau == 0.0:
            decided = 1.0 if decided_knock_out(ctx) else 0.0
            if probability != decided:
                raise PricingError(f"{events[0].event_id} at the valuation instant: the table gives {probability!r}, "
                                   f"the product's decision on the spot {decided!r}")
        return IntradayEventStatistics(stats, probability, events[0].event_id)


def _row_probability(table, tau: float, regime: str) -> float:
    """P(KO at ``tau``): the KO rows of the table at that time (and schedule tag), summed."""
    times = np.asarray(table.times, dtype=float)
    rows = np.asarray(table.is_ko_obs, dtype=bool) & np.array(
        [is_close(t, tau, rel_tol=0.0, abs_tol=_ROW_TIME_TOL) for t in times], dtype=bool)
    if table.schedule is not None:
        rows &= np.array([tag == regime for tag in table.schedule], dtype=bool)
    if not rows.any():
        raise PricingError(f"no KO row at twin time {tau!r} (schedule {regime or 'single'!r}) in the event statistics")
    return float(np.sum(np.asarray(table.probability, dtype=float)[rows]))
