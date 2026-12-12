"""The scenario-grid gate (spec D8, A5): the grid against the intraday PDE route, cell by cell.

For each sample (reporting spot node, non-event instant) the reference is one
intraday PDE valuation of the same contract with the spot set to the sample
spot: at the build instant directly, later on the frozen market moved to the
sample instant with every crossed fixing set to the sample spot (the scenario
``roll_through_events`` values, with the sample spot as the quote). The grid
passes a sample when its PV is within ``pv_bp`` of unit notional and its delta
within ``max(delta_rel x |reference|, delta_abs_floor x multiplier)``.

A sample whose spot ends the contract or changes its branch on the way
(knocks out or in at a crossed fixing or at the sample spot itself) has no
grid cell to compare with: it is skipped and counted, with the reason.
"""
from __future__ import annotations

import dataclasses
from typing import Optional, Sequence, Tuple

import numpy as np

from quantark.execution.scenario_grid.contracts import GateRecord, GateSample, GridGate

__all__ = ["run_gate", "sample_instants", "sample_spot_indices"]


def sample_spot_indices(spots: np.ndarray, spot0: float, gate: GridGate) -> Tuple[int, ...]:
    """Reporting-axis node indices of the gate's sample spots (clipped to the axis, nearest node, no repeats)."""
    lo, hi = float(spots[0]), float(spots[-1])
    out = []
    for multiple in gate.sample_spots:
        target = min(max(float(spot0) * multiple, lo), hi)
        index = int(np.argmin(np.abs(spots - target)))
        if index not in out:
            out.append(index)
    return tuple(out)


def sample_instants(instants: Sequence, live: np.ndarray, event_instants, *,
                    pre_event_closes: bool = False) -> Tuple[int, ...]:
    """Instant indices the gate samples for one position (spec A5): now, the first and the last intraday instant,
    and the latest close, each restricted to live instants that are not an event instant of the position.

    With ``pre_event_closes`` (``GridGate.sample_pre_event_closes``) also the last usable close before every live
    event instant of the position, in instant order."""
    usable = [j for j in range(len(instants)) if bool(live[j]) and j not in event_instants]
    intraday = [j for j in usable if j > 0 and instants[j].kind == "intraday"]
    closes = [j for j in usable if j > 0 and instants[j].kind == "close"]
    picks = ([0] if 0 in usable else []) + intraday[:1] + intraday[-1:] + closes[-1:]
    if not pre_event_closes:
        return tuple(dict.fromkeys(picks))
    for event in sorted(int(k) for k in event_instants if 0 <= int(k) < len(instants) and bool(live[int(k)])):
        earlier = [j for j in closes if j < event]
        if earlier:
            picks.append(earlier[-1])
    return tuple(sorted(dict.fromkeys(picks)))


def _scenario(plan, request, timestamp, spot: float, at_build: bool):
    """The intraday request valuing the contract at ``timestamp`` with the spot at ``spot`` (point delta asked)."""
    from quantark.intraday.events import EventPhase
    from quantark.intraday.fixings import Fixing
    from quantark.intraday.roll import frozen_env
    from quantark.intraday.timestamp import to_utc
    from quantark.param import SpotQuote

    ctx = plan.context
    quote = request.pricing_env.spot_quote
    if at_build:
        env = dataclasses.replace(request.pricing_env, spot_quote=SpotQuote(float(spot), timestamp=quote.timestamp,
                                                                            asset_name=quote.asset_name))
        fixings, phase = request.fixings, request.event_phase
    else:
        env = dataclasses.replace(frozen_env(ctx, timestamp), spot_quote=SpotQuote(float(spot), timestamp=timestamp,
                                                                                    asset_name=quote.asset_name))
        target = to_utc(timestamp)
        crossed = sorted({to_utc(e.timestamp): e.timestamp for e in ctx.numerical.remaining_events
                          if to_utc(e.timestamp) < target}.items())
        fixings = tuple(request.fixings) + tuple(Fixing(stamp, float(spot), source="gate_scenario") for _, stamp in crossed)
        phase = EventPhase.BEFORE
    return dataclasses.replace(request, pricing_env=env, fixings=fixings, event_phase=phase, greeks=("delta",),
                               greek_convention="point")


def _branch_change(plan, ctx) -> Optional[str]:
    base = plan.context.numerical
    if ctx.numerical.terminated:
        return "the contract ends on the way to the sample"
    if bool(ctx.numerical.knocked_in) != bool(base.knocked_in):
        return "the sample spot knocks the contract in"
    return None


def run_gate(*, plan, engine, request, instants: Sequence, live: np.ndarray, event_instants, spots: np.ndarray,
             pv: np.ndarray, delta: np.ndarray, unit_pv: Optional[np.ndarray], unit_delta: Optional[np.ndarray],
             gate: GridGate, unit_notional: float, contract_multiplier: float,
             shared_mesh_failed: bool = False) -> GateRecord:
    """Compare one position's default-state grid with the intraday PDE route at the gate's samples.

    ``pv`` / ``delta`` are the ``before`` side per instant, shape ``(n_instant, n_spot)``, at the build instant's
    arrears; ``unit_pv`` / ``unit_delta`` the arrears unit slabs of a memory Phoenix (else None), used to read the
    grid at the arrears the crossed fixings imply.
    """
    from quantark.intraday.context import resolve_context
    from quantark.intraday.service import value_intraday

    samples, reasons = [], []
    for j in sample_instants(instants, live, event_instants, pre_event_closes=gate.sample_pre_event_closes):
        timestamp = instants[j].timestamp
        for i in sample_spot_indices(spots, plan.spot0, gate):
            spot = float(spots[i])
            label = f"S={spot:g} at {timestamp.isoformat()}"
            try:
                scenario = _scenario(plan, request, timestamp, spot, at_build=j == 0)
                ctx = resolve_context(scenario)
                changed = _branch_change(plan, ctx)
                if changed is not None:
                    reasons.append(f"{label}: {changed}")
                    continue
                reference = value_intraday(engine, scenario)
            except Exception as exc:               # no reference at this sample: recorded, never raised (AC8)
                reasons.append(f"{label}: the route refuses the scenario ({type(exc).__name__}: {exc})")
                continue
            pv_grid, delta_grid = float(pv[j, i]), float(delta[j, i])
            if unit_pv is not None:
                state = ctx.numerical.lifecycle_state
                count = int(getattr(state, "coupon_memory_count", 0) or 0) if state is not None else 0
                if count != int(plan.arrears_count0):
                    if not float(plan.arrears_period_cash) > 0.0:
                        reasons.append(f"{label}: a crossed coupon is missed and the periods do not pay one equal "
                                       "amount, so the grid has no cell at those arrears")
                        continue
                    extra = count * float(plan.arrears_period_cash) - float(plan.arrears0)
                    pv_grid += extra * float(unit_pv[j, i])
                    delta_grid += extra * float(unit_delta[j, i])
            pv_ref = float(reference.contingent_pv)
            pv_gap_bp = abs(pv_grid - pv_ref) / float(unit_notional) * 1e4
            point = reference.greek("delta")
            if point.status == "ok":
                delta_ref = float(point.value)
                delta_gap = abs(delta_grid - delta_ref)
                delta_tol = max(gate.delta_rel * abs(delta_ref), gate.delta_abs_floor * float(contract_multiplier))
                delta_ok = delta_gap <= delta_tol
            else:
                delta_ref = delta_gap = delta_tol = float("nan")
                delta_ok = True
            samples.append(GateSample(spot=spot, timestamp=timestamp, pv_grid=pv_grid, pv_ref=pv_ref,
                                      delta_grid=delta_grid, delta_ref=delta_ref, pv_gap_bp=pv_gap_bp,
                                      delta_gap=delta_gap, delta_tol=delta_tol,
                                      passed=bool(pv_gap_bp <= gate.pv_bp and delta_ok)))
    if not samples:
        reasons.append("no sample could be compared")
    return GateRecord(passed=bool(samples) and all(s.passed for s in samples), samples=tuple(samples),
                      skipped=len(reasons) - (0 if samples else 1), shared_mesh_failed=shared_mesh_failed,
                      skip_reasons=tuple(reasons))
