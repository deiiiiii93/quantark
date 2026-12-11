"""The knock-in-termination snowball (``ki_termination_snowball_pde_solver.py``): the snowball's two-surface march
with the second surface as the termination target (spec 2026-12-10 N1).

Every hook is ``SnowballAdapter``'s except three:

* ``terminal_outcome``: a knock-in decided at the valuation instant (the product's
  ``decide_observations_at_valuation``, a knock-out winning the tie) terminates the note: its settlement discounted
  from the record's settlement, a terminal outcome like the knock-out at valuation (no grid). Unlike the knock-out's
  fixed cash, the settlement is ``g(S)`` on the spot (the knock-in close): delta ``g'(S) DF(settlement)``, gamma 0,
  also at zero time to maturity (the snowball's expired outcome reads delta 0);
* ``_event_schedule``: at each interior knock-in record the target is seeded with the record's termination cash
  BEFORE the snowball's stages of that instant (knock-out, then the knock-in projection), so the knock-out wins a
  same-instant tie on both surfaces; an evidence row ``("ki_termination_seed", step, t, settlement, unit)`` per
  seed (the forward adjoint pass does not replay it: the target is absorbing, ``statistics/ki_termination.py``);
* ``statistics_family`` / ``_knocked_out_statistics``: family ``"ki_termination"``.

No segment plan (the seed is a stage the segment ops do not state): the Python march.
"""
from __future__ import annotations

import numpy as np

from quantark.asset.equity.engine.pde.grid import EventSchedule
from quantark.util.exceptions import ValidationError

from ..prepare import Operation, TerminalOutcome
from .base import refuse_value_surface
from .snowball import SnowballAdapter

__all__ = ["KITerminationSnowballAdapter"]


class KITerminationSnowballAdapter(SnowballAdapter):

    # --- prepare ------------------------------------------------------------------

    def terminal_outcome(self, product, env, request, lifecycle_state):
        op = request.operation
        tau = product.get_maturity(env)
        if tau > 0 and not (op is Operation.SESSION_OUTPUTS and not request.short_circuit):
            decision = self._valuation_decision(product, env)
            if decision.terminated_at_knock_in:
                return self._terminated_outcome(product, env, request, decision)
        outcome = super().terminal_outcome(product, env, request, lifecycle_state)
        if op is Operation.GREEKS and outcome is not None and outcome.reason == "expired":
            # zero time to maturity: a knock-in decided on the spot settles g(S) as above (the snowball's expired
            # outcome reads delta 0, right for its fixed knock-out and never-knocked-in cash only)
            decision = self._valuation_decision(product, env)
            if decision.terminated_at_knock_in:
                return TerminalOutcome(outcome.reason, self._terminated_greeks(product, env, decision,
                                                                               outcome.outputs["price"]))
        return outcome

    def _terminated_greeks(self, product, env, decision, value):
        """The note's value is ``g(S) DF(settlement)`` with ``S`` the spot: delta ``g'(S) DF``, gamma 0 (``g`` is
        piecewise affine; a kink at the spot reads the flat side, ``get_knock_in_settlement_delta``)."""
        return {"price": value, "delta": self.solver._termination_delta_now(product, decision, env), "gamma": 0.0}

    def _terminated_outcome(self, product, env, request, decision):
        """A knock-in at the valuation instant settled the note (no grid; the snowball's knock-out-at-valuation
        handling, operation by operation, except that its delta follows the settlement: ``_terminated_greeks``)."""
        solver, op = self.solver, request.operation
        if op is Operation.LIFE_SURFACE:
            raise ValidationError("a life surface needs a product that is alive at valuation")
        if op is Operation.VALUE_SURFACE:
            refuse_value_surface(solver, "the product is terminated by its knock-in at valuation")
        value = solver._termination_value_now(decision, env)
        if op is Operation.EVENT_STATS:
            solver._validate_product(product)
            return TerminalOutcome("terminated_at_valuation", self._terminated_statistics(product, env, request,
                                                                                           decision))
        if op is Operation.SESSION_OUTPUTS and request.event_stats:
            stats = self._terminated_statistics(product, env, request, decision, pv=value)
            return TerminalOutcome("terminated_at_valuation", self._session_outputs(value, None, stats))
        if op is Operation.GREEKS:
            return TerminalOutcome("terminated_at_valuation", self._terminated_greeks(product, env, decision, value))
        return self._outcome("terminated_at_valuation", op, value)

    def _terminated_statistics(self, product, env, request, decision, pv=None):
        from ..statistics.ki_termination import terminated_event_statistics
        return terminated_event_statistics(self.solver, product, env, request, decision, pv=pv)

    def _knocked_out_statistics(self, product, env, request, decision, pv=None):
        from ..statistics.ki_termination import knocked_out_event_statistics
        return knocked_out_event_statistics(self.solver, product, env, request, decision, pv=pv)

    def statistics_family(self, prepared, streams):
        from ..statistics.ki_termination import KITerminationStatistics
        return KITerminationStatistics.create(prepared, streams)

    # --- events -----------------------------------------------------------------------

    def _event_schedule(self, product, pricing_env, layout):
        """The snowball's event table with the termination seed staged first at every interior knock-in record."""
        schedule = super()._event_schedule(product, pricing_env, layout)
        solver = self.solver
        last = layout.time.actual_steps
        seeds = {step: rec for step, rec in solver._ki_record_by_step.items()
                 if 0 < step < last and step in schedule.interior_steps}
        if not seeds:
            return schedule
        s_vec = layout.spatial.s

        def passthrough(step):
            return lambda states, breach=None: schedule.apply(step, states, breach)

        def seeded(step, record):
            def stage(states, breach=None):
                target = np.empty_like(states["ki"])
                solver._seed_termination(target, record, s_vec, product, pricing_env, breach)
                return schedule.apply(step, {"alive": states["alive"], "ki": target}, breach)
            return stage

        interior = {step: (seeded(step, seeds[step]) if step in seeds else passthrough(step))
                    for step in schedule.interior_steps}
        rows = tuple(("ki_termination_seed", int(step), float(rec.observation_time), float(rec.settlement_time),
                      float(solver._termination_unit(pricing_env, rec)))
                     for step, rec in sorted(seeds.items()))
        return EventSchedule(interior=interior, evidence=rows + tuple(schedule.evidence()))

    # --- march ------------------------------------------------------------------------

    def segment_plan(self, prepared):
        from ..segment.plan import Unsupported
        return Unsupported(f"{type(self).__name__}: the termination seed stage has no segment op")
