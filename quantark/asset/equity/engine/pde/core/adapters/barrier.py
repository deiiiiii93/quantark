"""The barrier family: barrier, double barrier, one-touch, double one-touch.

Each solver's ``price`` / ``calculate_greeks`` moved verbatim, in the order it
tested its branches: the raising checks become ``validate``; the outcomes known
at valuation (knocked out, touched, expired) become ``terminal_outcome``; a
knock-in is a composite of prepared problems (decision 21) -- the vanilla alone
once knocked in, participation × vanilla − knock-out before. The session seam
keeps the base semantics (no facade branches), as the base ``_price_with_solution``
did.
"""
from __future__ import annotations

import numpy as np

from quantark.asset.equity.engine.barrier_schedule_rules import (
    refuse_knock_in_record_payoff,
    refuse_no_touch_record_payoff,
)
from quantark.asset.equity.engine.pde.grid.events import DiscreteEvent, EventOp, EventRecord, fold_decision
from quantark.util.enum import ObservationAggregation, ObservationType
from quantark.util.exceptions import PricingError, ValidationError

from ..prepare import CompositeProblem, Operation, TerminalOutcome, prepare
from .base import FamilyAdapter, refuse_value_surface

__all__ = ["BaseFamilyEvents", "BarrierAdapter", "DoubleBarrierAdapter", "OneTouchAdapter", "DoubleOneTouchAdapter"]

_FACADE = (Operation.PRICE, Operation.GREEKS, Operation.SESSION_OUTPUTS)
#: The operations ``validate`` checks: the facades and a value surface (it refuses what price refuses).
_CHECKED = _FACADE + (Operation.VALUE_SURFACE,)
_MATURITY_OPS = (Operation.PRICE, Operation.GREEKS, Operation.SESSION_OUTPUTS)
_GREEK_KEYS = ("price", "delta", "gamma")


class BaseFamilyEvents:
    """The base family's discrete observations as ``explain`` reports them (spec 3A §5.4): per
    observation node its records and the projection in force. Evidence only; the march applies
    events through the solver (``_apply_step_modifications``). The valuation instant's observation
    is not marched: it is reported as the readout's decision (spec 3C decision 25)."""

    def __init__(self, rows: tuple, projection):
        self.rows, self.projection = rows, projection

    def evidence(self) -> tuple:
        return (("projection", self.projection.value),) + self.rows


class _BarrierFamilyAdapter(FamilyAdapter):
    def _product_class(self):
        """The one product type the solver's facades accept."""
        raise NotImplementedError

    def validate(self, product, env, request, lifecycle_state) -> None:
        if request.operation not in _CHECKED:
            return
        product_class = self._product_class()
        if not isinstance(product, product_class):
            raise PricingError(
                f"{type(self.solver).__name__} only supports {product_class.__name__}, "
                f"got {type(product).__name__}"
            )
        self._validate_observation(product)
        # The lifecycle wrapper's check on every price / calculate_greeks call
        # (the knock-out leg of a composite went through it as super().price).
        from quantark.asset.equity.engine.settlement_support import validate_settlement_capability
        validate_settlement_capability(self.solver, product, lifecycle_state)

    def _validate_observation(self, product) -> None:
        pass

    # --- EXPIRY before maturity ---------------------------------------------------

    #: whether the family marches EXPIRY before maturity (the single barrier does: one record at maturity and its
    #: far-field row, spec 3C §5.2 (b)); the others have no such row and price it by static replication
    _marches_expiry = False

    def _replicates_expiry(self, product, env) -> bool:
        """EXPIRY before maturity on a family that does not march it (the march would apply the barrier at every
        step): the value is a function of S_T alone, read from analytic legs (``expiry_replication``). At maturity
        it is decision 30's terminal value as for every product."""
        return (not self._marches_expiry
                and getattr(product, "observation_type", None) == ObservationType.EXPIRY
                and product.get_maturity(env) > 0)

    def replication(self, product, env, knocked_in: bool = False):
        # another product type is refused by validate, where price would refuse it
        if not isinstance(product, self._product_class()):
            return None
        from quantark.asset.equity.engine.monitoring_ended import (knock_in_carried, monitoring_ended,
                                                                   remaining_replication)
        triggered = knock_in_carried(product) or (knocked_in and bool(getattr(product, "is_knock_in", False)))
        if triggered:
            # a carried knock-in is the knock-in adapter's own triggered composition (the grid vanilla it takes
            # for a knock-in decided at the valuation instant), so theta differences one method
            return None
        if monitoring_ended(product) and product.get_maturity(env) > 0:
            # no observation left (spec 2026-10-07 theta boundary 3.3): the remaining contract, by replication
            return remaining_replication(product)
        if not self._replicates_expiry(product, env):
            return None
        from .expiry_replication import ExpiryReplication
        return ExpiryReplication(self._replication_legs(product), product, self._replication_multiplier(product))

    def composite(self, product, env, request, lifecycle_state):
        if request.operation not in _FACADE:
            return None
        replication = self.replication(product, env, bool(getattr(lifecycle_state, "knocked_in", False)))
        if replication is None:
            return None
        from .expiry_replication import replication_problem
        return replication_problem(self, replication, product, env, request)

    def _replication_legs(self, product) -> list:
        """The legs ``expiry_replication`` prices (the family's terminal value as vanillas and cash digitals)."""
        raise NotImplementedError

    def _replication_multiplier(self, product) -> float:
        """The legs' contract multiplier: the family's cash carries the product's (spec 3C decision 24) or none."""
        return 1.0

    # --- the outcomes known at valuation --------------------------------------

    def _continuous_hit_record(self, product, env) -> EventRecord:
        """The hit outcome at valuation under continuous monitoring, as one SET record (spec 3C decision 25)."""
        raise NotImplementedError

    def valuation_event(self, product, env):
        """The valuation instant's event as the march would build it (spec 3C decision 25): under continuous
        monitoring the barrier's SET record; under a schedule the records observed now, built by the march's own
        helper with their level, cash from their own payment time and operation; else None."""
        if getattr(product, "observation_type", None) == ObservationType.CONTINUOUS:
            return DiscreteEvent((self._continuous_hit_record(product, env),))
        solver = self.solver
        records = solver._valuation_instant_records(product, env, solver._observation_resolve_kwargs(product))
        if records is None:
            return None
        schedule = getattr(product, "observation_schedule", None)
        aggregation = schedule.aggregation_mode if schedule is not None else ObservationAggregation.STOP_FIRST_HIT
        return solver._event_for_records(product, env, records, 0.0, aggregation)

    def decision_at(self, product, env, spot, price=0.0, delta=0.0, gamma=0.0):
        """``fold_decision`` of the valuation instant's event at ``spot`` (spec 3C decision 25)."""
        return fold_decision(self.valuation_event(product, env), spot, price, delta, gamma)

    def _maturity_event(self, product, env):
        """The decision at maturity (spec 3C decision 30): continuous monitoring, the hit outcome of any other
        instant; a schedule (EXPIRY: one record at maturity), the maturity records as the march's ``_terminal_event``
        builds them; a DISCRETE schedule with no maturity record, none."""
        if product.observation_type == ObservationType.CONTINUOUS:
            return DiscreteEvent((self._continuous_hit_record(product, env),))
        solver = self.solver
        solver._setup_maturity_observation(product, env, solver._observation_resolve_kwargs(product))
        if product.observation_type == ObservationType.DISCRETE and not solver._has_terminal_observation:
            return None
        return solver._terminal_event(product, env)

    def maturity_value(self, product, env, spot, knocked_in: bool = False):
        """(price, delta, gamma) at maturity: the solver's terminal payoff at ``spot`` (the continuation), then the
        decision there (spec 3C decision 30). Gamma is zero. ``knocked_in`` (a knock-in carried as triggered) is read
        by the knock-in families only."""
        value, slope = self.solver._terminal_payoff(product, env, np.array([float(spot)]))
        price, delta, gamma, _ = fold_decision(self._maturity_event(product, env), spot, float(value[0]),
                                               float(slope[0]), 0.0)
        return price, delta, gamma

    def _outputs(self, op, price, delta, gamma):
        """A value known without a march, in the operation's own form (no grid: decided at the base spot)."""
        if op is Operation.GREEKS:
            return {"price": price, "delta": delta, "gamma": gamma}
        if op is Operation.SESSION_OUTPUTS:
            return self._session_outputs(price, None)
        return price

    def _refuse_gridless_value_surface(self, product, env, lifecycle_state) -> None:
        """A value surface exists only for a product this solver marches alone (scenario-grid spec,
        Contracts): an expired product, a knock-in (a composite of solves), a product priced by static
        replication (EXPIRY before maturity, monitoring ended) and one hit at valuation raise
        ``CapabilityError``."""
        from quantark.asset.equity.engine.monitoring_ended import knock_in_carried

        if product.get_maturity(env) <= 0:
            refuse_value_surface(self.solver, "the product is expired at valuation")
        if getattr(product, "is_knock_in", False):
            refuse_value_surface(self.solver, "a knock-in is a composite of solves (vanilla and knock-out), "
                                              "not one marched surface")
        if self.replication(product, env, knock_in_carried(product, lifecycle_state)) is not None:
            refuse_value_surface(self.solver, "it is priced by static replication (EXPIRY observation before "
                                              "maturity or monitoring ended), not on a grid")
        if self.decision_at(product, env, env.spot)[3]:
            refuse_value_surface(self.solver, "its barrier is hit at the valuation instant")

    def terminal_outcome(self, product, env, request, lifecycle_state):
        op = request.operation
        if op is Operation.VALUE_SURFACE:
            self._refuse_gridless_value_surface(product, env, lifecycle_state)
            return None
        if op in _MATURITY_OPS and product.get_maturity(env) <= 0:
            from quantark.asset.equity.engine.monitoring_ended import knock_in_carried
            # the carried knock-in state first (ruling 2026-10-10), as the composite before maturity reads it
            knocked_in = knock_in_carried(product, lifecycle_state)
            return TerminalOutcome("expired", self._outputs(op, *self.maturity_value(product, env, env.spot,
                                                                                      knocked_in=knocked_in)))
        if op in _FACADE and not getattr(product, "is_knock_in", False):
            price, delta, gamma, fired = self.decision_at(product, env, env.spot)
            if fired:                                             # a SET record fires at the spot: nothing is marched
                return TerminalOutcome("barrier_hit", self._outputs(op, price, delta, gamma))
        return FamilyAdapter.terminal_outcome(self, product, env, request, lifecycle_state)

    def read(self, prepared, result):
        out = super().read(prepared, result)
        op = prepared.request.operation
        if op not in _FACADE:
            return out
        event, spot = self.valuation_event(prepared.product, prepared.env), prepared.env.spot
        if op is Operation.SESSION_OUTPUTS:
            npv = fold_decision(event, spot, out.npv)[0]
            solution = out.solution if out.solution is None else out.solution._replace(decision=event)
            return self._session_outputs(npv, solution)
        if op is Operation.GREEKS:
            price, delta, gamma, _ = fold_decision(event, spot, out["price"], out["delta"], out["gamma"])
            return {"price": price, "delta": delta, "gamma": gamma}
        return fold_decision(event, spot, out)[0]

    def _hit_price(self, product, env):
        """The knock-out's value once its barrier is hit at valuation."""
        raise NotImplementedError

    def prepare_events(self, product, env, layout, tau, request):
        solver = self.solver
        if getattr(product, "observation_type", None) == ObservationType.CONTINUOUS:
            return ()                                   # continuous: the barrier is the domain edge
        t, projection = layout.time.t, solver._base_family_projection()
        total = solver._total_tau if solver._total_tau > 0 else tau
        rows = []
        if 0 in solver._observation_indices:                            # the readout's decision, not marched
            rows.append(("valuation_decision", 0, 0.0, "readout", self.valuation_event(product, env).evidence()))
        for idx in sorted(solver._observation_indices):
            if idx == 0:
                continue
            current = solver._current_time(total, tau - t[idx])         # as _apply_step_modifications
            event = solver._step_event(product, env, idx, current)
            rows.append(("observation", int(idx), float(t[idx]),
                         "nodal" if idx == 0 else projection.value, event.evidence()))
        if solver._has_terminal_observation or product.observation_type == ObservationType.EXPIRY:
            rows.append(("maturity", len(t) - 1, float(t[-1]), projection.value,
                         solver._terminal_event(product, env).evidence()))
        return BaseFamilyEvents(tuple(rows), projection)

    # --- segment march (adopt-numba spec D5, D6, A2; risk R5) ----------------------------------------
    #
    # After each solve ``after_solve`` runs the solver's ``_apply_step_modifications``. Monitored on every step
    # (continuous) it builds the step's event (``_step_event`` at the step's current time) and folds it NODALLY
    # (``fold_nodal``: ``column[breached] = value`` per SET record, in order): a plain step is the solve, then one
    # SET_RANGE per breached index run of each record, with the record's OWN value (R5: never the Dirichlet row). A
    # step with an ADD record stays the Python step. Under a schedule only the observation steps act (with the
    # configured projection): they stay the Python step; every other step is the solve alone. The rows
    # (``set_boundary_conditions``) are time-only. The gate below mirrors the solver's own stage, so the plan checks
    # that ``_apply_step_modifications`` IS that solver class's (A2).

    #: The solver methods the plan stands in for (the rows written ahead, the step stage, its nodal fold)
    _SEGMENT_STAGES = ("set_boundary_conditions", "_apply_step_modifications", "_apply_discrete_event_at")

    def _segment_every_step(self, prepared) -> bool:
        """Whether the stage applies an event (nodally) on every step: monitoring other than DISCRETE."""
        return prepared.product.observation_type != ObservationType.DISCRETE

    def _segment_observes(self, prepared, j) -> bool:
        """Whether step ``j > 0`` is an observation step of a schedule (the Python stage acts there)."""
        return j in self.solver._observation_indices

    def _segment_current_time(self, prepared, tau):
        solver = self.solver
        return solver._current_time(solver._total_tau, tau)

    def _barrier_segment_plan(self, prepared, adapter_cls, solver_cls):
        from ..segment.plan import SegmentPlan, exact_plan

        refused = exact_plan(self, adapter_cls, solver_cls, self._SEGMENT_STAGES)
        if refused is not None:
            return refused
        # a value surface captures each column BEFORE the stage: only where a plain step has no stage (a schedule)
        return SegmentPlan(name=type(self).__name__, bind=self._bind_barrier_segments,
                           value_surface=not self._segment_every_step(prepared))

    def _bind_barrier_segments(self, prepared, states):
        from quantark.asset.equity.engine.pde.grid.events import EventOp
        from ..segment.plan import SET_RANGE, BoundPlan, OpTable, index_runs

        layout, product, env = prepared.layout, prepared.product, prepared.env
        t, s_vec = layout.time.t, layout.spatial.s
        T = len(t) - 1
        plain = np.zeros(T, dtype=bool)
        ops = OpTable(T, len(s_vec))
        reasons = {}
        dst = tuple(states).index("value")
        if not self._segment_every_step(prepared):
            for j in range(1, T):
                if self._segment_observes(prepared, j):
                    reasons[j] = "discrete observation: its projection stays in Python"
                else:
                    plain[j] = True
            return BoundPlan(plain=plain, ops=ops, reasons=reasons)
        solver, runs_of = self.solver, {}
        for j in range(1, T):
            # the stage's own event at the stage's own current time (after_solve passes tau - t[j])
            event = solver._step_event(product, env, j, self._segment_current_time(prepared, prepared.tau - t[j]))
            if any(rec.op is not EventOp.SET for rec in event.records):
                reasons[j] = "continuous barrier: an ADD record stays in Python"
                continue
            plain[j] = True
            for rec in event.records:
                key = (rec.lower, rec.upper)
                runs = runs_of.get(key)
                if runs is None:
                    runs = runs_of[key] = index_runs(np.flatnonzero(rec.breached(s_vec)))
                for lo, hi in runs:
                    ops.add(j, SET_RANGE, dst, lo=lo, hi=hi, val=rec.value)
        return BoundPlan(plain=plain, ops=ops, reasons=reasons)


def _hard_bounds(solution) -> tuple:
    """A part's hard bounds (``HardBound``): the domain edges its layout request fixes (a continuous knock-out
    barrier), each with the part's edge row -- the absorbed value at and beyond the barrier -- per column."""
    from quantark.asset.equity.engine.pde.base_pde_solver import HardBound

    request, post = solution.layout.request, solution.post["alive"]
    bounds = []
    if request.hard_lower is not None:
        bounds.append(HardBound("lower", float(request.hard_lower), np.array(post[0, :], dtype=float)))
    if request.hard_upper is not None:
        bounds.append(HardBound("upper", float(request.hard_upper), np.array(post[-1, :], dtype=float)))
    return tuple(bounds)


class _KnockInAdapter(_BarrierFamilyAdapter):
    """Barrier and double barrier: knock-in = participation × vanilla + R DF(T_pay) − knock-out(R)."""

    def validate(self, product, env, request, lifecycle_state) -> None:
        super().validate(product, env, request, lifecycle_state)
        if request.operation not in _CHECKED or not getattr(product, "is_knock_in", False):
            return
        schedule = getattr(product, "observation_schedule", None)
        if schedule is None:
            return
        if schedule.aggregation_mode != ObservationAggregation.STOP_FIRST_HIT:
            raise ValidationError(
                "a knock-in is priced as participation x vanilla + rebate - knock-out, which holds only under "
                f"first-hit monitoring; aggregation {schedule.aggregation_mode.value} is refused (spec 3C decision 8)")
        refuse_knock_in_record_payoff(product)      # one rule for every route (W18b)

    def composite(self, product, env, request, lifecycle_state):
        op = request.operation
        if op not in _FACADE:
            return None
        replicated = super().composite(product, env, request, lifecycle_state)
        if replicated is not None:
            return replicated
        if product.is_knock_out:
            return None
        if product.get_maturity(env) <= 0:
            return None                          # maturity is read before any composite is built (decision 30, P1)
        from quantark.asset.equity.engine.monitoring_ended import knock_in_carried
        # a SET record fires at the spot (decision 25); a knock-in carried as triggered (spec 2026-10-07 R4) is
        # the same composition
        knocked_in = knock_in_carried(product, lifecycle_state) or self.decision_at(product, env, env.spot)[3]
        return self._compose(product, env, request, knock_out=not knocked_in)

    def bump_parts(self, product, env):
        if product.is_knock_out or product.get_maturity(env) <= 0 or self._replicates_expiry(product, env):
            # at maturity no part product is built (decision 30), and a replicated EXPIRY marches none: nothing to freeze
            return None
        solver = self.solver
        from quantark.asset.equity.engine.monitoring_ended import knock_in_carried
        parts = {"vanilla": (solver._vanilla_solver(), self._vanilla_product(product))}
        if not (knock_in_carried(product) or self.decision_at(product, env, env.spot)[3]):
            parts["knock_out"] = (solver, self._knock_out_product(product))
        return parts

    def _composition(self, product, env):
        """(participation, constant) of knock-in = participation x vanilla + constant - knock-out (spec 3C §5.2 (a));
        the constant is R x DF(0, T_pay), per contract."""
        return self._participation(product), self._rebate_constant(product, env)

    def _rebate_constant(self, product, env, t: float = 0.0) -> float:
        """R x DF(t, T_pay), per contract: the cash a knock-in pays at the terminal payment time when it never
        knocks in, valued at ``t`` (spec 3C §5.2 (a); price() values it at valuation, ``t = 0``)."""
        solver = self.solver
        return solver._cashflow_value_at_time(env, product.rebate, t,
                                              solver._terminal_payment_time(product, env)) * solver._multiplier(product)

    # --- value surface (scenario-grid spec A9) -----------------------------------------------

    def value_surface_composite(self, product, env, request, frozen):
        """A knock-in not knocked in at valuation: its parts' value surfaces (the vanilla on a fresh vanilla
        solver, the knock-out leg on this solver, each on its own layout), composed into a
        ``CompositeValueSurface``. ``frozen``: ``None`` or one layout per part (vanilla, knock-out leg).
        A knock-out answers ``None`` (it marches alone).

        Raises:
            CapabilityError: expired, priced by static replication (EXPIRY / monitoring ended), or knocked in at
                valuation (carried or decided at the spot: the claim is the vanilla alone, no composite).
            ValidationError: ``frozen`` is not ``None`` or a tuple of two layouts.
        """
        if not isinstance(product, self._product_class()) or not getattr(product, "is_knock_in", False):
            return None
        from quantark.asset.equity.engine.monitoring_ended import knock_in_carried

        self.validate(product, env, request, None)
        if product.get_maturity(env) <= 0:
            refuse_value_surface(self.solver, "the product is expired at valuation")
        carried = knock_in_carried(product)
        if self.replication(product, env, carried) is not None:
            refuse_value_surface(self.solver, "it is priced by static replication (EXPIRY observation before "
                                              "maturity or monitoring ended), not on a grid")
        if carried or self.decision_at(product, env, env.spot)[3]:
            refuse_value_surface(self.solver, "it is knocked in at valuation: the claim is the vanilla alone, "
                                              "not a knock-in composite")
        if frozen is None:
            frozen = (None, None)
        if not isinstance(frozen, tuple) or len(frozen) != 2:
            raise ValidationError(
                "a knock-in's value surface freezes one layout per part: frozen_layout must be a tuple "
                "(vanilla layout, knock-out leg layout)")
        solver = self.solver
        parts = (prepare(solver._vanilla_solver(), self._vanilla_product(product), env, request, frozen=frozen[0]),
                 prepare(solver, self._knock_out_product(product), env, request, frozen=frozen[1]))
        participation, constant0 = self._composition(product, env)
        has_constant = bool(constant0)

        def scale(value):
            return value if participation is None else participation * value

        def constant(t):
            # R x DF(t, T_pay): at t = 0 the very call _composition made (constant0)
            if np.ndim(t) == 0:
                return self._rebate_constant(product, env, float(t))
            return np.array([self._rebate_constant(product, env, float(u)) for u in np.ravel(t)]).reshape(np.shape(t))

        def combine(values, t, *, derivative=False):
            vanilla, leg = values
            # price()'s composition, operation for operation (participation x vanilla + constant - knock-out)
            if derivative or not has_constant:
                return scale(vanilla) - leg
            return scale(vanilla) + constant(t) - leg

        def compose(outs):
            from quantark.asset.equity.engine.pde.base_pde_solver import CompositeValueSurface

            return CompositeValueSurface(parts=tuple(outs), combine=combine, ki_part=0, knocked_in=scale,
                                         bounds=tuple(_hard_bounds(out) for out in outs), state_at_valuation="alive")

        return CompositeProblem(parts=parts, compose=compose, request=request,
                                description="knock-in value surface = participation x vanilla + rebate - knock-out")

    def maturity_value(self, product, env, spot, knocked_in: bool = False):
        """Repair (a)'s identity on terminal values (spec 3C decision 30 table): knocked in -- carried as triggered
        (``knocked_in``, ruling 2026-10-10) or by the decision at maturity -- participation x the payoff x the terminal
        payment discount (delta likewise); otherwise the rebate x that discount, delta 0. No part product is
        constructed (a product cannot be built with zero maturity, §4.11). A knock-out takes the family's rule."""
        if not product.is_knock_in:
            return super().maturity_value(product, env, spot)
        value, slope = self.solver._vanilla_solver()._terminal_payoff(product, env, np.array([float(spot)]))
        pr = self._participation(product)
        van, dvan = float(value[0]), float(slope[0])
        if pr is not None:
            van, dvan = pr * van, pr * dvan
        if knocked_in or fold_decision(self._maturity_event(product, env), spot, 0.0)[3]:
            return van, dvan, 0.0
        return self._rebate_constant(product, env), 0.0, 0.0

    def _compose(self, product, env, request, *, knock_out):
        solver = self.solver
        # A session's artefacts belong to the knock-in product's own request (its automatic domain); each part's
        # domain is another layout, so a part binds its own in a session. A bump context freezes one layout per
        # part at the base market (spec 3C decision 10); a part with none binds fresh.
        frozen = solver._frozen_parts
        vanilla_solver = solver._vanilla_solver()
        parts = [prepare(vanilla_solver, self._vanilla_product(product), env, request, frozen=frozen.get("vanilla"))]
        if knock_out:
            ko = self._knock_out_product(product)
            parts.append(prepare(solver, ko, env, request, frozen=frozen.get("knock_out")))
        pr, constant = self._composition(product, env)
        op = request.operation
        if op is Operation.SESSION_OUTPUTS:
            from quantark.asset.equity.engine.pde.base_pde_solver import CompositeSolution
            decision = self.valuation_event(product, env)

            def compose(outs):
                van = outs[0]
                vnpv = van.npv if pr is None else pr * van.npv
                if not knock_out:                                   # knocked in: no grid (decided at the base spot)
                    return self._session_outputs(vnpv, None)
                leg = outs[1]
                solution = None
                if request.grid:
                    solution = CompositeSolution(vanilla=van.solution, leg=leg.solution, participation=pr,
                                                 constant=constant, decision=decision)
                npv = vnpv + constant - leg.npv if constant else vnpv - leg.npv
                return self._session_outputs(npv, solution)
        elif op is Operation.GREEKS:
            if pr is None:
                scale = lambda g: g                                            # noqa: E731
            else:
                scale = lambda g: {k: pr * g[k] for k in _GREEK_KEYS}          # noqa: E731
            if knock_out:
                def compose(outs):
                    v = scale(outs[0])
                    out = {k: v[k] - outs[1][k] for k in _GREEK_KEYS}
                    if constant:
                        out["price"] = v["price"] + constant - outs[1]["price"]
                    return out
            else:
                def compose(outs):
                    return scale(outs[0])
        else:
            if pr is None:
                scale = lambda p: p                                            # noqa: E731
            else:
                scale = lambda p: pr * p                                       # noqa: E731
            if knock_out:
                def compose(outs):
                    if constant:
                        return scale(outs[0]) + constant - outs[1]
                    return scale(outs[0]) - outs[1]
            else:
                def compose(outs):
                    return scale(outs[0])
        description = ("knock-in = participation × vanilla − knock-out" if knock_out
                       else "knocked in = participation × vanilla")
        return CompositeProblem(parts=tuple(parts), compose=compose, request=request,
                                description=description)

    @staticmethod
    def _vanilla_product(product):
        # _price_vanilla / _calculate_greeks_vanilla: the product construction, verbatim
        from quantark.asset.equity.product.option import EuropeanVanillaOption

        return EuropeanVanillaOption(
            strike=product.strike,
            option_type=product.option_type,
            maturity=product.maturity,
            exercise_date=product.exercise_date,
            settlement_date=product.settlement_date,
            settlement_convention=product.settlement_convention,
            contract_multiplier=product.contract_multiplier,
        )

    def _knock_out_product(self, product):
        raise NotImplementedError

    def _participation(self, product):
        raise NotImplementedError


class BarrierAdapter(_KnockInAdapter):
    """``barrier_pde_solver.py``."""

    _marches_expiry = True

    def _product_class(self):
        from quantark.asset.equity.product.option.barrier_option import BarrierOption
        return BarrierOption

    def _rebate_at_valuation(self, product, env):
        solver = self.solver
        maturity = product.get_maturity(env)  # noqa: F841  (read as price() did: an expired dated product raises)
        settlement_time = (
            solver._event_payment_time(product, env, 0.0)
            if product.pay_at_hit
            else solver._terminal_payment_time(product, env)
        )
        return solver._cashflow_value_at_time(
            pricing_env=env,
            cashflow=product.rebate,
            current_time=0.0,
            settlement_time=settlement_time,
        ) * solver._multiplier(product)

    def _hit_price(self, product, env):
        return self._rebate_at_valuation(product, env) if product.is_knock_out else None

    def _continuous_hit_record(self, product, env) -> EventRecord:
        return EventRecord(*self.solver._sides(product, product.barrier),
                           self._rebate_at_valuation(product, env) if product.is_knock_out else 0.0, EventOp.SET)

    def observation_maps(self, product, env, layout, tau) -> None:
        # Discrete-monitoring indices on the bound layout (the 0.6.0 grid-build override)
        self.solver._setup_observation_indices(
            product,
            env,
            tau,
            layout.time.t,
            resolve_kwargs=self.solver._observation_resolve_kwargs(product),
        )
        # the far-field row's observations (spec 3C decision 9): after the valuation instant, in time order
        self.solver._far_field_timeline = self.solver._observation_timeline(product, env)

    def _knock_out_product(self, product):
        # _price_knock_out / _calculate_greeks_knock_out, verbatim
        from quantark.asset.equity.product.option.barrier_option import BarrierOption
        from quantark.util.enum import BarrierType

        if product.barrier_type == BarrierType.UP_IN:
            ko_type = BarrierType.UP_OUT
        elif product.barrier_type == BarrierType.DOWN_IN:
            ko_type = BarrierType.DOWN_OUT
        else:
            ko_type = product.barrier_type

        schedule = product.observation_schedule
        if schedule is not None:
            # the leg pays the knock-in's one rebate on every record (validate refused any other payoff)
            import dataclasses
            from quantark.asset.equity.product.option.observation_schedule import ObservationSchedule
            schedule = ObservationSchedule(records=[dataclasses.replace(r, payoff=product.rebate) for r in schedule.records],
                                           aggregation_mode=schedule.aggregation_mode, frequency=schedule.frequency)
        return BarrierOption(
            strike=product.strike,
            option_type=product.option_type,
            barrier=product.barrier,
            barrier_type=ko_type,
            maturity=product.maturity,
            exercise_date=product.exercise_date,
            settlement_date=product.settlement_date,
            rebate=product.rebate,          # the leg carries R, paid at maturity: a knock-in's rebate is known then
            participation_rate=product.participation_rate,
            pay_at_hit=False,
            observation_type=product.observation_type,
            observation_dates=product.observation_dates,
            observation_schedule=schedule,
            settlement_convention=product.settlement_convention,
            contract_multiplier=product.contract_multiplier,
        )

    def _participation(self, product):
        return product.participation_rate

    def segment_plan(self, prepared):
        from quantark.asset.equity.engine.pde.barrier_pde_solver import BarrierPDESolver
        return self._barrier_segment_plan(prepared, BarrierAdapter, BarrierPDESolver)

    def _segment_every_step(self, prepared) -> bool:
        # BarrierPDESolver._apply_step_modifications: continuous monitoring applies the event on every step
        return self.solver._monitored_continuously(prepared.product)

    def _segment_observes(self, prepared, j) -> bool:
        # EXPIRY observes at maturity only (the terminal); DISCRETE at its nodes
        return (prepared.product.observation_type != ObservationType.EXPIRY
                and j in self.solver._observation_indices)

    def _segment_current_time(self, prepared, tau):
        solver, product = self.solver, prepared.product
        total_tau = (
            solver._total_tau
            if solver._total_tau > 0
            else product.get_maturity(prepared.env)
        )
        return solver._current_time(total_tau, tau)


class DoubleBarrierAdapter(_KnockInAdapter):
    """``double_barrier_pde_solver.py``: no EXPIRY check; the vanilla carries no participation."""

    def _product_class(self):
        from quantark.asset.equity.product.option.double_barrier_option import DoubleBarrierOption
        return DoubleBarrierOption

    def _hit_price(self, product, env):
        """A knock-out hit now: the rebate, paid at the terminal payment time as the forward leg and the discrete
        records pay it (T17 R30), or now with ``pay_at_hit``."""
        if not product.is_knock_out:
            return None
        solver = self.solver
        settlement_time = (
            solver._event_payment_time(product, env, 0.0)
            if getattr(product, "pay_at_hit", False)
            else solver._terminal_payment_time(product, env)
        )
        return solver._cashflow_value_at_time(
            env,
            product.rebate,
            0.0,
            settlement_time,
        ) * solver._multiplier(product)

    def _continuous_hit_record(self, product, env) -> EventRecord:
        return EventRecord(product.lower_barrier, product.upper_barrier,
                           self._hit_price(product, env) if product.is_knock_out else 0.0, EventOp.SET)

    def _knock_out_product(self, product):
        from quantark.asset.equity.product.option.double_barrier_option import DoubleBarrierOption
        from quantark.util.enum import DoubleBarrierType

        return DoubleBarrierOption(
            strike=product.strike,
            option_type=product.option_type,
            upper_barrier=product.upper_barrier,
            lower_barrier=product.lower_barrier,
            barrier_type=DoubleBarrierType.KNOCK_OUT,
            maturity=product.maturity,
            exercise_date=product.exercise_date,
            settlement_date=product.settlement_date,
            rebate=product.rebate,          # the leg carries R, paid at maturity (spec 3C §5.2 (a))
            pay_at_hit=False,               # a knock-in's rebate is known at maturity only
            observation_type=product.observation_type,
            observation_dates=product.observation_dates,
            observation_schedule=product.observation_schedule,
            settlement_convention=product.settlement_convention,
            contract_multiplier=product.contract_multiplier,
        )

    def _participation(self, product):
        return None     # _price_vanilla multiplies by nothing (not by 1.0)

    def segment_plan(self, prepared):
        from quantark.asset.equity.engine.pde.double_barrier_pde_solver import DoubleBarrierPDESolver
        return self._barrier_segment_plan(prepared, DoubleBarrierAdapter, DoubleBarrierPDESolver)

    def _replication_legs(self, product) -> list:
        from .expiry_replication import double_barrier_legs
        return double_barrier_legs(product)

    def _replication_multiplier(self, product) -> float:
        return self.solver._multiplier(product)


class _TouchAdapter(_BarrierFamilyAdapter):
    """One-touch and double one-touch: a touched one-touch pays the rebate, a touched no-touch nothing."""

    def validate(self, product, env, request, lifecycle_state) -> None:
        super().validate(product, env, request, lifecycle_state)
        if request.operation in _CHECKED:
            refuse_no_touch_record_payoff(product)      # one rule for every route (2026-10-15)

    def _is_touch_paying(self, product) -> bool:
        raise NotImplementedError

    def _touched_value(self, product, env):
        solver = self.solver
        settlement_time = (
            solver._event_payment_time(product, env, 0.0)
            if product.payment_at_hit
            else solver._terminal_payment_time(product, env)
        )
        return solver._cashflow_value_at_time(
            env,
            product.rebate,
            0.0,
            settlement_time,
        )



class OneTouchAdapter(_TouchAdapter):
    """``one_touch_pde_solver.py``."""

    def _product_class(self):
        from quantark.asset.equity.product.option.one_touch_option import OneTouchOption
        return OneTouchOption

    def _is_touch_paying(self, product) -> bool:
        return product.is_one_touch

    def _continuous_hit_record(self, product, env) -> EventRecord:
        return EventRecord(*self.solver._sides(product, product.barrier),
                           self._touched_value(product, env) if product.is_one_touch else 0.0, EventOp.SET)

    def _replication_legs(self, product) -> list:
        from .expiry_replication import one_touch_legs
        return one_touch_legs(product)

    def segment_plan(self, prepared):
        from quantark.asset.equity.engine.pde.one_touch_pde_solver import OneTouchPDESolver
        return self._barrier_segment_plan(prepared, OneTouchAdapter, OneTouchPDESolver)


class DoubleOneTouchAdapter(_TouchAdapter):
    """``double_one_touch_pde_solver.py``."""

    def _product_class(self):
        from quantark.asset.equity.product.option.double_one_touch_option import DoubleOneTouchOption
        return DoubleOneTouchOption

    def _is_touch_paying(self, product) -> bool:
        return product.is_double_one_touch

    def _continuous_hit_record(self, product, env) -> EventRecord:
        return EventRecord(product.lower_barrier, product.upper_barrier,
                           self._touched_value(product, env) if product.is_double_one_touch else 0.0, EventOp.SET)

    def _replication_legs(self, product) -> list:
        from .expiry_replication import double_one_touch_legs
        return double_one_touch_legs(product)

    def segment_plan(self, prepared):
        from quantark.asset.equity.engine.pde.double_one_touch_pde_solver import DoubleOneTouchPDESolver
        return self._barrier_segment_plan(prepared, DoubleOneTouchAdapter, DoubleOneTouchPDESolver)
