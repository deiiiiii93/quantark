"""European vanilla (``european_pde_solver.py``): the facade's checks, lifecycle and expiry outcomes."""
from __future__ import annotations

from quantark.util.exceptions import PricingError

from ..prepare import Operation, TerminalOutcome
from .base import FamilyAdapter

__all__ = ["EuropeanAdapter"]

#: The operations the solver's facades define; the session seam follows ``price`` (spec 3C decision 29).
_FACADE = (Operation.PRICE, Operation.GREEKS, Operation.SESSION_OUTPUTS)
#: The operations ``validate`` checks: the facades and a value surface (it refuses what price refuses).
_CHECKED = _FACADE + (Operation.VALUE_SURFACE,)


class EuropeanAdapter(FamilyAdapter):
    """``price`` / ``calculate_greeks`` moved verbatim."""

    def validate(self, product, env, request, lifecycle_state) -> None:
        if request.operation not in _CHECKED:
            return
        from quantark.asset.equity.engine.settlement_support import validate_settlement_capability
        from quantark.asset.equity.product.option import EuropeanVanillaOption

        if (request.operation in (Operation.PRICE, Operation.VALUE_SURFACE)
                and not isinstance(product, EuropeanVanillaOption)):
            raise PricingError(
                f"EuropeanPDESolver only supports EuropeanVanillaOption, "
                f"got {type(product).__name__}"
            )
        validate_settlement_capability(self.solver, product, lifecycle_state)

    def terminal_outcome(self, product, env, request, lifecycle_state):
        if request.operation not in _FACADE:
            return super().terminal_outcome(product, env, request, lifecycle_state)
        from quantark.asset.equity.engine.settlement_support import (pending_receivable_pv,
                                                                     resolve_terminal_timing,
                                                                     terminal_lifecycle_pv)
        solver = self.solver
        greeks = request.operation is Operation.GREEKS
        session = request.operation is Operation.SESSION_OUTPUTS       # as PRICE, with no grid (spec 3C §5.6)
        fixed_pv = terminal_lifecycle_pv(lifecycle_state, env)
        if fixed_pv is not None:
            if session:
                return TerminalOutcome("lifecycle", self._session_outputs(fixed_pv, None))
            return TerminalOutcome("lifecycle",
                                   {"price": fixed_pv, "delta": 0.0, "gamma": 0.0} if greeks else fixed_pv)
        timing = resolve_terminal_timing(product, env)
        if product.get_maturity(env) > 0.0:
            return None
        if greeks:
            out = {
                "price": solver._calculate_intrinsic(product, env.spot) * timing.delay_df,
                "delta": solver._intrinsic_delta(product, env.spot) * timing.delay_df,
                "gamma": 0.0,
            }
            out["price"] += pending_receivable_pv(lifecycle_state, env)
            return TerminalOutcome("expired", out)
        contingent = solver._calculate_intrinsic(product, env.spot) * timing.delay_df
        if session:
            return TerminalOutcome("expired", self._session_outputs(
                contingent + pending_receivable_pv(lifecycle_state, env), None))
        return TerminalOutcome("expired", contingent + pending_receivable_pv(lifecycle_state, env))

    def read(self, prepared, result):
        out = super().read(prepared, result)
        if prepared.request.operation not in _FACADE:
            return out
        from quantark.asset.equity.engine.settlement_support import pending_receivable_pv

        # where price / calculate_greeks added it after the base result
        pending = pending_receivable_pv(prepared.lifecycle_state, prepared.env)
        if prepared.request.operation is Operation.SESSION_OUTPUTS:
            if not pending:                                       # stateless: the npv keeps its bits
                return out
            solution = out.solution if out.solution is None else out.solution._replace(cash=pending)
            return self._session_outputs(out.npv + pending, solution)
        if prepared.request.operation is Operation.GREEKS:
            out["price"] += pending
            return out
        return out + pending

    # --- segment march (adopt-numba spec D5, A2) ----------------------------------------------
    #
    # A European step is the solve alone: ``after_solve`` calls the solver's ``_apply_step_modifications``, the base
    # no-op, and ``step_events`` is empty. Every step j > 0 is plain and carries no op; the rows
    # (``set_boundary_conditions``) are time-only, so the driver writes them ahead. The group is SPARSE_LU on the
    # flat-vol route (solved on the banded system in the segment march, D8) and BANDED on the local-vol route.

    #: The solver methods the plan stands in for (the rows written ahead, the no-op step stage)
    _SEGMENT_STAGES = ("set_boundary_conditions", "_apply_step_modifications")

    def segment_plan(self, prepared):
        return self._european_segment_plan(prepared, EuropeanAdapter)

    def _european_segment_plan(self, prepared, adapter_cls):
        from quantark.asset.equity.engine.pde.base_pde_solver import BasePDESolver
        from quantark.asset.equity.engine.pde.european_pde_solver import EuropeanPDESolver
        from ..segment.plan import SegmentPlan, Unsupported, exact_plan

        refused = exact_plan(self, adapter_cls, EuropeanPDESolver, self._SEGMENT_STAGES)
        if refused is not None:
            return refused
        if EuropeanPDESolver._apply_step_modifications is not BasePDESolver._apply_step_modifications:
            return Unsupported("EuropeanPDESolver: its step stage is not the base no-op")
        # a plain step has no event: the value surface's pre column is the post column
        return SegmentPlan(name=type(self).__name__, bind=_bind_plain_segments, value_surface=True)


def _bind_plain_segments(prepared, states):
    """Every step j > 0 plain, no op (a family whose after-solve stage does nothing)."""
    from ..segment.plan import BoundPlan, plain_steps
    plain, ops, reasons = plain_steps(prepared, lambda j: False)
    return BoundPlan(plain=plain, ops=ops, reasons=reasons)
