"""The DCN on the core (spec 3C §5.4): two surfaces - alive (never knocked in) and ki (knocked in) - advanced as
one banded group; the contract's events at each daily date as one projection per surface; Dirichlet rows from the
contract's certain outcomes at the edges."""
from __future__ import annotations

import numpy as np

from quantark.asset.equity.product.option.dcn_grid import build_dcn_grid_context
from quantark.priceenv.term_sampling import make_df_fn
from quantark.util.enum.engine_enums import EventProjectionMode
from quantark.util.exceptions import PricingError

from ..groups import VALUE, Backend, ColumnGroup
from ..prepare import Operation, TerminalOutcome
from .base import FamilyAdapter, capture_value_surface_pre, refuse_value_surface

__all__ = ["DCNAdapter", "DCNEvents"]


class DCNEvents:
    """One solve's contract on its layout: cash per observation, events per date, edge rows per time."""

    def __init__(self, solver, product, env, layout, fold=None):
        self.solver, self.product, self.env, self.layout = solver, product, env, layout
        self.ctx = ctx = build_dcn_grid_context(product, env)
        self.df = make_df_fn(env)
        # folded cash legs (a PRICE request's ``fold``, price_folded only): bound to this solve's rows, buyer-view
        self.fold = None if fold is None else _bind(fold, ctx)
        time = layout.time
        self.node_of = {float(t): time.step_at(float(t)) for t in ctx.times[1:-1]}
        self.event_nodes = frozenset(self.node_of.values())
        self.obs_at_node = {self.node_of[float(ctx.times[c])]: j
                            for j, c in enumerate(ctx.obs_cols) if 0 < c < ctx.times.size - 1}
        s = self.s = layout.spatial.s
        self.ki_mask, self.ko_mask, self.cp_mask = s <= product.ki_barrier, s >= product.ko_barrier, s >= product.coupon_barrier
        self.T = float(time.t[-1])
        self.nodal = solver._base_family_projection() is EventProjectionMode.NODAL

    def amounts(self, j, t_obs):
        """(coupon, knock-out) cash at observation ``j`` valued at its date, as today's ``event_amounts``."""
        p, ctx, df = self.product, self.ctx, self.df
        cpn = ko = None
        if ctx.obs_is_coupon[j]:
            cpn = p.participation * p.coupon_rate * ctx.coupon_accruals[j] * p.notional * (df(ctx.coupon_pay_times[j]) / df(t_obs))
        if ctx.obs_is_ko[j]:
            if self.fold is None:
                ko = p.participation * p.ko_coupon_rate * ctx.ko_accruals[j] * p.notional * (df(ctx.ko_pay_times[j]) / df(t_obs))
            else:   # the folded knock-out cash joins the knock-out coupon, paid on its date
                ko = ((p.participation * p.ko_coupon_rate * ctx.ko_accruals[j] * p.notional + self.fold.ko[j])
                      * (df(ctx.ko_pay_times[j]) / df(t_obs)))
        return cpn, ko

    def apply(self, v0, v1, j, t_obs):
        """The contract at one date (backward order coupon, knock-out, knock-in); ``j`` None: knock-in only."""
        cpn, ko = (None, None) if j is None else self.amounts(j, t_obs)
        return self.apply_amounts(v0, v1, cpn, ko)

    def apply_amounts(self, v0, v1, cpn, ko):
        """``apply`` with the date's (coupon, knock-out) cash given (``None``: that event is not active); affine in
        ``(v0, v1, cpn, ko)``, acting on axis 0 (the statistics' forward pass reads its operators from it)."""
        from quantark.asset.equity.engine.pde.dcn_pde_solver import apply_dcn_events
        from quantark.asset.equity.engine.pde.grid.events import project_between, project_piecewise
        p, sp = self.product, self.layout.spatial
        if self.nodal:                                   # decision 23: the legacy masks
            return apply_dcn_events(v0, v1, self.cp_mask, self.ko_mask, self.ki_mask, cpn, ko)
        if ko is not None:
            v1 = project_between(sp, p.ko_barrier, True, np.full_like(v1, ko), v1)
        thresholds = sorted({p.ki_barrier} | ({p.coupon_barrier} if cpn is not None else set())
                            | ({p.ko_barrier} if ko is not None else set()))
        branches = []
        for r in range(len(thresholds) + 1):
            lo = 0.0 if r == 0 else thresholds[r - 1]
            if r == 0:
                branches.append(v1)                       # below the knock-in barrier
            elif ko is not None and lo >= p.ko_barrier:
                branches.append(np.full_like(v0, ko))     # knock-out has priority over the coupon
            elif cpn is not None and lo >= p.coupon_barrier:
                branches.append(v0 + cpn)
            else:
                branches.append(v0)
        return project_piecewise(sp, thresholds, branches), v1

    def rows(self, t):
        """((alive, ki) at the lower edge, (alive, ki) at the upper edge) just after the events of time ``t``."""
        p, ctx, df, solver, env = self.product, self.ctx, self.df, self.solver, self.env
        s_lo = float(self.s[0])
        # lower edge: knock-in at the next date is certain and no knock-out: the loss put deep in the money, on the
        # edge carried forward to the horizon (spec 3A §5.10's forward factors)
        fwd = s_lo * solver._carry_df_between_times(env, t, self.T) / solver._df_between_times(env, t, self.T)
        fold = self.fold
        if fold is None:
            loss = -(p.notional / p.initial_price) * p.participation * max(p.k_loss - fwd, 0.0) * df(ctx.loss_pay_time) / df(t)
        else:   # the knocked-in survivor's folded maturity cash beside its loss leg
            loss = ((-(p.notional / p.initial_price) * p.participation * max(p.k_loss - fwd, 0.0) + fold.ki)
                    * df(ctx.loss_pay_time) / df(t))
        # upper edge: knock-out at the next eligible observation is certain; alive also collects the coupons before it
        ki_up = alive_up = 0.0
        for j, c in enumerate(ctx.obs_cols):
            t_obs = float(ctx.times[c])
            if t_obs <= t:
                continue
            cpn, ko = self.amounts(j, t_obs)
            if ko is not None:
                ki_up += ko * df(t_obs) / df(t)
                alive_up += ko * df(t_obs) / df(t)
                break
            if cpn is not None:
                alive_up += cpn * df(t_obs) / df(t)
        else:
            if fold is not None:
                # no knock-out left: the edge survives to the loss-leg settlement on its own branch
                alive_up += fold.no_ki * df(ctx.loss_pay_time) / df(t)
                ki_up += fold.ki * df(ctx.loss_pay_time) / df(t)
        return (loss, loss), (alive_up, ki_up)

    def edge_terms(self, t):
        """The outcomes behind ``rows(t)`` (unfolded), for the statistics (D23: the statistics describe the price's
        own rows): ``(lower, upper_alive, upper_ki)``.

        ``lower``: the loss row's value (both surfaces): a certain knock-in at the next daily date, settled knocked
        in. ``upper_alive``: ``(coupon rows, knock-out row or None)`` -- the fixed coupons collected before the next
        eligible knock-out observation, then that knock-out (``None``: no knock-out left, the edge matures never
        knocked in). ``upper_ki``: the next knock-out row, or ``None`` (the edge settles knocked in, worth 0 there).
        """
        if self.fold is not None:
            raise PricingError("the statistics read the unfolded rows")
        p, ctx, df, solver, env = self.product, self.ctx, self.df, self.solver, self.env
        s_lo = float(self.s[0])
        fwd = s_lo * solver._carry_df_between_times(env, t, self.T) / solver._df_between_times(env, t, self.T)
        loss = -(p.notional / p.initial_price) * p.participation * max(p.k_loss - fwd, 0.0) * df(ctx.loss_pay_time) / df(t)
        coupons, ko_row = [], None
        for j, c in enumerate(ctx.obs_cols):
            if float(ctx.times[c]) <= t:
                continue
            if ctx.obs_is_ko[j]:
                ko_row = j
                break
            if ctx.obs_is_coupon[j]:
                coupons.append(j)
        return loss, (tuple(coupons), ko_row), ko_row


def _bind(fold, ctx):
    """``fold`` bound to the DCN's rows (``dcn_valuation.bind_dcn_fold``, fail closed)."""
    from quantark.asset.equity.engine.dcn_valuation import bind_dcn_fold
    return bind_dcn_fold(fold, ctx)


def _receivables(product, env, lifecycle_state):
    """The validated lifecycle state's (pending PV, terminal), or ``None`` (W14, ``dcn_valuation``)."""
    from quantark.asset.equity.engine.dcn_valuation import resolve_dcn_lifecycle_state
    return resolve_dcn_lifecycle_state(product, env, lifecycle_state)


class DCNAdapter(FamilyAdapter):
    """``DCNPDEEngine`` (spec 3C §5.4). A ``DCNLifecycleState`` (W14) adds its pending receivables to the price
    (greeks unchanged); a knocked-out or matured one prices them alone, flat, without a march."""

    def validate(self, product, env, request, lifecycle_state) -> None:
        from quantark.asset.equity.engine.settlement_support import validate_settlement_capability
        from quantark.asset.equity.product.option.dcn_option import DCNOption
        if not isinstance(product, DCNOption):
            raise PricingError(f"{type(self.solver).__name__} only supports DCNOption")
        validate_settlement_capability(self.solver, product, lifecycle_state)
        _receivables(product, env, lifecycle_state)
        if request.fold is not None and request.operation is not Operation.PRICE:
            from quantark.execution.errors import CapabilityError
            raise CapabilityError("folded cash legs price a PRICE operation only (price_folded)")

    def terminal_outcome(self, product, env, request, lifecycle_state):
        """The valuation-date row when it ends the contract (``dcn_valuation``, pointwise at the spot, Q2): the final
        observation date (W10: the settled final row; greeks = its slope, gamma 0, Q6) or a knock-out today (W10b:
        the knock-out coupon; greeks 0). A knocked-out / matured lifecycle state: its pending receivables, greeks 0.
        Any other date marches."""
        from quantark.asset.equity.engine.dcn_valuation import observe_valuation_row, settled_row_delta
        state = _receivables(product, env, lifecycle_state)
        if request.operation is Operation.VALUE_SURFACE:
            # no grid: a knocked-out / matured lifecycle state, the final observation date, a knock-out today
            if state is not None and state.terminal:
                refuse_value_surface(self.solver, "the lifecycle state is knocked out or matured")
            row = observe_valuation_row(product, env)
            if row is not None and row.ends_contract:
                refuse_value_surface(self.solver, "the final observation date" if row.is_final
                                     else "the contract knocks out at the valuation instant")
            return None
        if state is not None and state.terminal:
            if request.fold is not None:
                from quantark.asset.equity.engine.dcn_valuation import refuse_terminal_fold
                refuse_terminal_fold()
            price = state.pending_pv
            if request.operation is Operation.GREEKS:
                return TerminalOutcome("lifecycle", {"price": price, "delta": 0.0, "gamma": 0.0})
            if request.operation is Operation.SESSION_OUTPUTS:
                return TerminalOutcome("lifecycle", self._session_outputs(price, None))
            return TerminalOutcome("lifecycle", price)
        row = observe_valuation_row(product, env)
        if row is None or not row.ends_contract:
            return None
        reason = "expired" if row.is_final else "knocked_out"
        price = row.pv
        if request.fold is not None:      # the decided event's folded cash, discounted as the row's own (D13)
            from quantark.asset.equity.engine.dcn_valuation import folded_row_cash
            ctx = build_dcn_grid_context(product, env)
            price = price + float(product.direction_sign) * folded_row_cash(
                row, _bind(request.fold, ctx), ctx, make_df_fn(env))
        if state is not None:
            price = price + state.pending_pv
        if request.operation is Operation.GREEKS:
            delta = settled_row_delta(product, env, row) if row.is_final else 0.0
            return TerminalOutcome(reason, {"price": price, "delta": delta, "gamma": 0.0})
        if request.operation is Operation.SESSION_OUTPUTS:
            return TerminalOutcome(reason, self._session_outputs(price, None))
        return TerminalOutcome(reason, price)

    def market_checks(self, product, env, tau) -> None:
        """Today's DCN engine read the term vol at the initial price and never guarded the collapse."""

    def _strike(self, product, env):
        return product.initial_price

    def prepare_events(self, product, env, layout, tau, request):
        return DCNEvents(self.solver, product, env, layout, fold=request.fold)

    def groups(self, product, layout, request) -> tuple:
        return (ColumnGroup("value", ("alive", "ki"), Backend.BANDED, VALUE),)

    def allocate(self, prepared) -> dict:
        shape = (len(prepared.layout.spatial.x), len(prepared.layout.time.t))
        return {"alive": np.zeros(shape), "ki": np.zeros(shape)}

    def terminal(self, prepared, states, captures) -> None:
        ev, p = prepared.events, prepared.product
        if ev.fold is None:
            v1 = (-(p.notional / p.initial_price) * p.participation * np.maximum(p.k_loss - ev.s, 0.0)
                  * ev.df(ev.ctx.loss_pay_time) / ev.df(ev.T))
            v0 = np.zeros_like(v1)
        else:   # folded maturity cash on each survivor branch, at the loss-leg settlement
            settle = ev.df(ev.ctx.loss_pay_time) / ev.df(ev.T)
            v1 = (-(p.notional / p.initial_price) * p.participation * np.maximum(p.k_loss - ev.s, 0.0)
                  + ev.fold.ki) * settle
            v0 = np.full_like(v1, ev.fold.no_ki * settle)
        v0, v1 = ev.apply(v0, v1, len(ev.ctx.obs_cols) - 1, ev.T)
        states["alive"][:, -1], states["ki"][:, -1] = v0, v1

    def boundaries(self, prepared, group, states, j) -> None:
        (a_lo, k_lo), (a_up, k_up) = prepared.events.rows(float(prepared.layout.time.t[j]))
        states["alive"][0, j], states["alive"][-1, j] = a_lo, a_up
        states["ki"][0, j], states["ki"][-1, j] = k_lo, k_up

    def after_solve(self, prepared, group, states, j) -> None:
        pass

    after_solve.noop = True

    def step_events(self, prepared, states, captures, j) -> None:
        capture_value_surface_pre(captures, states, j)     # a value surface's pre columns, before the date's events
        ev = prepared.events
        if j == 0 or j not in ev.event_nodes:
            return
        t_j = float(prepared.layout.time.t[j])
        v0, v1 = ev.apply(states["alive"][:, j].copy(), states["ki"][:, j].copy(), ev.obs_at_node.get(j), t_j)
        states["alive"][:, j], states["ki"][:, j] = v0, v1

    # --- segment march (adopt-numba spec D5, A2) ----------------------------------------------
    #
    # A plain step is one off the daily dates (``j not in event_nodes``): ``step_events`` applies nothing there, so
    # a plain step is the solve alone. The rows are ``DCNEvents.rows`` of the step's time (time-only).

    def segment_plan(self, prepared):
        from quantark.asset.equity.engine.pde.dcn_pde_solver import DCNPDEEngine
        return self._dcn_segment_plan(prepared, DCNAdapter, DCNPDEEngine)

    def _dcn_segment_plan(self, prepared, adapter_cls, solver_cls):
        from ..segment.plan import SegmentPlan, Unsupported, exact_plan
        refused = exact_plan(self, adapter_cls, solver_cls)
        if refused is not None:
            return refused
        if type(prepared.events) is not DCNEvents:
            return Unsupported(f"{type(self).__name__}: events are not the DCN's own")
        return SegmentPlan(name=type(self).__name__, bind=self._bind_dcn_segments, value_surface=True)

    def _bind_dcn_segments(self, prepared, states):
        from ..segment.plan import BoundPlan, plain_steps
        nodes = prepared.events.event_nodes
        plain, ops, reasons = plain_steps(prepared, lambda j: j in nodes)
        return BoundPlan(plain=plain, ops=ops, reasons=reasons)

    # --- value surface (scenario-grid spec D2, D5) ----------------------------------------------
    #
    # The slabs carry ``direction_sign`` (price() applies it in ``read``), so a slab's column read at the spot is
    # price()'s value on the same layout. A daily date's events (coupon, knock-out, knock-in) split pre from post;
    # the valuation column carries none: the march never applies t = 0 (price() decides today's row pointwise at the
    # spot). A knock-in decided today is ``state_at_valuation``; a coupon decided today and a lifecycle state's
    # pending receivables are build-instant cash, in no column (spec A1); a knock-out today has no grid.

    value_surface_in_step_events = True
    value_surface_states = {"alive": "alive", "ki": "ki"}

    def value_surface_state_at_valuation(self, prepared) -> str:
        """price()'s surface at valuation: knocked in when flagged, or monitored today with the spot at or below
        the knock-in barrier."""
        product, spot = prepared.product, prepared.env.spot
        monitored = prepared.events.ctx.valuation_monitored
        knocked_in = bool(product.knocked_in_at_valuation) or (monitored and spot <= product.ki_barrier)
        return "ki" if knocked_in else "alive"

    def value_surface_slabs(self, prepared, result):
        pre, post = super().value_surface_slabs(prepared, result)
        sign = float(prepared.product.direction_sign)        # +1 / -1: the product is exact, as read's sign x price
        return {k: sign * v for k, v in pre.items()}, {k: sign * v for k, v in post.items()}

    def read(self, prepared, result):
        if prepared.request.operation is Operation.VALUE_SURFACE:
            return self.read_value_surface(prepared, result)
        from quantark.asset.equity.engine.pde.base_pde_solver import BranchSolution
        from ..components import validate_readout
        product, env, layout, readout = prepared.product, prepared.env, prepared.layout, prepared.readout
        spot, sign = env.spot, float(product.direction_sign)
        flagged = bool(product.knocked_in_at_valuation)
        monitored = prepared.events.ctx.valuation_monitored     # a closed day / post-close: no knock-in test today
        alive, ki = result.states["alive"][:, 0], result.states["ki"][:, 0]
        column = ki if (flagged or (monitored and spot <= product.ki_barrier)) else alive
        price = sign * readout.price(column, spot, layout)
        validate_readout(price, readout)
        # W10b: a monthly observation on the valuation date, decided pointwise at the spot. The march's t = 0 column
        # is the smooth continuation (step_events never applies t = 0); a knock-out today never marches
        # (terminal_outcome); a coupon today is added here.
        from quantark.asset.equity.engine.dcn_valuation import observe_valuation_row
        ev = prepared.events
        row = observe_valuation_row(product, env, ev.ctx, ev.df)
        if row is not None and row.coupon_paid:
            price = price + sign * row.coupon_pv
        state = _receivables(product, env, prepared.lifecycle_state)
        cash = 0.0 if state is None else state.pending_pv
        if state is not None:
            price = price + cash
        op = prepared.request.operation
        if op is Operation.GREEKS:
            delta, gamma = readout.delta_gamma(column, spot, layout)
            return {"price": price, "delta": sign * delta, "gamma": sign * gamma}
        if op is Operation.SESSION_OUTPUTS:
            solution = None
            if prepared.request.grid:
                today = {}
                if row is not None:          # W10b: the valuation-date row, decided per spot level
                    cpn, ko = ev.amounts(0, 0.0)
                    today = dict(t0_coupon_cash=None if cpn is None else sign * cpn,
                                 t0_coupon_barrier=float(product.coupon_barrier),
                                 t0_ko_cash=None if ko is None else sign * ko,
                                 t0_ko_barrier=float(product.ko_barrier))
                solution = BranchSolution(alive=sign * alive, ki=sign * ki, x_vec=layout.spatial.x,
                                          s_vec=layout.spatial.s, ki_barrier=float(product.ki_barrier),
                                          knocked_in=flagged, t0_monitored=monitored, cash=cash, **today)
            return self._session_outputs(price, solution)
        return price
