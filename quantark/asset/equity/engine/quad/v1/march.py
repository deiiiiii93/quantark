"""The QUAD V1 backward march shared by the five autocallable marches (spec D4 c, d).

Every march walks the merged time nodes from maturity back to the valuation instant. At each node it applies the
product's observation (knock-out / knock-in / coupon / reset events) and then rolls the value surfaces back one step.
The product rules are hooks; this module owns the walk and the two-state roll-back:

- ``_diffuse_two_state``: one step of the note's two states. The knocked-in surface ``v_in`` is diffused by the FFT
  kernel. The not-yet-knocked-in surface ``v_out`` is diffused by the same kernel, or, under continuous knock-in, by
  the Brownian-bridge step, which reads ``v_in`` at the observation slice (before ``v_in`` is rolled back).
- ``_march_backward``: the walk ``step_index = n .. 1`` calling ``observe`` -> ``after_event`` -> ``diffuse``.
- ``_maturity_payoff_arrays`` and its one-sided parts evaluate redemption on the lattice. A fixed rebate needs
  only one product call.

``V1MarchMixin`` is a base of ``SnowballQuadEngine``. Diffusions go through ``self._diffuse_fft`` and
``self._diffuse_with_bridge``, so a test that patches them on the engine class or instance still reaches every march.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Callable, Optional, Tuple

import numpy as np

from quantark.asset.equity.product.option.accrual import accrual_guard_once
from quantark.asset.equity.product.option.phoenix_option import PhoenixOption
from quantark.asset.equity.product.option.snowball_option import SnowballOption


def _node_sweep(product, spot_values, payoff: Callable[[float], float]) -> np.ndarray:
    """``np.array([payoff(s) for s in spot_values], dtype=float)``, with ``product``'s accrual staleness guard checked
    once for the whole sweep (``accrual_guard_once``: nothing mutates the product between two node calls)."""
    with accrual_guard_once(product):
        return np.array([payoff(spot_value) for spot_value in spot_values], dtype=float)


class V1MarchMixin:
    """The backward march of the QUAD V1 autocallable engines (a base of ``SnowballQuadEngine``)."""

    @contextmanager
    def _terminal_memo_scope(self):
        """One statistics call's memo of the terminal redemption sweeps (``_terminal_cash``): ``calculate_event_stats``
        prices (``pv``) and then seeds its own march on the same nodes, so each product sweep runs once per call.
        Dropped on exit; a clone starts without one (``_fresh_solve_caches``)."""
        owner = self.__dict__.get("_terminal_memo") is None
        if owner:
            self._terminal_memo = {}
        try:
            yield
        finally:
            if owner:
                self._terminal_memo = None

    @contextmanager
    def _statistics_call(self):
        """One ``calculate_event_stats`` call: its terminal memo (``_terminal_memo_scope``), and on exit the step
        kernels of the march log it keeps (``_last_v1_march``) released: the log keeps its lattice for inspection, a
        later pass over it rebuilds the kernels (the same arrays), and an engine holds no solve's kernels between
        calls."""
        try:
            with self._terminal_memo_scope():
                yield
        finally:
            log = self.__dict__.get("_last_v1_march")
            if log is not None:
                log.math_utils.step_cache.clear()

    def _terminal_cash(self, side: str, product, pricing_env, spot_values, kwargs: dict, sweep) -> np.ndarray:
        """``sweep()``, or inside ``_terminal_memo_scope`` a copy of the array the same
        sweep returned on the same product and env objects (held, matched by identity), nodes and keywords."""
        memo = self.__dict__.get("_terminal_memo")
        if memo is None:
            return sweep()
        key = (side, id(product), id(pricing_env), np.ascontiguousarray(spot_values, dtype=float).tobytes(),
               tuple(sorted(kwargs.items())))
        hit = memo.get(key)
        if hit is None or hit[0] is not product or hit[1] is not pricing_env:
            if len(memo) >= 16:
                memo.clear()
            hit = memo[key] = (product, pricing_env, sweep())
        return hit[2].copy()

    def _maturity_payoff_v1_cash(self, product, pricing_env, spot_values) -> np.ndarray:
        """The knocked-in maturity redemption ``product.get_maturity_payoff_v1`` at each of ``spot_values``."""
        return self._terminal_cash("v1", product, pricing_env, spot_values, {}, lambda: _node_sweep(
            product, spot_values, lambda spot_value: product.get_maturity_payoff_v1(spot_value, pricing_env=pricing_env)
        ))

    def _maturity_payoff_v0_cash(self, product, pricing_env, spot_values, **v0_kwargs) -> np.ndarray:
        """The not-knocked-in maturity redemption ``product.get_maturity_payoff_v0`` at each of ``spot_values``
        (``v0_kwargs``: the product's extra keywords, e.g. Phoenix's ``accumulated_coupons=0.0``)."""
        def payoff(spot):
            return product.get_maturity_payoff_v0(spot, **v0_kwargs, pricing_env=pricing_env)

        def sweep():
            if (type(product) in (SnowballOption, PhoenixOption) and not product.payoff_config.call_rebate_enabled
                    and len(spot_values) and 'get_maturity_payoff_v0' not in vars(product)):
                return np.full(len(spot_values), payoff(spot_values[0]), dtype=float)
            return _node_sweep(product, spot_values, payoff)

        return self._terminal_cash('v0', product, pricing_env, spot_values, v0_kwargs, sweep)

    def _maturity_payoff_arrays(self, product, pricing_env, spot_values, **v0_kwargs):
        """``(v1_cash, v0_cash)``: the knocked-in then the not-knocked-in maturity redemption at each of
        ``spot_values`` -- every node's ``v1`` call, then every node's ``v0`` call (the seeds' historical order)."""
        v1_cash = self._maturity_payoff_v1_cash(product, pricing_env, spot_values)
        v0_cash = self._maturity_payoff_v0_cash(product, pricing_env, spot_values, **v0_kwargs)
        return v1_cash, v0_cash

    def _diffuse_two_state(self, v_out, v_in, step, math_utils, bridge: Optional[Tuple[float, bool]] = None, *,
                           diffuse_out: bool = True):
        """Roll ``(v_out, v_in)`` back one step (``step``: a ``StepKernel``); returns the new ``(v_out, v_in)``.

        ``bridge``: ``(log knock-in barrier, is_reverse)`` under continuous knock-in monitoring, ``None`` otherwise.
        ``diffuse_out=False`` holds ``v_out`` as it is (a state that has stopped living, KO-reset's first schedule
        past its end) and rolls back ``v_in`` alone. Either surface may be one row or rows x points.
        """
        if bridge is None and diffuse_out and v_out.shape == v_in.shape and v_out.ndim in (1, 2):
            # both surfaces as the rows of ONE diffusion (row-wise transforms, elementwise operators: each row is
            # the result its own call gives); price and statistics both step through here
            rows = np.array((v_out, v_in)) if v_out.ndim == 1 else np.concatenate((v_out, v_in))
            rolled = self._diffuse_fft(rows, math_utils, step.omega, step.prefactor, step.alpha, step.beta, step.tau)
            if v_out.ndim == 1:
                return rolled[0], rolled[1]
            half = rolled.shape[0] // 2
            return rolled[:half], rolled[half:]
        # The bridge correction samples BOTH surfaces at this step's slice, so retain the knocked-in surface before
        # it is rolled back.
        v_in_at_obs = v_in
        v_in = self._diffuse_fft(v_in, math_utils, step.omega, step.prefactor, step.alpha, step.beta, step.tau)
        if not diffuse_out:
            return v_out, v_in
        if bridge is not None:
            log_ki_barrier, is_reverse = bridge
            v_out = self._diffuse_with_bridge(
                v_out, v_in_at_obs, math_utils, step.omega, step.prefactor, log_ki_barrier,
                step.alpha, step.beta, step.vol, step.dt, step.tau, is_reverse,
            )
        else:
            v_out = self._diffuse_fft(v_out, math_utils, step.omega, step.prefactor, step.alpha, step.beta, step.tau)
        return v_out, v_in

    def _march_backward(
        self,
        march,
        state: Any,
        *,
        observe: Callable[[int, float, Any], Any],
        after_event: Optional[Callable[[int, float, Any, Any], None]] = None,
        diffuse: Optional[Callable[[int, float, Any, Any], Any]] = None,
        bridge: Optional[Tuple[float, bool]] = None,
    ):
        """Walk ``march`` (a ``MarchGrid``) from maturity back to the valuation instant; returns the final state.

        For ``step_index = len(march.times) .. 1``, at ``obs_time = march.times[step_index - 1]``:

        1. ``state = observe(step_index, obs_time, state)``: the product's event at the node (and anything the
           product records there: backward grids, the exact first step's inputs at ``step_index == 1``);
        2. ``step = self._step_kernel(march, step_index)``;
        3. ``after_event(step_index, obs_time, step, state)`` if given: side effects only, before the roll-back
           (a statistics march's adjoint log, the transition readout's inputs);
        4. ``state = diffuse(step_index, obs_time, step, state)``: the roll-back to the previous node. The default
           treats ``state`` as the pair ``(v_out, v_in)`` and applies ``_diffuse_two_state`` with ``bridge``.

        ``state`` is opaque to the walk: a pair, or any product state (memory-state lists, extra rows) whose
        ``diffuse`` hook applies ``_diffuse_two_state`` to each of its pairs.
        """
        if diffuse is None:
            def diffuse(step_index, obs_time, step, state):
                v_out, v_in = state
                return self._diffuse_two_state(v_out, v_in, step, march.math_utils, bridge)

        if self.params.readout == "cubic" and not self._first_step_exact(float(march.tau[1]), march.math_utils.h):
            march.math_utils.bind_cubic_readout(bridge)
        times = march.times
        for step_index in range(len(times), 0, -1):
            obs_time = times[step_index - 1]
            state = observe(step_index, obs_time, state)
            step = self._step_kernel(march, step_index)
            if after_event is not None:
                after_event(step_index, obs_time, step, state)
            state = diffuse(step_index, obs_time, step, state)
        return state
