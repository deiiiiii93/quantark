"""The QUAD V1 backward march shared by the five autocallable marches (spec D4 c, d).

Every march walks the merged time nodes from maturity back to the valuation instant. At each node it applies the
product's observation (knock-out / knock-in / coupon / reset events) and then rolls the value surfaces back one step.
The product rules are hooks; this module owns the walk and the two-state roll-back:

- ``_diffuse_two_state``: one step of the note's two states. The knocked-in surface ``v_in`` is diffused by the FFT
  kernel. The not-yet-knocked-in surface ``v_out`` is diffused by the same kernel, or, under continuous knock-in, by
  the Brownian-bridge step, which reads ``v_in`` at the observation slice (before ``v_in`` is rolled back).
- ``_march_backward``: the walk ``step_index = n .. 1`` calling ``observe`` -> ``after_event`` -> ``diffuse``.

``V1MarchMixin`` is a base of ``SnowballQuadEngine``. Diffusions go through ``self._diffuse_fft`` and
``self._diffuse_with_bridge``, so a test that patches them on the engine class or instance still reaches every march.
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Tuple


class V1MarchMixin:
    """The backward march of the QUAD V1 autocallable engines (a base of ``SnowballQuadEngine``)."""

    def _diffuse_two_state(self, v_out, v_in, step, math_utils, bridge: Optional[Tuple[float, bool]] = None, *,
                           diffuse_out: bool = True):
        """Roll ``(v_out, v_in)`` back one step (``step``: a ``StepKernel``); returns the new ``(v_out, v_in)``.

        ``bridge``: ``(log knock-in barrier, is_reverse)`` under continuous knock-in monitoring, ``None`` otherwise.
        ``diffuse_out=False`` holds ``v_out`` as it is (a state that has stopped living, KO-reset's first schedule
        past its end) and rolls back ``v_in`` alone. Either surface may be one row or rows x points.
        """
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

        times = march.times
        for step_index in range(len(times), 0, -1):
            obs_time = times[step_index - 1]
            state = observe(step_index, obs_time, state)
            step = self._step_kernel(march, step_index)
            if after_event is not None:
                after_event(step_index, obs_time, step, state)
            state = diffuse(step_index, obs_time, step, state)
        return state
