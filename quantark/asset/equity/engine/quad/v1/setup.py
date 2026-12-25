"""The setup shared by the five QUAD V1 autocallable backward marches.

Before its backward loop every march builds the same things: the step times (contract instants, the continuous
knock-in grid, opt-in settlement nodes; ``_march_times``), then the per-step rate / dividend / vol, ``dt``, the step
variance ``tau`` and the drift and discount coefficients, the knock-out reachability filter, the lattice (sizing,
alignment, ``QuadratureMath``) and the kernel guard (``_march_setup``, returning a ``MarchGrid``). What differs by
product is passed in, never decided here: the records whose barriers align and resolve the lattice, the levels each
step observes, an optional sizing vol (no production caller since 0.18.0: every engine sizes on the largest step vol),
and the records the reachability filter decides.

``V1SetupMixin`` is a base of ``SnowballQuadEngine``, so every method stays an engine attribute (tests read and
patch ``_merge_times``, ``_insert_settlement_times``, ``_resolve_grid_points``, ``_require_resolved_kernels`` ...
on the engine).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Callable, Optional, Sequence

import numpy as np

from quantark.asset.equity.engine.quad.v1.first_step import SpotCurveRequest
from quantark.asset.equity.engine.quad.v1.local_step import UnderResolvedStepError
from quantark.asset.equity.engine.quad.v1.quad_math import QuadratureMath
from quantark.asset.equity.engine.quad.v1.term_inputs import build_quad_term_params
from quantark.util.enum import ObservationType
from quantark.util.exceptions import PricingError, ValidationError
from quantark.util.numerical import (
    Tolerance,
    merge_time_nodes,
    safe_log,
    same_instant,
    validate_positive,
)

if TYPE_CHECKING:
    from quantark.asset.equity.product.option.snowball_option import SnowballOption


@dataclass(frozen=True)
class V1Sizing:
    """The spatial lattice one V1 solve sizes from its inputs (0.16.0 D2, "freeze sizing at base").

    ``grid_points`` is ``_resolve_grid_points``'s node count (the knock-in spacing rule, the 5001-node cap and rule
    (i)); ``maturity`` and ``vol`` are the inputs of the domain half-width (``QuadratureMath``), so with the node count
    they fix the cell h; ``cell_width`` is the solve's final cell (after the opt-in ``align_cell_stretch``), set once
    the lattice is built. Nothing time-dependent is in it: the exact first step, the local-step mask and the kernel
    guard are decided per solve on the cell (``_require_resolved_kernels``).
    """

    grid_points: int
    maturity: float
    vol: float
    cell_width: Optional[float] = None


class _SizingCaptured(Exception):
    """Raised by a sizing probe (``create_bump_context``) once the base solve has built its lattice: the record is
    all the probe wants, so nothing is marched."""

    def __init__(self, sizing: V1Sizing):
        super().__init__("V1 sizing captured")
        self.sizing = sizing


class _OutsideFrozenSizing(Exception):
    """A bump context on an ``auto_converge`` engine was asked to solve a contract its record was not sized for: the
    caller runs the ladder for it instead (the contract sizes itself, as before 0.16.0)."""


@dataclass(frozen=True)
class MarchGrid:
    """What one V1 backward march runs on (``V1SetupMixin._march_setup``).

    ``times``: the step times in (0, maturity], maturity last; every per-step array is 0-prefixed (index ``k`` is the
    step from ``times[k - 1]`` back to ``times[k - 2]``, or to the valuation instant for ``k = 1``). ``reachable_ko``:
    per knock-out record passed to the reachability filter, whether its trigger is live (empty when no filter runs).
    """

    times: list
    dt: np.ndarray
    rate_vec: np.ndarray
    div_vec: np.ndarray
    vol_vec: np.ndarray
    tau: np.ndarray
    alpha_vec: np.ndarray
    beta_vec: np.ndarray
    reachable_ko: tuple
    math_utils: QuadratureMath
    spot_grid: np.ndarray

    @property
    def grid(self) -> np.ndarray:
        """The lattice's log-moneyness nodes."""
        return self.math_utils.grid

    @property
    def omega_grid(self) -> np.ndarray:
        """The convolution kernel's lattice offsets (``QuadratureMath.z_grid``)."""
        return self.math_utils.z_grid

    @property
    def first_coefficients(self) -> tuple:
        """``(tau, alpha, beta)`` of the first step (valuation -> first event), as floats."""
        return float(self.tau[1]), float(self.alpha_vec[1]), float(self.beta_vec[1])


class V1SetupMixin:
    """The march setup of the QUAD V1 autocallable engines (a base of ``SnowballQuadEngine``)."""

    @staticmethod
    def _ki_continuous(product):
        """Whether the product's knock-in is monitored continuously (a falsy value when it has no knock-in)."""
        return product.has_ki_barrier and (
            product.barrier_config.ki_continuous
            or product.barrier_config.ki_observation_type == ObservationType.CONTINUOUS
        )

    def _market_inputs(self, pricing_env, product, maturity: float, *, finite_div: bool = True) -> tuple:
        """``(rate, div, vol)`` to maturity, validated: a positive vol the quadrature can carry and (``finite_div``)
        a finite dividend yield."""
        rate = pricing_env.get_rate(maturity)
        div = pricing_env.get_div_yield(maturity)
        vol = pricing_env.get_vol(product.strike, maturity)
        validate_positive(vol, "volatility")
        if finite_div and not np.isfinite(div):
            raise ValidationError(f"Dividend yield must be finite, got {div}")
        if vol > 5.0:
            raise ValidationError(f"Volatility too high for quadrature stability: {vol}")
        return rate, div, vol

    def _march_times(
        self,
        pricing_env,
        ko_times: Sequence[float],
        ki_times: Sequence[float],
        maturity: float,
        *,
        ki_continuous: bool,
        settlement_records: Optional[Sequence] = None,
    ) -> list:
        """The march's step times: the contract instants (``_merge_times``), the continuous knock-in grid when the
        knock-in is monitored continuously (engine-added knots never displace a contract instant, contract clock D2),
        and the delayed knock-out settlements of ``settlement_records`` (``_insert_settlement_times``: the CVA
        exposure layer's recording nodes; ``None``: none)."""
        times = self._merge_times(ko_times, ki_times, maturity)
        if ki_continuous:
            from quantark.asset.equity.engine.continuous_ki_support import continuous_time_grid
            contract_times = times
            times, _model = continuous_time_grid(pricing_env, times, self.params)
            # the knots are engine-added nodes: a contract instant is never displaced by one (contract clock D2)
            times = self._merge_times(times, (), maturity, anchors=contract_times)
        if not times:
            raise PricingError(f"Observation time grid is empty for {type(self).__name__}.")
        if settlement_records is not None:
            times = self._insert_settlement_times(times, settlement_records, maturity)
        return times

    #: the spot-greeks curve a solve is serving (``SnowballQuadEngine.calculate_spot_greeks_curve``), else ``None``: a
    #: plain ``price()`` keeps nothing for a curve, and its lattice and event maps are its own
    _spot_curve: Optional[SpotCurveRequest] = None

    def _march_setup(
        self,
        pricing_env,
        product,
        times: Sequence[float],
        *,
        spot: float,
        maturity: float,
        rate: float,
        div: float,
        vol: float,
        ki_times: Sequence[float],
        lattice_targets: Callable[[tuple], tuple],
        level_groups: Sequence,
        reachability_records: Optional[Sequence] = None,
        sizing_vol: Optional[float] = None,
        record_ignored: bool = False,
        require_positive_tau: bool = True,
    ) -> MarchGrid:
        """The setup of one backward march on ``times`` (``_march_times``).

        Product inputs:

        * ``lattice_targets(reachable_ko) -> (align_log, barrier_logs)``: the lattice's alignment target and the
          barrier logs it resolves (``reachable_ko``: the filter's verdicts, empty without a filter);
        * ``level_groups``: the barrier levels each step observes, ``_observed_levels`` groups (the kernel guard);
        * ``ki_times``: the discrete knock-in times the node count resolves (``_resolve_grid_points``); under
          continuous knock-in (none given) the march's own step times, so every bridged step obeys the same
          ``min_diffusion_stddev_cells`` rule as a discrete knock-in step (it was sized for none of them: monthly
          steps at vol 2 % sat at 1.26 cells per deviation);
        * ``reachability_records``: the knock-out records the reachability filter decides (``None``: no filter);
        * ``sizing_vol``: the domain's vol (``None``: the largest per-step vol);
        * ``record_ignored``: record the filtered-out records (``_last_ignored_ko_observation_indices``);
        * ``require_positive_tau``: refuse a step without variance.

        The lattice is built as soon as its inputs are known: before the per-step coefficients when it sizes on a
        given vol and no reachability filter picks its alignment, else after the filter.
        """
        if not ki_times and self._ki_continuous(product):
            ki_times = list(times)

        def lattice(reachable, size_vol):
            align_log, barrier_logs = lattice_targets(reachable)
            sizing = self._size(product, maturity, size_vol, ki_times)
            return self._lattice(sizing, spot=spot, align_log=align_log, barrier_logs=barrier_logs)

        early = sizing_vol is not None and reachability_records is None
        if early:
            math_utils = lattice((), sizing_vol)
        rate_vec, div_vec, vol_vec = self._term_step_params(pricing_env, product.strike, times, rate, div, vol)
        dt = self._build_dt(times)
        reachable_ko: tuple = ()
        if reachability_records is not None:
            reachable_ko = self._reachable_ko_observations(
                reachability_records, times, spot, rate_vec, div_vec, vol_vec, dt, is_reverse=product.is_reverse,
            )
            if record_ignored:
                self._last_ignored_ko_observation_indices = tuple(
                    index for index, active in enumerate(reachable_ko) if not active
                )
        if not early:
            math_utils = lattice(reachable_ko, float(np.max(vol_vec)) if sizing_vol is None else sizing_vol)
        if reachability_records is not None and self._spot_curve is not None:
            # a spot-greeks curve: the knock-outs any of its levels reaches stay in force (the lattice above keeps the
            # base spot's alignment). One observed at the valuation instant is decided on the base spot.
            for level in self._spot_curve.levels:
                from_level = self._reachable_ko_observations(
                    reachability_records, times, level, rate_vec, div_vec, vol_vec, dt, is_reverse=product.is_reverse,
                )
                reachable_ko = tuple(
                    active or (at_level and float(rec.observation_time) > Tolerance.ZERO)
                    for active, at_level, rec in zip(reachable_ko, from_level, reachability_records)
                )
        spot_grid = spot * np.exp(math_utils.grid)
        tau = 0.5 * vol_vec * vol_vec * dt
        self._require_resolved_kernels(times, tau, math_utils.h, level_groups=level_groups)
        if require_positive_tau and np.any(tau[1:] <= 0.0):
            raise ValidationError("time step too small for quadrature solver.")
        alpha_vec = (rate_vec - div_vec - 0.5 * vol_vec * vol_vec) / (
            vol_vec * vol_vec
        )
        beta_vec = (rate_vec - div_vec - 0.5 * vol_vec * vol_vec) ** 2 / (
            vol_vec**4
        ) + 2.0 * rate_vec / (vol_vec * vol_vec)
        return MarchGrid(
            times=times,
            dt=dt,
            rate_vec=rate_vec,
            div_vec=div_vec,
            vol_vec=vol_vec,
            tau=tau,
            alpha_vec=alpha_vec,
            beta_vec=beta_vec,
            reachable_ko=reachable_ko,
            math_utils=math_utils,
            spot_grid=spot_grid,
        )

    # Local steps whose accumulated variance exceeds this many squared cells are refused (AC5d). The stencil's error
    # per step is (s^2 h^2 - 3 s^4) V_xxxx / 24, so a chain's error scales with sum s_i^2 / h^2. Measured (hourly and
    # quarter-hourly knock-in windows, vol 5/20/60%, against grids where every step resolves): <= 4.8e-5 relative up
    # to 8 cells^2 (vol 20%), 1.24e-4 at 128; S1's five-year daily chain (~250 cells^2) -5.9e-4.
    _LOCAL_CHAIN_CELLS2 = 8.0

    # ``auto_converge`` turns this off on its first ladder so rungs that cannot resolve a step are skipped as before
    # (contracts that converge today are bit-identical); the second ladder, run only when every rung refused, turns
    # it back on.
    _local_steps_allowed = True

    # The first step from the valuation instant is priced exactly at the spot (``first_step``, S3b) when its kernel
    # spans fewer than this many cells, resolved or not (owner decision 2026-11-23, "fix it"). Measured in S3b against
    # F on the same lattice (the first step's own error: the lattice step plus the linear readout of a value surface
    # curved on the step's scale), knock-out or discrete knock-in first, vol 5/20/60%, spot 0 .. 5 kernel widths from
    # the barrier at four sub-cell offsets: worst 8.7e-5 at 8 cells, 6.3e-5 at 10, 5.4e-5 at 12, 4.0e-5 at 13 and above
    # (the convergence_rel_tol / 2 = 5e-5 rule); the S1 distances alone would have allowed 9.
    _FIRST_STEP_S_F = 13.0

    @staticmethod
    def _require_resolvable_time(time: float) -> None:
        """Refuse a positive time the lattice cannot resolve.

        Zero is the valuation instant, decided on the known spot. A positive time is still ahead and carries
        variance, but below ``Tolerance.ZERO`` years (about 3 ms) the recursion has no step to put it on: it used to
        drop such an observation or decide it on the spot (review 2026-09-21 R1).
        """
        if 0.0 < time <= Tolerance.ZERO:
            raise ValidationError(
                f"a time {time:.3g} years after valuation is below the quadrature lattice's time resolution "
                f"({Tolerance.ZERO:g} years): it is still ahead of the valuation instant and carries variance"
            )

    def _merge_times(
        self,
        ko_times: Sequence[float],
        ki_times: Sequence[float],
        maturity: float,
        *,
        anchors: Optional[Sequence[float]] = None,
    ) -> list[float]:
        """The recursion's step times in (0, maturity], one per instant, maturity last and exact.

        One instant is the contract clock's rule (``merge_time_nodes``: closer than ``Tolerance.ZERO``, the LAST of a
        run, maturity pinned). Contract times arrive canonical, so for them this is a no-op; ``anchors`` (the contract
        times) pins them against nodes the engine adds itself (continuous-KI knots).
        """
        maturity = float(maturity)
        kept = []
        for t in list(ko_times) + list(ki_times):
            t = float(t)
            self._require_resolvable_time(t)
            if t <= 0.0 or (t > maturity and not same_instant(t, maturity)):
                continue
            kept.append(t)
        if anchors is not None:
            anchors = [float(a) for a in anchors]
        nodes = merge_time_nodes(kept + [maturity], pin=maturity, anchors=anchors)
        return [float(t) for t in nodes]

    def _insert_settlement_times(
        self, times: Sequence[float], ko_records: Sequence, maturity: float
    ) -> list[float]:
        """Merge delayed KO-settlement times (within (obs, maturity]) into ``times``.

        Used only when recording backward grids for CVA exposure: a KO that settles
        after its observation creates a pending receivable whose default window ends at
        settlement, so the exposure grid needs a node there, and a still-alive path
        needs a continuation surface at that node. Settlements beyond maturity are not
        added here (no diffusion exists past the terminal node); the exposure builder
        rejects those rather than approximating.
        """
        merged = list(times)
        for rec in ko_records:
            st = rec.settlement_time
            if st is None:
                continue
            st = float(st)
            obs = float(rec.observation_time)
            if st <= obs or same_instant(st, obs):
                continue  # immediate settlement: already an observation node
            if st > maturity and not same_instant(st, maturity):
                continue  # post-maturity tail: handled (rejected) by the exposure layer
            st = min(st, float(maturity))
            if not any(same_instant(st, t) for t in merged):
                merged.append(st)
        return sorted(merged)

    def _term_step_params(
        self, pricing_env, ref_strike, times, rate, div, vol
    ):
        """0-prefixed per-step forward (rate, div, vol) arrays for the
        recursion; collapses back to constant arrays built from the exact
        cumulative scalars when the curves are flat (bit-identical to the
        pre-term code path)."""
        tp = build_quad_term_params(pricing_env, ref_strike, times)
        if (
            np.all(np.abs(tp.rate - rate) <= 1e-12)
            and np.all(np.abs(tp.div - div) <= 1e-12)
            and np.all(np.abs(tp.vol - vol) <= 1e-12)
        ):
            n = len(times) + 1
            return (
                np.full(n, float(rate)),
                np.full(n, float(div)),
                np.full(n, float(vol)),
            )

        def z(a):
            return np.concatenate(([a[0]], np.asarray(a, dtype=float)))

        return z(tp.rate), z(tp.div), z(tp.vol)

    def _build_dt(self, times: Sequence[float]) -> np.ndarray:
        times_full = np.concatenate(([0.0], np.asarray(times, dtype=float)))
        dt = np.diff(times_full)
        if np.any(dt <= Tolerance.ZERO):
            raise ValidationError("observation_times must be strictly increasing.")
        return np.concatenate(([0.0], dt))

    def _reachable_ko_observations(
        self,
        ko_records: Sequence,
        times: Sequence[float],
        spot: float,
        rate_vec: np.ndarray,
        div_vec: np.ndarray,
        vol_vec: np.ndarray,
        dt: np.ndarray,
        *,
        is_reverse: bool,
    ) -> tuple[bool, ...]:
        """KO reachability at each record's own observation time.

        This is a numerical sentinel policy, not schedule mutation. Every
        observation remains on the time grid; only a KO trigger beyond the
        configured Gaussian tail envelope is suppressed. A barrier already
        triggered at valuation is always active.
        """
        if not self.params.filter_unreachable_barriers:
            return tuple(True for _ in ko_records)

        mu = (
            np.asarray(rate_vec, dtype=float)
            - np.asarray(div_vec, dtype=float)
            - 0.5 * np.asarray(vol_vec, dtype=float) ** 2
        )
        dt_arr = np.asarray(dt, dtype=float)
        cumulative_mean = np.cumsum(mu * dt_arr)
        cumulative_var = np.cumsum(
            np.asarray(vol_vec, dtype=float) ** 2 * dt_arr
        )
        reach_std = float(
            self.params.barrier_reach_stddevs
            if self.params.barrier_reach_stddevs is not None
            else self.params.num_std_devs
        )
        time_arr = np.asarray(times, dtype=float)
        active = []
        for rec in ko_records:
            barrier = getattr(rec, "barrier", None)
            if barrier is None or not np.isfinite(float(barrier)) or barrier <= 0:
                active.append(False)
                continue
            barrier = float(barrier)
            triggered_now = barrier >= spot if is_reverse else barrier <= spot
            if float(rec.observation_time) <= Tolerance.ZERO:
                active.append(triggered_now)
                continue
            if triggered_now:
                active.append(True)
                continue

            matches = np.flatnonzero(np.abs(time_arr - float(rec.observation_time)) < Tolerance.ZERO)
            if matches.size == 0:
                raise ValidationError(
                    "KO observation time is missing from the QUAD recursion grid: "
                    f"{rec.observation_time}"
                )
            step = int(matches[0]) + 1
            sigma = math.sqrt(max(float(cumulative_var[step]), 0.0))
            lower = float(cumulative_mean[step]) - reach_std * sigma
            upper = float(cumulative_mean[step]) + reach_std * sigma
            barrier_log = safe_log(barrier / float(spot))
            active.append(
                barrier_log >= lower if is_reverse else barrier_log <= upper
            )
        return tuple(active)

    def _resolve_grid_points(
        self, maturity: float, vol: float, times: Sequence[float]
    ) -> int:
        """Refine the spatial grid until the shortest diffusion step is resolved."""
        requested = int(self.params.grid_points)
        min_cells = float(self.params.min_diffusion_stddev_cells or 0.0)
        if min_cells <= 0.0 or not times:
            return requested

        times_full = np.concatenate(([0.0], np.asarray(times, dtype=float)))
        positive_dt = np.diff(times_full)
        positive_dt = positive_dt[positive_dt > Tolerance.ZERO]
        if positive_dt.size == 0:
            return requested

        min_diffusion_stddev = vol * math.sqrt(float(np.min(positive_dt)))
        log_half_width = (
            float(self.params.num_std_devs) * vol * math.sqrt(maturity)
            + (1.0 + 0.5 * vol * vol) * maturity
        )
        required = int(
            math.ceil(1.0 + 2.0 * log_half_width * min_cells / min_diffusion_stddev)
        )
        if required % 2 == 0:
            required += 1
        max_adaptive = int(self.params.max_adaptive_grid_points)
        if required > max_adaptive and requested < required and self._local_steps_allowed:
            # rule (i): the shortest steps that would push the lattice past its cap are left to the local stencil
            # (``_require_resolved_kernels`` decides whether they can be priced); size from the rest
            for dt_min in np.unique(positive_dt):
                fits = int(math.ceil(1.0 + 2.0 * log_half_width * min_cells / (vol * math.sqrt(float(dt_min)))))
                if fits % 2 == 0:
                    fits += 1
                if fits <= max_adaptive:
                    return max(requested, fits)
            return requested
        if required > max_adaptive and requested < required:
            raise UnderResolvedStepError(
                "Observation intervals require at least "
                f"{required} quadrature grid points to resolve the shortest diffusion "
                f"step, exceeding max_adaptive_grid_points={max_adaptive}. Increase "
                "max_adaptive_grid_points or use a different pricing engine."
            )
        return max(requested, required)

    def _size(self, product, maturity: float, vol: float, ki_times: Sequence[float]) -> V1Sizing:
        """One solve's sizing record (side-effect free, no solve): a bump context's base record for the contract it was
        sized for, else the node count from the knock-in spacing and the domain from ``maturity`` and ``vol``."""
        record = self._frozen_sizing
        if record is not None and not self.__dict__.get("_frozen_suspended"):
            if self._frozen_covers(product, maturity):
                self._frozen_hit = True
                return record
            if self._auto_converges():
                raise _OutsideFrozenSizing()
        return V1Sizing(grid_points=self._resolve_grid_points(maturity, vol, ki_times), maturity=maturity, vol=vol)

    def _lattice(self, sizing: V1Sizing, *, spot: float, align_log, barrier_logs) -> QuadratureMath:
        """The solve's ``QuadratureMath`` on ``sizing``; the alignment follows the solve's own spot and barriers."""
        fft_padding_factor = self._resolve_fft_padding_factor()
        fft_filter_alpha, fft_filter_power = self._resolve_fft_filter()
        math_utils = QuadratureMath(
            grid_x=sizing.grid_points,
            spot=spot,
            maturity=sizing.maturity,
            vol_max=sizing.vol,
            num_std_devs=self.params.num_std_devs,
            align_log=align_log,
            barrier_logs=barrier_logs,
            cell_stretch=self._resolve_align_cell_stretch(),
            cell_width=sizing.cell_width,
            integration_rule=self.params.integration_rule,
            fft_padding_factor=fft_padding_factor,
            fft_filter_alpha=fft_filter_alpha,
            fft_filter_power=fft_filter_power,
            margin=0.0 if self._spot_curve is None else self._spot_curve.reach(spot),
        )
        built = sizing if sizing.cell_width is not None else replace(sizing, cell_width=math_utils.h)
        if self.__dict__.get("_capture_sizing"):
            raise _SizingCaptured(built)
        self._last_sizing = built
        return math_utils

    # QuadParams.__post_init__ validates every field read below (padding >= 1, filter alpha >= 0 and power >= 1,
    # align_priority one of auto/ko/coupon/ki, stretch in (0, 1] or None), so these are plain reads.

    def _resolve_fft_padding_factor(self) -> int:
        return int(self.params.fft_padding_factor)

    def _resolve_fft_filter(self) -> tuple[float, int]:
        return float(self.params.fft_filter_alpha), int(self.params.fft_filter_power)

    def _resolve_align_priority(self) -> str:
        return self.params.align_priority

    def _resolve_align_cell_stretch(self) -> Optional[float]:
        return self.params.align_cell_stretch

    @staticmethod
    def _barrier_logs(spot: float, *barrier_groups) -> tuple[float, ...]:
        """Every barrier level the lattice should resolve, in log-moneyness.

        Deliberately the CONTRACTUAL set, not the reachability-filtered one
        that picks the alignment target. The cell width derived from these
        must not move when a remote knock-out flips reachable across a spot
        bump, or the cure would reintroduce the discontinuity it is for.
        Separations are differences of these logs, so the spot they are
        quoted against cancels and the result is spot-independent.
        """
        logs: list[float] = []
        for group in barrier_groups:
            if group is None:
                continue
            if isinstance(group, (list, tuple, np.ndarray)):
                values = list(group)
            else:
                values = [group]
            for barrier in values:
                if barrier is None:
                    continue
                try:
                    level = float(barrier)
                except (TypeError, ValueError):
                    continue
                if level <= 0.0:
                    continue
                try:
                    logs.append(safe_log(level / spot))
                except Exception:
                    continue
        return tuple(sorted(set(logs)))

    def _select_alignment_log(
        self,
        spot: float,
        product: SnowballOption,
        ki_barrier_override: Optional[float] = None,
        ko_candidates_override: Optional[Sequence[float]] = None,
    ) -> Optional[float]:
        ko_candidates: list[float] = []
        ki_candidates: list[float] = []

        if ko_candidates_override is not None:
            ko_candidates.extend(
                float(barrier)
                for barrier in ko_candidates_override
                if barrier is not None and barrier > 0
            )
        else:
            ko_barrier = product.barrier_config.ko_barrier
            if isinstance(ko_barrier, list):
                ko_candidates.extend([float(b) for b in ko_barrier if b > 0])
            elif ko_barrier is not None and ko_barrier > 0:
                ko_candidates.append(float(ko_barrier))

        if ki_barrier_override is not None:
            # The model's operative KI barrier (e.g. BGK-shifted) takes
            # precedence over the contractual level for grid alignment.
            if ki_barrier_override > 0:
                ki_candidates.append(float(ki_barrier_override))
        elif product.has_ki_barrier:
            ki_barrier = product.barrier_config.ki_barrier
            if isinstance(ki_barrier, list):
                ki_candidates.extend([float(b) for b in ki_barrier if b > 0])
            elif ki_barrier is not None and ki_barrier > 0:
                ki_candidates.append(float(ki_barrier))

        def to_logs(candidates: list[float]) -> list[float]:
            logs = []
            for b in candidates:
                try:
                    logs.append(safe_log(b / spot))
                except Exception:
                    continue
            return logs

        ko_logs = to_logs(ko_candidates)
        ki_logs = to_logs(ki_candidates)

        if not ko_logs and not ki_logs:
            return None

        def closest(logs: list[float]) -> Optional[float]:
            if not logs:
                return None
            idx = int(np.argmin(np.abs(np.asarray(logs))))
            return float(logs[idx])

        priority = self._resolve_align_priority()
        if priority in ("ko", "coupon"):  # a Snowball has no coupon barrier: "coupon" aligns as "ko"
            return closest(ko_logs) or closest(ki_logs)
        if priority == "ki":
            return closest(ki_logs) or closest(ko_logs)

        # auto: prefer KO near spot for reverse, else closest overall
        if product.is_reverse:
            ko_near = closest(ko_logs)
            if ko_near is not None and abs(ko_near) <= 0.05:
                return ko_near
            return closest(ko_logs + ki_logs)

        return closest(ko_logs + ki_logs)

    @staticmethod
    def _observed_levels(times: Sequence[float], *groups) -> list:
        """Per step time, the barrier levels observed there: ``groups`` of records (anything with
        ``observation_time`` and ``barrier``) or of ``(time, level)`` pairs."""
        times_arr = np.asarray(times, dtype=float)
        out = [set() for _ in range(times_arr.size)]
        for group in groups:
            for item in group:
                t, level = ((item.observation_time, item.barrier) if hasattr(item, "observation_time") else item)
                if t is None or level is None:
                    continue
                k = int(np.searchsorted(times_arr, float(t) - Tolerance.ZERO))
                if k < times_arr.size and same_instant(float(t), float(times_arr[k])):
                    out[k].add(float(level))
        return out

    def _observation_levels(self, product, ko_records, ki_records) -> list:
        """``(time, level)`` of every barrier the statistics recursion observes (Phoenix adds its coupon barriers)."""
        return [(r.observation_time, r.barrier) for r in list(ko_records) + list(ki_records)]

    def _require_resolved_kernels(self, times: Sequence[float], tau: np.ndarray, h: float, *,
                                  level_groups: Sequence = ()) -> None:
        """Decide how every diffusion step is applied, refusing what cannot be priced to the accuracy target.

        The lattice is sized for the whole maturity and refined only for the knock-in spacing
        (``_resolve_grid_points``), so a step shorter than that -- a knock-out minutes from a knock-in, a settlement
        node, two instants seconds apart -- can carry a kernel narrower than the cells; sampling it aliases its mass
        (``_kernel_mass_error_bound``: a knock-out and a knock-in 1e-4 years apart priced 109.3 against 98.9). A step
        whose bound exceeds ``params.convergence_rel_tol`` is applied by the local stencil instead (``local_step``,
        sub-resolution run C1), unless

        * local steps are switched off (the first ``auto_converge`` ladder);
        * the step separates two observations of the same barrier (``levels``: the levels observed at each step
          time): the mass crossing between them lies in a layer of width s at the barrier, which the stencil cannot
          carry (CP1, measured against grids resolving the step: a knock-out pair's probability increment off by up
          to 1.07e-3 at vol 5%, its price by 1.5e-4 at vol 60%; a knock-in pair's probability by 3.0e-4);
        * the local steps chain: their accumulated variance exceeds ``_LOCAL_CHAIN_CELLS2`` squared cells, beyond
          which the stencil's fourth-moment error was measured to exceed the accuracy target (AC5d).

        The first step, from the valuation instant, is priced by the exact first step (``_first_step_exact``, S3b):
        the stencil only carries the lattice's t=0 surface away from the first event's barriers, so it does not
        count towards the chain.

        Refusals raise ``UnderResolvedStepError``; MC and the PDE price such contracts.
        """
        step_tau = np.asarray(tau[1:], dtype=float)
        self._last_local_steps = ()
        self._last_local_chain = 0.0
        self._last_first_step = None
        positive = step_tau[step_tau > 0.0]
        if not positive.size or not self._local_step(float(positive.min()), h):
            return
        times_full = np.concatenate(([0.0], np.asarray(times, dtype=float)))
        s_over_h = np.full(step_tau.shape, np.inf)
        s_over_h[step_tau > 0.0] = np.sqrt(2.0 * step_tau[step_tau > 0.0]) / float(h)
        local = np.array([self._local_step(float(t), h) for t in step_tau], dtype=bool)
        accuracy = float(self.params.convergence_rel_tol)
        rule = str(self.params.integration_rule).lower()

        def refuse(index: int, why: str):
            a, b = float(times_full[index]), float(times_full[index + 1])
            bound = self._kernel_mass_error_bound(float(s_over_h[index]), rule)
            raise UnderResolvedStepError(
                f"QUAD V1: the diffusion step from {a!r} to {b!r} ({b - a:.3g} years) is under-resolved by the "
                f"lattice: its kernel spans {s_over_h[index]:.3g} cells (mass error bound {bound:.2g} > the engine's "
                f"accuracy target convergence_rel_tol={accuracy:g}); {why} Raise grid_points or use auto_converge, "
                "or price this contract on the MC or PDE engine (QUAD V2 with max_nodes raised)."
            )

        indices = np.flatnonzero(local)
        worst = int(indices[np.argmin(s_over_h[indices])])
        if not self._local_steps_allowed:
            refuse(worst, "local steps are off on this auto_converge rung.")
        chained = indices[indices > 0]
        chain = float(np.sum(s_over_h[chained] ** 2))
        self._last_local_chain = chain
        if chain > self._LOCAL_CHAIN_CELLS2:
            refuse(int(chained[np.argmin(s_over_h[chained])]),
                   f"{chained.size} local steps carry {chain:.3g} squared cells of variance, beyond the "
                   f"{self._LOCAL_CHAIN_CELLS2:g} the local stencil prices within the accuracy target.")
        if level_groups:
            levels = self._observed_levels(times, *level_groups)
            for j in indices[indices > 0]:
                # walk back over consecutive local steps (another event between the two observations does not
                # resolve the layer: final review, KO / KI 2.5 min / KO 5 min priced 1.4e-4 off); levels within ~3
                # standard deviations of the local variance in between cut the same crossing layer (CP2: 103 /
                # 103.001, vol 60%, 5 min); exactly equal levels are the limit
                variance, k, shared = float(s_over_h[j]) ** 2, j - 1, []
                while True:
                    width = max(Tolerance.ZERO, 3.0 * math.sqrt(variance) * float(h))
                    shared = [a for a in levels[k] for b in levels[j]
                              if a > 0.0 and b > 0.0 and abs(math.log(float(a) / float(b))) < width]
                    if shared or k == 0 or not local[k]:
                        break
                    variance += float(s_over_h[k]) ** 2
                    k -= 1
                if shared:
                    refuse(int(j), f"it separates two observations of the same barrier ({shared[0]:g}): the mass "
                                   "crossing it between them lies in a layer narrower than a cell, which the local "
                                   "stencil does not carry.")
        self._last_local_steps = tuple(int(i) for i in indices)

    def _first_step_exact(self, tau1: float, h: float) -> bool:
        """Whether the first step (valuation -> first event) is priced by the exact first step F: always when the
        lattice cannot resolve it (``_local_step``; with local steps off ``_require_resolved_kernels`` has refused
        it already), and when it spans fewer than ``_FIRST_STEP_S_F`` cells."""
        if not tau1 > 0.0:
            return False
        if self._local_step(tau1, h):
            return True
        return math.sqrt(2.0 * float(tau1)) / float(h) < float(self._FIRST_STEP_S_F)
