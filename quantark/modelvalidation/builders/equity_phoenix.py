"""Certification builders for the equity phoenix family.

The same three arms as the snowball study -- the two-surface PDE solver, the
quadrature engine, and a paired-RQMC Monte Carlo benchmark -- over a payoff
that adds one thing snowballs do not have: a *coupon barrier*. A phoenix pays a
coupon at every observation where spot is above that barrier, whether or not the
trade knocks out, and (optionally) remembers the coupons it missed and pays them
later. That turns each observation date into a digital, which is where a
deterministic grid tends to disagree with Monte Carlo first.

Flat-BSM market data, the environment helpers, and the central-difference Greek
helper are shared with ``equity_snowball``. That is deliberate rather than
accidental coupling: PhoenixPDESolver subclasses SnowballPDESolver and
PhoenixQuadEngine subclasses SnowballQuadEngine, so the two studies certify
overlapping code and must not drift in how they build market data.

Two payoff switches are pinned here rather than exposed to the study, the way
``equity_snowball`` pins continuous KI: coupons pay at the observation
(``CouponPayType.INSTANT``) and the structure is not reversed.
"""

from __future__ import annotations

import dataclasses

from typing import Any, Mapping, Sequence

from quantark.asset.equity.engine.mc.phoenix_mc_engine import PhoenixMCEngine
from quantark.asset.equity.engine.pde.grid.config import resolved_grid_evidence
from quantark.asset.equity.engine.pde.phoenix_pde_solver import PhoenixPDESolver
from quantark.asset.equity.engine.quad.v1.phoenix import PhoenixQuadEngine
from quantark.asset.equity.param import MCParams, PDEParams, QuadParams
from quantark.asset.equity.param.engine_params import QUAD_READOUT_MODES
from quantark.asset.equity.product.option.phoenix_helpers import (
    create_standard_phoenix,
)
from quantark.asset.equity.product.option.phoenix_option import PhoenixOption
from quantark.util.enum import CouponPayType, ObservationType
from quantark.util.enum.engine_enums import MonteCarloMethod
from quantark.util.exceptions import ValidationError

from quantark.modelvalidation.builders.equity_snowball import (
    _COARSER_ACCURACY,
    _QUAD_NON_NUMERIC,
    _central_difference_greeks,
    make_environment,
)
from quantark.modelvalidation.candidate import CandidateResult, LadderRung
from quantark.modelvalidation.builders.pde_declared import (
    PDE_GREEKS_RECORD,
    declared_pde_params,
    pde_bump_greeks,
    pde_greeks_bump,
    environment_day_count,
    refuse_case_day_count,
)
from quantark.modelvalidation.engine_config import engine_config
from quantark.modelvalidation.reference import BatchResult
from quantark.modelvalidation.registry import register_builder
from quantark.modelvalidation.study import SamplingPolicy

_PRODUCT_KEYS = (
    "initial_price",
    "strike",
    "ko_barrier",
    "ko_rate",
    "ki_barrier",
    "coupon_barrier",
    "coupon_rate",
    "num_observations",
    "memory_coupon",
    "maturity",
    "contract_multiplier",
    # Step-down knobs. Absent, the product is exactly what the original
    # certification built, so its cells keep their identity.
    "ko_stepdown",
    "coupon_stepdown",
    "ki_monitoring",
    "ki_stepdown",
    "disable_ko_after_ki",
    "is_reverse",
    "coupon_pay_type",
)

_COUPON_PAY = {"instant": CouponPayType.INSTANT, "expiry": CouponPayType.EXPIRY}


def _coupon_pay_type(spec: Mapping[str, Any]) -> CouponPayType:
    """Resolve the pay type, refusing an unknown one at the point of use.

    A case override never reaches the study-level validator, so falling back to
    a KeyError here would surface as a crash rather than a reason.
    """
    name = str(spec.get("coupon_pay_type", "instant"))
    if name not in _COUPON_PAY:
        raise ValidationError(
            f"coupon_pay_type must be one of {tuple(_COUPON_PAY)}, got {name!r}"
        )
    return _COUPON_PAY[name]

#: See ``equity_snowball._KI_MONITORING``. Phoenix has no European variant:
#: its knock-in interacts with a coupon stream observed on the same schedule.
_KI_MONITORING = ("continuous", "discrete")

_REQUIRED_PRODUCT_KEYS = (
    "initial_price",
    "strike",
    "ko_barrier",
    "ki_barrier",
    "coupon_barrier",
    "coupon_rate",
    "maturity",
    "num_observations",
)

#: See ``equity_snowball._REFERENCE_KEYS``: PhoenixMCEngine likewise derives its
#: time grid from the observation schedule, so there is no sampling knob here
#: that a study could set and the engine would honour.
_REFERENCE_KEYS: frozenset = frozenset()


@register_builder("equity.phoenix", kind="product")
def build_phoenix_product_spec(params: Mapping[str, Any]) -> dict:
    """Validate a phoenix product spec."""
    spec = dict(params)
    unknown = set(spec) - set(_PRODUCT_KEYS)
    if unknown:
        raise ValidationError(
            f"Unknown equity.phoenix product keys: {sorted(unknown)}; expected a "
            f"subset of {_PRODUCT_KEYS}"
        )
    for key in _REQUIRED_PRODUCT_KEYS:
        if key not in spec:
            raise ValidationError(f"equity.phoenix product is missing {key!r}")

    monitoring = str(spec.get("ki_monitoring", "continuous"))
    if monitoring not in _KI_MONITORING:
        raise ValidationError(
            f"ki_monitoring must be one of {_KI_MONITORING}, got {monitoring!r}"
        )
    coupon_pay = str(spec.get("coupon_pay_type", "instant"))
    if coupon_pay not in _COUPON_PAY:
        raise ValidationError(
            f"coupon_pay_type must be one of {tuple(_COUPON_PAY)}, got {coupon_pay!r}"
        )

    ki_stepdown = float(spec.get("ki_stepdown", 0.0))
    if ki_stepdown and monitoring != "discrete":
        raise ValidationError(
            "ki_stepdown requires ki_monitoring='discrete': both deterministic "
            "engines refuse a per-observation KI barrier under continuous monitoring."
        )

    ki_barrier = float(spec["ki_barrier"])
    for key, start in (("ko_stepdown", "ko_barrier"), ("coupon_stepdown", "coupon_barrier")):
        rate = float(spec.get(key, 0.0))
        if rate < 0.0:
            raise ValidationError(f"{key} must be non-negative, got {rate}")
        schedule = _stepdown_schedule(spec, start, key)
        if isinstance(schedule, list) and any(level <= ki_barrier for level in schedule):
            raise ValidationError(
                f"{key}={rate} walks {start} below the ki_barrier ({ki_barrier}): "
                f"schedule reaches {min(schedule)}. Crossing barriers is a "
                "different product, not a step-down."
            )
    return spec


def _ki_kwargs(spec: Mapping[str, Any]) -> dict:
    """KI monitoring and, when it steps, its per-observation levels."""
    monitoring = str(spec.get("ki_monitoring", "continuous"))
    if monitoring == "continuous":
        return {}
    count = int(spec["num_observations"])
    maturity = float(spec["maturity"])
    return {
        "ki_continuous": False,
        "ki_observation_type": ObservationType.DISCRETE,
        "ki_observation_dates": [maturity * (i + 1) / count for i in range(count)],
    }


def _ki_schedule(spec: Mapping[str, Any]):
    """The KI barrier: scalar when flat, per-observation list when stepping."""
    barrier = float(spec["ki_barrier"])
    rate = float(spec.get("ki_stepdown", 0.0))
    if rate == 0.0:
        return barrier
    step = rate * float(spec["initial_price"])
    return [barrier - step * i for i in range(int(spec["num_observations"]))]


def _stepdown_schedule(spec: Mapping[str, Any], barrier_key: str, rate_key: str):
    """A barrier as a scalar when flat, a per-observation list when stepping.

    Staying scalar in the flat case is what keeps the originally certified
    cells byte-identical rather than merely equivalent.
    """
    start = float(spec[barrier_key])
    rate = float(spec.get(rate_key, 0.0))
    if rate == 0.0:
        return start
    step = rate * float(spec["initial_price"])
    return [start - step * i for i in range(int(spec["num_observations"]))]


def make_phoenix(spec: Mapping[str, Any]) -> PhoenixOption:
    """Build a phoenix with a discrete KO/coupon schedule and continuous KI.

    Barriers are absolute levels, so a case that moves spot moves the trade
    relative to its barriers -- which is what the near_ko, near_coupon and
    near_ki cases exist to exercise.

    ``ko_stepdown`` and ``coupon_stepdown`` turn the corresponding flat barrier
    into a declining per-observation schedule, which is a different engine code
    path: every observation then projects onto its own barrier level, and the
    grid has a dozen levels to align rather than one.
    """
    return create_standard_phoenix(
        initial_price=float(spec["initial_price"]),
        strike=float(spec["strike"]),
        maturity=float(spec["maturity"]),
        contract_multiplier=float(spec.get("contract_multiplier", 1.0)),
        ko_barrier=_stepdown_schedule(spec, "ko_barrier", "ko_stepdown"),
        ko_rate=float(spec.get("ko_rate", 0.0)),
        ki_barrier=_ki_schedule(spec),
        coupon_barrier=_stepdown_schedule(spec, "coupon_barrier", "coupon_stepdown"),
        coupon_rate=float(spec["coupon_rate"]),
        num_observations=int(spec["num_observations"]),
        memory_coupon=bool(spec.get("memory_coupon", False)),
        coupon_pay_type=_coupon_pay_type(spec),
        is_reverse=bool(spec.get("is_reverse", False)),
        disable_ko_after_ki=bool(spec.get("disable_ko_after_ki", False)),
        **_ki_kwargs(spec),
    )


class _PhoenixArm:
    """Shared spec handling for every arm of this study."""

    def __init__(
        self,
        environment_params: Mapping[str, Any],
        product_params: Mapping[str, Any],
        quantities: Sequence[str],
        params: Mapping[str, Any],
    ) -> None:
        self.environment_params = dict(environment_params)
        self.product_params = dict(product_params)
        self.quantities = tuple(quantities)
        self._params = dict(params)

    def _specs(self, case) -> tuple[dict, dict]:
        refuse_case_day_count(self.environment_params, case.environment_params)
        environment = dict(self.environment_params)
        environment.update(case.environment_params)
        product = dict(self.product_params)
        product.update(case.product_params)
        # A variant is expressed as a case override, which the study-level
        # validator never sees. Validate the merged spec here or a typo builds
        # a different product and gets certified under the wrong case name.
        build_phoenix_product_spec(product)
        return environment, product


class PhoenixMCReference(_PhoenixArm):
    """Paired-RQMC benchmark: one randomization per batch, shared across bumps."""

    def __init__(self, sampling: SamplingPolicy, **kwargs) -> None:
        super().__init__(**kwargs)
        self.sampling = sampling
        unsupported = set(self._params) - _REFERENCE_KEYS
        if unsupported:
            raise ValidationError(
                f"equity.phoenix.mc_rqmc does not support {sorted(unsupported)}. "
                "PhoenixMCEngine builds its time grid from the observation "
                "schedule, so these would be banked as benchmark settings but "
                "never applied."
            )

    def config(self) -> Mapping[str, Any]:
        """The benchmark's own settings -- it is half of every comparison."""
        return {
            "engine": "PhoenixMCEngine",
            "method": MonteCarloMethod.RANDOMIZED_QUASI.value,
            "paths_per_batch": self.sampling.paths_per_batch,
            "greeks": "paired central difference (common random numbers)",
        }

    def identity(self, case) -> Mapping[str, Any]:
        environment, product = self._specs(case)
        return {
            "builder": "equity.phoenix.mc_rqmc",
            "case": case.name,
            "environment": environment,
            "product": product,
            "quantities": list(self.quantities),
            "params": dict(self._params),
            "config": dict(self.config()),
            "sampling": {
                "paths_per_batch": self.sampling.paths_per_batch,
                "min_batches": self.sampling.min_batches,
                "max_batches": self.sampling.max_batches,
                "seed": self.sampling.seed,
                "bump": self.sampling.bump,
            },
        }

    def run_batch(self, case, batch_index: int) -> BatchResult:
        environment, product_spec = self._specs(case)
        product = make_phoenix(product_spec)
        seed = self.sampling.seed + batch_index

        def price_at(spot: float) -> float:
            # A fresh engine per pricing call: engine instances are not safe to
            # reuse across calls, and the shared seed is what pairs the three
            # bump arms onto one set of paths.
            engine = PhoenixMCEngine(
                params=MCParams(
                    seed=seed,
                    num_paths=self.sampling.paths_per_batch,
                    use_qmc=True,
                    rqmc_min_batches=1,
                    rqmc_max_batches=1,
                    rqmc_paths_mode="per_batch",
                ),
                method=MonteCarloMethod.RANDOMIZED_QUASI,
            )
            return engine.price(product, make_environment(environment, spot))

        values = _central_difference_greeks(
            price_at, float(environment["spot"]), self.sampling.bump
        )
        return BatchResult(index=batch_index, seed=seed, values=values)


class PhoenixPDECandidate(_PhoenixArm):
    """Two-surface PDE solver; delta and gamma are the risk module's central-difference bump."""

    def __init__(
        self,
        environment_params: Mapping[str, Any],
        product_params: Mapping[str, Any],
        quantities: Sequence[str],
        params: Mapping[str, Any],
    ) -> None:
        # the declared params, loaded once: a key the engine rejects fails the study here
        self._pde_params = declared_pde_params(params)
        super().__init__(environment_params=environment_params, product_params=product_params,
                         quantities=quantities, params=params)

    @property
    def greeks_bump(self) -> float:
        """The relative spot bump of this arm's delta and gamma (the study ties it to ``sampling.bump``)."""
        return pde_greeks_bump(self._pde_params)

    def name(self) -> str:
        return "equity.phoenix.pde"

    def params(self) -> Mapping[str, Any]:
        """Declared settings plus the grid the accuracy profile resolves to."""
        return {
            **self._params,
            "engine": "PhoenixPDESolver",
            "grid": resolved_grid_evidence(self._pde_params,
                                   day_count=environment_day_count(self.environment_params)),
            "greeks": PDE_GREEKS_RECORD,
        }

    def _engine(self, accuracy: str) -> PhoenixPDESolver:
        """The solver this candidate runs at ``accuracy``: the declared params, re-profiled."""
        return PhoenixPDESolver(params=dataclasses.replace(self._pde_params, accuracy=accuracy))

    def _greeks(self, case, accuracy: str) -> dict:
        environment, product_spec = self._specs(case)
        solver = self._engine(accuracy)
        return pde_bump_greeks(solver, make_phoenix(product_spec), make_environment(environment), solver.params)

    def evaluate_target(self, case) -> CandidateResult:
        """The shipped target output without the convergence ladder.

        An anchor pins the target values only, so ``assert_anchors`` calls this
        and skips the coarse rung ``evaluate`` would solve and discard.
        """
        return CandidateResult(values=self._greeks(case, self._pde_params.accuracy))

    def evaluate(self, case) -> CandidateResult:
        accuracy = self._pde_params.accuracy
        values = self._greeks(case, accuracy)
        coarser = _COARSER_ACCURACY[accuracy]
        rungs = [LadderRung(axis="accuracy", level="target", values=values)]
        if coarser != accuracy:
            rungs.append(
                LadderRung(axis="accuracy", level="medium", values=self._greeks(case, coarser))
            )
        return CandidateResult(values=values, ladders=tuple(rungs))


class PhoenixQuadCandidate(_PhoenixArm):
    """Quadrature engine; Greeks by central difference on the same bump width."""

    @property
    def greeks_bump(self) -> float:
        """The relative spot bump of this arm's central difference (the study ties it to ``sampling.bump``)."""
        return float(self._params.get("bump", 0.01))

    def name(self) -> str:
        """The default readout keeps the name it has always had.

        A decision is recorded per candidate name, so a study certifying
        both readouts needs two names; suffixing only the non-default one
        leaves every banked certificate matching.

        Whole-cell barrier alignment follows the same rule. Its suffix
        carries the stretch budget rather than a bare flag, because two
        budgets are two different lattices and must not share a decision.
        """
        readout = str(self._params.get("readout", "legacy_linear"))
        base = "equity.phoenix.quad" if readout == "legacy_linear" else f"equity.phoenix.quad.{readout}"
        stretch = self._params.get("align_cell_stretch")
        return base if stretch is None else f"{base}.stretch_{float(stretch):g}"

    def _engine_params(self, grid_points: int) -> QuadParams:
        """The quadrature settings this candidate prices with.

        The readout mode has to come through here as well as through
        ``params()``: ``params()`` spreads the declared settings into the
        recorded configuration, so naming a mode in the study YAML moves
        the identity hash whether or not the engine ever sees it. A
        candidate that recorded a mode it did not price with would issue a
        certificate for a configuration nobody measured.
        """
        readout = str(self._params.get("readout", "legacy_linear"))
        if readout not in QUAD_READOUT_MODES:
            raise ValidationError(
                f"readout must be one of {list(QUAD_READOUT_MODES)}, got {readout!r}"
            )
        # Refuse at study-load time what the engine would refuse mid-run.
        # An unsupported mode otherwise surfaces as an ERROR cell after the
        # references have already been paid for.
        supported = tuple(PhoenixQuadEngine.supported_readouts)
        if readout not in supported:
            raise ValidationError(
                f"PhoenixQuadEngine does not support readout={readout!r}; "
                f"it supports {list(supported)}"
            )
        # Same contract as the readout above: a setting that reaches
        # params() must also reach the engine, or the certificate would
        # describe a lattice nobody priced on. QuadParams validates the
        # budget, so a bad one is refused at study-load time.
        stretch = self._params.get("align_cell_stretch")
        return QuadParams(
            grid_points=int(grid_points),
            readout=readout,
            align_cell_stretch=None if stretch is None else float(stretch),
        )

    def params(self) -> Mapping[str, Any]:
        """Declared settings plus the full resolved quadrature configuration."""
        grid_points = int(self._params.get("grid_points", 1001))
        return {
            **self._params,
            "engine": "PhoenixQuadEngine",
            "grid": engine_config(
                self._engine_params(grid_points), exclude=_QUAD_NON_NUMERIC
            ),
        }

    def _greeks(self, case, grid_points: int) -> dict:
        environment, product_spec = self._specs(case)
        product = make_phoenix(product_spec)
        bump = self.greeks_bump

        def price_at(spot: float) -> float:
            engine = PhoenixQuadEngine(params=self._engine_params(grid_points))
            return engine.price(product, make_environment(environment, spot))

        return _central_difference_greeks(price_at, float(environment["spot"]), bump)

    def evaluate(self, case) -> CandidateResult:
        grid_points = int(self._params.get("grid_points", 1001))
        values = self._greeks(case, grid_points)
        # Nested odd grid: 1001 -> 501, so the coarse rung reuses half the nodes.
        medium_points = (grid_points - 1) // 2 + 1
        rungs = [LadderRung(axis="grid_points", level="target", values=values)]
        if medium_points >= 11 and medium_points != grid_points:
            rungs.append(
                LadderRung(
                    axis="grid_points", level="medium", values=self._greeks(case, medium_points)
                )
            )
        return CandidateResult(values=values, ladders=tuple(rungs))


@register_builder("equity.phoenix.mc_rqmc", kind="reference")
def build_phoenix_mc_reference(
    environment_params: Mapping[str, Any],
    product_params: Mapping[str, Any],
    sampling: SamplingPolicy,
    quantities: Sequence[str],
    params: Mapping[str, Any],
) -> PhoenixMCReference:
    return PhoenixMCReference(
        sampling=sampling,
        environment_params=environment_params,
        product_params=product_params,
        quantities=quantities,
        params=params,
    )


@register_builder("equity.phoenix.pde", kind="candidate")
def build_phoenix_pde_candidate(
    environment_params: Mapping[str, Any],
    product_params: Mapping[str, Any],
    quantities: Sequence[str],
    params: Mapping[str, Any],
) -> PhoenixPDECandidate:
    return PhoenixPDECandidate(
        environment_params=environment_params,
        product_params=product_params,
        quantities=quantities,
        params=params,
    )


@register_builder("equity.phoenix.quad", kind="candidate")
def build_phoenix_quad_candidate(
    environment_params: Mapping[str, Any],
    product_params: Mapping[str, Any],
    quantities: Sequence[str],
    params: Mapping[str, Any],
) -> PhoenixQuadCandidate:
    return PhoenixQuadCandidate(
        environment_params=environment_params,
        product_params=product_params,
        quantities=quantities,
        params=params,
    )
