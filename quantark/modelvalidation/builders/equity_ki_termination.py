"""Certification builders for the knock-in-termination snowball (spec 2026-12-10 N1).

The snowball study's product spec and deterministic arms, over a contract whose knock-in, strictly before any
knock-out, ends the note and settles the snowball's knock-in amount on the knock-in close. The spec keys are the
snowball's (``equity.snowball``) with two rules of the product added: knock-in monitoring must be named
``discrete`` (the product refuses continuous and European knock-in), and ``is_reverse`` / ``disable_ko_after_ki``
are refused. The candidates price on the product's own engines (``KITerminationSnowballPDESolver``,
``KITerminationSnowballQuadEngine``); flat-BSM market data and the central-difference Greeks are the snowball
study's.

Registered so a study can name them; no study, certificate or anchor ships with them (spec non-goal), so no banked
identity moves. The paired-RQMC reference arm is not registered: ``SnowballMCEngine`` refuses adaptive RQMC for this
product (``NotImplementedError``, TODO(owner)), and a pseudo-random stand-in would be a different benchmark.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Mapping, Sequence

from quantark.asset.equity.engine.pde.grid.config import resolved_grid_evidence
from quantark.asset.equity.engine.pde.ki_termination_snowball_pde_solver import KITerminationSnowballPDESolver
from quantark.asset.equity.engine.quad.v1.ki_termination import KITerminationSnowballQuadEngine
from quantark.asset.equity.product.option.ki_termination_snowball_option import KnockInTerminationSnowballOption
from quantark.asset.equity.product.option.snowball_config import BarrierConfig
from quantark.util.enum import ObservationType
from quantark.util.exceptions import ValidationError

from quantark.modelvalidation.builders.equity_snowball import (
    _QUAD_NON_NUMERIC,
    SnowballPDECandidate,
    SnowballQuadCandidate,
    _accrual_config,
    _airbag_config,
    _central_difference_greeks,
    _ki_monitoring,
    _ki_schedule,
    _ko_observation_dates,
    _ko_rate_schedule,
    _ko_schedule,
    _payoff_config,
    build_snowball_product_spec,
    make_environment,
)
from quantark.modelvalidation.builders.pde_declared import (
    PDE_GREEKS_RECORD,
    environment_day_count,
    pde_bump_greeks,
)
from quantark.modelvalidation.engine_config import engine_config
from quantark.modelvalidation.registry import register_builder

PRODUCT = "equity.ki_termination_snowball"

#: snowball spec keys the product refuses when set
_REFUSED_FLAGS = ("is_reverse", "disable_ko_after_ki")


@register_builder(PRODUCT, kind="product")
def build_ki_termination_product_spec(params: Mapping[str, Any]) -> dict:
    """Validate a knock-in-termination snowball product spec (the snowball's keys, discrete knock-in only)."""
    spec = dict(params)
    monitoring = spec.get("ki_monitoring")
    if monitoring != "discrete":
        raise ValidationError(
            f"{PRODUCT} needs ki_monitoring='discrete' (named explicitly), got {monitoring!r}: the product refuses "
            "continuous and European knock-in monitoring"
        )
    for flag in _REFUSED_FLAGS:
        if bool(spec.get(flag, False)):
            raise ValidationError(f"{PRODUCT} refuses {flag}=True (the product refuses it)")
    return build_snowball_product_spec(spec)


def make_ki_termination_snowball(spec: Mapping[str, Any]) -> KnockInTerminationSnowballOption:
    """The snowball study's contract (``equity_snowball.make_snowball``) as a knock-in-termination snowball."""
    barrier_config = BarrierConfig(
        ko_barrier=_ko_schedule(spec),
        ko_rate=_ko_rate_schedule(spec),
        ko_observation_type=ObservationType.DISCRETE,
        ko_observation_dates=_ko_observation_dates(spec),
        ki_barrier=_ki_schedule(spec),
        **_ki_monitoring(spec),
    )
    optional: dict[str, Any] = {"accrual_config": _accrual_config(spec)}
    airbag = _airbag_config(spec)
    if airbag is not None:
        optional["airbag_config"] = airbag
    return KnockInTerminationSnowballOption(
        initial_price=float(spec["initial_price"]),
        strike=float(spec["strike"]),
        barrier_config=barrier_config,
        payoff_config=_payoff_config(spec),
        contract_multiplier=float(spec.get("contract_multiplier", 1.0)),
        maturity=float(spec["maturity"]),
        **optional,
    )


class _KITerminationSpecs:
    """Validate merged case specs against this product's rules (a case override the study validator never sees)."""

    def _specs(self, case) -> tuple[dict, dict]:
        environment, product = super()._specs(case)
        build_ki_termination_product_spec(product)
        return environment, product


class KITerminationPDECandidate(_KITerminationSpecs, SnowballPDECandidate):
    """The snowball PDE candidate on ``KITerminationSnowballPDESolver``."""

    def name(self) -> str:
        return f"{PRODUCT}.pde"

    def params(self) -> Mapping[str, Any]:
        return {
            **self._params,
            "engine": "KITerminationSnowballPDESolver",
            "grid": resolved_grid_evidence(self._pde_params,
                                           day_count=environment_day_count(self.environment_params)),
            "greeks": PDE_GREEKS_RECORD,
        }

    def _engine(self, accuracy: str) -> KITerminationSnowballPDESolver:
        return KITerminationSnowballPDESolver(params=dataclasses.replace(self._pde_params, accuracy=accuracy))

    def _greeks(self, case, accuracy: str) -> dict:
        environment, product_spec = self._specs(case)
        solver = self._engine(accuracy)
        return pde_bump_greeks(solver, make_ki_termination_snowball(product_spec), make_environment(environment),
                               solver.params)


class KITerminationQuadCandidate(_KITerminationSpecs, SnowballQuadCandidate):
    """The snowball QUAD V1 candidate on ``KITerminationSnowballQuadEngine``."""

    def name(self) -> str:
        readout = str(self._params.get("readout", "legacy_linear"))
        base = f"{PRODUCT}.quad" if readout == "legacy_linear" else f"{PRODUCT}.quad.{readout}"
        stretch = self._params.get("align_cell_stretch")
        return base if stretch is None else f"{base}.stretch_{float(stretch):g}"

    def params(self) -> Mapping[str, Any]:
        grid_points = int(self._params.get("grid_points", 1001))
        return {
            **self._params,
            "engine": "KITerminationSnowballQuadEngine",
            "grid": engine_config(self._engine_params(grid_points), exclude=_QUAD_NON_NUMERIC),
        }

    def _greeks(self, case, grid_points: int) -> dict:
        environment, product_spec = self._specs(case)
        product = make_ki_termination_snowball(product_spec)

        def price_at(spot: float) -> float:
            engine = KITerminationSnowballQuadEngine(params=self._engine_params(grid_points))
            return engine.price(product, make_environment(environment, spot))

        return _central_difference_greeks(price_at, float(environment["spot"]), self.greeks_bump)


@register_builder(f"{PRODUCT}.pde", kind="candidate")
def build_ki_termination_pde_candidate(
    environment_params: Mapping[str, Any],
    product_params: Mapping[str, Any],
    quantities: Sequence[str],
    params: Mapping[str, Any],
) -> KITerminationPDECandidate:
    return KITerminationPDECandidate(environment_params=environment_params, product_params=product_params,
                                     quantities=quantities, params=params)


@register_builder(f"{PRODUCT}.quad", kind="candidate")
def build_ki_termination_quad_candidate(
    environment_params: Mapping[str, Any],
    product_params: Mapping[str, Any],
    quantities: Sequence[str],
    params: Mapping[str, Any],
) -> KITerminationQuadCandidate:
    return KITerminationQuadCandidate(environment_params=environment_params, product_params=product_params,
                                      quantities=quantities, params=params)
