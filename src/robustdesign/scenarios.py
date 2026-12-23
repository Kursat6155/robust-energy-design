"""Illustrative uncertainty ranges and scenario generation for the design case."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .plant import FACTOR_NAMES, ScenarioSet
from .weather import NOMINAL_WEATHER_YEAR, typical_year
from .sampling import (
    Marginal,
    lognormal,  # re-exported for convenience in notebooks
    normal_truncated,
    sample_marginals,
    triangular,
)

__all__ = [
    "FACTOR_NAMES",
    "UNCERTAINTIES",
    "CENTRAL_VALUES",
    "central_scenario",
    "averaged_scenario",
    "sample_scenarios",
    "regret_scenarios",
    "uncertainty_table",
    "lognormal",
]


@dataclass(frozen=True)
class Uncertainty:
    name: str
    marginal: Marginal
    central: float
    unit: str
    reason: str
    label: str


# All ranges below are ILLUSTRATIVE assumptions, not values taken from a cited study.
UNCERTAINTIES: dict[str, Uncertainty] = {
    "renewable_capex_mult": Uncertainty(
        "renewable_capex_mult",
        triangular(0.8, 1.0, 1.3),
        1.0,
        "-",
        "Assumption: -20 % to +30 % around illustrative PV and wind capex.",
        "Renewable capex multiplier",
    ),
    "battery_capex": Uncertainty(
        "battery_capex",
        triangular(180.0, 250.0, 350.0),
        250.0,
        "EUR/kWh",
        "Assumption: illustrative battery capital cost range.",
        "Battery capex",
    ),
    "electrolyser_capex": Uncertainty(
        "electrolyser_capex",
        triangular(400.0, 600.0, 900.0),
        600.0,
        "EUR/kW",
        "Assumption: illustrative electrolyser capital cost range.",
        "Electrolyser capex",
    ),
    "discount_rate": Uncertainty(
        "discount_rate",
        triangular(0.04, 0.06, 0.10),
        0.06,
        "1/yr",
        "Assumption: illustrative weighted average cost of capital range.",
        "Discount rate",
    ),
    "lifetime": Uncertainty(
        "lifetime",
        triangular(15.0, 20.0, 30.0),
        20.0,
        "yr",
        "Assumption: illustrative project economic lifetime range.",
        "Project lifetime",
    ),
    "sec": Uncertainty(
        "sec",
        triangular(45.0, 50.0, 58.0),
        50.0,
        "kWh/kg",
        "Assumption: illustrative electrolyser specific consumption range.",
        "Electrolyser SEC",
    ),
    "degradation": Uncertainty(
        "degradation",
        triangular(0.002, 0.004, 0.008),
        0.004,
        "1/yr",
        "Assumption: illustrative stack degradation range.",
        "Electrolyser degradation",
    ),
    "battery_eff_rt": Uncertainty(
        "battery_eff_rt",
        triangular(0.85, 0.90, 0.95),
        0.90,
        "-",
        "Assumption: illustrative battery round-trip efficiency range.",
        "Battery round-trip efficiency",
    ),
    "pv_bias": Uncertainty(
        "pv_bias",
        normal_truncated(1.0, 0.06, 0.85, 1.15),
        1.0,
        "-",
        "Assumption: PV yield model bias, truncated normal 6 % standard deviation.",
        "PV model bias",
    ),
    "wind_bias": Uncertainty(
        "wind_bias",
        normal_truncated(1.0, 0.10, 0.75, 1.25),
        1.0,
        "-",
        "Assumption: wind yield model bias, truncated normal 10 % standard deviation.",
        "Wind model bias",
    ),
    "demand_level": Uncertainty(
        "demand_level",
        triangular(0.85, 1.0, 1.15),
        1.0,
        "-",
        "Assumption: illustrative hydrogen demand uncertainty of +/- 15 %.",
        "Demand level",
    ),
}

CENTRAL_VALUES = {name: spec.central for name, spec in UNCERTAINTIES.items()}


def uncertainty_table() -> list[dict[str, object]]:
    """Human-readable description of the illustrative uncertainty ranges."""
    rows = []
    for name in FACTOR_NAMES:
        spec = UNCERTAINTIES[name]
        rows.append(
            {
                "name": name,
                "label": spec.label,
                "kind": spec.marginal.kind,
                "parameters": list(spec.marginal.params),
                "central": spec.central,
                "unit": spec.unit,
                "reason": spec.reason,
            }
        )
    return rows


def _weather_years_balanced(n: int, years: Sequence[int], rng: np.random.Generator) -> np.ndarray:
    base = np.tile(np.asarray(years, dtype=int), int(np.ceil(n / len(years))))[:n]
    return rng.permutation(base)


def sample_scenarios(
    site: str,
    n: int,
    seed: int,
    years: Sequence[int],
    sampler: str = "lhs",
) -> ScenarioSet:
    """Sample n scenarios with balanced weather-year assignment."""
    if n < 1:
        raise ValueError("n must be positive")
    marginals = [UNCERTAINTIES[name].marginal for name in FACTOR_NAMES]
    values = sample_marginals(n, marginals, sampler=sampler, seed=seed)
    factors = {name: values[:, j] for j, name in enumerate(FACTOR_NAMES)}
    rng = np.random.default_rng(seed + 10_007)
    weather = _weather_years_balanced(n, years, rng)
    return ScenarioSet(factors=factors, weather_year=weather, site=site)


def central_scenario(site: str, weather_year: int | None = None) -> ScenarioSet:
    """Single deterministic nominal scenario: central values and a chosen year.

    By default the weather year is the stored real typical calendar year from
    2010-2016 for the site (see ``robustdesign.weather.typical_year``). Pass
    ``weather_year=0`` to use the averaged 2010-2016 year instead.
    """
    year = typical_year(site) if weather_year is None else int(weather_year)
    factors = {name: np.array([CENTRAL_VALUES[name]]) for name in FACTOR_NAMES}
    return ScenarioSet(factors=factors, weather_year=np.array([year]), site=site)


def averaged_scenario(site: str) -> ScenarioSet:
    """Single deterministic scenario on the averaged 2010-2016 weather year.

    This is kept as a separate sensitivity baseline: averaging hourly capacity
    factors removes calm and cloudy spells and is not a real calendar year.
    """
    return central_scenario(site, weather_year=NOMINAL_WEATHER_YEAR)


def regret_scenarios(site: str) -> ScenarioSet:
    """Finite scenario set of 70 balanced LHS draws for min-max regret."""
    return sample_scenarios(
        site,
        n=70,
        seed=404,
        years=range(2010, 2017),
        sampler="lhs",
    )
