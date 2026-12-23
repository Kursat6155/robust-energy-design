"""Weather capacity-factor data, PV and wind conversion models.

Processed hourly capacity factors come from the Open-Meteo Historical Weather
API (ERA5 reanalysis, CC BY 4.0). See ``tools/fetch_weather.py`` and
``data/weather_metadata.json`` for the retrieval and alignment details.
"""

from __future__ import annotations

import json
from importlib import resources
from typing import Iterable

import numpy as np

SITE_NAMES = ("puglia", "inner_mongolia", "west_texas")
SITE_LABELS = {
    "puglia": "Puglia, Italy",
    "inner_mongolia": "Inner Mongolia, China",
    "west_texas": "West Texas, USA",
}
YEARS = tuple(range(2010, 2020))
OPTIMISATION_YEARS = tuple(range(2010, 2017))
TEST_YEARS = tuple(range(2017, 2020))
NOMINAL_WEATHER_YEAR = 0  # special code: hourly mean over 2010-2016 (averaged year)
MONTH_LENGTHS = (744, 672, 744, 720, 744, 720, 744, 744, 720, 744, 720, 744)

WIND_CUT_IN = 3.0
WIND_RATED = 12.0
WIND_CUT_OUT = 25.0
PV_NOCT = 45.0
PV_TEMP_COEFF = -0.004
PV_SYSTEM_LOSS = 0.14


def pv_capacity_factor(ghi: np.ndarray, temp_c: np.ndarray) -> np.ndarray:
    """PV capacity factor per unit DC capacity from horizontal irradiance."""
    ghi_arr = np.asarray(ghi, dtype=float)
    temp_arr = np.asarray(temp_c, dtype=float)
    cell_temp = temp_arr + (PV_NOCT - 20.0) / 800.0 * ghi_arr
    temp_factor = 1.0 + PV_TEMP_COEFF * (cell_temp - 25.0)
    cf = (ghi_arr / 1000.0) * temp_factor * (1.0 - PV_SYSTEM_LOSS)
    return np.clip(cf, 0.0, 1.0)


def wind_capacity_factor(speed_ms: np.ndarray) -> np.ndarray:
    """Wind capacity factor at 100 m hub height from a cubic power curve."""
    speed = np.asarray(speed_ms, dtype=float)
    cf = np.zeros_like(speed)
    ramp = (speed > WIND_CUT_IN) & (speed < WIND_RATED)
    cf[ramp] = (speed[ramp] ** 3 - WIND_CUT_IN**3) / (WIND_RATED**3 - WIND_CUT_IN**3)
    cf[(speed >= WIND_RATED) & (speed <= WIND_CUT_OUT)] = 1.0
    return np.clip(cf, 0.0, 1.0)


def _data_file(name: str):
    return resources.files("robustdesign").joinpath("data", name)


def load_metadata() -> dict:
    """Load the weather metadata JSON shipped with the package."""
    with _data_file("weather_metadata.json").open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_site(site: str) -> tuple[np.ndarray, np.ndarray]:
    """Return PV and wind capacity factors of shape (10, 8760) for a site.

    Row i corresponds to year 2010 + i. Every row has 8760 hours (29 February
    is removed from leap years).
    """
    if site not in SITE_NAMES:
        raise ValueError(f"unknown site: {site}")
    with _data_file(f"{site}.npz").open("rb") as handle:
        with np.load(handle) as data:
            pv = np.asarray(data["pv_cf"], dtype=np.float32)
            wind = np.asarray(data["wind_cf"], dtype=np.float32)
    if pv.shape != (10, 8760) or wind.shape != (10, 8760):
        raise ValueError("unexpected weather array shape")
    return pv, wind


def nominal_year(pv: np.ndarray, wind: np.ndarray,
                 years: Iterable[int] = OPTIMISATION_YEARS) -> tuple[np.ndarray, np.ndarray]:
    """Hour-by-hour mean capacity factors over the selected calendar years.

    This is the averaged year. It smooths out calm and cloudy spells and is
    kept as a separate sensitivity case, not as the main nominal baseline.
    """
    indices = [int(year) - 2010 for year in years]
    return pv[indices].mean(axis=0).astype(np.float64), wind[indices].mean(axis=0).astype(
        np.float64
    )


def monthly_means(cf: np.ndarray) -> np.ndarray:
    """Return monthly capacity-factor means of shape (n_years, 12)."""
    cf_arr = np.asarray(cf, dtype=float)
    out = np.empty((cf_arr.shape[0], 12), dtype=float)
    for i in range(cf_arr.shape[0]):
        start = 0
        for m, length in enumerate(MONTH_LENGTHS):
            out[i, m] = cf_arr[i, start:start + length].mean()
            start += length
    return out


def select_typical_year(pv: np.ndarray, wind: np.ndarray,
                        years: Iterable[int] = OPTIMISATION_YEARS) -> tuple[int, dict[str, float]]:
    """Choose the real calendar year closest to the multi-year monthly climate.

    For each candidate calendar year in ``years``, form 12 monthly PV means and
    12 monthly wind means. Standardise every monthly feature by its across-year
    standard deviation over the reference years, then compute the root-mean-square
    distance to the reference-year mean. The smallest distance selects the typical
    weather year used for the nominal design.
    """
    year_list = [int(y) for y in years]
    pv_arr = np.asarray(pv, dtype=float)
    wind_arr = np.asarray(wind, dtype=float)
    ref_idx = [y - 2010 for y in year_list]
    features = np.hstack([monthly_means(pv_arr), monthly_means(wind_arr)])
    ref_mean = features[ref_idx].mean(axis=0)
    ref_sd = features[ref_idx].std(axis=0, ddof=0)
    ref_sd = np.where(ref_sd > 1e-12, ref_sd, 1.0)
    distances = np.sqrt(np.mean(((features[ref_idx] - ref_mean) / ref_sd) ** 2, axis=1))
    best = int(np.argmin(distances))
    return year_list[best], {str(y): float(d) for y, d in zip(year_list, distances)}


def typical_year(site: str) -> int:
    """Return the stored real typical weather year (2010-2016) for a site."""
    if site not in SITE_NAMES:
        raise ValueError(f"unknown site: {site}")
    metadata = load_metadata()
    try:
        year = int(metadata["sites"][site]["typical_year"])
    except (KeyError, TypeError, ValueError) as exc:
        pv, wind = load_site(site)
        year, _ = select_typical_year(pv, wind)
        _ = exc
    if year not in OPTIMISATION_YEARS:
        raise ValueError(f"stored typical year {year} is outside 2010-2016")
    return year


def build_weather_tables() -> tuple[np.ndarray, np.ndarray]:
    """Build per-hour tables of shape (8760, 3 * 11) for all sites and years.

    Each site owns 11 columns: calendar years 2010-2019 (indices 0-9) and the
    nominal average year 2010-2016 (index 10).
    """
    pv_tables = []
    wind_tables = []
    for site in SITE_NAMES:
        pv, wind = load_site(site)
        pv_nom, wind_nom = nominal_year(pv, wind)
        pv_all = np.vstack([pv, pv_nom[None, :]])
        wind_all = np.vstack([wind, wind_nom[None, :]])
        pv_tables.append(pv_all)
        wind_tables.append(wind_all)
    pv_stack = np.vstack(pv_tables)
    wind_stack = np.vstack(wind_tables)
    return (
        np.ascontiguousarray(pv_stack.T, dtype=np.float64),
        np.ascontiguousarray(wind_stack.T, dtype=np.float64),
    )


def weather_code(site: str, year: int) -> int:
    """Column index in ``build_weather_tables`` for a site and year.

    ``year == 0`` selects the nominal average year over 2010-2016.
    """
    site_index = SITE_NAMES.index(site)
    if year == 0:
        year_index = 10
    elif 2010 <= year <= 2019:
        year_index = year - 2010
    else:
        raise ValueError(f"unsupported weather year: {year}")
    return site_index * 11 + year_index
