"""Fetch hourly ERA5 weather from Open-Meteo and store compact capacity factors.

Source: Open-Meteo Historical Weather API (ERA5 reanalysis), CC BY 4.0.
Open-Meteo terms checked 2026-12-23: free non-commercial use under CC BY 4.0.
Open-Meteo hourly documentation: ``shortwave_radiation`` is the mean of the
preceding hour, while temperature and wind speed are instantaneous at the
timestamp. To align hourly energy with the hour beginning at timestamp ``h``,
radiation is taken from the next timestamp ``h + 1``. Temperature and wind
speed are taken at ``h``.

PV model: horizontal global irradiance, cell temperature from ambient air
temperature and irradiance, linear efficiency derating and a fixed 14 %
system loss factor (performance ratio 0.86). Tilt and transposition are not
modelled.

Wind model: 100 m hub height using the API ``wind_speed_100m`` variable. The
power curve is cubic between cut-in 3 m/s and rated 12 m/s, rated from 12 to
25 m/s, and zero outside 3-25 m/s.

Run: python tools/fetch_weather.py
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

import numpy as np

API_URL = "https://archive-api.open-meteo.com/v1/archive"

SITES = {
    "puglia": {"name": "Puglia, southern Italy", "latitude": 41.46, "longitude": 15.55},
    "inner_mongolia": {"name": "Xilinhot, Inner Mongolia, China", "latitude": 43.93,
                       "longitude": 116.08},
    "west_texas": {"name": "Odessa, West Texas, USA", "latitude": 31.85,
                   "longitude": -102.37},
}

START_YEAR = 2010
END_YEAR = 2019
WIND_CUT_IN = 3.0
WIND_RATED = 12.0
WIND_CUT_OUT = 25.0
PV_NOCT = 45.0
PV_TEMP_COEFF = -0.004
PV_SYSTEM_LOSS = 0.14


def fetch_site(site: dict, cache_dir: Path | None = None) -> dict:
    """Fetch hourly weather for one site from Open-Meteo."""
    cache = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache = cache_dir / f"{site['key']}_{START_YEAR}_{END_YEAR}.json"
    if cache is not None and cache.exists():
        return json.loads(cache.read_text())
    params = {
        "latitude": site["latitude"],
        "longitude": site["longitude"],
        "start_date": f"{START_YEAR}-01-01",
        "end_date": f"{END_YEAR + 1}-01-01",
        "hourly": "shortwave_radiation,temperature_2m,wind_speed_100m",
        "models": "era5",
        "wind_speed_unit": "ms",
        "timezone": "UTC",
    }
    url = API_URL + "?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(url, headers={"User-Agent": "robust-energy-design/0.1.0"})
    with urllib.request.urlopen(request, timeout=120) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if "hourly" not in payload:
        raise RuntimeError(f"unexpected API response: {payload}")
    if cache is not None:
        cache.write_text(json.dumps(payload))
    return payload


def pv_capacity_factor(ghi: np.ndarray, temp_c: np.ndarray) -> np.ndarray:
    """PV capacity factor per unit DC capacity, horizontal irradiance model."""
    cell_temp = temp_c + (PV_NOCT - 20.0) / 800.0 * ghi
    temp_factor = 1.0 + PV_TEMP_COEFF * (cell_temp - 25.0)
    cf = (ghi / 1000.0) * temp_factor * (1.0 - PV_SYSTEM_LOSS)
    return np.clip(cf, 0.0, 1.0)


def wind_capacity_factor(speed_ms: np.ndarray) -> np.ndarray:
    """Wind capacity factor from the documented cubic turbine curve at 100 m."""
    speed = np.asarray(speed_ms, dtype=float)
    cf = np.zeros_like(speed)
    ramp = (speed > WIND_CUT_IN) & (speed < WIND_RATED)
    cf[ramp] = (speed[ramp] ** 3 - WIND_CUT_IN**3) / (WIND_RATED**3 - WIND_CUT_IN**3)
    cf[(speed >= WIND_RATED) & (speed <= WIND_CUT_OUT)] = 1.0
    return np.clip(cf, 0.0, 1.0)



MONTH_LENGTHS = (744, 672, 744, 720, 744, 720, 744, 744, 720, 744, 720, 744)


def monthly_means(cf: np.ndarray) -> np.ndarray:
    """Return (n_years, 24) monthly means: 12 PV-like months then 12 wind-like months."""
    out = np.empty((cf.shape[0], 24), dtype=float)
    for i in range(cf.shape[0]):
        start = 0
        for m, length in enumerate(MONTH_LENGTHS):
            out[i, m] = cf[i, start:start + length].mean()
            start += length
    return out


def select_typical_year(
    pv: np.ndarray, wind: np.ndarray, years=range(2010, 2017)
) -> tuple[int, dict]:
    """Choose the calendar year whose monthly PV and wind CFs are closest to the multi-year mean.

    Features are the 12 monthly PV means and 12 monthly wind means. Each feature is
    standardised by its across-year standard deviation over the reference years, and
    the distance is the root mean square of the standardised differences.
    """
    ref_idx = [int(y) - START_YEAR for y in years]
    pv_m = monthly_means(pv)
    wind_m = monthly_means(wind)
    features = np.hstack([pv_m[:, :12], wind_m[:, :12]])
    ref_mean = features[ref_idx].mean(axis=0)
    ref_sd = features[ref_idx].std(axis=0, ddof=0)
    ref_sd = np.where(ref_sd > 1e-12, ref_sd, 1.0)
    distances = np.sqrt(np.mean(((features[ref_idx] - ref_mean) / ref_sd) ** 2, axis=1))
    best = int(np.argmin(distances))
    chosen = int(years[best])
    return chosen, {str(int(y)): float(d) for y, d in zip(years, distances)}


def drop_leap_day(hourly: np.ndarray, start_year: int) -> np.ndarray:
    """Return an array of shape (n_years, 8760) by dropping 29 February."""
    n_years = END_YEAR - START_YEAR + 1
    # 2010-2019 has two leap years (2012 and 2016): 3652 days = 87648 hours.
    expected = n_years * 8760 + 48
    if hourly.shape[0] != expected:
        raise ValueError(f"unexpected hourly length {hourly.shape[0]}")
    out = np.empty((n_years, 8760), dtype=np.float32)
    cursor = 0
    for year_offset in range(n_years):
        year = start_year + year_offset
        days = 366 if (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)) else 365
        year_hours = hourly[cursor:cursor + days * 24]
        cursor += days * 24
        if days == 366:
            leap_start = (datetime(year, 2, 29) - datetime(year, 1, 1)).days * 24
            year_hours = np.delete(year_hours, np.arange(leap_start, leap_start + 24))
        out[year_offset] = year_hours
    return out


def process_site(site_key: str, site: dict, payload: dict) -> dict:
    hourly = payload["hourly"]
    times = hourly["time"]
    raw_rad = np.asarray(hourly["shortwave_radiation"], dtype=float)
    raw_temp = np.asarray(hourly["temperature_2m"], dtype=float)
    raw_wind = np.asarray(hourly["wind_speed_100m"], dtype=float)
    if not (len(times) == len(raw_rad) == len(raw_temp) == len(raw_wind)):
        raise ValueError("time and variable lengths differ")
    n_hours = (datetime(END_YEAR + 1, 1, 1) - datetime(START_YEAR, 1, 1)).days * 24
    # Radiation label t+1 is the mean over the hour starting at label t.
    rad_aligned = raw_rad[1:n_hours + 1]
    temp_aligned = raw_temp[:n_hours]
    wind_aligned = raw_wind[:n_hours]
    pv_cf = pv_capacity_factor(rad_aligned, temp_aligned)
    wind_cf = wind_capacity_factor(wind_aligned)
    pv_years = drop_leap_day(pv_cf, START_YEAR)
    wind_years = drop_leap_day(wind_cf, START_YEAR)
    return {"pv_cf": pv_years, "wind_cf": wind_years}


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    data_dir = repo_root / "src" / "robustdesign" / "data"
    cache_dir = repo_root / "results" / "raw_weather_cache"
    data_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "source": "Open-Meteo Historical Weather API (ERA5 reanalysis)",
        "source_url": "https://open-meteo.com/en/docs/historical-weather-api",
        "models": "era5",
        "licence": "CC BY 4.0",
        "retrieved": "2026-12-23",
        "citation": [
            "Zippenfenig, P. (2023). Open-Meteo.com Weather API. Zenodo. "
            "https://doi.org/10.5281/ZENODO.7970649",
            "Hersbach, H. et al. (2020). The ERA5 global reanalysis. Quarterly Journal of "
            "the Royal Meteorological Society, 146, 1999-2049. https://doi.org/10.1002/qj.3803",
        ],
        "radiation_alignment": (
            "shortwave_radiation at timestamp t+1 (preceding-hour mean) is assigned to the "
            "hour starting at timestamp t; temperature and wind speed are instantaneous at t"
        ),
        "leap_day": "29 February removed from 2012 and 2016; each year has 8760 hours",
        "pv_model": (
            "horizontal GHI; cell temperature = T_amb + (45-20)/800 * GHI; "
            "efficiency factor 1 - 0.004*(T_cell-25); 14 % system loss (PR 0.86)"
        ),
        "wind_model": (
            "wind_speed_100m at 100 m hub height; cubic ramp from 3 to 12 m/s, rated 12-25 m/s, "
            "zero outside 3-25 m/s"
        ),
        "sites": {},
    }
    for site_key, site_info in SITES.items():
        site = dict(site_info, key=site_key)
        payload = fetch_site(site, cache_dir)
        arrays = process_site(site_key, site, payload)
        np.savez_compressed(
            data_dir / f"{site_key}.npz",
            pv_cf=arrays["pv_cf"],
            wind_cf=arrays["wind_cf"],
        )
        typical, distances = select_typical_year(arrays["pv_cf"], arrays["wind_cf"])
        metadata["sites"][site_key] = {
            "name": site["name"],
            "typical_year": typical,
            "typical_year_rule": (
                "calendar year in 2010-2016 with smallest root-mean-square standardised "
                "distance of its 12 monthly PV and 12 monthly wind capacity-factor means "
                "to the 2010-2016 monthly means (each feature standardised by its "
                "across-year standard deviation in 2010-2016)"
            ),
            "typical_year_distances": distances,
            "latitude_requested": site["latitude"],
            "longitude_requested": site["longitude"],
            "latitude_returned": payload.get("latitude"),
            "longitude_returned": payload.get("longitude"),
            "elevation_m": payload.get("elevation"),
            "pv_cf_mean": float(arrays["pv_cf"].mean()),
            "wind_cf_mean": float(arrays["wind_cf"].mean()),
            "pv_cf_annual": arrays["pv_cf"].mean(axis=1).astype(float).tolist(),
            "wind_cf_annual": arrays["wind_cf"].mean(axis=1).astype(float).tolist(),
        }
        print(
            f"{site_key}: PV CF {arrays['pv_cf'].mean():.3f}, "
            f"wind CF {arrays['wind_cf'].mean():.3f}"
        )
    (data_dir / "weather_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
