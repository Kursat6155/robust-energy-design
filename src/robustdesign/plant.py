"""Hourly rule-based dispatch and annualised cost model for the hydrogen plant.

All cost numbers are ILLUSTRATIVE assumptions for method demonstration. They
are not a cost forecast and not taken from a vendor quote.

Dispatch rules (hourly, energy and mass conserving)
---------------------------------------------------
At each hour:

1. Renewable generation ``G`` (MW) supplies the electrolyser up to the smaller
   of the demand power ``D * SEC`` and the electrolyser rating ``E``. The
   remaining power gap, if any, is filled by the battery (limited by a 2-hour
   battery power rating ``0.5 * B`` and by stored energy).
2. Any power surplus after direct electrolysis charges the battery up to its
   power and energy headroom with one-way efficiency ``eta = sqrt(eta_rt)``.
   Remaining surplus goes to extra hydrogen production limited by spare
   electrolyser rating and tank headroom. The rest is curtailed.
3. Hydrogen production from the electrolyser serves current demand. A remaining
   deficit is discharged from the hydrogen tank. Any remaining deficit is unmet
   demand and is bought at the penalty price.
4. The battery and tank start empty each year. No minimum electrolyser load,
   tank leakage, or grid import of electricity is modelled.

The battery power rating is assumed to be ``0.5 * B`` MW (2-hour duration).
The electrolyser specific consumption is averaged over the project lifetime
using the degradation rate: ``SEC_eff = SEC * (1 + d * (L - 1) / 2)``.

The default backend is compiled with Numba when the optional ``fast`` extra is
installed, and otherwise uses the pure NumPy vectorised fallback. Both paths
implement the same scalar dispatch rules.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

from .accelerators import NUMBA_AVAILABLE, kernel_balance, kernel_costs
from .weather import SITE_NAMES, build_weather_tables, weather_code

DESIGN_NAMES = ("pv_mw", "wind_mw", "battery_mwh", "electrolyser_mw", "tank_kg")
DESIGN_BOUNDS = np.array(
    [
        [0.0, 150.0],       # PV MW
        [0.0, 100.0],       # wind MW
        [0.0, 300.0],       # battery MWh
        [0.0, 60.0],        # electrolyser MW
        [0.0, 60000.0],     # hydrogen tank kg
    ],
    dtype=float,
)

FACTOR_NAMES = (
    "renewable_capex_mult",
    "battery_capex",
    "electrolyser_capex",
    "discount_rate",
    "lifetime",
    "sec",
    "degradation",
    "battery_eff_rt",
    "pv_bias",
    "wind_bias",
    "demand_level",
)

_DEFAULT_CHUNK_SIZE = 2000


def dispatch_backend(requested: str = "auto") -> str:
    """Return the dispatch backend used for the next evaluation.

    ``auto`` uses Numba when installed and not disabled through the
    ``ROBUSTDESIGN_BACKEND=numpy`` environment variable. Explicit values are
    ``numpy`` and ``numba``.
    """
    if requested == "numpy":
        return "numpy"
    if requested == "numba":
        if not NUMBA_AVAILABLE:
            raise RuntimeError("numba backend requested but numba is not installed")
        return "numba"
    if requested != "auto":
        raise ValueError("backend must be 'auto', 'numpy' or 'numba'")
    if os.environ.get("ROBUSTDESIGN_BACKEND", "").lower() == "numpy":
        return "numpy"
    return "numba" if NUMBA_AVAILABLE else "numpy"


@dataclass(frozen=True)
class CostModel:
    """Illustrative base economic and operational assumptions."""

    pv_capex_eur_per_kw: float = 650.0
    wind_capex_eur_per_kw: float = 1200.0
    tank_capex_eur_per_kg: float = 400.0
    pv_om_fraction: float = 0.015
    wind_om_fraction: float = 0.020
    battery_om_fraction: float = 0.015
    electrolyser_om_fraction: float = 0.030
    tank_om_fraction: float = 0.010
    penalty_eur_per_kg: float = 12.0
    base_demand_kg_per_h: float = 200.0
    hours_per_year: int = 8760


@dataclass
class ScenarioSet:
    """Arrays of uncertain input factors and weather-year codes for n scenarios."""

    factors: dict[str, np.ndarray]
    weather_year: np.ndarray
    site: str
    extra: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = len(self.weather_year)
        if n == 0:
            raise ValueError("empty scenario set")
        for name in FACTOR_NAMES:
            arr = np.asarray(self.factors[name], dtype=float)
            if arr.shape != (n,):
                raise ValueError(f"factor {name} has wrong shape")
            self.factors[name] = arr
        self.weather_year = np.asarray(self.weather_year, dtype=int)
        if self.site not in SITE_NAMES:
            raise ValueError(f"unknown site: {self.site}")

    @property
    def n(self) -> int:
        return int(self.weather_year.shape[0])

    def take(self, idx: np.ndarray | list[int]) -> "ScenarioSet":
        idx_arr = np.asarray(idx)
        return ScenarioSet(
            factors={k: v[idx_arr] for k, v in self.factors.items()},
            weather_year=self.weather_year[idx_arr],
            site=self.site,
            extra={k: v[idx_arr] for k, v in self.extra.items()},
        )

    def repeat(self, repeats: int) -> "ScenarioSet":
        return ScenarioSet(
            factors={k: np.tile(v, repeats) for k, v in self.factors.items()},
            weather_year=np.tile(self.weather_year, repeats),
            site=self.site,
            extra={k: np.tile(v, repeats) for k, v in self.extra.items()},
        )

    def weather_codes(self) -> np.ndarray:
        return np.array([weather_code(self.site, int(y)) for y in self.weather_year], dtype=int)


class _WeatherCache:
    """Lazy loader for the combined 8760 x 33 weather table."""

    _tables: tuple[np.ndarray, np.ndarray] | None = None
    _transposed: tuple[np.ndarray, np.ndarray] | None = None

    @classmethod
    def get(cls) -> tuple[np.ndarray, np.ndarray]:
        if cls._tables is None:
            cls._tables = build_weather_tables()
        return cls._tables

    @classmethod
    def get_transposed(cls) -> tuple[np.ndarray, np.ndarray]:
        if cls._transposed is None:
            pv, wind = cls.get()
            cls._transposed = (
                np.ascontiguousarray(pv.T, dtype=np.float64),
                np.ascontiguousarray(wind.T, dtype=np.float64),
            )
        return cls._transposed


def _numpy_dispatch(
    pv_table: np.ndarray,
    wind_table: np.ndarray,
    codes: np.ndarray,
    pv_coeff: np.ndarray,
    wind_coeff: np.ndarray,
    p_target: np.ndarray,
    p_bat_max: np.ndarray,
    eta: np.ndarray,
    inv_eta: np.ndarray,
    inv_sec: np.ndarray,
    sec_eff: np.ndarray,
    bat_mwh: np.ndarray,
    el_mw: np.ndarray,
    tank_kg: np.ndarray,
    demand: np.ndarray,
    p_bat_max_ac: np.ndarray,
    hours: int,
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure NumPy fallback with preallocated buffers and row chunks."""
    n = codes.shape[0]
    unmet_all = np.empty(n)
    e_out_all = np.empty(n)
    h_out_all = np.empty(n)

    for start in range(0, n, chunk_size):
        stop = min(n, start + chunk_size)
        m = stop - start
        sl = slice(start, stop)
        pc = np.ascontiguousarray(pv_coeff[sl])
        wc = np.ascontiguousarray(wind_coeff[sl])
        pt = np.ascontiguousarray(p_target[sl])
        pbm = np.ascontiguousarray(p_bat_max[sl])
        pba = np.ascontiguousarray(p_bat_max_ac[sl])
        et = np.ascontiguousarray(eta[sl])
        iet = np.ascontiguousarray(inv_eta[sl])
        isec = np.ascontiguousarray(inv_sec[sl])
        se = np.ascontiguousarray(sec_eff[sl])
        bm = np.ascontiguousarray(bat_mwh[sl])
        em = np.ascontiguousarray(el_mw[sl])
        tk = np.ascontiguousarray(tank_kg[sl])
        dem = np.ascontiguousarray(demand[sl])
        c_chunk = np.ascontiguousarray(codes[sl], dtype=np.int64)

        e_bat = np.zeros(m)
        h_tank = np.zeros(m)
        unmet = np.zeros(m)
        gen = np.empty(m)
        tmp = np.empty(m)
        tmp2 = np.empty(m)
        pd = np.empty(m)
        surplus = np.empty(m)
        gap = np.empty(m)
        pdis = np.empty(m)
        pextra = np.empty(m)
        hextra = np.empty(m)
        deficit = np.empty(m)
        hout = np.empty(m)

        for t in range(hours):
            pv_row = pv_table[t]
            wind_row = wind_table[t]
            np.take(pv_row, c_chunk, out=gen)
            gen *= pc
            np.take(wind_row, c_chunk, out=tmp)
            tmp *= wc
            gen += tmp

            np.minimum(gen, pt, out=pd)
            np.subtract(gen, pd, out=surplus)
            np.subtract(pt, pd, out=gap)

            np.multiply(surplus, et, out=tmp)
            np.minimum(tmp, pba, out=tmp)
            np.subtract(bm, e_bat, out=tmp2)
            np.maximum(tmp2, 0.0, out=tmp2)
            np.minimum(tmp, tmp2, out=tmp)
            np.add(e_bat, tmp, out=e_bat)
            np.multiply(tmp, iet, out=tmp2)
            np.subtract(surplus, tmp2, out=surplus)

            np.minimum(gap, pbm, out=tmp)
            np.multiply(e_bat, et, out=tmp2)
            np.minimum(tmp, tmp2, out=pdis)
            np.multiply(pdis, iet, out=tmp)
            np.subtract(e_bat, tmp, out=e_bat)
            np.maximum(e_bat, 0.0, out=e_bat)

            np.subtract(tk, h_tank, out=tmp)
            np.maximum(tmp, 0.0, out=tmp)
            np.multiply(tmp, se, out=tmp)
            np.subtract(em, pd, out=tmp2)
            np.minimum(surplus, tmp2, out=tmp2)
            np.minimum(tmp2, tmp, out=pextra)
            np.multiply(pextra, isec, out=hextra)
            np.add(h_tank, hextra, out=h_tank)

            np.add(pd, pdis, out=tmp)
            np.multiply(tmp, isec, out=tmp)
            np.subtract(dem, tmp, out=deficit)
            np.maximum(deficit, 0.0, out=deficit)
            np.minimum(deficit, h_tank, out=hout)
            np.subtract(h_tank, hout, out=h_tank)
            np.subtract(deficit, hout, out=tmp)
            np.add(unmet, tmp, out=unmet)

        unmet_all[sl] = unmet
        e_out_all[sl] = e_bat
        h_out_all[sl] = h_tank
    return unmet_all, e_out_all, h_out_all


def _numpy_dispatch_balance(
    pv_table: np.ndarray,
    wind_table: np.ndarray,
    codes: np.ndarray,
    pv_coeff: np.ndarray,
    wind_coeff: np.ndarray,
    p_target: np.ndarray,
    p_bat_max: np.ndarray,
    eta: np.ndarray,
    inv_eta: np.ndarray,
    inv_sec: np.ndarray,
    sec_eff: np.ndarray,
    bat_mwh: np.ndarray,
    el_mw: np.ndarray,
    tank_kg: np.ndarray,
    demand: np.ndarray,
    p_bat_max_ac: np.ndarray,
    hours: int,
    chunk_size: int = _DEFAULT_CHUNK_SIZE,
) -> tuple[np.ndarray, ...]:
    """Pure NumPy fallback for the diagnostic balance pass."""
    n = codes.shape[0]
    unmet_all = np.empty(n)
    e_out_all = np.empty(n)
    h_end_all = np.empty(n)
    gen_all = np.empty(n)
    charge_all = np.empty(n)
    direct_all = np.empty(n)
    extra_all = np.empty(n)
    dis_all = np.empty(n)
    curtail_all = np.empty(n)
    h_el_all = np.empty(n)
    h_extra_all = np.empty(n)
    h_out_tot_all = np.empty(n)
    demand_all = np.empty(n)

    for start in range(0, n, chunk_size):
        stop = min(n, start + chunk_size)
        m = stop - start
        sl = slice(start, stop)
        pc = np.ascontiguousarray(pv_coeff[sl])
        wc = np.ascontiguousarray(wind_coeff[sl])
        pt = np.ascontiguousarray(p_target[sl])
        pbm = np.ascontiguousarray(p_bat_max[sl])
        pba = np.ascontiguousarray(p_bat_max_ac[sl])
        et = np.ascontiguousarray(eta[sl])
        iet = np.ascontiguousarray(inv_eta[sl])
        isec = np.ascontiguousarray(inv_sec[sl])
        se = np.ascontiguousarray(sec_eff[sl])
        bm = np.ascontiguousarray(bat_mwh[sl])
        em = np.ascontiguousarray(el_mw[sl])
        tk = np.ascontiguousarray(tank_kg[sl])
        dem = np.ascontiguousarray(demand[sl])
        c_chunk = np.ascontiguousarray(codes[sl], dtype=np.int64)

        e_bat = np.zeros(m)
        h_tank = np.zeros(m)
        unmet = np.zeros(m)
        gen_tot = np.zeros(m)
        charge_tot = np.zeros(m)
        direct_tot = np.zeros(m)
        extra_tot = np.zeros(m)
        dis_tot = np.zeros(m)
        curtail_tot = np.zeros(m)
        h_el_tot = np.zeros(m)
        h_extra_tot = np.zeros(m)
        h_out_tot = np.zeros(m)
        demand_tot = np.zeros(m)

        gen = np.empty(m)
        tmp = np.empty(m)
        tmp2 = np.empty(m)
        pd = np.empty(m)
        surplus = np.empty(m)
        gap = np.empty(m)
        pdis = np.empty(m)
        pextra = np.empty(m)
        hextra = np.empty(m)
        hel = np.empty(m)
        deficit = np.empty(m)
        hout = np.empty(m)

        for t in range(hours):
            pv_row = pv_table[t]
            wind_row = wind_table[t]
            np.take(pv_row, c_chunk, out=gen)
            gen *= pc
            np.take(wind_row, c_chunk, out=tmp)
            tmp *= wc
            gen += tmp
            gen_tot += gen

            np.minimum(gen, pt, out=pd)
            np.subtract(gen, pd, out=surplus)
            np.subtract(pt, pd, out=gap)
            direct_tot += pd

            np.multiply(surplus, et, out=tmp)
            np.minimum(tmp, pba, out=tmp)
            np.subtract(bm, e_bat, out=tmp2)
            np.maximum(tmp2, 0.0, out=tmp2)
            np.minimum(tmp, tmp2, out=tmp)
            np.add(e_bat, tmp, out=e_bat)
            np.multiply(tmp, iet, out=tmp2)
            np.subtract(surplus, tmp2, out=surplus)
            charge_tot += tmp2

            np.minimum(gap, pbm, out=tmp)
            np.multiply(e_bat, et, out=tmp2)
            np.minimum(tmp, tmp2, out=pdis)
            np.multiply(pdis, iet, out=tmp)
            np.subtract(e_bat, tmp, out=e_bat)
            np.maximum(e_bat, 0.0, out=e_bat)
            dis_tot += pdis

            np.subtract(tk, h_tank, out=tmp)
            np.maximum(tmp, 0.0, out=tmp)
            np.multiply(tmp, se, out=tmp)
            np.subtract(em, pd, out=tmp2)
            np.minimum(surplus, tmp2, out=tmp2)
            np.minimum(tmp2, tmp, out=pextra)
            np.multiply(pextra, isec, out=hextra)
            np.add(h_tank, hextra, out=h_tank)
            extra_tot += pextra
            h_extra_tot += hextra
            np.subtract(surplus, pextra, out=tmp)
            curtail_tot += tmp

            np.add(pd, pdis, out=hel)
            np.multiply(hel, isec, out=hel)
            h_el_tot += hel
            np.subtract(dem, hel, out=deficit)
            np.maximum(deficit, 0.0, out=deficit)
            np.minimum(deficit, h_tank, out=hout)
            np.subtract(h_tank, hout, out=h_tank)
            h_out_tot += hout
            np.subtract(deficit, hout, out=tmp)
            np.add(unmet, tmp, out=unmet)
            demand_tot += dem

        unmet_all[sl] = unmet
        e_out_all[sl] = e_bat
        h_end_all[sl] = h_tank
        gen_all[sl] = gen_tot
        charge_all[sl] = charge_tot
        direct_all[sl] = direct_tot
        extra_all[sl] = extra_tot
        dis_all[sl] = dis_tot
        curtail_all[sl] = curtail_tot
        h_el_all[sl] = h_el_tot
        h_extra_all[sl] = h_extra_tot
        h_out_tot_all[sl] = h_out_tot
        demand_all[sl] = demand_tot

    return (
        unmet_all,
        e_out_all,
        h_end_all,
        gen_all,
        charge_all,
        direct_all,
        extra_all,
        dis_all,
        curtail_all,
        h_el_all,
        h_extra_all,
        h_out_tot_all,
        demand_all,
    )


def evaluate_rows(
    designs: np.ndarray,
    scenarios: ScenarioSet,
    cost_model: CostModel | None = None,
    track_balance: bool = False,
    pv_table: np.ndarray | None = None,
    wind_table: np.ndarray | None = None,
    weather_codes: np.ndarray | None = None,
    backend: str = "auto",
    chunk_size: int = _DEFAULT_CHUNK_SIZE,
) -> dict[str, np.ndarray]:
    """Evaluate a batch of (design, scenario) pairs.

    Parameters
    ----------
    designs : ndarray of shape (N, 5)
        Each row is (PV MW, wind MW, battery MWh, electrolyser MW, tank kg).
    scenarios : ScenarioSet of length N
        Scenario inputs paired with each design row.
    track_balance : bool
        If True, also accumulate terms for the energy and mass balance tests.
    backend : {"auto", "numpy", "numba"}
        Dispatch implementation. Auto uses Numba when installed.
    chunk_size : int
        Row-chunk size used by the pure NumPy fallback.
    """
    cm = cost_model or CostModel()
    design_arr = np.asarray(designs, dtype=float)
    if design_arr.ndim == 1:
        design_arr = design_arr[None, :]
    n = design_arr.shape[0]
    if design_arr.shape[1] != 5:
        raise ValueError("designs must have five columns")
    if scenarios.n != n:
        raise ValueError("designs and scenarios must have the same number of rows")
    if np.any(design_arr < 0):
        raise ValueError("design capacities must be non-negative")

    if pv_table is None or wind_table is None:
        pv_table, wind_table = _WeatherCache.get()
        cached_tables = True
    else:
        cached_tables = False
    if weather_codes is None:
        weather_codes = scenarios.weather_codes()
    weather_codes = np.asarray(weather_codes, dtype=np.int64).reshape(n)

    fac = scenarios.factors
    pv_mw = np.ascontiguousarray(design_arr[:, 0])
    wind_mw = np.ascontiguousarray(design_arr[:, 1])
    bat_mwh = np.ascontiguousarray(design_arr[:, 2])
    el_mw = np.ascontiguousarray(design_arr[:, 3])
    tank_kg = np.ascontiguousarray(design_arr[:, 4])

    pv_bias = np.ascontiguousarray(fac["pv_bias"], dtype=np.float64)
    wind_bias = np.ascontiguousarray(fac["wind_bias"], dtype=np.float64)
    lifetime = np.ascontiguousarray(fac["lifetime"], dtype=np.float64)
    discount = np.ascontiguousarray(fac["discount_rate"], dtype=np.float64)
    degradation = np.ascontiguousarray(fac["degradation"], dtype=np.float64)
    sec = np.ascontiguousarray(fac["sec"], dtype=np.float64)
    battery_capex = np.ascontiguousarray(fac["battery_capex"], dtype=np.float64)
    electrolyser_capex = np.ascontiguousarray(fac["electrolyser_capex"], dtype=np.float64)
    ren_mult = np.ascontiguousarray(fac["renewable_capex_mult"], dtype=np.float64)
    demand_level = np.ascontiguousarray(fac["demand_level"], dtype=np.float64)
    battery_eff_rt = np.ascontiguousarray(fac["battery_eff_rt"], dtype=np.float64)

    sec_eff = sec * (1.0 + degradation * (lifetime - 1.0) / 2.0) / 1000.0
    demand = cm.base_demand_kg_per_h * demand_level
    eta = np.sqrt(battery_eff_rt)
    inv_eta = 1.0 / eta
    inv_sec = 1.0 / sec_eff
    p_target = np.minimum(demand * sec_eff, el_mw)
    p_bat_max = 0.5 * bat_mwh
    pv_coeff = pv_mw * pv_bias
    wind_coeff = wind_mw * wind_bias
    p_bat_max_ac = eta * p_bat_max
    hours = cm.hours_per_year

    chosen = dispatch_backend(backend)
    if chosen == "numba":
        if cached_tables:
            pvT, windT = _WeatherCache.get_transposed()
        else:
            pvT = np.ascontiguousarray(pv_table.T, dtype=np.float64)
            windT = np.ascontiguousarray(wind_table.T, dtype=np.float64)
        if track_balance:
            out = kernel_balance(
                pvT,
                windT,
                weather_codes,
                pv_coeff,
                wind_coeff,
                p_target,
                p_bat_max,
                eta,
                inv_eta,
                inv_sec,
                sec_eff,
                bat_mwh,
                el_mw,
                tank_kg,
                demand,
                p_bat_max_ac,
                hours,
            )
        else:
            out = kernel_costs(
                pvT,
                windT,
                weather_codes,
                pv_coeff,
                wind_coeff,
                p_target,
                p_bat_max,
                eta,
                inv_eta,
                inv_sec,
                sec_eff,
                bat_mwh,
                el_mw,
                tank_kg,
                demand,
                p_bat_max_ac,
                hours,
            )
    else:
        if track_balance:
            out = _numpy_dispatch_balance(
                pv_table,
                wind_table,
                weather_codes,
                pv_coeff,
                wind_coeff,
                p_target,
                p_bat_max,
                eta,
                inv_eta,
                inv_sec,
                sec_eff,
                bat_mwh,
                el_mw,
                tank_kg,
                demand,
                p_bat_max_ac,
                hours,
                chunk_size=chunk_size,
            )
        else:
            out = _numpy_dispatch(
                pv_table,
                wind_table,
                weather_codes,
                pv_coeff,
                wind_coeff,
                p_target,
                p_bat_max,
                eta,
                inv_eta,
                inv_sec,
                sec_eff,
                bat_mwh,
                el_mw,
                tank_kg,
                demand,
                p_bat_max_ac,
                hours,
                chunk_size=chunk_size,
            )

    unmet = np.asarray(out[0], dtype=float)
    e_bat = np.asarray(out[1], dtype=float)
    h_tank = np.asarray(out[2], dtype=float)

    crf = discount * (1.0 + discount) ** lifetime / ((1.0 + discount) ** lifetime - 1.0)
    pv_capex = pv_mw * 1000.0 * cm.pv_capex_eur_per_kw * ren_mult
    wind_capex = wind_mw * 1000.0 * cm.wind_capex_eur_per_kw * ren_mult
    bat_capex = bat_mwh * 1000.0 * battery_capex
    el_capex = el_mw * 1000.0 * electrolyser_capex
    tank_capex = tank_kg * cm.tank_capex_eur_per_kg
    total_capex = pv_capex + wind_capex + bat_capex + el_capex + tank_capex
    annual_capex = crf * total_capex
    annual_om = (
        cm.pv_om_fraction * pv_capex
        + cm.wind_om_fraction * wind_capex
        + cm.battery_om_fraction * bat_capex
        + cm.electrolyser_om_fraction * el_capex
        + cm.tank_om_fraction * tank_capex
    )
    penalty_cost = cm.penalty_eur_per_kg * unmet
    annual_cost = annual_capex + annual_om + penalty_cost
    annual_demand = demand * hours
    lcoh = annual_cost / annual_demand

    result: dict[str, np.ndarray] = {
        "lcoh": lcoh,
        "annual_cost": annual_cost,
        "annual_capex": annual_capex,
        "annual_om": annual_om,
        "penalty_cost": penalty_cost,
        "unmet_kg": unmet,
        "demand_kg": annual_demand,
        "served_fraction": 1.0 - unmet / annual_demand,
        "curtailed_mwh": np.full(n, np.nan),
        "final_battery_mwh": e_bat,
        "final_tank_kg": h_tank,
    }
    if track_balance:
        (
            tot_unmet,
            tot_e,
            tot_h,
            gen_tot,
            charge_tot,
            direct_tot,
            extra_tot,
            dis_tot,
            curtail_tot,
            h_el_tot,
            h_extra_tot,
            h_out_tot,
            demand_tot,
        ) = out
        del tot_unmet, tot_e, tot_h
        electrolyser_energy = direct_tot + extra_tot + dis_tot
        battery_losses = charge_tot * (1.0 - eta) + dis_tot * (inv_eta - 1.0)
        stored_change = e_bat
        result.update(
            {
                "generation_mwh": gen_tot,
                "charge_mwh": charge_tot,
                "discharge_mwh": dis_tot,
                "direct_power_mwh": direct_tot,
                "extra_power_mwh": extra_tot,
                "curtailed_mwh": curtail_tot,
                "electrolyser_h_kg": h_el_tot,
                "tank_in_kg": h_extra_tot,
                "tank_out_kg": h_out_tot,
                "demand_total_kg": demand_tot,
                "electrolyser_energy_mwh": electrolyser_energy,
                "battery_losses_mwh": battery_losses,
                "stored_energy_change_mwh": stored_change,
                "energy_balance_residual": (
                    gen_tot
                    + dis_tot
                    - (direct_tot + extra_tot + charge_tot + curtail_tot + dis_tot)
                ),
                "electrolysis_power_balance_residual": (
                    (direct_tot + extra_tot + dis_tot)
                    - sec_eff * (h_el_tot + h_extra_tot)
                ),
                "hydrogen_mass_balance_residual": h_el_tot + h_out_tot + unmet - demand_tot,
                "tank_balance_residual": h_tank - (h_extra_tot - h_out_tot),
                "battery_balance_residual": e_bat - (eta * charge_tot - dis_tot / eta),
                "full_system_balance_residual": (
                    gen_tot
                    - (electrolyser_energy + curtail_tot + battery_losses + stored_change)
                ),
            }
        )
    return result


def evaluate_designs(
    designs: np.ndarray,
    scenarios: ScenarioSet,
    cost_model: CostModel | None = None,
    track_balance: bool = False,
    chunk_size: int = _DEFAULT_CHUNK_SIZE,
    backend: str = "auto",
) -> dict[str, np.ndarray]:
    """Evaluate P designs across S scenarios, returning arrays of shape (P, S)."""
    design_arr = np.asarray(designs, dtype=float)
    if design_arr.ndim == 1:
        design_arr = design_arr[None, :]
    if design_arr.ndim != 2 or design_arr.shape[1] != 5:
        raise ValueError("designs must have shape (P, 5)")
    p = design_arr.shape[0]
    s = scenarios.n
    repeated = scenarios.repeat(p)
    rows = np.repeat(design_arr, s, axis=0)
    res = evaluate_rows(
        rows,
        repeated,
        cost_model=cost_model,
        track_balance=track_balance,
        chunk_size=chunk_size,
        backend=backend,
    )
    result: dict[str, np.ndarray] = {}
    for key, value in res.items():
        arr = np.asarray(value)
        if arr.shape[0] != p * s:
            raise RuntimeError(f"result {key} has unexpected shape {arr.shape}")
        result[key] = arr.reshape(p, s)
    return result
