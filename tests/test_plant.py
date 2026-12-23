import numpy as np
import pytest

from robustdesign.accelerators import NUMBA_AVAILABLE
from robustdesign.plant import (
    DESIGN_BOUNDS,
    FACTOR_NAMES,
    CostModel,
    evaluate_designs,
    evaluate_rows,
)
from robustdesign.scenarios import (
    averaged_scenario,
    central_scenario,
    regret_scenarios,
    sample_scenarios,
)
from robustdesign.optimize import (
    OptimizationTask,
    cvar_lcoh,
    mean_lcoh,
    objective_for_design,
    optimize_design,
    polish_design,
    widen_bounds_for_design,
)
from robustdesign.weather import (
    NOMINAL_WEATHER_YEAR,
    SITE_NAMES,
    load_site,
    nominal_year,
    pv_capacity_factor,
    select_typical_year,
    typical_year,
    wind_capacity_factor,
)


def test_pv_and_wind_conversion_models():
    # At GHI=1000 W/m2 and 25 C ambient: cell=56.25 C, factor=0.875, PR loss 0.86.
    cf = pv_capacity_factor(np.array([1000.0]), np.array([25.0]))
    assert np.isclose(cf[0], 0.875 * 0.86, atol=1e-12)
    assert pv_capacity_factor(np.array([0.0]), np.array([25.0]))[0] == 0.0
    speeds = np.array([0.0, 2.9, 3.0, 7.5, 12.0, 20.0, 25.0, 26.0])
    cfw = wind_capacity_factor(speeds)
    assert np.allclose(cfw, [0.0, 0.0, 0.0, (7.5**3 - 27) / (1728 - 27), 1.0, 1.0, 1.0, 0.0])


def test_weather_files_are_packaged_with_expected_shape():
    for site in SITE_NAMES:
        pv, wind = load_site(site)
        assert pv.shape == (10, 8760)
        assert wind.shape == (10, 8760)
        assert np.all(pv >= 0) and np.all(pv <= 1)
        assert np.all(wind >= 0) and np.all(wind <= 1)
        pv_nom, wind_nom = nominal_year(pv, wind)
        assert pv_nom.shape == (8760,) and wind_nom.shape == (8760,)
        assert np.isclose(pv_nom.mean(), pv[:7].mean(), atol=1e-5)
        assert np.isclose(wind_nom.mean(), wind[:7].mean(), atol=1e-5)


def test_central_and_sampled_scenarios():
    for site in SITE_NAMES:
        year = typical_year(site)
        assert 2010 <= year <= 2016
    scen = central_scenario("puglia")
    assert scen.n == 1
    assert scen.weather_year[0] == typical_year("puglia")
    assert 2010 <= scen.weather_year[0] <= 2016
    assert np.isclose(scen.factors["sec"][0], 50.0)
    averaged = averaged_scenario("puglia")
    assert averaged.weather_year[0] == NOMINAL_WEATHER_YEAR
    sampled = sample_scenarios("puglia", 140, seed=3, years=range(2010, 2017))
    assert sampled.n == 140
    assert set(sampled.factors) == set(FACTOR_NAMES)
    years, counts = np.unique(sampled.weather_year, return_counts=True)
    assert set(years) <= set(range(2010, 2017))
    assert np.all(counts == 20)
    again = sample_scenarios("puglia", 140, seed=3, years=range(2010, 2017))
    for name in FACTOR_NAMES:
        assert np.array_equal(sampled.factors[name], again.factors[name])
    reg = regret_scenarios("inner_mongolia")
    assert reg.n == 70
    years, counts = np.unique(reg.weather_year, return_counts=True)
    assert set(years) <= set(range(2010, 2017))
    assert np.all(counts == 10)


def test_hourly_dispatch_conserves_mass_and_energy():
    scen = central_scenario("puglia")
    scen.factors["pv_bias"][0] = 1.05
    scen.factors["wind_bias"][0] = 0.95
    design = np.array([[60.0, 25.0, 80.0, 16.0, 15000.0]])
    res = evaluate_rows(design, scen, track_balance=True)
    assert np.isclose(res["energy_balance_residual"][0], 0.0, atol=1e-6)
    assert np.isclose(res["electrolysis_power_balance_residual"][0], 0.0, atol=1e-6)
    assert np.isclose(res["hydrogen_mass_balance_residual"][0], 0.0, atol=1e-6)
    assert np.isclose(res["tank_balance_residual"][0], 0.0, atol=1e-6)
    assert np.isclose(res["battery_balance_residual"][0], 0.0, atol=1e-6)
    assert np.isclose(res["full_system_balance_residual"][0], 0.0, atol=1e-4)
    right_hand = (
        res["electrolyser_energy_mwh"][0]
        + res["curtailed_mwh"][0]
        + res["battery_losses_mwh"][0]
        + res["stored_energy_change_mwh"][0]
    )
    assert np.isclose(res["generation_mwh"][0], right_hand, atol=1e-4)
    assert np.isclose(res["stored_energy_change_mwh"][0], res["final_battery_mwh"][0],
                      atol=1e-9)
    assert res["battery_losses_mwh"][0] >= -1e-12
    res_numpy = evaluate_rows(design, scen, track_balance=True, backend="numpy")
    for key in ("lcoh", "unmet_kg", "full_system_balance_residual"):
        assert np.allclose(res[key], res_numpy[key], rtol=1e-10, atol=1e-8)
    assert res["tank_in_kg"][0] >= res["tank_out_kg"][0] - 1e-9
    assert res["tank_in_kg"][0] - res["tank_out_kg"][0] <= 15000.0 + 1e-6
    assert 0.0 <= res["served_fraction"][0] <= 1.0
    assert np.isclose(res["lcoh"][0] * res["demand_kg"][0], res["annual_cost"][0], rtol=1e-12)
    assert np.isclose(
        res["annual_cost"][0],
        res["annual_capex"][0] + res["annual_om"][0] + res["penalty_cost"][0],
        rtol=1e-12,
    )


def test_evaluate_designs_shapes_and_weather_year_variation():
    scen = sample_scenarios("west_texas", 6, seed=4, years=range(2010, 2017))
    designs = np.array([[80.0, 30.0, 100.0, 14.0, 10000.0],
                        [50.0, 20.0, 50.0, 12.0, 5000.0]])
    res = evaluate_designs(designs, scen)
    assert res["lcoh"].shape == (2, 6)
    assert np.all(res["lcoh"] > 0)
    assert np.all(res["served_fraction"] <= 1.0)
    # Same design under different years should not have identical LCOH.
    assert np.unique(np.round(res["lcoh"][0], 8)).size > 1


def test_cvar_definition():
    matrix = np.arange(1.0, 11.0).reshape(2, 5)
    # alpha=0.8 -> worst 20 % of five scenarios = one scenario.
    assert np.allclose(cvar_lcoh(matrix, alpha=0.8), [5.0, 10.0])
    # alpha=0.6 -> worst 40 % = two scenarios averaged.
    assert np.allclose(cvar_lcoh(matrix, alpha=0.6), [4.5, 9.5])
    assert np.allclose(mean_lcoh(matrix), [3.0, 8.0])


def test_design_task_optimizer_runs_and_respects_bounds():
    task = OptimizationTask(
        name="nominal_puglia_test",
        scenarios=central_scenario("puglia"),
        objective=mean_lcoh,
        cost_model=CostModel(),
    )
    res = optimize_design(task, pop_size=6, generations=4, seed=2)
    assert res.physical_design.shape == (5,)
    assert np.all(res.physical_design >= DESIGN_BOUNDS[:, 0] - 1e-9)
    assert np.all(res.physical_design <= DESIGN_BOUNDS[:, 1] + 1e-9)
    assert np.isfinite(res.best_cost)
    assert len(res.history) == 4
    # Best objective never worsens as the population evolves.
    assert all(res.history[i + 1] <= res.history[i] + 1e-12 for i in range(3))


def test_polish_design_respects_bounds_and_evaluation_limit():
    task = OptimizationTask(
        name="polish_test",
        scenarios=central_scenario("puglia"),
        objective=mean_lcoh,
    )
    start = np.array([70.0, 0.0, 0.0, 28.0, 4000.0])
    design, cost, nfev = polish_design(task, start, maxfev=25)
    assert np.all(design >= DESIGN_BOUNDS[:, 0] - 1e-9)
    assert np.all(design <= DESIGN_BOUNDS[:, 1] + 1e-9)
    assert nfev <= 25
    assert cost <= objective_for_design(task, start) + 1e-9


def test_widen_bounds_for_design_doubles_only_near_upper_bounds():
    bounds = DESIGN_BOUNDS.copy()
    interior = np.zeros(5)
    new_bounds, widened = widen_bounds_for_design(interior, bounds)
    assert widened == {}
    assert np.array_equal(new_bounds, bounds)
    near_edge = np.zeros(5)
    near_edge[0] = 0.99 * bounds[0, 1]
    near_edge[4] = 0.98 * bounds[4, 1]
    new_bounds, widened = widen_bounds_for_design(near_edge, bounds)
    assert set(widened) == {"pv_mw", "tank_kg"}
    assert np.isclose(new_bounds[0, 1], 2.0 * bounds[0, 1])
    assert np.isclose(new_bounds[4, 1], 2.0 * bounds[4, 1])
    assert np.isclose(new_bounds[1, 1], bounds[1, 1])


def test_typical_year_selection_is_reproducible_from_packaged_data():
    for site in SITE_NAMES:
        pv, wind = load_site(site)
        chosen, distances = select_typical_year(pv, wind)
        assert chosen == typical_year(site)
        assert chosen in range(2010, 2017)
        assert len(distances) == 7


@pytest.mark.skipif(not NUMBA_AVAILABLE, reason="optional numba extra is not installed")
def test_numba_and_numpy_fallbacks_match_on_batch():
    scen = sample_scenarios("inner_mongolia", 24, seed=17, years=range(2010, 2017))
    designs = np.array(
        [
            [70.0, 25.0, 50.0, 20.0, 12000.0],
            [20.0, 15.0, 0.0, 8.0, 1000.0],
            [120.0, 80.0, 800.0, 45.0, 90000.0],
        ]
    )
    res_np = evaluate_designs(designs, scen, backend="numpy")
    res_nb = evaluate_designs(designs, scen, backend="numba")
    for key in (
        "lcoh",
        "annual_cost",
        "unmet_kg",
        "served_fraction",
        "final_battery_mwh",
        "final_tank_kg",
    ):
        assert np.allclose(res_np[key], res_nb[key], rtol=1e-10, atol=1e-8), key
    subset = scen.take(list(range(8)))
    res_np_t = evaluate_designs(designs[:1], subset, track_balance=True, backend="numpy")
    res_nb_t = evaluate_designs(designs[:1], subset, track_balance=True, backend="numba")
    for key in res_np_t:
        assert np.allclose(res_np_t[key], res_nb_t[key], rtol=1e-9, atol=1e-7), key
