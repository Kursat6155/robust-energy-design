"""Measurement checking: reconciliation, PCA monitoring and the design link.

Writes results/reconcile.json, results/monitoring.json,
results/measurement_link.json and docs/img/fault_detection.png.
The monitoring data are SIMULATED and clearly labelled in all outputs.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from robustdesign.monitoring import (
    SENSOR_LABELS,
    SENSOR_NAMES,
    PCAMonitor,
    UnivariateChart,
    augment_with_specific_consumption,
    calibrate_joint_limits,
    calibrate_univariate_limit,
    detection_delay,
    simulate_plant,
)
from robustdesign.optimize import OptimizationTask, mean_lcoh, run_de_batch
from robustdesign.plant import ScenarioSet, evaluate_designs
from robustdesign.reconcile import (
    linear_network_demo,
    reconcile_linear,
    reconcile_nonlinear,
    serial_elimination,
)
from robustdesign.scenarios import central_scenario

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
IMAGES = ROOT / "docs" / "img"


def to_jsonable(value):
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())
    if isinstance(value, (np.floating, np.integer)):
        return to_jsonable(value.item())
    if isinstance(value, float):
        if not np.isfinite(value):
            return None
        return value
    return value


def run_reconciliation_study() -> dict:
    y, v, a = linear_network_demo()
    hand = reconcile_linear(y, v, a)
    s_inv = np.linalg.inv(a @ v @ a.T)
    expected_cov = v - v @ a.T @ s_inv @ a @ v

    # Gross error on the feed flow of a five-flow serial network.
    a5 = np.array(
        [
            [1.0, -1.0, -1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, -1.0],
        ]
    )
    true5 = np.array([10.0, 4.0, 6.0, 4.0, 6.0])
    y5 = true5 + np.array([5.0, 0.0, 0.0, 0.0, 0.0])
    res5 = reconcile_linear(y5, np.eye(5), a5)
    final5, eliminated5 = serial_elimination(y5, np.eye(5), a=a5, alpha=0.05)

    # False-alarm rate of the global chi-square test at alpha=0.05.
    rng = np.random.default_rng(101)
    n_trials = 3000
    true4 = np.array([10.0, 4.0, 6.0, 4.0])
    rejected = 0
    for _ in range(n_trials):
        y_sim = true4 + rng.normal(0.0, 1.0, size=4)
        rejected += int(reconcile_linear(y_sim, v, a, alpha=0.05).p_value < 0.05)
    far = rejected / n_trials

    # Nonlinear parallel-pipe network.
    yn = np.array([6.4, 4.1, 2.0, 4.05])
    vn = np.diag([0.04, 0.04, 0.04, 0.04])

    def h(x):
        q, q1, q2, dp = x
        return np.array([q1 + q2 - q, 4.0 * dp - q1**2, dp - q2**2])

    def jac(x):
        _, q1, q2, _ = x
        return np.array(
            [
                [-1.0, 1.0, 1.0, 0.0],
                [0.0, -2.0 * q1, 0.0, 4.0],
                [0.0, 0.0, -2.0 * q2, 1.0],
            ]
        )

    res_nl = reconcile_nonlinear(yn, vn, h, jac)
    # No-redundancy illustration.
    no_red = reconcile_linear(np.array([10.0, 200.0]), np.diag([0.01, 1.0]), np.zeros((0, 2)))

    return {
        "linear_hand_example": {
            "measured": y.tolist(),
            "reconciled": hand.reconciled.tolist(),
            "expected_hand_reconciled": [10.32, 4.04, 6.28, 4.04],
            "chi2": hand.chi2,
            "dof": hand.dof,
            "p_value": hand.p_value,
            "z_scores": hand.z_scores.tolist(),
            "covariance_diag": np.diag(hand.covariance).tolist(),
            "analytic_covariance_matches": bool(np.allclose(hand.covariance, expected_cov)),
        },
        "linear_gross_error": {
            "true": true5.tolist(),
            "measured": y5.tolist(),
            "chi2": res5.chi2,
            "dof": res5.dof,
            "p_value": res5.p_value,
            "z_scores": res5.z_scores.tolist(),
            "serial_eliminated_indices": eliminated5,
            "reconciled_after_elimination": final5.reconciled.tolist(),
            "p_value_after_elimination": final5.p_value,
            "dof_after_elimination": final5.dof,
        },
        "false_alarm_simulation": {
            "n_trials": n_trials,
            "significance_level": 0.05,
            "false_alarm_rate": far,
            "binomial_standard_error": float(np.sqrt(0.05 * 0.95 / n_trials)),
        },
        "nonlinear_example": {
            "measured": yn.tolist(),
            "reconciled": res_nl.reconciled.tolist(),
            "chi2": res_nl.chi2,
            "dof": res_nl.dof,
            "p_value": res_nl.p_value,
            "z_scores": res_nl.z_scores.tolist(),
            "constraint_residual_max_abs": float(np.max(np.abs(h(res_nl.reconciled)))),
            "covariance_diag": np.diag(res_nl.covariance).tolist(),
        },
        "no_redundancy_example": {
            "measured": [10.0, 200.0],
            "dof": no_red.dof,
            "p_value": no_red.p_value,
            "z_scores": no_red.z_scores.tolist(),
            "note": (
                "Two meters and no balance constraint give zero redundancy; a bias "
                "cannot be detected."
            ),
        },
    }


def run_monitoring_study() -> tuple[dict, dict]:
    train = simulate_plant(2000, seed=10)
    train_aug = augment_with_specific_consumption(train)
    n_validation_runs = 12
    validation_size = 10000
    test_size = 10000
    chart = UnivariateChart(k_sigma=3.0).fit(train)
    chart_ratio = UnivariateChart(k_sigma=3.0).fit(train_aug)

    target_fars = []
    pca_fars = []
    uni_fars = []
    ratio_fars = []
    ratio_ks = []
    ratio_cal_fars = []
    achieved_cal_fars = []
    far_differences = []
    ratio_minus_uni = []
    representative_cal_info = None
    representative_monitor = None
    representative_ratio_cal = None
    for rep in range(n_validation_runs):
        validation = simulate_plant(validation_size, seed=1100 + rep)
        validation_aug = augment_with_specific_consumption(validation)
        fault_free_test = simulate_plant(test_size, seed=2100 + rep)
        fault_free_test_aug = augment_with_specific_consumption(fault_free_test)
        monitor = PCAMonitor(n_components=2).fit(train)
        target_far = float(chart.alarm(validation).mean())
        cal_info = calibrate_joint_limits(monitor, validation, target_far)
        ratio_cal = calibrate_univariate_limit(chart_ratio, validation_aug, target_far)
        pca_far = float(monitor.alarm(fault_free_test).mean())
        uni_far = float(chart.alarm(fault_free_test).mean())
        ratio_far = float(chart_ratio.alarm(fault_free_test_aug).mean())
        target_fars.append(target_far)
        achieved_cal_fars.append(float(cal_info["far_cal"]))
        pca_fars.append(pca_far)
        uni_fars.append(uni_far)
        ratio_fars.append(ratio_far)
        ratio_ks.append(float(ratio_cal["k_sigma"]))
        ratio_cal_fars.append(float(ratio_cal["far_cal"]))
        far_differences.append(pca_far - uni_far)
        ratio_minus_uni.append(ratio_far - uni_far)
        if rep == 0:
            representative_cal_info = cal_info
            representative_monitor = monitor
            representative_ratio_cal = ratio_cal
    assert representative_cal_info is not None and representative_monitor is not None
    assert representative_ratio_cal is not None
    monitor = representative_monitor
    cal_info = representative_cal_info
    chart_ratio_rep = UnivariateChart(
        k_sigma=float(representative_ratio_cal["k_sigma"])
    ).fit(train_aug)

    def mean_se(values):
        arr = np.asarray(values, dtype=float)
        return {
            "mean": float(arr.mean()),
            "standard_error": float(arr.std(ddof=1) / np.sqrt(len(arr))),
            "min": float(arr.min()),
            "max": float(arr.max()),
            "n_runs": int(len(arr)),
        }

    fault_specs = {
        "sensor_bias": {"fault": "bias", "bias_size": 12.0},
        "sensor_drift": {"fault": "drift", "drift_rate": 0.06},
        "efficiency_loss": {"fault": "efficiency", "loss_rate": 0.002},
    }
    n_replicates = 50
    onset = 100
    run_length = 300
    window = 100

    def summarize(values):
        detected = [v for v in values if v is not None]
        censored = np.asarray(
            [v if v is not None else (run_length - onset) for v in values],
            dtype=float,
        )
        detected_indicator = np.asarray(
            [v is not None and v <= window for v in values],
            dtype=float,
        )
        return {
            "n_replicates": n_replicates,
            "onset_sample": onset,
            "run_length": run_length,
            "window_samples": window,
            "detection_rate_within_window": float(np.mean(detected_indicator)),
            "detection_rate_standard_error": float(
                detected_indicator.std(ddof=1) / np.sqrt(n_replicates)
            ),
            "median_delay_detected_samples": (
                float(np.median(detected)) if detected else None
            ),
            "mean_delay_censored_at_end_samples": float(np.mean(censored)),
            "mean_delay_censored_standard_error": float(
                np.std(censored, ddof=1) / np.sqrt(n_replicates)
            ),
        }

    def alarm_delays(data):
        aug = augment_with_specific_consumption(data)
        return (
            detection_delay(monitor.alarm(data), onset),
            detection_delay(chart.alarm(data), onset),
            detection_delay(chart_ratio_rep.alarm(aug), onset),
        )

    # Chance level on fault-free runs with the same seeds, onset, window and censoring.
    chance_pca = []
    chance_uni = []
    chance_ratio = []
    for rep in range(n_replicates):
        fault_free = simulate_plant(run_length, seed=1000 + rep, fault="none")
        d_pca, d_uni, d_ratio = alarm_delays(fault_free)
        chance_pca.append(d_pca)
        chance_uni.append(d_uni)
        chance_ratio.append(d_ratio)
    chance_summary = {
        "pca": summarize(chance_pca),
        "univariate_3sigma": summarize(chance_uni),
        "univariate_3sigma_with_sec": summarize(chance_ratio),
    }
    chance_arrays = {
        "pca": chance_pca,
        "univariate_3sigma": chance_uni,
        "univariate_3sigma_with_sec": chance_ratio,
    }

    def paired_chance(faulty_values, chance_values):
        f_ind = np.asarray(
            [v is not None and v <= window for v in faulty_values], dtype=float
        )
        c_ind = np.asarray(
            [v is not None and v <= window for v in chance_values], dtype=float
        )
        f_cens = np.asarray(
            [v if v is not None else (run_length - onset) for v in faulty_values],
            dtype=float,
        )
        c_cens = np.asarray(
            [v if v is not None else (run_length - onset) for v in chance_values],
            dtype=float,
        )
        ind_diff = f_ind - c_ind
        cens_diff = f_cens - c_cens
        return {
            "detection_rate_difference": float(np.mean(ind_diff)),
            "detection_rate_difference_se": float(
                np.std(ind_diff, ddof=1) / np.sqrt(n_replicates)
            ),
            "censored_delay_difference": float(np.mean(cens_diff)),
            "censored_delay_difference_se": float(
                np.std(cens_diff, ddof=1) / np.sqrt(n_replicates)
            ),
        }

    delays = {}
    for fault_name, spec in fault_specs.items():
        pca_delays = []
        uni_delays = []
        ratio_delays = []
        for rep in range(n_replicates):
            faulty = simulate_plant(
                run_length,
                seed=1000 + rep,
                onset=onset,
                **spec,
            )
            d_pca, d_uni, d_ratio = alarm_delays(faulty)
            pca_delays.append(d_pca)
            uni_delays.append(d_uni)
            ratio_delays.append(d_ratio)
        delays[fault_name] = {
            "parameters": spec,
            "pca": {
                **summarize(pca_delays),
                "paired_vs_chance": paired_chance(
                    pca_delays, chance_arrays["pca"]
                ),
            },
            "univariate_3sigma": {
                **summarize(uni_delays),
                "paired_vs_chance": paired_chance(
                    uni_delays, chance_arrays["univariate_3sigma"]
                ),
            },
            "univariate_3sigma_with_sec": {
                **summarize(ratio_delays),
                "paired_vs_chance": paired_chance(
                    ratio_delays, chance_arrays["univariate_3sigma_with_sec"]
                ),
            },
            "chance_level": chance_summary,
        }

    # Representative run for the figure (sensor bias).
    example_run = simulate_plant(300, seed=1000, fault="bias", onset=100, bias_size=12.0)
    t2_ex, q_ex = monitor.score(example_run)
    first_alarm = detection_delay(monitor.alarm(example_run), 100)
    first_index = 100 + (first_alarm if first_alarm is not None else 0)
    contrib_ex = monitor.contributions(example_run[first_index:first_index + 1])
    uni_z_ex = chart.max_abs_z(example_run)
    ratio_z_ex = chart_ratio_rep.max_abs_z(
        augment_with_specific_consumption(example_run)
    )

    target_mean = float(np.mean(target_fars))
    data = {
        "simulated_data_notice": (
            "All monitoring data are SIMULATED synthetic plant data, not real measurements."
        ),
        "pca": {
            "n_components": monitor.n_components,
            "eigenvalues": monitor.eigenvalues_.tolist(),
            "explained_variance_ratio": (
                monitor.eigenvalues_ / (monitor.eigenvalues_.sum())
            ).tolist(),
            "representative_t2_limit": cal_info["t2_limit"],
            "representative_q_limit": cal_info["q_limit"],
            "calibration_far_target_mean": target_mean,
            "calibration_far_achieved_mean": float(np.mean(achieved_cal_fars)),
            "test_fault_free_far_mean": float(np.mean(pca_fars)),
            "test_fault_free_far_standard_error": float(
                np.std(pca_fars, ddof=1) / np.sqrt(n_validation_runs)
            ),
        },
        "univariate_3sigma": {
            "k_sigma": chart.k_sigma,
            "variables": 6,
            "validation_far_mean": target_mean,
            "test_fault_free_far_mean": float(np.mean(uni_fars)),
            "test_fault_free_far_standard_error": float(
                np.std(uni_fars, ddof=1) / np.sqrt(n_validation_runs)
            ),
        },
        "univariate_3sigma_with_sec": {
            "variables": 7,
            "ratio_definition": "1000 * power_mw / h2_flow_kg_h (kWh/kg)",
            "k_sigma_representative": float(representative_ratio_cal["k_sigma"]),
            "k_sigma_calibrated_by_run": [float(v) for v in ratio_ks],
            "k_sigma_mean": float(np.mean(ratio_ks)),
            "calibration_far_achieved_mean": float(np.mean(ratio_cal_fars)),
            "test_fault_free_far_mean": float(np.mean(ratio_fars)),
            "test_fault_free_far_standard_error": float(
                np.std(ratio_fars, ddof=1) / np.sqrt(n_validation_runs)
            ),
        },
        "repeated_false_alarm_runs": {
            "n_runs": n_validation_runs,
            "validation_samples_per_run": validation_size,
            "test_samples_per_run": test_size,
            "target_far_on_validation": mean_se(target_fars),
            "calibrated_pca_validation_far": mean_se(achieved_cal_fars),
            "pca_fault_free_test_far": mean_se(pca_fars),
            "univariate_fault_free_test_far": mean_se(uni_fars),
            "univariate_with_sec_fault_free_test_far": mean_se(ratio_fars),
            "pca_minus_univariate_test_far": mean_se(far_differences),
            "univariate_with_sec_minus_univariate_test_far": mean_se(ratio_minus_uni),
            "note": (
                "For each run the PCA union T2/Q limit and the 7-variable 3-sigma "
                "threshold were calibrated on that run's fault-free validation sample "
                "to match the measured univariate 3-sigma false-alarm rate on the same "
                "validation sample; all three were then evaluated on a separate "
                "fault-free test sample with standard errors across runs."
            ),
        },
        "fault_free_definition": {
            "train_samples": 2000,
            "validation_samples_per_run": validation_size,
            "test_samples_per_run": test_size,
            "repeats": n_validation_runs,
            "note": (
                "Limits were calibrated on fault-free validation data separate from the "
                "fault-free test runs and the faulty runs."
            ),
        },
        "chance_detection_fault_free": {
            "note": (
                "Measured on 50 fault-free runs with the same seeds, onset sample, "
                "100-sample window and censoring at 200 samples as the faulty runs."
            ),
            **chance_summary,
        },
        "faults": delays,
        "equal_false_alarm": {
            "pca_test_far_mean": float(np.mean(pca_fars)),
            "univariate_test_far_mean": float(np.mean(uni_fars)),
            "univariate_with_sec_test_far_mean": float(np.mean(ratio_fars)),
            "absolute_difference_of_means": float(
                abs(np.mean(pca_fars) - np.mean(uni_fars))
            ),
            "difference_standard_error": float(
                np.std(far_differences, ddof=1) / np.sqrt(n_validation_runs)
            ),
            "univariate_with_sec_minus_univariate_se": float(
                np.std(ratio_minus_uni, ddof=1) / np.sqrt(n_validation_runs)
            ),
        },
    }
    figure_data = {
        "example_run": example_run,
        "t2": t2_ex,
        "q": q_ex,
        "uni_z": uni_z_ex,
        "ratio_z": ratio_z_ex,
        "first_alarm": first_alarm,
        "contrib_q": contrib_ex["q"][0],
        "contrib_t2": contrib_ex["t2"][0],
        "monitor": monitor,
        "chart": chart,
        "chart_ratio": chart_ratio_rep,
        "delays": delays,
        "chance": chance_summary,
    }
    return data, figure_data


def run_measurement_link() -> dict:
    # Illustration at the central Puglia nominal scenario.
    sec_true = 50.0
    power_true = 10.0  # MW, consistent with 200 kg/h * 50 kWh/kg
    h2_true = 200.0  # kg/h
    water_ratio = 8.94  # kg water per kg hydrogen (stoichiometric)
    water_true = water_ratio * h2_true

    bias_fraction = 0.08
    # Hydrogen flow meter reads 8 % high; power and water meters are accurate.
    h2_meas = h2_true * (1.0 + bias_fraction)
    power_meas = power_true
    water_meas = water_true
    sigma_h2 = 2.0  # kg/h
    sigma_water = 3.0  # kg/h
    y_h = np.array([h2_meas, water_meas])
    v_h = np.diag([sigma_h2**2, sigma_water**2])
    a_h = np.array([[-water_ratio, 1.0]])
    res_h = reconcile_linear(y_h, v_h, a_h)
    h2_reconciled = float(res_h.reconciled[0])
    water_reconciled = float(res_h.reconciled[1])
    sec_apparent_h = power_meas / h2_meas * 1000.0
    sec_reconciled_h = power_meas / h2_reconciled * 1000.0
    serial_h, eliminated_h = serial_elimination(y_h, v_h, a=a_h, alpha=0.05)

    # Power meter reads 8 % low; hydrogen and water meters are accurate.
    power_meas_p = power_true * (1.0 - bias_fraction)
    sec_apparent_p = power_meas_p / h2_true * 1000.0
    y_p = np.array([h2_true, water_true])
    res_p = reconcile_linear(y_p, v_h, a_h)
    p_power_has_constraint = False
    sec_reconciled_p = power_meas_p / float(res_p.reconciled[0]) * 1000.0

    sec_cases = {
        "true": sec_true,
        "hydrogen_meter_bias": sec_apparent_h,
        "power_meter_bias": sec_apparent_p,
        "hydrogen_meter_reconciled": sec_reconciled_h,
        "power_meter_reconciled": sec_reconciled_p,
    }

    base_scenario = central_scenario("puglia")

    def scenario_with_sec(value: float) -> ScenarioSet:
        factors = {k: v.copy() for k, v in base_scenario.factors.items()}
        factors["sec"] = np.array([value])
        return ScenarioSet(factors=factors, weather_year=base_scenario.weather_year.copy(),
                           site=base_scenario.site)

    task_keys = [
        ("true", sec_true),
        ("hydrogen_meter_bias", sec_apparent_h),
        ("power_meter_bias", sec_apparent_p),
        ("hydrogen_meter_reconciled", sec_reconciled_h),
    ]
    tasks = [
        OptimizationTask(name=name, scenarios=scenario_with_sec(value), objective=mean_lcoh)
        for name, value in task_keys
    ]
    best_costs = [np.inf] * len(tasks)
    best_designs: list[np.ndarray | None] = [None] * len(tasks)
    seeds = [77, 131, 197]
    for seed in seeds:
        t0 = time.time()
        results = run_de_batch(tasks, pop_size=20, generations=40, seed=seed)
        for i, res in enumerate(results):
            if res.best_cost < best_costs[i]:
                best_costs[i] = res.best_cost
                best_designs[i] = res.physical_design
        print(f"  measurement-link optimisation seed {seed} done in {time.time() - t0:.1f} s")

    true_design = best_designs[0]
    true_res = evaluate_designs(true_design, scenario_with_sec(sec_true))
    true_lcoh = float(true_res["lcoh"][0, 0])
    true_served = float(true_res["served_fraction"][0, 0])
    case_results = {}
    for i, (name, assumed_sec) in enumerate(task_keys):
        design = best_designs[i]
        true_eval = evaluate_designs(design, scenario_with_sec(sec_true))
        assumed_eval = evaluate_designs(design, scenario_with_sec(assumed_sec))
        case_results[name] = {
            "assumed_sec_kwh_per_kg": float(assumed_sec),
            "design": {
                key: float(value)
                for key, value in zip(
                    ["pv_mw", "wind_mw", "battery_mwh", "electrolyser_mw", "tank_kg"],
                    design,
                )
            },
            "predicted_lcoh_eur_per_kg": float(assumed_eval["lcoh"][0, 0]),
            "true_lcoh_eur_per_kg": float(true_eval["lcoh"][0, 0]),
            "predicted_served_fraction": float(assumed_eval["served_fraction"][0, 0]),
            "true_served_fraction": float(true_eval["served_fraction"][0, 0]),
            "true_cost_error_eur_per_kg": float(true_eval["lcoh"][0, 0] - true_lcoh),
            "true_cost_error_fraction": float(true_eval["lcoh"][0, 0] / true_lcoh - 1.0),
            "capacity_error_pv_fraction": float(design[0] / true_design[0] - 1.0),
            "capacity_error_electrolyser_fraction": float(design[3] / true_design[3] - 1.0),
        }

    return {
        "site": "puglia",
        "scenario": "central values, real typical weather year 2011 (Puglia)",
        "costs_illustrative": True,
        "stoichiometric_water_ratio_kg_per_kg": water_ratio,
        "measurement_cases": {
            "hydrogen_meter_bias": {
                "bias_fraction": bias_fraction,
                "measured_h2_kg_h": h2_meas,
                "measured_water_kg_h": water_meas,
                "measured_power_mw": power_meas,
                "apparent_sec_kwh_per_kg": sec_apparent_h,
                "reconciled_h2_kg_h": h2_reconciled,
                "reconciled_water_kg_h": water_reconciled,
                "reconciled_sec_kwh_per_kg": sec_reconciled_h,
                "chi2": res_h.chi2,
                "dof": res_h.dof,
                "p_value": res_h.p_value,
                "z_scores": res_h.z_scores.tolist(),
                "variance_weights": [sigma_h2**2, sigma_water**2],
                "serial_eliminated_indices": eliminated_h,
                "note": (
                    "One balance gives one degree of redundancy: the inconsistency is detected, "
                    "but the z-test cannot distinguish the H2 and water meters because their "
                    "standardised residuals have equal magnitude. WLS still recovers the H2 "
                    "estimate through the variance weighting."
                ),
            },
            "power_meter_bias": {
                "bias_fraction": -bias_fraction,
                "measured_h2_kg_h": h2_true,
                "measured_water_kg_h": water_true,
                "measured_power_mw": power_meas_p,
                "apparent_sec_kwh_per_kg": sec_apparent_p,
                "reconciled_h2_kg_h": float(res_p.reconciled[0]),
                "chi2": res_p.chi2,
                "p_value": res_p.p_value,
                "power_meter_has_balance_constraint": p_power_has_constraint,
                "reconciled_sec_kwh_per_kg": sec_reconciled_p,
                "note": (
                    "The water/H2 balance does not involve the power meter. With no redundant "
                    "power measurement or energy balance, reconciliation cannot detect or correct "
                    "the power-meter bias."
                ),
            },
        },
        "sec_cases": sec_cases,
        "optimisation": {
            "site": "puglia",
            "seeds": seeds,
            "pop_size": 20,
            "generations": 40,
            "baseline_true_design": {
                "design": case_results["true"]["design"],
                "true_lcoh_eur_per_kg": true_lcoh,
                "true_served_fraction": true_served,
            },
            "cases": case_results,
        },
    }


def make_fault_figure(figure_data: dict, monitoring: dict) -> None:
    monitor = figure_data["monitor"]
    t2 = figure_data["t2"]
    q = figure_data["q"]
    uni_z = figure_data["uni_z"]
    ratio_z = figure_data["ratio_z"]
    first_alarm = figure_data["first_alarm"]
    onset = 100
    time_axis = np.arange(len(t2))

    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.5), dpi=130)
    ax = axes[0, 0]
    ax.plot(time_axis, t2 / monitor.t2_limit, color="#0072B2", lw=1.2, label="T2 / limit")
    ax.plot(time_axis, q / monitor.q_limit, color="#D55E00", lw=1.2, label="Q / limit")
    ax.axhline(1.0, color="#333333", lw=0.8, ls="--")
    ax.axvline(onset, color="#666666", lw=0.9, ls=":")
    if first_alarm is not None and first_alarm > 0:
        alarm_x = onset + first_alarm
        ax.axvline(alarm_x, color="#009E73", lw=0.9, ls="-.")
        ax.text(onset - 2, 0.04, "onset", transform=ax.get_xaxis_transform(),
                ha="right", va="bottom", fontsize=7.0, color="#555555")
        ax.text(alarm_x + 2, 0.04, "first alarm", transform=ax.get_xaxis_transform(),
                ha="left", va="bottom", fontsize=7.0, color="#007A59")
    else:
        ax.text(onset + 2, 0.04, "onset = first alarm", transform=ax.get_xaxis_transform(),
                ha="left", va="bottom", fontsize=7.0, color="#007A59")
    ax.set_yscale("log")
    ax.set_xlabel("Sample", fontsize=8.2)
    ax.set_ylabel("Statistic / alarm limit", fontsize=8.2)
    ax.tick_params(labelsize=7.2)
    ax.set_title("(a) PCA T2 and SPE (Q), sensor bias run", loc="left", fontsize=8.8)
    ax.legend(frameon=False, fontsize=7.0, loc="lower right", ncol=1)
    ax.grid(True, alpha=0.22, lw=0.5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    ax = axes[0, 1]
    ax.plot(time_axis, uni_z, color="#CC79A7", lw=1.2, label="6 sensors")
    ax.plot(time_axis, ratio_z, color="#009E73", lw=1.1, ls="--",
            label="6 sensors + specific consumption")
    ax.axhline(3.0, color="#333333", lw=0.8, ls="--")
    ax.axvline(onset, color="#666666", lw=0.9, ls=":")
    ax.text(4, 5.2, "3-sigma / calibrated limit", fontsize=7.0, color="#444444")
    ax.text(onset - 4, 9.0, "onset", ha="right", va="center",
            fontsize=7.0, color="#555555")
    ax.set_xlabel("Sample", fontsize=8.2)
    ax.set_ylabel("Max |standardised variable|", fontsize=8.2)
    ax.tick_params(labelsize=7.2)
    ax.set_title("(b) Univariate charts, same run", loc="left", fontsize=8.8)
    ax.set_ylim(0, max(4.2, float(max(uni_z.max(), ratio_z.max())) * 1.1))
    ax.legend(frameon=False, fontsize=6.7, loc="upper left")
    ax.grid(True, alpha=0.22, lw=0.5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    ax = axes[1, 0]
    contrib = figure_data["contrib_q"]
    order = np.argsort(contrib)
    labels = [SENSOR_LABELS[SENSOR_NAMES[i]] for i in order]
    y_pos = np.arange(len(order))
    ax.barh(y_pos, contrib[order], color="#009E73", height=0.62)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=7.2)
    ax.tick_params(axis="x", labelsize=7.2)
    ax.set_xlabel("Q contribution (standardised squared residual)", fontsize=8.2)
    ax.set_title("(c) Q contribution at first alarm", loc="left", fontsize=8.8)
    xmax = max(float(contrib.max()), 1e-9)
    ax.set_xlim(0, xmax * 1.28)
    for y_pos_i, value in zip(y_pos, contrib[order]):
        ax.text(value + xmax * 0.02, y_pos_i, f"{value:.2f}", va="center", fontsize=6.9)
    ax.grid(True, axis="x", alpha=0.22, lw=0.5)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    ax = axes[1, 1]
    fault_names = ["sensor_bias", "sensor_drift", "efficiency_loss"]
    fault_labels = ["Sensor bias", "Sensor drift", "Efficiency loss"]
    x = np.arange(len(fault_names))
    width = 0.25
    methods = [
        ("pca", "PCA (T2+Q)", "#0072B2"),
        ("univariate_3sigma", "3-sigma, 6 sensors", "#CC79A7"),
        ("univariate_3sigma_with_sec", "3-sigma + SEC", "#009E73"),
    ]
    chance = figure_data["chance"]
    all_heights = []
    for offset, (key, label, colour) in zip((-width, 0.0, width), methods):
        values = np.array([
            monitoring["faults"][name][key]["mean_delay_censored_at_end_samples"]
            for name in fault_names
        ])
        chance_values = np.array([
            chance[key]["mean_delay_censored_at_end_samples"]
            for _ in fault_names
        ])
        all_heights.extend(values.tolist())
        all_heights.extend(chance_values.tolist())
        ax.bar(x + offset, values, width, color=colour, label=label)
        ax.scatter(
            x + offset,
            chance_values,
            marker="D",
            s=20,
            color="#222222",
            edgecolor="white",
            linewidth=0.4,
            zorder=4,
            label="Fault-free chance" if (key, offset) == ("pca", -width) else None,
        )
        for x_i, height in zip(x + offset, values):
            ax.text(
                x_i,
                height + 2.0,
                f"{height:.0f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(fault_labels, fontsize=7.3)
    ax.tick_params(axis="y", labelsize=7.2)
    ax.set_ylabel("Mean censored delay (samples)", fontsize=8.2)
    ax.set_title("(d) Detection delay at equal false-alarm rate", loc="left", fontsize=8.8)
    ymax = max(all_heights) if all_heights else 1.0
    ax.set_ylim(0, ymax * 1.22)
    ax.legend(
        frameon=False,
        fontsize=6.5,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=2,
    )
    ax.grid(True, axis="y", alpha=0.22, lw=0.5)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(IMAGES / "fault_detection.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    IMAGES.mkdir(parents=True, exist_ok=True)
    print("Running reconciliation study...")
    reconcile_study = run_reconciliation_study()
    (RESULTS / "reconcile.json").write_text(
        json.dumps(to_jsonable(reconcile_study), indent=2) + "\n", encoding="utf-8"
    )
    print("  false alarm rate:", reconcile_study["false_alarm_simulation"]["false_alarm_rate"])

    print("Running monitoring study...")
    monitoring, figure_data = run_monitoring_study()
    (RESULTS / "monitoring.json").write_text(
        json.dumps(to_jsonable(monitoring), indent=2) + "\n", encoding="utf-8"
    )
    print(
        "  PCA test FAR:",
        monitoring["pca"]["test_fault_free_far_mean"],
        "+/-",
        monitoring["pca"]["test_fault_free_far_standard_error"],
        "univariate FAR:",
        monitoring["univariate_3sigma"]["test_fault_free_far_mean"],
        "+/-",
        monitoring["univariate_3sigma"]["test_fault_free_far_standard_error"],
        "with SEC FAR:",
        monitoring["univariate_3sigma_with_sec"]["test_fault_free_far_mean"],
        "+/-",
        monitoring["univariate_3sigma_with_sec"]["test_fault_free_far_standard_error"],
    )
    for name, info in monitoring["faults"].items():
        pca_delay = info["pca"]["mean_delay_censored_at_end_samples"]
        uni_delay = info["univariate_3sigma"]["mean_delay_censored_at_end_samples"]
        ratio_delay = info["univariate_3sigma_with_sec"][
            "mean_delay_censored_at_end_samples"
        ]
        print(
            f"  {name}: PCA censored delay {pca_delay:.1f}, univariate "
            f"{uni_delay:.1f}, with SEC {ratio_delay:.1f}"
        )
    make_fault_figure(figure_data, monitoring)
    print("  wrote docs/img/fault_detection.png")

    print("Running measurement-to-design link study...")
    link = run_measurement_link()
    (RESULTS / "measurement_link.json").write_text(
        json.dumps(to_jsonable(link), indent=2) + "\n", encoding="utf-8"
    )
    for name, case in link["optimisation"]["cases"].items():
        print(f"  {name}: true LCOH {case['true_lcoh_eur_per_kg']:.3f}, "
              f"error {case['true_cost_error_fraction'] * 100:.2f} %")


if __name__ == "__main__":
    main()
