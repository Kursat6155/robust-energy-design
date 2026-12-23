"""Robust design case study: off-grid hydrogen plant at three sites.

All costs are ILLUSTRATIVE assumptions. The nominal design uses a real typical
calendar year selected from 2010-2016; an averaged-year optimum is reported
separately to show how much of the apparent robust benefit comes from using a
smoothed synthetic year.

The run uses the Numba dispatch kernel when the optional ``fast`` extra is
installed and otherwise the pure NumPy fallback gives identical values.
Intermediate results are saved per site and criterion under
``results/checkpoints/`` so a run can resume. At most two worker processes are
used for independent sites.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import qmc

from robustdesign.optimize import (
    OptimizationTask,
    cvar_lcoh,
    mean_lcoh,
    polish_design,
    run_de_batch,
    widen_bounds_for_design,
)
from robustdesign.plant import (
    DESIGN_BOUNDS,
    DESIGN_NAMES,
    CostModel,
    ScenarioSet,
    dispatch_backend,
    evaluate_designs,
    evaluate_rows,
)
from robustdesign.scenarios import (
    UNCERTAINTIES,
    averaged_scenario,
    central_scenario,
    sample_scenarios,
    uncertainty_table,
)
from robustdesign.sensitivity import sobol_indices_from_outputs
from robustdesign.weather import (
    OPTIMISATION_YEARS,
    SITE_LABELS,
    SITE_NAMES,
    TEST_YEARS,
    load_metadata,
    typical_year,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
IMAGES = ROOT / "docs" / "img"
CHECKPOINTS = RESULTS / "checkpoints"

N_OPT = 1050
N_VAL = 1050
N_TEST = 10000
N_REGRET = 70
OPT_SEED = 101
VAL_SEED = 303
TEST_SEED = 2129
REGRET_SEED = 404
MAIN_SEEDS = [11, 29, 47]
REF_SEEDS = [11, 29, 47]
PENALTY_SEEDS = [11, 29, 47]
PENALTY_VALUES = [4.0, 8.0, 20.0, 32.0]
BUDGET_CANDIDATES = [(20, 60), (24, 75)]
BUDGET_LADDER = [(20, 60), (24, 75), (32, 100)]
PILOT_SEEDS = [11, 29]
CONVERGENCE_TOL = 0.005
SEED_SPREAD_TOL = 0.003
NM_MAXFEV = 120
WIDEN_THRESHOLD = 0.98

METHODS = ["nominal", "averaged_year", "expected", "cvar90", "minmax_regret"]
ALL_METHODS = METHODS + ["rule_tuned"]
EVAL_METHODS = ALL_METHODS + ["worst_single_year"]
METHOD_LABELS = {
    "nominal": "Nominal (typical year)",
    "averaged_year": "Averaged-year optimum",
    "expected": "Expected-cost optimum",
    "cvar90": "CVaR-90 optimum",
    "minmax_regret": "Min-max regret",
    "rule_tuned": "Nominal x tuned factor",
    "worst_single_year": "Worst single year",
}
COLOURS = {
    "nominal": "#444444",
    "averaged_year": "#CC79A7",
    "worst_single_year": "#E69F00",
    "expected": "#0072B2",
    "cvar90": "#D55E00",
    "minmax_regret": "#009E73",
    "rule_tuned": "#E69F00",
}
SITE_COLOURS = {
    "puglia": "#0072B2",
    "inner_mongolia": "#D55E00",
    "west_texas": "#009E73",
}
SITE_SHORT = {
    "puglia": "Puglia",
    "inner_mongolia": "Inner Mongolia",
    "west_texas": "West Texas",
}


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
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def design_dict(design) -> dict[str, float]:
    return {name: float(value) for name, value in zip(DESIGN_NAMES, design)}


def design_array(design_dict_value: dict[str, float]) -> np.ndarray:
    return np.array([design_dict_value[name] for name in DESIGN_NAMES], dtype=float)


def config_hash(config: dict) -> str:
    payload = json.dumps(to_jsonable(config), sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def load_checkpoint(name: str, config: dict):
    if os.environ.get("ROBUSTDESIGN_FRESH", "0") == "1":
        return None
    path = CHECKPOINTS / f"{name}.json"
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if payload.get("config_hash") != config_hash(config):
        return None
    return payload.get("result")


def save_checkpoint(name: str, config: dict, result) -> None:
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    path = CHECKPOINTS / f"{name}.json"
    path.write_text(
        json.dumps(
            {"config_hash": config_hash(config), "result": to_jsonable(result)},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def json_save(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(to_jsonable(payload), indent=2) + "\n", encoding="utf-8")


def cvar_scalar(values: np.ndarray, alpha: float = 0.9) -> float:
    return float(cvar_lcoh(np.asarray(values)[None, :], alpha=alpha)[0])


def boot_cvar_samples(values: np.ndarray, idx: np.ndarray, alpha: float = 0.9) -> np.ndarray:
    sampled = values[idx]
    k = max(1, int(np.ceil((1.0 - alpha) * sampled.shape[1])))
    ordered = np.sort(sampled, axis=1)
    return np.mean(ordered[:, -k:], axis=1)


def distribution_summary(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)),
        "p10": float(np.quantile(values, 0.10)),
        "p50": float(np.quantile(values, 0.50)),
        "p90": float(np.quantile(values, 0.90)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "cvar90": cvar_scalar(values, 0.9),
    }


def paired_statistics(
    base: np.ndarray,
    comp: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = 500,
) -> dict[str, object]:
    n = len(base)
    diff = comp - base
    mean_diff = float(np.mean(diff))
    se = float(np.std(diff, ddof=1) / np.sqrt(n))
    cvar_base = cvar_scalar(base)
    cvar_comp = cvar_scalar(comp)
    idx = rng.integers(0, n, size=(n_boot, n))
    base_boot = boot_cvar_samples(base, idx)
    comp_boot = boot_cvar_samples(comp, idx)
    cvar_diff_boot = comp_boot - base_boot
    cvar_diff = cvar_comp - cvar_base
    cvar_se = float(np.std(cvar_diff_boot, ddof=1))
    mean_distinguishable = (
        abs(mean_diff) > 1e-12 if se <= 1e-15 else abs(mean_diff) >= 2.0 * se
    )
    cvar_distinguishable = (
        abs(cvar_diff) > 1e-12 if cvar_se <= 1e-15 else abs(cvar_diff) >= 2.0 * cvar_se
    )
    return {
        "mean_diff_eur_per_kg": mean_diff,
        "mean_diff_se": se,
        "mean_diff_ci95": [mean_diff - 1.96 * se, mean_diff + 1.96 * se],
        "mean_diff_distinguishable": bool(mean_distinguishable),
        "cvar90_base": cvar_base,
        "cvar90_comp": cvar_comp,
        "cvar90_diff_eur_per_kg": cvar_diff,
        "cvar90_diff_se": cvar_se,
        "cvar90_diff_ci95": [
            float(np.quantile(cvar_diff_boot, 0.025)),
            float(np.quantile(cvar_diff_boot, 0.975)),
        ],
        "cvar90_diff_distinguishable": bool(cvar_distinguishable),
        "n_bootstrap": n_boot,
    }


def paired_cvar_diff(
    base: np.ndarray, comp: np.ndarray, rng: np.random.Generator, n_boot: int = 500
) -> dict[str, float]:
    n = len(base)
    diff = float(cvar_scalar(comp) - cvar_scalar(base))
    idx = rng.integers(0, n, size=(n_boot, n))
    cvar_diff_boot = boot_cvar_samples(comp, idx) - boot_cvar_samples(base, idx)
    se = float(np.std(cvar_diff_boot, ddof=1))
    return {
        "diff_eur_per_kg": diff,
        "se": se,
        "ci95_low": float(np.quantile(cvar_diff_boot, 0.025)),
        "ci95_high": float(np.quantile(cvar_diff_boot, 0.975)),
    }


def site_scenarios(site: str):
    opt = sample_scenarios(
        site, N_OPT, seed=OPT_SEED, years=OPTIMISATION_YEARS, sampler="lhs"
    )
    val = sample_scenarios(
        site, N_VAL, seed=VAL_SEED, years=OPTIMISATION_YEARS, sampler="lhs"
    )
    test = sample_scenarios(
        site, N_TEST, seed=TEST_SEED, years=TEST_YEARS, sampler="lhs"
    )
    regret = sample_scenarios(
        site, N_REGRET, seed=REGRET_SEED, years=OPTIMISATION_YEARS, sampler="lhs"
    )
    return opt, val, test, regret


def make_scenarios(sites):
    opt = {}
    val = {}
    test = {}
    regret = {}
    for site in sites:
        opt[site], val[site], test[site], regret[site] = site_scenarios(site)
    return opt, val, test, regret


def base_config() -> dict:
    return {
        "N_OPT": N_OPT,
        "N_VAL": N_VAL,
        "N_TEST": N_TEST,
        "N_REGRET": N_REGRET,
        "OPT_SEED": OPT_SEED,
        "VAL_SEED": VAL_SEED,
        "TEST_SEED": TEST_SEED,
        "REGRET_SEED": REGRET_SEED,
        "BUDGET_CANDIDATES": BUDGET_CANDIDATES,
        "MAIN_SEEDS": MAIN_SEEDS,
        "REF_SEEDS": REF_SEEDS,
        "NM_MAXFEV": NM_MAXFEV,
        "bounds": DESIGN_BOUNDS.tolist(),
        "backend_semantics": "identical numpy/numba dispatch",
    }


def task_for(site, method, opt_scen, regret_scen, ref_costs):
    if method == "nominal":
        return OptimizationTask(f"{site}:nominal", central_scenario(site), mean_lcoh)
    if method == "averaged_year":
        return OptimizationTask(
            f"{site}:averaged_year", averaged_scenario(site), mean_lcoh
        )
    if method == "expected":
        return OptimizationTask(f"{site}:expected", opt_scen[site], mean_lcoh)
    if method == "cvar90":
        return OptimizationTask(
            f"{site}:cvar90",
            opt_scen[site],
            lambda m: cvar_lcoh(m, alpha=0.9),
        )
    if method == "minmax_regret":
        return OptimizationTask(
            f"{site}:minmax_regret",
            regret_scen[site],
            mean_lcoh,
            minmax_reference=ref_costs[site],
        )
    raise ValueError(method)


def run_task_with_seeds(
    site,
    method,
    opt_scen,
    regret_scen,
    ref_costs,
    seeds,
    pop_size,
    generations,
    checkpoint_prefix,
    config_base,
):
    name = f"{checkpoint_prefix}_{site}_{method}"
    config = {
        "base": config_base,
        "site": site,
        "method": method,
        "seeds": list(seeds),
        "pop_size": pop_size,
        "generations": generations,
        "maxfev": NM_MAXFEV,
        "bounds": DESIGN_BOUNDS.tolist(),
        "ref_costs": ref_costs[site].tolist() if method == "minmax_regret" else None,
    }
    cached = load_checkpoint(name, config)
    if cached is not None:
        print(f"  [resume] {site}/{method} loaded from checkpoint", flush=True)
        return cached
    task = task_for(site, method, opt_scen, regret_scen, ref_costs)
    seed_results = []
    best = None
    for seed in seeds:
        t0 = time.time()
        res = run_de_batch(
            [task], pop_size=pop_size, generations=generations, seed=seed
        )[0]
        polished_design, polished_cost, polish_evals = polish_design(
            task,
            res.physical_design,
            start_cost=res.best_cost,
            maxfev=NM_MAXFEV,
            bounds=DESIGN_BOUNDS,
        )
        seed_results.append(
            {
                "seed": int(seed),
                "cost": float(polished_cost),
                "design": design_dict(polished_design),
                "de_cost": float(res.best_cost),
                "de_design": design_dict(res.physical_design),
                "polish_evals": int(polish_evals),
            }
        )
        if best is None or polished_cost < best["best_cost"] - 1e-12:
            best = {
                "best_cost": float(polished_cost),
                "best_seed": int(seed),
                "design": design_dict(polished_design),
                "history": [float(h) for h in res.history],
            }
        print(
            f"  {site}/{method} seed {seed}: DE {res.best_cost:.5f}, "
            f"polished {polished_cost:.5f} ({time.time() - t0:.1f} s)",
            flush=True,
        )
    costs = np.array([r["cost"] for r in seed_results])
    designs_arr = np.array(
        [[r["design"][n] for n in DESIGN_NAMES] for r in seed_results]
    )
    spread_info = {
        "seed_costs": costs.tolist(),
        "seed_designs": [r["design"] for r in seed_results],
        "cost_spread": float(costs.max() - costs.min()),
        "relative_cost_spread": float((costs.max() - costs.min()) / costs.mean()),
        "design_range": {
            n: float(designs_arr[:, j].max() - designs_arr[:, j].min())
            for j, n in enumerate(DESIGN_NAMES)
        },
        "design_range_fraction_of_bounds": {
            n: float(
                (designs_arr[:, j].max() - designs_arr[:, j].min())
                / (DESIGN_BOUNDS[j, 1] - DESIGN_BOUNDS[j, 0])
            )
            for j, n in enumerate(DESIGN_NAMES)
        },
        "design_relative_range_to_best": {
            n: float(
                (designs_arr[:, j].max() - designs_arr[:, j].min())
                / max(abs(best["design"][n]), 1e-9)
            )
            for j, n in enumerate(DESIGN_NAMES)
        },
    }
    out = {**best, "seed_results": seed_results, "spread": spread_info}
    save_checkpoint(name, config, out)
    return out


def reference_optima(sites, regret_scen, val_scen, pop_size, generations, base_hash):
    ref_costs = {}
    for site in sites:
        name = f"reference_{site}"
        config = {
            "base": base_hash,
            "site": site,
            "n_scenarios": regret_scen[site].n,
            "seeds": REF_SEEDS,
            "pop_size": pop_size,
            "generations": generations,
            "maxfev": NM_MAXFEV,
            "bounds": DESIGN_BOUNDS.tolist(),
        }
        cached = load_checkpoint(name, config)
        if cached is not None:
            ref_costs[site] = np.asarray(cached["costs"], dtype=float)
            print(f"  [resume] reference {site} loaded", flush=True)
            continue
        t0 = time.time()
        tasks = [
            OptimizationTask(
                f"{site}:scenario_{j}",
                regret_scen[site].take([j]),
                mean_lcoh,
            )
            for j in range(regret_scen[site].n)
        ]
        best = np.full(len(tasks), np.inf)
        best_designs = [None] * len(tasks)
        for seed in REF_SEEDS:
            results = run_de_batch(
                tasks, pop_size=pop_size, generations=generations, seed=seed
            )
            for i, res in enumerate(results):
                design, cost, _ = polish_design(
                    tasks[i],
                    res.physical_design,
                    start_cost=res.best_cost,
                    maxfev=NM_MAXFEV,
                    bounds=DESIGN_BOUNDS,
                )
                if cost < best[i]:
                    best[i] = float(cost)
                    best_designs[i] = design_dict(design)
        ref_costs[site] = best
        save_checkpoint(
            name,
            config,
            {
                "costs": best.tolist(),
                "seed_count": len(REF_SEEDS),
                "designs": best_designs,
            },
        )
        print(
            f"  reference optima {site} done in {time.time() - t0:.1f} s",
            flush=True,
        )
    return ref_costs


def convergence_pilot(sites, val_scen):
    """Select the DE budget on validation scenarios (never on the test set)."""
    name = "convergence_pilot"
    config = {
        "base": config_hash(base_config()),
        "site": sites[0],
        "method": "expected",
        "n_subset": 140,
        "candidates": BUDGET_CANDIDATES,
        "seeds": PILOT_SEEDS,
        "maxfev": NM_MAXFEV,
    }
    cached = load_checkpoint(name, config)
    if cached is not None:
        print("  [resume] convergence pilot loaded", flush=True)
        return cached
    site = sites[0]
    val = val_scen[site]
    subset = val.take(np.arange(140))
    task = OptimizationTask(f"{site}:expected", subset, mean_lcoh)
    results = []
    t0 = time.time()
    for pop_size, generations in BUDGET_CANDIDATES:
        best_designs = []
        costs = []
        for seed in PILOT_SEEDS:
            res = run_de_batch(
                [task], pop_size=pop_size, generations=generations, seed=seed
            )[0]
            design, cost, _ = polish_design(
                task,
                res.physical_design,
                start_cost=res.best_cost,
                maxfev=NM_MAXFEV,
                bounds=DESIGN_BOUNDS,
            )
            best_designs.append(design)
            costs.append(float(cost))
        best_idx = int(np.argmin(costs))
        full_val = evaluate_designs(best_designs[best_idx], val)
        results.append(
            {
                "pop_size": pop_size,
                "generations": generations,
                "pilot_objective_costs": costs,
                "validation_mean_lcoh": float(full_val["lcoh"].mean()),
            }
        )
        print(
            f"  convergence pilot pop={pop_size} gen={generations}: "
            f"validation mean LCOH {results[-1]['validation_mean_lcoh']:.5f}",
            flush=True,
        )
    best_val = min(r["validation_mean_lcoh"] for r in results)
    chosen = None
    for r in results:
        if r["validation_mean_lcoh"] <= best_val * (1.0 + CONVERGENCE_TOL):
            chosen = r
            break
    if chosen is None:
        chosen = min(results, key=lambda r: r["validation_mean_lcoh"])
    payload = {
        "selection_rule": (
            f"smallest budget whose validation mean LCOH is within "
            f"{CONVERGENCE_TOL:.1%} relative of the best candidate"
        ),
        "candidates": results,
        "chosen_pop_size": int(chosen["pop_size"]),
        "chosen_generations": int(chosen["generations"]),
        "elapsed_s": float(time.time() - t0),
    }
    save_checkpoint(name, config, payload)
    print(
        f"  chosen optimiser budget: pop={payload['chosen_pop_size']} "
        f"gens={payload['chosen_generations']}",
        flush=True,
    )
    return payload


def tune_oversizing_rule(site, nominal_design, val_scen, nominal_config, base_hash):
    name = f"rule_{site}"
    config = {
        "base": base_hash,
        "site": site,
        "nominal_design": design_dict(nominal_design),
        "n_val": val_scen.n,
    }
    cached = load_checkpoint(name, config)
    if cached is not None:
        print(f"  [resume] rule {site} loaded", flush=True)
        return cached
    lower, upper, step = 0.8, 2.0, 0.05
    while True:
        factors = np.round(np.arange(lower, upper + 0.5 * step, step), 2)
        designs = nominal_design[None, :] * factors[:, None]
        res = evaluate_designs(designs, val_scen)
        mean_lcoh = res["lcoh"].mean(axis=1)
        best_i = int(np.argmin(mean_lcoh))
        if 0 < best_i < len(factors) - 1:
            break
        if best_i == 0:
            lower = max(0.05, lower - 0.2)
        else:
            upper += 0.2
        if lower <= 0.05 and best_i == 0:
            break
    fixed_i = int(np.argmin(np.abs(factors - 1.10)))
    out = {
        "factors": factors.tolist(),
        "validation_mean_lcoh": mean_lcoh.tolist(),
        "tuned_factor": float(factors[best_i]),
        "tuned_design": design_dict(designs[best_i]),
        "tuned_validation_mean_lcoh": float(mean_lcoh[best_i]),
        "fixed_10_validation_mean_lcoh": float(mean_lcoh[fixed_i]),
        "grid_expanded_to": [float(lower), float(upper)],
    }
    save_checkpoint(name, config, out)
    print(
        f"  rule {site}: tuned factor {out['tuned_factor']:.2f} "
        f"(validation LCOH {out['tuned_validation_mean_lcoh']:.4f})",
        flush=True,
    )
    return out


def single_year_luck(site, pop_size, generations, base_hash):
    """Optimise the nominal design on each real calendar year 2010-2016."""
    name = f"single_year_{site}"
    years = list(OPTIMISATION_YEARS)
    config = {
        "base": base_hash,
        "site": site,
        "years": years,
        "seeds": MAIN_SEEDS,
        "pop_size": pop_size,
        "generations": generations,
        "maxfev": NM_MAXFEV,
        "bounds": DESIGN_BOUNDS.tolist(),
    }
    cached = load_checkpoint(name, config)
    if cached is not None:
        print(f"  [resume] single-year luck {site} loaded", flush=True)
        return cached
    tasks = [
        OptimizationTask(
            f"{site}:nominal_{year}",
            central_scenario(site, weather_year=year),
            mean_lcoh,
        )
        for year in years
    ]
    best_cost = np.full(len(tasks), np.inf)
    best_designs: list[np.ndarray | None] = [None] * len(tasks)
    for seed in MAIN_SEEDS:
        results = run_de_batch(
            tasks, pop_size=pop_size, generations=generations, seed=seed
        )
        for i, res in enumerate(results):
            design, cost, _ = polish_design(
                tasks[i],
                res.physical_design,
                start_cost=res.best_cost,
                maxfev=NM_MAXFEV,
                bounds=DESIGN_BOUNDS,
            )
            if cost < best_cost[i]:
                best_cost[i] = float(cost)
                best_designs[i] = design
    per_year = {}
    for year, cost, design in zip(years, best_cost, best_designs):
        assert design is not None
        per_year[str(year)] = {
            "nominal_cost_eur_per_kg": float(cost),
            "design": design_dict(design),
        }
    out = {"years": years, "per_year": per_year}
    save_checkpoint(name, config, out)
    print(f"  single-year luck {site}: years {years[0]}-{years[-1]} optimised", flush=True)
    return out


def tail_convergence_study(site, opt_scen, val_scen, pop_size, generations, base_hash):
    """Validation CVaR-90 of CVaR-optimised designs versus training set size."""
    name = f"tail_convergence_{site}"
    sizes = [70, 140, 350, 1050]
    config = {
        "base": base_hash,
        "site": site,
        "sizes": sizes,
        "seeds": MAIN_SEEDS,
        "pop_size": pop_size,
        "generations": generations,
        "maxfev": NM_MAXFEV,
        "bounds": DESIGN_BOUNDS.tolist(),
    }
    cached = load_checkpoint(name, config)
    if cached is not None:
        print(f"  [resume] tail convergence {site} loaded", flush=True)
        return cached
    rows = []
    t0 = time.time()
    for n in sizes:
        train_scen = sample_scenarios(
            site, n, seed=OPT_SEED, years=OPTIMISATION_YEARS, sampler="lhs"
        )
        task = OptimizationTask(
            f"{site}:cvar_train_{n}", train_scen, lambda m: cvar_lcoh(m, alpha=0.9)
        )
        val_cvars = []
        train_costs = []
        for seed in MAIN_SEEDS:
            res = run_de_batch(
                [task], pop_size=pop_size, generations=generations, seed=seed
            )[0]
            design, cost, _ = polish_design(
                task,
                res.physical_design,
                start_cost=res.best_cost,
                maxfev=NM_MAXFEV,
                bounds=DESIGN_BOUNDS,
            )
            val_res = evaluate_designs(design, val_scen)
            val_lcoh = val_res["lcoh"][0]
            val_cvars.append(cvar_scalar(val_lcoh))
            train_costs.append(float(cost))
        arr = np.asarray(val_cvars)
        rows.append(
            {
                "n_optimisation_scenarios": int(n),
                "validation_cvar90_by_seed": [float(v) for v in arr],
                "validation_cvar90_mean": float(arr.mean()),
                "validation_cvar90_standard_error": float(
                    arr.std(ddof=1) / np.sqrt(len(arr))
                ),
                "validation_cvar90_min": float(arr.min()),
                "validation_cvar90_max": float(arr.max()),
                "training_objective_by_seed": train_costs,
            }
        )
        print(
            f"  tail convergence {site} n={n}: validation CVaR-90 "
            f"{rows[-1]['validation_cvar90_mean']:.4f}",
            flush=True,
        )
    out = {
        "site": site,
        "sizes": sizes,
        "seeds": MAIN_SEEDS,
        "rows": rows,
        "elapsed_s": float(time.time() - t0),
    }
    save_checkpoint(name, config, out)
    return out


def penalty_sensitivity(sites, pop_size, generations, base_hash):
    output = {site: {} for site in sites}
    cost_models = {p: CostModel(penalty_eur_per_kg=p) for p in PENALTY_VALUES}
    for site in sites:
        name = f"penalty_{site}"
        config = {
            "base": base_hash,
            "site": site,
            "penalties": PENALTY_VALUES,
            "seeds": PENALTY_SEEDS,
            "pop_size": pop_size,
            "generations": generations,
            "maxfev": NM_MAXFEV,
            "bounds": DESIGN_BOUNDS.tolist(),
        }
        cached = load_checkpoint(name, config)
        if cached is not None:
            output[site] = cached
            print(f"  [resume] penalty sensitivity {site} loaded", flush=True)
            continue
        tasks = [
            OptimizationTask(
                f"{site}:penalty_{p}",
                central_scenario(site),
                mean_lcoh,
                cost_model=cost_models[p],
            )
            for p in PENALTY_VALUES
        ]
        best_costs = np.full(len(tasks), np.inf)
        best_designs: list[np.ndarray | None] = [None] * len(tasks)
        for seed in PENALTY_SEEDS:
            results = run_de_batch(
                tasks, pop_size=pop_size, generations=generations, seed=seed
            )
            for i, res in enumerate(results):
                design, cost, _ = polish_design(
                    tasks[i],
                    res.physical_design,
                    start_cost=res.best_cost,
                    maxfev=NM_MAXFEV,
                    bounds=DESIGN_BOUNDS,
                )
                if cost < best_costs[i]:
                    best_costs[i] = float(cost)
                    best_designs[i] = design
        site_out = {}
        for i, penalty in enumerate(PENALTY_VALUES):
            design = best_designs[i]
            assert design is not None
            res = evaluate_designs(
                design, central_scenario(site), cost_model=cost_models[penalty]
            )
            site_out[str(penalty)] = {
                "lcoh_eur_per_kg": float(res["lcoh"][0, 0]),
                "served_fraction": float(res["served_fraction"][0, 0]),
                "design": design_dict(design),
                "optimiser_best_cost": float(best_costs[i]),
            }
        save_checkpoint(name, config, site_out)
        output[site] = site_out
        print(f"  penalty sensitivity {site} done", flush=True)
    return output


def precompute_main(site, pop_size, generations, base_hash, bounds):
    """Precompute and checkpoint reference optima, main designs and rule."""
    from robustdesign import plant as plant_module

    plant_module.DESIGN_BOUNDS[:] = np.asarray(bounds, dtype=float)
    opt, val, _, regret = make_scenarios([site])
    ref_costs = reference_optima([site], regret, val, pop_size, generations, base_hash)
    nominal_result = None
    for method in METHODS:
        result = run_task_with_seeds(
            site,
            method,
            opt,
            regret,
            ref_costs,
            MAIN_SEEDS,
            pop_size,
            generations,
            "main",
            base_hash,
        )
        if method == "nominal":
            nominal_result = result
    assert nominal_result is not None
    nominal_design = design_array(nominal_result["design"])
    tune_oversizing_rule(site, nominal_design, val[site], None, base_hash)
    return site


def precompute_aux(site, pop_size, generations, base_hash, bounds):
    """Precompute and checkpoint single-year and tail-convergence studies."""
    from robustdesign import plant as plant_module

    plant_module.DESIGN_BOUNDS[:] = np.asarray(bounds, dtype=float)
    opt, val, _, _ = make_scenarios([site])
    single_year_luck(site, pop_size, generations, base_hash)
    tail_convergence_study(
        site, opt[site], val[site], pop_size, generations, base_hash
    )
    return site


def precompute_job(args):
    kind, site, pop_size, generations, base_hash, bounds = args
    if kind == "main":
        return precompute_main(site, pop_size, generations, base_hash, bounds)
    if kind == "aux":
        return precompute_aux(site, pop_size, generations, base_hash, bounds)
    raise ValueError(kind)


def lcoh_sobol_for_design(site, design, n_base=1024, seed=555):
    dim = len(FACTOR_NAMES_LOCAL) + 1
    engine = qmc.Sobol(d=2 * dim, scramble=True, seed=seed)
    base = engine.random(n_base)
    u_a = base[:, :dim]
    u_b = base[:, dim:]
    years = np.asarray(TEST_YEARS, dtype=int)

    def map_and_evaluate(u_block):
        factors = {
            name: UNCERTAINTIES[name].marginal.ppf(u_block[:, j])
            for j, name in enumerate(FACTOR_NAMES_LOCAL)
        }
        year_idx = np.minimum((u_block[:, 11] * len(years)).astype(int), len(years) - 1)
        scen = ScenarioSet(
            factors=factors,
            weather_year=years[year_idx],
            site=site,
        )
        rows = np.tile(design, (len(u_block), 1))
        return evaluate_rows(rows, scen, cost_model=CostModel(), backend="auto")["lcoh"]

    u_mixes = []
    for i in range(dim):
        u_mix = u_a.copy()
        u_mix[:, i] = u_b[:, i]
        u_mixes.append(u_mix)
    u_all = np.vstack([u_a, u_b] + u_mixes)
    f_all = map_and_evaluate(u_all)
    f_a = f_all[:n_base]
    f_b = f_all[n_base:2 * n_base]
    f_ab = [f_all[(2 + i) * n_base:(3 + i) * n_base] for i in range(dim)]
    indices = sobol_indices_from_outputs(f_a, f_b, f_ab)
    names = list(FACTOR_NAMES_LOCAL) + ["weather_year"]
    return {
        "design": "expected",
        "n_base": n_base,
        "n_evaluations": int(n_base * (dim + 2)),
        "seed": seed,
        "weather_years": [int(y) for y in years],
        "names": names,
        "S1": indices["S1"].tolist(),
        "ST": indices["ST"].tolist(),
        "variance": float(indices["variance"]),
        "note": (
            "Weather year is a discrete uniform factor over 2017-2019 mapped from a "
            "unit-cube QMC coordinate; continuous inputs use inverse-CDF marginals."
        ),
    }


FACTOR_NAMES_LOCAL = (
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


def summarize_design_scores(site, lcoh, res, rng):
    """Summarise evaluated LCOH arrays for the seven evaluated designs."""
    site_summary = {}
    nominal_lcoh = lcoh[0]
    for i, method in enumerate(EVAL_METHODS):
        summary = {
            "lcoh": distribution_summary(lcoh[i]),
            "mean_unmet_kg_per_year": float(np.mean(res["unmet_kg"][i])),
            "mean_served_fraction": float(np.mean(res["served_fraction"][i])),
            "mean_annual_cost_eur": float(np.mean(res["annual_cost"][i])),
            "mean_penalty_cost_eur": float(np.mean(res["penalty_cost"][i])),
            "benefit_mean_eur_per_kg": float(
                np.mean(nominal_lcoh) - np.mean(lcoh[i])
            ),
            "benefit_cvar90_eur_per_kg": float(
                cvar_scalar(nominal_lcoh) - cvar_scalar(lcoh[i])
            ),
        }
        if i > 0:
            summary["paired_vs_nominal"] = paired_statistics(
                nominal_lcoh, lcoh[i], rng=rng
            )
        else:
            summary["paired_vs_nominal"] = {
                "mean_diff_eur_per_kg": 0.0,
                "mean_diff_se": 0.0,
                "mean_diff_ci95": [0.0, 0.0],
                "mean_diff_distinguishable": False,
                "cvar90_base": float(cvar_scalar(nominal_lcoh)),
                "cvar90_comp": float(cvar_scalar(nominal_lcoh)),
                "cvar90_diff_eur_per_kg": 0.0,
                "cvar90_diff_se": 0.0,
                "cvar90_diff_ci95": [0.0, 0.0],
                "cvar90_diff_distinguishable": False,
                "n_bootstrap": 0,
            }
        site_summary[method] = summary
    return site_summary


def score_validation_sets(sites, designs, single_year_by_site, rule_info, val_scen):
    """Score the seven evaluated designs on the validation scenario sets."""
    out = {}
    for site in sites:
        single = single_year_by_site[site]
        worst_design = design_array(single["test"]["worst_year_design"])
        design_matrix = np.vstack(
            [
                designs[site]["nominal"],
                designs[site]["averaged_year"],
                designs[site]["expected"],
                designs[site]["cvar90"],
                designs[site]["minmax_regret"],
                design_array(rule_info[site]["tuned_design"]),
                worst_design,
            ]
        )
        res = evaluate_designs(design_matrix, val_scen[site], backend="auto")
        rng = np.random.default_rng(19000 + SITE_NAMES.index(site))
        out[site] = summarize_design_scores(site, res["lcoh"], res, rng)
    return out


def evaluate_test_designs(
    sites, designs_by_site, single_year_by_site, rule_info, test_scen, val_scen
):
    summaries = {}
    test_arrays = {}
    samples = {}
    key_figure_data = {}
    for site in sites:
        single = single_year_by_site[site]
        per_year_arrays = {}
        for year in single["years"]:
            year_design = design_array(single["per_year"][str(year)]["design"])
            res_year = evaluate_designs(
                year_design, test_scen[site], backend="auto"
            )
            lcoh_year = res_year["lcoh"][0]
            per_year_arrays[str(year)] = {
                "lcoh": lcoh_year,
                "mean": float(np.mean(lcoh_year)),
                "cvar90": cvar_scalar(lcoh_year),
            }
        worst_year = max(
            per_year_arrays, key=lambda y: per_year_arrays[y]["mean"]
        )
        worst_lcoh = per_year_arrays[worst_year]["lcoh"]
        worst_design = design_array(single["per_year"][worst_year]["design"])
        single["test"] = {
            "per_year": {
                year: {
                    "mean": per_year_arrays[year]["mean"],
                    "cvar90": per_year_arrays[year]["cvar90"],
                }
                for year in per_year_arrays
            },
            "worst_year_by_mean": int(worst_year),
            "worst_year_design": design_dict(worst_design),
            "mean_min": float(min(v["mean"] for v in per_year_arrays.values())),
            "mean_max": float(max(v["mean"] for v in per_year_arrays.values())),
            "cvar90_min": float(min(v["cvar90"] for v in per_year_arrays.values())),
            "cvar90_max": float(max(v["cvar90"] for v in per_year_arrays.values())),
        }
        designs = np.vstack(
            [
                designs_by_site[site]["nominal"],
                designs_by_site[site]["averaged_year"],
                designs_by_site[site]["expected"],
                designs_by_site[site]["cvar90"],
                designs_by_site[site]["minmax_regret"],
                design_array(rule_info[site]["tuned_design"]),
                worst_design,
            ]
        )
        t0 = time.time()
        res = evaluate_designs(designs, test_scen[site], backend="auto")
        lcoh = res["lcoh"]
        test_arrays[site] = {
            method: lcoh[i].copy() for i, method in enumerate(EVAL_METHODS)
        }
        samples[site] = lcoh.astype(np.float64)
        nominal_lcoh = lcoh[0]
        central = evaluate_designs(designs, central_scenario(site), backend="auto")
        central_lcoh = central["lcoh"][:, 0]
        averaged = evaluate_designs(designs, averaged_scenario(site), backend="auto")
        averaged_lcoh = averaged["lcoh"][:, 0]
        price = central_lcoh - central_lcoh[0]
        rng = np.random.default_rng(9000 + SITE_NAMES.index(site))
        site_summary = summarize_design_scores(site, lcoh, res, rng)
        for i, method in enumerate(EVAL_METHODS):
            summary = site_summary[method]
            summary["lcoh_under_nominal_assumptions_eur_per_kg"] = float(
                central_lcoh[i]
            )
            summary["lcoh_under_averaged_year_assumptions_eur_per_kg"] = float(
                averaged_lcoh[i]
            )
            summary["price_of_robustness_eur_per_kg"] = float(price[i])
            summary["price_of_robustness_relative"] = float(price[i] / central_lcoh[0])
        apparent_avg = float(averaged_lcoh[0] - averaged_lcoh[1])
        actual_test = float(np.mean(nominal_lcoh) - np.mean(lcoh[1]))
        baseline_mean_shift = float(np.mean(lcoh[1]) - np.mean(nominal_lcoh))
        baseline_cvar_shift = float(cvar_scalar(lcoh[1]) - cvar_scalar(nominal_lcoh))
        robust_vs_averaged = {}
        for method in ("expected", "cvar90", "minmax_regret"):
            idx = EVAL_METHODS.index(method)
            robust_vs_averaged[method] = {
                "true_benefit_mean_vs_typical_year_nominal": float(
                    np.mean(nominal_lcoh) - np.mean(lcoh[idx])
                ),
                "apparent_benefit_mean_if_baseline_were_averaged_year_optimum": float(
                    np.mean(lcoh[1]) - np.mean(lcoh[idx])
                ),
                "averaging_only_overstatement_mean": baseline_mean_shift,
                "true_benefit_cvar90_vs_typical_year_nominal": float(
                    cvar_scalar(nominal_lcoh) - cvar_scalar(lcoh[idx])
                ),
                "apparent_benefit_cvar90_if_baseline_were_averaged_year_optimum": float(
                    cvar_scalar(lcoh[1]) - cvar_scalar(lcoh[idx])
                ),
                "averaging_only_overstatement_cvar90": baseline_cvar_shift,
            }
        site_summary["averaging_effect"] = {
            "nominal_lcoh_under_averaged_year": float(averaged_lcoh[0]),
            "averaged_year_optimum_lcoh_under_averaged_year": float(averaged_lcoh[1]),
            "apparent_benefit_of_averaged_year_optimum": apparent_avg,
            "actual_test_mean_benefit_of_averaged_year_optimum": actual_test,
            "apparent_minus_actual_benefit": float(apparent_avg - actual_test),
            "nominal_lcoh_under_typical_year": float(central_lcoh[0]),
            "averaged_year_optimum_lcoh_under_typical_year": float(central_lcoh[1]),
            "averaged_year_optimum_test_mean_minus_nominal": float(
                baseline_mean_shift
            ),
            "averaged_year_optimum_test_cvar90_minus_nominal": baseline_cvar_shift,
            "robust_benefit_if_baseline_were_averaged_year": robust_vs_averaged,
        }
        summaries[site] = site_summary
        summaries[site]["single_year_luck"] = single["test"]

        # Extra cost versus the best of the six key-figure designs per site.
        key_methods = [
            "averaged_year",
            "worst_single_year",
            "nominal",
            "expected",
            "cvar90",
            "minmax_regret",
        ]
        means = {m: float(np.mean(test_arrays[site][m])) for m in key_methods}
        cvars = {m: cvar_scalar(test_arrays[site][m]) for m in key_methods}
        best_mean_method = min(key_methods, key=lambda m: means[m])
        best_cvar_method = min(key_methods, key=lambda m: cvars[m])
        best_mean_arr = test_arrays[site][best_mean_method]
        best_cvar_arr = test_arrays[site][best_cvar_method]
        key_rows = {}
        for method in key_methods:
            arr = test_arrays[site][method]
            diff = arr - best_mean_arr
            key_rows[method] = {
                "test_mean": means[method],
                "extra_mean_vs_best": float(np.mean(diff)),
                "extra_mean_se": float(np.std(diff, ddof=1) / np.sqrt(len(diff))),
                "test_cvar90": cvars[method],
                "extra_cvar90_vs_best": float(
                    cvar_scalar(arr) - cvar_scalar(best_cvar_arr)
                ),
                "extra_cvar90_bootstrap": paired_cvar_diff(
                    best_cvar_arr, arr, rng=rng
                ),
            }
            key_rows[method]["extra_cvar90_se"] = key_rows[method][
                "extra_cvar90_bootstrap"
            ]["se"]
        key_figure_data[site] = {
            "best_mean_design": best_mean_method,
            "best_cvar90_design": best_cvar_method,
            "designs": key_rows,
        }
        print(
            f"  test evaluation {site}: nominal mean {np.mean(nominal_lcoh):.4f}, "
            f"averaged-year optimum {np.mean(lcoh[1]):.4f}, "
            f"expected {np.mean(lcoh[2]):.4f}, CVaR design {np.mean(lcoh[3]):.4f}, "
            f"worst single year {np.mean(worst_lcoh):.4f} "
            f"({time.time() - t0:.1f} s)",
            flush=True,
        )
    return summaries, test_arrays, samples, key_figure_data


def make_key_figure(key_figure_data):
    methods = [
        "averaged_year",
        "worst_single_year",
        "nominal",
        "expected",
        "cvar90",
        "minmax_regret",
    ]
    y_labels = [
        "Averaged year",
        "Worst single year",
        "Typical year",
        "Expected cost",
        "CVaR-90",
        "Min-max regret",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 6.2), dpi=130, sharey=True)
    offsets = {"puglia": -0.24, "inner_mongolia": 0.0, "west_texas": 0.24}
    for ax, field, se_field, title, xlabel in [
        (
            axes[0],
            "extra_mean_vs_best",
            "extra_mean_se",
            "(a) Mean test LCOH",
            "Extra cost over best of six designs (EUR/kg)",
        ),
        (
            axes[1],
            "extra_cvar90_vs_best",
            "extra_cvar90_se",
            "(b) CVaR-90 test LCOH",
            "Extra tail cost over best of six designs (EUR/kg)",
        ),
    ]:
        max_x = 0.0
        for j, method in enumerate(methods):
            for site in SITE_NAMES:
                row = key_figure_data[site]["designs"][method]
                y = j + offsets[site]
                x = row[field]
                xerr = 1.96 * row[se_field]
                max_x = max(max_x, x + xerr)
                colour = SITE_COLOURS[site]
                ax.errorbar(
                    x,
                    y,
                    xerr=max(xerr, 0.0),
                    fmt="o",
                    color=colour,
                    ms=4.6,
                    capsize=2.2,
                    elinewidth=1.0,
                    zorder=3,
                )
                ax.text(
                    x + max(xerr, 0.0) + 0.018,
                    y,
                    f"{x:.2f}",
                    ha="left",
                    va="center",
                    fontsize=6.2,
                    color=colour,
                )
        ax.axvline(0.0, color="#555555", lw=0.8)
        ax.set_yticks(np.arange(len(methods)))
        ax.set_yticklabels(y_labels, fontsize=8.0)
        ax.set_ylim(len(methods) - 0.45, -0.55)
        ax.set_xlim(-0.02, max_x * 1.18 + 0.03)
        ax.set_title(title, loc="left", fontsize=9.4)
        ax.set_xlabel(xlabel, fontsize=8.2)
        ax.tick_params(axis="x", labelsize=7.4)
        ax.grid(True, axis="x", alpha=0.22, lw=0.5)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=SITE_COLOURS[s],
            markersize=6,
            label=SITE_LABELS[s],
        )
        for s in SITE_NAMES
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=7.8,
        bbox_to_anchor=(0.5, -0.01),
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(IMAGES / "extra_cost.png", bbox_inches="tight")
    plt.close(fig)


def make_cumulative_figure(test_arrays):
    sites = list(SITE_NAMES)
    methods = ["nominal", "averaged_year", "expected"]
    short_labels = {
        "nominal": "Nominal (typical year)",
        "averaged_year": "Averaged-year optimum",
        "expected": "Expected-cost optimum",
    }
    fig, axes = plt.subplots(1, 3, figsize=(8.8, 3.2), dpi=130, sharey=True)
    for ax, site in zip(axes, sites):
        for method in methods:
            values = np.sort(test_arrays[site][method])
            ecdf = np.arange(1, len(values) + 1) / len(values)
            ax.plot(
                values,
                ecdf,
                color=COLOURS[method],
                lw=1.7 if method == "nominal" else 1.3,
                ls="--" if method == "averaged_year" else "-",
                label=short_labels[method],
            )
        ax.set_title(SITE_LABELS[site], fontsize=9.2, loc="left")
        ax.set_xlabel("LCOH (EUR/kg)", fontsize=8.3)
        ax.tick_params(labelsize=7.3)
        ax.grid(True, alpha=0.22, lw=0.5)
        ax.set_ylim(0, 1.02)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    axes[0].set_ylabel("Cumulative share of test scenarios", fontsize=8.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=7.5,
        bbox_to_anchor=(0.5, -0.01),
    )
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    fig.savefig(IMAGES / "lcoh_distributions.png", bbox_inches="tight")
    plt.close(fig)


def make_sensitivity_figure(sobol_by_site):
    fig, axes = plt.subplots(3, 1, figsize=(7.8, 7.4), dpi=120)
    label_map = {name: UNCERTAINTIES[name].label for name in FACTOR_NAMES_LOCAL}
    label_map["weather_year"] = "Weather year"
    for ax, site in zip(axes, SITE_NAMES):
        data = sobol_by_site[site]
        names = data["names"]
        st = np.asarray(data["ST"], dtype=float)
        order = np.argsort(st)
        labels = [label_map[names[i]] for i in order]
        values = st[order]
        y_pos = np.arange(len(values))
        ax.barh(y_pos, values, color="#0072B2", height=0.66)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=7.4)
        ax.tick_params(axis="x", labelsize=7.5)
        xmax = max(0.45, float(values.max()) * 1.28)
        ax.set_xlim(0.0, xmax)
        ax.set_xlabel("Total-order Sobol index ST (-)", fontsize=8.5)
        ax.set_title(SITE_LABELS[site], fontsize=9.5, loc="left")
        ax.grid(True, axis="x", alpha=0.22, lw=0.5)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for y, value in zip(y_pos, values):
            ax.text(
                value + 0.012 * xmax,
                y,
                f"{value:.2f}",
                va="center",
                ha="left",
                fontsize=6.9,
            )
    fig.tight_layout()
    fig.savefig(IMAGES / "sensitivity_bars.png", bbox_inches="tight")
    plt.close(fig)


def make_tradeoff_figure(summaries):
    robust_methods = ["expected", "cvar90", "minmax_regret"]
    method_names = {
        "expected": "Expected-cost",
        "cvar90": "CVaR-90",
        "minmax_regret": "Min-max regret",
    }
    rows = [
        (site, method) for site in SITE_NAMES for method in robust_methods
    ]
    y_pos = np.arange(len(rows))
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 5.4), dpi=130, sharey=True)
    for ax, benefit_field, title, xlabel in [
        (
            axes[0],
            "benefit_mean_eur_per_kg",
            "(a) Mean LCOH benefit",
            "Benefit / price of robustness (EUR/kg)",
        ),
        (
            axes[1],
            "benefit_cvar90_eur_per_kg",
            "(b) CVaR-90 benefit",
            "Benefit / price of robustness (EUR/kg)",
        ),
    ]:
        for y, (site, method) in zip(y_pos, rows):
            info = summaries[site][method]
            benefit = info[benefit_field]
            price = info["price_of_robustness_eur_per_kg"]
            colour = SITE_COLOURS[site]
            y_benefit = y - 0.15
            y_price = y + 0.15
            ax.plot(
                [benefit, price],
                [y_benefit, y_price],
                color="#BBBBBB",
                lw=1.0,
                zorder=1,
            )
            ax.scatter(
                benefit,
                y_benefit,
                s=42,
                marker="o",
                color=colour,
                edgecolor="white",
                linewidth=0.5,
                zorder=3,
            )
            ax.scatter(
                price,
                y_price,
                s=38,
                marker="D",
                facecolor="white",
                edgecolor=colour,
                linewidth=1.2,
                zorder=3,
            )
        ax.axvline(0.0, color="#555555", lw=0.8, zorder=0)
        ax.set_xlabel(xlabel, fontsize=8.2)
        ax.set_title(title, loc="left", fontsize=9.4)
        ax.tick_params(axis="x", labelsize=7.4)
        ax.grid(True, axis="x", alpha=0.22, lw=0.5)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(
        [f"{SITE_SHORT[site]} — {method_names[method]}" for site, method in rows],
        fontsize=7.6,
    )
    axes[0].invert_yaxis()
    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#555555",
            markersize=6,
            label="Benefit (test-set reduction from nominal)",
        ),
        plt.Line2D(
            [0],
            [0],
            marker="D",
            color="none",
            markerfacecolor="white",
            markeredgecolor="#555555",
            markersize=6,
            label="Price of robustness (nominal-assumption cost increase)",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=7.2,
        bbox_to_anchor=(0.55, -0.01),
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(IMAGES / "robustness_tradeoff.png", bbox_inches="tight")
    plt.close(fig)


def assert_scores_reproduced(stored, recomputed, path="", rtol=1e-7, atol=1e-6):
    """Raise AssertionError if re-scored values differ from the stored ones."""
    if isinstance(recomputed, dict):
        if not isinstance(stored, dict):
            raise AssertionError(f"{path}: stored value is not a dict")
        if set(stored) != set(recomputed):
            raise AssertionError(
                f"{path}: key mismatch stored={sorted(stored)} "
                f"recomputed={sorted(recomputed)}"
            )
        for key in recomputed:
            assert_scores_reproduced(
                stored[key],
                recomputed[key],
                path=f"{path}.{key}" if path else str(key),
                rtol=rtol,
                atol=atol,
            )
    elif isinstance(recomputed, (list, tuple)):
        if not isinstance(stored, (list, tuple)) or len(stored) != len(recomputed):
            raise AssertionError(f"{path}: list length mismatch")
        for i, (s_item, r_item) in enumerate(zip(stored, recomputed)):
            assert_scores_reproduced(
                s_item, r_item, path=f"{path}[{i}]", rtol=rtol, atol=atol
            )
    elif isinstance(recomputed, bool) or recomputed is None or isinstance(recomputed, str):
        if stored != recomputed:
            raise AssertionError(f"{path}: stored {stored!r} != recomputed {recomputed!r}")
    elif isinstance(recomputed, (int, float)):
        if stored is None or not np.isfinite(float(stored)):
            raise AssertionError(f"{path}: stored value is not finite")
        if not np.isclose(
            float(stored), float(recomputed), rtol=rtol, atol=atol
        ):
            raise AssertionError(
                f"{path}: stored {stored!r} != recomputed {recomputed!r}"
            )
    else:
        raise AssertionError(f"{path}: unsupported type {type(recomputed)}")


def rescore_from_results():
    """Re-score stored designs, check test values, add validation scores, redraw."""
    t_start = time.time()
    RESULTS.mkdir(parents=True, exist_ok=True)
    IMAGES.mkdir(parents=True, exist_ok=True)
    payload = json.loads(
        (RESULTS / "design_results.json").read_text(encoding="utf-8")
    )
    sites = list(SITE_NAMES)
    print(f"Dispatch backend: {dispatch_backend('auto')}", flush=True)
    _, val_scen, test_scen, _ = make_scenarios(sites)
    designs_by_site = {}
    single_year_by_site = {}
    rule_info = {}
    for site in sites:
        site_payload = payload["sites"][site]
        designs_by_site[site] = {
            method: design_array(site_payload["optimizer"][method]["design"])
            for method in METHODS
        }
        rule_info[site] = site_payload["rule"]
        single = site_payload["single_year_luck"]
        single_year_by_site[site] = {
            "years": single["years"],
            "per_year": single["per_year_optimisation"],
            "test": single["test"],
        }

    print("Re-scoring stored designs on the test sets...", flush=True)
    summaries, test_arrays, _, key_figure_data = evaluate_test_designs(
        sites,
        designs_by_site,
        single_year_by_site,
        rule_info,
        test_scen,
        val_scen,
    )
    for site in sites:
        assert_scores_reproduced(
            payload["sites"][site]["test"],
            summaries[site],
            path=f"sites.{site}.test",
        )
    print("Stored test values are reproduced.", flush=True)

    print("Re-scoring stored designs on the validation sets...", flush=True)
    validation_summaries = score_validation_sets(
        sites, designs_by_site, single_year_by_site, rule_info, val_scen
    )
    for site in sites:
        payload["sites"][site]["validation"] = to_jsonable(
            validation_summaries[site]
        )
    payload["meta"]["key_figure"] = to_jsonable(key_figure_data)
    json_save(RESULTS / "design_results.json", payload)

    print("Rendering figures...", flush=True)
    make_key_figure(key_figure_data)
    make_cumulative_figure(test_arrays)
    sobol_by_site = {site: payload["sites"][site]["sobol"] for site in sites}
    make_sensitivity_figure(sobol_by_site)
    make_tradeoff_figure(
        {site: payload["sites"][site]["test"] for site in sites}
    )
    print(f"Rescore finished in {time.time() - t_start:.1f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Run the robust design case study or re-score stored designs."
    )
    parser.add_argument(
        "--from-results",
        action="store_true",
        help=(
            "read the stored designs, re-score validation and test, check the "
            "stored test values, add validation scores and redraw figures"
        ),
    )
    args = parser.parse_args()
    if args.from_results:
        rescore_from_results()
        return
    t_start = time.time()
    RESULTS.mkdir(parents=True, exist_ok=True)
    IMAGES.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    sites = list(SITE_NAMES)
    backend = dispatch_backend("auto")
    print(f"Dispatch backend: {backend}", flush=True)

    opt_scen, val_scen, test_scen, regret_scen = make_scenarios(sites)
    pilot = convergence_pilot(sites, val_scen)
    pop_size = int(pilot["chosen_pop_size"])
    generations = int(pilot["chosen_generations"])

    attempt = 0
    while True:
        base_hash = config_hash(base_config())
        bounds_snapshot = DESIGN_BOUNDS.copy()
        parallel = os.environ.get("ROBUSTDESIGN_PARALLEL", "1") != "0"
        if parallel and len(sites) > 1:
            bounds_list = bounds_snapshot.tolist()
            jobs = []
            for site in sites:
                jobs.append(
                    ("main", site, pop_size, generations, base_hash, bounds_list)
                )
                jobs.append(
                    ("aux", site, pop_size, generations, base_hash, bounds_list)
                )
            with ProcessPoolExecutor(max_workers=2) as pool:
                list(pool.map(precompute_job, jobs))
        else:
            for site in sites:
                precompute_main(site, pop_size, generations, base_hash, bounds_snapshot)
                precompute_aux(site, pop_size, generations, base_hash, bounds_snapshot)

        ref_costs = reference_optima(
            sites, regret_scen, val_scen, pop_size, generations, base_hash
        )
        designs = {site: {} for site in sites}
        optimizer_summary = {site: {} for site in sites}
        print("Collecting optimised designs from checkpoints...", flush=True)
        for site in sites:
            for method in METHODS:
                result = run_task_with_seeds(
                    site,
                    method,
                    opt_scen,
                    regret_scen,
                    ref_costs,
                    MAIN_SEEDS,
                    pop_size,
                    generations,
                    "main",
                    base_hash,
                )
                designs[site][method] = design_array(result["design"])
                active_upper = [
                    DESIGN_NAMES[j]
                    for j in range(5)
                    if result["design"][DESIGN_NAMES[j]]
                    >= WIDEN_THRESHOLD * DESIGN_BOUNDS[j, 1]
                ]
                at_zero = [
                    DESIGN_NAMES[j]
                    for j in range(5)
                    if result["design"][DESIGN_NAMES[j]]
                    <= 1e-4 * (DESIGN_BOUNDS[j, 1] - DESIGN_BOUNDS[j, 0])
                ]
                optimizer_summary[site][method] = {
                    "best_cost": result["best_cost"],
                    "best_seed": result["best_seed"],
                    "design": result["design"],
                    "spread": result["spread"],
                    "active_upper_bounds": active_upper,
                    "variables_at_zero_lower_bound": at_zero,
                }
        single_year_by_site = {
            site: single_year_luck(site, pop_size, generations, base_hash)
            for site in sites
        }

        widened_any = False
        candidate_designs = [
            (site, method, design_array(optimizer_summary[site][method]["design"]))
            for site in sites
            for method in METHODS
        ]
        for site in sites:
            for year, info in single_year_by_site[site]["per_year"].items():
                candidate_designs.append(
                    (site, f"single_year_{year}", design_array(info["design"]))
                )
        for site, method, design in candidate_designs:
            _, widened = widen_bounds_for_design(
                design, DESIGN_BOUNDS, threshold=WIDEN_THRESHOLD
            )
            if widened:
                print(
                    f"  widening search bounds for {site}/{method}: {widened}",
                    flush=True,
                )
                DESIGN_BOUNDS[:] = widen_bounds_for_design(
                    design, DESIGN_BOUNDS, threshold=WIDEN_THRESHOLD
                )[0]
                widened_any = True
        if widened_any:
            print("  restarting optimisation with widened bounds", flush=True)
            attempt += 0
            continue

        max_spread = max(
            optimizer_summary[site][method]["spread"]["relative_cost_spread"]
            for site in sites
            for method in METHODS
        )
        if max_spread <= SEED_SPREAD_TOL:
            break
        current_idx = (
            BUDGET_LADDER.index((pop_size, generations))
            if (pop_size, generations) in BUDGET_LADDER
            else 0
        )
        if current_idx + 1 >= len(BUDGET_LADDER):
            raise RuntimeError(
                f"seed spread {max_spread:.4%} exceeds {SEED_SPREAD_TOL:.2%} "
                "at the largest budget"
            )
        pop_size, generations = BUDGET_LADDER[current_idx + 1]
        print(
            f"  seed cost spread {max_spread:.3%} exceeds "
            f"{SEED_SPREAD_TOL:.1%}; raising budget for all to "
            f"pop={pop_size}, gens={generations}",
            flush=True,
        )
        attempt += 1

    print("Checking that reference-relative regret is non-negative...", flush=True)
    min_regret = np.inf
    regret_checks = {}
    for site in sites:
        reg = regret_scen[site]
        all_designs = np.vstack([designs[site][m] for m in METHODS])
        lcoh_reg = evaluate_designs(all_designs, reg)["lcoh"]
        regrets = lcoh_reg - ref_costs[site][None, :]
        site_min = float(regrets.min())
        min_regret = min(min_regret, site_min)
        regret_checks[site] = {
            "min_regret_over_all_designs_eur_per_kg": site_min,
            "max_regret_of_minmax_design_eur_per_kg": float(regrets[-1].max()),
            "non_negative": bool(site_min >= -1e-7),
            "n_scenarios": int(reg.n),
        }
        if regrets.min() < -1e-7:
            raise RuntimeError(
                f"negative regret {regrets.min():.3e} for {site}; reference optima "
                "are not converged enough"
            )
    print(f"  minimum regret over all designs/scenarios: {min_regret:.6f}", flush=True)

    print("Tuning the engineering oversizing rule on the validation set...", flush=True)
    rule_info = {
        site: tune_oversizing_rule(
            site, designs[site]["nominal"], val_scen[site], None, base_hash
        )
        for site in sites
    }

    print("Evaluating all designs on the held-out 10,000-scenario test sets...", flush=True)
    summaries, test_arrays, samples, key_figure_data = evaluate_test_designs(
        sites, designs, single_year_by_site, rule_info, test_scen, val_scen
    )

    print("Scoring all designs on the 1,050-scenario validation sets...", flush=True)
    validation_summaries = score_validation_sets(
        sites, designs, single_year_by_site, rule_info, val_scen
    )

    print("Running penalty-price sensitivity...", flush=True)
    penalty_info = penalty_sensitivity(sites, pop_size, generations, base_hash)
    for site in sites:
        nominal_design = designs[site]["nominal"]
        central_res = evaluate_designs(
            nominal_design, central_scenario(site), backend="auto"
        )
        penalty_info[site]["12.0"] = {
            "lcoh_eur_per_kg": float(central_res["lcoh"][0, 0]),
            "served_fraction": float(central_res["served_fraction"][0, 0]),
            "design": design_dict(nominal_design),
            "optimiser_best_cost": float(optimizer_summary[site]["nominal"]["best_cost"]),
        }
        penalty_info[site] = dict(
            sorted(penalty_info[site].items(), key=lambda item: float(item[0]))
        )

    print("Collecting tail-convergence table from checkpoints...", flush=True)
    tail_convergence = {
        site: tail_convergence_study(
            site, opt_scen[site], val_scen[site], pop_size, generations, base_hash
        )
        for site in sites
    }

    print("Computing Sobol indices of LCOH for the expected-cost design...", flush=True)
    sobol_by_site = {}
    for site in sites:
        t0 = time.time()
        sobol_by_site[site] = lcoh_sobol_for_design(site, designs[site]["expected"])
        print(f"  {site} Sobol done in {time.time() - t0:.1f} s", flush=True)

    np.savez_compressed(
        RESULTS / "test_lcoh_samples.npz",
        **{
            f"{site}__{method}": samples[site][i].astype(np.float32)
            for site in sites
            for i, method in enumerate(EVAL_METHODS)
        },
    )
    averaged_check = {
        site: {
            "typical_year": int(typical_year(site)),
            "averaging_effect": summaries[site]["averaging_effect"],
        }
        for site in sites
    }
    payload = {
        "meta": {
            "costs": "All cost numbers are ILLUSTRATIVE assumptions, not a forecast.",
            "dispatch_backend_used": backend,
            "penalty_eur_per_kg": 12.0,
            "base_demand_kg_per_h": 200.0,
            "design_variable_bounds": {
                name: [float(DESIGN_BOUNDS[i, 0]), float(DESIGN_BOUNDS[i, 1])]
                for i, name in enumerate(DESIGN_NAMES)
            },
            "base_cost_model": {
                "pv_capex_eur_per_kw": 650.0,
                "wind_capex_eur_per_kw": 1200.0,
                "tank_capex_eur_per_kg": 400.0,
                "pv_om_fraction": 0.015,
                "wind_om_fraction": 0.020,
                "battery_om_fraction": 0.015,
                "electrolyser_om_fraction": 0.030,
                "tank_om_fraction": 0.010,
            },
            "scenario_design": {
                "optimisation_set": {
                    "n": N_OPT,
                    "seed": OPT_SEED,
                    "years": "2010-2016",
                    "sampler": "Latin hypercube, balanced 150 per year",
                },
                "validation_set": {
                    "n": N_VAL,
                    "seed": VAL_SEED,
                    "years": "2010-2016",
                    "sampler": "Latin hypercube, balanced 150 per year",
                },
                "test_set": {
                    "n": N_TEST,
                    "seed": TEST_SEED,
                    "years": "2017-2019",
                    "sampler": "Latin hypercube",
                },
                "regret_set": {
                    "n": N_REGRET,
                    "seed": REGRET_SEED,
                    "years": "2010-2016",
                    "sampler": "Latin hypercube, balanced 10 per year",
                },
                "cvar": "mean of worst ceil(0.1*S) scenarios; alpha=0.90",
                "paired_comparisons": "common random numbers on each site test set; "
                "bootstrap 500 resamples for CVaR difference",
                "typical_year_rule": load_metadata().get("typical_year_rule"),
                "typical_years": {site: int(typical_year(site)) for site in sites},
            },
            "optimizer": {
                "algorithm": "differential evolution current-to-best/1/bin",
                "budget_candidates_validation": BUDGET_CANDIDATES,
                "validation_convergence_check": pilot,
                "main_population": pop_size,
                "main_generations": generations,
                "main_seeds": MAIN_SEEDS,
                "reference_seeds": REF_SEEDS,
                "penalty_seeds": PENALTY_SEEDS,
                "local_polishing": (
                    f"bounded Nelder-Mead simplex in normalised coordinates after DE, "
                    f"same maxfev={NM_MAXFEV} for every criterion"
                ),
                "nelder_mead_maxfev": NM_MAXFEV,
                "seed_spread_tolerance_relative": SEED_SPREAD_TOL,
                "seed_spread_max_relative": float(max_spread),
                "budget_escalations": int(attempt),
                "bound_widening_threshold_fraction": WIDEN_THRESHOLD,
                "bound_widening_events": [],
                "equal_candidate_evaluations_for_main_methods": True,
                "evaluation_budget_note": (
                    "All five main criteria use the same population, generation count, "
                    "seed count, initial Latin-hypercube sampling, Nelder-Mead limit and "
                    "bounded box. Annual dispatch evaluations differ by scenario-set "
                    f"size: nominal and averaged-year use 1 scenario, expected-cost and "
                    f"CVaR-90 use {N_OPT}, min-max regret uses {N_REGRET}."
                ),
                "reference_optimisation": {
                    "population": pop_size,
                    "generations": generations,
                    "seeds": REF_SEEDS,
                    "scenarios_per_site": N_REGRET,
                    "regret_rule": (
                        f"every reported design is evaluated on the {N_REGRET} regret "
                        "scenarios against the best cost found by separate reference runs; "
                        "negative regret raises an error"
                    ),
                },
            },
            "single_year_luck": {
                "years": list(OPTIMISATION_YEARS),
                "note": (
                    "Nominal design optimised separately for each real calendar year "
                    "2010-2016 with central inputs, then evaluated on the 2017-2019 "
                    "test scenarios."
                ),
            },
            "tail_convergence": {
                "note": (
                    "CVaR-90 design optimised on the first n scenarios of the "
                    "optimisation set and evaluated on the separate 1,050-scenario "
                    "validation set."
                ),
                "sites": tail_convergence,
            },
            "weather": {
                "source": "Open-Meteo Historical Weather API (ERA5 reanalysis), CC BY 4.0",
                "metadata": load_metadata(),
            },
            "uncertainties": uncertainty_table(),
            "averaged_year_vs_typical_year": averaged_check,
            "key_figure": key_figure_data,
            "min_regret_over_designs": float(min_regret),
        },
        "sites": {
            site: {
                "label": SITE_LABELS[site],
                "typical_year": int(typical_year(site)),
                "optimizer": optimizer_summary[site],
                "rule": rule_info[site],
                "test": summaries[site],
                "validation": validation_summaries[site],
                "single_year_luck": {
                    "years": single_year_by_site[site]["years"],
                    "per_year_optimisation": single_year_by_site[site]["per_year"],
                    "test": single_year_by_site[site]["test"],
                },
                "penalty_sensitivity": penalty_info[site],
                "sobol": sobol_by_site[site],
                "reference_scenario_costs": ref_costs[site].tolist(),
                "regret_check": regret_checks[site],
            }
            for site in sites
        },
    }
    json_save(RESULTS / "design_results.json", payload)

    print("Rendering figures...", flush=True)
    make_key_figure(key_figure_data)
    make_cumulative_figure(test_arrays)
    make_sensitivity_figure(sobol_by_site)
    make_tradeoff_figure(summaries)
    print(
        "Wrote docs/img/extra_cost.png, lcoh_distributions.png, "
        "sensitivity_bars.png, robustness_tradeoff.png",
        flush=True,
    )
    for site in sites:
        nominal = summaries[site]["nominal"]["lcoh"]
        expected = summaries[site]["expected"]["lcoh"]
        cvar = summaries[site]["cvar90"]["lcoh"]
        avg = summaries[site]["averaged_year"]["lcoh"]
        print(
            f"{site}: nominal mean {nominal['mean']:.4f}, averaged-year {avg['mean']:.4f}, "
            f"expected {expected['mean']:.4f}, CVaR90 mean {cvar['mean']:.4f}; "
            f"nominal CVaR90 {nominal['cvar90']:.4f}, "
            f"CVaR90-design {cvar['cvar90']:.4f}",
            flush=True,
        )
    print(f"Total design example time: {time.time() - t_start:.1f} s", flush=True)


if __name__ == "__main__":
    main()
