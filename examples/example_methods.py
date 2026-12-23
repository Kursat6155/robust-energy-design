"""Validate sampling, sensitivity and surrogate methods against analytic references.

Writes results/sampling.json, results/sensitivity.json, results/surrogate.json,
results/sampling_convergence.csv and docs/img/methods.png.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from robustdesign.sampling import (
    convergence_study,
    gaussian_copula,
    lognormal,
    normal_truncated,
    sample_marginals,
    triangular,
    uniform,
)
from robustdesign.sensitivity import (
    bootstrap_sobol_ci,
    ishigami,
    ishigami_analytical,
    morris_screening,
    sobol_g,
    sobol_g_analytical,
    sobol_indices,
)
from robustdesign.surrogate import (
    GaussianProcess,
    PolynomialChaos,
    QuadraticResponseSurface,
    evaluate_surrogate,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
IMAGES = ROOT / "docs" / "img"

COLOURS = {
    "monte_carlo": "#D55E00",
    "lhs": "#009E73",
    "sobol": "#0072B2",
    "QRS": "#E69F00",
    "PCE": "#0072B2",
    "GP": "#CC79A7",
}


def json_save(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def validate_sampling() -> dict:
    rng = np.random.default_rng(0)
    marginal_checks = {}
    marginals = {
        "uniform": uniform(-2.0, 4.0),
        "triangular": triangular(1.0, 2.0, 5.0),
        "normal_truncated": normal_truncated(10.0, 2.0, 6.0, 14.0),
        "lognormal": lognormal(0.0, 0.5),
    }
    for name, marginal in marginals.items():
        sample = marginal.ppf(rng.random(40_000))
        marginal_checks[name] = {
            "analytic_mean": float(marginal.mean),
            "sample_mean": float(sample.mean()),
            "analytic_variance": float(marginal.variance),
            "sample_variance": float(sample.var(ddof=1)),
            "analytic_min": float(marginal.params[0]) if name == "uniform" else None,
            "sample_min": float(sample.min()),
            "sample_max": float(sample.max()),
        }

    corr = np.array([[1.0, 0.7], [0.7, 1.0]])
    u = rng.random((20_000, 2))
    correlated = gaussian_copula(u, corr)
    from scipy.stats import spearmanr

    rho = float(spearmanr(correlated[:, 0], correlated[:, 1]).statistic)
    expected_rho = float((6.0 / np.pi) * np.arcsin(0.7 / 2.0))

    # Convergence of the mean estimate for f(x)=prod_i (|4x_i-2|+a_i)/(1+a_i),
    # whose exact mean is 1 for any a.
    a = [0.0, 0.5, 3.0]

    def func(x):
        return sobol_g(x, a)

    sizes = [16, 64, 256, 1024, 4096]
    convergence = convergence_study(
        func, reference_mean=1.0, dim=3, sizes=sizes, repeats=24, seed=2026
    )
    slopes = {}
    for sampler, values in convergence.items():
        log_n = np.log(np.asarray(sizes, dtype=float))
        log_rmse = np.log(np.asarray(values["rmse"], dtype=float))
        slopes[sampler] = float(np.polyfit(log_n, log_rmse, 1)[0])

    # Write CSV with exact convergence values.
    with (RESULTS / "sampling_convergence.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sampler", "n", "rmse_mean_estimate", "abs_bias"])
        for sampler, values in convergence.items():
            for n, rmse, bias in zip(sizes, values["rmse"], values["abs_bias"]):
                writer.writerow([sampler, n, repr(rmse), repr(bias)])

    return {
        "marginal_checks": marginal_checks,
        "copula": {
            "normal_score_correlation": 0.7,
            "expected_spearman": expected_rho,
            "sample_spearman": rho,
        },
        "convergence": {
            "function": "sobol_g with a=[0, 0.5, 3], exact mean 1",
            "sizes": sizes,
            "repeats": 24,
            "results": convergence,
            "fitted_log_log_slopes": slopes,
        },
    }


def validate_sensitivity() -> dict:
    pi = np.pi
    ref_ish = ishigami_analytical()
    ish = sobol_indices(ishigami, dim=3, n_base=8192, seed=21, bounds=(-pi, pi))
    ish_ci = bootstrap_sobol_ci(
        ishigami, dim=3, n_base=4096, seed=21, bounds=(-pi, pi), n_bootstrap=200
    )
    a = [0.0, 0.5, 3.0, 9.0, 99.0]
    ref_g = sobol_g_analytical(a)

    def gfunc(x):
        return sobol_g(x, a)

    gres = sobol_indices(gfunc, dim=5, n_base=8192, seed=5)
    g_ci = bootstrap_sobol_ci(gfunc, dim=5, n_base=4096, seed=5, n_bootstrap=200)
    morris = morris_screening(
        ishigami, dim=3, n_trajectories=50, num_levels=4, seed=4, bounds=(-pi, pi)
    )
    return {
        "ishigami": {
            "analytical": ref_ish,
            "saltelli_jansen_estimator": {
                "n_base": 8192,
                "S1": ish["S1"].tolist(),
                "ST": ish["ST"].tolist(),
                "variance": float(ish["variance"]),
                "n_evaluations": int(ish["n_evaluations"]),
            },
            "bootstrap_ci": {
                "n_base": 4096,
                "n_bootstrap": 200,
                "alpha": 0.05,
                "S1": ish_ci["S1"].tolist(),
                "S1_low": ish_ci["S1_low"].tolist(),
                "S1_high": ish_ci["S1_high"].tolist(),
                "ST": ish_ci["ST"].tolist(),
                "ST_low": ish_ci["ST_low"].tolist(),
                "ST_high": ish_ci["ST_high"].tolist(),
            },
            "morris": {
                "n_trajectories": 50,
                "num_levels": 4,
                "mu": morris["mu"].tolist(),
                "mu_star": morris["mu_star"].tolist(),
                "sigma": morris["sigma"].tolist(),
            },
        },
        "sobol_g": {
            "a": a,
            "analytical": ref_g,
            "saltelli_jansen_estimator": {
                "n_base": 8192,
                "S1": gres["S1"].tolist(),
                "ST": gres["ST"].tolist(),
                "variance": float(gres["variance"]),
                "n_evaluations": int(gres["n_evaluations"]),
            },
            "bootstrap_ci": {
                "n_base": 4096,
                "n_bootstrap": 200,
                "alpha": 0.05,
                "S1": g_ci["S1"].tolist(),
                "S1_low": g_ci["S1_low"].tolist(),
                "S1_high": g_ci["S1_high"].tolist(),
                "ST": g_ci["ST"].tolist(),
                "ST_low": g_ci["ST_low"].tolist(),
                "ST_high": g_ci["ST_high"].tolist(),
            },
        },
    }


def validate_surrogates() -> tuple[dict, dict]:
    pi = np.pi
    marginals = [uniform(-pi, pi)] * 3
    # Common training set for a fair held-out error comparison.
    x_train = sample_marginals(200, marginals, sampler="lhs", seed=31)
    x_test = np.random.default_rng(32).uniform(-pi, pi, size=(400, 3))
    y_train = ishigami(x_train)
    y_test = ishigami(x_test)
    comparison = {}
    for name, model in [
        ("QRS", QuadraticResponseSurface(dim=3)),
        ("PCE", PolynomialChaos(degree=7, marginals=marginals)),
        ("GP", GaussianProcess()),
    ]:
        metrics = evaluate_surrogate(model, x_train, y_train, x_test, y_test)
        comparison[name] = {"n_train": 200, "n_test": 400, **metrics}

    # Larger PCE fit to compare coefficient-based Sobol indices with sampling.
    x_pce_train = sample_marginals(2048, marginals, sampler="sobol", seed=33)
    x_pce_test = sample_marginals(512, marginals, sampler="sobol", seed=34)
    pce = PolynomialChaos(degree=9, marginals=marginals)
    pce_metrics = evaluate_surrogate(pce, x_pce_train, ishigami(x_pce_train),
                                     x_pce_test, ishigami(x_pce_test))
    pce_indices = pce.sobol_indices()
    sampling = sobol_indices(ishigami, dim=3, n_base=8192, seed=35, bounds=(-pi, pi))
    ref = ishigami_analytical()
    a = [0.0, 0.5, 3.0]
    g_marg = [uniform(0, 1)] * 3
    xg_train = sample_marginals(2048, g_marg, sampler="sobol", seed=36)
    xg_test = sample_marginals(512, g_marg, sampler="sobol", seed=37)
    pce_g = PolynomialChaos(degree=10, marginals=g_marg)
    pce_g_metrics = evaluate_surrogate(
        pce_g, xg_train, sobol_g(xg_train, a), xg_test, sobol_g(xg_test, a)
    )
    gres = sobol_indices(lambda x: sobol_g(x, a), dim=3, n_base=8192, seed=38)

    payload = {
        "heldout_comparison_ishigami": {
            "training_sampler": "Latin hypercube",
            "x_train_seed": 31,
            "x_test_seed": 32,
            "models": comparison,
        },
        "pce_sobol_comparison_ishigami": {
            "pce_degree": 9,
            "n_train": 2048,
            "n_test": 512,
            "pce_metrics": pce_metrics,
            "pce_indices": {
                "S1": pce_indices["S1"].tolist(),
                "ST": pce_indices["ST"].tolist(),
                "variance": float(pce_indices["variance"]),
            },
            "sampling_estimator": {
                "n_base": 8192,
                "S1": sampling["S1"].tolist(),
                "ST": sampling["ST"].tolist(),
            },
            "analytical": {k: ref[k] for k in ("S1", "S2", "S3", "ST1", "ST2", "ST3", "variance")},
        },
        "pce_sobol_comparison_sobol_g": {
            "a": a,
            "pce_degree": 10,
            "n_train": 2048,
            "n_test": 512,
            "pce_metrics": pce_g_metrics,
            "pce_indices": {
                "S1": pce_g.sobol_indices()["S1"].tolist(),
                "ST": pce_g.sobol_indices()["ST"].tolist(),
                "variance": float(pce_g.sobol_indices()["variance"]),
            },
            "sampling_estimator": {
                "n_base": 8192,
                "S1": gres["S1"].tolist(),
                "ST": gres["ST"].tolist(),
            },
            "analytical": sobol_g_analytical(a),
        },
    }
    return payload, payload["heldout_comparison_ishigami"]


def make_methods_figure(sampling: dict, surrogate: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.5), dpi=120)
    ax = axes[0]
    sizes = np.asarray(sampling["convergence"]["sizes"], dtype=float)
    labels = {"monte_carlo": "Monte Carlo", "lhs": "Latin hypercube", "sobol": "Scrambled Sobol"}
    for name in ("monte_carlo", "lhs", "sobol"):
        rmse = np.asarray(sampling["convergence"]["results"][name]["rmse"])
        slope = sampling["convergence"]["fitted_log_log_slopes"][name]
        ax.loglog(sizes, rmse, "o-", color=COLOURS[name], lw=1.5, ms=4,
                  label=f"{labels[name]} (slope {slope:.2f})")
    ax.set_xlabel("Number of samples n", fontsize=8.5)
    ax.set_ylabel("RMSE of mean estimate", fontsize=8.5)
    ax.tick_params(labelsize=7.5)
    ax.set_title("(a) Mean-estimate convergence", loc="left", fontsize=9.5)
    ax.grid(True, which="both", alpha=0.25, lw=0.5)
    ax.legend(frameon=False, fontsize=6.8, loc="lower left")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    ax = axes[1]
    models = list(surrogate["models"].keys())
    rmse = [surrogate["models"][m]["rmse"] for m in models]
    positions = np.arange(len(models))
    bars = ax.bar(positions, rmse, color=[COLOURS[m] for m in models], width=0.58)
    ax.set_xticks(positions)
    ax.set_xticklabels([{"QRS": "Quadratic\nsurface", "PCE": "Polynomial\nchaos",
                         "GP": "Gaussian\nprocess"}[m] for m in models],
                       fontsize=7.5)
    ax.set_ylabel("Held-out RMSE (Ishigami)", fontsize=8.5)
    ax.tick_params(axis="y", labelsize=7.5)
    ax.set_title("(b) Surrogate test error (n_train = 200)", loc="left", fontsize=9.5)
    ymax = max(rmse)
    ax.set_ylim(0, ymax * 1.25)
    for bar, value in zip(bars, rmse):
        ax.text(bar.get_x() + bar.get_width() / 2, value + ymax * 0.03,
                f"{value:.2f}", ha="center", va="bottom", fontsize=7.2)
    ax.grid(True, axis="y", alpha=0.25, lw=0.5)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(IMAGES / "methods.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    IMAGES.mkdir(parents=True, exist_ok=True)
    sampling = validate_sampling()
    json_save(RESULTS / "sampling.json", sampling)
    print("sampling slopes:", sampling["convergence"]["fitted_log_log_slopes"])
    print("copula rho:", sampling["copula"]["sample_spearman"],
          "expected:", sampling["copula"]["expected_spearman"])

    sensitivity = validate_sensitivity()
    json_save(RESULTS / "sensitivity.json", sensitivity)
    ishigami_s1 = sensitivity["ishigami"]["saltelli_jansen_estimator"]["S1"]
    print("Ishigami S1 estimate:", np.round(ishigami_s1, 4))
    print("Ishigami analytic:", np.round([sensitivity["ishigami"]["analytical"]["S1"],
                                          sensitivity["ishigami"]["analytical"]["S2"],
                                          sensitivity["ishigami"]["analytical"]["S3"]], 4))

    surrogate, comparison = validate_surrogates()
    json_save(RESULTS / "surrogate.json", surrogate)
    for name, values in comparison["models"].items():
        print(f"{name}: RMSE={values['rmse']:.4f}, R2={values['r2']:.4f}")
    pce_metrics = surrogate["pce_sobol_comparison_ishigami"]["pce_metrics"]
    print("PCE test RMSE Ishigami:", pce_metrics["rmse"])
    print("PCE S1 vs sampling:", np.round(
        surrogate["pce_sobol_comparison_ishigami"]["pce_indices"]["S1"], 4),
        np.round(surrogate["pce_sobol_comparison_ishigami"]["sampling_estimator"]["S1"], 4))

    make_methods_figure(sampling, comparison)
    print("wrote docs/img/methods.png")


if __name__ == "__main__":
    main()
