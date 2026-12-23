"""Sensitivity analysis: Sobol indices, Morris screening and bootstrapping.

References
----------
Sobol, I. M. (2001). Global sensitivity indices for nonlinear mathematical
models and their Monte Carlo estimates. Mathematics and Computers in
Simulation, 55(1-3), 271-280. https://doi.org/10.1016/S0378-4754(00)00270-6

Saltelli, A., Annoni, P., Azzini, I., Campolongo, F., Ratto, M., & Tarantola, S.
(2010). Variance based sensitivity analysis of model output. Design and
estimator for the total sensitivity index. Computer Physics Communications,
181(2), 259-270. https://doi.org/10.1016/j.cpc.2009.09.018

Jansen, M. J. W. (1999). Analysis of variance designs for model output.
Computer Physics Communications, 117(1-2), 35-43.
https://doi.org/10.1016/S0010-4655(98)00154-4

Morris, M. D. (1991). Factorial sampling plans for preliminary computational
experiments. Technometrics, 33(2), 161-174.
https://doi.org/10.1080/00401706.1991.10484804

Ishigami, T., & Homma, T. (1990). An importance quantification technique in
uncertainty analysis for computer models. Proceedings of the First
International Symposium on Uncertainty Modeling and Analysis, 398-403.
https://doi.org/10.1109/ISUMA.1990.151285
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
from scipy.stats import qmc


def ishigami(x: np.ndarray) -> np.ndarray:
    """Ishigami test function, with x in [-pi, pi]^3."""
    x_arr = np.asarray(x, dtype=float)
    if x_arr.shape[-1] != 3:
        raise ValueError("Ishigami function needs three inputs")
    x1, x2, x3 = x_arr[..., 0], x_arr[..., 1], x_arr[..., 2]
    return np.sin(x1) + 7.0 * np.sin(x2) ** 2 + 0.1 * x3**4 * np.sin(x1)


def ishigami_analytical(a: float = 7.0, b: float = 0.1) -> dict[str, float]:
    """Closed-form mean, variance and Sobol indices of the Ishigami function."""
    pi = np.pi
    var1 = 0.5 * (1.0 + b * pi**4 / 5.0) ** 2
    var2 = a**2 / 8.0
    var13 = 8.0 * b**2 * pi**8 / 225.0
    total = 0.5 + a**2 / 8.0 + b * pi**4 / 5.0 + b**2 * pi**8 / 18.0
    return {
        "mean": a / 2.0,
        "variance": float(total),
        "S1": float(var1 / total),
        "S2": float(var2 / total),
        "S3": 0.0,
        "ST1": float((var1 + var13) / total),
        "ST2": float(var2 / total),
        "ST3": float(var13 / total),
        "S13": float(var13 / total),
    }


def sobol_g(x: np.ndarray, a: Sequence[float] = (0.0, 0.5, 3.0, 9.0, 99.0)) -> np.ndarray:
    """Sobol g-function on the unit hypercube."""
    x_arr = np.asarray(x, dtype=float)
    a_arr = np.asarray(a, dtype=float)
    if x_arr.shape[-1] != len(a_arr):
        raise ValueError("number of columns must match len(a)")
    factors = (np.abs(4.0 * x_arr - 2.0) + a_arr) / (1.0 + a_arr)
    return np.prod(factors, axis=-1)


def sobol_g_analytical(a: Sequence[float] = (0.0, 0.5, 3.0, 9.0, 99.0)) -> dict[str, object]:
    """Closed-form mean, variance and Sobol indices of the Sobol g-function."""
    a_arr = np.asarray(a, dtype=float)
    var_i = 1.0 / (3.0 * (1.0 + a_arr) ** 2)
    total = float(np.prod(1.0 + var_i) - 1.0)
    s1 = var_i / total
    st = var_i * np.prod(1.0 + var_i) / (1.0 + var_i) / total
    return {
        "mean": 1.0,
        "variance": total,
        "variance_components": var_i.tolist(),
        "S1": s1.tolist(),
        "ST": st.tolist(),
    }


def _sobol_components(
    f_a: np.ndarray, f_b: np.ndarray, f_ab: Sequence[np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Saltelli/Jansen first-order and total indices from model outputs."""
    variance = float(np.var(f_a, ddof=1))
    if variance <= 0.0:
        raise ValueError("model output has zero variance")
    first = np.empty(len(f_ab))
    total = np.empty(len(f_ab))
    for i, fab in enumerate(f_ab):
        first[i] = float(np.mean(f_b * (fab - f_a)) / variance)
        total[i] = float(np.mean((f_a - fab) ** 2) / (2.0 * variance))
    # Guard against tiny negative first-order estimates from Monte Carlo noise.
    return np.maximum(first, 0.0), total


def sobol_indices_from_outputs(
    f_a: np.ndarray, f_b: np.ndarray, f_ab: Sequence[np.ndarray]
) -> dict[str, np.ndarray]:
    """First-order and total Sobol indices from precomputed Saltelli outputs.

    ``f_ab[i]`` must be the output at the mixed point A with column i taken
    from B, matching the convention of :func:`sobol_indices`.
    """
    first, total = _sobol_components(
        np.asarray(f_a, dtype=float), np.asarray(f_b, dtype=float),
        [np.asarray(arr, dtype=float) for arr in f_ab],
    )
    variance = float(np.var(np.asarray(f_a, dtype=float), ddof=1))
    return {"S1": first, "ST": total, "variance": np.array(variance)}


def sobol_indices(
    func: Callable[[np.ndarray], np.ndarray],
    dim: int,
    n_base: int,
    seed: int = 0,
    bounds: tuple[float, float] = (0.0, 1.0),
) -> dict[str, np.ndarray]:
    """Estimate first-order and total Sobol indices with Saltelli sampling.

    The design uses two independent QMC base matrices A and B of size
    ``n_base x dim`` and ``dim`` mixed matrices AB_i. First-order indices use
    the Saltelli et al. (2010) estimator and total indices use the Jansen
    (1999) estimator. Total model evaluations are ``n_base * (dim + 2)``.
    """
    low, high = bounds
    engine = qmc.Sobol(d=2 * dim, scramble=True, seed=seed)
    base = engine.random(n_base)
    u_a = base[:, :dim]
    u_b = base[:, dim:]
    x_a = low + (high - low) * u_a
    x_b = low + (high - low) * u_b
    f_a = np.asarray(func(x_a), dtype=float)
    f_b = np.asarray(func(x_b), dtype=float)
    f_ab: list[np.ndarray] = []
    for i in range(dim):
        # A with column i taken from B; shares column i with B and all other
        # columns with A.
        x_mix_phys = x_a.copy()
        x_mix_phys[:, i] = x_b[:, i]
        f_ab.append(np.asarray(func(x_mix_phys), dtype=float))
    first, total = _sobol_components(f_a, f_b, f_ab)
    return {
        "S1": first,
        "ST": total,
        "variance": np.array(np.var(f_a, ddof=1)),
        "n_evaluations": np.array(n_base * (dim + 2)),
    }


def bootstrap_sobol_ci(
    func: Callable[[np.ndarray], np.ndarray],
    dim: int,
    n_base: int,
    seed: int = 0,
    bounds: tuple[float, float] = (0.0, 1.0),
    n_bootstrap: int = 200,
    alpha: float = 0.05,
) -> dict[str, np.ndarray]:
    """Sobol indices with percentile bootstrap confidence intervals.

    The bootstrap resamples the ``n_base`` rows of the Saltelli design, so the
    model is evaluated only once per design point.
    """
    low, high = bounds
    engine = qmc.Sobol(d=2 * dim, scramble=True, seed=seed)
    base = engine.random(n_base)
    u_a = base[:, :dim]
    u_b = base[:, dim:]
    x_a = low + (high - low) * u_a
    x_b = low + (high - low) * u_b
    f_a = np.asarray(func(x_a), dtype=float)
    f_b = np.asarray(func(x_b), dtype=float)
    f_ab = []
    for i in range(dim):
        x_mix_phys = x_a.copy()
        x_mix_phys[:, i] = x_b[:, i]
        f_ab.append(np.asarray(func(x_mix_phys), dtype=float))
    point_first, point_total = _sobol_components(f_a, f_b, f_ab)

    rng = np.random.default_rng(seed + 991)
    boot_first = np.empty((n_bootstrap, dim))
    boot_total = np.empty((n_bootstrap, dim))
    for b in range(n_bootstrap):
        idx = rng.integers(0, n_base, size=n_base)
        fa_b, fb_b = f_a[idx], f_b[idx]
        fab_b = [arr[idx] for arr in f_ab]
        boot_first[b], boot_total[b] = _sobol_components(fa_b, fb_b, fab_b)
    lo_q, hi_q = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {
        "S1": point_first,
        "ST": point_total,
        "S1_low": np.percentile(boot_first, lo_q, axis=0),
        "S1_high": np.percentile(boot_first, hi_q, axis=0),
        "ST_low": np.percentile(boot_total, lo_q, axis=0),
        "ST_high": np.percentile(boot_total, hi_q, axis=0),
    }


def morris_screening(
    func: Callable[[np.ndarray], np.ndarray],
    dim: int,
    n_trajectories: int = 20,
    num_levels: int = 4,
    seed: int = 0,
    bounds: tuple[float, float] = (0.0, 1.0),
) -> dict[str, np.ndarray]:
    """Morris elementary-effects screening on a grid.

    ``num_levels`` must be even. Each trajectory changes one factor at a time
    by ``delta = p / (2 * (p - 1))`` in unit coordinates. Returns mean (``mu``),
    mean absolute (``mu_star``) and standard deviation (``sigma``) of the
    elementary effects.
    """
    if num_levels % 2 != 0 or num_levels < 2:
        raise ValueError("num_levels must be an even integer >= 2")
    p = int(num_levels)
    delta = p / (2.0 * (p - 1.0))
    grid = np.linspace(0.0, 1.0, p)
    rng = np.random.default_rng(seed)
    ee = np.empty((n_trajectories, dim))
    for traj in range(n_trajectories):
        x = rng.choice(grid, size=dim)
        order = rng.permutation(dim)
        for factor in order:
            if x[factor] <= 0.5:
                x_next = x.copy()
                x_next[factor] = x[factor] + delta
            else:
                x_next = x.copy()
                x_next[factor] = x[factor] - delta
            low, high = bounds
            x_phys = low + (high - low) * x
            x_next_phys = low + (high - low) * x_next
            f0 = float(np.asarray(func(x_phys[None, :]))[0])
            f1 = float(np.asarray(func(x_next_phys[None, :]))[0])
            step = x_next[factor] - x[factor]
            ee[traj, factor] = (f1 - f0) / step
            x = x_next
    mu = np.mean(ee, axis=0)
    mu_star = np.mean(np.abs(ee), axis=0)
    sigma = np.std(ee, axis=0, ddof=1) if n_trajectories > 1 else np.zeros(dim)
    return {"mu": mu, "mu_star": mu_star, "sigma": sigma, "elementary_effects": ee}
