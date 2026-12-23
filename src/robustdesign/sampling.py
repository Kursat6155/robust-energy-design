"""Sampling methods, marginal distributions and rank correlation.

The module provides three samplers on the unit hypercube (Monte Carlo, Latin
hypercube and scrambled Sobol) and maps unit samples to physical values through
inverse marginal cumulative distribution functions. A Gaussian copula produces
rank correlation between inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

import numpy as np
from scipy import stats
from scipy.stats import qmc

_EPS = 1e-12


@dataclass(frozen=True)
class Marginal:
    """A one-dimensional probability distribution defined by its CDF and PPF."""

    kind: str
    params: tuple[float, ...]

    def cdf(self, x: np.ndarray | float) -> np.ndarray:
        """Cumulative distribution function."""
        x_arr = np.asarray(x, dtype=float)
        if self.kind == "uniform":
            low, high = self.params
            return np.clip((x_arr - low) / (high - low), 0.0, 1.0)
        if self.kind == "triangular":
            low, mode, high = self.params
            return stats.triang.cdf(x_arr, c=(mode - low) / (high - low), loc=low, scale=high - low)
        if self.kind == "normal_truncated":
            mean, sd, low, high = self.params
            a, b = (low - mean) / sd, (high - mean) / sd
            return stats.truncnorm.cdf(x_arr, a, b, loc=mean, scale=sd)
        if self.kind == "lognormal":
            mu, sigma = self.params
            return stats.lognorm.cdf(x_arr, s=sigma, scale=np.exp(mu))
        raise ValueError(f"unknown marginal kind: {self.kind}")

    def ppf(self, u: np.ndarray | float) -> np.ndarray:
        """Inverse cumulative distribution function (quantile function)."""
        u_arr = np.clip(np.asarray(u, dtype=float), _EPS, 1.0 - _EPS)
        if self.kind == "uniform":
            low, high = self.params
            return low + (high - low) * u_arr
        if self.kind == "triangular":
            low, mode, high = self.params
            return stats.triang.ppf(u_arr, c=(mode - low) / (high - low), loc=low, scale=high - low)
        if self.kind == "normal_truncated":
            mean, sd, low, high = self.params
            a, b = (low - mean) / sd, (high - mean) / sd
            return stats.truncnorm.ppf(u_arr, a, b, loc=mean, scale=sd)
        if self.kind == "lognormal":
            mu, sigma = self.params
            return stats.lognorm.ppf(u_arr, s=sigma, scale=np.exp(mu))
        raise ValueError(f"unknown marginal kind: {self.kind}")

    @property
    def mean(self) -> float:
        """Analytic mean of the marginal."""
        if self.kind == "uniform":
            low, high = self.params
            return 0.5 * (low + high)
        if self.kind == "triangular":
            low, mode, high = self.params
            return (low + mode + high) / 3.0
        if self.kind == "normal_truncated":
            mean, sd, low, high = self.params
            a, b = (low - mean) / sd, (high - mean) / sd
            return float(stats.truncnorm.mean(a, b, loc=mean, scale=sd))
        if self.kind == "lognormal":
            mu, sigma = self.params
            return float(np.exp(mu + 0.5 * sigma * sigma))
        raise ValueError(f"unknown marginal kind: {self.kind}")

    @property
    def variance(self) -> float:
        """Analytic variance of the marginal."""
        if self.kind == "uniform":
            low, high = self.params
            return (high - low) ** 2 / 12.0
        if self.kind == "triangular":
            low, mode, high = self.params
            return (low**2 + mode**2 + high**2 - low * mode - low * high - mode * high) / 18.0
        if self.kind == "normal_truncated":
            mean, sd, low, high = self.params
            a, b = (low - mean) / sd, (high - mean) / sd
            return float(stats.truncnorm.var(a, b, loc=mean, scale=sd))
        if self.kind == "lognormal":
            mu, sigma = self.params
            return float((np.exp(sigma * sigma) - 1.0) * np.exp(2 * mu + sigma * sigma))
        raise ValueError(f"unknown marginal kind: {self.kind}")


def uniform(low: float, high: float) -> Marginal:
    """Uniform distribution on [low, high]."""
    if not high > low:
        raise ValueError("high must be greater than low")
    return Marginal("uniform", (float(low), float(high)))


def triangular(low: float, mode: float, high: float) -> Marginal:
    """Triangular distribution on [low, high] with mode ``mode``."""
    if not (low < high and low <= mode <= high):
        raise ValueError("require low < high and low <= mode <= high")
    return Marginal("triangular", (float(low), float(mode), float(high)))


def normal_truncated(mean: float, sd: float, low: float, high: float) -> Marginal:
    """Normal distribution truncated to [low, high]."""
    if not (sd > 0 and low < high and low <= mean <= high):
        raise ValueError("require sd > 0, low < high, and low <= mean <= high")
    return Marginal("normal_truncated", (float(mean), float(sd), float(low), float(high)))


def lognormal(mu_log: float, sigma_log: float) -> Marginal:
    """Lognormal distribution where ``log(X) ~ Normal(mu_log, sigma_log**2)``."""
    if not sigma_log > 0:
        raise ValueError("sigma_log must be positive")
    return Marginal("lognormal", (float(mu_log), float(sigma_log)))


def _unit_samples(sampler: str, n: int, d: int, seed: int) -> np.ndarray:
    """Draw n unit-cube samples of dimension d."""
    if n < 1 or d < 1:
        raise ValueError("n and d must be positive")
    if sampler == "monte_carlo":
        rng = np.random.default_rng(seed)
        return rng.random((n, d))
    if sampler == "lhs":
        engine = qmc.LatinHypercube(d=d, seed=seed)
        return engine.random(n)
    if sampler == "sobol":
        engine = qmc.Sobol(d=d, scramble=True, seed=seed)
        return engine.random(n)
    raise ValueError(f"unknown sampler: {sampler}")


def gaussian_copula(u: np.ndarray, corr: np.ndarray) -> np.ndarray:
    """Map independent unit samples to a Gaussian copula with correlation ``corr``.

    ``corr`` is the correlation matrix in normal-score space. The resulting
    Spearman rank correlation is approximately ``(6/pi) * arcsin(r / 2)``.
    """
    u_arr = np.asarray(u, dtype=float)
    if u_arr.ndim != 2:
        raise ValueError("u must be a 2-D array")
    corr_arr = np.asarray(corr, dtype=float)
    d = u_arr.shape[1]
    if corr_arr.shape != (d, d):
        raise ValueError("corr shape must match number of columns of u")
    if not np.allclose(corr_arr, corr_arr.T, atol=1e-12):
        raise ValueError("corr must be symmetric")
    eigvals = np.linalg.eigvalsh(corr_arr)
    if np.min(eigvals) < -1e-10:
        raise ValueError("corr must be positive semi-definite")
    chol = np.linalg.cholesky(corr_arr + 1e-12 * np.eye(d))
    z = stats.norm.ppf(np.clip(u_arr, _EPS, 1.0 - _EPS))
    z_corr = z @ chol.T
    return stats.norm.cdf(z_corr)


def sample_marginals(
    n: int,
    marginals: Sequence[Marginal],
    sampler: str = "monte_carlo",
    corr: np.ndarray | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Sample physical input values with one of the three samplers.

    Parameters
    ----------
    n : int
        Number of samples.
    marginals : sequence of Marginal
        One marginal for each dimension.
    sampler : {"monte_carlo", "lhs", "sobol"}
        Unit-cube sampler.
    corr : ndarray, optional
        Correlation matrix in normal-score space for a Gaussian copula.
    seed : int
        Seed for reproducible sampling.
    """
    d = len(marginals)
    if d == 0:
        raise ValueError("at least one marginal is required")
    u = _unit_samples(sampler, n, d, seed)
    u = np.clip(u, _EPS, 1.0 - _EPS)
    if corr is not None:
        u = np.clip(gaussian_copula(u, corr), _EPS, 1.0 - _EPS)
    out = np.empty((n, d), dtype=float)
    for j, marginal in enumerate(marginals):
        out[:, j] = marginal.ppf(u[:, j])
    return out


def convergence_study(
    func: Callable[[np.ndarray], np.ndarray],
    reference_mean: float,
    dim: int,
    sizes: Iterable[int],
    samplers: Sequence[str] = ("monte_carlo", "lhs", "sobol"),
    repeats: int = 20,
    seed: int = 0,
) -> dict[str, dict[str, list[float]]]:
    """Measure convergence of the sample mean of ``func`` for each sampler.

    Each sampler is run with ``repeats`` independent seeds for every sample size.
    Returns root-mean-square error and absolute bias of the mean estimate.
    """
    size_list = [int(s) for s in sizes]
    out: dict[str, dict[str, list[float]]] = {}
    for sampler_index, sampler in enumerate(samplers):
        rmse_values: list[float] = []
        bias_values: list[float] = []
        for size in size_list:
            estimates = np.empty(repeats)
            for rep in range(repeats):
                s = seed + 100_003 * sampler_index + 10_007 * rep + 97 * size
                x = _unit_samples(sampler, size, dim, s)
                values = np.asarray(func(x), dtype=float)
                estimates[rep] = float(np.mean(values))
            err = estimates - reference_mean
            rmse_values.append(float(np.sqrt(np.mean(err**2))))
            bias_values.append(float(np.abs(np.mean(err))))
        out[sampler] = {"rmse": rmse_values, "abs_bias": bias_values}
    return out
