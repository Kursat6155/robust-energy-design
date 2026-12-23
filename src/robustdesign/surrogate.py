"""Surrogate models: polynomial chaos, quadratic response surface and a small GP.

The polynomial chaos expansion uses orthonormal Legendre polynomials on
``[-1, 1]``. Inputs with arbitrary independent marginals are first mapped to
uniform values through their cumulative distribution function, then to
``[-1, 1]``. This is the standard inverse-CDF isoprobabilistic transform.
"""

from __future__ import annotations

from itertools import combinations_with_replacement
from typing import Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import eval_legendre

from .sampling import Marginal


def _multi_indices(dim: int, degree: int) -> list[tuple[int, ...]]:
    """All multi-indices with total degree <= ``degree`` (constant first)."""
    indices: list[tuple[int, ...]] = []
    for total in range(degree + 1):
        for combo in combinations_with_replacement(range(dim), total):
            alpha = [0] * dim
            for idx in combo:
                alpha[idx] += 1
            indices.append(tuple(alpha))
    return indices


def _normalised_legendre(alpha: tuple[int, ...], t: np.ndarray) -> np.ndarray:
    """Evaluate a product of orthonormal univariate Legendre polynomials."""
    values = np.ones(t.shape[0])
    for j, power in enumerate(alpha):
        if power == 0:
            continue
        values *= np.sqrt(2.0 * power + 1.0) * eval_legendre(power, t[:, j])
    return values


class PolynomialChaos:
    """Total-degree polynomial chaos expansion with orthonormal Legendre basis."""

    def __init__(self, degree: int = 3, marginals: Sequence[Marginal] | None = None, dim: int = 1):
        if degree < 0:
            raise ValueError("degree must be non-negative")
        self.degree = int(degree)
        self.marginals = list(marginals) if marginals is not None else None
        self.dim = len(self.marginals) if self.marginals is not None else int(dim)
        self.indices = _multi_indices(self.dim, self.degree)
        self.coefficients: np.ndarray | None = None

    def _to_standard(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=float)
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(1, -1)
        if x_arr.shape[1] != self.dim:
            raise ValueError("input dimension mismatch")
        if self.marginals is None:
            # Accept inputs already on [-1, 1].
            return x_arr
        u = np.empty_like(x_arr)
        for j, marginal in enumerate(self.marginals):
            u[:, j] = marginal.cdf(x_arr[:, j])
        return 2.0 * np.clip(u, 0.0, 1.0) - 1.0

    def _design_matrix(self, x: np.ndarray) -> np.ndarray:
        t = self._to_standard(x)
        cols = [_normalised_legendre(alpha, t) for alpha in self.indices]
        return np.column_stack(cols)

    def fit(self, x: np.ndarray, y: np.ndarray) -> "PolynomialChaos":
        """Fit expansion coefficients by linear least squares."""
        y_arr = np.asarray(y, dtype=float).reshape(-1)
        matrix = self._design_matrix(x)
        if matrix.shape[0] < matrix.shape[1]:
            raise ValueError("fewer training samples than basis terms")
        self.coefficients, *_ = np.linalg.lstsq(matrix, y_arr, rcond=None)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Evaluate the expansion at ``x``."""
        if self.coefficients is None:
            raise RuntimeError("model is not fitted")
        return self._design_matrix(x) @ self.coefficients

    def _check_fitted(self) -> np.ndarray:
        if self.coefficients is None:
            raise RuntimeError("model is not fitted")
        return self.coefficients

    def variance(self) -> float:
        """Explained variance from non-constant coefficients."""
        coeffs = self._check_fitted()
        non_constant = [i for i, alpha in enumerate(self.indices) if any(alpha)]
        return float(np.sum(coeffs[non_constant] ** 2))

    def sobol_indices(self) -> dict[str, np.ndarray]:
        """First-order and total Sobol indices directly from coefficients."""
        coeffs = self._check_fitted()
        total_var = self.variance()
        if total_var <= 0.0:
            raise ValueError("zero variance expansion")
        first = np.zeros(self.dim)
        total = np.zeros(self.dim)
        for idx, alpha in enumerate(self.indices):
            if not any(alpha):
                continue
            contribution = coeffs[idx] ** 2
            active = [j for j, power in enumerate(alpha) if power > 0]
            for j in active:
                total[j] += contribution
            if len(active) == 1:
                first[active[0]] += contribution
        return {"S1": first / total_var, "ST": total / total_var, "variance": np.array(total_var)}


class QuadraticResponseSurface:
    """Full quadratic polynomial response surface fitted by least squares."""

    def __init__(self, dim: int):
        self.dim = int(dim)
        self.coefficients: np.ndarray | None = None

    def _design_matrix(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=float)
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(1, -1)
        if x_arr.shape[1] != self.dim:
            raise ValueError("input dimension mismatch")
        cols = [np.ones(x_arr.shape[0])]
        cols.extend(x_arr[:, j] for j in range(self.dim))
        for j in range(self.dim):
            cols.append(x_arr[:, j] ** 2)
        for j, k in combinations_with_replacement(range(self.dim), 2):
            if j < k:
                cols.append(x_arr[:, j] * x_arr[:, k])
        return np.column_stack(cols)

    def fit(self, x: np.ndarray, y: np.ndarray) -> "QuadraticResponseSurface":
        """Fit coefficients by linear least squares."""
        from numpy.linalg import lstsq

        matrix = self._design_matrix(x)
        y_arr = np.asarray(y, dtype=float).reshape(-1)
        self.coefficients, *_ = lstsq(matrix, y_arr, rcond=None)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Evaluate the response surface at ``x``."""
        if self.coefficients is None:
            raise RuntimeError("model is not fitted")
        return self._design_matrix(x) @ self.coefficients


class GaussianProcess:
    """Small Gaussian process regressor with an isotropic squared-exponential kernel.

    Hyperparameters (length scale, signal variance and noise variance) maximise
    the log marginal likelihood on standardised inputs and outputs. The
    implementation uses only NumPy and SciPy.
    """

    def __init__(self, length_scale: float = 0.5, signal_var: float = 1.0, noise_var: float = 1e-4):
        self.length_scale = float(length_scale)
        self.signal_var = float(signal_var)
        self.noise_var = float(noise_var)
        self._x_mean: np.ndarray | None = None
        self._x_scale: np.ndarray | None = None
        self._y_mean = 0.0
        self._y_scale = 1.0
        self._chol: np.ndarray | None = None
        self._x_train: np.ndarray | None = None

    def _kernel(self, x1: np.ndarray, x2: np.ndarray, ls: float, sf2: float) -> np.ndarray:
        diff = x1[:, None, :] - x2[None, :, :]
        sq = np.sum(diff**2, axis=2)
        return sf2 * np.exp(-0.5 * sq / (ls**2))

    def _nll(self, params: np.ndarray, x: np.ndarray, y: np.ndarray) -> float:
        ls = float(np.exp(params[0]))
        sf2 = float(np.exp(params[1]))
        sn2 = float(np.exp(params[2]))
        k = self._kernel(x, x, ls, sf2) + (sn2 + 1e-8) * np.eye(x.shape[0])
        try:
            chol = np.linalg.cholesky(k)
        except np.linalg.LinAlgError:
            return 1e12
        alpha = np.linalg.solve(chol.T, np.linalg.solve(chol, y))
        nll = 0.5 * float(y @ alpha) + float(np.sum(np.log(np.diag(chol))))
        return nll + 0.5 * x.shape[0] * np.log(2.0 * np.pi)

    def fit(self, x: np.ndarray, y: np.ndarray, optimise: bool = True) -> "GaussianProcess":
        """Fit the Gaussian process by maximising the log marginal likelihood."""
        x_arr = np.asarray(x, dtype=float)
        if x_arr.ndim == 1:
            x_arr = x_arr[:, None]
        y_arr = np.asarray(y, dtype=float).reshape(-1)
        if x_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("x and y have different lengths")
        self._x_mean = x_arr.mean(axis=0)
        span = x_arr.max(axis=0) - x_arr.min(axis=0)
        self._x_scale = np.where(span > 0, span, 1.0)
        xs = (x_arr - self._x_mean) / self._x_scale
        self._y_mean = float(y_arr.mean())
        y_std = float(y_arr.std())
        self._y_scale = y_std if y_std > 0 else 1.0
        ys = (y_arr - self._y_mean) / self._y_scale

        if optimise:
            bounds = [(-4.0, 3.0), (-4.0, 4.0), (-12.0, 1.0)]
            starts = [
                np.log([self.length_scale, 1.0, 1e-4]),
                np.log([0.2, 1.0, 1e-5]),
            ]
            best = None
            for start in starts:
                res = minimize(
                    lambda p: self._nll(p, xs, ys),
                    start,
                    method="L-BFGS-B",
                    bounds=bounds,
                    options={"maxiter": 60},
                )
                if best is None or res.fun < best.fun:
                    best = res
            if best is not None:
                self.length_scale = float(np.exp(best.x[0]))
                self.signal_var = float(np.exp(best.x[1]))
                self.noise_var = float(np.exp(best.x[2]))

        k = self._kernel(xs, xs, self.length_scale, self.signal_var)
        k += (self.noise_var + 1e-8) * np.eye(xs.shape[0])
        jitter = 0.0
        while True:
            try:
                self._chol = np.linalg.cholesky(k + jitter * np.eye(xs.shape[0]))
                break
            except np.linalg.LinAlgError:
                jitter = max(1e-10, jitter * 10 if jitter > 0 else 1e-10)
        self._x_train = xs
        self._alpha = np.linalg.solve(
            self._chol.T, np.linalg.solve(self._chol, ys)
        )
        return self

    def predict(self, x: np.ndarray, return_std: bool = False):
        """Predict posterior mean (and standard deviation in original units)."""
        if self._chol is None or self._x_train is None:
            raise RuntimeError("model is not fitted")
        x_arr = np.asarray(x, dtype=float)
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(1, -1)
        xs = (x_arr - self._x_mean) / self._x_scale
        k_star = self._kernel(xs, self._x_train, self.length_scale, self.signal_var)
        mean_s = k_star @ self._alpha
        mean = mean_s * self._y_scale + self._y_mean
        if not return_std:
            return mean
        v = np.linalg.solve(self._chol, k_star.T)
        var_s = self.signal_var - np.sum(v**2, axis=0)
        var_s = np.maximum(var_s, 0.0)
        std = np.sqrt(var_s) * self._y_scale
        return mean, std


def evaluate_surrogate(
    model, x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, y_test: np.ndarray
) -> dict[str, float]:
    """Fit a surrogate and report errors on a held-out test set."""
    model.fit(x_train, y_train)
    pred = np.asarray(model.predict(x_test), dtype=float).reshape(-1)
    y_true = np.asarray(y_test, dtype=float).reshape(-1)
    residual = pred - y_true
    rmse = float(np.sqrt(np.mean(residual**2)))
    mae = float(np.mean(np.abs(residual)))
    denom = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - float(np.sum(residual**2)) / denom if denom > 0 else float("nan")
    return {"rmse": rmse, "mae": mae, "r2": r2, "n_test": int(len(y_true))}
