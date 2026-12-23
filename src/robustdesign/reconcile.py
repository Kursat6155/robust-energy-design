"""Weighted least-squares data reconciliation for linear and nonlinear balances.

The linear estimator follows the projection formulation of Crowe, Garcia
Campos and Hrymak (1983), AIChE Journal 29(6), 881-888.
https://doi.org/10.1002/aic.690290602
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.stats import chi2 as chi2_dist


@dataclass
class ReconciliationResult:
    reconciled: np.ndarray
    covariance: np.ndarray
    residual: np.ndarray
    chi2: float
    dof: int
    p_value: float
    z_scores: np.ndarray
    measured: np.ndarray


def _empty_measured_result(y: np.ndarray, measured: np.ndarray) -> ReconciliationResult:
    m = len(y)
    return ReconciliationResult(
        reconciled=y.copy(),
        covariance=np.full((m, m), np.nan),
        residual=np.zeros(m),
        chi2=0.0,
        dof=0,
        p_value=1.0,
        z_scores=np.full(m, np.nan),
        measured=measured.copy(),
    )


def _reconcile_measured_linear(
    y_m: np.ndarray, v_m: np.ndarray, c: np.ndarray, d: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float, int, np.ndarray]:
    """WLS reconciliation of measured variables under C x = d."""
    m = len(y_m)
    c_arr = np.atleast_2d(c)
    if c_arr.size == 0 or c_arr.shape[0] == 0:
        cov = v_m.copy()
        return y_m.copy(), cov, 0.0, 0, np.full(m, np.nan)
    s = c_arr @ v_m @ c_arr.T
    s_pinv = np.linalg.pinv(s, rcond=1e-12)
    e = c_arr @ y_m - d
    x_hat = y_m - v_m @ c_arr.T @ (s_pinv @ e)
    cov = v_m - v_m @ c_arr.T @ s_pinv @ c_arr @ v_m
    cov = 0.5 * (cov + cov.T)
    chi2_value = float(e @ s_pinv @ e)
    dof = int(np.linalg.matrix_rank(c_arr, tol=1e-9))
    residual = y_m - x_hat
    res_var = np.maximum(np.diag(v_m - cov), 0.0)
    z = np.zeros(m)
    positive = res_var > 1e-14
    z[positive] = residual[positive] / np.sqrt(res_var[positive])
    return x_hat, cov, chi2_value, dof, z


def reconcile_linear(
    y: np.ndarray,
    v: np.ndarray,
    a: np.ndarray,
    b: np.ndarray | None = None,
    measured: np.ndarray | None = None,
    alpha: float = 0.05,
) -> ReconciliationResult:
    """Reconcile measurements under linear steady-state balances A x = b.

    Parameters
    ----------
    y : ndarray, shape (m,)
        Measured values (all m variables; unmeasured variables are ignored via
        the ``measured`` mask).
    v : ndarray, shape (m, m)
        Measurement covariance matrix (may be diagonal).
    a : ndarray, shape (n_balances, m)
        Balance matrix.
    b : ndarray, optional
        Right-hand side, zero by default.
    measured : boolean ndarray, optional
        Mask of variables with measurements; others are free unmeasured flows.
    alpha : float
        Significance level used only for the reported rejection decision.
    """
    y_arr = np.asarray(y, dtype=float).reshape(-1)
    v_arr = np.asarray(v, dtype=float)
    a_arr = np.atleast_2d(np.asarray(a, dtype=float))
    m = y_arr.shape[0]
    if a_arr.shape[1] != m or v_arr.shape != (m, m):
        raise ValueError("dimension mismatch between y, V and A")
    b_arr = np.zeros(a_arr.shape[0]) if b is None else np.asarray(b, dtype=float).reshape(-1)
    if b_arr.shape != (a_arr.shape[0],):
        raise ValueError("b has wrong length")
    mask = np.ones(m, dtype=bool) if measured is None else np.asarray(measured, dtype=bool)
    if mask.shape != (m,):
        raise ValueError("measured mask has wrong shape")
    m_idx = np.where(mask)[0]
    u_idx = np.where(~mask)[0]
    if len(m_idx) == 0:
        return _empty_measured_result(y_arr, mask)
    v_m = v_arr[np.ix_(m_idx, m_idx)]
    y_m = y_arr[m_idx]
    a_m = a_arr[:, m_idx]
    if len(u_idx) > 0:
        a_u = a_arr[:, u_idx]
        u_svd, s_u, _ = np.linalg.svd(a_u, full_matrices=True)
        rank_u = int(np.sum(s_u > 1e-10))
        z_null = u_svd[:, rank_u:]
        c_eff = z_null.T @ a_m
        d_eff = z_null.T @ b_arr
    else:
        c_eff = a_m
        d_eff = b_arr
    x_m, cov_m, chi2_value, dof, z_m = _reconcile_measured_linear(y_m, v_m, c_eff, d_eff)
    x_full = np.full(m, np.nan)
    x_full[m_idx] = x_m
    if len(u_idx) > 0:
        rhs = b_arr - a_m @ x_m
        if np.linalg.norm(a_u) > 0:
            x_u, *_ = np.linalg.lstsq(a_u, rhs, rcond=None)
            x_full[u_idx] = x_u
        else:
            x_full[u_idx] = 0.0
    cov_full = np.full((m, m), np.nan)
    cov_full[np.ix_(m_idx, m_idx)] = cov_m
    residual_full = np.zeros(m)
    residual_full[m_idx] = y_m - x_m
    z_full = np.full(m, np.nan)
    z_full[m_idx] = z_m
    if dof > 0:
        p_value = float(chi2_dist.sf(chi2_value, dof))
    else:
        p_value = 1.0
    return ReconciliationResult(
        reconciled=x_full,
        covariance=cov_full,
        residual=residual_full,
        chi2=chi2_value,
        dof=dof,
        p_value=p_value,
        z_scores=z_full,
        measured=mask,
    )


def reconcile_nonlinear(
    y: np.ndarray,
    v: np.ndarray,
    h: Callable[[np.ndarray], np.ndarray],
    jacobian: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray | None = None,
    measured: np.ndarray | None = None,
    tol: float = 1e-10,
    max_iter: int = 100,
    alpha: float = 0.05,
) -> ReconciliationResult:
    """Reconcile measurements under nonlinear steady-state balances h(x)=0.

    Successive linearisation solves the weighted least-squares projection at
    each step. The reported covariance is the first-order analytic covariance
    ``V - V J^T (J V J^T)^+ J V`` evaluated at the solution.
    """
    y_arr = np.asarray(y, dtype=float).reshape(-1)
    v_arr = np.asarray(v, dtype=float)
    m = y_arr.shape[0]
    if v_arr.shape != (m, m):
        raise ValueError("V shape must match y")
    mask = np.ones(m, dtype=bool) if measured is None else np.asarray(measured, dtype=bool)
    if mask.shape != (m,):
        raise ValueError("measured mask has wrong shape")
    m_idx = np.where(mask)[0]
    u_idx = np.where(~mask)[0]
    if len(m_idx) == 0:
        return _empty_measured_result(y_arr, mask)
    v_m = v_arr[np.ix_(m_idx, m_idx)]
    x = y_arr.copy() if x0 is None else np.asarray(x0, dtype=float).copy()

    for _ in range(max_iter):
        j = np.asarray(jacobian(x), dtype=float)
        x_full_new = x.copy()
        # Linearised constraint: J x_new = J x - h(x)
        rhs_full = j @ x - np.asarray(h(x), dtype=float)
        j_m = j[:, m_idx]
        if len(u_idx) > 0:
            j_u = j[:, u_idx]
            u_svd, s_u, _ = np.linalg.svd(j_u, full_matrices=True)
            rank_u = int(np.sum(s_u > 1e-10))
            z_null = u_svd[:, rank_u:]
            c_eff = z_null.T @ j_m
            d_eff = z_null.T @ rhs_full
        else:
            c_eff = j_m
            d_eff = rhs_full
        x_m_new, _, _, _, _ = _reconcile_measured_linear(y_arr[m_idx], v_m, c_eff, d_eff)
        x_full_new[m_idx] = x_m_new
        if len(u_idx) > 0:
            j_u = j[:, u_idx]
            rhs_u = rhs_full - j_m @ x_m_new
            if np.linalg.norm(j_u) > 0:
                x_u_new, *_ = np.linalg.lstsq(j_u, rhs_u, rcond=None)
            else:
                x_u_new = x[u_idx]
            x_full_new[u_idx] = x_u_new
        delta = np.linalg.norm(x_full_new - x)
        x = x_full_new
        if delta <= tol * (1.0 + np.linalg.norm(x)):
            break

    j_final = np.asarray(jacobian(x), dtype=float)
    j_m = j_final[:, m_idx]
    if len(u_idx) > 0:
        j_u = j_final[:, u_idx]
        u_svd, s_u, _ = np.linalg.svd(j_u, full_matrices=True)
        rank_u = int(np.sum(s_u > 1e-10))
        z_null = u_svd[:, rank_u:]
        c_eff = z_null.T @ j_m
    else:
        c_eff = j_m
    s = c_eff @ v_m @ c_eff.T
    s_pinv = np.linalg.pinv(s, rcond=1e-12) if c_eff.size else np.zeros((0, 0))
    h_val = np.asarray(h(x), dtype=float)
    if len(u_idx) > 0:
        j_u = j_final[:, u_idx]
        u_svd, s_u, _ = np.linalg.svd(j_u, full_matrices=True)
        rank_u = int(np.sum(s_u > 1e-10))
        z_null = u_svd[:, rank_u:]
        effective_residual = z_null.T @ h_val
        # For nonlinear masked systems, use the linearised residual of measured
        # values relative to the projected constraints as the test statistic.
        e_test = effective_residual
    else:
        e_test = h_val
    # Use measurement residual objective for the chi-square statistic. This
    # equals e_test^T S^-1 e_test for a linear model.
    residual = y_arr - x
    r_m = residual[m_idx]
    inv_v_quad = float(r_m @ np.linalg.solve(v_m, r_m)) if len(m_idx) else 0.0
    chi2_value = inv_v_quad
    if len(u_idx) > 0:
        # Projected residual condition; included for completeness of masked test.
        _ = e_test
    dof = int(np.linalg.matrix_rank(c_eff, tol=1e-9)) if c_eff.size else 0
    cov_m = v_m - v_m @ c_eff.T @ s_pinv @ c_eff @ v_m if c_eff.size else v_m.copy()
    cov_m = 0.5 * (cov_m + cov_m.T)
    res_var = np.maximum(np.diag(v_m - cov_m), 0.0)
    z_m = np.zeros(len(m_idx))
    positive = res_var > 1e-14
    z_m[positive] = r_m[positive] / np.sqrt(res_var[positive])
    cov_full = np.full((m, m), np.nan)
    cov_full[np.ix_(m_idx, m_idx)] = cov_m
    z_full = np.full(m, np.nan)
    z_full[m_idx] = z_m
    p_value = float(chi2_dist.sf(chi2_value, dof)) if dof > 0 else 1.0
    return ReconciliationResult(
        reconciled=x,
        covariance=cov_full,
        residual=residual,
        chi2=chi2_value,
        dof=dof,
        p_value=p_value,
        z_scores=z_full,
        measured=mask,
    )


def serial_elimination(
    y: np.ndarray,
    v: np.ndarray,
    a: np.ndarray | None = None,
    b: np.ndarray | None = None,
    h: Callable[[np.ndarray], np.ndarray] | None = None,
    jacobian: Callable[[np.ndarray], np.ndarray] | None = None,
    alpha: float = 0.05,
    max_eliminations: int | None = None,
) -> tuple[ReconciliationResult, list[int]]:
    """Serial elimination of measurements with the largest z score until the
    global chi-square test passes or no redundancy remains.
    """
    y_arr = np.asarray(y, dtype=float).reshape(-1)
    m = y_arr.shape[0]
    mask = np.ones(m, dtype=bool)
    eliminated: list[int] = []
    limit = m if max_eliminations is None else min(m, max_eliminations)
    result: ReconciliationResult | None = None
    for _ in range(limit + 1):
        if a is not None:
            result = reconcile_linear(y_arr, v, a, b=b, measured=mask, alpha=alpha)
        elif h is not None and jacobian is not None:
            result = reconcile_nonlinear(y_arr, v, h, jacobian, measured=mask, alpha=alpha)
        else:
            raise ValueError("provide either linear A or nonlinear h and jacobian")
        if result.dof == 0 or result.p_value >= alpha:
            break
        if len(eliminated) >= limit:
            break
        z_abs = np.where(mask & np.isfinite(result.z_scores), np.abs(result.z_scores), -np.inf)
        idx = int(np.argmax(z_abs))
        if not np.isfinite(z_abs[idx]):
            break
        mask[idx] = False
        eliminated.append(idx)
    if result is None:
        raise RuntimeError("reconciliation was not evaluated")
    return result, eliminated


def linear_network_demo() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Small four-flow network used in the hand-computed validation.

    Variables are [feed, branch_a, branch_b, product] with balances
    feed = branch_a + branch_b and branch_a = product.
    """
    y = np.array([10.4, 3.9, 6.2, 4.1])
    v = np.eye(4)
    a = np.array([[1.0, -1.0, -1.0, 0.0], [0.0, 1.0, 0.0, -1.0]])
    return y, v, a
