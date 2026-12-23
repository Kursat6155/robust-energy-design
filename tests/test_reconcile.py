import numpy as np
import pytest
from scipy.optimize import minimize

from robustdesign.reconcile import (
    linear_network_demo,
    reconcile_linear,
    reconcile_nonlinear,
    serial_elimination,
)


def test_linear_hand_computed_reconciliation():
    y, v, a = linear_network_demo()
    res = reconcile_linear(y, v, a)
    expected = np.array([10.32, 4.04, 6.28, 4.04])
    assert np.allclose(res.reconciled, expected, atol=1e-10)
    assert np.isclose(res.chi2, 0.036, atol=1e-10)
    assert res.dof == 2
    assert res.p_value > 0.95
    # Analytic covariance V - V A^T (A V A^T)^-1 A V; diagonal for this network.
    s_inv = np.linalg.inv(a @ v @ a.T)
    expected_cov = v - v @ a.T @ s_inv @ a @ v
    assert np.allclose(res.covariance, expected_cov, atol=1e-10)
    assert np.allclose(res.residual, y - expected, atol=1e-10)


def test_linear_gross_error_z_test_and_serial_elimination():
    # Five-flow serial network: feed splits into two branches, each branch
    # feeds a product stream. Variables [feed, branch_a, branch_b, prod_a, prod_b].
    a = np.array(
        [
            [1.0, -1.0, -1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, -1.0],
        ]
    )
    true_x = np.array([10.0, 4.0, 6.0, 4.0, 6.0])
    y = true_x + np.array([5.0, 0.0, 0.0, 0.0, 0.0])
    v = np.eye(5)
    res = reconcile_linear(y, v, a)
    assert res.p_value < 0.05
    assert res.dof == 3
    assert np.argmax(np.abs(res.z_scores)) == 0
    assert abs(res.z_scores[0]) > 3.0
    final, eliminated = serial_elimination(y, v, a=a, alpha=0.05)
    assert eliminated == [0]
    assert final.p_value >= 0.05
    assert np.allclose(final.reconciled[1:], true_x[1:], atol=1e-8)


def test_linear_false_alarm_rate_matches_significance():
    y, v, a = linear_network_demo()
    true_x = np.array([10.0, 4.0, 6.0, 4.0])
    rng = np.random.default_rng(123)
    n_trials = 800
    rejected = 0
    for _ in range(n_trials):
        y_sim = true_x + rng.normal(0.0, 1.0, size=4)
        res = reconcile_linear(y_sim, v, a, alpha=0.05)
        rejected += int(res.p_value < 0.05)
    rate = rejected / n_trials
    assert abs(rate - 0.05) < 0.02


def test_nonlinear_reconciliation_matches_direct_optimization():
    y = np.array([6.4, 4.1, 2.0, 4.05])
    v = np.diag([0.04, 0.04, 0.04, 0.04])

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

    res = reconcile_nonlinear(y, v, h, jac)
    assert np.max(np.abs(h(res.reconciled))) < 1e-8
    assert res.dof == 3
    assert res.chi2 > 0.0
    assert np.allclose(res.covariance, res.covariance.T, atol=1e-12)
    assert np.all(np.linalg.eigvalsh(res.covariance) > -1e-10)

    def objective(x):
        r = x - y
        return 0.5 * float(r @ np.linalg.solve(v, r))

    opt = minimize(
        objective,
        y,
        method="SLSQP",
        constraints={"type": "eq", "fun": h},
        options={"ftol": 1e-12, "maxiter": 500},
    )
    assert opt.success
    assert np.allclose(res.reconciled, opt.x, atol=1e-5)
    assert np.isclose(res.chi2, 2.0 * objective(res.reconciled), atol=1e-6)
    assert np.isclose(res.chi2, 2.0 * objective(opt.x), atol=1e-4)


def test_nonlinear_consistent_measurement_is_not_changed():
    true_x = np.array([6.0, 4.0, 2.0, 4.0])
    v = np.eye(4) * 0.04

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

    res = reconcile_nonlinear(true_x, v, h, jac)
    assert np.allclose(res.reconciled, true_x, atol=1e-9)
    assert res.chi2 < 1e-16
    assert res.dof == 3


def test_no_redundancy_cannot_detect_gross_error():
    # Two measurements (power, hydrogen flow) and no balance constraint:
    # the specific consumption is inferred as P/H, so a meter bias cannot be tested.
    y = np.array([10.0, 200.0])
    v = np.diag([0.01, 1.0])
    a_empty = np.zeros((0, 2))
    res = reconcile_linear(y, v, a_empty)
    assert res.dof == 0
    assert res.p_value == 1.0
    assert np.allclose(res.reconciled, y)
    assert np.isnan(res.z_scores[0])


def test_linear_reconciliation_with_unmeasured_variable():
    y = np.array([10.4, 3.9, 6.2, 4.1])
    v = np.eye(4)
    a = np.array([[1.0, -1.0, -1.0, 0.0], [0.0, 1.0, 0.0, -1.0]])
    measured = np.array([False, True, True, True])
    res = reconcile_linear(y, v, a, measured=measured)
    # With feed unmeasured, only the branch_a = product balance is testable.
    assert res.dof == 1
    assert np.isclose(res.reconciled[1], res.reconciled[3], atol=1e-10)
    assert abs(res.reconciled[1] - 4.0) < 0.2
    assert np.isnan(res.covariance[0, 0])
    with pytest.raises(ValueError):
        reconcile_linear(y, v, a, b=np.zeros(3))
