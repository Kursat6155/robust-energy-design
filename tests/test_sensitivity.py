import numpy as np

from robustdesign.sensitivity import (
    bootstrap_sobol_ci,
    ishigami,
    ishigami_analytical,
    morris_screening,
    sobol_g,
    sobol_g_analytical,
    sobol_indices,
)


def test_ishigami_analytic_reference():
    ref = ishigami_analytical()
    # Textbook values for a=7, b=0.1.
    assert np.isclose(ref["variance"], 13.844587940719254, rtol=1e-12)
    assert np.isclose(ref["S1"], 0.3139051911478114, rtol=1e-10)
    assert np.isclose(ref["S2"], 0.4424111432441192, rtol=1e-10)
    assert np.isclose(ref["ST1"], 0.5575888552099592, rtol=1e-10)
    assert np.isclose(ref["ST3"], 0.2436836640621477, rtol=1e-10)
    # Numerical check of the closed form on a dense grid (trapezoid midpoints).
    u = (np.arange(1, 121) - 0.5) / 120.0
    grid = np.meshgrid(*([2 * np.pi * (u - 0.5)] * 3), indexing="ij")
    x = np.stack([g.ravel() for g in grid], axis=1)
    y = ishigami(x)
    assert abs(y.mean() - ref["mean"]) < 5e-3
    assert abs(y.var() - ref["variance"]) / ref["variance"] < 1e-2


def test_sobol_g_analytic_reference():
    ref = sobol_g_analytical()
    assert np.isclose(ref["mean"], 1.0)
    assert np.isclose(ref["variance"], 0.5680186578646549, rtol=1e-10)
    # First-order indices sum to less than one when interactions exist.
    assert sum(ref["S1"]) < 1.0
    assert np.all(np.array(ref["ST"]) >= np.array(ref["S1"]) - 1e-12)
    a = [0.0, 0.5, 3.0, 9.0, 99.0]
    x = np.full((1, 5), 0.25)
    assert np.allclose(sobol_g(x, a), 1.0)


def test_sobol_indices_against_analytical_ishigami():
    pi = np.pi
    ref = ishigami_analytical()
    res = sobol_indices(ishigami, dim=3, n_base=8192, seed=21, bounds=(-pi, pi))
    assert np.allclose(res["S1"], [ref["S1"], ref["S2"], ref["S3"]], atol=0.025)
    assert np.allclose(res["ST"], [ref["ST1"], ref["ST2"], ref["ST3"]], atol=0.025)
    assert res["S1"][2] < 0.01
    assert res["ST"][2] > 0.15


def test_sobol_indices_against_analytical_g_function():
    a = [0.0, 0.5, 3.0, 9.0, 99.0]
    ref = sobol_g_analytical(a)

    def func(x):
        return sobol_g(x, a)

    res = sobol_indices(func, dim=5, n_base=8192, seed=5)
    assert np.allclose(res["S1"], ref["S1"], atol=0.025)
    assert np.allclose(res["ST"], ref["ST"], atol=0.03)


def test_bootstrap_ci_brackets_and_shape():
    pi = np.pi
    ref = ishigami_analytical()
    out = bootstrap_sobol_ci(
        ishigami, dim=3, n_base=2048, seed=8, bounds=(-pi, pi), n_bootstrap=80
    )
    assert out["S1"].shape == (3,)
    assert np.all(out["S1_low"] <= out["S1"] + 1e-12)
    assert np.all(out["S1_high"] >= out["S1"] - 1e-12)
    assert np.all((out["S1_low"] <= [ref["S1"], ref["S2"], 0.0]) &
                  ([ref["S1"], ref["S2"], 0.0] <= out["S1_high"] + 0.05))


def test_morris_screening_linear_and_ishigami():
    def linear(x):
        return 2.0 * x[:, 0] - 1.5 * x[:, 1] + 0.5 * x[:, 2]

    out = morris_screening(linear, dim=3, n_trajectories=20, num_levels=4, seed=2,
                           bounds=(0.0, 1.0))
    assert np.allclose(out["mu"], [2.0, -1.5, 0.5], atol=1e-10)
    assert np.allclose(out["mu_star"], [2.0, 1.5, 0.5], atol=1e-10)
    assert np.allclose(out["sigma"], 0.0, atol=1e-10)

    pi = np.pi
    res = morris_screening(ishigami, dim=3, n_trajectories=40, num_levels=4, seed=4,
                           bounds=(-pi, pi))
    assert res["mu_star"][2] > res["mu_star"][1] > res["mu_star"][0]
    assert np.all(res["mu_star"] > 0.5)
