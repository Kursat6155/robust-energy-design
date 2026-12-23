"""Numerical answers to the documentation exercises.

These tests verify the short answers printed at the end of docs/00-03 using
the package functions and elementary formulas, so they run from an installed
wheel without access to the markdown source tree.
"""

import math

import numpy as np
from scipy.stats import chi2, norm

from robustdesign.reconcile import linear_network_demo, reconcile_linear
from robustdesign.sampling import triangular, uniform
from robustdesign.sensitivity import ishigami_analytical, sobol_g_analytical


def test_doc00_exercises():
    x = uniform(-1.0, 1.0)
    y = triangular(-1.0, 0.0, 1.0)
    mean_w = 2.0 * x.mean - 3.0 * y.mean
    var_w = 4.0 * x.variance + 9.0 * y.variance
    assert np.isclose(mean_w, 0.0)
    assert np.isclose(var_w, 17.0 / 6.0)
    n_required = math.ceil(var_w / 0.02**2)
    assert n_required == 7084
    rho_spearman = (6.0 / np.pi) * np.arcsin(0.5 / 2.0)
    assert np.isclose(rho_spearman, 0.4825837395309974)


def test_doc01_exercises():
    ref = ishigami_analytical()
    assert np.isclose(ref["S2"], 0.4424111432441192)
    assert np.isclose(ref["ST1"], 0.5575888552099592)

    g = sobol_g_analytical([0.0, 0.5, 3.0, 9.0, 99.0])
    assert np.isclose(g["variance"], 0.5680186578646549)
    assert np.isclose(g["S1"][0], 0.5868351835244796)
    assert np.isclose(g["ST"][0], 0.6901263876433597)

    p_levels = 4
    delta = p_levels / (2.0 * (p_levels - 1.0))
    assert np.isclose(delta, 2.0 / 3.0)
    assert 20 * (3 + 1) == 80


def test_doc02_exercises():
    values = np.array([5.0, 7.0, 8.0, 9.0, 11.0])
    assert np.isclose(values.mean(), 8.0)
    assert np.isclose(np.median(values), 8.0)
    from robustdesign.optimize import cvar_lcoh

    assert np.isclose(cvar_lcoh(values[None, :], alpha=0.9)[0], 11.0)
    price = 6.5 - 6.0
    benefit_mean = 9.0 - 8.2
    assert np.isclose(price, 0.5)
    assert np.isclose(benefit_mean, 0.8)
    assert np.isclose(price / 6.0 * 100.0, 8.333333333333334)
    served_fraction = 1.0 - 5.0 / 100.0
    assert np.isclose(served_fraction, 0.95)
    assert 80.0 + 15.0 + 5.0 == 100.0


def test_doc03_exercises():
    y, v, a = linear_network_demo()
    res = reconcile_linear(y, v, a)
    assert np.allclose(res.reconciled, [10.32, 4.04, 6.28, 4.04])
    assert np.isclose(res.chi2, 0.036)
    assert res.dof == 2
    assert np.isclose(res.p_value, float(chi2.sf(0.036, 2)))
    expected = 1000 * 0.05
    assert np.isclose(expected, 50.0)
    assert np.isclose(math.sqrt(1000 * 0.05 * 0.95), 6.892024376045111)
    p_one = 2.0 * (1.0 - norm.cdf(3.0))
    union = 1.0 - (1.0 - p_one) ** 6
    assert np.isclose(union, 0.016089835672557617)
