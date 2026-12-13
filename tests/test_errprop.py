"""Atomic unit, metrological-invariance, regression, and packaging tests for errprop."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats
from scipy.optimize import curve_fit
from scipy.signal import lfilter

import errprop as ep

ROOT = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------- propagation
def test_sum_and_difference_add_in_quadrature():
    for f in (lambda a, b: a + b, lambda a, b: a - b):
        _, u = ep.propagate(f, [10.0, 4.0], [0.3, 0.4])
        assert u == pytest.approx(0.5, rel=1e-8)


def test_product_and_power_rule():
    f = lambda a, b, c: a * b**2 / c
    x = [2.0, 3.0, 5.0]
    u = [0.02, 0.06, 0.15]
    y, uy = ep.propagate(f, x, u)
    assert y == pytest.approx(3.6)
    assert uy / y == pytest.approx(np.sqrt(0.01**2 + 0.04**2 + 0.03**2), rel=1e-6)


def test_fully_correlated_inputs_cancel_in_a_difference():
    cov = 0.2**2 * np.ones((2, 2))
    _, u_diff = ep.propagate(lambda a, b: a - b, [5.0, 3.0], cov=cov)
    assert u_diff == pytest.approx(0.0, abs=1e-9)
    _, u_sum = ep.propagate(lambda a, b: a + b, [5.0, 3.0], cov=cov)
    assert u_sum == pytest.approx(0.4, rel=1e-8)


def test_propagate_cov_scale_at_zero_and_near_zero_regressions():
    # Regression C6(1): cov scale at x[i] == 0 must not collapse to unscaled h=1e-5
    y, uy = ep.propagate(lambda x: 1e12 + x, [0.0], cov=[[1e12]])
    assert y == pytest.approx(1e12)
    assert uy == pytest.approx(1e6, rel=1e-6)

    # Regression C6(2): subnormal x[i] must not underflow h to 0 -> NaN
    J = ep.jacobian(lambda x: 3.0 * x, [1e-320])
    assert J.shape == (1, 1)
    assert J[0, 0] == pytest.approx(3.0, rel=1e-6)

    # Regression C6(3): tiny noisy x[i] << u[i] must scale h with u[i]
    _, uy2 = ep.propagate(lambda x: 1.0 + x, [1e-16], u=[1.0])
    assert uy2 == pytest.approx(1.0, rel=1e-6)


def test_propagate_unit_scale_invariance():
    f = lambda m, d, h: 4.0 * m / (np.pi * d**2 * h)
    x0 = np.array([23.45e-3, 9.98e-3, 35.10e-3])
    u0 = np.array([0.01e-3, 0.02e-3, 0.05e-3])
    y_si, uy_si = ep.propagate(f, x0, u0)
    scale = 1e6
    y_sc, uy_sc = ep.propagate(f, x0 * scale, u0 * scale)
    assert (uy_sc / y_sc) == pytest.approx(uy_si / y_si, rel=1e-9)


def test_vector_output_covariance():
    f = lambda a, b: np.array([a + b, a - b])
    y, C = ep.propagate(f, [1.0, 2.0], [0.3, 0.4])
    assert np.allclose(y, [3.0, -1.0])
    assert np.allclose(C, [[0.25, 0.09 - 0.16], [0.09 - 0.16, 0.25]])


def test_budget_shares_sum_to_one_and_format_budget_handles_zero_output():
    f = lambda m, d, h: 4 * m / (np.pi * d**2 * h)
    rows, y, uy = ep.budget(
        f,
        [23.45e-3, 9.98e-3, 35.10e-3],
        [0.01e-3, 0.02e-3, 0.05e-3],
        ["m", "d", "h"],
    )
    assert sum(r["variance_fraction"] for r in rows) == pytest.approx(1.0)
    assert max(rows, key=lambda r: r["variance_fraction"])["name"] == "d"
    _, uy2 = ep.propagate(f, [23.45e-3, 9.98e-3, 35.10e-3], [0.01e-3, 0.02e-3, 0.05e-3])
    assert uy == pytest.approx(uy2)
    table = ep.format_budget(rows, y, uy)
    assert "output" in table

    # Regression M2: zero output y == 0 and zero input value must not divide by zero
    rows_zero, y_zero, uy_zero = ep.budget(lambda a, b: a - b, [0.0, 0.0], [0.1, 0.1], ["a", "b"])
    txt_zero = ep.format_budget(rows_zero, y_zero, uy_zero)
    assert "n/a" in txt_zero
    assert "nan%" not in txt_zero


def test_propagation_domain_guards():
    with pytest.raises(ValueError, match="either u or cov, not both"):
        ep.propagate(lambda a: a, [1.0], u=[0.1], cov=[[0.01]])
    with pytest.raises(ValueError, match="standard uncertainties u or cov"):
        ep.propagate(lambda a: a, [1.0])
    with pytest.raises(ValueError, match="non-negative"):
        ep.propagate(lambda a: a, [1.0], u=[-0.1])
    with pytest.raises(ValueError, match="symmetric"):
        ep.propagate(lambda a, b: a + b, [1.0, 2.0], cov=[[1.0, 0.5], [0.1, 1.0]])
    with pytest.raises(ValueError, match="positive semi-definite"):
        ep.propagate(lambda a, b: a + b, [1.0, 2.0], cov=[[1.0, 2.0], [2.0, 1.0]])
    with pytest.raises(ValueError, match="names must have length"):
        ep.budget(lambda a, b: a + b, [1.0, 2.0], [0.1, 0.2], names=["a"])
    with pytest.raises(ValueError, match="rel_step"):
        ep.jacobian(lambda a: a, [1.0], rel_step=0.0)


def test_monte_carlo_agrees_with_linear_formula_and_distributions():
    f = lambda a, b: 2 * a - 3 * b
    s = ep.monte_carlo(f, [1.0, 1.0], [0.1, 0.2], n=400_000, rng=1)
    assert s.std(ddof=1) == pytest.approx(np.sqrt(0.2**2 + 0.6**2), rel=0.01)

    su = ep.monte_carlo(lambda a: a, [0.0], [0.5], dist=["uniform"], n=400_000, rng=2)
    assert su.std(ddof=1) == pytest.approx(0.5, rel=0.01)
    assert np.abs(su).max() <= 0.5 * np.sqrt(3) + 1e-12

    st = ep.monte_carlo(lambda a: a, [2.0], [0.5], dist=["triangular"], n=400_000, rng=22)
    assert st.mean() == pytest.approx(2.0, abs=0.005)
    assert st.std(ddof=1) == pytest.approx(0.5, rel=0.01)

    sln = ep.monte_carlo(np.exp, [0.0], [0.5], n=400_000, rng=3)
    assert sln.mean() == pytest.approx(np.exp(0.125), rel=0.01)

    summary = ep.summarize(s, level=0.6827)
    assert summary["low"] < summary["median"] < summary["high"]
    assert summary["std"] == pytest.approx(s.std(ddof=1))


def test_monte_carlo_and_summarize_guards():
    # Regression C4: short dist or string dist must raise ValueError instead of reading uninitialized memory
    with pytest.raises(ValueError, match="dist must be a sequence of length"):
        ep.monte_carlo(lambda a, b: a + b, [1.0, 2.0], [0.1, 0.2], dist=["normal"], n=10)
    with pytest.raises(ValueError, match="dist must be a sequence of length"):
        ep.monte_carlo(lambda a: a, [1.0], [0.1], dist="normal", n=10)
    with pytest.raises(ValueError, match="positive integer"):
        ep.monte_carlo(lambda a: a, [1.0], [0.1], n=0)
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        ep.summarize([1.0, 2.0, 3.0], level=-0.5)
    with pytest.raises(ValueError, match="at least two values"):
        ep.summarize([1.0])


# ------------------------------------------------------------------ statistics
def test_mean_sem_and_weighted_mean():
    m, s, sem = ep.mean_sem([1.0, 2.0, 3.0, 4.0, 5.0])
    assert m == pytest.approx(3.0)
    assert s == pytest.approx(np.sqrt(2.5))
    assert sem == pytest.approx(np.sqrt(2.5 / 5))

    mw, uw, chi2_r = ep.weighted_mean([10.0, 12.0], [1.0, 1.0])
    assert mw == pytest.approx(11.0)
    assert uw == pytest.approx(1 / np.sqrt(2))
    assert chi2_r == pytest.approx(2.0)

    mw2, uw2, _ = ep.weighted_mean([10.0, 12.0], [1.0, 2.0])
    assert mw2 == pytest.approx(10.4)
    assert uw2 == pytest.approx(np.sqrt(0.8))


def test_weighted_mean_scalar_u_regression():
    # Regression C5: scalar u must raise ValueError rather than returning sum(x)
    with pytest.raises(ValueError, match="1-D sequence with shape"):
        ep.weighted_mean([10.0, 12.0], 0.1)
    with pytest.raises(ValueError, match="strictly positive"):
        ep.weighted_mean([10.0, 12.0], [0.1, 0.0])


def _ar1(phi: float, n: int, rng, burn: int = 2000) -> np.ndarray:
    xi = rng.normal(size=n + burn) * np.sqrt(1 - phi**2)
    return lfilter([1.0], [1.0, -phi], xi)[burn:]


def test_autocorrelation_time_of_ar1_and_white_noise():
    phi = 0.9
    x = _ar1(phi, 400_000, np.random.default_rng(4))
    rho = ep.autocorrelation(x, max_lag=5)
    assert rho[0] == pytest.approx(1.0)
    assert np.allclose(rho[1:], phi ** np.arange(1, 6), atol=0.02)
    tau, _ = ep.integrated_autocorrelation_time(x)
    assert tau == pytest.approx(0.5 * (1 + phi) / (1 - phi), rel=0.1)

    wn = np.random.default_rng(5).normal(size=200_000)
    tau_wn, _ = ep.integrated_autocorrelation_time(wn)
    assert tau_wn == pytest.approx(0.5, abs=0.05)
    assert ep.sem_correlated(wn) == pytest.approx(ep.mean_sem(wn)[2], rel=0.1)


def test_blocking_plateau_and_exact_n_blocks_regression():
    phi, n = 0.9, 2**18
    x = _ar1(phi, n, np.random.default_rng(6))
    exact = np.sqrt((1 + phi) / (1 - phi) / n)
    sizes, sem, err = ep.blocking_curve(x)
    assert sizes.dtype.kind in {"i", "u"}
    assert sem[0] == pytest.approx(exact / np.sqrt(19), rel=0.05)
    plateau = sem[sizes >= 512]
    assert np.all(np.abs(plateau - exact) < 4 * err[sizes >= 512])
    assert ep.block_sem(x, 64) == pytest.approx(exact, rel=0.35)
    assert np.allclose(ep.block_means(np.arange(10.0), 4), [1.5, 5.5])

    # Regression Mo1: block_sem on length 39 with n_blocks=20 must form 20 blocks of size 1, not 39 blocks
    arr39 = np.arange(39.0)
    expected_20 = arr39[:20].std(ddof=1) / np.sqrt(20)
    assert ep.block_sem(arr39, n_blocks=20) == pytest.approx(expected_20)


def test_stats_domain_guards():
    with pytest.raises(ValueError, match="constant series"):
        ep.autocorrelation([5.0, 5.0, 5.0, 5.0])
    with pytest.raises(ValueError, match="non-negative integer"):
        ep.autocorrelation([1.0, 2.0, 3.0, 4.0], max_lag=-1)
    with pytest.raises(ValueError, match="positive integer"):
        ep.block_means([1.0, 2.0, 3.0], 0)
    with pytest.raises(ValueError, match="at least 20"):
        ep.block_sem(np.ones(10), n_blocks=20)
    with pytest.raises(ValueError, match="integer >= 2"):
        ep.blocking_curve(np.arange(20.0), min_blocks=1)
    with pytest.raises(ValueError, match="integer >= 2"):
        ep.bootstrap([1.0, 2.0, 3.0], np.mean, n_boot=1)
    with pytest.raises(ValueError, match="at least two rows"):
        ep.jackknife([1.0], np.mean)


def test_bootstrap_and_jackknife_reproduce_sem_for_the_mean():
    x = np.random.default_rng(7).normal(size=400)
    sem = ep.mean_sem(x)[2]
    _, se_j = ep.jackknife(x, np.mean)
    assert se_j == pytest.approx(sem, rel=1e-10)
    _, se_b, reps = ep.bootstrap(x, np.mean, n_boot=4000, rng=8)
    assert reps.shape == (4000,)
    assert se_b == pytest.approx(sem, rel=0.06)


# --------------------------------------------------------------------- fitting
def test_unweighted_line_fit_matches_textbook_formulas():
    rng = np.random.default_rng(9)
    x = np.linspace(1, 10, 12)
    y = 2.0 + 0.5 * x + rng.normal(0, 0.1, x.size)
    fit = ep.linear_fit(x, y)
    Sxx = np.sum((x - x.mean()) ** 2)
    b = np.sum((x - x.mean()) * (y - y.mean())) / Sxx
    a = y.mean() - b * x.mean()
    s2 = np.sum((y - a - b * x) ** 2) / (x.size - 2)
    assert fit.slope == pytest.approx(b)
    assert fit.intercept == pytest.approx(a)
    assert fit.u_slope == pytest.approx(np.sqrt(s2 / Sxx))
    assert fit.u_intercept == pytest.approx(np.sqrt(s2 * (1 / x.size + x.mean() ** 2 / Sxx)))
    assert fit.cov[0, 1] == pytest.approx(-x.mean() * s2 / Sxx)
    assert fit.residual_std == pytest.approx(np.sqrt(s2))
    assert np.isnan(fit.chi2_red)
    assert "residual standard deviation" in str(fit)
    assert np.allclose(np.polyfit(x, y, 1), [fit.slope, fit.intercept])


def test_weighted_fit_covariance_and_prediction_atomic():
    x = np.array([0.0, 1.0, 2.0, 3.0])
    y = np.array([1.0, 3.1, 4.9, 7.0])
    fit = ep.linear_fit(x, y, sigma=0.1)
    Sxx = np.sum((x - x.mean()) ** 2)
    assert fit.u_slope == pytest.approx(0.1 / np.sqrt(Sxx))
    _, u0 = fit.predict(x.mean())
    assert u0 == pytest.approx(0.1 / 2)
    assert fit.dof == 2
    assert fit.weighted is True
    assert fit.chi2_red == pytest.approx(fit.chi2 / 2.0)
    assert "chi2 / dof" in str(fit)


def test_fit_uncertainty_has_correct_coverage():
    rng = np.random.default_rng(10)
    x = np.linspace(0, 5, 8)
    slopes, us = [], []
    for _ in range(2000):
        y = 1.0 + 2.0 * x + rng.normal(0, 0.3, x.size)
        fit = ep.linear_fit(x, y, sigma=0.3)
        slopes.append(fit.slope)
        us.append(fit.u_slope)
    assert np.std(slopes) == pytest.approx(us[0], rel=0.05)


def test_general_linear_fit_recovers_quadratic_and_ill_conditioned_vandermonde():
    x = np.linspace(-1, 1, 9)
    y = 1 - 2 * x + 3 * x**2
    A = np.column_stack([np.ones_like(x), x, x**2])
    beta, cov, chi2, dof = ep.general_linear_fit(A, y, sigma=np.full(9, 0.1))
    assert np.allclose(beta, [1, -2, 3])
    assert chi2 == pytest.approx(0.0, abs=1e-18)
    assert dof == 6
    assert cov.shape == (3, 3)

    # Regression C2: thin-SVD fit stays stable on ill-conditioned polynomial design where inv(AtWA) blows up
    T = np.linspace(500.0, 505.0, 25)
    t_shifted = (T - 500.0) / 5.0
    # Uncentred powers of (T / 500) have condition number ~ 1e11 (inv(AtWA) squares to 1e22 -> singular!)
    A_ill = np.vander(T / 500.0, 5, increasing=True)
    beta_true = np.array([1.0, -2.0, 1.5, -0.5, 0.25])
    y_ill = A_ill @ beta_true
    beta_svd, cov_svd, _, _ = ep.general_linear_fit(A_ill, y_ill, sigma=1e-4)
    assert np.allclose(A_ill @ beta_svd, y_ill, atol=1e-9)
    assert np.all(np.diag(cov_svd) > 0.0)
    assert t_shifted.size == 25


def test_fitting_domain_guards():
    with pytest.raises(ValueError, match="at least three points"):
        ep.linear_fit([0.0, 1.0], [1.0, 3.0])
    with pytest.raises(ValueError, match="at least three points"):
        ep.linear_fit([0.0, 1.0], [1.0, 3.0], sigma=0.1, scale_cov=True)
    with pytest.raises(ValueError, match="strictly positive"):
        ep.linear_fit([0.0, 1.0, 2.0], [1.0, 3.0, 5.0], sigma=-0.1)
    with pytest.raises(np.linalg.LinAlgError):
        ep.general_linear_fit(np.ones((4, 2)), np.arange(4.0), sigma=0.1)

    # Exact 2-point weighted fit has dof == 0; str(fit) and chi2_red must not raise ZeroDivisionError
    fit2 = ep.linear_fit([0.0, 1.0], [1.0, 3.0], sigma=0.1)
    assert fit2.dof == 0
    assert np.isnan(fit2.chi2_red)
    assert "dof = 0" in str(fit2)


# ------------------------------------------------------------------- reporting
@pytest.mark.parametrize(
    ("value", "u", "kwargs", "expected"),
    [
        (9.81234, 0.0234, {"unit": "m/s^2"}, "9.812 ± 0.023 m/s^2"),
        (9.81234, 0.0234, {"sig": 1}, "9.81 ± 0.02"),
        (8540.3, 36.4, {"unit": "kg/m^3"}, "8540 ± 36 kg/m^3"),
        (1234.5, 123.0, {"sig": 1}, "1200 ± 100"),
        (0.50321, 0.0996, {"sig": 1}, "0.5 ± 0.1"),
        (1.3456e-4, 2.1e-6, {"unit": "1/s"}, "(1.346 ± 0.021) × 10^-4 1/s"),
        (-0.0001, 0.02, {}, "0.000 ± 0.020"),
        (6e5, 1.5e7, {"sig": 2}, "(0.1 ± 1.5) × 10^7"),
    ],
)
def test_format_result(value, u, kwargs, expected):
    assert ep.format_result(value, u, **kwargs) == expected


def test_format_concise_and_reporting_guards():
    assert ep.format_concise(9.81234, 0.0234) == "9.812(23)"
    assert ep.format_concise(1.20, 0.05, sig=1) == "1.20(5)"
    assert ep.format_concise(-0.0001, 0.02) == "0.000(20)"
    assert ep.format_concise(1.234e-12, 2.3e-14) == "1.234(23) × 10^-12"
    assert ep.format_concise(1.23e8, 2.3e6) == "1.230(23) × 10^8"

    with pytest.raises(ValueError, match="positive and finite"):
        ep.format_result(1.0, 0.0)
    with pytest.raises(ValueError, match="value must be finite"):
        ep.round_to_uncertainty(float("nan"), 0.1)
    with pytest.raises(ValueError, match="positive integer"):
        ep.format_result(1.23, 0.05, sig=0)


# ----------------------------------------------------------------- sensitivity
def test_elasticities_power_law_and_zero_output_guard():
    f = lambda a, b, c: 3.0 * a**2 * b**-0.5 / c
    assert np.allclose(ep.elasticities(f, [1.3, 2.7, 0.8]), [2, -0.5, -1], atol=1e-8)
    with pytest.raises(ValueError, match="undefined when"):
        ep.elasticities(lambda a, b: a - b, [2.0, 2.0])


def test_sobol_indices_ishigami_and_affine_shift_invariance_regression():
    sample = lambda n, rng: rng.uniform(-np.pi, np.pi, (n, 3))
    res = ep.sobol_indices(ep.ishigami, sample, n=2**14, rng=11, n_boot=50)
    S, ST = ep.ishigami_exact()
    assert np.allclose(res["S"], S, atol=0.03)
    assert np.allclose(res["ST"], ST, atol=0.03)
    assert np.all(res["S_se"] < 0.03)

    # Regression C1: adding a large constant offset +1e4 must leave S and ST invariant to floating-point precision
    res_base = ep.sobol_indices(ep.ishigami, sample, n=4096, rng=42, n_boot=0)
    res_shifted = ep.sobol_indices(
        lambda x1, x2, x3: 1e4 + 3.5 * ep.ishigami(x1, x2, x3),
        sample,
        n=4096,
        rng=42,
        n_boot=0,
    )
    assert np.allclose(res_shifted["S"], res_base["S"], atol=1e-10)
    assert np.allclose(res_shifted["ST"], res_base["ST"], atol=1e-10)


def test_sobol_indices_of_a_linear_model_equal_budget_shares():
    a = np.array([1.0, -2.0, 0.5])
    s = np.array([0.3, 0.2, 1.0])
    f = lambda x1, x2, x3: a[0] * x1 + a[1] * x2 + a[2] * x3
    sample = lambda n, rng: rng.normal(0, s, (n, 3))
    res = ep.sobol_indices(f, sample, n=2**14, rng=12, n_boot=0)
    shares = (a * s) ** 2 / np.sum((a * s) ** 2)
    assert np.allclose(res["S"], shares, atol=0.02)
    assert np.allclose(res["ST"], shares, atol=0.02)


# ---------------------------------------------------------------- extra tools
def test_poisson_interval_known_values_coverage_and_guards():
    lo, hi = ep.poisson_interval(0, cl=0.90)
    assert isinstance(lo, float)
    assert isinstance(hi, float)
    assert lo == 0.0
    assert hi == pytest.approx(2.9957, abs=1e-3)

    lo10, hi10 = ep.poisson_interval(10)
    assert lo10 < 10.0
    assert 10.0 < hi10

    mu = 3.7
    n = np.arange(0, 60)
    lo_arr, hi_arr = ep.poisson_interval(n)
    cover = stats.poisson.pmf(n, mu)[(lo_arr <= mu) & (mu <= hi_arr)].sum()
    assert cover >= 0.6827

    with pytest.raises(ValueError, match="non-negative integer"):
        ep.poisson_interval(-1)
    with pytest.raises(ValueError, match="non-negative integer"):
        ep.poisson_interval(2.5)
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        ep.poisson_interval(5, cl=1.2)


def test_robust_estimators_and_guards():
    x = np.random.default_rng(13).normal(5.0, 2.0, 20_000)
    assert ep.mad(x) == pytest.approx(2.0, rel=0.03)
    assert ep.mad(x, scale="raw") == pytest.approx(2.0 / 1.482602218505602, rel=0.03)
    assert ep.huber_location(x) == pytest.approx(5.0, abs=0.05)
    y = np.concatenate([x[:1000], np.full(100, 100.0)])
    assert abs(ep.huber_location(y) - 5.0) < abs(y.mean() - 5.0) / 10

    with pytest.raises(ValueError, match="scale must be"):
        ep.mad(x, scale="norm")
    with pytest.raises(ValueError, match="c must be positive"):
        ep.huber_location(x, c=0.0)


def test_nonlinear_fit_agrees_with_linear_fit_curve_fit_and_bounds():
    rng = np.random.default_rng(14)
    x = np.linspace(0, 4, 15)
    y = 2.0 + 1.5 * x + rng.normal(0, 0.2, x.size)
    nl = ep.nonlinear_fit(lambda x, a, b: a + b * x, x, y, 0.2, [0, 0])
    lin = ep.linear_fit(x, y, sigma=0.2)
    assert np.allclose(nl.params, [lin.intercept, lin.slope], rtol=1e-6)
    assert np.allclose(nl.cov, lin.cov, rtol=1e-5)
    assert 0.0 <= nl.p_value <= 1.0
    assert nl.correlation.shape == (2, 2)

    f = lambda x, A, k: A * np.exp(-k * x)
    y2 = f(x, 5.0, 0.7) + rng.normal(0, 0.1, x.size)
    nl2 = ep.nonlinear_fit(f, x, y2, 0.1, [4, 1])
    popt, pcov = curve_fit(f, x, y2, p0=[4, 1], sigma=np.full(x.size, 0.1), absolute_sigma=True)
    assert np.allclose(nl2.params, popt, rtol=1e-5)
    assert np.allclose(nl2.cov, pcov, rtol=1e-3)

    # Regression M6(1): bounds must switch automatically to TRF without crashing
    nl_bounded = ep.nonlinear_fit(f, x, y2, 0.1, [4.0, 1.0], bounds=([0.0, 0.0], [20.0, 5.0]))
    assert nl_bounded.success is True
    assert np.allclose(nl_bounded.params, popt, rtol=1e-4)

    with pytest.raises(ValueError, match="strictly positive"):
        ep.nonlinear_fit(f, x, y2, -0.1, [4.0, 1.0])


def test_richardson_and_observed_order_and_oscillatory_guard():
    exact = np.e - 1

    def trap(n):
        xg = np.linspace(0, 1, n + 1)
        yg = np.exp(xg)
        return (xg[1] - xg[0]) * (yg.sum() - 0.5 * (yg[0] + yg[-1]))

    f1, f2, f3 = trap(64), trap(32), trap(16)
    assert ep.observed_order(f1, f2, f3) == pytest.approx(2.0, abs=0.01)
    fx, err = ep.richardson(f1, f2, p=2)
    assert abs(fx - exact) < 1e-3 * abs(f1 - exact)
    assert err == pytest.approx(abs(f1 - exact), rel=0.01)

    # Regression C7: oscillatory sign-reversing differences must raise ValueError, not return fake +2.0
    with pytest.raises(ValueError, match="non-monotone grid differences"):
        ep.observed_order(1.0, 1.1, 0.7, ratio=2.0)
    with pytest.raises(ValueError, match="strictly greater than 1"):
        ep.observed_order(1.0, 1.1, 1.5, ratio=1.0)
    with pytest.raises(ValueError, match="positive and finite"):
        ep.richardson(1.0, 1.2, p=0.0)


# ------------------------------------------- lazy plotting, datasets & hygiene
def test_lazy_plotting_and_ncols_guard():
    code = (
        "import sys, errprop as ep; "
        "assert 'matplotlib' not in sys.modules, 'matplotlib imported eagerly'; "
        "y, u = ep.propagate(lambda a, b: a + b, [1.0, 2.0], [0.3, 0.4]); "
        "assert abs(u - 0.5) < 1e-9; "
        "assert 'matplotlib' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)

    assert len(ep.palette(4)) == 4
    with pytest.raises(ValueError, match="never more than two panels in a row"):
        ep.figure(1, 3)


def test_bundled_lj_md_dataset_loader():
    md = ep.load_lj_md()
    assert md["params"]["N"] == 256
    assert md["time"].shape == (40000,)
    assert md["msd_blocks"].shape == (201, 10)
    assert np.all(np.isfinite(md["P"]))


def test_author_affiliation_metadata_compliance():
    for rel in ("pyproject.toml", "CITATION.cff", "myst.yml", "README.md", "docs/intro.md"):
        txt = (ROOT / rel).read_text(encoding="utf-8")
        assert "School of Engineering and Digital Sciences" not in txt
        assert "yanwei.wang@nu.edu.kz" not in txt
        assert "wangyanwei@gmail.com" in txt
        assert "https://research.nu.edu.kz/en/persons/yanwei-wang/" in txt
        assert "Yanwei Wang" in txt or ("family-names: Wang" in txt and "given-names: Yanwei" in txt)
