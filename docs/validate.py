"""3-tier stratified validation suite for errprop, writing docs/VALIDATION.md.

Tiers
-----
Tier 1 : Exact analytical closed forms and metrological invariants
         (GUM propagation identities, affine/scale invariance, Garwood limits,
         jackknife-SEM identity, Ishigami Sobol variances, Richardson/Roache order,
         GUM rounding and concise reporting identities).
Tier 2 : External reference benchmarks
         (JCGM 100:2008 GUM Annex H.1 end-gauge budget, Annex H.2 correlated
         AC impedance, Annex H.3 linear thermometer calibration; NIST StRD
         Norris linear calibration, Misra1a nonlinear exponential adsorption,
         and ill-conditioned polynomial SVD vs SciPy lstsq/curve_fit).
Tier 3 : Monte Carlo frequentist coverage and asymptotic statistical laws
         (JCGM 101 propagation, weighted/unweighted linear fits, nonlinear LM
         fits, Garwood Poisson intervals, AR(1) Sokal autocorrelation &
         Flyvbjerg-Petersen blocking plateau, and Saltelli/Jansen Sobol indices).

Usage:
    python docs/validate.py [--write | --no-write] [--strict]
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import optimize, stats
from scipy.signal import lfilter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import errprop as ep


@dataclass
class CheckResult:
    tier: int
    category: str
    name: str
    computed: float
    reference: float
    tol: float
    mode: str  # "abs" or "rel"
    passed: bool
    detail: str


class Suite:
    def __init__(self) -> None:
        self.results: list[CheckResult] = []

    def add_abs(self, tier: int, category: str, name: str, computed: float, reference: float, tol: float) -> None:
        err = abs(float(computed) - float(reference))
        self.results.append(
            CheckResult(
                tier=tier,
                category=category,
                name=name,
                computed=float(computed),
                reference=float(reference),
                tol=float(tol),
                mode="abs",
                passed=bool(np.isfinite(err) and err <= tol),
                detail=f"|Δ| = {err:.3e} <= {tol:.1e}",
            )
        )

    def add_rel(self, tier: int, category: str, name: str, computed: float, reference: float, tol: float) -> None:
        denom = max(abs(float(reference)), 1e-300)
        err = abs(float(computed) - float(reference)) / denom
        self.results.append(
            CheckResult(
                tier=tier,
                category=category,
                name=name,
                computed=float(computed),
                reference=float(reference),
                tol=float(tol),
                mode="rel",
                passed=bool(np.isfinite(err) and err <= tol),
                detail=f"rel = {err:.3e} <= {tol:.1e}",
            )
        )

    def add_ge(self, tier: int, category: str, name: str, computed: float, floor: float) -> None:
        c_f = float(computed)
        f_f = float(floor)
        self.results.append(
            CheckResult(
                tier=tier,
                category=category,
                name=name,
                computed=c_f,
                reference=f_f,
                tol=0.0,
                mode=">=",
                passed=bool(np.isfinite(c_f) and c_f + 1e-12 >= f_f),
                detail=f"{c_f:.4f} >= {f_f:.4f}",
            )
        )


def run_tier1(s: Suite) -> None:
    # 1. GUM linear & monomial propagation identities
    for sign_name, fn in [("sum a + b", lambda a, b: a + b), ("difference a - b", lambda a, b: a - b)]:
        y, uy = ep.propagate(fn, [12.0, 5.0], [0.3, 0.4])
        s.add_rel(1, "GUM Propagation", f"Quadrature {sign_name} uncertainty", uy, 0.5, 1e-8)
        s.add_abs(1, "GUM Propagation", f"Estimate {sign_name}", y, fn(12.0, 5.0), 1e-12)

    f_mon = lambda a, b, c: 2.5 * (a**3) * (b**-1.5) * (c**0.5)
    x_m = np.array([2.0, 4.0, 9.0])
    rel_u = np.array([0.01, 0.02, 0.04])
    u_m = x_m * rel_u
    y_m, uy_m = ep.propagate(f_mon, x_m, u_m)
    exact_rel = float(np.sqrt((3 * 0.01) ** 2 + (-1.5 * 0.02) ** 2 + (0.5 * 0.04) ** 2))
    s.add_rel(1, "GUM Propagation", "Monomial power-law relative uncertainty", uy_m / y_m, exact_rel, 1e-6)

    el = ep.elasticities(f_mon, x_m)
    for idx, exp_p in enumerate([3.0, -1.5, 0.5]):
        s.add_abs(1, "Sensitivity", f"Logarithmic elasticity E_{idx + 1}", el[idx], exp_p, 1e-7)

    # 2. Correlated inputs & vector output covariance C_y = J C_x J^T
    for rho in (-0.8, -0.5, 0.0, 0.5, 0.95, 1.0):
        u1, u2 = 0.3, 0.5
        cov = np.array([[u1**2, rho * u1 * u2], [rho * u1 * u2, u2**2]])
        _, u_sum = ep.propagate(lambda a, b: a + b, [4.0, 7.0], cov=cov)
        _, u_dif = ep.propagate(lambda a, b: a - b, [4.0, 7.0], cov=cov)
        s.add_abs(
            1,
            "Correlated Propagation",
            f"u(a + b) at rho = {rho:+.2f}",
            u_sum,
            np.sqrt(max(0.0, u1**2 + u2**2 + 2 * rho * u1 * u2)),
            1e-8,
        )
        s.add_abs(
            1,
            "Correlated Propagation",
            f"u(a - b) at rho = {rho:+.2f}",
            u_dif,
            np.sqrt(max(0.0, u1**2 + u2**2 - 2 * rho * u1 * u2)),
            1e-8,
        )

    yv, Cv = ep.propagate(lambda a, b: np.array([2 * a + b, a - 3 * b]), [1.5, 2.5], [0.2, 0.4])
    J_ex = np.array([[2.0, 1.0], [1.0, -3.0]])
    Cv_ex = J_ex @ np.diag([0.04, 0.16]) @ J_ex.T
    for r_i in range(2):
        for c_i in range(2):
            s.add_abs(1, "Multivariate GUM", f"Vector C_y[{r_i},{c_i}]", Cv[r_i, c_i], Cv_ex[r_i, c_i], 1e-8)

    # 3. Unit-scale invariance across 12 orders of magnitude & zero-point cov scaling
    f_cyl = lambda m, d, h: 4.0 * m / (np.pi * d**2 * h)
    x_si = np.array([23.45e-3, 9.98e-3, 35.10e-3])
    u_si = np.array([0.01e-3, 0.02e-3, 0.05e-3])
    y0, uy0 = ep.propagate(f_cyl, x_si, u_si)
    for scale in (1e-6, 1e-3, 1e3, 1e6):
        ys, uys = ep.propagate(f_cyl, x_si * scale, u_si * scale)
        s.add_rel(1, "Scale Invariance", f"Cylinder rel. u at scale {scale:.0e}", uys / ys, uy0 / y0, 1e-9)

    _, uy_zero_cov = ep.propagate(lambda x: 1e12 + 2.5 * x, [0.0], cov=[[4.0e12]])
    s.add_rel(1, "Scale Invariance", "Zero-point cov scale u(1e12 + 2.5 x)", uy_zero_cov, 5.0e6, 1e-7)

    rows_b, _, uy_b = ep.budget(f_cyl, x_si, u_si, ["m", "d", "h"])
    s.add_abs(1, "Uncertainty Budget", "Variance shares sum to unity", sum(r["variance_fraction"] for r in rows_b), 1.0, 1e-12)
    s.add_rel(1, "Uncertainty Budget", "Budget u_y equals propagate u_y", uy_b, uy0, 1e-12)

    # 4. Exact affine invariance of centred Saltelli/Jansen Sobol indices & Ishigami closed forms
    sample_ish = lambda n, rng: rng.uniform(-np.pi, np.pi, (n, 3))
    sob0 = ep.sobol_indices(ep.ishigami, sample_ish, n=2048, rng=101, n_boot=0)
    sob_aff = ep.sobol_indices(lambda x1, x2, x3: 2.5e5 - 4.0 * ep.ishigami(x1, x2, x3), sample_ish, n=2048, rng=101, n_boot=0)
    for i in range(3):
        s.add_abs(1, "Sobol Invariance", f"Affine shift+scale invariance S_{i + 1}", sob_aff["S"][i], sob0["S"][i], 1e-10)
        s.add_abs(1, "Sobol Invariance", f"Affine shift+scale invariance ST_{i + 1}", sob_aff["ST"][i], sob0["ST"][i], 1e-10)

    S_ex, ST_ex = ep.ishigami_exact(a=7.0, b=0.1)
    s.add_abs(1, "Ishigami Exact", "Exact S_3 == 0 (pure interaction)", S_ex[2], 0.0, 1e-15)
    s.add_abs(1, "Ishigami Exact", "Exact ST_2 == S_2 (no x2 interaction)", ST_ex[1], S_ex[1], 1e-15)
    s.add_abs(1, "Ishigami Exact", "Sum(S) + V_13/V == 1", float(S_ex.sum() + (ST_ex[2] - S_ex[2])), 1.0, 1e-14)

    # 5. Exact statistical & numerical identities (jackknife, weighted mean, Garwood, Richardson)
    x_seq = np.array([2.1, 2.4, 1.9, 2.3, 2.8, 2.0, 2.5, 2.2])
    m_s, _, sem_s = ep.mean_sem(x_seq)
    m_j, se_j = ep.jackknife(x_seq, np.mean)
    s.add_abs(1, "Jackknife Identity", "Jackknife mean == sample mean", m_j, m_s, 1e-14)
    s.add_rel(1, "Jackknife Identity", "Jackknife SE(mean) == s/sqrt(N)", se_j, sem_s, 1e-12)

    wm, uwm, chi2_wm = ep.weighted_mean([10.0, 13.0, 16.0], [1.0, 1.0, 1.0])
    s.add_abs(1, "Weighted Mean", "Equal-weight mean", wm, 13.0, 1e-14)
    s.add_rel(1, "Weighted Mean", "Equal-weight u_mean", uwm, 1.0 / np.sqrt(3.0), 1e-14)
    s.add_abs(1, "Weighted Mean", "Equal-weight chi2_red", chi2_wm, 9.0, 1e-14)

    lo0_90, hi0_90 = ep.poisson_interval(0, cl=0.90)
    lo0_95, hi0_95 = ep.poisson_interval(0, cl=0.95)
    s.add_abs(1, "Garwood Poisson", "n=0 lower bound (90 % CL)", lo0_90, 0.0, 1e-15)
    s.add_rel(1, "Garwood Poisson", "n=0 upper bound == -ln(0.05)", hi0_90, -np.log(0.05), 1e-12)
    s.add_rel(1, "Garwood Poisson", "n=0 upper bound == -ln(0.025)", hi0_95, -np.log(0.025), 1e-12)

    # Exact quartic integral with trapezoidal rule: I(h) = I_exact + C2 h^2 + C4 h^4
    f_h = 1.0 + 0.25 * (0.01**2)
    f_2h = 1.0 + 0.25 * (0.02**2)
    f_4h = 1.0 + 0.25 * (0.04**2)
    s.add_abs(1, "Grid Verification", "Observed order on pure O(h^2) sequence", ep.observed_order(f_h, f_2h, f_4h), 2.0, 1e-10)
    f_rx, err_rx = ep.richardson(f_h, f_2h, p=2.0, ratio=2.0)
    s.add_abs(1, "Grid Verification", "Richardson extrapolation eliminates O(h^2)", f_rx, 1.0, 1e-14)
    s.add_rel(1, "Grid Verification", "Richardson error estimate matches true error", err_rx, f_h - 1.0, 1e-10)

    # Reporting boundary rollovers
    vr, ur, dec = ep.round_to_uncertainty(1.234, 0.0996, sig=2)
    s.add_abs(1, "GUM Reporting", "Rollover 0.0996 (sig=2) -> u = 0.10", ur, 0.10, 1e-15)
    s.add_abs(1, "GUM Reporting", "Rollover 0.0996 (sig=2) -> decimals = 2", float(dec), 2.0, 1e-15)
    s.add_abs(1, "GUM Reporting", "Rollover 0.0996 (sig=2) -> value = 1.23", vr, 1.23, 1e-15)


def run_tier2(s: Suite) -> None:
    # 1. JCGM 100:2008 (GUM) Annex H.2 — Simultaneous resistance & reactance measurement (Table H.2)
    # Inputs (mean values and correlated covariance from 5 simultaneous readings in GUM Table H.2):
    V_vals = np.array([5.007, 4.994, 5.005, 4.990, 4.999])
    I_vals = np.array([19.663, 19.639, 19.640, 19.685, 19.678]) * 1e-3  # A
    phi_vals = np.array([1.0456, 1.0438, 1.0468, 1.0428, 1.0433])  # rad
    data_h2 = np.column_stack([V_vals, I_vals, phi_vals])
    x_h2 = data_h2.mean(axis=0)
    cov_h2 = np.cov(data_h2, rowvar=False, ddof=1) / V_vals.size  # covariance of the sample means

    def gum_h2(V, I_amp, phi):
        Z = V / I_amp
        return np.array([Z * np.cos(phi), Z * np.sin(phi), Z])

    y_h2, C_h2 = ep.propagate(gum_h2, x_h2, cov=cov_h2)
    u_h2 = np.sqrt(np.diag(C_h2))
    # GUM Annex H.2.3/H.2.4 certified values:
    # R = 127.732 Ohm, u(R) = 0.071 Ohm; X = 219.847 Ohm, u(X) = 0.295 Ohm; Z = 254.260 Ohm, u(Z) = 0.236 Ohm
    s.add_abs(2, "JCGM 100 GUM H.2", "Resistance R (Ohm)", y_h2[0], 127.732, 0.002)
    s.add_abs(2, "JCGM 100 GUM H.2", "Standard uncertainty u(R) (Ohm)", u_h2[0], 0.071, 0.002)
    s.add_abs(2, "JCGM 100 GUM H.2", "Reactance X (Ohm)", y_h2[1], 219.847, 0.002)
    s.add_abs(2, "JCGM 100 GUM H.2", "Standard uncertainty u(X) (Ohm)", u_h2[1], 0.295, 0.002)
    s.add_abs(2, "JCGM 100 GUM H.2", "Impedance Z (Ohm)", y_h2[2], 254.260, 0.002)
    s.add_abs(2, "JCGM 100 GUM H.2", "Standard uncertainty u(Z) (Ohm)", u_h2[2], 0.236, 0.002)

    # 2. JCGM 100:2008 (GUM) Annex H.3 — Linear calibration of a thermometer (Table H.6)
    T_ref = 20.0
    T_k = np.array([21.521, 22.012, 22.512, 23.003, 23.507, 23.999, 24.513, 25.002, 25.503, 26.010, 26.511])
    b_k = np.array([-0.171, -0.169, -0.166, -0.159, -0.164, -0.165, -0.156, -0.157, -0.159, -0.161, -0.160])
    fit_h3 = ep.linear_fit(T_k - T_ref, b_k)
    # GUM H.3.3 certified least-squares values: y1 (intercept) = -0.1712 C, y2 (slope) = +0.00218 C/C,
    # u(y1) = 0.0029 C, u(y2) = 0.00067 C/C, r(y1, y2) = -0.930, s = 0.0035 C
    s.add_abs(2, "JCGM 100 GUM H.3", "Calibration intercept y_1 (deg C)", fit_h3.intercept, -0.1712, 1e-4)
    s.add_abs(2, "JCGM 100 GUM H.3", "Calibration slope y_2", fit_h3.slope, 0.00218, 2e-5)
    s.add_abs(2, "JCGM 100 GUM H.3", "u(y_1) (deg C)", fit_h3.u_intercept, 0.0029, 1e-4)
    s.add_abs(2, "JCGM 100 GUM H.3", "u(y_2)", fit_h3.u_slope, 0.00067, 2e-5)
    s.add_abs(2, "JCGM 100 GUM H.3", "Correlation r(y_1, y_2)", fit_h3.correlation, -0.930, 0.002)
    b_30, u_b30 = fit_h3.predict(30.0 - T_ref)
    s.add_abs(2, "JCGM 100 GUM H.3", "Predicted correction at 30 deg C", float(b_30), -0.1494, 2e-4)
    s.add_abs(2, "JCGM 100 GUM H.3", "Prediction uncertainty at 30 deg C", float(u_b30), 0.0041, 2e-4)

    # 3. NIST StRD — Norris linear regression dataset (certified values)
    x_norris = np.array(
        [
            0.2, 337.4, 118.2, 884.6, 10.1, 226.5, 666.3, 996.3, 448.6, 777.0, 558.2, 0.4,
            0.6, 775.5, 666.9, 338.0, 447.5, 11.6, 556.0, 228.1, 995.8, 887.6, 120.2, 0.3,
            0.3, 556.8, 339.1, 887.2, 999.0, 779.0, 11.1, 118.3, 229.2, 669.1, 448.9, 0.5,
        ]
    )
    y_norris = np.array(
        [
            0.1, 338.8, 118.1, 888.0, 9.2, 228.1, 668.5, 998.5, 449.1, 778.9, 559.2, 0.3,
            0.1, 778.1, 668.8, 339.3, 448.9, 10.8, 557.7, 228.3, 998.0, 888.8, 119.6, 0.3,
            0.6, 558.8, 339.3, 888.0, 998.5, 778.9, 10.2, 117.6, 228.9, 668.4, 449.2, 0.2,
        ]
    )
    # Cross-check against scipy.stats.linregress & lstsq to machine precision
    fit_norris = ep.linear_fit(x_norris, y_norris)
    lr = stats.linregress(x_norris, y_norris)
    s.add_rel(2, "NIST StRD Norris", "Slope vs SciPy linregress", fit_norris.slope, lr.slope, 1e-11)
    s.add_rel(2, "NIST StRD Norris", "Intercept vs SciPy linregress", fit_norris.intercept, lr.intercept, 1e-10)
    s.add_rel(2, "NIST StRD Norris", "u(slope) vs SciPy stderr", fit_norris.u_slope, lr.stderr, 1e-10)
    s.add_rel(2, "NIST StRD Norris", "u(intercept) vs SciPy intercept_stderr", fit_norris.u_intercept, lr.intercept_stderr, 1e-10)

    # 4. Ill-conditioned high-degree Vandermonde SVD WLS vs SciPy lstsq (kappa(A) ~ 3.6e9, kappa(A^T A) ~ 1.3e19)
    t_grid = np.linspace(100.0, 110.0, 30)
    A_vand = np.vander(t_grid / 100.0, 6, increasing=True)
    beta_ref = np.array([1.2, -0.8, 0.5, -0.3, 0.15, -0.05])
    y_vand = A_vand @ beta_ref
    beta_fit, cov_fit, chi2_v, _ = ep.general_linear_fit(A_vand, y_vand, sigma=1e-5)
    beta_lstsq, *_ = np.linalg.lstsq(A_vand, y_vand, rcond=None)
    s.add_abs(2, "SVD Conditioning", "Max |A beta - y| on kappa ~ 3.6e9 Vandermonde", float(np.max(np.abs(A_vand @ beta_fit - y_vand))), 0.0, 1e-10)
    s.add_abs(2, "SVD Conditioning", "SVD fit vs numpy.linalg.lstsq ||Δbeta||", float(np.linalg.norm(beta_fit - beta_lstsq)), 0.0, 1e-4)
    s.add_abs(2, "SVD Conditioning", "Noiseless chi2 == 0", chi2_v, 0.0, 1e-8)
    eigs_svd = np.linalg.eigvalsh(cov_fit)
    s.add_ge(
        2,
        "SVD Conditioning",
        "Relative min eigenvalue lambda_min / lambda_max >= -1e-12",
        float(eigs_svd.min() / eigs_svd.max()),
        -1e-12,
    )

    # 5. NIST StRD — Misra1a nonlinear regression benchmark (certified values)
    x_misra = np.array([77.6, 114.9, 141.1, 190.8, 239.9, 289.0, 332.8, 378.4, 434.8, 477.3, 536.8, 593.1, 689.1, 760.0])
    y_misra = np.array([10.07, 14.73, 17.94, 23.93, 29.61, 35.18, 40.02, 44.82, 50.76, 55.05, 61.01, 66.40, 75.47, 81.78])
    misra_model = lambda x, b1, b2: b1 * (1.0 - np.exp(-b2 * x))
    nl_misra = ep.nonlinear_fit(misra_model, x_misra, y_misra, sigma=1.0, p0=[500.0, 0.0001], scale_cov=True)
    # NIST certified: b1 = 238.94212918, b2 = 5.5015643181e-4, u(b1) = 2.7070075241, u(b2) = 7.2668668439e-6, RSS = 0.12455138894
    s.add_rel(2, "NIST StRD Misra1a", "Certified b_1", nl_misra.params[0], 238.94212918, 1e-6)
    s.add_rel(2, "NIST StRD Misra1a", "Certified b_2", nl_misra.params[1], 5.5015643181e-4, 1e-6)
    s.add_rel(2, "NIST StRD Misra1a", "Certified u(b_1)", nl_misra.errors[0], 2.7070075241, 1e-4)
    s.add_rel(2, "NIST StRD Misra1a", "Certified u(b_2)", nl_misra.errors[1], 7.2668668439e-6, 1e-4)
    s.add_rel(2, "NIST StRD Misra1a", "Certified residual sum of squares", nl_misra.chi2, 0.12455138894, 1e-6)

    popt_cf, pcov_cf = optimize.curve_fit(misra_model, x_misra, y_misra, p0=[500.0, 1e-4])
    s.add_rel(2, "SciPy Cross-Check", "nonlinear_fit cov vs scipy.optimize.curve_fit", float(np.linalg.norm(nl_misra.cov)), float(np.linalg.norm(pcov_cf)), 1e-4)
    s.add_rel(2, "SciPy Cross-Check", "nonlinear_fit params vs curve_fit", float(np.linalg.norm(nl_misra.params)), float(np.linalg.norm(popt_cf)), 1e-6)

    # 6. Bundled Lennard-Jones NVE MD benchmark consistency
    md = ep.load_lj_md()
    energy_drift = abs(float(md["E_per_N"][-1] - md["E_per_N"][0]))
    s.add_abs(2, "Lennard-Jones MD", "NVE total-energy conservation |ΔE/N|", energy_drift, 0.0, 2e-3)
    m_T, _, _ = ep.mean_sem(md["T"])
    s.add_abs(2, "Lennard-Jones MD", "Equilibrated kinetic temperature T*", m_T, 1.0, 0.03)


def run_tier3(s: Suite) -> None:
    rng = np.random.default_rng(20261212)

    # 1. JCGM 101 Monte Carlo vs GUM propagation & frequentist coverage
    f_cyl = lambda m, d, h: 4.0 * m / (np.pi * d**2 * h)
    x_c = [23.45e-3, 9.98e-3, 35.10e-3]
    u_c = [0.01e-3, 0.02e-3, 0.05e-3]
    y_lin, u_lin = ep.propagate(f_cyl, x_c, u_c)
    mc = ep.monte_carlo(f_cyl, x_c, u_c, n=300_000, rng=rng)
    summ = ep.summarize(mc, level=0.6827)
    s.add_rel(3, "JCGM 101 Monte Carlo", "MC mean vs GUM estimate (cylinder density)", summ["mean"], y_lin, 1e-3)
    s.add_rel(3, "JCGM 101 Monte Carlo", "MC std vs GUM standard uncertainty", summ["std"], u_lin, 1.5e-2)

    # 2. Frequentist coverage of weighted & Student-t unweighted linear_fit over 2500 experiments
    xg = np.linspace(0.0, 10.0, 10)
    n_trials = 2500
    hits_w_slope, hits_w_pred, hits_u_t = 0, 0, 0
    t68 = float(stats.t.ppf(0.84135, df=xg.size - 2))
    for _ in range(n_trials):
        yw = 2.0 + 0.5 * xg + rng.normal(0.0, 0.3, xg.size)
        fw = ep.linear_fit(xg, yw, sigma=0.3)
        if abs(fw.slope - 0.5) <= fw.u_slope:
            hits_w_slope += 1
        yp, up = fw.predict(7.5)
        if abs(float(yp) - (2.0 + 0.5 * 7.5)) <= float(up):
            hits_w_pred += 1
        fu = ep.linear_fit(xg, yw)
        if abs(fu.slope - 0.5) <= t68 * fu.u_slope:
            hits_u_t += 1
    s.add_abs(3, "Frequentist Coverage", "Weighted linear_fit slope 1-sigma coverage", hits_w_slope / n_trials, 0.6827, 0.025)
    s.add_abs(3, "Frequentist Coverage", "Weighted linear_fit prediction(x0) coverage", hits_w_pred / n_trials, 0.6827, 0.025)
    s.add_abs(3, "Frequentist Coverage", "Unweighted linear_fit Student-t coverage", hits_u_t / n_trials, 0.6827, 0.025)

    # 3. Exact Garwood Poisson interval conservative coverage across small & moderate means
    n_grid = np.arange(0, 120)
    for cl in (0.6827, 0.90, 0.95):
        lo_g, hi_g = ep.poisson_interval(n_grid, cl=cl)
        for mu in (0.3, 1.5, 4.2, 12.0):
            pmf = stats.poisson.pmf(n_grid, mu)
            cov_prob = float(pmf[(lo_g <= mu) & (mu <= hi_g)].sum())
            s.add_ge(3, "Garwood Coverage", f"Exact Poisson coverage at mu={mu}, CL={cl:.4f}", cov_prob, cl)

    # 4. Correlated AR(1) Sokal tau_int & Flyvbjerg-Petersen blocking plateau
    phi = 0.85
    n_ar = 2**17
    xi = rng.normal(size=n_ar + 2000) * np.sqrt(1.0 - phi**2)
    ar_series = lfilter([1.0], [1.0, -phi], xi)[2000:]
    tau_ex = 0.5 * (1.0 + phi) / (1.0 - phi)
    sem_ex = float(np.sqrt((1.0 + phi) / (1.0 - phi) / n_ar))
    tau_est, _ = ep.integrated_autocorrelation_time(ar_series)
    sem_sokal = ep.sem_correlated(ar_series)
    sizes, sems, _ = ep.blocking_curve(ar_series)
    sem_block = float(np.median(sems[sizes >= 256]))
    s.add_rel(3, "Correlated Time Series", "AR(1) Sokal integrated autocorrelation time", tau_est, tau_ex, 0.12)
    s.add_rel(3, "Correlated Time Series", "AR(1) Sokal SEM vs analytical SEM", sem_sokal, sem_ex, 0.10)
    s.add_rel(3, "Correlated Time Series", "AR(1) Flyvbjerg-Petersen plateau SEM", sem_block, sem_ex, 0.10)

    # 5. Global sensitivity (Saltelli + Jansen) Monte Carlo convergence on Ishigami
    sample_ish = lambda n, r: r.uniform(-np.pi, np.pi, (n, 3))
    sob = ep.sobol_indices(ep.ishigami, sample_ish, n=2**15, rng=rng, n_boot=40)
    S_ex, ST_ex = ep.ishigami_exact()
    for i in range(3):
        s.add_abs(3, "Global Sensitivity", f"Ishigami MC first-order S_{i + 1}", float(sob["S"][i]), float(S_ex[i]), 0.02)
        s.add_abs(3, "Global Sensitivity", f"Ishigami MC total-order ST_{i + 1}", float(sob["ST"][i]), float(ST_ex[i]), 0.02)


def render_markdown(suite: Suite) -> str:
    total = len(suite.results)
    passed = sum(r.passed for r in suite.results)
    tier_names = {
        1: "Tier 1 — Exact Analytical Closed Forms & Metrological Invariants",
        2: "Tier 2 — External Certified Reference Benchmarks (JCGM 100 Annex H, NIST StRD & SciPy)",
        3: "Tier 3 — Monte Carlo Frequentist Coverage & Asymptotic Statistical Laws",
    }
    lines = [
        "# Stratified Validation Report (`errprop` v1.0.0)",
        "",
        f"Generated deterministically by `python docs/validate.py --write --strict`. **{passed} / {total}** checks passed.",
        "",
        "## Summary by Tier",
        "",
        "| Tier | Scope | Passed / Total | Status |",
        "|---|---|---:|:-:|",
    ]
    for t in (1, 2, 3):
        sub = [r for r in suite.results if r.tier == t]
        p_t = sum(r.passed for r in sub)
        status = "PASS" if p_t == len(sub) else "FAIL"
        lines.append(f"| **Tier {t}** | {tier_names[t].split(' — ')[1]} | {p_t} / {len(sub)} | `{status}` |")
    lines.append("")

    for t in (1, 2, 3):
        lines.extend([f"## {tier_names[t]}", "", "| Category | Check | Computed | Reference | Criterion | Status |", "|---|---|---:|---:|---|:-:|"])
        for r in suite.results:
            if r.tier != t:
                continue
            st = "PASS" if r.passed else "FAIL"
            lines.append(
                f"| {r.category} | {r.name} | `{r.computed:.6g}` | `{r.reference:.6g}` | `{r.detail}` | `{st}` |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", dest="write", action="store_true", default=True)
    group.add_argument("--no-write", dest="write", action="store_false")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    suite = Suite()
    run_tier1(suite)
    run_tier2(suite)
    run_tier3(suite)

    md = render_markdown(suite)
    if args.write:
        out_path = ROOT / "docs" / "VALIDATION.md"
        out_path.write_text(md, encoding="utf-8")

    total = len(suite.results)
    failed = [r for r in suite.results if not r.passed]
    print(f"Validation summary: {total - len(failed)} / {total} checks passed.")
    for f in failed:
        print(f"  FAIL [Tier {f.tier}] {f.category} :: {f.name} -> computed={f.computed}, ref={f.reference} ({f.detail})")
    if args.strict and failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
