# Stratified Validation Report (`errprop` v1.0.0)

Generated deterministically by `python docs/validate.py --write --strict`. **110 / 110** checks passed.

## Summary by Tier

| Tier | Scope | Passed / Total | Status |
|---|---|---:|:-:|
| **Tier 1** | Exact Analytical Closed Forms & Metrological Invariants | 54 / 54 | `PASS` |
| **Tier 2** | External Certified Reference Benchmarks (JCGM 100 Annex H, NIST StRD & SciPy) | 30 / 30 | `PASS` |
| **Tier 3** | Monte Carlo Frequentist Coverage & Asymptotic Statistical Laws | 26 / 26 | `PASS` |

## Tier 1 — Exact Analytical Closed Forms & Metrological Invariants

| Category | Check | Computed | Reference | Criterion | Status |
|---|---|---:|---:|---|:-:|
| GUM Propagation | Quadrature sum a + b uncertainty | `0.5` | `0.5` | `rel = 2.807e-11 <= 1.0e-08` | `PASS` |
| GUM Propagation | Estimate sum a + b | `17` | `17` | `|Δ| = 0.000e+00 <= 1.0e-12` | `PASS` |
| GUM Propagation | Quadrature difference a - b uncertainty | `0.5` | `0.5` | `rel = 0.000e+00 <= 1.0e-08` | `PASS` |
| GUM Propagation | Estimate difference a - b | `7` | `7` | `|Δ| = 0.000e+00 <= 1.0e-12` | `PASS` |
| GUM Propagation | Monomial power-law relative uncertainty | `0.0469042` | `0.0469042` | `rel = 7.219e-11 <= 1.0e-06` | `PASS` |
| Sensitivity | Logarithmic elasticity E_1 | `3` | `3` | `|Δ| = 9.067e-11 <= 1.0e-07` | `PASS` |
| Sensitivity | Logarithmic elasticity E_2 | `-1.5` | `-1.5` | `|Δ| = 2.141e-10 <= 1.0e-07` | `PASS` |
| Sensitivity | Logarithmic elasticity E_3 | `0.5` | `0.5` | `|Δ| = 3.948e-12 <= 1.0e-07` | `PASS` |
| Correlated Propagation | u(a + b) at rho = -0.80 | `0.316228` | `0.316228` | `|Δ| = 4.690e-12 <= 1.0e-08` | `PASS` |
| Correlated Propagation | u(a - b) at rho = -0.80 | `0.761577` | `0.761577` | `|Δ| = 0.000e+00 <= 1.0e-08` | `PASS` |
| Correlated Propagation | u(a + b) at rho = -0.50 | `0.43589` | `0.43589` | `|Δ| = 5.285e-12 <= 1.0e-08` | `PASS` |
| Correlated Propagation | u(a - b) at rho = -0.50 | `0.7` | `0.7` | `|Δ| = 0.000e+00 <= 1.0e-08` | `PASS` |
| Correlated Propagation | u(a + b) at rho = +0.00 | `0.583095` | `0.583095` | `|Δ| = 6.297e-12 <= 1.0e-08` | `PASS` |
| Correlated Propagation | u(a - b) at rho = +0.00 | `0.583095` | `0.583095` | `|Δ| = 0.000e+00 <= 1.0e-08` | `PASS` |
| Correlated Propagation | u(a + b) at rho = +0.50 | `0.7` | `0.7` | `|Δ| = 7.199e-12 <= 1.0e-08` | `PASS` |
| Correlated Propagation | u(a - b) at rho = +0.50 | `0.43589` | `0.43589` | `|Δ| = 0.000e+00 <= 1.0e-08` | `PASS` |
| Correlated Propagation | u(a + b) at rho = +0.95 | `0.790569` | `0.790569` | `|Δ| = 7.932e-12 <= 1.0e-08` | `PASS` |
| Correlated Propagation | u(a - b) at rho = +0.95 | `0.234521` | `0.234521` | `|Δ| = 5.551e-17 <= 1.0e-08` | `PASS` |
| Correlated Propagation | u(a + b) at rho = +1.00 | `0.8` | `0.8` | `|Δ| = 8.010e-12 <= 1.0e-08` | `PASS` |
| Correlated Propagation | u(a - b) at rho = +1.00 | `0.2` | `0.2` | `|Δ| = 5.551e-17 <= 1.0e-08` | `PASS` |
| Multivariate GUM | Vector C_y[0,0] | `0.32` | `0.32` | `|Δ| = 4.737e-12 <= 1.0e-08` | `PASS` |
| Multivariate GUM | Vector C_y[0,1] | `-0.4` | `-0.4` | `|Δ| = 2.368e-12 <= 1.0e-08` | `PASS` |
| Multivariate GUM | Vector C_y[1,0] | `-0.4` | `-0.4` | `|Δ| = 2.368e-12 <= 1.0e-08` | `PASS` |
| Multivariate GUM | Vector C_y[1,1] | `1.48` | `1.48` | `|Δ| = 1.185e-12 <= 1.0e-08` | `PASS` |
| Scale Invariance | Cylinder rel. u at scale 1e-06 | `0.00427496` | `0.00427496` | `rel = 4.405e-12 <= 1.0e-09` | `PASS` |
| Scale Invariance | Cylinder rel. u at scale 1e-03 | `0.00427496` | `0.00427496` | `rel = 3.590e-12 <= 1.0e-09` | `PASS` |
| Scale Invariance | Cylinder rel. u at scale 1e+03 | `0.00427496` | `0.00427496` | `rel = 5.704e-12 <= 1.0e-09` | `PASS` |
| Scale Invariance | Cylinder rel. u at scale 1e+06 | `0.00427496` | `0.00427496` | `rel = 2.079e-12 <= 1.0e-09` | `PASS` |
| Scale Invariance | Zero-point cov scale u(1e12 + 2.5 x) | `5e+06` | `5e+06` | `rel = 0.000e+00 <= 1.0e-07` | `PASS` |
| Uncertainty Budget | Variance shares sum to unity | `1` | `1` | `|Δ| = 0.000e+00 <= 1.0e-12` | `PASS` |
| Uncertainty Budget | Budget u_y equals propagate u_y | `36.5104` | `36.5104` | `rel = 0.000e+00 <= 1.0e-12` | `PASS` |
| Sobol Invariance | Affine shift+scale invariance S_1 | `0.320568` | `0.320568` | `|Δ| = 5.274e-15 <= 1.0e-10` | `PASS` |
| Sobol Invariance | Affine shift+scale invariance ST_1 | `0.590876` | `0.590876` | `|Δ| = 5.884e-15 <= 1.0e-10` | `PASS` |
| Sobol Invariance | Affine shift+scale invariance S_2 | `0.469827` | `0.469827` | `|Δ| = 5.063e-14 <= 1.0e-10` | `PASS` |
| Sobol Invariance | Affine shift+scale invariance ST_2 | `0.441537` | `0.441537` | `|Δ| = 2.665e-15 <= 1.0e-10` | `PASS` |
| Sobol Invariance | Affine shift+scale invariance S_3 | `-0.024547` | `-0.024547` | `|Δ| = 9.402e-15 <= 1.0e-10` | `PASS` |
| Sobol Invariance | Affine shift+scale invariance ST_3 | `0.244258` | `0.244258` | `|Δ| = 2.082e-15 <= 1.0e-10` | `PASS` |
| Ishigami Exact | Exact S_3 == 0 (pure interaction) | `0` | `0` | `|Δ| = 0.000e+00 <= 1.0e-15` | `PASS` |
| Ishigami Exact | Exact ST_2 == S_2 (no x2 interaction) | `0.442411` | `0.442411` | `|Δ| = 0.000e+00 <= 1.0e-15` | `PASS` |
| Ishigami Exact | Sum(S) + V_13/V == 1 | `1` | `1` | `|Δ| = 0.000e+00 <= 1.0e-14` | `PASS` |
| Jackknife Identity | Jackknife mean == sample mean | `2.275` | `2.275` | `|Δ| = 0.000e+00 <= 1.0e-14` | `PASS` |
| Jackknife Identity | Jackknife SE(mean) == s/sqrt(N) | `0.103078` | `0.103078` | `rel = 1.481e-15 <= 1.0e-12` | `PASS` |
| Weighted Mean | Equal-weight mean | `13` | `13` | `|Δ| = 0.000e+00 <= 1.0e-14` | `PASS` |
| Weighted Mean | Equal-weight u_mean | `0.57735` | `0.57735` | `rel = 0.000e+00 <= 1.0e-14` | `PASS` |
| Weighted Mean | Equal-weight chi2_red | `9` | `9` | `|Δ| = 0.000e+00 <= 1.0e-14` | `PASS` |
| Garwood Poisson | n=0 lower bound (90 % CL) | `0` | `0` | `|Δ| = 0.000e+00 <= 1.0e-15` | `PASS` |
| Garwood Poisson | n=0 upper bound == -ln(0.05) | `2.99573` | `2.99573` | `rel = 4.447e-16 <= 1.0e-12` | `PASS` |
| Garwood Poisson | n=0 upper bound == -ln(0.025) | `3.68888` | `3.68888` | `rel = 2.408e-16 <= 1.0e-12` | `PASS` |
| Grid Verification | Observed order on pure O(h^2) sequence | `2` | `2` | `|Δ| = 1.068e-12 <= 1.0e-10` | `PASS` |
| Grid Verification | Richardson extrapolation eliminates O(h^2) | `1` | `1` | `|Δ| = 1.110e-16 <= 1.0e-14` | `PASS` |
| Grid Verification | Richardson error estimate matches true error | `2.5e-05` | `2.5e-05` | `rel = 2.961e-12 <= 1.0e-10` | `PASS` |
| GUM Reporting | Rollover 0.0996 (sig=2) -> u = 0.10 | `0.1` | `0.1` | `|Δ| = 0.000e+00 <= 1.0e-15` | `PASS` |
| GUM Reporting | Rollover 0.0996 (sig=2) -> decimals = 2 | `2` | `2` | `|Δ| = 0.000e+00 <= 1.0e-15` | `PASS` |
| GUM Reporting | Rollover 0.0996 (sig=2) -> value = 1.23 | `1.23` | `1.23` | `|Δ| = 0.000e+00 <= 1.0e-15` | `PASS` |

## Tier 2 — External Certified Reference Benchmarks (JCGM 100 Annex H, NIST StRD & SciPy)

| Category | Check | Computed | Reference | Criterion | Status |
|---|---|---:|---:|---|:-:|
| JCGM 100 GUM H.2 | Resistance R (Ohm) | `127.732` | `127.732` | `|Δ| = 1.699e-04 <= 2.0e-03` | `PASS` |
| JCGM 100 GUM H.2 | Standard uncertainty u(R) (Ohm) | `0.0710714` | `0.071` | `|Δ| = 7.141e-05 <= 2.0e-03` | `PASS` |
| JCGM 100 GUM H.2 | Reactance X (Ohm) | `219.847` | `219.847` | `|Δ| = 4.881e-04 <= 2.0e-03` | `PASS` |
| JCGM 100 GUM H.2 | Standard uncertainty u(X) (Ohm) | `0.295582` | `0.295` | `|Δ| = 5.817e-04 <= 2.0e-03` | `PASS` |
| JCGM 100 GUM H.2 | Impedance Z (Ohm) | `254.26` | `254.26` | `|Δ| = 2.981e-04 <= 2.0e-03` | `PASS` |
| JCGM 100 GUM H.2 | Standard uncertainty u(Z) (Ohm) | `0.236336` | `0.236` | `|Δ| = 3.361e-04 <= 2.0e-03` | `PASS` |
| JCGM 100 GUM H.3 | Calibration intercept y_1 (deg C) | `-0.171204` | `-0.1712` | `|Δ| = 3.790e-06 <= 1.0e-04` | `PASS` |
| JCGM 100 GUM H.3 | Calibration slope y_2 | `0.0021827` | `0.00218` | `|Δ| = 2.698e-06 <= 2.0e-05` | `PASS` |
| JCGM 100 GUM H.3 | u(y_1) (deg C) | `0.0028776` | `0.0029` | `|Δ| = 2.240e-05 <= 1.0e-04` | `PASS` |
| JCGM 100 GUM H.3 | u(y_2) | `0.000667939` | `0.00067` | `|Δ| = 2.061e-06 <= 2.0e-05` | `PASS` |
| JCGM 100 GUM H.3 | Correlation r(y_1, y_2) | `-0.93043` | `-0.93` | `|Δ| = 4.296e-04 <= 2.0e-03` | `PASS` |
| JCGM 100 GUM H.3 | Predicted correction at 30 deg C | `-0.149377` | `-0.1494` | `|Δ| = 2.319e-05 <= 2.0e-04` | `PASS` |
| JCGM 100 GUM H.3 | Prediction uncertainty at 30 deg C | `0.0041386` | `0.0041` | `|Δ| = 3.860e-05 <= 2.0e-04` | `PASS` |
| NIST StRD Norris | Slope vs SciPy linregress | `1.00216` | `1.00216` | `rel = 1.773e-15 <= 1.0e-11` | `PASS` |
| NIST StRD Norris | Intercept vs SciPy linregress | `-0.245324` | `-0.245324` | `rel = 1.400e-12 <= 1.0e-10` | `PASS` |
| NIST StRD Norris | u(slope) vs SciPy stderr | `0.000438702` | `0.000438702` | `rel = 4.822e-12 <= 1.0e-10` | `PASS` |
| NIST StRD Norris | u(intercept) vs SciPy intercept_stderr | `0.237642` | `0.237642` | `rel = 4.822e-12 <= 1.0e-10` | `PASS` |
| SVD Conditioning | Max |A beta - y| on kappa ~ 3.6e9 Vandermonde | `9.99201e-16` | `0` | `|Δ| = 9.992e-16 <= 1.0e-10` | `PASS` |
| SVD Conditioning | SVD fit vs numpy.linalg.lstsq ||Δbeta|| | `3.39413e-08` | `0` | `|Δ| = 3.394e-08 <= 1.0e-04` | `PASS` |
| SVD Conditioning | Noiseless chi2 == 0 | `3.46359e-20` | `0` | `|Δ| = 3.464e-20 <= 1.0e-08` | `PASS` |
| SVD Conditioning | Relative min eigenvalue lambda_min / lambda_max >= -1e-12 | `1.01547e-17` | `-1e-12` | `0.0000 >= -0.0000` | `PASS` |
| NIST StRD Misra1a | Certified b_1 | `238.942` | `238.942` | `rel = 3.382e-08 <= 1.0e-06` | `PASS` |
| NIST StRD Misra1a | Certified b_2 | `0.000550156` | `0.000550156` | `rel = 3.947e-08 <= 1.0e-06` | `PASS` |
| NIST StRD Misra1a | Certified u(b_1) | `2.70694` | `2.70701` | `rel = 2.622e-05 <= 1.0e-04` | `PASS` |
| NIST StRD Misra1a | Certified u(b_2) | `7.26671e-06` | `7.26687e-06` | `rel = 2.188e-05 <= 1.0e-04` | `PASS` |
| NIST StRD Misra1a | Certified residual sum of squares | `0.124551` | `0.124551` | `rel = 3.616e-11 <= 1.0e-06` | `PASS` |
| SciPy Cross-Check | nonlinear_fit cov vs scipy.optimize.curve_fit | `7.32751` | `7.32789` | `rel = 5.222e-05 <= 1.0e-04` | `PASS` |
| SciPy Cross-Check | nonlinear_fit params vs curve_fit | `238.942` | `238.942` | `rel = 3.773e-08 <= 1.0e-06` | `PASS` |
| Lennard-Jones MD | NVE total-energy conservation |ΔE/N| | `0.001125` | `0` | `|Δ| = 1.125e-03 <= 2.0e-03` | `PASS` |
| Lennard-Jones MD | Equilibrated kinetic temperature T* | `0.983606` | `1` | `|Δ| = 1.639e-02 <= 3.0e-02` | `PASS` |

## Tier 3 — Monte Carlo Frequentist Coverage & Asymptotic Statistical Laws

| Category | Check | Computed | Reference | Criterion | Status |
|---|---|---:|---:|---|:-:|
| JCGM 101 Monte Carlo | MC mean vs GUM estimate (cylinder density) | `8540.59` | `8540.53` | `rel = 7.523e-06 <= 1.0e-03` | `PASS` |
| JCGM 101 Monte Carlo | MC std vs GUM standard uncertainty | `36.4206` | `36.5104` | `rel = 2.460e-03 <= 1.5e-02` | `PASS` |
| Frequentist Coverage | Weighted linear_fit slope 1-sigma coverage | `0.692` | `0.6827` | `|Δ| = 9.300e-03 <= 2.5e-02` | `PASS` |
| Frequentist Coverage | Weighted linear_fit prediction(x0) coverage | `0.7` | `0.6827` | `|Δ| = 1.730e-02 <= 2.5e-02` | `PASS` |
| Frequentist Coverage | Unweighted linear_fit Student-t coverage | `0.6928` | `0.6827` | `|Δ| = 1.010e-02 <= 2.5e-02` | `PASS` |
| Garwood Coverage | Exact Poisson coverage at mu=0.3, CL=0.6827 | `0.963064` | `0.6827` | `0.9631 >= 0.6827` | `PASS` |
| Garwood Coverage | Exact Poisson coverage at mu=1.5, CL=0.6827 | `0.934358` | `0.6827` | `0.9344 >= 0.6827` | `PASS` |
| Garwood Coverage | Exact Poisson coverage at mu=4.2, CL=0.6827 | `0.789487` | `0.6827` | `0.7895 >= 0.6827` | `PASS` |
| Garwood Coverage | Exact Poisson coverage at mu=12.0, CL=0.6827 | `0.689388` | `0.6827` | `0.6894 >= 0.6827` | `PASS` |
| Garwood Coverage | Exact Poisson coverage at mu=0.3, CL=0.9000 | `0.963064` | `0.9` | `0.9631 >= 0.9000` | `PASS` |
| Garwood Coverage | Exact Poisson coverage at mu=1.5, CL=0.9000 | `0.981424` | `0.9` | `0.9814 >= 0.9000` | `PASS` |
| Garwood Coverage | Exact Poisson coverage at mu=4.2, CL=0.9000 | `0.957072` | `0.9` | `0.9571 >= 0.9000` | `PASS` |
| Garwood Coverage | Exact Poisson coverage at mu=12.0, CL=0.9000 | `0.916761` | `0.9` | `0.9168 >= 0.9000` | `PASS` |
| Garwood Coverage | Exact Poisson coverage at mu=0.3, CL=0.9500 | `0.996401` | `0.95` | `0.9964 >= 0.9500` | `PASS` |
| Garwood Coverage | Exact Poisson coverage at mu=1.5, CL=0.9500 | `0.981424` | `0.95` | `0.9814 >= 0.9500` | `PASS` |
| Garwood Coverage | Exact Poisson coverage at mu=4.2, CL=0.9500 | `0.973877` | `0.95` | `0.9739 >= 0.9500` | `PASS` |
| Garwood Coverage | Exact Poisson coverage at mu=12.0, CL=0.9500 | `0.958379` | `0.95` | `0.9584 >= 0.9500` | `PASS` |
| Correlated Time Series | AR(1) Sokal integrated autocorrelation time | `6.10626` | `6.16667` | `rel = 9.796e-03 <= 1.2e-01` | `PASS` |
| Correlated Time Series | AR(1) Sokal SEM vs analytical SEM | `0.00958262` | `0.0097003` | `rel = 1.213e-02 <= 1.0e-01` | `PASS` |
| Correlated Time Series | AR(1) Flyvbjerg-Petersen plateau SEM | `0.00982618` | `0.0097003` | `rel = 1.298e-02 <= 1.0e-01` | `PASS` |
| Global Sensitivity | Ishigami MC first-order S_1 | `0.312973` | `0.313905` | `|Δ| = 9.319e-04 <= 2.0e-02` | `PASS` |
| Global Sensitivity | Ishigami MC total-order ST_1 | `0.561909` | `0.557589` | `|Δ| = 4.320e-03 <= 2.0e-02` | `PASS` |
| Global Sensitivity | Ishigami MC first-order S_2 | `0.438296` | `0.442411` | `|Δ| = 4.115e-03 <= 2.0e-02` | `PASS` |
| Global Sensitivity | Ishigami MC total-order ST_2 | `0.441098` | `0.442411` | `|Δ| = 1.313e-03 <= 2.0e-02` | `PASS` |
| Global Sensitivity | Ishigami MC first-order S_3 | `-3.35668e-05` | `0` | `|Δ| = 3.357e-05 <= 2.0e-02` | `PASS` |
| Global Sensitivity | Ishigami MC total-order ST_3 | `0.242597` | `0.243684` | `|Δ| = 1.086e-03 <= 2.0e-02` | `PASS` |
