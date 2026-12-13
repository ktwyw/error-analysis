# Notation and Metrological Conventions

Throughout the 26 chapters, 26 worked-solution notebooks, and the `errprop`
package, terminology follows **JCGM 100:2008** (*Evaluation of measurement
data — Guide to the expression of uncertainty in measurement*, the GUM) and its
supplements **JCGM 101:2008** (Monte Carlo propagation of distributions) and
**JCGM 102:2011** (multivariate output models).

Unless explicitly stated otherwise, the number written after $\pm$ (or in
parentheses in concise notation) is a **standard uncertainty** $u$ — one
estimated standard deviation of the state-of-knowledge distribution of the
measurand.

## Core Measurement and Propagation Symbols

| Symbol | Meaning | Units / Dimension |
|---|---|---|
| $x_i$ | Best estimate of the $i$-th input quantity $X_i$ | input unit $[X_i]$ |
| $u(x_i)$ or $u_i$ | Standard uncertainty of $x_i$ (Type A or Type B) | $[X_i]$ |
| $u(x_i, x_j)$ | Covariance between input estimates $x_i$ and $x_j$ | $[X_i][X_j]$ |
| $r(x_i, x_j)$ or $\rho_{ij}$ | Correlation coefficient $u(x_i, x_j) / \bigl(u_i u_j\bigr) \in [-1, 1]$ | dimensionless $(-)$ |
| $\mathsf{C}_x$ | Symmetric positive semi-definite input covariance matrix $(m \times m)$ | $[X_i][X_j]$ |
| $y = f(x_1, \dots, x_m)$ | Measurement model mapping inputs $\mathbf{x}$ to output(s) $\mathbf{y}$ | output unit $[Y]$ |
| $c_i = \partial f / \partial x_i$ | Sensitivity coefficient evaluated at $\mathbf{x}$ | $[Y] / [X_i]$ |
| $E_i = (x_i / y)\,\partial f / \partial x_i$ | Dimensionless logarithmic elasticity ($y \neq 0$) | dimensionless $(-)$ |
| $\mathsf{J}$ | Jacobian matrix with entries $J_{ki} = \partial f_k / \partial x_i$ | $[Y_k] / [X_i]$ |
| $u_c(y)$ or $u_y$ | Combined standard uncertainty of a scalar output $y$ | $[Y]$ |
| $\mathsf{C}_y = \mathsf{J}\,\mathsf{C}_x\,\mathsf{J}^{\mathsf{T}}$ | First-order output covariance matrix | $[Y_k][Y_l]$ |
| $U = k\,u_c(y)$ | Expanded uncertainty with coverage factor $k$ | $[Y]$ |

## Probability, Sampling and Regression Symbols

| Symbol | Meaning | Units / Dimension |
|---|---|---|
| $N$ | Number of observations or grid points | dimensionless $(-)$ |
| $\bar{x} = \frac{1}{N}\sum_{i=1}^N x_i$ | Arithmetic sample mean | $[X]$ |
| $s = \sqrt{\frac{1}{N - 1}\sum_{i=1}^N (x_i - \bar{x})^2}$ | Sample standard deviation (`ddof=1`) | $[X]$ |
| $s(\bar{x}) = s / \sqrt{N}$ | Standard error of the mean for independent readings | $[X]$ |
| $\nu$ | Degrees of freedom (e.g. $N - 1$, $N - p$, or Welch–Satterthwaite $\nu_{\mathrm{eff}}$) | dimensionless $(-)$ |
| $\mathsf{A}$ | Linear design matrix of shape $(N, p)$ in $\mathbf{y} = \mathsf{A}\boldsymbol{\beta} + \boldsymbol{\varepsilon}$ | $[Y] / [\beta_j]$ |
| $\mathsf{W} = \operatorname{diag}(1 / \sigma_i^2)$ | Inverse-variance weight matrix | $[Y]^{-2}$ |
| $\chi^2 = \sum_{i=1}^N \bigl((y_i - \hat{y}_i) / \sigma_i\bigr)^2$ | Weighted residual sum of squares (Pearson/Neyman/Gaussian $\chi^2$) | dimensionless $(-)$ |
| $\chi^2_{\nu} = \chi^2 / \nu$ | Reduced chi-square statistic ($\mathbb{E}[\chi^2_{\nu}] = 1$ under the true model) | dimensionless $(-)$ |
| $\chi^2_{\lambda} = 2\sum_{i=1}^B \bigl[\mu_i - n_i + n_i\ln(n_i / \mu_i)\bigr]$ | Baker–Cousins Poisson likelihood deviance | dimensionless $(-)$ |

## Correlated Data, Global Sensitivity and Numerical Error Symbols

| Symbol | Meaning | Units / Dimension |
|---|---|---|
| $\rho(t)$ | Normalised autocorrelation function at lag $t$ ($\rho(0) = 1$) | dimensionless $(-)$ |
| $\tau_{\mathrm{int}} = \frac{1}{2} + \sum_{t \ge 1}\rho(t)$ | Integrated autocorrelation time ($\tau_{\mathrm{int}} = 1/2$ for white noise) | sampling steps $(-)$ |
| $N_{\mathrm{eff}} = N / (2\tau_{\mathrm{int}})$ | Effective number of independent samples | dimensionless $(-)$ |
| $b, n_b$ | Block length and number of non-overlapping blocks ($n_b = \lfloor N / b \rfloor$) | steps / count $(-)$ |
| $S_i = V_i / \operatorname{Var}(Y)$ | First-order (main-effect) Sobol sensitivity index | dimensionless $(-)$ |
| $S_{Ti} = \mathbb{E}[\operatorname{Var}(Y \mid \mathbf{X}_{\sim i})] / \operatorname{Var}(Y)$ | Total-effect Sobol sensitivity index ($0 \le S_i \le S_{Ti} \le 1$) | dimensionless $(-)$ |
| $h, r, p$ | Discretisation step size, grid refinement ratio ($r > 1$), and asymptotic order | step unit / $(-)$ |
| $x_C, x_D$ | Currie decision threshold (Type I rate $\alpha$) and detection limit (Type II rate $\beta$) | concentration unit |
| $C_p, C_{pk}$ | Process capability and centred capability indices | dimensionless $(-)$ |
