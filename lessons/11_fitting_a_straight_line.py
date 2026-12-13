# %% [markdown]
# # 11. Fitting a straight line
#
# **Track:** core &nbsp;·&nbsp; **Prerequisites:** Chapters 1, 3 and 4
#
# **Reading:** Taylor, ch. 8 · Bevington & Robinson, ch. 6 · Fornasini, ch.
# 10.3–10.4 · Rouaud, ch. II.C
#
# Physical constants and material properties are rarely extracted from a single
# pair of readings; instead they emerge as slopes or intercepts of linear
# relationships — Hookean spring compliance from extension versus load, ohmic
# resistance from voltage versus current, or a first-order kinetic rate constant
# from log-concentration versus time. Fitting a straight line combines all $N$
# observations simultaneously, reveals systematic model departures through
# residual structure, and yields rigorously propagated parameter uncertainties.
#
# ## Learning Objectives
#
# By the end of this chapter, you will be able to:
# * **Conceptual:** Derive unweighted and inverse-variance weighted straight-line
#   least squares, explain why the optimal line pivots through the weighted
#   centroid $(\bar{x}_w, \bar{y}_w)$, interpret reduced chi-square $\chi^2_\nu$,
#   and diagnose unmodelled nonlinearity from residual plots rather than $R^2$.
# * **Algorithmic:** Implement centered normal-equation sums $(S_{xx}, S_{xy})$
#   and whitened thin singular-value decomposition (SVD) transparently in NumPy
#   before invoking `ep.linear_fit`.
# * **Verification:** Verify exact machine-precision agreement between closed-form
#   sums, thin SVD, and `ep.linear_fit`, and audit analytical slope uncertainties
#   and finite-sample interval coverage against repeated Monte Carlo experiments.
#
# ## Physical Principles and Statistical Foundations
#
# Given $N$ paired measurements $(x_i, y_i)$ where the independent variable $x_i$
# (such as gravitational load $F_i = m_i g$ in newtons) has negligible error
# relative to $y_i$ (such as pointer displacement in metres) and each $y_i$ has
# independent Gaussian error of standard deviation $\sigma_i$, the negative
# log-likelihood (Section 7.3) reduces up to an additive constant to half the
# weighted residual sum of squares
#
# $$ \chi^2(a, b) = \sum_{i=1}^{N} w_i\,(y_i - a - b x_i)^2, \qquad w_i = \frac{1}{\sigma_i^2} . $$
#
# Defining $W = \sum_{i=1}^N w_i$, weighted centroids $\bar{x}_w = \sum w_i x_i / W$
# and $\bar{y}_w = \sum w_i y_i / W$, and centered sums
# $S_{xx} = \sum w_i (x_i - \bar{x}_w)^2$ and
# $S_{xy} = \sum w_i (x_i - \bar{x}_w)(y_i - \bar{y}_w)$, stationarity
# $\partial\chi^2/\partial a = \partial\chi^2/\partial b = 0$ yields
#
# $$ \hat{b} = \frac{S_{xy}}{S_{xx}}, \qquad \hat{a} = \bar{y}_w - \hat{b}\,\bar{x}_w,
#    \qquad u_b^2 = \frac{1}{S_{xx}}, \qquad u_a^2 = \frac{1}{W} + \frac{\bar{x}_w^2}{S_{xx}} . $$
#
# When all points share an unknown common scatter $\sigma$, setting $w_i = 1$
# recovers unweighted least squares and $\sigma^2$ is estimated with $\nu = N - 2$
# degrees of freedom from the residuals $r_i = y_i - \hat{a} - \hat{b} x_i$ via
# $s^2 = \frac{1}{N - 2}\sum_{i=1}^N r_i^2$.
#
# | Symbol | Meaning | Units |
# |---|---|---|
# | $x_i,\ F_i$ | Independent variable (e.g. applied load $m_i g$ in newtons) | $[x]$ or $\mathrm{N}$ |
# | $y_i$ | Dependent measured response (e.g. pointer position) | $[y]$ or $\mathrm{m}$ |
# | $\sigma_i,\ w_i$ | Pointwise standard uncertainty and inverse-variance weight $1/\sigma_i^2$ | $[y],\ [y]^{-2}$ |
# | $a,\ b$ | Fitted intercept and slope (e.g. compliance $1/k$ of a spring) | $[y],\ [y]/[x]$ |
# | $S_{xx},\ S_{xy}$ | Weighted centered sum of squares and cross-products | $[x]^2/[y]^2,\ [x]/[y]$ |
# | $r_i$ | Pointwise vertical residual $y_i - \hat{a} - \hat{b}x_i$ | $[y]$ or $\mathrm{mm}$ |
# | $\chi^2,\ \chi^2_\nu$ | Minimum chi-square and reduced chi-square $\chi^2/(N - 2)$ | $-,\ -$ |

# %%
if (_ip := sys.modules.get("IPython")) is not None and (_sh := _ip.get_ipython()) is not None:
    _sh.run_line_magic("matplotlib", "inline")
    ep.use_style()

rng = np.random.default_rng(4)

# %% [markdown]
# ## 11.1 The principle of least squares
#
# For unweighted measurements sharing a common standard uncertainty $\sigma$,
# minimising $S(a, b) = \sum_{i=1}^N (y_i - a - b x_i)^2$ requires
#
# $$ \frac{\partial S}{\partial a} = -2\sum_{i=1}^{N} (y_i - a - b x_i) = 0, \qquad
#    \frac{\partial S}{\partial b} = -2\sum_{i=1}^{N} x_i (y_i - a - b x_i) = 0 . $$
#
# The first equation gives $\hat{a} = \bar{y} - \hat{b}\bar{x}$: every ordinary
# least-squares line passes directly through the data centroid $(\bar{x}, \bar{y})$.
# Substituting $\hat{a}$ into the second equation yields $\hat{b} = S_{xy}/S_{xx}$
# with unweighted sums $S_{xx} = \sum (x_i - \bar{x})^2$ and
# $S_{xy} = \sum (x_i - \bar{x})(y_i - \bar{y})$.
#
# ## 11.2 Uncertainties of slope and intercept
#
# Because $\sum_i (x_i - \bar{x}) = 0$, the slope is an exact linear combination
# of the independent measurements $y_i$,
#
# $$ \hat{b} = \sum_{i=1}^{N} k_i\,y_i, \qquad k_i = \frac{x_i - \bar{x}}{S_{xx}} , $$
#
# so first-order variance propagation (Chapter 3) holds without truncation error:
#
# $$ u_b^2 = \sum_{i=1}^{N} k_i^2 \sigma^2 = \frac{\sigma^2}{S_{xx}}, \qquad
#    u_a^2 = \sum_{i=1}^{N}\left(\frac{1}{N} - \bar{x}\,k_i\right)^2 \sigma^2
#    = \sigma^2\left(\frac{1}{N} + \frac{\bar{x}^2}{S_{xx}}\right) . $$
#
# Notice the experimental-design message embedded in $u_b = \sigma / \sqrt{S_{xx}}$:
# increasing $N$ reduces $u_b$ as $N^{-1/2}$, whereas *doubling the span of $x$*
# quadruples $S_{xx}$ and halves $u_b$ at zero extra measurement time. When
# $\sigma$ is unknown *a priori*, substituting $s = \sqrt{\sum r_i^2 / (N - 2)}$
# estimates $\sigma$ from the $N - 2$ remaining degrees of freedom.
#
# ## Inside the Algorithm
#
# Before calling `ep.linear_fit`, we implement straight-line weighted least
# squares in two transparent ways:
#
# 1. **Centered weighted sums** around $\bar{x}_w$, yielding closed-form
#    $(\hat{a}, \hat{b})$ and their $2\times 2$ covariance matrix.
# 2. **Whitened thin SVD** on the scaled design matrix
#    $\mathsf{A}_w = \operatorname{diag}(1/\boldsymbol{\sigma})\,[ \boldsymbol{1},\; \boldsymbol{x} ] = \mathsf{U}\boldsymbol{\Sigma}\mathsf{V}^{\mathsf{T}}$,
#    computing $\hat{\boldsymbol{\beta}} = \mathsf{V}^{\mathsf{T}}\boldsymbol{\Sigma}^{-1}\mathsf{U}^{\mathsf{T}}\boldsymbol{y}_w$
#    and $\mathsf{C}_\beta = \mathsf{V}^{\mathsf{T}}\boldsymbol{\Sigma}^{-2}\mathsf{V}$,
#    which is the exact algorithm used inside `ep.linear_fit`.
#
# > **Numerical Watch-Outs:**
# > * **Subtract $\bar{x}_w$ before squaring — avoid the textbook one-pass formula:**
# >   Evaluating $S_{xx}$ as $\sum x_i^2 - (\sum x_i)^2 / N$ suffers severe
# >   floating-point cancellation whenever $\bar{x}$ is much larger than the
# >   spread of $x$ (for example, absolute temperatures around $300\,\mathrm{K}$
# >   spanning $1\,\mathrm{K}$, or timestamps in Unix seconds).
# > * **Prefer thin SVD over forming normal equations $\mathsf{A}_w^{\mathsf{T}}\mathsf{A}_w$:**
# >   Multiplying $\mathsf{A}_w^{\mathsf{T}}\mathsf{A}_w$ squares the condition
# >   number $\kappa(\mathsf{A}_w)$, losing twice as many mantissa digits on
# >   poorly centred grids or polynomial bases (`ep.general_linear_fit`).
# > * **Keep residual scaling explicit:** When `sigma=None`, parameter covariance
# >   must be multiplied by $s^2 = \mathrm{RSS} / (N - 2)$; when trusted physical
# >   $\sigma_i$ are passed (`sigma=sigma_y`), `ep.linear_fit` leaves the
# >   covariance unscaled by default so $\chi^2_\nu$ remains an independent test
# >   of model adequacy.

# %%
def wls_centered_scratch(x_in, y_in, sigma=None):
    """Straight-line WLS via numerically stable centered weighted sums."""
    x_arr = np.asarray(x_in, dtype=float)
    y_arr = np.asarray(y_in, dtype=float)
    n_pts = x_arr.size
    w = np.ones(n_pts) if sigma is None else 1.0 / np.broadcast_to(sigma, (n_pts,)) ** 2
    W = float(np.sum(w))
    xw = float(np.sum(w * x_arr) / W)
    yw = float(np.sum(w * y_arr) / W)
    dx = x_arr - xw
    Sxx = float(np.sum(w * dx**2))
    Sxy = float(np.sum(w * dx * (y_arr - yw)))
    b_hat = Sxy / Sxx
    a_hat = yw - b_hat * xw
    res = y_arr - (a_hat + b_hat * x_arr)
    chi2_val = float(np.sum(w * res**2))
    cov = np.array([[1.0 / W + xw**2 / Sxx, -xw / Sxx], [-xw / Sxx, 1.0 / Sxx]], dtype=float)
    if sigma is None:
        cov *= chi2_val / (n_pts - 2)
    return a_hat, b_hat, cov, chi2_val


def wls_svd_scratch(x_in, y_in, sigma=None):
    """Straight-line WLS via thin SVD of the whitened design matrix."""
    x_arr = np.asarray(x_in, dtype=float)
    y_arr = np.asarray(y_in, dtype=float)
    n_pts = x_arr.size
    s_inv = np.ones(n_pts) if sigma is None else 1.0 / np.broadcast_to(sigma, (n_pts,))
    A_mat = np.column_stack([np.ones(n_pts), x_arr])
    U_mat, sing, Vt_mat = np.linalg.svd(s_inv[:, None] * A_mat, full_matrices=False)
    beta = Vt_mat.T @ ((U_mat.T @ (s_inv * y_arr)) / sing)
    cov = (Vt_mat.T / (sing**2)) @ Vt_mat
    chi2_val = float(np.sum((s_inv * (y_arr - A_mat @ beta)) ** 2))
    if sigma is None:
        cov *= chi2_val / (n_pts - 2)
    return float(beta[0]), float(beta[1]), cov, chi2_val


# %% [markdown]
# ## 11.3 Example: a spring
#
# Calibrated masses from $50\,\mathrm{g}$ to $500\,\mathrm{g}$ are suspended from
# a helical spring and the pointer height $x$ is read on a millimetre scale
# $(\sigma_x = 1.0\,\mathrm{mm})$. Because gravitational load $F = m g$ is known
# to far better relative precision than pointer position, $F$ is placed on the
# horizontal axis and we fit Hooke's compliance law
#
# $$ x(F) = x_0 + \frac{1}{k}\,F , $$
#
# with true spring constant $k_{\mathrm{true}} = 25.0\,\mathrm{N\,m^{-1}}$ and
# unloaded position $x_{0,\mathrm{true}} = 32.0\,\mathrm{mm}$.

# %%
g = 9.81  # m/s^2
k_true, x0_true, sigma_x = 25.0, 0.0320, 0.0010  # N/m, m, m
mass = np.arange(50, 501, 50) * 1e-3  # kg
F = mass * g  # N
x = x0_true + F / k_true + rng.normal(0.0, sigma_x, F.size)  # pointer position (m)

a_sum, b_sum, cov_sum, _ = wls_centered_scratch(F, x)
a_svd, b_svd, cov_svd, _ = wls_svd_scratch(F, x)
fit = ep.linear_fit(F, x)

assert np.allclose([a_sum, b_sum], [fit.intercept, fit.slope], rtol=1e-12)
assert np.allclose([a_svd, b_svd], [fit.intercept, fit.slope], rtol=1e-12)
assert np.allclose(cov_sum, fit.cov, rtol=1e-12)
assert np.allclose(cov_svd, fit.cov, rtol=1e-12)
print(fit)

# %% [markdown]
# Inverting the fitted compliance $b = 1/k$ yields the spring stiffness $k = 1/b$,
# whose relative uncertainty matches $u_b / |b|$ to first order.

# %%
k_fit = 1.0 / fit.slope
u_k = k_fit * fit.u_slope / fit.slope
assert abs(k_fit - k_true) < 2.5 * u_k
print("k   =", ep.format_result(k_fit, u_k, "N/m"), f"   (true value {k_true:.1f} N/m)")
print(
    "x0  =",
    ep.format_result(fit.intercept * 1e3, fit.u_intercept * 1e3, "mm"),
    f"   (true value {x0_true * 1e3:.1f} mm)",
)
print(f"scatter about the line: s = {fit.residual_std * 1e3:.2f} mm   (true sigma {sigma_x * 1e3:.1f} mm)")

# %% [markdown]
# ### Always plot the residuals
#
# Every regression routine outputs parameter numbers whether or not the model
# describes the physics. Plotting vertical residuals $r_i = x_i - \hat{x}(F_i)$
# against $F_i$ separates valid models from misspecified ones: under a true
# linear law, residuals scatter unstructured around zero, whereas a spring that
# stiffens quadratically at large load leaves a systematic parabolic arch in
# panel (d) even when $R^2$ exceeds $0.99$.

# %%
x_nl = x0_true + F / k_true - 0.024 * (F / F.max()) ** 2 + rng.normal(0.0, sigma_x, F.size)
fit_nl = ep.linear_fit(F, x_nl)
R2_nl = float(1.0 - np.sum(fit_nl.residuals**2) / np.sum((x_nl - x_nl.mean()) ** 2))
assert R2_nl > 0.99 and fit_nl.residual_std > 2.0 * sigma_x
print(f"stiffening spring: R^2 of straight-line fit = {R2_nl:.4f}, residual std = {fit_nl.residual_std * 1e3:.2f} mm")
Fg = np.linspace(0.0, 5.3, 100)

fig, axes = ep.figure(2, 2, height=7.0)
for row, (xx, ff, title) in enumerate(((x, fit, "linear spring"), (x_nl, fit_nl, "stiffening spring"))):
    ax = axes[row, 0]
    yg, ug = ff.predict(Fg)
    ax.errorbar(F, xx * 1e3, yerr=sigma_x * 1e3, fmt="o", color=ep.COLORS["cobalt"], label="data")
    ax.plot(Fg, yg * 1e3, color=ep.COLORS["crimson"], label="least-squares line")
    ax.fill_between(
        Fg,
        (yg - 2.0 * ug) * 1e3,
        (yg + 2.0 * ug) * 1e3,
        color=ep.COLORS["crimson"],
        alpha=0.20,
        label=r"$\pm 2u$ line band",
    )
    ax.set_xlabel("load $F$ (N)")
    ax.set_ylabel("pointer position $x$ (mm)")
    ax.legend(loc="lower right")
    ep.panel_label(ax, f"({'ac'[row]}) {title}")

    ax = axes[row, 1]
    ax.errorbar(F, ff.residuals * 1e3, yerr=sigma_x * 1e3, fmt="o", color=ep.COLORS["cobalt"])
    ax.axhline(0.0, color="0.25", lw=1.0)
    ax.set_ylim(-7.5, 7.5)
    ax.set_xlabel("load $F$ (N)")
    ax.set_ylabel("residual $r$ (mm)")
    ep.panel_label(ax, f"({'bd'[row]}) residuals")
plt.show()

# %% [markdown]
# ### How to Read the Figures
#
# * **Panel (a) — Tier 2 linear Hookean recovery:** Markers with $\pm 1\,\mathrm{mm}$
#   error bars show simulated pointer positions; the solid curve and shaded
#   $\pm 2u$ envelope from `fit.predict` pinch to a waist at the load centroid
#   $\bar{F} = 2.70\,\mathrm{N}$ and flare outward towards both ends.
# * **Panel (b) — Unstructured Gaussian residuals:** Residuals of the linear
#   spring scatter randomly around zero with root-mean-square spread matching
#   the $1.0\,\mathrm{mm}$ reading uncertainty.
# * **Panel (c) — High $R^2$ misspecified straight-line fit:** Despite quadratic
#   stiffening, the straight line achieves $R^2 > 0.99$ and appears plausible to
#   a casual glance, while its residual-inflated $\pm 2u$ band widens
#   artificially.
# * **Panel (d) — Diagnostic residual arch:** Plotting $r_i$ directly exposes
#   the negative–positive–negative curvature signature that $R^2$ conceals.
#
# ## 11.4 Points with different error bars: weighted fits and $\chi^2$
#
# When observations carry known heteroscedastic uncertainties $\sigma_i$,
# weighting by $w_i = 1/\sigma_i^2$ prevents noisy points from corrupting
# precise ones and turns $\chi^2_{\min}$ into an objective goodness-of-fit
# diagnostic with $\nu = N - 2$ degrees of freedom $(\chi^2_\nu = \chi^2_{\min}/\nu \approx 1 \pm \sqrt{2/\nu})$:
#
# | Observation | Metrological diagnosis |
# |---|---|
# | $\chi^2_\nu \approx 1$ | Model and quoted $\sigma_i$ are mutually consistent |
# | $\chi^2_\nu \gg 1$ | Model is inadequate, or $\sigma_i$ are underestimated |
# | $\chi^2_\nu \ll 1$ | Quoted $\sigma_i$ are overestimated (or positively correlated) |
#
# Below we fit a gas-evolution rate $y(T)$ $(\mathrm{mmol\,s^{-1}})$ measured at
# eight bath temperatures $T \in [20, 90]\,^{\circ}\mathrm{C}$ using a detector
# whose noise $\sigma_y$ increases sevenfold across the series.

# %%
T_bath = np.linspace(20.0, 90.0, 8)  # bath temperature (deg C)
sigma_y = 0.05 + 0.04 * np.arange(8)  # detector noise (mmol/s)
y_rate = 1.2 + 0.085 * T_bath + rng.normal(0.0, sigma_y)

a_w_sc, b_w_sc, cov_w_sc, chi2_w_sc = wls_svd_scratch(T_bath, y_rate, sigma=sigma_y)
fit_w = ep.linear_fit(T_bath, y_rate, sigma=sigma_y)
fit_u = ep.linear_fit(T_bath, y_rate)

assert np.allclose([a_w_sc, b_w_sc], [fit_w.intercept, fit_w.slope], rtol=1e-12)
assert np.allclose(cov_w_sc, fit_w.cov, rtol=1e-12)
assert np.isclose(chi2_w_sc, fit_w.chi2, rtol=1e-12)
assert fit_w.u_intercept < fit_u.u_intercept

print("weighted fit (units: mmol/s and mmol/(s deg C))\n", fit_w, sep="")
print("\nunweighted fit of the same data\n", fit_u, sep="")
print("\ntrue values: intercept 1.200 mmol/s, slope 0.0850 mmol/(s deg C)")

# %% [markdown]
# Weighting lowers both parameter uncertainties — especially the intercept
# uncertainty, which drops by more than half because the low-temperature points
# are far more precise than the high-temperature points — while
# $\chi^2_\nu \approx 1$ confirms consistency between data scatter and the
# detector noise model.
#
# ## 11.5 Checking the uncertainties by simulation
#
# Repeating the simulated spring experiment $5000$ times checks whether the
# closed-form formula $\sigma_x / \sqrt{S_{xx}}$ matches the true sampling spread
# of $\hat{b}$ and quantifies finite-sample coverage when $\sigma_x$ is estimated
# from $s$ $(\nu = 8)$ versus scaled by Student's $t_{0.8413, 8}$.

# %%
n_rep = 5000
slopes = np.empty(n_rep)
u_slopes = np.empty(n_rep)
for i in range(n_rep):
    xi = x0_true + F / k_true + rng.normal(0.0, sigma_x, F.size)
    f_i = ep.linear_fit(F, xi)
    slopes[i], u_slopes[i] = f_i.slope, f_i.u_slope

b_true = 1.0 / k_true
u_b_exact = float(sigma_x / np.sqrt(np.sum((F - F.mean()) ** 2)))
emp_sd = float(slopes.std(ddof=1))
cov_1u = float(np.mean(np.abs(slopes - b_true) < u_slopes))
assert abs(emp_sd - u_b_exact) / u_b_exact < 0.03
assert 0.63 < cov_1u < 0.68  # nu = 8 Student-t effect reduces 1-u_b coverage slightly below 0.6827

print(f"empirical std of fitted slopes          : {emp_sd:.3e} m/N")
print(f"analytical sigma / sqrt(Sxx)            : {u_b_exact:.3e} m/N")
print(f"median residual-estimated u_b           : {np.median(u_slopes):.3e} m/N")
print(f"fraction of fits with |b - b_true| < u_b: {cov_1u:.3f}")

# %% [markdown]
# The empirical slope standard deviation agrees closely with $\sigma_x / \sqrt{S_{xx}}$,
# while the $1\sigma$ interval $\hat{b} \pm u_b$ covers $b_{\mathrm{true}}$ in
# about $65.5\,\%$ of experiments — matching the exact Student $t$ probability
# $2\,F_{t,8}(1) - 1 = 0.6534$ for $\nu = N - 2 = 8$ degrees of freedom.
#
# ## 11.6 Pitfalls
#
# * **Axis assignment.** Ordinary least squares attributes all random scatter to
#   the vertical coordinate $y$; place the better-known control variable on the
#   horizontal axis, or use Deming / York regression when both coordinates carry
#   comparable noise ([Chapter 13](13_fit_parameter_covariance.ipynb)).
# * **Parameter correlation.** Slope and intercept come from the same dataset
#   and covary $(u_{ab} = -\bar{x}_w / S_{xx})$; predicting $\hat{y}(x_0)$ or an
#   x-intercept requires the full $2\times 2$ covariance matrix (`fit.cov`).
# * **Nonlinear variable transforms distort weights.** Linearising
#   $V = V_0 e^{-t/\tau}$ via $\ln V$ transforms constant noise $\sigma_V$ into
#   growing tail noise $\sigma_{\ln V} = \sigma_V / V$; an unweighted fit of
#   $\ln V$ over-weights the noisy tail.
# * **$R^2$ is not a goodness-of-fit test.** Inspect residuals and $\chi^2_\nu$
#   instead.
# * **High-leverage outliers.** Observations near the extremes of $x$ exert
#   strong torque on $\hat{b}$; audit suspect end-points physically rather than
#   pruning them silently (Chapter 9).
#
# ## Summary and Self-Check Questions
#
# * Weighted least squares minimises $\chi^2 = \sum (y_i - a - b x_i)^2 / \sigma_i^2$,
#   giving $\hat{b} = S_{xy}/S_{xx}$, $\hat{a} = \bar{y}_w - \hat{b}\bar{x}_w$,
#   $u_b = 1/\sqrt{S_{xx}}$, and $u_a = \sqrt{1/W + \bar{x}_w^2/S_{xx}}$.
# * Spreading observations across a wide $x$ domain increases $S_{xx}$
#   quadratically and is the fastest way to tighten slope precision.
# * Check $\chi^2_\nu \approx 1 \pm \sqrt{2/(N-2)}$ whenever $\sigma_i$ are
#   known, and inspect residual plots on every fit without exception.
#
# > **Self-Check Question 1:** An experimenter has time to record $N = 10$ load
# > measurements on a linear spring. Comparing Strategy A (ten equally spaced
# > loads between $0.5\,\mathrm{N}$ and $5.0\,\mathrm{N}$ inclusive) against Strategy B
# > (ten equally spaced loads between $2.0\,\mathrm{N}$ and $3.5\,\mathrm{N}$ inclusive),
# > by what factor do their slope uncertainties $u_b$ differ?
# >
# > *Answer:* Both designs have $N = 10$ equally spaced nodes, so $S_{xx}$ scales
# > strictly with the square of the load span $\Delta F$. Because Strategy A
# > spans $4.5\,\mathrm{N}$ and Strategy B spans $1.5\,\mathrm{N}$ (threefold
# > narrower), Strategy B has $9\times$ smaller $S_{xx}$ and therefore a
# > $3\times$ larger slope uncertainty $u_b$.
#
# > **Self-Check Question 2:** Why does an unweighted fit of a dataset with
# > heteroscedastic noise still produce unbiased parameter estimates $(\hat{a}, \hat{b})$,
# > yet remain inferior to weighted least squares?
# >
# > *Answer:* Any linear estimator $\tilde{b} = \sum c_i y_i$ satisfying
# > $\sum c_i = 0$ and $\sum c_i x_i = 1$ is unbiased $(\langle\tilde{b}\rangle = b)$,
# > including unweighted OLS. However, by the Gauss–Markov theorem, weighting by
# > $w_i = 1/\sigma_i^2$ achieves the minimum variance among all linear unbiased
# > estimators, whereas unweighted OLS allows high-noise points to inflate
# > parameter scatter and invalidates the simple formula $\sigma^2/S_{xx}$.
#
# ## References
#
# * J. R. Taylor, *An Introduction to Error Analysis*, 2nd ed. (University
#   Science Books, 1997), ch. 8.
# * P. R. Bevington and D. K. Robinson, *Data Reduction and Error Analysis for
#   the Physical Sciences*, 3rd ed. (McGraw-Hill, 2003), ch. 6.
#
# ## Exercises
#
# [Worked Solutions →](../../solutions/11_solutions.ipynb)
#
# 1. **Range contraction versus sample-size reduction:** Refit the ten-point
#    spring dataset (`F`, `x`) of Section 11.3 using only the five smallest
#    loads (from $50\,\mathrm{g}$ to $250\,\mathrm{g}$ inclusive). Compute the exact analytical
#    ratio $\sqrt{S_{xx,10} / S_{xx,5}}$, compare it with the empirical ratio of
#    quoted stiffness uncertainties $u_k^{(5)} / u_k^{(10)}$, and explain why
#    the loss of precision is nearly $2.9\times$ rather than $\sqrt{2} \approx 1.41$.
# 2. **Diagnosing mis-scaled error bars from $\chi^2_\nu$:** Refit the
#    eight-temperature gas-production dataset of Section 11.4 with all error
#    bars deliberately halved (`sigma = 0.5 * sigma_y`). Verify the exact scaling
#    factors by which $(\hat{a}, \hat{b})$, $(u_a, u_b)$, and $\chi^2_\nu$
#    change, compute the p-value of the resulting $\chi^2$, and state the
#    metrological diagnosis when such a $\chi^2_\nu$ appears in laboratory data.
# 3. **Linearised capacitor discharge — unweighted versus weighted $\ln V$:**
#    The voltage across a discharging $RC$ circuit obeys $V(t) = V_0 e^{-t/\tau}$
#    with $V_0 = 5.0\,\mathrm{V}$, $\tau = 2.0\,\mathrm{s}$, and constant
#    digitiser noise $\sigma_V = 0.04\,\mathrm{V}$ across ten timestamps on
#    $t \in [0, 5]\,\mathrm{s}$. Simulate $3000$ experiments (retaining positive $V_i > 0$ readings),
#    compare the empirical scatter and bias of $\hat{\tau} = -1/\hat{b}$ from
#    (a) unweighted fits of $\ln V$ versus $t$ and (b) weighted fits using
#    $\sigma_{\ln V, i} = \sigma_V / V_i$, and quantify the precision gain.
# 4. **Extrapolation hazard at double the calibration load:** Use `fit.predict`
#    on the linear spring fit of Section 11.3 to evaluate the expected pointer
#    position and standard uncertainty at $F = 10.0\,\mathrm{N}$ (more than twice
#    the maximum calibrated load), compare $u(\hat{x}(10\,\mathrm{N}))$ against
#    $u(\hat{x}(\bar{F}))$, and quantify the additional systematic error that
#    would arise if the spring actually followed the mildly stiffening law of
#    Section 11.3.

# %% [markdown]
# ***
#
# **Previous:** [10. Monte Carlo methods](../part2_probability_statistics/10_monte_carlo_methods.ipynb) &nbsp;·&nbsp; **Next:** [12. Covariance and the limits of linearisation](12_covariance_and_limits_of_linearisation.ipynb)
