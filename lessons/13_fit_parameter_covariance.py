# %% [markdown]
# # 13. Fit parameters and their covariance
#
# **Track:** advanced &nbsp;·&nbsp; **Prerequisites:** Chapters 11 and 12
#
# **Reading:** Bevington & Robinson, ch. 6–7 · Fornasini, ch. 10.4 · Rouaud,
# ch. II.C–D · JCGM 100:2008 (GUM), annex H.3 · Deming, *Statistical Adjustment
# of Data* · York et al. (2004)
#
# Regression is seldom the final step of an experiment. Fitted parameters feed
# downstream physical formulas: an interpolated calibration point, an
# extrapolated zero-pressure intercept, an Arrhenius activation energy, or a
# kinetic rate constant. Because all parameters of a fit are extracted from the
# same data vector, they covary, and by Section 12.2 every derived quantity
# requires their full covariance matrix $\mathsf{C}_\beta$. Reporting
# "$a \pm u_a$ and $b \pm u_b$" without their correlation coefficient
# $\rho_{ab}$ discards essential metrological information (GUM Annex H.3).
#
# ## Learning Objectives
#
# By the end of this chapter, you will be able to:
# * **Conceptual:** Derive the exact linear least-squares covariance matrix
#   $\mathsf{C}_\beta = (\mathsf{A}^{\mathsf{T}}\mathsf{W}\mathsf{A})^{-1}$,
#   explain geometrically why positive-domain data induce negative slope–intercept
#   correlation, distinguish absolute (`absolute_sigma=True`) from residual-scaled
#   error bars, and explain nonlinear log-transform bias and errors-in-variables
#   regression dilution.
# * **Algorithmic:** Implement whitened thin-SVD covariance estimation,
#   centroid-shifted orthogonal parametrisation, $k\sigma$ covariance-ellipse
#   eigendecomposition, and Deming total-least-squares regression transparently
#   in NumPy and SciPy.
# * **Verification:** Verify analytical interpolation and extrapolation
#   uncertainties against Monte Carlo gas-thermometer ensembles, demonstrate
#   exact derived-quantity invariance under independent-variable centring, and
#   benchmark linearised versus direct nonlinear exponential decay fits.
#
# ## Physical Principles and Statistical Foundations
#
# A general linear model expresses $N$ observations $\boldsymbol{y}$ as linear
# combinations of $p$ known basis functions arranged in an $(N \times p)$ design
# matrix $\mathsf{A}$:
#
# $$ \boldsymbol{y} = \mathsf{A}\boldsymbol{\beta} + \boldsymbol{\varepsilon}, \qquad
#    \langle\boldsymbol{\varepsilon}\rangle = \boldsymbol{0}, \qquad
#    \mathsf{C}_y = \langle\boldsymbol{\varepsilon}\boldsymbol{\varepsilon}^{\mathsf{T}}\rangle = \mathsf{W}^{-1} = \operatorname{diag}(\sigma_1^2, \dots, \sigma_N^2) . $$
#
# Minimising $\chi^2(\boldsymbol{\beta}) = (\boldsymbol{y} - \mathsf{A}\boldsymbol{\beta})^{\mathsf{T}}\mathsf{W}(\boldsymbol{y} - \mathsf{A}\boldsymbol{\beta})$
# produces the linear estimator $\hat{\boldsymbol{\beta}} = \mathsf{K}\boldsymbol{y}$
# with gain matrix $\mathsf{K} = (\mathsf{A}^{\mathsf{T}}\mathsf{W}\mathsf{A})^{-1}\mathsf{A}^{\mathsf{T}}\mathsf{W}$.
# Applying the exact multivariate propagation law $\mathsf{C}_\beta = \mathsf{K}\mathsf{C}_y\mathsf{K}^{\mathsf{T}}$
# of Chapter 12 collapses to
#
# $$ \mathsf{C}_\beta = (\mathsf{A}^{\mathsf{T}}\mathsf{W}\mathsf{A})^{-1} . $$
#
# For a straight line $P(\theta) = a + b\theta$ (such as constant-volume ideal-gas
# thermometry with pressure $P$ in $\mathrm{kPa}$ and Celsius temperature $\theta$
# in $^{\circ}\mathrm{C}$ units) at uniform uncertainty $\sigma$,
#
# $$ \mathsf{C}_\beta = \frac{\sigma^2}{S_{xx}}
#    \begin{pmatrix} \frac{1}{N}\sum \theta_i^2 & -\bar{\theta} \\ -\bar{\theta} & 1 \end{pmatrix},
#    \qquad u_{ab} = -\frac{\bar{\theta}\,\sigma^2}{S_{xx}}, \qquad
#    \rho_{ab} = -\frac{\bar{\theta}}{\sqrt{S_{xx}/N + \bar{\theta}^2}} . $$
#
# | Symbol | Meaning | Units |
# |---|---|---|
# | $\mathsf{A},\ \mathsf{W}$ | $(N\times p)$ design matrix and diagonal weight matrix $\operatorname{diag}(1/\sigma_i^2)$ | $[\text{basis}],\ [y]^{-2}$ |
# | $\hat{\boldsymbol{\beta}},\ \mathsf{C}_\beta$ | Fitted parameter vector and $(p\times p)$ parameter covariance matrix | $[\beta],\ [\beta]^2$ |
# | $\theta,\ P$ | Gas-thermometer Celsius temperature and absolute pressure | $^{\circ}\mathrm{C},\ \mathrm{kPa}$ |
# | $\theta_0 = -a/b$ | Extrapolated zero-pressure intercept (absolute zero) | $^{\circ}\mathrm{C}$ |
# | $u_{ab},\ \rho_{ab}$ | Intercept–slope covariance and dimensionless correlation | $\mathrm{kPa^2\,^{\circ}C^{-1}},\ -$ |
# | $\lambda = \sigma_y^2 / \sigma_x^2$ | Error-variance ratio in Deming errors-in-variables regression | $[y]^2/[x]^2$ |

# %%
from matplotlib.patches import Ellipse
from scipy.optimize import curve_fit
from scipy.stats import chi2

if (_ip := sys.modules.get("IPython")) is not None and (_sh := _ip.get_ipython()) is not None:
    _sh.run_line_magic("matplotlib", "inline")
    ep.use_style()

rng = np.random.default_rng(16)

# %% [markdown]
# ## 13.1 Linear least squares in matrix form and Inside the Algorithm
#
# When all $\theta_i > 0$, $\bar{\theta} > 0$ makes $u_{ab} < 0$: because the
# fitted line is anchored at the centroid $(\bar{\theta}, \bar{P})$, pivoting to
# a steeper positive slope forces the line to intersect the vertical y-axis at a
# lower intercept $a$. The further $\bar{\theta}$ lies from the origin relative
# to the spread $\sqrt{S_{xx}/N}$, the closer $\rho_{ab}$ approaches $-1$.
#
# ## Inside the Algorithm
#
# Forming and inverting $\mathsf{A}^{\mathsf{T}}\mathsf{W}\mathsf{A}$ directly
# squares the matrix condition number $\kappa(\mathsf{W}^{1/2}\mathsf{A})$.
# Instead, decomposing the whitened design matrix
# $\mathsf{A}_w = \mathsf{W}^{1/2}\mathsf{A} = \mathsf{U}\boldsymbol{\Sigma}\mathsf{V}^{\mathsf{T}}$
# by thin SVD yields both $\hat{\boldsymbol{\beta}}$ and
# $\mathsf{C}_\beta = (\mathsf{A}_w^{\mathsf{T}}\mathsf{A}_w)^{-1} = \mathsf{V}\boldsymbol{\Sigma}^{-2}\mathsf{V}^{\mathsf{T}}$
# without ever forming normal equations. Below we verify this SVD covariance
# calculation against both the exact $2\times 2$ closed form and `ep.linear_fit`
# on a simulated constant-volume gas thermometer measured from $0\,^{\circ}\mathrm{C}$
# to $100\,^{\circ}\mathrm{C}$ (with $\theta_{0,\mathrm{true}} = -273.15\,^{\circ}\mathrm{C}$,
# $P_0 = 101.3\,\mathrm{kPa}$, and $\sigma_P = 0.25\,\mathrm{kPa}$ noise).
#
# > **Numerical Watch-Outs:**
# > * **Compute $\mathsf{C}_\beta = \mathsf{V}\boldsymbol{\Sigma}^{-2}\mathsf{V}^{\mathsf{T}}$ via thin SVD:**
# >   For polynomial fits or narrow temperature intervals far from zero (e.g.
# >   $800\,\mathrm{K}$ to $820\,\mathrm{K}$ inclusive), $\mathsf{A}^{\mathsf{T}}\mathsf{W}\mathsf{A}$
# >   can lose half of double-precision digits, whereas thin SVD works at
# >   $\kappa(\mathsf{A}_w)$ directly.
# > * **Pass `absolute_sigma=True` to `scipy.optimize.curve_fit` when $\sigma_i$ are physical:**
# >   SciPy's `curve_fit` defaults to `absolute_sigma=False`, which silently
# >   multiplies $\mathsf{C}_\beta$ by $\chi^2_\nu$ and discards the absolute
# >   calibration of your error bars; `ep.linear_fit` and `ep.nonlinear_fit`
# >   preserve absolute $\sigma_i$ by default (`scale_cov=False`).
# > * **Watch out for non-positive tail readings under log transforms:**
# >   Additive Gaussian noise around $A e^{-kt}$ inevitably produces $y_i \le 0$
# >   at late times; dropping $y_i \le 0$ truncates the lower noise tail and
# >   biases $\ln y$ upwards even before weight distortion is considered.

# %%
theta0_true, P0_true, sigma_P = -273.15, 101.3, 0.25  # deg C, kPa, kPa
theta = np.arange(0.0, 101.0, 10.0)


def experiment():
    return P0_true * (1.0 - theta / theta0_true) + rng.normal(0.0, sigma_P, theta.size)


def general_wls_svd_scratch(A_design, y_obs, sigma_obs):
    """Whitened thin-SVD linear least squares returning (beta, C_beta)."""
    sig = np.broadcast_to(np.asarray(sigma_obs, dtype=float), y_obs.shape)
    Aw = A_design / sig[:, None]
    yw = y_obs / sig
    U_m, s_v, Vt_m = np.linalg.svd(Aw, full_matrices=False)
    beta_hat = Vt_m.T @ ((U_m.T @ yw) / s_v)
    C_beta = (Vt_m.T / (s_v**2)) @ Vt_m
    return beta_hat, 0.5 * (C_beta + C_beta.T)


P = experiment()
A_gas = np.column_stack([np.ones_like(theta), theta])
beta_svd, C_svd = general_wls_svd_scratch(A_gas, P, sigma_P)
fit = ep.linear_fit(theta, P, sigma=sigma_P)

Sxx_th = float(np.sum((theta - theta.mean()) ** 2))
C_exact = (sigma_P**2 / Sxx_th) * np.array(
    [[float(np.mean(theta**2)), -float(theta.mean())], [-float(theta.mean()), 1.0]]
)
assert np.allclose(beta_svd, [fit.intercept, fit.slope], rtol=1e-12)
assert np.allclose(C_svd, fit.cov, rtol=1e-12)
assert np.allclose(C_exact, fit.cov, rtol=1e-12)

print(fit)
print("\ncovariance matrix [intercept (kPa^2), off-diag (kPa^2/deg C); slope (kPa/deg C)^2]:\n", fit.cov)

# %% [markdown]
# ## 13.2 Example: absolute zero from a gas thermometer
#
# Consider two quantities derived from $(a, b)$:
#
# 1. **Interpolated pressure at $\theta^{\ast} = 50\,^{\circ}\mathrm{C}$:**
#    $P^{\ast} = a + b\theta^{\ast}$ has sensitivity vector $(1, \theta^{\ast})$,
#    giving
#
#    $$ u_{P^{\ast}}^2 = u_a^2 + (\theta^{\ast})^2 u_b^2 + 2\theta^{\ast} u_{ab} . $$
#
# 2. **Extrapolated absolute zero $\theta_0 = -a / b$:** sensitivity derivatives
#    $\partial\theta_0/\partial a = -1/b$ and $\partial\theta_0/\partial b = a/b^2$
#    give
#
#    $$ u_{\theta_0}^2 = \frac{u_a^2}{b^2} + \frac{a^2 u_b^2}{b^4} - \frac{2a}{b^3}\,u_{ab} . $$
#
# Because $a > 0$, $b > 0$, and $u_{ab} < 0$, the negative covariance term
# *shrinks* $u_{P^{\ast}}$ inside the measured positive temperature range yet
# *enlarges* $u_{\theta_0}$ when extrapolating to negative temperatures.

# %%
a, b, C = fit.intercept, fit.slope, fit.cov

P50, u_P50 = ep.propagate(lambda a_p, b_p: a_p + 50.0 * b_p, [a, b], cov=C)
_, u_P50_nocov = ep.propagate(lambda a_p, b_p: a_p + 50.0 * b_p, [a, b], u=np.sqrt(np.diag(C)))

zero_fn = lambda a_p, b_p: -a_p / b_p
th0, u_th0 = ep.propagate(zero_fn, [a, b], cov=C)
_, u_th0_nocov = ep.propagate(zero_fn, [a, b], u=np.sqrt(np.diag(C)))

assert np.isclose(u_P50, sigma_P / np.sqrt(theta.size), rtol=1e-10)  # 50 deg C is exact centroid
assert u_P50_nocov > 2.0 * u_P50
assert u_th0 > 1.14 * u_th0_nocov

print(f"P(50 deg C) = {P50:.3f} kPa")
print(f"   u with covariance    : {u_P50:.3f} kPa")
print(f"   u ignoring covariance: {u_P50_nocov:.3f} kPa")
print(f"absolute zero = {th0:.2f} deg C   (true value {theta0_true:.2f} deg C)")
print(f"   u with covariance    : {u_th0:.2f} deg C")
print(f"   u ignoring covariance: {u_th0_nocov:.2f} deg C")

# %% [markdown]
# Repeating the gas-thermometer experiment $5000$ times provides an independent
# Monte Carlo ground truth against which both formulas are tested directly.

# %%
n_rep = 5000
ab = np.empty((n_rep, 2))
for i in range(n_rep):
    f_i = ep.linear_fit(theta, experiment(), sigma=sigma_P)
    ab[i] = f_i.intercept, f_i.slope
P50_rep = ab[:, 0] + 50.0 * ab[:, 1]
th0_rep = -ab[:, 0] / ab[:, 1]

assert abs(float(P50_rep.std(ddof=1)) - u_P50) / u_P50 < 0.03
assert abs(float(th0_rep.std(ddof=1)) - u_th0) / u_th0 < 0.06
assert abs(float(np.corrcoef(ab.T)[0, 1]) - fit.correlation) < 0.02

print(f"actual scatter of P(50 deg C) over {n_rep} runs : {P50_rep.std(ddof=1):.3f} kPa")
print(f"actual scatter of absolute zero                : {th0_rep.std(ddof=1):.2f} deg C")
print(
    f"correlation rho_ab: empirical {np.corrcoef(ab.T)[0, 1]:+.3f}, "
    f"analytical {fit.correlation:+.3f}"
)

# %%
def covariance_ellipse(ax_obj, centre, cov_mat, k_sigma, **kw):
    """Draw the k-sigma contour ellipse of a 2-D Gaussian covariance matrix."""
    eigvals, eigvecs = np.linalg.eigh(cov_mat)
    angle_deg = float(np.degrees(np.arctan2(eigvecs[1, 1], eigvecs[0, 1])))
    ax_obj.add_patch(
        Ellipse(
            centre,
            2.0 * k_sigma * np.sqrt(eigvals[1]),
            2.0 * k_sigma * np.sqrt(eigvals[0]),
            angle=angle_deg,
            fill=False,
            **kw,
        )
    )


fig, axes = ep.figure(2, 2, height=7.2)

# (a) Gas-thermometer extrapolation to absolute zero (zero text/line/legend overlap)
ax = axes[0, 0]
tg = np.linspace(-305.0, 110.0, 220)
pg, ug = fit.predict(tg)
ax.errorbar(theta, P, yerr=sigma_P, fmt="o", color=ep.COLORS["cobalt"], ms=4.2, label="data")
ax.plot(tg, pg, color=ep.COLORS["crimson"], lw=1.4, label="extrapolated fit")
ax.fill_between(tg, pg - 5.0 * ug, pg + 5.0 * ug, color=ep.COLORS["crimson"], alpha=0.22, label=r"$\pm 5u$ band")
ax.axhline(0.0, color="0.25", lw=0.9)
ax.plot(th0, 0.0, "*", color=ep.COLORS["indigo"], ms=9.5, zorder=5)
ax.annotate(
    r"$\theta_0 = -a/b$",
    xy=(th0, 2.5),
    xytext=(-285.0, 82.0),
    fontsize=9.0,
    arrowprops={"arrowstyle": "->", "lw": 0.9, "color": "0.2"},
)
ax.set_xlim(-315.0, 120.0)
ax.set_ylim(-22.0, 154.0)
ax.set_xlabel(r"temperature $\theta$ (°C)")
ax.set_ylabel("pressure $P$ (kPa)")
ax.legend(loc="lower right", bbox_to_anchor=(0.98, 0.17), fontsize=8.3)
ep.panel_label(ax, "(a)")

# (b) Joint (a, b) scatter cloud vs 1-sigma and 2-sigma covariance ellipses
ax = axes[0, 1]
ax.plot(ab[:1500, 0], ab[:1500, 1], ".", ms=2.0, color="0.65", label="repeated experiments")
for k_sig, ls in ((1.0, "-"), (2.0, "--")):
    covariance_ellipse(
        ax,
        (P0_true, -P0_true / theta0_true),
        C,
        k_sig,
        color=ep.COLORS["crimson"],
        ls=ls,
        lw=1.4,
    )
ax.plot([], [], "-", color=ep.COLORS["crimson"], label=r"$1\sigma,\ 2\sigma$ ellipses ($\mathsf{C}_\beta$)")
ax.errorbar(
    P0_true,
    -P0_true / theta0_true,
    xerr=fit.u_intercept,
    yerr=fit.u_slope,
    fmt="none",
    color="0.15",
    lw=1.2,
    label=r"$\pm u_a,\ \pm u_b$ cross",
)
ax.set_xlabel("intercept $a$ (kPa)")
ax.set_ylabel("slope $b$ (kPa/°C)")
ax.set_ylim(0.3615, 0.3845)
ax.legend(loc="upper right", fontsize=8.0)
ep.panel_label(ax, "(b)", y=0.12)

# (c) Uncertainty of the fitted line with vs without off-diagonal covariance
ax = axes[1, 0]
tt = np.linspace(-20.0, 120.0, 200)
u_with = fit.predict(tt)[1]
u_without = np.sqrt(C[0, 0] + tt**2 * C[1, 1])
ax.plot(tt, u_with, color=ep.COLORS["cobalt"], label="with covariance")
ax.plot(tt, u_without, "--", color=ep.COLORS["crimson"], label="covariance ignored")
ax.axvspan(theta.min(), theta.max(), color=ep.COLORS["ice"], alpha=0.65, zorder=0)
ax.text(50.0, 0.022, "measured temperature range", ha="center", fontsize=8.5, color="0.25")
ax.set_xlabel(r"temperature $\theta$ (°C)")
ax.set_ylabel("line uncertainty $u(P)$ (kPa)")
ax.set_ylim(0.0, 0.35)
ax.legend(loc="upper center", fontsize=8.3)
ep.panel_label(ax, "(c)")

# (d) Sampling distribution of extrapolated absolute zero theta_0
ax = axes[1, 1]
bins_th = np.linspace(theta0_true - 8.0, theta0_true + 8.0, 61)
ax.hist(th0_rep, bins=bins_th, density=True, color=ep.COLORS["sky"], edgecolor="none", label="repeated experiments")
g_th = np.linspace(bins_th[0], bins_th[-1], 300)
for u_val, col, ls, lab in (
    (u_th0, ep.COLORS["cobalt"], "-", "with covariance"),
    (u_th0_nocov, ep.COLORS["crimson"], "--", "covariance ignored"),
):
    ax.plot(
        g_th,
        np.exp(-0.5 * ((g_th - theta0_true) / u_val) ** 2) / (u_val * np.sqrt(2.0 * np.pi)),
        color=col,
        ls=ls,
        label=lab,
    )
ax.set_xlabel(r"estimated absolute zero $\theta_0$ (°C)")
ax.set_ylabel("probability density (°C$^{-1}$)")
ax.set_ylim(0.0, 0.31)
ax.legend(loc="upper right", fontsize=8.1)
ep.panel_label(ax, "(d)")
plt.show()

# %% [markdown]
# ### How to Read the Figures
#
# * **Panel (a) — Tier 2 long-range linear extrapolation:** Data between
#   $0\,^{\circ}\mathrm{C}$ and $100\,^{\circ}\mathrm{C}$ pin the line tightly
#   on the right, while the $\pm 5u$ uncertainty cone widens linearly as the
#   extrapolation extends $273\,^{\circ}\mathrm{C}$ below the ice point to cross
#   $P = 0$ at $\theta_0 = -a/b$.
# * **Panel (b) — Geometric meaning of $\mathsf{C}_\beta$:** Grey dots show
#   $1500$ independent $(\hat{a}, \hat{b})$ realisations aligned along a tilted
#   negative-correlation ellipse $(\rho_{ab} = -0.845)$ rather than filling the
#   axis-aligned $\pm u_a, \pm u_b$ bounding cross.
# * **Panel (c) — Interpolation pinch versus naive quadrature:** Including
#   $2\theta u_{ab} < 0$ produces the true uncertainty waist
#   $\sigma_P / \sqrt{N} = 0.075\,\mathrm{kPa}$ at the centroid $\bar{\theta} = 50\,^{\circ}\mathrm{C}$,
#   whereas dropping $u_{ab}$ misplaces the minimum at $\theta = 0$ and
#   overstates $u(P)$ across the entire measured range.
# * **Panel (d) — Tier 1 Monte Carlo audit of $\theta_0 = -a/b$:** For
#   extrapolation to negative $\theta$, omitting $u_{ab}$ errs in the *opposite*
#   direction — underestimating the true spread of $\theta_0$ (shaded histogram),
#   which matches the full covariance Gaussian (`ep.propagate(..., cov=C)`).
#
# ## 13.3 Centring removes the correlation
#
# Slope–intercept correlation is an artefact of placing the coordinate origin
# away from the data centroid. Re-parametrising around $\bar{\theta}$ (or
# $\bar{\theta}_w$ in a weighted fit),
#
# $$ P(\theta) = a' + b\,(\theta - \bar{\theta}) , $$
#
# makes the two columns of $\mathsf{A}$ orthogonal $(\sum (\theta_i - \bar{\theta}) = 0)$,
# diagonalising $\mathsf{C}_\beta$: $\hat{a}' = \bar{P}$ with
# $u_{a'} = \sigma_P / \sqrt{N}$, $\hat{b}$ and $u_b$ remain unchanged, and
# $\rho_{a'b} = 0$ identically.

# %%
xbar = float(theta.mean())
fit_c = ep.linear_fit(theta - xbar, P, sigma=sigma_P)
assert abs(fit_c.correlation) < 1e-14

th0_c, u_th0_c = ep.propagate(
    lambda ac, b_p: xbar - ac / b_p,
    [fit_c.intercept, fit_c.slope],
    u=[fit_c.u_intercept, fit_c.u_slope],
)
assert np.isclose(th0_c, th0, rtol=1e-12)
assert np.isclose(u_th0_c, u_th0, rtol=1e-12)
print(fit_c)
print(f"\nabsolute zero from orthogonal centred parameters: {th0_c:.2f} +/- {u_th0_c:.2f} deg C")

# %% [markdown]
# Propagating the two *uncorrelated* centred parameters reproduces
# $\theta_0 \pm u_{\theta_0}$ to machine precision. Whenever empirical linear
# correlations are tabulated for downstream readers (as in Arrhenius kinetics,
# [Chapter 22](../part5_examples/22_arrhenius_activation_energy.ipynb)), centring
# at a reference temperature $\bar{T}$ eliminates three-digit rounding traps.
#
# ## 13.4 Transforming the data transforms the weights
#
# Linearising $y(t) = A e^{-kt}$ via $\ln y = \ln A - kt$ transforms constant
# additive measurement noise $\sigma_y$ into signal-dependent uncertainty
# $u_{\ln y} = \sigma_y / y$ and introduces a second-order curvature bias
# $\langle\ln y\rangle \approx \ln y_{\mathrm{true}} - \frac{1}{2}(\sigma_y / y)^2$
# (Section 12.3). Below we benchmark three estimators across $3000$ synthetic
# decay datasets: (1) unweighted fit of $\ln y$, (2) weighted fit of $\ln y$
# with empirical weights $\sigma_y / y_i$, and (3) direct nonlinear least
# squares on $y(t)$ (`curve_fit(..., absolute_sigma=True)`).

# %%
A_true, k_true, sigma_y = 1.0, 1.0, 0.02
t_dec = np.linspace(0.0, 3.0, 16)
decay = lambda t_v, A_v, k_v: A_v * np.exp(-k_v * t_v)

n_rep_d = 3000
k_est = np.full((n_rep_d, 3), np.nan)
u_est = np.full((n_rep_d, 3), np.nan)
n_dropped = 0
for i in range(n_rep_d):
    y_obs = decay(t_dec, A_true, k_true) + rng.normal(0.0, sigma_y, t_dec.size)
    ok = y_obs > 0.0
    n_dropped += int(np.sum(~ok))
    f1 = ep.linear_fit(t_dec[ok], np.log(y_obs[ok]))
    f2 = ep.linear_fit(t_dec[ok], np.log(y_obs[ok]), sigma=sigma_y / y_obs[ok])
    popt, pcov = curve_fit(
        decay,
        t_dec,
        y_obs,
        p0=[1.0, 1.0],
        sigma=np.full(t_dec.size, sigma_y),
        absolute_sigma=True,
    )
    k_est[i] = -f1.slope, -f2.slope, popt[1]
    u_est[i] = f1.u_slope, f2.u_slope, np.sqrt(pcov[1, 1])

# Direct nonlinear fit is unbiased and lowest scatter; unweighted log fit has ~3x larger scatter
assert k_est[:, 0].std(ddof=1) > 2.5 * k_est[:, 2].std(ddof=1)
assert abs(k_est[:, 2].mean() - k_true) < 0.25 * abs(k_est[:, 1].mean() - k_true)

print(f"true k = {k_true:.2f} s^-1;  {n_dropped} of {n_rep_d * t_dec.size} readings were <= 0 and dropped\n")
print("method                       mean k    bias/k    scatter   median quoted u")
for j, name in enumerate(("log fit, unweighted", "log fit, weighted", "nonlinear fit")):
    print(
        f"{name:<26}  {k_est[:, j].mean():.4f}   {k_est[:, j].mean() / k_true - 1.0:+.2%}    "
        f"{k_est[:, j].std(ddof=1):.4f}     {np.median(u_est[:, j]):.4f}"
    )

# %% [markdown]
# Unweighted log-regression suffers $3\times$ higher scatter, $+2\,\%$ bias, and
# under-quoted uncertainty. Weighting by $\sigma_y / y_i$ restores most of the
# precision yet leaves a $-1.5\,\%$ bias because upward noise fluctuations
# shrink $\sigma_y / y_i$ and receive excess weight. Direct nonlinear least
# squares on the untransformed measurements is unbiased and accurately
# calibrated (note that when measurement noise is *multiplicative*, i.e.
# constant relative error $\sigma_y \propto y$, $u_{\ln y}$ is genuinely
# constant and unweighted $\ln y$ regression becomes optimal).
#
# ## 13.5 When the error bars are unknown or doubtful
#
# Because $\mathsf{C}_\beta = (\mathsf{A}^{\mathsf{T}}\mathsf{W}\mathsf{A})^{-1}$
# depends only on $\sigma_i$ and $\mathsf{A}$, doubling all input error bars
# doubles all parameter uncertainties unless covariance rescaling by $\chi^2_\nu$
# (`scale_cov=True` in `ep.linear_fit`, `absolute_sigma=False` in `curve_fit`)
# is requested. Rescaling recovers the empirical scatter scale when only
# relative weights are known, at the cost of forfeiting $\chi^2_\nu$ as an
# independent goodness-of-fit test.

# %%
f_abs = ep.linear_fit(theta, P, sigma=2.0 * sigma_P)
f_rel = ep.linear_fit(theta, P, sigma=2.0 * sigma_P, scale_cov=True)
assert np.isclose(f_abs.u_slope, 2.0 * fit.u_slope, rtol=1e-12)
assert np.isclose(f_abs.chi2, 0.25 * fit.chi2, rtol=1e-12)

p_small_chi2 = float(chi2.cdf(f_abs.chi2, f_abs.dof))
print(f"true sigma = {sigma_P} kPa; fit performed with doubled sigma = {2.0 * sigma_P} kPa")
print(f"  absolute error bars : u_b = {f_abs.u_slope:.5f} kPa/deg C,  chi2/dof = {f_abs.chi2_red:.2f}")
print(f"  rescaled by chi2/dof: u_b = {f_rel.u_slope:.5f} kPa/deg C")
print(f"  true-sigma reference: u_b = {fit.u_slope:.5f} kPa/deg C")
print(f"lower-tail probability P(chi2 <= {f_abs.chi2:.2f} | dof = {f_abs.dof}): {p_small_chi2:.3f}")

# %% [markdown]
# ## 13.6 Uncertainty in both variables
#
# When the horizontal coordinate $x_i$ also carries random error $\sigma_x$, two
# distinct effects occur:
#
# 1. **Effective vertical variance inflation:** Horizontal scatter $\delta x_i$
#    projects onto vertical residuals as $-b\,\delta x_i$, inflating pointwise
#    residual variance to $\sigma_{\mathrm{eff},i}^2 = \sigma_{y,i}^2 + b^2\sigma_{x,i}^2$.
# 2. **Regression dilution (attenuation towards zero):** Because observed
#    variance $\operatorname{var}(x_{\mathrm{obs}}) = s_x^2 + \sigma_x^2$ exceeds
#    the true signal spread $s_x^2$ while $\operatorname{cov}(x_{\mathrm{obs}}, y_{\mathrm{obs}}) = b s_x^2$
#    is unchanged, ordinary least squares converges to an attenuated slope
#
#    $$ b_{\mathrm{OLS}} \to b\,\frac{s_x^2}{s_x^2 + \sigma_x^2} . $$
#
#    When the error-variance ratio $\lambda = \sigma_y^2 / \sigma_x^2$ is known,
#    **Deming regression** (Deming, 1943) minimises weighted orthogonal
#    distances and eliminates attenuation via
#
#    $$ \hat{b}_{\mathrm{Deming}} = \frac{S_{yy} - \lambda S_{xx} + \sqrt{(S_{yy} - \lambda S_{xx})^2 + 4\lambda S_{xy}^2}}{2 S_{xy}} . $$

# %%
def deming_slope(x_obs, y_obs, lam_ratio):
    """Exact closed-form Deming total-least-squares slope for lambda = sigma_y^2 / sigma_x^2."""
    dx = x_obs - x_obs.mean()
    dy = y_obs - y_obs.mean()
    Sxx = float(np.sum(dx**2))
    Syy = float(np.sum(dy**2))
    Sxy = float(np.sum(dx * dy))
    diff_s = Syy - lam_ratio * Sxx
    return float((diff_s + np.sqrt(diff_s**2 + 4.0 * lam_ratio * Sxy**2)) / (2.0 * Sxy))


b_true_d, sx_err, sy_err = 0.50, 1.0, 0.20
x_true = np.linspace(0.0, 10.0, 20)
ols_slopes, dem_slopes, u_ols_list = [], [], []
lam_val = (sy_err / sx_err) ** 2
for _ in range(4000):
    xo = x_true + rng.normal(0.0, sx_err, x_true.size)
    yo = 2.0 + b_true_d * x_true + rng.normal(0.0, sy_err, x_true.size)
    f_o = ep.linear_fit(xo, yo)
    ols_slopes.append(f_o.slope)
    u_ols_list.append(f_o.u_slope)
    dem_slopes.append(deming_slope(xo, yo, lam_val))

s2_x = float(x_true.var(ddof=1))
b_atten = b_true_d * s2_x / (s2_x + sx_err**2)
assert abs(float(np.mean(ols_slopes)) - b_atten) < 0.015
assert abs(float(np.mean(dem_slopes)) - b_true_d) < 0.2 * abs(float(np.mean(ols_slopes)) - b_true_d)

print(f"true slope                         : {b_true_d:.4f}")
print(f"ordinary least squares, mean slope : {np.mean(ols_slopes):.4f}   (median quoted u_b = {np.median(u_ols_list):.4f})")
print(f"asymptotic attenuation prediction  : {b_atten:.4f}")
print(f"Deming regression, mean slope      : {np.mean(dem_slopes):.4f}")

# %% [markdown]
# Ordinary least squares underestimates the slope by roughly $9\,\%$ — larger
# than its own quoted uncertainty $u_b$ — and collecting more points never cures
# the bias. Deming regression removes the dilution bias; for general unequal and
# correlated $(x_i, y_i)$ uncertainties, York's iterative algorithm (York et al.,
# 2004) generalises Deming regression cleanly.
#
# ## Summary and Self-Check Questions
#
# * Linear least-squares estimates obey $\mathsf{C}_\beta = (\mathsf{A}^{\mathsf{T}}\mathsf{W}\mathsf{A})^{-1}$,
#   evaluated stably via thin SVD of $\mathsf{W}^{1/2}\mathsf{A}$.
# * Slope and intercept share covariance $u_{ab} = -\bar{x}_w / S_{xx}$;
#   dropping $u_{ab}$ overestimates interpolation uncertainties and
#   underestimates opposite-side extrapolation uncertainties.
# * Centring the independent variable at $\bar{x}_w$ orthogonalises $(a', b)$
#   so $u_{a'b} = 0$ without altering any physical prediction.
# * Nonlinear data transformations distort error weights and inject curvature
#   bias; fit the physical model directly whenever additive noise is present.
# * Distinguish trusted absolute uncertainties (`scale_cov=False`,
#   `absolute_sigma=True`) from relative weights rescaled by $\chi^2_\nu$, and
#   use Deming or York regression when horizontal x-errors are non-negligible.
#
# > **Self-Check Question 1:** If a calibration curve is measured exclusively at
# > *negative* values of $x$ $(\bar{x} < 0)$, what is the sign of the
# > intercept–slope correlation $\rho_{ab}$, and why?
# >
# > *Answer:* Because $u_{ab} = -\bar{x}\sigma^2 / S_{xx}$, having $\bar{x} < 0$
# > makes $\rho_{ab} > 0$ (positive correlation). Geometrically, pivoting a line
# > counter-clockwise (increasing slope $b$ positively) around a pivot $(\bar{x}, \bar{y})$
# > Located to the *left* of the vertical y-axis lifts the y-intercept $a$
# > upwards rather than pushing it downwards.
#
# > **Self-Check Question 2:** Suppose an experimenter passes carefully measured
# > instrumental error bars $\sigma_i$ into `scipy.optimize.curve_fit` without
# > setting `absolute_sigma=True`, and the model happens to miss a real
# > oscillation so that $\chi^2_\nu = 9.0$. What happens to the returned
# > parameter uncertainties?
# >
# > *Answer:* With its default `absolute_sigma=False`, `curve_fit` multiplies
# > $\mathsf{C}_\beta$ by $\chi^2_\nu = 9.0$, silently tripling every parameter
# > uncertainty by $\sqrt{9.0} = 3$ and masking the discrepancy between the
# > trusted error bars and the misspecified model.
#
# ## References
#
# * JCGM 100:2008, *Evaluation of measurement data — Guide to the expression of
#   uncertainty in measurement* (GUM), annex H.3.
# * W. E. Deming, *Statistical Adjustment of Data* (Wiley, 1943).
# * D. York, N. M. Evensen, M. López Martínez and J. De Basabe Delgado,
#   "Unified equations for the slope, intercept, and standard errors of the
#   best straight line", *Am. J. Phys.* **72**, 367 (2004).
#
# ## Exercises
#
# [Worked Solutions →](../../solutions/13_solutions.ipynb)
#
# 1. **Minimum prediction uncertainty at the data centroid:** Substitute
#    $u_a^2 = \sigma^2(1/N + \bar{\theta}^2/S_{xx})$, $u_b^2 = \sigma^2/S_{xx}$,
#    and $u_{ab} = -\bar{\theta}\sigma^2/S_{xx}$ into
#    $u_{P^{\ast}}^2 = u_a^2 + (\theta^{\ast})^2 u_b^2 + 2\theta^{\ast} u_{ab}$
#    to prove the exact identity
#    $u_{P^{\ast}}(\theta^{\ast}) = \sigma\sqrt{1/N + (\theta^{\ast} - \bar{\theta})^2 / S_{xx}}$,
#    confirming its global minimum $\sigma/\sqrt{N}$ at $\theta^{\ast} = \bar{\theta}$,
#    and verify numerically against `fit.predict` across $\theta^{\ast} \in [-200, 200]\,^{\circ}\mathrm{C}$.
# 2. **Narrow-range gas thermometry $(0\,^{\circ}\mathrm{C}\text{ to }30\,^{\circ}\mathrm{C})$:**
#    Repeat the 11-point gas-thermometer experiment and 5000-run Monte Carlo
#    simulation with temperatures restricted to $[0, 30]\,^{\circ}\mathrm{C}$
#    $(\sigma_P = 0.25\,\mathrm{kPa})$. Quantify how $\rho_{ab}$ and
#    $u_{\theta_0}$ change relative to the $[0, 100]\,^{\circ}\mathrm{C}$ design,
#    and test whether the sampling distribution of $\theta_0 = -a/b$ remains
#    symmetric or begins to exhibit ratio skewness.
# 3. **Quadratic polynomial confidence band via `ep.general_linear_fit`:**
#    Fit a parabola $y(x) = \beta_0 + \beta_1 x + \beta_2 x^2$ with
#    `ep.general_linear_fit` to $N = 12$ noisy measurements $(\sigma_y = 0.08)$
#    on $x \in [0, 3]$. Compute the pointwise curve uncertainty
#    $u(\hat{y}(x)) = \sqrt{\boldsymbol{\phi}(x)^{\mathsf{T}}\mathsf{C}_\beta\boldsymbol{\phi}(x)}$
#    with $\boldsymbol{\phi}(x) = (1, x, x^2)^{\mathsf{T}}$, compare it against
#    both the diagonal-only approximation (ignoring off-diagonal entries of the
#    $3\times 3$ covariance matrix) and $3000$ Monte Carlo refits.
# 4. **Proportional (constant-relative) noise on an exponential decay:**
#    Modify the exponential decay benchmark of Section 13.4 so that measurement
#    noise is strictly proportional to the true signal (with $\sigma_{y,i} = 0.05\,y_{\mathrm{true},i}$
#    across $t \in [0, 3]\,\mathrm{s}$ uniformly). Compare unweighted $\ln y$ regression,
#    empirical-weight $\ln y$ regression, and weighted nonlinear least squares
#    over $3000$ replicates, and explain why unweighted $\ln y$ regression now
#    achieves optimal precision without noisy-weight bias.
# 5. **Why effective-variance weights do not cure regression dilution:**
#    In the errors-in-variables benchmark of Section 13.6 (with $b_{\mathrm{true}} = 0.50$,
#    $\sigma_x = 1.0$, and $\sigma_y = 0.20$ held fixed), run weighted ordinary least squares
#    using the effective variance $\sigma_{\mathrm{eff}}^2 = \sigma_y^2 + b^2\sigma_x^2$
#    across $4000$ replicates. Show that although $\chi^2_\nu$ is now close to
#    $1$, the fitted slope suffers the *exact same* attenuation bias as
#    unweighted OLS, and explain mathematically why vertical reweighting cannot
#    remove errors-in-variables dilution.

# %% [markdown]
# ***
#
# **Previous:** [12. Covariance and the limits of linearisation](12_covariance_and_limits_of_linearisation.ipynb) &nbsp;·&nbsp; **Next:** [14. Nonlinear least squares](14_nonlinear_least_squares.ipynb)
