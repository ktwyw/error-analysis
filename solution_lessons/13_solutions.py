# %% [markdown]
# # Chapter 13 — Worked Solutions: Fit parameters and their covariance
#
# [← Back to Chapter 13](../notebooks/part3_data_analysis/13_fit_parameter_covariance.ipynb)
#
# Complete analytical derivations, executable verification code, quantitative
# `assert` checks, and diagnostic figures for all five exercises in Chapter 13.

# %%
from scipy import stats
from scipy.optimize import curve_fit

if (_ip := sys.modules.get("IPython")) is not None and (_sh := _ip.get_ipython()) is not None:
    _sh.run_line_magic("matplotlib", "inline")
    ep.use_style()

rng = np.random.default_rng(1013)

# %% [markdown]
# ## Exercise 13.1 — Minimum prediction uncertainty at the data centroid
#
# **Problem.** Prove algebraically from $u_{P^{\ast}}^2 = u_a^2 + (\theta^{\ast})^2 u_b^2 + 2\theta^{\ast}u_{ab}$
# that $u_{P^{\ast}}$ attains its global minimum $\sigma/\sqrt{N}$ at
# $\theta^{\ast} = \bar{\theta}$, and verify against `fit.predict`.
#
# **Derivation.** Substitute $u_a^2 = \sigma^2(1/N + \bar{\theta}^2/S_{xx})$,
# $u_b^2 = \sigma^2/S_{xx}$, and $u_{ab} = -\bar{\theta}\sigma^2/S_{xx}$:
#
# $$ u_{P^{\ast}}^2 = \sigma^2\left[\frac{1}{N} + \frac{\bar{\theta}^2 - 2\theta^{\ast}\bar{\theta} + (\theta^{\ast})^2}{S_{xx}}\right]
#    = \sigma^2\left[\frac{1}{N} + \frac{(\theta^{\ast} - \bar{\theta})^2}{S_{xx}}\right] . $$
#
# Because $(\theta^{\ast} - \bar{\theta})^2 / S_{xx} \ge 0$ with equality if and
# only if $\theta^{\ast} = \bar{\theta}$, the global minimum is
# $u_{\min} = \sigma / \sqrt{N}$ at the centroid $\bar{\theta}$.

# %%
theta0_true, P0_true, sigma_P = -273.15, 101.3, 0.25
theta_wide = np.arange(0.0, 101.0, 10.0)
P_wide = P0_true * (1.0 - theta_wide / theta0_true) + rng.normal(0.0, sigma_P, theta_wide.size)
fit_wide = ep.linear_fit(theta_wide, P_wide, sigma=sigma_P)

th_grid = np.linspace(-200.0, 200.0, 401)
_, u_pred_ep = fit_wide.predict(th_grid)
Sxx_w = float(np.sum((theta_wide - theta_wide.mean()) ** 2))
u_pred_exact = sigma_P * np.sqrt(1.0 / theta_wide.size + (th_grid - theta_wide.mean()) ** 2 / Sxx_w)

assert np.allclose(u_pred_ep, u_pred_exact, rtol=1e-12)
assert np.isclose(float(u_pred_ep.min()), sigma_P / np.sqrt(theta_wide.size), rtol=1e-12)
assert np.isclose(float(th_grid[int(np.argmin(u_pred_ep))]), float(theta_wide.mean()), atol=1e-12)
print(f"Minimum line uncertainty {u_pred_ep.min():.4f} kPa attained at theta* = {th_grid[int(np.argmin(u_pred_ep))]:.1f} deg C")

# %% [markdown]
# ## Exercise 13.2 — Narrow-range gas thermometry $(0\,^{\circ}\mathrm{C}\text{ to }30\,^{\circ}\mathrm{C})$
#
# **Problem.** Repeat the 11-point gas-thermometer experiment restricted to
# $[0, 30]\,^{\circ}\mathrm{C}$. Quantify how $\rho_{ab}$, $u_{\theta_0}$, and
# the symmetry of $\theta_0 = -a/b$ change.
#
# **Derivation.** Compressing the span from $100\,^{\circ}\mathrm{C}$ to
# $30\,^{\circ}\mathrm{C}$ (a $3.33\times$ narrower span) shrinks $S_{xx}$ by
# $(10/3)^2 = 11.11\times$ and raises $u_b / b$ from $0.64\,\%$ to $2.14\,\%$.
# Because $\bar{\theta}/\sqrt{S_{xx}/N}$ stays invariant at $15 / \sqrt{90} = 50 / \sqrt{1000}$,
# $\rho_{ab} = -0.8452$ is unchanged; however, extrapolating $273\,^{\circ}\mathrm{C}$
# from a $30\,^{\circ}\mathrm{C}$ lever arm expands $u_{\theta_0}$ more than
# threefold (from $\approx 2.0\,^{\circ}\mathrm{C}$ to $\approx 6.2\,^{\circ}\mathrm{C}$ spread)
# and introduces mild negative skewness in $\theta_0 = -a/b$ (ratio nonlinearity
# towards larger negative temperatures when $b$ fluctuates low).

# %%
theta_narrow = np.linspace(0.0, 30.0, 11)
P_nar_1 = P0_true * (1.0 - theta_narrow / theta0_true) + rng.normal(0.0, sigma_P, theta_narrow.size)
fit_nar = ep.linear_fit(theta_narrow, P_nar_1, sigma=sigma_P)

_, u_th0_wide = ep.propagate(lambda a, b: -a / b, [fit_wide.intercept, fit_wide.slope], cov=fit_wide.cov)
_, u_th0_nar = ep.propagate(lambda a, b: -a / b, [fit_nar.intercept, fit_nar.slope], cov=fit_nar.cov)

n_mc_gas = 5000
th0_mc_wide = np.empty(n_mc_gas)
th0_mc_nar = np.empty(n_mc_gas)
for i in range(n_mc_gas):
    fw = ep.linear_fit(theta_wide, P0_true * (1.0 - theta_wide / theta0_true) + rng.normal(0.0, sigma_P, 11), sigma=sigma_P)
    fn = ep.linear_fit(theta_narrow, P0_true * (1.0 - theta_narrow / theta0_true) + rng.normal(0.0, sigma_P, 11), sigma=sigma_P)
    th0_mc_wide[i] = -fw.intercept / fw.slope
    th0_mc_nar[i] = -fn.intercept / fn.slope

skew_wide = float(stats.skew(th0_mc_wide))
skew_nar = float(stats.skew(th0_mc_nar))

print(f"Wide   [0, 100] C: rho_ab = {fit_wide.correlation:+.4f}, linear u(theta_0) = {u_th0_wide:.2f} C, MC std = {th0_mc_wide.std(ddof=1):.2f} C, skew = {skew_wide:+.3f}")
print(f"Narrow [0,  30] C: rho_ab = {fit_nar.correlation:+.4f}, linear u(theta_0) = {u_th0_nar:.2f} C, MC std = {th0_mc_nar.std(ddof=1):.2f} C, skew = {skew_nar:+.3f}")

assert np.isclose(fit_nar.correlation, fit_wide.correlation, rtol=1e-12)
assert u_th0_nar > 2.5 * u_th0_wide
assert skew_nar < -0.08 and abs(skew_nar) > abs(skew_wide)  # left-skewed towards more negative theta_0

# %% [markdown]
# ## Exercise 13.3 — Quadratic polynomial confidence band via `ep.general_linear_fit`
#
# **Problem.** Fit $y(x) = \beta_0 + \beta_1 x + \beta_2 x^2$ with
# `ep.general_linear_fit` to $N = 12$ points on $[0, 3]$ $(\sigma_y = 0.08)$,
# evaluate $u(\hat{y}(x)) = \sqrt{\boldsymbol{\phi}(x)^{\mathsf{T}}\mathsf{C}_\beta\boldsymbol{\phi}(x)}$,
# and verify against $3000$ Monte Carlo refits and against the naive diagonal
# formula.
#
# **Derivation.** For $\hat{y}(x) = \boldsymbol{\phi}(x)^{\mathsf{T}}\hat{\boldsymbol{\beta}}$
# with $\boldsymbol{\phi}(x) = (1, x, x^2)^{\mathsf{T}}$, first-order propagation
# is exact and gives $u^2(\hat{y}(x)) = \boldsymbol{\phi}(x)^{\mathsf{T}}\mathsf{C}_\beta\boldsymbol{\phi}(x)$.
# Because $\beta_1$ and $\beta_2$ are strongly negatively correlated $(\rho_{12} \approx -0.97)$
# on $[0, 3]$, dropping off-diagonal covariances overestimates $u(\hat{y}(x))$ by
# up to $4\times$ inside the data domain.

# %%
x_poly = np.linspace(0.0, 3.0, 12)
sig_poly = 0.08
beta_true_p = np.array([1.2, -0.8, 0.45])
A_poly = np.column_stack([np.ones_like(x_poly), x_poly, x_poly**2])
y_poly = A_poly @ beta_true_p + rng.normal(0.0, sig_poly, x_poly.size)

beta_hat_p, C_poly, chi2_p, dof_p = ep.general_linear_fit(A_poly, y_poly, sigma=sig_poly)

xg_p = np.linspace(0.0, 3.0, 150)
Phi_g = np.column_stack([np.ones_like(xg_p), xg_p, xg_p**2])
yg_p = Phi_g @ beta_hat_p
u_full_p = np.sqrt(np.einsum("ni,ij,nj->n", Phi_g, C_poly, Phi_g))
u_diag_p = np.sqrt(Phi_g**2 @ np.diag(C_poly))

# Monte Carlo verification over 3000 refits
Y_mc_curves = np.empty((3000, xg_p.size))
for i in range(3000):
    yi = A_poly @ beta_true_p + rng.normal(0.0, sig_poly, x_poly.size)
    bi, _, _, _ = ep.general_linear_fit(A_poly, yi, sigma=sig_poly)
    Y_mc_curves[i] = Phi_g @ bi
u_mc_p = Y_mc_curves.std(axis=0, ddof=1)

print(f"Max relative diff between full 3x3 covariance band and MC: {np.max(np.abs(u_mc_p - u_full_p) / u_full_p):.3f}")
print(f"Max overestimation ratio u_diag / u_full inside [0, 3]    : {np.max(u_diag_p / u_full_p):.2f}x")

assert np.allclose(u_mc_p, u_full_p, rtol=0.05)
assert np.max(u_diag_p / u_full_p) > 3.5

# %% [markdown]
# ## Exercise 13.4 — Proportional $(5\,\%)$ noise on an exponential decay
#
# **Problem.** Repeat Section 13.4's exponential decay benchmark when noise is
# proportional to the true signal $(\sigma_{y,i} = 0.05\,y_{\mathrm{true},i})$.
# Determine which method is best and why.
#
# **Derivation.** Under multiplicative relative noise $y_i = y_{\mathrm{true},i}(1 + \varepsilon_i)$
# with $\operatorname{std}(\varepsilon_i) = \delta = 0.05$,
# $\ln y_i = \ln A - k t_i + \ln(1 + \varepsilon_i)$, where every observation has
# *identical* variance $\operatorname{var}[\ln(1 + \varepsilon_i)] \approx \delta^2$
# independent of $t_i$ (and any tiny $-\frac{1}{2}\delta^2$ constant shift is
# absorbed entirely into the intercept $\ln A$, leaving the slope $-k$ completely
# unbiased). By contrast, empirical weights $\hat{\sigma}_i = 0.05\,y_i$ assign
# larger weight to downward fluctuations $y_i < y_{\mathrm{true},i}$, biasing
# empirical-weight fits. Thus **unweighted $\ln y$ regression** (and true-weight
# nonlinear WLS) are optimal and unbiased.

# %%
A_tr, k_tr, rel_sig = 1.0, 1.0, 0.05
t_d = np.linspace(0.0, 3.0, 16)
y_tr = A_tr * np.exp(-k_tr * t_d)
sig_prop = rel_sig * y_tr

n_mc_exp = 3000
k_prop = np.empty((n_mc_exp, 3))
for i in range(n_mc_exp):
    y_i = y_tr + rng.normal(0.0, sig_prop)
    f_unw = ep.linear_fit(t_d, np.log(y_i))
    # Empirical weights 0.05 * y_i give constant sigma_ln_y = 0.05 in log space,
    # whereas nonlinear fit with empirical sigma = 0.05 * y_i biases k; compare against true-sigma nonlinear fit:
    popt_true_w, _ = curve_fit(lambda tv, Av, kv: Av * np.exp(-kv * tv), t_d, y_i, p0=[1.0, 1.0], sigma=sig_prop, absolute_sigma=True)
    popt_unw_nl, _ = curve_fit(lambda tv, Av, kv: Av * np.exp(-kv * tv), t_d, y_i, p0=[1.0, 1.0])
    k_prop[i] = -f_unw.slope, popt_true_w[1], popt_unw_nl[1]

print("Proportional 5 % noise (true k = 1.0000):")
for idx, label in enumerate(("unweighted log fit", "weighted nonlinear (true sigma)", "unweighted nonlinear fit")):
    print(f"  {label:<32}: mean = {k_prop[:, idx].mean():.4f}, std = {k_prop[:, idx].std(ddof=1):.4f}")

# Unweighted log fit is unbiased and matches optimal weighted nonlinear precision, beating unweighted nonlinear
assert abs(float(k_prop[:, 0].mean()) - k_tr) < 3e-3
assert abs(float(k_prop[:, 0].std(ddof=1)) - float(k_prop[:, 1].std(ddof=1))) / float(k_prop[:, 1].std(ddof=1)) < 0.03
assert float(k_prop[:, 0].std(ddof=1)) < 0.70 * float(k_prop[:, 2].std(ddof=1))

# %% [markdown]
# ## Exercise 13.5 — Why effective-variance weights do not cure regression dilution
#
# **Problem.** Apply effective-variance weighted least squares
# $(\sigma_{\mathrm{eff}}^2 = \sigma_y^2 + b^2\sigma_x^2)$ to the errors-in-variables
# benchmark of Section 13.6 and check whether the attenuation bias disappears.
#
# **Derivation.** When $\sigma_{x,i} = \sigma_x$ and $\sigma_{y,i} = \sigma_y$ are
# uniform across all points, $\sigma_{\mathrm{eff},i}^2 = \sigma_y^2 + b^2\sigma_x^2$
# is a *constant* across $i$. Multiplying every weight $w_i$ by a constant leaves
# the weighted least-squares normal equations unchanged:
# $\hat{b}_{\mathrm{eff}} \equiv \hat{b}_{\mathrm{OLS}}$ point-for-point. Even
# with unequal $\sigma_{x,i}$, vertical reweighting still minimises vertical
# residuals against noisy $x_{\mathrm{obs},i} = x_{\mathrm{true},i} + \delta x_i$
# rather than adjusting the latent $x_i$ coordinates, so the denominator
# $S_{xx}$ remains inflated by $N\sigma_x^2$ and attenuation persists unchanged.

# %%
b_tr_eiv, sx_e, sy_e = 0.50, 1.0, 0.20
xt_eiv = np.linspace(0.0, 10.0, 20)
sig_eff = float(np.sqrt(sy_e**2 + b_tr_eiv**2 * sx_e**2))

b_ols_e, b_eff_e, chi2_red_eff = [], [], []
for _ in range(4000):
    xo = xt_eiv + rng.normal(0.0, sx_e, xt_eiv.size)
    yo = 2.0 + b_tr_eiv * xt_eiv + rng.normal(0.0, sy_e, xt_eiv.size)
    f_unw = ep.linear_fit(xo, yo)
    f_eff = ep.linear_fit(xo, yo, sigma=sig_eff)
    b_ols_e.append(f_unw.slope)
    b_eff_e.append(f_eff.slope)
    chi2_red_eff.append(f_eff.chi2_red)

print(f"True slope                    : {b_tr_eiv:.4f}")
print(f"Unweighted OLS mean slope     : {np.mean(b_ols_e):.4f}")
print(f"Effective-variance mean slope : {np.mean(b_eff_e):.4f}  (mean chi2_red = {np.mean(chi2_red_eff):.3f})")

assert np.allclose(b_ols_e, b_eff_e, rtol=1e-12)
assert abs(float(np.mean(b_eff_e)) - b_tr_eiv) > 0.04  # full ~9% attenuation bias remains
assert 0.90 < float(np.mean(chi2_red_eff)) < 1.10

# %%
fig, axes = ep.figure(1, 2)

# (a) Exercise 13.3: Quadratic polynomial fit comparing full 3x3 covariance band vs diagonal-only band
ax = axes[0]
ax.fill_between(xg_p, yg_p - 2 * u_diag_p, yg_p + 2 * u_diag_p, color=ep.COLORS["peach"], alpha=0.75, label=r"$\pm 2u$ (cov. ignored)")
ax.fill_between(xg_p, yg_p - 2 * u_full_p, yg_p + 2 * u_full_p, color=ep.COLORS["sky"], alpha=0.90, label=r"$\pm 2u$ (full $3\times 3$ $\mathsf{C}_\beta$)")
ax.plot(xg_p, yg_p, color=ep.COLORS["cobalt"], lw=1.5, label="quadratic WLS fit")
ax.errorbar(x_poly, y_poly, yerr=sig_poly, fmt="o", color="0.2", ms=4.0, label="data")
ax.set_xlabel("$x$ (-)")
ax.set_ylabel("$y(x)$ (-)")
ax.legend(loc="upper left", fontsize=7.9)
ep.panel_label(ax, "(a)", x=0.88, y=0.14)

# (b) Exercise 13.2: Wide [0, 100] C vs narrow [0, 30] C extrapolated absolute-zero distributions
ax = axes[1]
bins_z = np.linspace(-296.0, -252.0, 56)
ax.hist(th0_mc_nar, bins=bins_z, density=True, histtype="step", lw=1.5, color=ep.COLORS["crimson"], label="narrow $[0, 30]$ °C")
ax.hist(th0_mc_wide, bins=bins_z, density=True, color=ep.COLORS["sky"], edgecolor="none", label="wide $[0, 100]$ °C")
ax.axvline(theta0_true, color="0.2", ls="--", lw=1.1, label="true $-273.15$ °C")
ax.set_xlim(-300.0, -250.0)
ax.set_ylim(0.0, 0.21)
ax.set_xlabel(r"extrapolated absolute zero $\theta_0$ (°C)")
ax.set_ylabel("probability density (°C$^{-1}$)")
ax.legend(loc="upper left", fontsize=7.9)
ep.panel_label(ax, "(b)", x=0.88, y=0.94)
plt.show()

# %% [markdown]
# ### How to Read the Figure
#
# * **Panel `(a)` (Exercise 13.3 polynomial covariance envelope):** Strong
#   off-diagonal parameter correlations in $(1, x, x^2)$ cancel throughout the
#   interior of $[0, 3]$, keeping the true $\pm 2u$ curve uncertainty (sky band)
#   almost four times narrower than naive diagonal quadrature (peach band).
# * **Panel `(b)` (Exercise 13.2 extrapolation lever arm):** Shrinking the
#   gas-thermometer calibration domain from $[0, 100]\,^{\circ}\mathrm{C}$ to
#   $[0, 30]\,^{\circ}\mathrm{C}$ broadens the extrapolated absolute-zero
#   distribution more than threefold and introduces a mild left tail towards
#   more negative temperatures.
#
# ***
#
# [← Chapter 12 Solutions](12_solutions.ipynb) &nbsp;·&nbsp; [Chapter 14 Solutions →](14_solutions.ipynb)
