# %% [markdown]
# # Chapter 25 — Worked Solutions: Analytical chemistry — a calibration curve and its detection limit
#
# [← Back to Chapter 25](../notebooks/part5_examples/25_calibration_curve_detection_limit.ipynb)
#
# These worked solutions solve Exercises 1–4 of Chapter 25 with exact analytical
# variance formulas, weighted least-squares simulations, noncentral $t$ root
# finding, and trace-monitoring censoring audits.
# %%
from scipy import optimize, stats

a_true, b_true, sigma_true = 2.0, 1.5, 0.8
x_std_base = np.repeat([0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0], 3)
N = x_std_base.size
nu = N - 2
m_rep = 3
alpha = beta = 0.05
t_a = float(stats.t.ppf(1.0 - alpha, nu))
t_b = float(stats.t.ppf(1.0 - beta, nu))

# %% [markdown]
# ## Exercise 1: Low-Concentration Standard Allocation
#
# ### Mathematical Strategy
#
# For any homoscedastic calibration design $\mathbf{x}$ of size $N$ with true
# signal noise $\sigma$ and slope $b$, the expected inverse-prediction standard
# uncertainty at true concentration $x$ is
#
# $$ u(\hat{x}_0; x) = \frac{\sigma}{b}\sqrt{\frac{1}{m} + \frac{1}{N} + \frac{(x - \bar{x})^2}{S_{xx}}} . $$
#
# Shifting three triplicate levels from $\{1, 2, 4\}$ to $\{0.5, 1.0, 1.5\}\ \mathrm{\mu g\,L^{-1}}$
# lowers $\bar{x}$ (bringing the calibration centroid closer to zero) *and*
# expands $S_{xx}$ slightly because points move away from the middle toward the
# lower boundary. Both changes reduce $\bar{x}^2 / S_{xx}$, shrinking $u_0$,
# $x_C$, and $x_D$ while changing $u(\hat{x}_0)$ at $9.5\ \mathrm{\mu g\,L^{-1}}$
# by less than $1\,\%$.
# %%
x_std_low = np.repeat([0.0, 0.5, 1.0, 1.5, 6.0, 8.0, 10.0], 3)


def design_metrics(x_design):
    xb = float(x_design.mean())
    sxx = float(np.sum((x_design - xb) ** 2))
    u0 = (sigma_true / b_true) * np.sqrt(1.0 / m_rep + 1.0 / x_design.size + xb**2 / sxx)
    u95 = (sigma_true / b_true) * np.sqrt(1.0 / m_rep + 1.0 / x_design.size + (9.5 - xb) ** 2 / sxx)
    xc = t_a * u0
    xd = (t_a + t_b) * u0
    return {"x_bar": xb, "Sxx": sxx, "u0": float(u0), "xC": float(xc), "xD": float(xd), "u95": float(u95)}


m_base = design_metrics(x_std_base)
m_low = design_metrics(x_std_low)

print("Metric             Baseline design   Low-conc. design   Change")
for key in ("x_bar", "Sxx", "xC", "xD", "u95"):
    v1, v2 = m_base[key], m_low[key]
    print(f"{key:16s}      {v1:8.4f}          {v2:8.4f}        {(v2 / v1 - 1):+6.2%}")

assert m_low["x_bar"] < m_base["x_bar"]
assert m_low["Sxx"] > m_base["Sxx"]
assert m_low["xD"] < m_base["xD"]

# %% [markdown]
# Concentrating four standards between $0$ and $1.5\ \mathrm{\mu g\,L^{-1}}$
# lowers $\bar{x}$ from $4.43$ to $3.86\ \mathrm{\mu g\,L^{-1}}$ and increases
# $S_{xx}$ by $17\,\%$, reducing $x_C$ and $x_D$ while keeping $u(9.5\ \mathrm{\mu g\,L^{-1}})$
# practically unchanged.
#
# ## Exercise 2: Heteroscedastic Calibration and Weighted Inverse Prediction
#
# ### Mathematical Strategy
#
# When signal noise grows above $5\ \mathrm{\mu g\,L^{-1}}$ as
# $\sigma(x) = \sigma_0\,[1 + 0.25\max(x - 5, 0)]$ $(\sigma_0 = 0.8)$,
# $\sigma(10\ \mathrm{\mu g\,L^{-1}}) = 2.25\,\sigma_0 = 1.80$. Unweighted OLS
# treats noisy high-concentration standards with the same weight as quiet
# low-concentration blanks, corrupting the intercept $\hat{a}$ and inflating the
# pooled residual variance $s^2$ [which overstates $u_0$ and $x_C$ at $x = 0$
# while understating $u(\hat{x}_0)$ at $x = 9.5\ \mathrm{\mu g\,L^{-1}}$].
# Weighted least squares (WLS) with weights $w_i = 1 / \sigma(x_i)^2$ restores
# minimum-variance Gauss–Markov optimality and accurate local uncertainty at
# both ends of the curve.
# %%
def sigma_hetero(x_arr):
    x_v = np.asarray(x_arr, dtype=float)
    return sigma_true * (1.0 + 0.25 * np.maximum(x_v - 5.0, 0.0))


sig_std = sigma_hetero(x_std_base)
w_std = 1.0 / sig_std**2
W_sum = float(np.sum(w_std))
xw_bar = float(np.sum(w_std * x_std_base) / W_sum)
Sxx_w = float(np.sum(w_std * (x_std_base - xw_bar) ** 2))

rng2 = np.random.default_rng(2502)
n_mc2 = 10_000
Y_het = a_true + b_true * x_std_base + rng2.normal(0.0, sig_std, (n_mc2, N))

# OLS estimates
y_mean_ols = Y_het.mean(axis=1, keepdims=True)
b_ols = ((x_std_base - m_base["x_bar"]) * (Y_het - y_mean_ols)).sum(axis=1) / m_base["Sxx"]
a_ols = y_mean_ols[:, 0] - b_ols * m_base["x_bar"]
s_ols = np.sqrt(((Y_het - a_ols[:, None] - b_ols[:, None] * x_std_base) ** 2).sum(axis=1) / nu)

# WLS estimates
yw_bar = (Y_het * w_std).sum(axis=1, keepdims=True) / W_sum
b_wls = (w_std * (x_std_base - xw_bar) * (Y_het - yw_bar)).sum(axis=1) / Sxx_w
a_wls = yw_bar[:, 0] - b_wls * xw_bar

# Test unknown recovery at x = 0.0 (blank) and x = 9.5 ug/L
for x_t in (0.0, 9.5):
    sig_u = float(sigma_hetero(x_t))
    y0_t = a_true + b_true * x_t + rng2.normal(0.0, sig_u / np.sqrt(m_rep), n_mc2)
    x_hat_ols = (y0_t - a_ols) / b_ols
    x_hat_wls = (y0_t - a_wls) / b_wls
    u_stated_ols = (s_ols / b_ols) * np.sqrt(1 / m_rep + 1 / N + (x_hat_ols - m_base["x_bar"]) ** 2 / m_base["Sxx"])
    u_stated_wls = (1.0 / b_wls) * np.sqrt(sig_u**2 / m_rep + 1 / W_sum + (x_hat_wls - xw_bar) ** 2 / Sxx_w)
    print(f"x = {x_t:3.1f} ug/L | OLS scatter = {x_hat_ols.std():.3f} (stated {u_stated_ols.mean():.3f}) | "
          f"WLS scatter = {x_hat_wls.std():.3f} (stated {u_stated_wls.mean():.3f})")
    if x_t == 0.0:
        assert x_hat_wls.std() < x_hat_ols.std()
        assert u_stated_ols.mean() > 1.25 * x_hat_ols.std()
    else:
        assert u_stated_ols.mean() < 0.80 * x_hat_ols.std()
        assert np.isclose(u_stated_wls.mean(), x_hat_wls.std(), rtol=0.03)

# %% [markdown]
# Unweighted OLS gets *both* ends wrong under heteroscedasticity: at $x = 0$,
# its pooled $s$ overstates the blank scatter by $> 35\,\%$ [inflating $x_C$ and
# $x_D$], whereas at $x = 9.5\ \mathrm{\mu g\,L^{-1}}$ it *understates* the true
# scatter by $> 25\,\%$. WLS reduces blank scatter and predicts the exact
# standard uncertainty at both ends.
#
# ## Exercise 3: Exact $x_D = 2 x_C$ Limit and Noncentral $t$ Ratio Across $\nu$
#
# ### Mathematical Strategy
#
# When $\sigma$ and $b$ are known $(\nu \to \infty)$ and $u(\hat{x}_0) = u_0$ is
# constant near zero concentration:
#
# * Under $H_0$ $(x = 0)$, $\hat{x}_0 \sim \mathcal{N}(0, u_0^2)$, so
#   $P(\hat{x}_0 > x_C \mid x = 0) = \alpha \implies x_C = z_{1-\alpha}\,u_0$.
# * Under $H_1$ $(x = x_D)$, $\hat{x}_0 \sim \mathcal{N}(x_D, u_0^2)$, so
#   $P(\hat{x}_0 \le x_C \mid x = x_D) = \beta \implies \Phi\!\left(\frac{x_C - x_D}{u_0}\right) = \beta \implies x_D - x_C = z_{1-\beta}\,u_0$.
#
# When $\alpha = \beta$, $z_{1-\alpha} = z_{1-\beta}$ and therefore
# $x_D = (z_{1-\alpha} + z_{1-\beta}) u_0 = 2 z_{1-\alpha} u_0 = 2 x_C$
# identically. For finite $\nu$ with estimated $s$, the test statistic
# $T = \hat{x}_0 / \hat{u}_0$ at true concentration $x_D$ follows a noncentral
# $t$ distribution with $\nu$ degrees of freedom and noncentrality parameter
# $\delta = x_D / u_{0,\mathrm{true}}$, solving $F_{t,\nu}(t_{1-\alpha,\nu}; \delta) = \beta$.
# %%
z_95 = float(stats.norm.ppf(1.0 - alpha))
assert np.isclose((z_95 + z_95) / z_95, 2.0, rtol=1e-15)

nu_grid = np.array([3, 5, 8, 12, 19, 30, 60, 100])
ratios_nct = []
ratios_approx = []
for df in nu_grid:
    t_crit = float(stats.t.ppf(1.0 - alpha, df))
    delta_exact = float(
        optimize.brentq(lambda d, t_crit=t_crit, df=df: stats.nct.cdf(t_crit, df, d) - beta, t_crit, 5.0 * t_crit)
    )
    ratios_nct.append(delta_exact / t_crit)
    ratios_approx.append((t_crit + t_crit) / t_crit)
ratios_nct = np.array(ratios_nct)

print("  nu    t_{0.95,nu}   exact delta   exact x_D / x_C   2 * t_{0.95,nu} / x_C")
for df, r_ex in zip(nu_grid, ratios_nct):
    tc = float(stats.t.ppf(1.0 - alpha, df))
    print(f" {df:3d}      {tc:6.3f}        {r_ex * tc:6.3f}          {r_ex:6.4f}              2.0000")

assert np.isclose(ratios_nct[nu_grid == 19][0], 2.0, rtol=0.03)
assert abs(ratios_nct[-1] - 2.0) < 0.005

# %% [markdown]
# At $\nu = 19$, the exact noncentral $t$ ratio $x_D / x_C$ is within $2\,\%$ of
# $2.000$, and converges monotonically to $2.0000$ as $\nu \to \infty$.
#
# ## Exercise 4: Upward Bias from Censoring Sub-Threshold Environmental Data
#
# ### Mathematical Strategy
#
# At $x_{\mathrm{true}} = 0.50\ \mathrm{\mu g\,L^{-1}}$ [below $x_C \approx 0.62\ \mathrm{\mu g\,L^{-1}}$],
# individual readings $\hat{x}_{0,j}$ scatter symmetrically around
# $0.50\ \mathrm{\mu g\,L^{-1}}$ with standard deviation $u_0 \approx 0.36\ \mathrm{\mu g\,L^{-1}}$.
# Over $M = 50$ samples, the uncensored mean $\frac{1}{M}\sum_j \hat{x}_{0,j}$
# reduces random noise by $\sqrt{50} \approx 7.1$ and is unbiased. Replacing
# every $\hat{x}_{0,j} \le x_C$ by $0$ (zero-censoring) truncates the left half
# of the distribution—actually *underestimating* $0.50\ \mathrm{\mu g\,L^{-1}}$
# here because $> 60\,\%$ of readings fall below $x_C$ and are zeroed out
# [whereas at $x_{\mathrm{true}} = 0$, zero-censoring biases the mean *upward*].
# %%
def calibrate_many(n_trials, gen):
    Y = a_true + b_true * x_std_base + gen.normal(0.0, sigma_true, (n_trials, N))
    ym = Y.mean(axis=1, keepdims=True)
    sl = ((x_std_base - m_base["x_bar"]) * (Y - ym)).sum(axis=1) / m_base["Sxx"]
    ic = ym[:, 0] - sl * m_base["x_bar"]
    sd = np.sqrt(((Y - ic[:, None] - sl[:, None] * x_std_base) ** 2).sum(axis=1) / nu)
    return ic, sl, sd, ym[:, 0]


rng4 = np.random.default_rng(2504)
n_campaigns = 5000
n_samples = 50
x_trace = 0.50

icpt4, slope4, sd4, _ = calibrate_many(n_campaigns, rng4)
xC4 = t_a * (sd4 / slope4) * np.sqrt(1 / m_rep + 1 / N + m_base["x_bar"] ** 2 / m_base["Sxx"])

Y_mon = a_true + b_true * x_trace + rng4.normal(0.0, sigma_true / np.sqrt(m_rep), (n_campaigns, n_samples))
X_hat = (Y_mon - icpt4[:, None]) / slope4[:, None]
X_zero_cens = np.where(X_hat > xC4[:, None], X_hat, 0.0)
X_half_cens = np.where(X_hat > xC4[:, None], X_hat, 0.5 * xC4[:, None])

mean_uncens = X_hat.mean(axis=1)
mean_zero = X_zero_cens.mean(axis=1)
mean_half = X_half_cens.mean(axis=1)

print(f"True trace concentration                      : {x_trace:.3f} ug/L")
print(f"Uncensored 50-sample average (mean +/- sd)    : {mean_uncens.mean():.3f} +/- {mean_uncens.std():.3f} ug/L")
print(f"Zero-censored (< x_C -> 0) average            : {mean_zero.mean():.3f} +/- {mean_zero.std():.3f} ug/L  (bias {mean_zero.mean() - x_trace:+.3f})")
print(f"Half-threshold (< x_C -> x_C/2) average       : {mean_half.mean():.3f} +/- {mean_half.std():.3f} ug/L  (bias {mean_half.mean() - x_trace:+.3f})")

assert abs(mean_uncens.mean() - x_trace) < 0.01
assert abs(mean_zero.mean() - x_trace) > 0.12

# %%
fig, axes = ep.figure(1, 2)

ax = axes[0]
ax.plot(nu_grid, ratios_nct, "o-", color=ep.COLORS["cobalt"], label=r"exact noncentral-$t$ $x_D / x_C$")
ax.axhline(2.0, color=ep.COLORS["crimson"], ls="--", lw=1.2, label=r"known-$\sigma$ limit ($x_D / x_C = 2$)")
ax.set_xlim(0, 105)
ax.set_ylim(1.94, 2.22)
ax.set_xlabel(r"calibration degrees of freedom $\nu = N - 2$")
ax.set_ylabel(r"ratio $x_D / x_C$ ($\alpha = \beta = 0.05$)")
ax.legend(loc="upper right", fontsize=8.0)
ep.panel_label(ax, "(a)", x=0.05, y=0.94)

ax = axes[1]
bins_c = np.linspace(0.05, 0.85, 55)
ax.hist(mean_uncens, bins=bins_c, density=True, histtype="step", lw=1.6,
        color=ep.COLORS["cobalt"], label="uncensored mean (Ex. 4)")
ax.hist(mean_zero, bins=bins_c, density=True, histtype="step", lw=1.5,
        color=ep.COLORS["crimson"], label=r"censored ($\leq x_C \to 0$)")
ax.hist(mean_half, bins=bins_c, density=True, histtype="step", lw=1.4,
        color=ep.COLORS["cerulean"], label=r"substituted ($\leq x_C \to x_C/2$)")
ax.axvline(x_trace, color="k", ls="--", lw=1.0, label=r"$x_{\mathrm{true}} = 0.50$ µg/L")
ax.set_xlim(0.0, 0.88)
ax.set_ylim(0, 8.2)
ax.set_xlabel("50-sample campaign mean (µg/L)")
ax.set_ylabel("probability density (L / µg)")
ax.legend(loc="upper left", fontsize=7.5)
ep.panel_label(ax, "(b)", x=0.90, y=0.94)
plt.show()

# %% [markdown]
# * **Panel (a)** verifies Exercise 3: at small $\nu$, skewness of the
#   noncentral $t$ distribution makes $x_D / x_C$ slightly larger than $2$,
#   approaching $2.000$ smoothly as $\nu \to \infty$.
# * **Panel (b)** verifies Exercise 4: averaging $50$ uncensored measurements
#   recovers $x_{\mathrm{true}} = 0.50\ \mathrm{\mu g\,L^{-1}}$ without bias,
#   whereas zero-censoring sub-threshold readings biases the campaign mean down
#   to $\approx 0.34\ \mathrm{\mu g\,L^{-1}}$ (a $-32\,\%$ systematic error).
#
# * * *
#
# [← Chapter 24 Solutions](24_solutions.ipynb) &nbsp;·&nbsp; [Chapter 26 Solutions →](26_solutions.ipynb)
