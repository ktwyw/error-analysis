# %% [markdown]
# # Chapter 7 — Worked Solutions: Estimators and maximum likelihood
#
# [← Back to Chapter 7](../notebooks/part2_probability_statistics/07_estimators_and_maximum_likelihood.ipynb)
#
# Complete analytical derivations, executable verification code, quantitative
# `assert` checks, and diagnostic figures for all five exercises in Chapter 7.

# %%
from scipy import optimize

if (_ip := sys.modules.get("IPython")) is not None and (_sh := _ip.get_ipython()) is not None:
    _sh.run_line_magic("matplotlib", "inline")
    ep.use_style()

rng = np.random.default_rng(1007)

# %% [markdown]
# ## Exercise 7.1 — Minimum-MSE variance divisor
#
# **Problem.** Derive the analytical mean-square error of
# $\hat{\sigma}_d^2 = \sum_{i=1}^N (x_i - \bar{x})^2 / d$ for $N$ normal readings,
# prove that it is minimised at $d = N + 1$, and verify the exact MSE curve by
# Monte Carlo simulation across $d \in \{2, 3, \dots, 9\}$ for $N = 5$.
#
# **Derivation.** For $N$ independent readings from $\mathcal{N}(\mu, \sigma^2)$,
# Cochran's theorem gives $Q = \sum_{i=1}^N (x_i - \bar{x})^2 / \sigma^2 \sim \chi^2_\nu$
# with $\nu = N - 1$, which has $\langle Q \rangle = N - 1$ and
# $\operatorname{var}(Q) = 2(N - 1)$. For $\hat{\sigma}_d^2 = \sigma^2 Q / d$:
#
# $$ b(d) = \left(\frac{N - 1}{d} - 1\right)\sigma^2, \qquad
#    \operatorname{var}(\hat{\sigma}_d^2) = \frac{2(N - 1)}{d^2}\,\sigma^4 , $$
#
# $$ \mathrm{MSE}(d) = \sigma^4\left[\frac{2(N - 1)}{d^2} + \left(\frac{N - 1}{d} - 1\right)^2\right]
#    = \sigma^4\left[\frac{N^2 - 1}{d^2} - \frac{2(N - 1)}{d} + 1\right] . $$
#
# Differentiating with respect to $u = 1/d$ gives
# $2(N^2 - 1)u - 2(N - 1) = 0 \implies u = (N - 1)/(N^2 - 1) = 1/(N + 1)$, so
# $d^{\ast} = N + 1$ with minimum $\mathrm{MSE}(N + 1) = \frac{2}{N + 1}\sigma^4$.

# %%
N_ex1, sigma2_ex1 = 5, 1.0
divisors = np.arange(2, 10, dtype=float)
X_ex1 = rng.normal(0.0, 1.0, (400_000, N_ex1))
ss_ex1 = ((X_ex1 - X_ex1.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)

rmse_sim_ex1 = np.array([np.sqrt(np.mean((ss_ex1 / d - sigma2_ex1) ** 2)) for d in divisors])
rmse_exact_ex1 = np.sqrt((N_ex1**2 - 1.0) / divisors**2 - 2.0 * (N_ex1 - 1.0) / divisors + 1.0) * sigma2_ex1

print("  d    simulated RMSE    exact RMSE")
for d_val, r_sim, r_ex in zip(divisors, rmse_sim_ex1, rmse_exact_ex1):
    print(f"  {int(d_val)}        {r_sim:.4f}          {r_ex:.4f}")

assert np.allclose(rmse_sim_ex1, rmse_exact_ex1, rtol=8e-3)
assert int(divisors[int(np.argmin(rmse_sim_ex1))]) == N_ex1 + 1
assert int(divisors[int(np.argmin(rmse_exact_ex1))]) == N_ex1 + 1

# %% [markdown]
# ## Exercise 7.2 — Poisson maximum likelihood and likelihood interval
#
# **Problem.** Derive the maximum-likelihood estimate of the Poisson mean $\mu$
# from $N$ counts $n_1, \dots, n_N$ (and from a single count $n$ observation), obtain its
# curvature uncertainty, and compare with the $\Delta\ln L = 1/2$ interval for
# $n = 4$.
#
# **Derivation.** With $P(n_i; \mu) = \mu^{n_i} e^{-\mu} / \Gamma(n_i + 1)$,
# dropping the denominator independent of $\mu$ gives
#
# $$ \ln L(\mu) = \left(\sum_{i=1}^{N} n_i\right)\ln\mu - N\mu + \text{const} . $$
#
# Setting $\partial\ln L / \partial\mu = (\sum n_i)/\mu - N = 0$ yields
# $\hat{\mu} = \bar{n}$ (reducing to $\hat{\mu} = n$ for a single observation). The negative second
# derivative at $\hat{\mu}$ is
#
# $$ -\left.\frac{\partial^2\ln L}{\partial\mu^2}\right|_{\hat{\mu}} = \frac{\sum n_i}{\hat{\mu}^2} = \frac{N}{\hat{\mu}}
#    \implies \sigma_{\hat{\mu}} = \sqrt{\frac{\hat{\mu}}{N}} \quad (\text{or }\sqrt{n}\text{ for }N = 1) . $$

# %%
n_single = 4
mu_hat_p = float(n_single)
u_curv_p = float(np.sqrt(n_single))


def lnL_poisson_shift(mu_val, n_cnt):
    """Profile log-likelihood difference ln L(mu) - ln L(n) for a single Poisson count n > 0."""
    return n_cnt * np.log(mu_val / n_cnt) - (mu_val - n_cnt)


mu_lo_p = float(optimize.brentq(lambda m: lnL_poisson_shift(m, n_single) + 0.5, 1e-4, mu_hat_p))
mu_hi_p = float(optimize.brentq(lambda m: lnL_poisson_shift(m, n_single) + 0.5, mu_hat_p, 20.0))
garwood_lo, garwood_hi = ep.poisson_interval(n_single, cl=0.6827)

print(f"n = {n_single}: MLE = {mu_hat_p:.2f}, curvature interval = [{mu_hat_p - u_curv_p:.3f}, {mu_hat_p + u_curv_p:.3f}]")
print(f"Delta ln L = 1/2 interval = [{mu_lo_p:.3f}, {mu_hi_p:.3f}]  (-{mu_hat_p - mu_lo_p:.3f} / +{mu_hi_p - mu_hat_p:.3f})")
print(f"Exact Garwood 68.3 % CI   = [{garwood_lo:.3f}, {garwood_hi:.3f}]")

assert abs(u_curv_p - 2.0) < 1e-12
assert (mu_hi_p - mu_hat_p) > (mu_hat_p - mu_lo_p)  # right-skewed Poisson likelihood
assert np.isclose(lnL_poisson_shift(mu_lo_p, n_single), -0.5, atol=1e-12)
assert np.isclose(lnL_poisson_shift(mu_hi_p, n_single), -0.5, atol=1e-12)

# %% [markdown]
# ## Exercise 7.3 — Joint Gaussian MLE bias
#
# **Problem.** For $N$ normal readings with unknown $\mu$ and $\sigma^2$, find
# $\hat{\sigma}_{\mathrm{ML}}^2$, determine its exact bias, and verify
# numerically across $N \in \{3, 5, 10, 30\}$.
#
# **Derivation.** Writing $v = \sigma^2$,
#
# $$ \ln L(\mu, v) = -\frac{N}{2}\ln(2\pi) - \frac{N}{2}\ln v - \frac{1}{2v}\sum_{i=1}^{N}(x_i - \mu)^2 . $$
#
# Setting $\partial\ln L / \partial\mu = 0$ gives $\hat{\mu} = \bar{x}$, and
# setting $\partial\ln L / \partial v|_{\hat{\mu}} = -\frac{N}{2v} + \frac{1}{2v^2}\sum(x_i - \bar{x})^2 = 0$
# yields
#
# $$ \hat{\sigma}_{\mathrm{ML}}^2 = \frac{1}{N}\sum_{i=1}^{N}(x_i - \bar{x})^2 = \frac{N - 1}{N}\,s^2 . $$
#
# Because $\langle s^2\rangle = \sigma^2$, $\langle\hat{\sigma}_{\mathrm{ML}}^2\rangle = \frac{N - 1}{N}\sigma^2$,
# so the MLE has negative finite-sample bias $b = -\sigma^2 / N$.

# %%
sigma2_true = 2.25
print("  N    simulated <sigma^2_ML>    exact (N-1)/N * sigma^2    bias")
for N_g in (3, 5, 10, 30):
    xg = rng.normal(4.0, np.sqrt(sigma2_true), (200_000, N_g))
    v_ml = xg.var(axis=1, ddof=0)
    exact_mean = (N_g - 1.0) / N_g * sigma2_true
    assert abs(float(v_ml.mean()) - exact_mean) < 8e-3
    print(f"{N_g:3d}            {v_ml.mean():.4f}                    {exact_mean:.4f}          {v_ml.mean() - sigma2_true:+.4f}")

# Direct numerical optimisation check on one sample
x_one = rng.normal(4.0, np.sqrt(sigma2_true), 8)
res_opt = optimize.minimize(
    lambda p: 0.5 * x_one.size * np.log(2.0 * np.pi * p[1]) + 0.5 * np.sum((x_one - p[0]) ** 2) / p[1],
    x0=[float(x_one.mean()), 1.5],
    bounds=[(None, None), (1e-8, None)],
)
assert np.isclose(res_opt.x[0], float(x_one.mean()), rtol=1e-6)
assert np.isclose(res_opt.x[1], float(x_one.var(ddof=0)), rtol=1e-5)

# %% [markdown]
# ## Exercise 7.4 — Midrange estimator on a shifted uniform interval
#
# **Problem.** For readings from $\mathcal{U}(\theta, \theta + 1)$, compare the
# midrange estimator $\hat{\theta}_{\mathrm{mid}} = \frac{1}{2}(\min_i x_i + \max_i x_i - 1)$
# against $\hat{\theta}_{\mathrm{MM}} = \bar{x} - \frac{1}{2}$.
#
# **Derivation.** Write $x_i = \theta + u_i$ with $u_i \sim \mathcal{U}(0, 1)$.
# Order statistics satisfy $\langle\min u_i\rangle = 1/(N + 1)$ and
# $\langle\max u_i\rangle = N/(N + 1)$, so
# $\langle\hat{\theta}_{\mathrm{mid}}\rangle = \theta + \frac{1}{2}[1/(N+1) + N/(N+1) - 1] = \theta$
# (unbiased). From joint order-statistic moments,
#
# $$ \operatorname{var}(\hat{\theta}_{\mathrm{mid}}) = \frac{1}{2(N + 1)(N + 2)}, \qquad
#    \operatorname{var}(\hat{\theta}_{\mathrm{MM}}) = \frac{1}{12 N} . $$

# %%
theta_shift = 3.5
print("  N    std(midrange)   exact midrange   std(mean - 1/2)   exact MM    ratio")
for N_u in (5, 10, 20, 50, 100):
    xu = rng.uniform(theta_shift, theta_shift + 1.0, (100_000, N_u))
    th_mid = 0.5 * (xu.min(axis=1) + xu.max(axis=1) - 1.0)
    th_mm = xu.mean(axis=1) - 0.5
    sd_mid_ex = float(1.0 / np.sqrt(2.0 * (N_u + 1.0) * (N_u + 2.0)))
    sd_mm_ex = float(1.0 / np.sqrt(12.0 * N_u))
    assert abs(float(th_mid.mean()) - theta_shift) < 3e-3
    assert np.isclose(float(th_mid.std(ddof=1)), sd_mid_ex, rtol=0.02)
    assert np.isclose(float(th_mm.std(ddof=1)), sd_mm_ex, rtol=0.02)
    print(
        f"{N_u:3d}       {th_mid.std(ddof=1):.5f}         {sd_mid_ex:.5f}          "
        f"{th_mm.std(ddof=1):.5f}        {sd_mm_ex:.5f}     {th_mm.std(ddof=1) / th_mid.std(ddof=1):5.2f}"
    )

# %% [markdown]
# ## Exercise 7.5 — Reparametrisation invariance of likelihood intervals
#
# **Problem.** Find the $\Delta\ln L = 1/2$ interval for $\lambda = 1/\tau$
# $(\mathrm{s}^{-1})$ on the five decays `t5` of Section 7.4, verify that it
# equals $[1/\tau_{\mathrm{hi}}, 1/\tau_{\mathrm{lo}}]$, and show that symmetric
# curvature intervals violate reciprocal invariance.
#
# **Derivation.** In rate coordinates $p(t; \lambda) = \lambda e^{-\lambda t}$, so
# $\ln L_{\mathrm{rate}}(\lambda) = N\ln\lambda - \lambda\sum t_i = \ln L_{\mathrm{time}}(1/\lambda)$.
# Maximising gives $\hat{\lambda} = N / \sum t_i = 1/\hat{\tau}$, and
# $\ln L_{\mathrm{rate}}(\lambda) - \ln L_{\max} = -1/2$ is satisfied at
# $\lambda_{\mathrm{lo}} = 1/\tau_{\mathrm{hi}}$ and $\lambda_{\mathrm{hi}} = 1/\tau_{\mathrm{lo}}$
# identically. Conversely, $-\partial^2\ln L_{\mathrm{rate}}/\partial\lambda^2 = N/\lambda^2$
# gives symmetric curvature endpoints $\hat{\lambda}(1 \pm 1/\sqrt{N})$, whereas
# inverting $\hat{\tau}(1 \pm 1/\sqrt{N})$ gives $\hat{\lambda} / (1 \mp 1/\sqrt{N})$.

# %%
# Reproduce exact t5 dataset from Chapter 7 sequence
rng_ch7 = np.random.default_rng(107)
for N_skip in (2, 3, 5, 10, 30):
    _ = rng_ch7.normal(0.0, 1.0, (200_000, N_skip))
_ = rng_ch7.normal(0.0, 1.0, (400_000, 5))
for N_skip in (2, 5, 10, 20, 50, 100, 200):
    _ = rng_ch7.uniform(0.0, 1.0, (100_000, N_skip))
t5 = rng_ch7.exponential(2.0, 5)

tau_hat = float(t5.mean())
lam_hat = 1.0 / tau_hat
N5 = t5.size

lnL_tau = lambda tau_v: -N5 * np.log(tau_v) - float(np.sum(t5)) / tau_v
lnL_lam = lambda lam_v: N5 * np.log(lam_v) - lam_v * float(np.sum(t5))

tau_lo = float(optimize.brentq(lambda x: lnL_tau(x) - (lnL_tau(tau_hat) - 0.5), 1e-4 * tau_hat, tau_hat))
tau_hi = float(optimize.brentq(lambda x: lnL_tau(x) - (lnL_tau(tau_hat) - 0.5), tau_hat, 20.0 * tau_hat))
lam_lo = float(optimize.brentq(lambda x: lnL_lam(x) - (lnL_lam(lam_hat) - 0.5), 1e-4 * lam_hat, lam_hat))
lam_hi = float(optimize.brentq(lambda x: lnL_lam(x) - (lnL_lam(lam_hat) - 0.5), lam_hat, 20.0 * lam_hat))

assert np.isclose(lam_lo, 1.0 / tau_hi, rtol=1e-11)
assert np.isclose(lam_hi, 1.0 / tau_lo, rtol=1e-11)

curv_lam_direct = (lam_hat * (1.0 - 1.0 / np.sqrt(N5)), lam_hat * (1.0 + 1.0 / np.sqrt(N5)))
curv_lam_from_tau = (1.0 / (tau_hat * (1.0 + 1.0 / np.sqrt(N5))), 1.0 / (tau_hat * (1.0 - 1.0 / np.sqrt(N5))))
assert not np.allclose(curv_lam_direct, curv_lam_from_tau, rtol=0.05)

print(f"Delta ln L = 1/2 in lambda     : [{lam_lo:.5f}, {lam_hi:.5f}] s^-1")
print(f"Reciprocal [1/tau_hi, 1/tau_lo]: [{1.0 / tau_hi:.5f}, {1.0 / tau_lo:.5f}] s^-1")
print(f"Curvature direct in lambda     : [{curv_lam_direct[0]:.4f}, {curv_lam_direct[1]:.4f}] s^-1")
print(f"Reciprocal of tau curvature    : [{curv_lam_from_tau[0]:.4f}, {curv_lam_from_tau[1]:.4f}] s^-1")

# %%
fig, axes = ep.figure(1, 2)

# (a) Exercise 7.1: Variance-estimator RMSE vs divisor d
ax = axes[0]
d_fine = np.linspace(2.0, 9.0, 200)
rmse_fine = np.sqrt((N_ex1**2 - 1.0) / d_fine**2 - 2.0 * (N_ex1 - 1.0) / d_fine + 1.0) * sigma2_ex1
ax.plot(d_fine, rmse_fine, "-", color=ep.COLORS["cobalt"], label="analytical RMSE")
ax.plot(divisors, rmse_sim_ex1, "o", color=ep.COLORS["crimson"], label="Monte Carlo ($4\\times 10^5$)")
ax.axvline(N_ex1 + 1, color="0.25", ls="--", lw=1.0, label="$d = N + 1 = 6$")
ax.set_xlabel("variance divisor $d$ (-)")
ax.set_ylabel(r"RMSE of $\hat{\sigma}_d^2 / \sigma^2$ (-)")
ax.set_xlim(1.6, 10.8)
ax.legend(loc="upper right", fontsize=7.9)
ep.panel_label(ax, "(a)", x=0.88, y=0.22)

# (b) Exercise 7.5: Log-likelihood in decay-rate space lambda = 1/tau
ax = axes[1]
lg = np.linspace(0.05, 1.55, 400)
ax.plot(lg, lnL_lam(lg) - lnL_lam(lam_hat), color=ep.COLORS["cobalt"], label=r"exact $\Delta\ln L(\lambda)$")
ax.plot(
    lg,
    -0.5 * N5 * ((lg - lam_hat) / lam_hat) ** 2,
    ":",
    color=ep.COLORS["crimson"],
    lw=1.4,
    label=r"curvature in $\lambda$",
)
ax.axhline(-0.5, color="0.25", ls="--", lw=1.0)
ax.axvspan(lam_lo, lam_hi, color=ep.COLORS["ice"], alpha=0.8, label=r"$[1/\tau_{\mathrm{hi}}, 1/\tau_{\mathrm{lo}}]$")
ax.set_ylim(-2.5, 0.25)
ax.set_xlabel(r"decay rate $\lambda$ (s$^{-1}$)")
ax.set_ylabel(r"$\ln L(\lambda) - \ln L_{\max}$ (-)")
ax.legend(loc="lower right", fontsize=8.1)
ep.panel_label(ax, "(b)", x=0.88)
plt.show()

# %% [markdown]
# ### How to Read the Figure
#
# * **Panel `(a)` (Exercise 7.1 variance-divisor trade-off):** Monte Carlo RMSE
#   markers lie directly on the closed-form $\chi^2_{N-1}$ curve, demonstrating
#   that trading a modest negative bias at $d = N + 1 = 6$ reduces total RMSE by
#   $18\,\%$ relative to the unbiased divisor $d = N - 1 = 4$.
# * **Panel `(b)` (Exercise 7.5 reparametrisation invariance):** The exact
#   rate-space log-likelihood $\Delta\ln L(\lambda)$ crosses $-1/2$ precisely at
#   the shaded reciprocal interval $[1/\tau_{\mathrm{hi}}, 1/\tau_{\mathrm{lo}}]$,
#   whereas the local quadratic parabola in $\lambda$ shifts symmetrically around
#   $\hat{\lambda}$ and misses the upper rate tail.
#
# ***
#
# [← Chapter 06 Solutions](06_solutions.ipynb) &nbsp;·&nbsp; [Chapter 08 Solutions →](08_solutions.ipynb)
