# %% [markdown]
# # Chapter 15 — Worked Solutions: Fitting counts: maximum likelihood
#
# [← Back to Chapter 15](../notebooks/part3_data_analysis/15_maximum_likelihood_fitting.ipynb)
#
# Complete analytical derivations and self-verifying computational solutions for
# Exercises 1 through 5 of Chapter 15.

# %%
from scipy import optimize, special, stats

rng = np.random.default_rng(115)

# %% [markdown]
# ## Exercise 1 — Closed-form estimators and large $\mu$ bias expansions
#
# **Mathematical derivation.** For $k$ bins fitted to a constant level $\mu$:
#
# 1. **Neyman's $\chi^2_{\mathrm{N}}(\mu) = \sum_{i=1}^{k} (n_i - \mu)^2 / n_i$** (assuming $n_i \ge 1$ for large $\mu$ counts):
#    $$\frac{\mathrm{d}\chi^2_{\mathrm{N}}}{\mathrm{d}\mu} = -2\sum_{i=1}^{k}\left(1 - \frac{\mu}{n_i}\right) = 0 \quad \Longrightarrow \quad \hat{\mu}_{\mathrm{N}} = \left(\frac{1}{k}\sum_{i=1}^{k}\frac{1}{n_i}\right)^{-1} . $$
#    Writing $n_i = \mu(1 + \delta_i)$ with $\mathrm{E}[\delta_i] = 0$ and $\mathrm{E}[\delta_i^2] = 1/\mu$,
#    $\frac{1}{k}\sum_i n_i^{-1} = \mu^{-1}[1 - \bar{\delta} + \overline{\delta^2} + O(\mu^{-3/2})]$.
#    Inverting and taking expectations gives
#    $\mathrm{E}[\hat{\mu}_{\mathrm{N}}] = \mu\bigl[1 - \mathrm{E}[\overline{\delta^2}] + \mathrm{E}[\bar{\delta}^2]\bigr] + O(\mu^{-1}) = \mu - 1 + \frac{1}{k} + O(\mu^{-1})$,
#    which approaches $\mu - 1$ for $k \gg 1$ (and equals $\mu - (1 - 1/k) = \mu - 0.95$ for $k = 20$ bins).
# 2. **Pearson's $\chi^2_{\mathrm{P}}(\mu) = \sum_{i=1}^{k} (n_i - \mu)^2 / \mu = \mu^{-1}\sum_i n_i^2 - 2\sum_i n_i + k\mu$**:
#    $$\frac{\mathrm{d}\chi^2_{\mathrm{P}}}{\mathrm{d}\mu} = -\frac{1}{\mu^2}\sum_{i=1}^{k} n_i^2 + k = 0 \quad \Longrightarrow \quad \hat{\mu}_{\mathrm{P}} = \sqrt{\frac{1}{k}\sum_{i=1}^{k} n_i^2} . $$
#    Writing $S_2 = k^{-1}\sum_i n_i^2$ with $\mathrm{E}[S_2] = \mu^2 + \mu$ and $\operatorname{Var}(S_2) = (4\mu^3 + O(\mu^2))/k$,
#    expanding $\sqrt{S_2}$ around $\mu^2 + \mu$ gives
#    $\mathrm{E}[\hat{\mu}_{\mathrm{P}}] = \sqrt{\mu^2 + \mu} - \frac{\operatorname{Var}(S_2)}{8(\mu^2+\mu)^{3/2}} + O(\mu^{-1}) = \mu + \frac{1}{2}\left(1 - \frac{1}{k}\right) + O(\mu^{-1})$,
#    which approaches $\mu + 1/2$ for $k \gg 1$ (and $+0.475$ for $k = 20$ bins).

# %%
k_bins = 50
mu_sweep = np.array([10, 25, 50, 100, 250, 500])
b_ney, b_pea = [], []
for mu_val in mu_sweep:
    n_draw = rng.poisson(mu_val, (40_000, k_bins))
    hat_n = k_bins / np.sum(1.0 / np.maximum(n_draw, 1), axis=1)
    hat_p = np.sqrt(np.mean(n_draw**2, axis=1))
    b_ney.append(float(hat_n.mean() - mu_val))
    b_pea.append(float(hat_p.mean() - mu_val))

asymp_ney = -(1.0 - 1.0 / k_bins)
asymp_pea = 0.5 * (1.0 - 1.0 / k_bins)
print(f"k = {k_bins} exact finite-k asymptotes: Neyman {asymp_ney:+.3f}, Pearson {asymp_pea:+.3f}")
for m_v, bn, bp in zip(mu_sweep, b_ney, b_pea):
    print(f"  mu = {m_v:3d}: Neyman bias = {bn:+.3f}, Pearson bias = {bp:+.3f}")

assert abs(b_ney[-1] - asymp_ney) < 0.04
assert abs(b_pea[-1] - asymp_pea) < 0.04

# %% [markdown]
# ## Exercise 2 — Equivalence of $\chi^2_\lambda(\mathbf{p})$ and $-2\ln L(\mathbf{p})$
#
# **Mathematical derivation.** Taking $-2\ln L(\mathbf{p})$ of the Poisson
# likelihood $L(\mathbf{p}) = \prod_{i=1}^{k} \mu_i(\mathbf{p})^{n_i} e^{-\mu_i(\mathbf{p})} / \Gamma(n_i + 1)$ gives
#
# $$ -2\ln L(\mathbf{p}) = 2\sum_{i=1}^{k}\bigl[\mu_i(\mathbf{p}) - n_i\ln\mu_i(\mathbf{p}) + \ln\Gamma(n_i + 1)\bigr] . $$
#
# Subtracting $-2\ln L_{\mathrm{sat}} = 2\sum_{i=1}^{k}\bigl[n_i - n_i\ln n_i + \ln\Gamma(n_i + 1)\bigr]$
# cancels $2\sum_i \ln\Gamma(n_i + 1)$ identically and yields
#
# $$ \chi^2_\lambda(\mathbf{p}) = -2\ln L(\mathbf{p}) - \underbrace{2\sum_{i=1}^{k}\bigl[n_i - n_i\ln n_i + \ln\Gamma(n_i + 1)\bigr]}_{C(\mathbf{n}),\text{ independent of }\mathbf{p}} = 2\sum_{i=1}^{k}\left[\mu_i(\mathbf{p}) - n_i + n_i\ln\frac{n_i}{\mu_i(\mathbf{p})}\right] . $$

# %%
edges = np.arange(0, 41, dtype=float)


def mu_model(p):
    B, S, x0, w = p
    return B + S * np.diff(stats.norm.cdf(edges, x0, max(float(w), 1e-6)))


p_true = np.array([3.0, 120.0, 20.3, 2.0])
n_sample = rng.poisson(mu_model(p_true))


def minus_2lnL(p):
    m = mu_model(p)
    return float(2.0 * np.sum(m - n_sample * np.log(m) + special.gammaln(n_sample + 1.0)))


def chi2_lambda(p):
    m = mu_model(p)
    n_pos = np.where(n_sample > 0, n_sample, 1.0)
    return float(2.0 * np.sum(m - n_sample + np.where(n_sample > 0, n_sample * np.log(n_pos / m), 0.0)))


const_data = float(
    2.0
    * np.sum(
        n_sample
        - np.where(n_sample > 0, n_sample * np.log(np.where(n_sample > 0, n_sample, 1.0)), 0.0)
        + special.gammaln(n_sample + 1.0)
    )
)

p_a = np.array([3.2, 115.0, 20.1, 2.1])
p_b = np.array([2.7, 128.0, 20.5, 1.85])
diff_a = minus_2lnL(p_a) - chi2_lambda(p_a)
diff_b = minus_2lnL(p_b) - chi2_lambda(p_b)
grad_2lnL = ep.jacobian(lambda *q: minus_2lnL(q), p_a)[0]
grad_chi2 = ep.jacobian(lambda *q: chi2_lambda(q), p_a)[0]

print(f"Constant offset -2 ln L - chi2_lambda at p_a: {diff_a:.10f}, at p_b: {diff_b:.10f} (exact C(n) = {const_data:.10f})")
print(f"Max gradient difference: {np.max(np.abs(grad_2lnL - grad_chi2)):.2e}")
assert np.isclose(diff_a, const_data, rtol=1e-13) and np.isclose(diff_b, const_data, rtol=1e-13)
assert np.allclose(grad_2lnL, grad_chi2, rtol=1e-9, atol=1e-9)

# %% [markdown]
# ## Exercise 3 — Peak-plus-background bias at $B = 30$ counts per bin
#
# Increasing the baseline tenfold from $B = 3$ to $B = 30$ counts/bin shrinks
# the *relative* bias $(\hat{B} - B)/B$ tenfold (from $-30\,\%$ to $\approx -3.2\,\%$
# for Neyman and $+15\,\%$ to $\approx +1.6\,\%$ for Pearson), while the
# *absolute* bias stays locked near $-1$ and $+0.5$ count/bin—still exceeding
# one full statistical standard uncertainty $\sigma_B \approx \sqrt{30/35} \approx 0.9$ count/bin.

# %%
p_highB = np.array([30.0, 120.0, 20.3, 2.0])


def fit_resid(kind, n_obs):
    if kind == "Neyman":
        return lambda p: (n_obs - mu_model(p)) / np.sqrt(np.maximum(n_obs, 1.0))
    if kind == "Pearson":
        return lambda p: (n_obs - mu_model(p)) / np.sqrt(np.maximum(mu_model(p), 1e-9))

    def dev(p):
        m = np.maximum(mu_model(p), 1e-12)
        n_pos = np.where(n_obs > 0, n_obs, 1.0)
        d = 2.0 * (m - n_obs + np.where(n_obs > 0, n_obs * np.log(n_pos / m), 0.0))
        return np.sign(n_obs - m) * np.sqrt(np.maximum(d, 0.0))

    return dev


est_30 = {k: [] for k in ("Neyman", "Pearson", "likelihood")}
for _ in range(800):
    n_h = rng.poisson(mu_model(p_highB))
    for k in est_30:
        est_30[k].append(optimize.least_squares(fit_resid(k, n_h), p_highB, method="lm").x)

sd_B_ml = float(np.array(est_30["likelihood"])[:, 0].std(ddof=1))
for k, vals in est_30.items():
    arr = np.array(vals)
    abs_b = float(arr[:, 0].mean() - p_highB[0])
    rel_b = abs_b / p_highB[0]
    print(f"B = 30, {k:10s}: abs bias = {abs_b:+.2f} counts/bin ({rel_b:+.2%}), bias / sigma_B = {abs_b / sd_B_ml:+.2f}")

abs_bias_ney30 = float(np.array(est_30["Neyman"])[:, 0].mean() - 30.0)
abs_bias_ml30 = float(np.array(est_30["likelihood"])[:, 0].mean() - 30.0)
assert -1.25 < abs_bias_ney30 < -0.75
assert abs(abs_bias_ney30) > 0.75 * sd_B_ml
assert abs(abs_bias_ml30) < 0.12

# %% [markdown]
# ## Exercise 4 — Parametric bootstrap goodness-of-fit calibration
#
# For a sparse spectrum (with $B = 2.0$ counts/bin, $S = 90$ events), we fit
# `n_obs` by Poisson maximum likelihood to obtain $\hat{\mathbf{p}}$ and
# observed deviance $\chi^2_{\lambda,\mathrm{obs}}$, then generate $B_{\mathrm{boot}} = 600$
# synthetic spectra from $\mu_i(\hat{\mathbf{p}})$, refit each, and compute the
# bootstrap p-value $p_{\mathrm{boot}} = \mathrm{mean}(\chi^2_{\lambda,\mathrm{boot}} \ge \chi^2_{\lambda,\mathrm{obs}})$.

# %%
p_sparse = np.array([2.0, 90.0, 20.3, 2.0])
n_sparse = np.random.default_rng(42).poisson(mu_model(p_sparse))
r_obs = fit_resid("likelihood", n_sparse)
p_hat_sp = optimize.least_squares(r_obs, p_sparse, method="lm").x
dev_obs = float(np.sum(r_obs(p_hat_sp) ** 2))

mu_hat_sp = np.maximum(mu_model(p_hat_sp), 1e-12)
boot_devs = np.empty(600)
rng_boot = np.random.default_rng(404)
for b_idx in range(boot_devs.size):
    n_b = rng_boot.poisson(mu_hat_sp)
    rb = fit_resid("likelihood", n_b)
    pb = optimize.least_squares(rb, p_hat_sp, method="lm").x
    boot_devs[b_idx] = float(np.sum(rb(pb) ** 2))

dof_sp = edges.size - 1 - 4
p_nominal = float(stats.chi2.sf(dev_obs, dof_sp))
p_boot = float(np.mean(boot_devs >= dev_obs))
print(f"Observed chi2_lambda = {dev_obs:.2f} (dof = {dof_sp}); bootstrap null mean = {boot_devs.mean():.2f}")
print(f"Nominal chi2_36 p-value = {p_nominal:.3f};  parametric-bootstrap p-value = {p_boot:.3f}")

assert boot_devs.mean() > dof_sp + 2.0, "Sparse Poisson deviance null expectation exceeds k - m"
assert p_boot > p_nominal, "Bootstrap calibration corrects the overly small tabular p-value upward"

# %% [markdown]
# ## Exercise 5 — Convergence of binned Poisson ML toward unbinned ML
#
# Using an accepted sample of $N_{\mathrm{ev}} = 300$ decays with $\tau_{\mathrm{true}} = 2.0\text{ s}$
# on $[t_{\min}, t_{\max}] = [0.5, 4.0]\text{ s}$, we compare unbinned ML against
# binned Poisson likelihood across $K \in \{5, 10, 30, 100, 300\}$ equal bins,
# where bin $i$ spanning $[e_i, e_{i+1}]$ has expected count
#
# $$ \mu_i(\tau) = N_{\mathrm{ev}}\,\frac{e^{-e_i / \tau} - e^{-e_{i+1} / \tau}}{e^{-t_{\min}/\tau} - e^{-t_{\max}/\tau}} . $$

# %%
tau_true, t_min, t_max, n_ev = 2.0, 0.5, 4.0, 300
rng_lt = np.random.default_rng(515)
t_acc = np.empty(0)
while t_acc.size < n_ev:
    raw = rng_lt.exponential(tau_true, 4 * n_ev)
    t_acc = np.concatenate([t_acc, raw[(raw > t_min) & (raw < t_max)]])
t_acc = t_acc[:n_ev]


def nll_unbinned(tau):
    return float(t_acc.size * np.log(tau * (np.exp(-t_min / tau) - np.exp(-t_max / tau))) + t_acc.sum() / tau)


tau_unb = float(optimize.minimize_scalar(nll_unbinned, bounds=(0.2, 50.0), method="bounded").x)
nll_u0 = nll_unbinned(tau_unb)
lo_unb = float(optimize.brentq(lambda z: nll_unbinned(z) - nll_u0 - 0.5, 0.2, tau_unb))
hi_unb = float(optimize.brentq(lambda z: nll_unbinned(z) - nll_u0 - 0.5, tau_unb, 100.0))

bin_counts_list = [5, 10, 30, 100, 300]
binned_res = []
for K in bin_counts_list:
    b_edges = np.linspace(t_min, t_max, K + 1)
    n_k, _ = np.histogram(t_acc, bins=b_edges)

    def dev_binned(tau, b_edges=b_edges, n_k=n_k):
        norm = np.exp(-t_min / tau) - np.exp(-t_max / tau)
        mu_k = np.maximum(n_ev * (np.exp(-b_edges[:-1] / tau) - np.exp(-b_edges[1:] / tau)) / norm, 1e-15)
        n_pos = np.where(n_k > 0, n_k, 1.0)
        return float(2.0 * np.sum(mu_k - n_k + np.where(n_k > 0, n_k * np.log(n_pos / mu_k), 0.0)))

    t_hat = float(optimize.minimize_scalar(dev_binned, bounds=(0.2, 50.0), method="bounded").x)
    d0 = dev_binned(t_hat)
    t_lo = float(optimize.brentq(lambda z, fn=dev_binned, d0=d0: fn(z) - d0 - 1.0, 0.2, t_hat))
    t_hi = float(optimize.brentq(lambda z, fn=dev_binned, d0=d0: fn(z) - d0 - 1.0, t_hat, 100.0))
    binned_res.append((K, t_hat, t_lo, t_hi))
    print(f"K = {K:3d} bins: tau_hat = {t_hat:.4f} s,  interval [{t_lo:.4f}, {t_hi:.4f}] s")

print(f"Unbinned ML : tau_hat = {tau_unb:.4f} s,  interval [{lo_unb:.4f}, {hi_unb:.4f}] s")
assert abs(binned_res[-1][1] - tau_unb) < 0.003
assert abs(binned_res[2][1] - tau_unb) < 0.03

# %%
c_blue = ep.COLORS["cobalt"]
c_red = ep.COLORS["crimson"]

fig, axes = ep.figure(1, 2)

ax = axes[0]
g_chi = np.linspace(15.0, 75.0, 300)
ax.hist(boot_devs, bins=30, density=True, color=c_blue, alpha=0.58, label="parametric bootstrap null")
ax.plot(g_chi, stats.chi2.pdf(g_chi, dof_sp), "--", color="#222222", lw=1.4, label=rf"tabular $\chi^2_{{{dof_sp}}}$")
ax.axvline(dev_obs, color=c_red, lw=1.5, label=rf"observed $\chi^2_\lambda = {dev_obs:.1f}$")
ax.set_xlabel(r"minimum deviance $\chi^2_\lambda(\hat{\mathbf{p}})$ (-)")
ax.set_ylabel("probability density (-)")
ax.set_xlim(14.0, 96.0)
ax.set_ylim(0.0, 0.068)
ax.legend(loc="upper right", fontsize=8.0)
ep.panel_label(ax, "(a)", x=0.05, y=0.94)

ax = axes[1]
Ks = np.array([r[0] for r in binned_res])
t_hats = np.array([r[1] for r in binned_res])
t_los = np.array([r[2] for r in binned_res])
t_his = np.array([r[3] for r in binned_res])
ax.errorbar(
    Ks,
    t_hats,
    yerr=[t_hats - t_los, t_his - t_hats],
    fmt="o-",
    color=c_blue,
    lw=1.4,
    label=r"binned ML ($\Delta\chi^2_\lambda \leq 1$)",
)
ax.axhline(tau_unb, color=c_red, lw=1.3, label="unbinned ML estimate")
ax.axhspan(
    lo_unb,
    hi_unb,
    color=ep.COLORS["peach"],
    alpha=0.6,
    zorder=0,
    label=r"unbinned $\Delta\ln L \leq 1/2$",
)
ax.set_xscale("log")
ax.set_ylim(1.54, 2.20)
ax.set_xlabel("number of histogram bins $K$ (-)")
ax.set_ylabel(r"fitted lifetime $\hat{\tau}$ (s)")
ax.legend(loc="upper right", fontsize=7.9)
ep.panel_label(ax, "(b)", x=0.05, y=0.14)
plt.show()

# %% [markdown]
# ### How to Read the Figure
#
# - **Panel (a) — Exercise 4 (Parametric bootstrap calibration):** Simulated null histogram of $\chi^2_\lambda(\hat{\mathbf{p}})$ for a sparse $B = 2$ count/bin spectrum shifts noticeably right of the asymptotic $\chi^2_{36}$ density (dashed black), preventing false rejection of the observed fit (vertical crimson line).
# - **Panel (b) — Exercise 5 (Binned-to-unbinned convergence):** Binned Poisson maximum-likelihood estimates and asymmetric $\Delta\chi^2_\lambda \le 1$ intervals rapidly converge onto the unbinned ML estimate and $\Delta\ln L \le 1/2$ band once $K \ge 30$ bins.
#
# * * *
#
# [← Chapter 14 Solutions](14_solutions.ipynb) &nbsp;·&nbsp; [Chapter 16 Solutions →](16_solutions.ipynb)
