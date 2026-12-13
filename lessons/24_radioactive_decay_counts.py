# %% [markdown]
# # 24. Nuclear physics: a half-life from decay counts
#
# **Track:** advanced example &nbsp;·&nbsp; **Uses:** Chapters 6, 7, 14 and 15
#
# **Reading:** Taylor, ch. 8.6 and 11.4 · Bevington & Robinson, ch. 8 (Example 8.1) · Fornasini, ch. 6.4 · Knoll, *Radiation Detection and Measurement*, ch. 3
#
# Measuring a radioactive half-life is a classic counting experiment: activate
# a sample, record its decays in successive time bins alongside an auxiliary
# background count, and fit an exponential decay law. Introductory manuals often
# subtract the background rate, take logarithms of the net counts, and fit a
# straight line against time (Taylor, Section 8.6). This chapter compares that
# log-linear route against a nonlinear Neyman $\chi^2$ fit and the exact joint
# Poisson maximum-likelihood estimator on simulated counting data with a known
# half-life, demonstrating that two of the three standard procedures incur
# $1\sigma$ to $2\sigma$ systematic bias and severe under-coverage in the
# low-count tail.
#
# ## Learning Objectives
#
# * **Conceptual:** Explain why observed-count weighting in log-linear WLS and
#   Neyman $\chi^2$ introduces systematic upward or downward half-life bias in
#   low-count regimes, and why joint Poisson likelihood naturally propagates
#   background-run uncertainty.
# * **Algorithmic:** Formulate the bin-integrated joint Poisson negative
#   log-likelihood, assemble the exact analytical Poisson Fisher information
#   matrix $\mathbf{F} = \mathbf{J}^{\mathsf{T}}\operatorname{diag}(\boldsymbol{\mu}^{-1})\mathbf{J}$,
#   and trace the profile log-likelihood $-\Delta\ln L(T_{1/2})$.
# * **Verification:** Benchmark bias, empirical scatter, stated uncertainty, and
#   $68.3\,\%$ interval coverage across $1000$ Monte Carlo counting experiments
#   for five competing estimation methods.
# %%
from scipy import optimize

rng = np.random.default_rng(124)

# %% [markdown]
# ## Physical Principles and the Measurement Model
#
# A radioactive source with initial net detected decay rate $A_0$ and decay
# constant $\lambda = \ln 2 / T_{1/2}$ is counted in $M = 120$ contiguous time
# intervals $[t_{i-1}, t_i)$ of width $\Delta t_i = t_i - t_{i-1} = 1\ \mathrm{min}$
# in the presence of a stationary ambient background rate $b$. At count rates of
# a few events per second, detector dead time is negligible (Section 6.4), and
# each bin count $n_i$ is an independent Poisson random variable whose expected
# mean integrates the instantaneous rate $A_0 e^{-\lambda t} + b$ across the bin:
#
# $$ \mu_i(A_0, \lambda, b) = \int_{t_{i-1}}^{t_i} \bigl(A_0 e^{-\lambda t} + b\bigr)\,\mathrm{d}t = \frac{A_0}{\lambda}\bigl(e^{-\lambda t_{i-1}} - e^{-\lambda t_i}\bigr) + b\,\Delta t_i . $$
#
# Prior to inserting the source, an empty-counter background run of duration
# $t_{\mathrm{bg}} = 100\ \mathrm{min}$ records an independent count
# $n_{\mathrm{bg}} \sim \mathrm{Poisson}(\mu_{\mathrm{bg}})$ with
# $\mu_{\mathrm{bg}} = b\,t_{\mathrm{bg}}$. The joint probability of observing
# $(\mathbf{n}, n_{\mathrm{bg}})$ is
#
# $$ L(A_0, \lambda, b) = \frac{\mu_{\mathrm{bg}}^{n_{\mathrm{bg}}} e^{-\mu_{\mathrm{bg}}}}{\Gamma(n_{\mathrm{bg}} + 1)} \prod_{i=1}^{M} \frac{\mu_i^{n_i} e^{-\mu_i}}{\Gamma(n_i + 1)} . $$
#
# ### Notation and Units
#
# | Symbol | Meaning | Units |
# |---|---|---|
# | $T_{1/2}$ | Radioactive half-life $\ln 2 / \lambda$ | $\mathrm{min}$ |
# | $\lambda$ | Exponential decay constant | $\mathrm{min^{-1}}$ |
# | $A_0$ | Initial net detected decay rate at $t = 0$ | $\mathrm{min^{-1}}$ |
# | $b$ | Constant ambient background counting rate | $\mathrm{min^{-1}}$ |
# | $t_{i-1}, t_i, t_{\mathrm{mid},i}$ | Start, end, and midpoint of counting interval $i$ | $\mathrm{min}$ |
# | $n_i, \mu_i$ | Observed integer count and expected Poisson mean in interval $i$ | counts |
# | $t_{\mathrm{bg}}, n_{\mathrm{bg}}$ | Background-run duration and total background count | $\mathrm{min}$, counts |
# | $-\Delta\ln L$ | Profile negative log-likelihood shift relative to the MLE | dimensionless |
#
# ## The simulated experiment
#
# The next cell represents the counting apparatus [$T_{1/2,\mathrm{true}} = 25.0\ \mathrm{min}$,
# $A_{0,\mathrm{true}} = 150\ \mathrm{min^{-1}}$, $b_{\mathrm{true}} = 12\ \mathrm{min^{-1}}$].
# %%
# ---- hidden truth of the simulated experiment --------------------------------
T_half_true = 25.0                   # min
A0_true = 150.0                      # initial net rate (counts/min)
b_true = 12.0                        # background rate (counts/min)
t_bg = 100.0                         # min of background counting
edges = np.arange(0, 121.0)          # 1-min counting intervals
t_mid = edges[:-1] + 0.5


def expected(A, lam, b):
    """Expected counts in each interval: decay integrated over the interval, plus background."""
    return A / lam * (np.exp(-lam * edges[:-1]) - np.exp(-lam * edges[1:])) + b * np.diff(edges)


lam_true = np.log(2) / T_half_true


def experiment(gen):
    return gen.poisson(expected(A0_true, lam_true, b_true)), int(gen.poisson(b_true * t_bg))


n, n_bg = experiment(rng)
print(f"counts in the first five intervals: {n[:5]}; in the last five: {n[-5:]}")
print(f"background run: {n_bg} counts in {t_bg:.0f} min, rate {n_bg / t_bg:.2f} +/- {np.sqrt(n_bg) / t_bg:.2f} per min")

# %% [markdown]
# After three half-lives $(t > 75\ \mathrm{min})$ background events outnumber
# source decays, and in the second hour net background-subtracted counts
# frequently fluctuate negative.
#
# ## Step 1. The textbook method: a straight line through the logarithms
#
# Subtracting $\hat{b} = n_{\mathrm{bg}} / t_{\mathrm{bg}}$, the net counts
# satisfy $n_i - \hat{b} \approx A_0 e^{-\lambda t_{\mathrm{mid},i}}$, so
# $\ln(n_i - \hat{b})$ is fitted linearly with weights from
# $u[\ln(n_i - \hat{b})] \approx \sqrt{n_i} / (n_i - \hat{b})$, discarding any
# bin with $n_i \le \hat{b}$.
# %%
def fit_loglinear(n_arr, n_bg_val, t_cut=None):
    b_hat = n_bg_val / t_bg
    net = n_arr - b_hat
    use = net > 0
    if t_cut is not None:
        use &= t_mid < t_cut
    fit = ep.linear_fit(t_mid[use], np.log(net[use]), np.sqrt(n_arr[use]) / net[use])
    lam, u_lam = -fit.slope, fit.u_slope
    return float(np.log(2) / lam), float(np.log(2) / lam**2 * u_lam), use


T_ll, u_ll, used = fit_loglinear(n, n_bg)
print(f"log-linear fit: T1/2 = {T_ll:.2f} +/- {u_ll:.2f} min, using {used.sum()} of {n.size} intervals")

# %% [markdown]
# ## Step 2. A nonlinear Neyman $\chi^2$ least-squares fit
#
# Fitting $\mu_i(A_0, \lambda, \hat{b})$ directly to $n_i$ with observed-count
# variance weights $\sigma_i = \sqrt{\max(n_i, 1)}$ (Neyman's $\chi^2$,
# Section 15.1) retains all $120$ intervals without taking logarithms of
# negative differences.
# %%
def fit_neyman(n_arr, n_bg_val):
    b_hat = n_bg_val / t_bg
    f = ep.nonlinear_fit(
        lambda _t, A, lam: expected(A, lam, b_hat),
        t_mid, n_arr, np.sqrt(np.maximum(n_arr, 1)), [100.0, 0.02],
    )
    lam, u_lam = float(f.params[1]), float(f.errors[1])
    return float(np.log(2) / lam), float(np.log(2) / lam**2 * u_lam)


T_ny, u_ny = fit_neyman(n, n_bg)
print(f"Neyman chi^2 fit: T1/2 = {T_ny:.2f} +/- {u_ny:.2f} min")

# %% [markdown]
# ## Inside the Algorithm
#
# Dropping the parameter-independent $\ln\Gamma(n_i + 1)$ constants from
# $-\ln L(A_0, \lambda, b)$ yields the joint Poisson negative log-likelihood
# objective for $\boldsymbol{\theta} = (A_0, \lambda, b)^{\mathsf{T}}$:
#
# $$ \ell(\boldsymbol{\theta}) = \sum_{i=1}^{M}\bigl[\mu_i(\boldsymbol{\theta}) - n_i \ln \mu_i(\boldsymbol{\theta})\bigr] + b\,t_{\mathrm{bg}} - n_{\mathrm{bg}}\ln(b\,t_{\mathrm{bg}}) . $$
#
# Because $\mathbb{E}[n_i] = \mu_i$ and $\mathrm{Var}(n_i) = \mu_i$ for a
# Poisson variable, the expected Hessian (Fisher information matrix) of
# $\ell(\boldsymbol{\theta})$ across all $M + 1$ independent observations
# $\tilde{\boldsymbol{\mu}} = (\mu_1, \dots, \mu_M, b t_{\mathrm{bg}})^{\mathsf{T}}$
# reduces to a weighted Gauss–Newton product using the *model-predicted* means
# rather than noisy observed counts:
#
# $$ \mathbf{F}(\boldsymbol{\theta}) = \mathbb{E}\!\left[\frac{\partial^2 \ell}{\partial \boldsymbol{\theta}\,\partial \boldsymbol{\theta}^{\mathsf{T}}}\right] = \mathbf{J}(\boldsymbol{\theta})^{\mathsf{T}}\,\operatorname{diag}\!\left(\frac{1}{\tilde{\boldsymbol{\mu}}(\boldsymbol{\theta})}\right)\mathbf{J}(\boldsymbol{\theta}) , \qquad \mathbf{C}_{\boldsymbol{\theta}} = \mathbf{F}(\hat{\boldsymbol{\theta}})^{-1} , $$
#
# where $J_{ik} = \partial \tilde{\mu}_i / \partial \theta_k$ has closed-form
# partial derivatives:
#
# $$ \frac{\partial \mu_i}{\partial A_0} = \frac{e^{-\lambda t_{i-1}} - e^{-\lambda t_i}}{\lambda} , \qquad \frac{\partial \mu_i}{\partial \lambda} = \frac{A_0}{\lambda}\left(t_i e^{-\lambda t_i} - t_{i-1} e^{-\lambda t_{i-1}}\right) - \frac{\mu_i - b\Delta t_i}{\lambda} , \qquad \frac{\partial \mu_i}{\partial b} = \Delta t_i . $$
#
# > **Numerical Watch-Outs:**
# > - **Why observed-count weights bias $\chi^2$ fits (Baker & Cousins 1984):**
# >   In Neyman $\chi^2$, $\sigma_i^2 = n_i$ gives downward Poisson fluctuations
# >   smaller variance (higher weight) than upward fluctuations, pulling the
# >   fitted curve low and shortening $T_{1/2}$. Conversely, in log-linear WLS,
# >   $w_i = (n_i - \hat{b})^2 / n_i$ gives *upward* tail fluctuations much
# >   larger weight, flattening the tail and lengthening $T_{1/2}$. Poisson ML
# >   weights by $1/\mu_i(\boldsymbol{\theta})$, removing data-dependent weight
# >   bias completely.
# > - **Positivity guard during optimization:** Evaluating $\ln \mu_i$ requires
# >   $A_0, \lambda, b > 0$; return $+\infty$ outside the positive orthant (or
# >   optimise in log-parameters) and integrate $\mu_i$ exactly across
# >   $[t_{i-1}, t_i)$ rather than approximating by $R(t_{\mathrm{mid},i})\Delta t$.
# %%
def nll(q, n_arr, n_bg_val):
    A, lam, b = q
    if A <= 0 or lam <= 0 or b <= 0:
        return np.inf
    mu = expected(A, lam, b)
    return float(np.sum(mu - n_arr * np.log(mu)) + b * t_bg - n_bg_val * np.log(b * t_bg))


def fisher_cov_exact(q):
    """Exact analytical Poisson Fisher covariance matrix F(q)^(-1)."""
    A, lam, b = q
    e0 = np.exp(-lam * edges[:-1])
    e1 = np.exp(-lam * edges[1:])
    dt_bins = np.diff(edges)
    mu_decay = A / lam * (e0 - e1)
    mu_all = np.r_[mu_decay + b * dt_bins, b * t_bg]

    J = np.zeros((mu_all.size, 3), dtype=float)
    J[:-1, 0] = (e0 - e1) / lam
    J[:-1, 1] = (A / lam) * (edges[1:] * e1 - edges[:-1] * e0) - mu_decay / lam
    J[:-1, 2] = dt_bins
    J[-1, 2] = t_bg
    return np.linalg.inv(J.T @ (J / mu_all[:, None]))


def fisher_cov_fd(q):
    """Central-difference Fisher covariance for verification."""
    mu = np.r_[expected(*q), q[2] * t_bg]
    J = np.empty((mu.size, 3))
    for k in range(3):
        h = 1e-6 * q[k]
        dq = np.zeros(3)
        dq[k] = h
        J[:-1, k] = (expected(*(q + dq)) - expected(*(q - dq))) / (2 * h)
        J[-1, k] = t_bg if k == 2 else 0.0
    return np.linalg.inv(J.T @ (J / mu[:, None]))


# %% [markdown]
# ## Step 3. The joint Poisson maximum-likelihood fit and profile likelihood
# %%
def fit_poisson(n_arr, n_bg_val):
    q0 = [100.0, 0.02, max(n_bg_val / t_bg, 0.1)]
    sol = optimize.minimize(
        nll, q0, args=(n_arr, n_bg_val), method="Nelder-Mead",
        options=dict(xatol=1e-10, fatol=1e-10, maxiter=5000),
    )
    q = sol.x
    cov_f = fisher_cov_exact(q)
    lam, u_lam = float(q[1]), float(np.sqrt(cov_f[1, 1]))
    return float(np.log(2) / lam), float(np.log(2) / lam**2 * u_lam), q, float(sol.fun)


T_ml, u_ml, q_ml, nll_min = fit_poisson(n, n_bg)
assert np.allclose(fisher_cov_exact(q_ml), fisher_cov_fd(q_ml), rtol=1e-8)

print(f"Poisson likelihood: T1/2 = {T_ml:.2f} +/- {u_ml:.2f} min;  background {q_ml[2]:.2f} per min")


def profile_T(T_val, n_arr, n_bg_val, q_start):
    lam = np.log(2) / T_val
    sol_p = optimize.minimize(
        lambda ab: nll([ab[0], lam, ab[1]], n_arr, n_bg_val),
        [q_start[0], q_start[2]],
        method="Nelder-Mead",
        options=dict(xatol=1e-10, fatol=1e-10),
    )
    return float(sol_p.fun - nll_min)


T_grid = T_ml + u_ml * np.linspace(-2.8, 2.8, 45)
prof = np.array([profile_T(Tv, n, n_bg, q_ml) for Tv in T_grid])
lo = float(optimize.brentq(lambda Tv: profile_T(Tv, n, n_bg, q_ml) - 0.5, T_ml - 3 * u_ml, T_ml))
hi = float(optimize.brentq(lambda Tv: profile_T(Tv, n, n_bg, q_ml) - 0.5, T_ml, T_ml + 3 * u_ml))
print(f"profile likelihood interval: {T_ml:.2f} -{T_ml - lo:.2f} +{hi - T_ml:.2f} min")

assert np.isclose(0.5 * (hi - lo), u_ml, rtol=0.05)

# %% [markdown]
# ## Step 4. Benchmarking bias and coverage across $1000$ experiments
#
# To determine objectively which estimator is trustworthy, we run $1000$
# independent realizations of the full counting experiment (including fresh
# background runs) and compare five estimators.
# %%
def fit_no_background(n_arr):
    def obj(q):
        if min(q) <= 0:
            return np.inf
        mu0 = expected(q[0], q[1], 0.0)
        return float(np.sum(mu0 - n_arr * np.log(mu0)))

    return float(np.log(2) / optimize.minimize(obj, [100.0, 0.02], method="Nelder-Mead").x[1])


methods = ["log-linear", "log-linear, first 50 min", "Neyman chi2", "Poisson likelihood"]
sims = {m: [] for m in methods}
T_nobg = []
for _ in range(1000):
    nn, nb = experiment(rng)
    sims["log-linear"].append(fit_loglinear(nn, nb)[:2])
    sims["log-linear, first 50 min"].append(fit_loglinear(nn, nb, t_cut=50)[:2])
    sims["Neyman chi2"].append(fit_neyman(nn, nb))
    sims["Poisson likelihood"].append(fit_poisson(nn, nb)[:2])
    T_nobg.append(fit_no_background(nn))
sims = {m: np.array(v) for m, v in sims.items()}

print(f"true half-life {T_half_true} min; 1000 simulated experiments")
print("method                       mean T1/2   bias/scatter   scatter   mean stated u   coverage of +/-u")
cov_table = {}
for m in methods:
    Tm_arr, um_arr = sims[m][:, 0], sims[m][:, 1]
    cov_m = float(np.mean(np.abs(Tm_arr - T_half_true) < um_arr))
    cov_table[m] = cov_m
    print(f"{m:26s}   {Tm_arr.mean():7.2f}       {(Tm_arr.mean() - T_half_true) / Tm_arr.std():+5.2f}       "
          f"{Tm_arr.std():5.2f}       {um_arr.mean():5.2f}          {cov_m:.2f}")
print(f"likelihood ignoring the background: mean T1/2 = {float(np.mean(T_nobg)):.1f} min")

assert abs(sims["Poisson likelihood"][:, 0].mean() - T_half_true) < 0.08
assert 0.64 < cov_table["Poisson likelihood"] < 0.73
assert cov_table["log-linear"] < 0.25
assert sims["Neyman chi2"][:, 0].mean() < T_half_true - 0.4
assert sims["Poisson likelihood"][:, 0].std() < sims["log-linear, first 50 min"][:, 0].std()

# %% [markdown]
# The 1000-trial Monte Carlo test separates the four estimators cleanly:
#
# * **Full-range log-linear WLS** is biased *high* by $\sim 2\sigma$, with
#   $\pm 1 u$ coverage collapsing near $10\,\%$, because observed-count weights
#   $(n_i - \hat{b})^2 / n_i$ selectively amplify upward fluctuations in the
#   tail.
# * **Truncated log-linear $(t < 50\ \mathrm{min})$** avoids low-count bias but
#   discards the second half of the decay curve, nearly doubling the scatter.
# * **Neyman's $\chi^2$** is biased *low* by $\sim 1\sigma$ because $1/n_i$
#   weights favour downward count fluctuations.
# * **Joint Poisson maximum likelihood** is unbiased, achieves the smallest
#   variance (Cramér–Rao bound), and matches the nominal $68.3\,\%$ coverage.
# %%
fig, axes = ep.figure(2, 2)

ax = axes[0, 0]
ax.semilogy(t_mid, np.maximum(n, 0.5), "o", ms=3.2, color="0.20", label="counts per minute")
tf = np.linspace(0, 120, 400)
ax.semilogy(tf, q_ml[0] * np.exp(-q_ml[1] * tf) + q_ml[2], color=ep.COLORS["cobalt"],
            label="Poisson likelihood fit")
ax.axhline(q_ml[2], color=ep.COLORS["crimson"], ls="--", lw=1.1, label="fitted background $b$")
ax.set_xlim(0, 120)
ax.set_ylim(3, 360)
ax.set_xlabel("time $t$ (min)")
ax.set_ylabel("counts per 1-min interval")
ax.legend(loc="upper right", fontsize=8.0)
ep.panel_label(ax, "(a)", x=0.05, y=0.14)

ax = axes[0, 1]
b_hat = n_bg / t_bg
net = n - b_hat
ax.errorbar(t_mid[used], np.log(net[used]), yerr=np.sqrt(n[used]) / net[used],
            fmt="o", ms=3.0, color="0.25", lw=0.6, label="used intervals")
if (~used).any():
    ax.plot(t_mid[~used], np.full((~used).sum(), -2.0), "x", color=ep.COLORS["crimson"],
            ms=4.5, label=r"dropped ($n_i \leq \hat{b}$)")
fit_ll = ep.linear_fit(t_mid[used], np.log(net[used]), np.sqrt(n[used]) / net[used])
ax.plot(tf, fit_ll.intercept + fit_ll.slope * tf, "--", color=ep.COLORS["crimson"],
        label=f"log-linear ({T_ll:.1f} min)")
ax.plot(tf, np.log(q_ml[0]) - q_ml[1] * tf, "-", color=ep.COLORS["cobalt"],
        label=f"Poisson ML ({T_ml:.1f} min)")
ax.set_xlim(0, 120)
ax.set_ylim(-2.6, 8.2)
ax.set_xlabel("time $t$ (min)")
ax.set_ylabel(r"log net counts $\ln(n_i - \hat{b})$")
ax.legend(loc="upper right", fontsize=8.0)
ep.panel_label(ax, "(b)", x=0.05, y=0.14)

ax = axes[1, 0]
bins = np.linspace(21.0, 31.5, 53)
legend_labels = {
    "log-linear": "log-linear (all bins)",
    "log-linear, first 50 min": "log-linear (< 50 min)",
    "Neyman chi2": r"Neyman $\chi^2$",
    "Poisson likelihood": "Poisson likelihood",
}
cols_c = [ep.COLORS["carmine"], ep.COLORS["coral"], ep.COLORS["cerulean"], ep.COLORS["cobalt"]]
for m, col in zip(methods, cols_c):
    ax.hist(sims[m][:, 0], bins, histtype="step", lw=1.5, color=col, label=legend_labels[m])
ax.axvline(T_half_true, color="k", ls=":", lw=1.1, label=r"true $T_{1/2}$")
ax.set_xlim(20.6, 32.8)
ax.set_ylim(0, 215)
ax.set_xlabel(r"estimated half-life $T_{1/2}$ (min)")
ax.set_ylabel("number of experiments")
ax.legend(loc="upper right", fontsize=7.8)
ep.panel_label(ax, "(c)", x=0.04, y=0.95)

ax = axes[1, 1]
ax.plot(T_grid, prof, "-", color=ep.COLORS["cobalt"], label="profile likelihood")
ax.plot(T_grid, 0.5 * ((T_grid - T_ml) / u_ml)**2, "k:", lw=1.2, label="Fisher parabola")
ax.axhline(0.5, color="0.55", lw=0.7)
ax.vlines(T_half_true, 0.0, 4.1, color=ep.COLORS["crimson"], ls="--", lw=1.1, label=r"true $T_{1/2}$")
ax.set_xlim(T_ml - 3.25 * u_ml, T_ml + 3.25 * u_ml)
ax.set_ylim(-0.15, 6.2)
ax.set_xlabel(r"candidate half-life $T_{1/2}$ (min)")
ax.set_ylabel(r"profile shift $-\Delta\ln L$")
ax.legend(loc="upper right", fontsize=8.0)
ep.panel_label(ax, "(d)", x=0.05, y=0.95)
plt.show()

# %% [markdown]
# ### How to Read the Figures
#
# * **Panel (a)** plots the raw $1\text{-min}$ counts $n_i$ on a logarithmic
#   axis against the joint Poisson maximum-likelihood decay plus background
#   curve (cobalt solid) and the fitted background level $\hat{b}_{\mathrm{ML}}$
#   (crimson dashed).
# * **Panel (b)** shows the traditional background-subtracted logarithmic plot
#   $\ln(n_i - \hat{b})$: bins with $n_i \le \hat{b}$ cannot be logged (crimson
#   crosses along the bottom), and upward fluctuations at $t > 60\ \mathrm{min}$
#   receive disproportionately small error bars $\sqrt{n_i}/(n_i - \hat{b})$,
#   pulling the log-linear slope (crimson dashed line) shallower than the
#   Poisson MLE (cobalt solid line).
# * **Panel (c)** histograms the half-life estimates over $1000$ independent
#   experiments for all four methods relative to $T_{1/2,\mathrm{true}} = 25.0\ \mathrm{min}$
#   (black dotted line), exposing the downward shift of Neyman $\chi^2$ and the
#   large upward shift of full-range log-linear regression.
# * **Panel (d)** compares the exact profile negative log-likelihood
#   $-\Delta\ln L(T_{1/2})$ [cobalt solid curve, profiling over $A_0$ and $b$]
#   with the quadratic Fisher-information parabola (black dotted curve); both
#   intersect $-\Delta\ln L = 0.5$ at practically identical $\pm 1 u$ limits and
#   bracket $T_{1/2,\mathrm{true}}$ (crimson dashed marker).
#
# ## Summary and Self-Check Questions
#
# * A semilogarithmic plot of net counts is useful visually, but fitting a
#   weighted line to $\ln(n_i - \hat{b})$ fails systematically once counts
#   approach the background floor.
# * Including the background rate $b$ inside the forward model and incorporating
#   $n_{\mathrm{bg}} \sim \mathrm{Poisson}(b\,t_{\mathrm{bg}})$ into the joint
#   Poisson likelihood propagates background uncertainty without approximations.
# * Ensemble simulation on synthetic datasets with known truth is the definitive
#   audit of estimator bias and confidence-interval coverage.
#
# > **Self-Check Question 1:** Why does replacing Neyman's observed weights
# > $1 / n_i$ with expected model weights $1 / \mu_i(\boldsymbol{\theta})$ still
# > differ from Poisson maximum likelihood if $\sigma_i^2 = \mu_i$ is minimised
# > directly by ordinary $\chi^2$?
# >
# > *Answer:* Minimising Pearson's $\sum_i (n_i - \mu_i)^2 / \mu_i(\boldsymbol{\theta})$
# > differentiates $1/\mu_i(\boldsymbol{\theta})$ as well, favouring *larger*
# > $\mu_i$ to shrink the denominator and biasing $\mu_i$ upward by $\approx +0.5$
# > count per bin unless iteratively reweighted with frozen weights—or replaced
# > directly by the exact Poisson log-likelihood (Baker & Cousins 1984).
#
# > **Self-Check Question 2:** Why did detector efficiency $\epsilon_{\mathrm{det}} < 1$
# > not require a Type B entry in the half-life uncertainty budget?
# >
# > *Answer:* Constant detection efficiency scales the initial *detected* rate
# > $A_0 = \epsilon_{\mathrm{det}} \mathcal{A}_0$ and background $b$, leaving
# > the temporal decay rate $\lambda = \ln 2 / T_{1/2}$ invariant. Efficiency
# > uncertainty affects absolute activity $\mathcal{A}_0$, not $T_{1/2}$.
#
# ## References
#
# * S. Baker and R. D. Cousins, "Clarification of the use of chi-square and
#   likelihood functions in fits to histograms", *Nucl. Instrum. Methods*
#   **221**, 437 (1984).
# * P. R. Bevington and D. K. Robinson, *Data Reduction and Error Analysis for
#   the Physical Sciences*, 3rd ed. (McGraw-Hill, 2003), Chapter 8 (Example 8.1).
# * P. Fornasini, *The Uncertainty in Physical Measurements: An Introduction to
#   Data Analysis in the Physics Laboratory* (Springer, 2008), Section 6.4.
# * G. F. Knoll, *Radiation Detection and Measurement*, 4th ed. (Wiley, 2010),
#   Chapter 3.
# * J. R. Taylor, *An Introduction to Error Analysis*, 2nd ed. (University
#   Science Books, 1997), Sections 8.6 and 11.4.
#
# ## Exercises
#
# [Worked Solutions →](../../solutions/24_solutions.ipynb)
#
# 1. **Optimal cutoff time for the truncated log-linear fit.** Sweep the cutoff
#    time $t_{\mathrm{cut}} \in \{25, 35, 45, 55, 65, 80, 100, 120\}\ \mathrm{min}$
#    across $600$ simulated decay experiments. Compute the bias, standard
#    deviation, and root-mean-square error (RMSE) of $\hat{T}_{1/2}$, identify
#    the RMSE-minimising cutoff, and compare its RMSE against the full-run
#    Poisson maximum-likelihood estimator.
# 2. **Optimal allocation of counting time between source and background.**
#    Using the exact $3 \times 3$ analytical Poisson Fisher information matrix
#    $\mathbf{F}(A_0, \lambda, b)$, evaluate $u(T_{1/2})$ first when
#    $t_{\mathrm{bg}} = 20\ \mathrm{min}$ [with $t_{\mathrm{decay}} = 120\ \mathrm{min}$],
#    and then optimise the split $t_{\mathrm{decay}} + t_{\mathrm{bg}} = 240\ \mathrm{min}$
#    [$4\ \mathrm{h}$ fixed total counting budget, $1\text{-min}$ decay bins] to
#    minimise $u(T_{1/2})$.
# 3. **Two-isotope decay mixture (after Bevington Example 8.1).** Add a second
#    short-lived isotope with $T_{1/2,\mathrm{fast}} = 2.4\ \mathrm{min}$ and
#    initial net rate $A_{\mathrm{fast}} = 75.0\ \mathrm{min^{-1}}$ [$50\,\%$ of
#    $A_{0,\mathrm{slow}} = 150.0\ \mathrm{min^{-1}}$, $T_{1/2,\mathrm{slow}} = 25.0\ \mathrm{min}$,
#    $b = 12.0\ \mathrm{min^{-1}}$]. Formulate the 5-parameter joint Poisson
#    MLE $(A_{\mathrm{slow}}, \lambda_{\mathrm{slow}}, A_{\mathrm{fast}}, \lambda_{\mathrm{fast}}, b)$
#    with exact bin integration and compare its recovery of both half-lives
#    against naive single-exponential and late-time $(t > 20\ \mathrm{min})$
#    log-linear fits.
# 4. **Low-activity regime $(A_0 = 40\ \mathrm{min^{-1}})$.** Lower the initial
#    source rate to $A_0 = 40\ \mathrm{min^{-1}}$ [keeping $b = 12\ \mathrm{min^{-1}}$]
#    and benchmark the four estimators of Step 4 over $600$ simulated
#    experiments. Quantify how the bias and $68.3\,\%$ coverage deteriorate for
#    log-linear and Neyman $\chi^2$ relative to Poisson maximum likelihood.
# 5. **Iteratively reweighted log-linear regression and sign reversal of bias.**
#    Replace the observed-count uncertainty $\sqrt{n_i} / (n_i - \hat{b})$ in
#    the log-linear fit by the *fitted-model* expected uncertainty
#    $\sqrt{\hat{\mu}_i} / (\hat{\mu}_i - \hat{b})$ (iterating twice from the
#    initial fit). Over $800$ simulated experiments, verify that the half-life
#    bias reverses sign [becoming *negative* by $\sim 1\sigma$], and explain
#    this reversal via Jensen's inequality $(\mathbb{E}[\ln X] < \ln \mathbb{E}[X])$.
# %% [markdown]
# * * *
#
# **Previous:** [23. Molecular simulation: pressure and diffusion in a Lennard-Jones liquid](23_md_lennard_jones.ipynb) &nbsp;·&nbsp; **Next:** [25. Analytical chemistry: a calibration curve and its detection limit](25_calibration_curve_detection_limit.ipynb)
