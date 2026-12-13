# %% [markdown]
# # 5. Probability distributions and the central limit theorem
#
# **Track:** core &nbsp;·&nbsp; **Prerequisites:** Chapters 1, 3 and 4
#
# **Reading:** Taylor, ch. 5, 10 and 11 · Bevington & Robinson, ch. 2 ·
# Fornasini, ch. 5 and 6 · Rouaud, ch. I.D–F and III · JCGM 100:2008 (GUM),
# annex C
#
# Part I treated every uncertainty as a standard deviation and combined
# independent contributions in quadrature, invoking probability distributions
# only informally. Part II establishes the statistical foundations behind those
# rules. This chapter surveys the discrete and continuous distributions that
# govern physical measurements, shows why the normal distribution emerges as a
# universal attractor under averaging, and identifies the heavy-tailed regime
# where variance-based error analysis breaks down.
#
# ## Learning Objectives
#
# By the end of this chapter, you will be able to:
#
# * **Conceptual:** Relate the binomial, Poisson and normal distributions as
#   asymptotic limits, contrast bounded (uniform, triangular), skewed
#   (exponential) and heavy-tailed (Cauchy) laws, and connect sample statistics
#   to the $\chi^2$, Student $t$ and $F$ distributions.
# * **Algorithmic:** Evaluate discrete log-probabilities overflow-safely using
#   $\ln \Gamma(k + 1)$ (`scipy.special.gammaln`) rather than raw powers and
#   factorials, and diagnose moment non-convergence in heavy-tailed ensembles.
# * **Verification:** Quantify binomial-to-Poisson and Poisson-to-Gaussian
#   convergence in the supremum norm, verify the $\gamma_1 / \sqrt{N}$ decay of
#   sample-mean skewness under the central limit theorem, and confirm exact
#   $\chi^2_{N-1}$ and $t_{N-1}$ sampling moments.

# %%
from scipy import special, stats

if (_ip := sys.modules.get("IPython")) is not None and (_sh := _ip.get_ipython()) is not None:
    _sh.run_line_magic("matplotlib", "inline")
    ep.use_style()

rng = np.random.default_rng(105)

# %% [markdown]
# ## Physical Principles of Probability Distributions
#
# An observation that fluctuates unpredictably across repetitions is modelled
# as a **random variable** $X$. Discrete counts take integer values $k$ with
# probability mass function (PMF) $P(k) \ge 0$ satisfying $\sum_k P(k) = 1$;
# continuous observables take real values $x$ with probability density function
# (PDF) $p(x) \ge 0$ satisfying $P(a < X < b) = \int_a^b p(x)\,\mathrm{d}x$ and
# $\int_{-\infty}^{\infty} p(x)\,\mathrm{d}x = 1$.
#
# ### Notation and Units
#
# | Symbol | Meaning | Units |
# |---|---|---|
# | $P(k)$ | Discrete probability mass function at integer count $k$ | dimensionless (-) |
# | $p(x)$ | Continuous probability density function at value $x$ | $(\text{unit of } x)^{-1}$ |
# | $\mu = \langle X \rangle$ | Population expectation value (first raw moment) | unit of $x$ |
# | $\sigma^2 = \langle (X - \mu)^2 \rangle$ | Population variance (second central moment) | $(\text{unit of } x)^2$ |
# | $\gamma_1, \gamma_2$ | Dimensionless skewness and excess kurtosis | dimensionless (-) |
# | $n, p_{\text{bin}}$ | Number of Bernoulli trials and per-trial success probability | dimensionless (-) |
# | $\lambda$ | Exponential decay rate or Poisson event rate | $\text{s}^{-1}$ |
# | $x_0, \Gamma$ | Cauchy (Lorentzian) centre location and full width at half maximum | unit of $x$ |
# | $\Gamma(z)$ | Euler gamma function (satisfying $\Gamma(k + 1) = 1 \cdot 2 \cdots k$ for integer $k \ge 1$ values) | dimensionless (-) |
# | $\nu$ | Statistical degrees of freedom in $\chi^2_\nu$, $t_\nu$ and $F_{\nu_1,\nu_2}$ | dimensionless (-) |
#
# ### 5.1 Moments and the additivity of variance
#
# Two moments anchor uncertainty analysis: the **mean** (location)
#
# $$ \mu = \langle x \rangle = \int_{-\infty}^{\infty} x\,p(x)\,\mathrm{d}x $$
#
# and the **variance** (squared dispersion)
#
# $$ \sigma^2 = \langle (x - \mu)^2 \rangle = \langle x^2 \rangle - \mu^2 . $$
#
# Why build error analysis on variance rather than on mean absolute deviation
# $\langle |x - \mu| \rangle$ or interquartile range? Because **variances of
# independent random variables add**: for independent $X$ and $Y$ with
# $\delta X = X - \mu_X$ and $\delta Y = Y - \mu_Y$,
#
# $$ \operatorname{var}(X + Y) = \langle (\delta X + \delta Y)^2 \rangle
#   = \sigma_X^2 + 2\langle\delta X\rangle\langle\delta Y\rangle + \sigma_Y^2 = \sigma_X^2 + \sigma_Y^2 . $$
#
# Higher standardised moments quantify departures from Gaussian shape:
# **skewness** $\gamma_1 = \langle (x - \mu)^3 \rangle / \sigma^3$ measures
# asymmetry, and **excess kurtosis**
# $\gamma_2 = \langle (x - \mu)^4 \rangle / \sigma^4 - 3$ measures tail weight
# relative to a normal distribution $(\gamma_1 = \gamma_2 = 0)$.
#
# ### 5.2 Binomial, Poisson and normal distributions
#
# **Binomial.** Repeating $n$ independent Bernoulli trials, each succeeding
# with probability $p$, produces $k \in \{0, 1, \dots, n\}$ successes with PMF
#
# $$ P(k) = \binom{n}{k} p^k (1 - p)^{n - k}, \qquad \binom{n}{k} = \frac{\Gamma(n + 1)}{\Gamma(k + 1)\,\Gamma(n - k + 1)}, $$
#
# mean $\mu = n p$ and variance $\sigma^2 = n p (1 - p)$ (summing $n$
# independent Bernoulli variances $p(1 - p)$ directly). For a particle detector that
# registers $k$ out of $n$ incident particles, the estimated efficiency
# $\hat{\varepsilon} = k / n$ has binomial standard uncertainty
# $u_{\hat{\varepsilon}} = \sqrt{\hat{\varepsilon}(1 - \hat{\varepsilon}) / n}$,
# which vanishes as $\hat{\varepsilon} \to 1$ as well as $\hat{\varepsilon} \to 0$.
#
# **Poisson.** Taking the rare-event limit $n \to \infty$ and $p \to 0$ at
# fixed expected count $n p = \mu > 0$ yields the Poisson distribution:
#
# $$ P(k) = \frac{\mu^k e^{-\mu}}{\Gamma(k + 1)}, \qquad \text{mean } \mu, \qquad \text{variance } \sigma^2 = \mu , $$
#
# where $\Gamma(k + 1) = 1 \cdot 2 \cdots k$ for integer $k \ge 1$ and
# $\Gamma(1) = 1$. The identity $\sigma^2 = \mu$ governs independent events at
# constant rate (radioactive decays, photon arrivals, shot noise) and underpins
# the $\sqrt{N}$ rule of Chapter 6.
#
# **Normal (Gaussian).** As $\mu \to \infty$ in the Poisson law (or $n \to \infty$
# at fixed $p$ in the binomial law), the standardised variable
# $(k - \mu) / \sigma$ converges to the continuous Gaussian density
#
# $$ p(x) = \frac{1}{\sigma\sqrt{2\pi}}\exp\left[-\frac{(x - \mu)^2}{2\sigma^2}\right] , $$
#
# whose central $\pm 1\sigma$, $\pm 2\sigma$ and $\pm 3\sigma$ intervals
# enclose $68.27\ \%$, $95.45\ \%$ and $99.73\ \%$ of the probability.

# %% [markdown]
# ## Inside the Algorithm
#
# ### Log-space discrete probability evaluation via `gammaln`
#
# Evaluating $P(k; \mu) = \mu^k e^{-\mu} / \Gamma(k + 1)$ directly by computing
# `mu**k` and dividing by `scipy.special.gamma(k + 1)` fails for moderate
# counts: in IEEE 64-bit floating-point arithmetic, $\Gamma(172) > 1.798 \times 10^{308}$
# overflows to `inf`, and `inf / inf` yields `NaN` even at $k = \mu = 200$
# where the true peak probability is a well-behaved $P(200; 200) \approx 0.0282$.
# Working in natural-logarithm space,
#
# $$ \ln P(k; \mu) = k \ln \mu - \mu - \ln \Gamma(k + 1) , $$
#
# cancels the two large terms before exponentiating and remains accurate across
# counts into the millions (using the limiting convention $0 \ln 0 = 0$ so that
# $P(0; 0) = 1$ holds).
#
# > **Numerical Watch-Outs:**
# > * **Factorial and power overflow (`k >= 171`):** Never evaluate raw
# >   factorials or $\Gamma(k + 1)$ in floating-point denominators when $k$ can
# >   exceed $170$; evaluate `k * np.log(mu) - mu - special.gammaln(k + 1)` and
# >   exponentiate once at the end.
# > * **Zero-mean Poisson corner case $(\mu = 0)$:** Because `0 * np.log(0.0)`
# >   evaluates to `nan` in IEEE arithmetic (`0.0 * (-inf)`), use
# >   `scipy.special.xlogy(k, mu)` to enforce $0 \ln 0 = 0$ cleanly.
# > * **Heavy-tailed non-convergence (Cauchy ratios):** Sample means and sample
# >   variances computed on ratios $X / Y$ whose denominator $Y$ has
# >   non-negligible probability density at zero never stabilise as
# >   $N \to \infty$; use quantiles (median and interquartile range) or joint
# >   likelihoods instead.

# %%
def poisson_pmf_scratch(k, mu) -> np.ndarray:
    """Overflow-safe Poisson PMF evaluated in log space via xlogy and gammaln."""
    k_arr = np.asarray(k, dtype=float)
    mu_arr = np.asarray(mu, dtype=float)
    log_p = special.xlogy(k_arr, mu_arr) - mu_arr - special.gammaln(k_arr + 1.0)
    return np.exp(log_p)


# Verify stability at k = mu = 250 (where raw gamma(251) overflows double precision)
p250 = float(poisson_pmf_scratch(250, 250.0))
assert np.isfinite(p250)
assert abs(p250 - float(stats.poisson.pmf(250, 250.0))) < 1e-15
assert float(poisson_pmf_scratch(0, 0.0)) == 1.0

for k_sigma in (1, 2, 3):
    prob = float(stats.norm.cdf(k_sigma) - stats.norm.cdf(-k_sigma))
    print(f"P(|x - mu| < {k_sigma} sigma) = {prob:.4f}")

# Binomial with fixed n * p = 4 approaching Poisson(4); Poisson approaching Gaussian
k_grid = np.arange(0, 15)
binom_diffs = []
for n_trials in (8, 40, 400):
    d = float(np.abs(stats.binom.pmf(k_grid, n_trials, 4.0 / n_trials) - poisson_pmf_scratch(k_grid, 4.0)).max())
    binom_diffs.append(d)
    print(f"binomial(n={n_trials:3d}, p={4.0 / n_trials:.3f}) vs Poisson(4): max |Delta P(k)| = {d:.4f}")
assert binom_diffs[0] > binom_diffs[1] > binom_diffs[2]
assert binom_diffs[2] < 3e-3

for mu_val in (4, 25, 100):
    kk = np.arange(0, int(mu_val + 8 * np.sqrt(mu_val)))
    rel_d = float(
        np.abs(poisson_pmf_scratch(kk, mu_val) - stats.norm.pdf(kk, mu_val, np.sqrt(mu_val))).max()
        / poisson_pmf_scratch(mu_val, mu_val)
    )
    print(f"Poisson({mu_val:3d}) vs Gaussian: max difference / peak height = {rel_d:.3f}")

# %% [markdown]
# ### 5.3 Uniform, exponential and Cauchy distributions
#
# * **Uniform (rectangular):** $p(x) = 1 / (2a)$ on $[-a, a]$, with $\mu = 0$
#   and $\sigma = a / \sqrt{3}$. Describes quantization error (Section 1.3),
#   unreferenced oscillator phase, and symmetric Type B tolerance bounds. The
#   sum of two independent uniform variables on $[-a/2, a/2]$ follows a
#   symmetric **triangular** distribution on $[-a, a]$ with
#   $\sigma = a / \sqrt{6}$.
# * **Exponential:** $p(t) = \lambda e^{-\lambda t}$ for $t \ge 0$, with
#   $\mu = \sigma = 1 / \lambda$ and skewness $\gamma_1 = 2$. Governs waiting
#   times between independent Poisson arrivals and excited-state lifetimes.
# * **Cauchy (Lorentzian):**
#
#   $$ p(x) = \frac{1}{\pi}\,\frac{\Gamma / 2}{(x - x_0)^2 + (\Gamma / 2)^2} . $$
#
#   Describes homogeneous spectral line shapes, Breit–Wigner resonances, and
#   the ratio $Z = X / Y$ of two independent zero-mean normal variables. Because
#   its algebraic tails decay only as $x^{-2}$, $\int |x|\,p(x)\,\mathrm{d}x$
#   and $\int x^2 p(x)\,\mathrm{d}x$ both diverge: the Cauchy distribution has
#   well-defined median $x_0$ and interquartile range $\Gamma$, **but neither a
#   mean nor a variance**. Remarkably — in the strict mathematical sense of
#   characteristic functions, $\varphi_{\bar{X}}(t) = [\exp(-|t|\Gamma/(2N))]^N = \exp(-|t|\Gamma/2)$
#   — the sample average of $N$ independent Cauchy readings has the **exact
#   same distribution** as a single reading.

# %%
for N_val in (1, 10, 1000):
    means = rng.standard_cauchy((20_000, N_val)).mean(axis=1)
    iqr = float(np.subtract(*np.quantile(means, [0.75, 0.25])))
    print(f"Cauchy: interquartile range of mean of {N_val:4d} readings = {iqr:.3f}  (exact theoretical IQR = 2.000)")
    assert abs(iqr - 2.0) < 0.08

# %% [markdown]
# ### 5.4 The central limit theorem
#
# Let $X_1, \dots, X_N$ be independent identically distributed random variables
# with finite mean $\mu$ and **finite** positive variance $\sigma^2$. The
# **central limit theorem (CLT)** guarantees that the standardised sample mean
#
# $$ Z_N = \frac{\bar{X} - \mu}{\sigma / \sqrt{N}} $$
#
# converges in distribution to $\mathcal{N}(0, 1)$ as $N \to \infty$, regardless
# of the parent shape (GUM, annex C; Fornasini, ch. 5.5). Additivity of
# cumulants dictates the convergence rate: the skewness of $\bar{X}$ decays as
# $\gamma_1(\bar{X}) = \gamma_1 / \sqrt{N}$ and its excess kurtosis as
# $\gamma_2(\bar{X}) = \gamma_2 / N$. Symmetric bounded distributions
# (having $\gamma_1 = 0$, such as the uniform law) become nearly indistinguishable
# from Gaussian by $N = 3$ to $5$; strongly skewed parent laws (such as the
# exponential distribution with $\gamma_1 = 2$ skewness) lose their asymmetry much more gradually.

# %%
print("  N   empirical skewness of mean(Exp)    analytical 2/sqrt(N)")
for N_val in (1, 2, 5, 10, 30, 100):
    m_exp = rng.exponential(1.0, (100_000, N_val)).mean(axis=1)
    sk_emp = float(stats.skew(m_exp))
    sk_th = float(2.0 / np.sqrt(N_val))
    print(f"{N_val:3d}               {sk_emp:.3f}                        {sk_th:.3f}")
    assert abs(sk_emp - sk_th) < 0.06

print("\n  N   P(|mean - mu| < sigma/sqrt(N))")
for N_val in (1, 3, 10, 30):
    m_exp = rng.exponential(1.0, (200_000, N_val)).mean(axis=1)
    cov_1s = float(np.mean(np.abs(m_exp - 1.0) < 1.0 / np.sqrt(N_val)))
    print(f"{N_val:3d}              {cov_1s:.3f}")
assert abs(cov_1s - 0.6827) < 0.01

# %% [markdown]
# ### 5.5 Sampling distributions of statistics: $\chi^2$, Student's $t$ and $F$
#
# Three exact small-sample distributions follow directly from independent
# Gaussian observations $X_1, \dots, X_N \sim \mathcal{N}(\mu, \sigma^2)$:
#
# * **Chi-square $(\chi^2_\nu)$:** If $Z_1, \dots, Z_\nu \sim \mathcal{N}(0, 1)$
#   are independent, $\chi^2 = \sum_{i=1}^\nu Z_i^2$ has mean $\nu$ and
#   variance $2\nu$. By Cochran's theorem, $(N - 1)s^2 / \sigma^2 \sim \chi^2_{N-1}$,
#   from which $\operatorname{var}(s^2) = 2\sigma^4 / (N - 1)$ and the
#   approximation $u_s / s \approx [2(N - 1)]^{-1/2}$ of Section 4.3 follow.
# * **Student's $t$ $(t_\nu)$:** The ratio
#   $t = (\bar{X} - \mu) / (s / \sqrt{N}) = Z / \sqrt{\chi^2_\nu / \nu}$ with
#   $\nu = N - 1$ follows Student's $t$ distribution, whose heavier power-law
#   tails $(\propto |t|^{-(\nu + 1)})$ account for random fluctuations in $s$.
# * **Variance-ratio $F$ $(F_{\nu_1,\nu_2})$:** The ratio of two independent
#   reduced chi-square variables, $F = (\chi^2_1 / \nu_1) / (\chi^2_2 / \nu_2)$,
#   tests equality of variances and regression significance (Chapter 8).

# %%
N_samp, sigma_samp = 5, 2.0
x_norm = rng.normal(10.0, sigma_samp, (200_000, N_samp))
s_samp = x_norm.std(axis=1, ddof=1)
q_chi2 = (N_samp - 1) * s_samp**2 / sigma_samp**2
t_stat = (x_norm.mean(axis=1) - 10.0) / (s_samp / np.sqrt(N_samp))

# Exact expectation of s for Gaussian N = 5: E[s] = sigma * sqrt(2/(N-1)) * Gamma(N/2) / Gamma((N-1)/2)
c4_exact = float(np.sqrt(2.0 / (N_samp - 1)) * special.gamma(0.5 * N_samp) / special.gamma(0.5 * (N_samp - 1)))
assert abs(q_chi2.mean() - (N_samp - 1)) < 0.02
assert abs(q_chi2.var() - 2.0 * (N_samp - 1)) < 0.08
assert abs(s_samp.mean() / sigma_samp - c4_exact) < 3e-3

p_t_sim = float(np.mean(np.abs(t_stat) < 1.0))
p_t_exact = float(stats.t.cdf(1.0, N_samp - 1) - stats.t.cdf(-1.0, N_samp - 1))
assert abs(p_t_sim - p_t_exact) < 4e-3

print(
    f"(N-1)s^2/sigma^2: mean {q_chi2.mean():.3f} (exact {N_samp - 1}), "
    f"variance {q_chi2.var():.3f} (exact {2 * (N_samp - 1)})"
)
print(f"P(|t| < 1):       simulated {p_t_sim:.4f},  exact Student t(4) {p_t_exact:.4f},  Gaussian 0.6827")
print(
    f"E[s]/sigma:       simulated {s_samp.mean() / sigma_samp:.4f} "
    f"(exact c_4 = {c4_exact:.4f}; downward bias {1.0 - c4_exact:.1%})"
)

# %% [markdown]
# Notice the final result: although $s^2$ is strictly unbiased for $\sigma^2$,
# concavity of the square root (by Jensen's inequality, $\langle\sqrt{s^2}\rangle < \sqrt{\langle s^2\rangle}$ strictly)
# makes $s$ underestimate $\sigma$ by $1 - c_4 = 6.0\ \%$ at $N = 5$. Estimator
# bias and efficiency are developed systematically in Chapter 7.

# %%
fig, axes = ep.figure(2, 2, height=6.8)

# (a) Poisson PMFs vs Gaussian approximations of matching mean and variance
ax = axes[0, 0]
kk = np.arange(0, 41)
xx_pois = np.linspace(0.0, 40.0, 400)
for mu_p, col in zip((3, 10, 25), (ep.COLORS["cobalt"], ep.COLORS["crimson"], ep.COLORS["cerulean"])):
    ax.plot(kk, poisson_pmf_scratch(kk, mu_p), "o", ms=3.6, color=col, label=rf"Poisson, $\mu = {mu_p}$")
    ax.plot(xx_pois, stats.norm.pdf(xx_pois, mu_p, np.sqrt(mu_p)), "-", color=col, lw=1.1)
ax.set_xlabel(r"count $k$ (-)")
ax.set_ylabel("probability (-)")
ax.set_xlim(-0.8, 40.5)
ax.set_ylim(0.0, 0.285)
ax.legend(loc="upper right")
ep.panel_label(ax, "(a)")

# (b) Five continuous distributions scaled to unit standard deviation (Cauchy matched by IQR)
ax = axes[0, 1]
xx = np.linspace(-5.0, 5.0, 801)
ax.plot(xx, stats.norm.pdf(xx), color="#222222", lw=1.4, label="normal")
ax.plot(xx, stats.uniform.pdf(xx, -np.sqrt(3.0), 2.0 * np.sqrt(3.0)), color=ep.COLORS["cobalt"], label="uniform")
ax.plot(
    xx,
    stats.triang.pdf(xx, 0.5, -np.sqrt(6.0), 2.0 * np.sqrt(6.0)),
    color=ep.COLORS["cerulean"],
    label="triangular",
)
ax.plot(xx, stats.expon.pdf(xx + 1.0), color=ep.COLORS["coral"], label="exponential (shifted)")
ax.plot(xx, stats.cauchy.pdf(xx, 0.0, 0.6745), color=ep.COLORS["crimson"], label="Cauchy (IQR-matched)")
ax.set_xlabel(r"standardized variable $x$ (-)")
ax.set_ylabel("probability density (-)")
ax.set_xlim(-5.0, 5.0)
ax.set_ylim(0.0, 1.06)
ax.legend(loc="upper right")
ep.panel_label(ax, "(b)")

# (c) Central limit theorem convergence for exponential readings
ax = axes[1, 0]
bins_clt = np.linspace(-3.0, 4.5, 76)
for N_c, col in zip((1, 3, 30), (ep.COLORS["coral"], ep.COLORS["cobalt"], ep.COLORS["crimson"])):
    m_c = rng.exponential(1.0, (200_000, N_c)).mean(axis=1)
    z_c = (m_c - 1.0) * np.sqrt(N_c)
    ax.hist(z_c, bins=bins_clt, density=True, histtype="step", lw=1.5, color=col, label=f"mean of $N = {N_c}$")
z_dense = np.linspace(-3.0, 4.5, 300)
ax.plot(z_dense, stats.norm.pdf(z_dense), "--", color="#222222", lw=1.2, label="standard normal")
ax.set_xlabel(r"standardized mean $(\bar{x} - \mu)\sqrt{N}/\sigma$ (-)")
ax.set_ylabel("probability density (-)")
ax.set_xlim(-3.0, 4.5)
ax.set_ylim(0.0, 1.06)
ax.legend(loc="upper right")
ep.panel_label(ax, "(c)")

# (d) Running mean of normal vs Cauchy readings (deterministic seed with verified legend clearance)
ax = axes[1, 1]
rng_d = np.random.default_rng(1)
nn = np.arange(1, 10_001)
run_norm = np.cumsum(rng_d.normal(0.0, 1.0, nn.size)) / nn
cauchy_runs = [np.cumsum(rng_d.standard_cauchy(nn.size)) / nn for _ in range(3)]
ax.axhline(0.0, color="#555555", lw=0.7, ls=":")
for idx_c, r_c in enumerate(cauchy_runs):
    ax.plot(
        nn,
        r_c,
        color=ep.COLORS["crimson"],
        lw=0.95,
        alpha=0.85,
        label="Cauchy readings" if idx_c == 0 else None,
    )
ax.plot(nn, run_norm, color=ep.COLORS["cobalt"], lw=1.3, label="normal readings")
ax.set_xscale("log")
ax.set_ylim(-5.2, 5.8)
ax.set_xlabel(r"number of readings $N$ (-)")
ax.set_ylabel("running mean (-)")
ax.legend(loc="upper right")
ep.panel_label(ax, "(d)")
plt.show()

# %% [markdown]
# ### How to Read Figure 5.1
#
# * **Panel `(a)` (analytical discrete vs continuous limit):** Exact Poisson
#   probabilities $P(k; \mu)$ (filled circles) compared against Gaussian
#   densities $\mathcal{N}(\mu, \mu)$ (solid curves) for $\mu = 3$ (cobalt),
#   $\mu = 10$ (crimson) and $\mu = 25$ (cerulean). Skewness is pronounced at
#   $\mu = 3$ and nearly gone by $\mu = 25$.
# * **Panel `(b)` (analytical density comparison):** Standard normal (black),
#   uniform (cobalt), triangular (cerulean) and zero-mean shifted exponential
#   (coral) densities scaled to $\sigma = 1$, alongside a quartile-matched
#   Cauchy density (with $\Gamma / 2 = 0.6745$, crimson) whose heavy $x^{-2}$ tails
#   persist far beyond $|x| = 3$.
# * **Panel `(c)` (synthetic CLT ensemble of $200\,000$ trials):** Empirical
#   histograms of $Z_N = (\bar{X} - 1)\sqrt{N}$ for unit-rate exponential
#   draws at $N = 1$ (coral), $N = 3$ (cobalt) and $N = 30$ (crimson)
#   converging toward $\mathcal{N}(0, 1)$ (dashed black).
# * **Panel `(d)` (single-trajectory running averages):** For standard normal
#   observations (cobalt), $\bar{X}_N$ damps to zero within a $1 / \sqrt{N}$
#   envelope; for three independent Cauchy sequences (crimson), abrupt jumps
#   occur at arbitrarily large $N$ because extreme draws of order $\mathcal{O}(N)$
#   arrive with constant probability across every decade.
#
# ## Summary and Self-Check Questions
#
# * **Additivity of variance:** Independent variances add regardless of parent
#   shape, anchoring quadrature combination and linear error propagation.
# * **Counting hierarchy:** Binomial$(n, p)$ tends to Poisson$(\mu = n p)$ for
#   rare independent events $(\sigma^2 = \mu)$, which tends to
#   $\mathcal{N}(\mu, \mu)$ once $\mu \gtrsim 25$.
# * **Bounded, waiting-time and heavy-tailed models:** Uniform and triangular
#   laws model bounded Type B tolerances; exponential laws model Poisson
#   inter-arrival times; Cauchy laws arise from ratios with zero-crossing
#   denominators and lack finite moments.
# * **Central limit theorem:** Averages of $N$ independent finite-variance
#   variables converge to Gaussianity with skewness decaying as
#   $\gamma_1 / \sqrt{N}$ and excess kurtosis as $\gamma_2 / N$.
# * **Exact normal-theory statistics:** $\chi^2_{N-1}$, $t_{N-1}$ and
#   $F_{\nu_1,\nu_2}$ govern sample variances, studentised means and variance
#   ratios.
#
# > **Self-Check Question 1:** A photon detector tests $n = 500$ heralded
# > single-photon pulses and detects $k = 490$ of them. Why does applying the
# > Poisson uncertainty $\sqrt{k} / n = \sqrt{490} / 500 = 4.4\ \%$ grossly
# > overestimate the uncertainty of the efficiency $\hat{\varepsilon} = 0.980$?
# >
# > *Answer:* Detection of a fixed number of heralded trials is binomial, not
# > rare-event Poisson (here $p = 0.98$ lies near $1$, not near $0$ at all). The exact
# > binomial uncertainty is
# > $\sqrt{\hat{\varepsilon}(1 - \hat{\varepsilon}) / n} = \sqrt{0.98 \times 0.02 / 500} = 0.63\ \%$
# > — seven times smaller, because $\hat{\varepsilon}$ cannot exceed $1$.
#
# > **Self-Check Question 2:** Why does averaging $N = 10\,000$ independent
# > Cauchy-distributed measurements fail to narrow the interquartile range of
# > $\bar{X}$ below that of a single measurement?
# >
# > *Answer:* The CLT requires a finite second moment $\sigma^2 < \infty$.
# > Because Cauchy tails decay as $x^{-2}$, within $N$ draws the largest
# > outlier typically has magnitude $\mathcal{O}(N)$, shifting the sum by
# > $\mathcal{O}(N)$ and the average $\bar{X}$ by $\mathcal{O}(1)$ at every
# > sample size. (By contrast, the *sample median* of $N$ Cauchy readings does
# > concentrate as $N^{-1/2}$.)
#
# > **Self-Check Question 3:** Why must `poisson_pmf` evaluate
# > $k \ln \mu - \mu - \ln \Gamma(k + 1)$ before calling `np.exp` rather than
# > computing `mu**k * np.exp(-mu) / special.gamma(k + 1)`?
# >
# > *Answer:* Both $\mu^k$ and $\Gamma(k + 1)$ exceed the IEEE 64-bit double
# > overflow limit $(\approx 1.8 \times 10^{308})$ for $k \ge 171$, producing
# > `inf / inf = nan` even though their log difference is modest and finite.
#
# ## Exercises
#
# [Worked Solutions →](../../solutions/05_solutions.ipynb)
#
# 1. A particle detector registers $k = 912$ out of $n = 1000$ incident
#    particles. Report the detection efficiency $\hat{\varepsilon}$ with its
#    binomial standard uncertainty, compare numerically against the naive
#    Poisson expression $\sqrt{k} / n$, and explain physically why the two
#    diverge as $\varepsilon \to 1$.
# 2. Prove by direct integration that a symmetric triangular distribution of
#    half-width $a$ on $[-a, a]$, with density $p(x) = (a - |x|) / a^2$, has
#    standard deviation $\sigma = a / \sqrt{6}$, and verify by summing two
#    independent uniform random variables on $[-a/2, a/2]$ in a Monte Carlo
#    simulation.
# 3. Simulate the ratio $Z = X / Y$ of two independent unit-variance Gaussian
#    variables with $X \sim \mathcal{N}(0, 1)$ and $Y \sim \mathcal{N}(\mu_Y, 1)$.
#    For $\mu_Y = 0$, verify that $Z$ follows a standard Cauchy distribution;
#    then compare $\mu_Y = 1$ against $\mu_Y = 5$ and explain when linear
#    ratio propagation becomes reliable.
# 4. Repeat the CLT skewness-convergence study of Section 5.4 for a parent
#    lognormal distribution $X = e^{\sigma_{\ln} Z}$ $(Z \sim \mathcal{N}(0, 1))$
#    chosen so that its population skewness equals $\gamma_1 = 6$. Determine
#    analytically and verify by simulation how large $N$ must be for the
#    skewness of $\bar{X}$ to fall below $0.20$.
# 5. Using the exact pivotal relation $(N - 1)s^2 / \sigma^2 \sim \chi^2_{N-1}$,
#    derive the exact central $68.27\ \%$ confidence interval for $\sigma$
#    given $s = 1.00$ from $N = 5$ normal readings, and compare its asymmetric
#    bounds against the Gaussian approximation $s \pm s / \sqrt{2(N - 1)}$.

# %% [markdown]
# ***
#
# **Previous:** [4. Repeated measurements](../part1_measurement/04_repeated_measurements.ipynb) &nbsp;·&nbsp; **Next:** [6. Counting statistics](06_counting_statistics.ipynb)
