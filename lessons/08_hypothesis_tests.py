# %% [markdown]
# # 8. Hypothesis tests and goodness of fit
#
# **Track:** core &nbsp;·&nbsp; **Prerequisites:** Chapters 4 and 5
#
# **Reading:** Taylor, ch. 5.8, 9 and 12 · Bevington & Robinson, ch. 4.4 and
# 11 · Fornasini, ch. 9 to 11 · Rouaud, ch. I.G and I.H
#
# Experimental analysis continually poses quantitative decision questions: Does
# a measured physical constant agree with a theoretical prediction? Do two
# laboratories measure consistent values of $g$? Are repeated instrument
# residuals Gaussian? Does a calibration curve require a quadratic term? A
# **hypothesis test** converts each question into a calibrated probability
# statement under an explicit baseline model.
#
# ## Learning Objectives
#
# By the end of this chapter, you will be able to:
# * **Conceptual:** Formulate null hypotheses, test statistics, p-values, Type I
#   $(\alpha)$ and Type II $(\beta)$ error probabilities, statistical power
#   $(1 - \beta)$, effective degrees of freedom, and multiple-testing
#   family-wise false-alarm inflation.
# * **Algorithmic:** Implement two-sample Welch–Satterthwaite $t$ tests, binned
#   Pearson $\chi^2$ goodness-of-fit tests, nested linear-model $F$ tests, and
#   correlation $t$ tests transparently in NumPy and SciPy.
# * **Verification:** Verify uniform p-value calibration under $H_0$, compare
#   empirical rejection rates and power curves against exact sampling
#   distributions, and validate Bonferroni global significance thresholds.
#
# ## Physical Principles and Statistical Foundations
#
# Every frequentist hypothesis test rests on specifying a baseline **null
# hypothesis** $H_0$ (for instance, zero systematic offset between two
# gravimeters, or zero quadratic compliance in a transducer) and a scalar test
# statistic $T(\boldsymbol{x})$ whose sampling distribution $p(T \mid H_0)$ is
# known analytically or by simulation. The **p-value** is the tail probability
# under $H_0$ of observing a statistic at least as extreme as $T_{\mathrm{obs}}$:
#
# $$ p = \mathbb{P}\bigl(\lvert T \rvert \ge \lvert T_{\mathrm{obs}} \rvert \;\big|\; H_0\bigr)
#    \quad (\text{two-sided}), \qquad
#    p = \mathbb{P}\bigl(T \ge T_{\mathrm{obs}} \;\big|\; H_0\bigr)
#    \quad (\text{upper-tail}) . $$
#
# Rejecting $H_0$ whenever $p < \alpha$ fixes the **Type I error** probability
# (false-alarm rate) at $\alpha$. When an alternative hypothesis $H_1$ holds
# instead, failing to reject $H_0$ constitutes a **Type II error** with
# probability $\beta$, and the detection probability $1 - \beta$ is the
# **statistical power** of the test. When $K$ independent tests are conducted
# simultaneously at local threshold $\alpha$, the family-wise probability of at
# least one false alarm rises to
#
# $$ P_{\mathrm{FWER}} = 1 - (1 - \alpha)^K . $$
#
# | Symbol | Meaning | Units |
# |---|---|---|
# | $H_0,\ H_1$ | Null hypothesis and alternative hypothesis | $-$ |
# | $p,\ \alpha$ | Observed p-value and pre-selected significance threshold | $-$ |
# | $\beta,\ 1 - \beta$ | Type II miss probability and statistical power | $-$ |
# | $z,\ t$ | Normalised discrepancy with known or sample-estimated uncertainties | $-$ |
# | $\nu,\ \nu_{\mathrm{eff}}$ | Exact or Welch–Satterthwaite effective degrees of freedom | $-$ |
# | $\chi^2,\ F$ | Pearson goodness-of-fit statistic and variance-ratio $F$ statistic | $-$ |
# | $r$ | Sample Pearson linear correlation coefficient | $-$ |

# %%
from scipy import stats

if (_ip := sys.modules.get("IPython")) is not None and (_sh := _ip.get_ipython()) is not None:
    _sh.run_line_magic("matplotlib", "inline")
    ep.use_style()

rng = np.random.default_rng(108)

# %% [markdown]
# ## 8.1 The logic of a test
#
# 1. State a **null hypothesis** $H_0$, usually the baseline model with no new
#    effect: the measurement agrees with theory, two instruments share the same
#    expectation, or residuals follow a Gaussian distribution.
# 2. Choose a **test statistic** whose null distribution is known: for example
#    $z = |x_1 - x_2| / \sqrt{u_1^2 + u_2^2}$, which follows the folded standard
#    normal distribution under $H_0$ when $u_1, u_2$ are known (Section 1.6).
# 3. Compute the **p-value**: the probability, *assuming $H_0$ is true*, of
#    obtaining a statistic at least as extreme as the observed value.
# 4. If $p < \alpha$ for a significance threshold $\alpha$ chosen before
#    inspecting the data (commonly $\alpha = 0.05$ or $3\sigma$ to $5\sigma$ in
#    spectroscopy and particle physics), reject $H_0$.
#
# Three recurring misinterpretations must be avoided:
#
# * The p-value is *not* the probability that $H_0$ is true; it is a conditional
#   tail probability of the data given $H_0$.
# * A large p-value does not prove $H_0$; an underpowered experiment fails to
#   reject $H_0$ even when a physically important discrepancy is present.
# * A small p-value does not imply a physically large effect; with large $N$,
#   minute instrument drifts yield $p \ll 10^{-6}$. Always report the physical
#   effect size together with its standard uncertainty.
#
# Because $F_0(T)$ maps a continuous random variable $T \sim F_0$ onto $[0, 1]$,
# the p-value is uniformly distributed on $[0, 1]$ whenever $H_0$ holds. The
# simulation below verifies this null uniformity alongside the power of a
# two-sided $z$ test at true shifts of $1.5\,u$ and $3.0\,u$.

# %%
n_exp = 100_000
p_values = {}
power_z = {}
for shift in (0.0, 1.5, 3.0):
    z_sim = np.abs(rng.normal(shift, 1.0, n_exp))
    p_values[shift] = 2.0 * stats.norm.sf(z_sim)
    power_z[shift] = float(np.mean(p_values[shift] < 0.05))
    print(f"true difference {shift:.1f} u: P(p < 0.05) = {power_z[shift]:.3f}")

z_crit = stats.norm.isf(0.025)
assert abs(power_z[0.0] - 0.05) < 4e-3
exact_pow_15 = float(stats.norm.sf(z_crit - 1.5) + stats.norm.cdf(-z_crit - 1.5))
exact_pow_30 = float(stats.norm.sf(z_crit - 3.0) + stats.norm.cdf(-z_crit - 3.0))
assert abs(power_z[1.5] - exact_pow_15) < 6e-3
assert abs(power_z[3.0] - exact_pow_30) < 6e-3

# %% [markdown]
# Under $H_0$ $(\text{shift} = 0)$, $5.0\,\%$ of experiments cross $\alpha = 0.05$
# by construction. A genuine offset of $1.5\,u$ is detected in only $32\,\%$ of
# experiments, whereas an offset of $3.0\,u$ is detected in $85\,\%$. A
# non-significant p-value is therefore weak evidence of agreement unless the
# test possesses high power at the smallest discrepancy of physical concern.
#
# ## 8.2 Comparing results: $z$ and $t$
#
# When standard uncertainties are known *a priori*, the normal $z$ statistic is
# exact for Gaussian errors. When uncertainties are estimated from small samples
# of sizes $N_1$ and $N_2$ with sample standard deviations $s_1$ and $s_2$,
# fluctuating denominator estimates broaden the tails into Student's $t$
# distribution (Section 5.5). Without assuming equal instrument variances, the
# **Welch two-sample $t$ test** (Welch, 1947) uses
#
# $$ t = \frac{\bar{x}_1 - \bar{x}_2}{\sqrt{s_1^2 / N_1 + s_2^2 / N_2}} , $$
#
# with effective degrees of freedom given by the Welch–Satterthwaite formula
# (identical to Annex G of the GUM for combined standard uncertainties):
#
# $$ \nu_{\mathrm{eff}} = \frac{(s_1^2 / N_1 + s_2^2 / N_2)^2}
#    {\dfrac{(s_1^2 / N_1)^2}{N_1 - 1} + \dfrac{(s_2^2 / N_2)^2}{N_2 - 1}} . $$
#
# ## Inside the Algorithm
#
# Below we implement the Welch–Satterthwaite two-sample $t$ test transparently
# from the sample moments and verify 1-to-1 agreement with
# `scipy.stats.ttest_ind(..., equal_var=False)` on two independent laboratory
# determinations of gravitational acceleration $g$ $(\mathrm{m/s^2})$.
#
# > **Numerical Watch-Outs:**
# > * **Evaluate tail p-values with survival functions (`sf`), not `1 - cdf`:**
# >   In double precision, `1.0 - stats.norm.cdf(8.3)` collapses to `0.0` due to
# >   cancellation near unity, whereas `stats.norm.sf(8.3)` retains full
# >   relative precision $(\approx 5.2\times 10^{-17})$.
# > * **Do not assume equal variances (`equal_var=True`) when $N_1 \ne N_2$:**
# >   Pooling $s_1^2$ and $s_2^2$ weights the larger sample more heavily; if the
# >   *smaller* sample happens to come from the noisier instrument, the pooled
# >   standard error systematically underestimates the true variance of
# >   $\bar{x}_1 - \bar{x}_2$ and inflates Type I false alarms well above $\alpha$.
# > * **Enforce $E_j \ge 5$ in binned $\chi^2$ tests:** Cells with small
# >   expected counts make $(O_j - E_j)^2 / E_j$ strongly non-Gaussian and spoil
# >   the asymptotic $\chi^2_\nu$ calibration; merge adjacent tail bins before
# >   evaluating $\chi^2$.

# %%
def welch_t_scratch(x1, x2):
    """Two-sided Welch t statistic, Welch-Satterthwaite dof, and p-value from scratch."""
    n1, n2 = x1.size, x2.size
    v1 = float(np.var(x1, ddof=1)) / n1
    v2 = float(np.var(x2, ddof=1)) / n2
    se_diff = float(np.sqrt(v1 + v2))
    t_stat = float((np.mean(x1) - np.mean(x2)) / se_diff)
    nu_eff = (v1 + v2) ** 2 / (v1**2 / (n1 - 1) + v2**2 / (n2 - 1))
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=nu_eff))
    return t_stat, nu_eff, p_val, se_diff


g_group_a = np.array([9.79, 9.84, 9.81, 9.77, 9.83])  # gravimeter group A (m/s^2)
g_group_b = np.array([9.86, 9.88, 9.83, 9.90])  # gravimeter group B (m/s^2)

t_sc, nu_sc, p_sc, se_ab = welch_t_scratch(g_group_a, g_group_b)
t_scipy = stats.ttest_ind(g_group_a, g_group_b, equal_var=False)
assert np.isclose(t_sc, float(t_scipy.statistic), rtol=1e-12)
assert np.isclose(nu_sc, float(t_scipy.df), rtol=1e-12)
assert np.isclose(p_sc, float(t_scipy.pvalue), rtol=1e-12)

z_naive = abs(t_sc)
p_naive_z = float(2.0 * stats.norm.sf(z_naive))
assert p_naive_z < p_sc  # normal approximation overstates significance

print(f"difference: {ep.format_result(g_group_a.mean() - g_group_b.mean(), se_ab, 'm/s^2')}")
print(f"treated as normal z : z = {z_naive:.2f}, p = {p_naive_z:.4f}")
print(f"Welch t test        : |t| = {abs(t_sc):.2f}, nu_eff = {nu_sc:.2f}, p = {p_sc:.4f}")

# %% [markdown]
# Treating the small-sample ratio as standard normal yields $p = 0.0029$, nearly
# an order of magnitude smaller than the calibrated Welch p-value $p = 0.0230$,
# because the normal tail ignores the sampling uncertainty of $s_1$ and $s_2$
# estimated from only four and five readings.
#
# ## 8.3 The $\chi^2$ test of a distribution
#
# To test whether $N$ readings follow a proposed distribution, partition the
# axis into $k$ bins and compare observed counts $O_j$ against expected counts
# $E_j$. Under $H_0$,
#
# $$ \chi^2 = \sum_{j=1}^{k} \frac{(O_j - E_j)^2}{E_j} $$
#
# follows approximately a $\chi^2$ distribution with $\nu = k - 1 - c$ degrees
# of freedom: one constraint comes from $\sum_j O_j = N$, and $c$ further
# degrees of freedom are lost when $c$ distribution parameters are fitted to
# the data (with $c = 2$ for a Gaussian with estimated mean and standard deviation),
# provided every bin satisfies $E_j \gtrsim 5$ (Taylor, ch. 12).
#
# Below, $N = 500$ readings are tested against a Gaussian hypothesis: first for
# genuine Gaussian readings, and second for heavy-tailed readings drawn from
# Student's $t_4$ scaled to unit variance. Repeating across $N \in \{100, 200, 500, 1000\}$
# maps the statistical power of the binned test.

# %%
def chi2_normal_test(x_obs, edges_z):
    """8-bin Pearson chi-square normality test using sample mean and standard deviation."""
    m_x, s_x = float(x_obs.mean()), float(x_obs.std(ddof=1))
    edges = m_x + s_x * edges_z
    obs = np.histogram(x_obs, np.concatenate([[-np.inf], edges, [np.inf]]))[0]
    cdf_vals = stats.norm.cdf(np.concatenate([[-np.inf], edges_z, [np.inf]]))
    exp = x_obs.size * np.diff(cdf_vals)
    chi2_val = float(np.sum((obs - exp) ** 2 / exp))
    nu_dof = int(obs.size - 1 - 2)
    return obs, exp, chi2_val, nu_dof, float(stats.chi2.sf(chi2_val, nu_dof))


edges_z = np.array([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
x_norm = rng.normal(0.0, 1.0, 500)
x_t = rng.standard_t(4, 500) / np.sqrt(2.0)  # t_4 scaled to unit variance
for name, x_sample in (("normal readings", x_norm), ("heavy-tailed readings", x_t)):
    O_cnt, E_cnt, c2_val, nu_val, p_val = chi2_normal_test(x_sample, edges_z)
    assert np.all(E_cnt >= 5.0)
    print(f"{name:22s}: chi2 = {c2_val:5.1f} for {nu_val} dof, p = {p_val:.4f}")
    print("   observed:", O_cnt, "\n   expected:", np.round(E_cnt, 1))

print("\nfraction of samples rejected at the 5 % level (1000 samples each)")
print("   N     normal    heavy-tailed")
rej_rates_t = {}
for N_sz in (100, 200, 500, 1000):
    rej_n = float(np.mean([chi2_normal_test(rng.normal(0.0, 1.0, N_sz), edges_z)[4] < 0.05 for _ in range(1000)]))
    rej_t = float(np.mean([chi2_normal_test(rng.standard_t(4, N_sz), edges_z)[4] < 0.05 for _ in range(1000)]))
    rej_rates_t[N_sz] = rej_t
    print(f"{N_sz:5d}     {rej_n:.3f}      {rej_t:.3f}")

assert rej_rates_t[1000] > rej_rates_t[200] > rej_rates_t[100]

# %% [markdown]
# Relative to a Gaussian of matching variance, the $t_4$ sample places excess
# readings near the peak and fewer readings on the shoulders (its extreme
# outliers simultaneously inflate $s$, pulling the $\pm 1.5\,s$ bin boundaries
# outward). While $N = 500$ or $1000$ reliably rejects normality, $N = 100$
# misses heavy tails in roughly two thirds of experiments because binning
# discards intra-bin ordering. Notice also that the false-alarm rate on normal
# data sits slightly above $0.05$ (around $0.06$ to $0.07$ in expectation), because $(\bar{x}, s)$
# were estimated from *unbinned* data rather than by minimising the binned
# multinomial likelihood (the Chernoff–Lehmann effect, where the asymptotic
# null distribution lies slightly above $\chi^2_{k-3}$ asymptotically).
#
# When testing normality on small or moderate unbinned samples $(N \lesssim 200)$,
# dedicated order-statistic tests such as the **Shapiro–Wilk test** (Shapiro
# and Wilk, 1965) achieve substantially higher power than binned $\chi^2$, and
# a normal quantile–quantile plot directly reveals whether deviations stem from
# heavy tails, skewness, or a single outlier.
#
# In regression (Section 11.4), $\chi^2 = \sum_{i=1}^N [y_i - f(x_i; \hat{\boldsymbol{\theta}})]^2 / \sigma_i^2$
# tests model adequacy with $\nu = N - p$ degrees of freedom. Because
# $\langle\chi^2\rangle = \nu$ and $\operatorname{std}(\chi^2) = \sqrt{2\nu}$,
# the reduced statistic $\chi^2_\nu = \chi^2/\nu$ fluctuates by
# $\sqrt{2/\nu}$: a value $\chi^2_\nu = 1.3$ is well within noise at $\nu = 10$
# $(p = 0.22)$ yet decisively rejects the model at $\nu = 200$ $(p = 0.0024)$.

# %%
p_chi_10 = float(stats.chi2.sf(1.3 * 10, 10))
p_chi_200 = float(stats.chi2.sf(1.3 * 200, 200))
assert p_chi_10 > 0.20 and p_chi_200 < 0.005
for nu_d in (10, 50, 200):
    print(f"reduced chi-square 1.3 with {nu_d:3d} dof: p = {stats.chi2.sf(1.3 * nu_d, nu_d):.4f}")

# %% [markdown]
# ## 8.4 The $F$ test
#
# **Comparing two variances.** For independent Gaussian samples of sizes $N_1$
# and $N_2$ sharing the same true variance, the ratio $F = s_1^2 / s_2^2$
# follows Fisher's $F$ distribution with $(N_1 - 1, N_2 - 1)$ degrees of
# freedom, providing a direct test of whether a redesigned sensor reduces noise.
#
# **Nested model selection.** Suppose a baseline linear model with $p_1$
# parameters is nested inside an extended model with $p_2 > p_1$ parameters
# (such as adding $c x^2$ to $a + b x$ in regression). Extra parameters always reduce the
# residual sum of squares $\mathrm{RSS}$; the question is whether the reduction
# exceeds random noise reduction. When measurement uncertainty is estimated
# from the residuals, the variance ratio
#
# $$ F = \frac{(\mathrm{RSS}_1 - \mathrm{RSS}_2) / (p_2 - p_1)}{\mathrm{RSS}_2 / (N - p_2)} $$
#
# follows an $F(p_2 - p_1, N - p_2)$ distribution under $H_0$ (the smaller
# model is exact; Bevington & Robinson, ch. 11.4). Below we apply `ep.general_linear_fit`
# to test for quadratic curvature across ten points on $[0, 1]$.

# %%
def f_test_quadratic(x_pts, y_pts):
    """Nested F test comparing y = a + b x (p1 = 2) against y = a + b x + c x^2 (p2 = 3)."""
    A1 = np.column_stack([np.ones_like(x_pts), x_pts])
    A2 = np.column_stack([np.ones_like(x_pts), x_pts, x_pts**2])
    _, _, rss1, _ = ep.general_linear_fit(A1, y_pts)
    _, _, rss2, dof2 = ep.general_linear_fit(A2, y_pts)
    F_stat = float((rss1 - rss2) / (rss2 / dof2))
    return F_stat, float(stats.f.sf(F_stat, 1, dof2))


xq = np.linspace(0.0, 1.0, 10)
yq = 1.0 + 2.0 * xq + 0.5 * xq**2 + rng.normal(0.0, 0.05, xq.size)
F_obs, p_obs = f_test_quadratic(xq, yq)
print(f"single realisation (c = 0.5): F = {F_obs:.2f}, p = {p_obs:.4f}")

curv = np.linspace(0.0, 1.0, 21)
power_f = []
for c_val in curv:
    ps = [
        f_test_quadratic(xq, 1.0 + 2.0 * xq + c_val * xq**2 + rng.normal(0.0, 0.05, xq.size))[1]
        for _ in range(2000)
    ]
    power_f.append(float(np.mean(np.asarray(ps) < 0.05)))
power_f = np.asarray(power_f)
assert abs(power_f[0] - 0.05) < 0.018
assert power_f[5] < power_f[10] < power_f[15]
print(
    f"power to detect quadratic term: c = 0.00 -> {power_f[0]:.2f}, "
    f"c = 0.25 -> {power_f[5]:.2f}, c = 0.50 -> {power_f[10]:.2f}, c = 0.75 -> {power_f[15]:.2f}"
)

# %% [markdown]
# Why is the power at $c = 0.5$ only about $0.68$ when $c x^2$ shifts the right
# endpoint by $0.50 = 10\,\sigma$? Because the straight-line parameters $(a, b)$
# absorb the linear projection of $x^2$ onto $\{1, x\}$ over $[0, 1]$
# $(x^2 = -\frac{1}{6} + x + [x^2 - x + \frac{1}{6}])$: the orthogonal residual
# component $c(x^2 - x + \frac{1}{6})$ has maximum amplitude $c/6 \approx 0.083$
# at the ends and $-c/12 \approx -0.042$ at the midpoint, comparable to the
# single-point noise $\sigma = 0.05$.
#
# ## 8.5 The linear correlation coefficient
#
# For $N$ paired observations $(x_i, y_i)$, Pearson's sample correlation
# coefficient
#
# $$ r = \frac{\sum_{i=1}^{N} (x_i - \bar{x})(y_i - \bar{y})}
#    {\sqrt{\sum_{i=1}^{N} (x_i - \bar{x})^2 \sum_{i=1}^{N} (y_i - \bar{y})^2}} \in [-1, 1] $$
#
# tests solely for the presence of a linear association. Under bivariate
# independence $(H_0: \rho = 0)$ with Gaussian marginals, the studentised
# transform $t = r\sqrt{(N - 2)/(1 - r^2)}$ follows Student's $t$ distribution
# with $\nu = N - 2$ degrees of freedom (Taylor, ch. 9.4 and Appendix C).

# %%
r_crit_map = {}
for N_cor in (5, 10, 30, 100):
    t_q = float(stats.t.ppf(0.975, N_cor - 2))
    r_crit = float(np.sqrt(t_q**2 / (N_cor - 2 + t_q**2)))
    r_crit_map[N_cor] = r_crit
    print(f"N = {N_cor:3d}: |r| > {r_crit:.3f} needed for two-sided significance at 5 %")

assert r_crit_map[5] > 0.85 and r_crit_map[100] < 0.20

# %% [markdown]
# With $N = 5$ pairs, $|r| = 0.80$ arises purely by chance more than $10\,\%$
# of the time $(r_{\mathrm{crit}} = 0.878)$; with $N = 100$, $|r| = 0.20$ is
# already statistically significant $(r_{\mathrm{crit}} = 0.197)$. Critically,
# $r$ measures *collinearity*, not *metrological agreement* or *model validity*:
# a thermometer that reads $2\,T_{\mathrm{ref}} + 5\,\mathrm{K}$ yields
# $r = 1.000$ despite severe gain and offset errors. Calibration residuals and
# $\chi^2$ test agreement (Chapter 11).
#
# ## 8.6 Many tests at once
#
# Testing a single true null hypothesis at $\alpha = 0.05$ produces a false
# alarm with probability $0.05$. Testing $K = 20$ independent channels raises
# the probability of at least one false alarm to $1 - 0.95^{20} = 0.642$.
# Scanning a 200-channel spectrum for an unpredicted resonance peak, screening
# candidate regressors, or repeating tests mid-run all trigger this
# *look-elsewhere effect*. The **Bonferroni correction** sets the per-test
# threshold to $\alpha_{\mathrm{local}} = \alpha_{\mathrm{global}} / K$
# (with exact threshold $1 - (1 - \alpha_{\mathrm{global}})^{1/K}$ in general), guaranteeing
# $P_{\mathrm{FWER}} \le \alpha_{\mathrm{global}}$. Every publication should
# disclose the total number of hypotheses or channels searched.

# %%
k_tests = np.array([1, 5, 10, 20, 50, 100])
fwer = 1.0 - 0.95**k_tests
assert abs(float(fwer[3]) - (1.0 - 0.95**20)) < 1e-12
print("tests K:            ", "  ".join(f"{int(k):5d}" for k in k_tests))
print("P(>= 1 false alarm):", "  ".join(f"{val:5.2f}" for val in fwer))

# %%
fig, axes = ep.figure(2, 2, height=7.2)

# (a) p-value distribution under H0 and shifted alternatives
ax = axes[0, 0]
bins_p = np.linspace(0.0, 1.0, 41)
for (shift, col) in zip((0.0, 1.5, 3.0), (ep.COLORS["cobalt"], ep.COLORS["cerulean"], ep.COLORS["crimson"])):
    ax.hist(
        p_values[shift],
        bins=bins_p,
        density=True,
        histtype="step",
        lw=1.5,
        color=col,
        label=f"true shift {shift:.1f} $u$",
    )
ax.axvline(0.05, color="0.2", ls="--", lw=1.0)
ax.set_yscale("log")
ax.set_ylim(0.1, 45.0)
ax.set_xlabel("p-value (-)")
ax.set_ylabel("probability density (-)")
ax.legend(loc="upper right")
ep.panel_label(ax, "(a)", x=0.88, y=0.14)

# (b) Binned chi-square normality test on heavy-tailed Student-t4 sample
ax = axes[0, 1]
O_plot, E_plot, _, _, _ = chi2_normal_test(x_t, edges_z)
centres = np.arange(O_plot.size)
ax.bar(centres - 0.2, O_plot, width=0.38, color=ep.COLORS["crimson"], label=r"observed ($t_4$ sample)")
ax.bar(centres + 0.2, E_plot, width=0.38, color=ep.COLORS["sky"], edgecolor=ep.COLORS["cobalt"], lw=0.8, label="expected (Gaussian)")
labels_b = ["$<-1.5$"] + [f"{lo:+.1f}..{hi:+.1f}" for lo, hi in zip(edges_z[:-1], edges_z[1:])] + ["$>+1.5$"]
ax.set_xticks(centres)
ax.set_xticklabels(labels_b, rotation=38, ha="right", fontsize=8.0)
ax.tick_params(axis="x", which="minor", bottom=False, top=False)
ax.set_xlabel("standardized bin interval (units of $s$)")
ax.set_ylabel("count per bin (-)")
ax.set_ylim(0.0, 168.0)
ax.legend(loc="upper left", fontsize=8.3)
ep.panel_label(ax, "(b)", x=0.88)

# (c) Power curve of nested F test for quadratic curvature
ax = axes[1, 0]
ax.plot(curv, power_f, "o-", color=ep.COLORS["cobalt"], ms=4.2, label="Monte Carlo power (2000 trials)")
ax.axhline(0.05, color="0.25", ls=":", lw=1.0, label=r"nominal size $\alpha = 0.05$")
ax.set_xlabel(r"curvature coefficient $c$ in $y = 1 + 2x + cx^2$ (-)")
ax.set_ylabel("power of $F$ test at 5 % level (-)")
ax.set_ylim(0.0, 1.04)
ax.legend(loc="lower right", bbox_to_anchor=(0.98, 0.12), fontsize=8.3)
ep.panel_label(ax, "(c)")

# (d) Exact null density of correlation coefficient r
ax = axes[1, 1]
rr = np.linspace(-0.999, 0.999, 401)
for (N_r, col) in zip((5, 10, 30, 100), ep.palette(4)):
    dens = (1.0 - rr**2) ** ((N_r - 4.0) / 2.0)
    dens /= np.trapezoid(dens, rr) if hasattr(np, "trapezoid") else np.trapz(dens, rr)
    ax.plot(rr, dens, color=col, label=f"$N = {N_r}$")
ax.set_xlabel("correlation coefficient $r$ under $H_0$ (-)")
ax.set_ylabel("probability density (-)")
ax.legend(loc="upper right", fontsize=8.3)
ep.panel_label(ax, "(d)")
plt.show()

# %% [markdown]
# ### How to Read the Figures
#
# * **Panel (a) — Tier 1 p-value calibration and power concentration:** Step
#   histograms over $10^5$ two-sided $z$ tests show a flat unit density on
#   $[0, 1]$ under $H_0$ (at $0.0\,u$ zero shift) and sharp probability pile-up to the
#   left of the dashed $\alpha = 0.05$ threshold under $1.5\,u$ and $3.0\,u$
#   true offsets.
# * **Panel (b) — Tier 2 distributional discrepancy:** Paired bars compare
#   observed bin counts from $N = 500$ unit-variance $t_4$ readings against
#   Gaussian expected counts, showing the characteristic central peak excess and
#   shoulder deficit that drive $\chi^2$ rejection.
# * **Panel (c) — Tier 1 nested-model power curve:** Markers show the empirical
#   fraction of $2000$ synthetic 10-point datasets $(\sigma = 0.05)$ for which
#   the $F(1, 7)$ test detects $c x^2$ at $\alpha = 0.05$, starting cleanly at
#   the dotted $0.05$ false-alarm floor when $c = 0$.
# * **Panel (d) — Exact analytical null densities of Pearson's $r$:** Curves
#   plot $p(r \mid \rho = 0) \propto (1 - r^2)^{(N-4)/2}$ for independent
#   Gaussian pairs, illustrating why large $|r|$ values occur frequently by
#   chance at $N = 5$ or $N = 10$.
#
# ## Summary and Self-Check Questions
#
# * A p-value is the tail probability of observing data at least as extreme as
#   measured *given that $H_0$ holds*; it is never the probability that $H_0$ is
#   true.
# * Non-significance without adequate statistical power does not establish
#   agreement, and statistical significance without a reported effect size does
#   not establish physical importance.
# * Use Student's $t$ (and Welch–Satterthwaite $\nu_{\mathrm{eff}}$ for two
#   samples) whenever uncertainties are estimated from small samples.
# * Pearson's $\chi^2$ tests distributions and weighted fits with
#   $\nu = k - 1 - c$ or $\nu = N - p$ degrees of freedom; $\chi^2_\nu$ has
#   natural standard deviation $\sqrt{2/\nu}$.
# * Nested $F$ tests evaluate whether additional model parameters reduce
#   residual scatter beyond random chance, and Bonferroni thresholds control
#   false alarms across $K$ simultaneous tests.
#
# > **Self-Check Question 1:** Two instruments measure a reference voltage and
# > yield $p = 0.34$ in a Welch $t$ test, with a difference of
# > $0.8 \pm 0.8\,\mathrm{mV}$. Why is it wrong to conclude that the two
# > instruments agree to within $0.1\,\mathrm{mV}$?
# >
# > *Answer:* With a combined standard uncertainty of $0.8\,\mathrm{mV}$, the
# > test has almost zero power to detect a $0.1\,\mathrm{mV}$ offset (and low
# > power even at $1.0\,\mathrm{mV}$ offset). The data are equally compatible with zero
# > offset and with a true offset of $1.5\,\mathrm{mV}$; the confidence interval
# > on the difference quantifies the actual resolution of the comparison.
#
# > **Self-Check Question 2:** Why does a reduced chi-square of
# > $\chi^2_\nu = 1.30$ pass a goodness-of-fit check at $\nu = 10$ $(p = 0.22)$
# > yet fail decisively at $\nu = 200$ $(p = 0.0024)$?
# >
# > *Answer:* Under $H_0$, $\chi^2_\nu$ has mean $1$ and standard deviation
# > $\sqrt{2/\nu}$. At $\nu = 10$, $\sqrt{2/10} \approx 0.45$, so $1.30$ is less
# > than one standard deviation above unity; at $\nu = 200$,
# > $\sqrt{2/200} = 0.10$, so $1.30$ lies three standard deviations into the
# > upper tail.
#
# ## References
#
# * S. S. Shapiro and M. B. Wilk, "An analysis of variance test for normality
#   (complete samples)", *Biometrika* **52**, 591 (1965).
# * B. L. Welch, "The generalization of 'Student's' problem when several
#   different population variances are involved", *Biometrika* **34**, 28
#   (1947).
#
# ## Exercises
#
# [Worked Solutions →](../../solutions/08_solutions.ipynb)
#
# 1. **Comparing instrument precisions via the $F$ test:** Two thermometers are
#    each read independently at $N_1 = N_2 = 12$ steady bath states; the sample
#    standard deviations of their residuals are $s_1 = 0.21\,\mathrm{K}$ and
#    $s_2 = 0.13\,\mathrm{K}$. Test whether the second thermometer is
#    significantly more precise (both one-sided and two-sided at $\alpha = 0.05$ level)
#    and compute the $95\,\%$ confidence interval for the ratio
#    $\sigma_1 / \sigma_2$.
# 2. **Small-sample normality power and heteroscedastic t-test calibration:**
#    (a) Compare the statistical power at $\alpha = 0.05$ of the 8-bin Pearson
#    $\chi^2$ test of Section 8.3 against the Shapiro–Wilk test
#    (`scipy.stats.shapiro`; Shapiro and Wilk, 1965) across
#    $N \in \{40, 80, 150, 300\}$ for heavy-tailed Student $t_4$ readings, while
#    checking Type I error rates on Gaussian data. (b) Simulate two-sample mean
#    comparisons under $H_0$ $(\mu_1 = \mu_2)$ with unequal sample sizes and
#    variances (with $N_1 = 6,\ \sigma_1 = 0.30\,\mathrm{m/s^2}$ and
#    $N_2 = 18,\ \sigma_2 = 0.10\,\mathrm{m/s^2}$ respectively), and compare the actual Type I
#    false-alarm rate of the pooled Student $t$ test (`equal_var=True`) against
#    Welch's $t$ test (`equal_var=False`).
# 3. **Null calibration of the nested $F$ test:** Simulate $10^4$ datasets of
#    $N = 10$ points from the pure straight line $y = 1 + 2x + \varepsilon$
#    $(\varepsilon \sim \mathcal{N}(0, 0.05^2))$ and verify quantitatively that
#    the quadratic $F(1, 7)$ test rejects the linear model at the nominal $5\,\%$
#    rate and produces a uniform p-value distribution on $[0, 1]$.
# 4. **Correlation versus calibration agreement:** A thermometer under test
#    reads $T_{\mathrm{new}} = 1.08\,T_{\mathrm{ref}} + 0.65\,\mathrm{K} + \varepsilon$
#    across $15$ temperatures between $20\,^{\circ}\mathrm{C}$ and
#    $90\,^{\circ}\mathrm{C}$ with $\sigma_\varepsilon = 0.15\,\mathrm{K}$.
#    Simulate the calibration dataset, verify that $r > 0.999$, and demonstrate
#    how paired discrepancy residuals $d_i = T_{\mathrm{new},i} - T_{\mathrm{ref},i}$
#    and a weighted linear fit against $T_{\mathrm{ref}}$ expose both the gain
#    and offset errors.
# 5. **Look-elsewhere effect in a 200-channel peak search:** A spectrometer
#    tests $K = 200$ independent channels for positive peaks at the one-sided
#    $3\sigma$ threshold $(z > 3.0)$. Compute the expected number of false peaks,
#    the probability of seeing at least one false peak, and the local $z$
#    threshold required so that the global false-alarm probability across all
#    $200$ channels equals $1\,\%$; verify by Monte Carlo simulation.

# %% [markdown]
# ***
#
# **Previous:** [7. Estimators and maximum likelihood](07_estimators_and_maximum_likelihood.ipynb) &nbsp;·&nbsp; **Next:** [9. Outliers and the rejection of data](09_outliers_and_data_rejection.ipynb)
