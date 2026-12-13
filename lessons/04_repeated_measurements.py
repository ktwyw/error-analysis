# %% [markdown]
# # 4. Repeated measurements
#
# **Track:** core &nbsp;·&nbsp; **Prerequisites:** Chapters 1 and 3
#
# **Reading:** Taylor, ch. 4, 5.7 and 7 · Bevington & Robinson, ch. 1.3–1.4
# and 4.1–4.2 · Fornasini, ch. 7 and 9.2 · Rouaud, ch. I.E · JCGM 100:2008
# (GUM), clause 4.2 and annex G
#
# The most direct probe of random measurement error is repetition under fixed
# experimental conditions. The empirical scatter of the readings estimates how
# uncertain a single observation is, while their arithmetic mean provides a
# more precise estimate than any single reading. This chapter establishes the
# quantitative laws governing repeated observations and multi-method
# combinations.
#
# ## Learning Objectives
#
# By the end of this chapter, you will be able to:
#
# * **Conceptual:** Derive the $1 / \sqrt{N}$ scaling of the standard error of
#   the mean from Chapter 3 propagation, explain Bessel's $N - 1$ degrees of
#   freedom and Student's $t$ small-sample expansion, and combine Type A
#   scatter with non-averaging Type B floors.
# * **Algorithmic:** Implement cancellation-safe two-pass sample variance and
#   Lagrange-optimal inverse-variance weighted averaging (computing $\bar{x}_w$,
#   $u_{\bar{x}_w}$ and $\chi^2_\nu$ together) from scratch before calling `ep.mean_sem`
#   and `ep.weighted_mean`.
# * **Verification:** Verify the $N^{-1/2}$ decay of the standard error, the
#   $[2(N - 1)]^{-1/2}$ relative uncertainty of $s$, and exact Student $t$
#   interval coverage across 100 000-trial Monte Carlo ensembles.

# %%
from scipy import stats

if (_ip := sys.modules.get("IPython")) is not None and (_sh := _ip.get_ipython()) is not None:
    _sh.run_line_magic("matplotlib", "inline")
    ep.use_style()

rng = np.random.default_rng(3)

# %% [markdown]
# ## Physical Principles of Repeated Measurements
#
# Consider $N$ independent readings $x_1, x_2, \dots, x_N$ of a steady physical
# quantity $\mu_{\text{true}}$, collected under repeatable conditions where
# each observation carries random variance $\sigma^2$ and shared systematic
# offset $b$:
#
# $$ x_i = \mu_{\text{true}} + b + \varepsilon_i, \qquad \langle\varepsilon_i\rangle = 0, \qquad \langle\varepsilon_i\varepsilon_j\rangle = \sigma^2\,\delta_{ij} . $$
#
# ### Notation and Units
#
# | Symbol | Meaning | Units |
# |---|---|---|
# | $N$ | Number of independent repeated readings | dimensionless (-) |
# | $x_i$ | Individual measurement reading $(i = 1, \dots, N)$ | unit of $x$ |
# | $\bar{x}$ | Sample arithmetic mean, $\frac{1}{N}\sum_{i=1}^N x_i$ | unit of $x$ |
# | $\sigma, s$ | True random standard deviation $\sigma$ and sample estimator $s$ | unit of $x$ |
# | $u_{\bar{x}} = s / \sqrt{N}$ | Type A standard uncertainty (standard error) of the mean | unit of $x$ |
# | $\nu = N - 1$ | Statistical degrees of freedom after estimating $\bar{x}$ | dimensionless (-) |
# | $t_{p,\nu}$ | Two-sided Student $t$ quantile at coverage probability $p$ | dimensionless (-) |
# | $w_i = 1 / u_i^2$ | Inverse-variance weight of independent determination $i$ | $(\text{unit of } x)^{-2}$ |
# | $\bar{x}_w, u_{\bar{x}_w}$ | Inverse-variance weighted mean and its standard uncertainty | unit of $x$ |
# | $\chi^2_\nu$ | Reduced chi-square consistency statistic across determinations | dimensionless (-) |
#
# ### 4.1 Mean, sample standard deviation and standard error
#
# Three sample statistics summarise an independent series $x_1, \dots, x_N$:
#
# 1. **Sample mean** (best estimate of the central value):
#
#    $$ \bar{x} = \frac{1}{N}\sum_{i=1}^{N} x_i . $$
#
# 2. **Sample standard deviation** (scatter of *one* reading about the mean):
#
#    $$ s = \sqrt{\frac{1}{N - 1}\sum_{i=1}^{N} (x_i - \bar{x})^2} . $$
#
#    Dividing by $\nu = N - 1$ rather than $N$ (Bessel's correction) makes
#    $s^2$ an unbiased estimator of $\sigma^2$: because $\bar{x}$ minimises
#    $\sum_i (x_i - c)^2$ over all constants $c$, residuals about $\bar{x}$ are
#    systematically slightly smaller than residuals about the unknown mean
#    $\mu$, consuming one degree of freedom $(\sum_i (x_i - \bar{x}) = 0)$.
#
# 3. **Standard error of the mean** (Type A standard uncertainty of $\bar{x}$ from repetition):
#
#    $$ u_{\bar{x}} = \frac{s}{\sqrt{N}} . $$
#
# #### Derivation of the $1 / \sqrt{N}$ factor from Chapter 3
#
# Treating $\bar{x}(x_1, \dots, x_N) = \frac{1}{N}(x_1 + \dots + x_N)$ as a
# derived function of $N$ independent inputs with sensitivity coefficients
# $\partial \bar{x} / \partial x_i = 1 / N$ and identical input variances
# $\sigma^2$, the GUM propagation law of Chapter 3 yields
#
# $$ u_{\bar{x}}^2 = \sum_{i=1}^{N} \left(\frac{1}{N}\right)^{2} \sigma^2 = \frac{\sigma^2}{N} . $$
#
# Notice where statistical independence entered: every off-diagonal covariance
# $\langle\delta x_i\,\delta x_j\rangle$ vanished. When successive samples are
# serially correlated — as in molecular dynamics trajectories or high-rate
# sensor logs — positive cross-covariances survive and $s / \sqrt{N}$
# severely underestimates the true uncertainty of $\bar{x}$
# ([Chapter 17](../part4_advanced/17_correlated_data_and_block_averaging.ipynb)).

# %% [markdown]
# ## Inside the Algorithm
#
# ### Stable two-pass variance and inverse-variance weighted averaging
#
# Before calling `ep.mean_sem` and `ep.weighted_mean`, let us examine how both
# estimators are implemented safely in floating-point arithmetic:
#
# 1. **Two-pass centred sum of squares vs textbook one-pass expansion:**
#    Algebraically, $\sum_{i=1}^N (x_i - \bar{x})^2 = \sum_{i=1}^N x_i^2 - N\bar{x}^2$.
#    In finite-precision IEEE 754 arithmetic, however, when the signal-to-noise
#    ratio is high (where $\sigma / |\bar{x}| \lesssim 10^{-8}$, such as atomic clock
#    frequencies or laser interferometry), squaring $x_i$ first loses all
#    low-order fluctuation bits, and subtracting $N\bar{x}^2$ can return zero
#    or even a negative variance. Always subtract $\bar{x}$ *before* squaring
#    (two-pass centring or Welford's online recurrence; see Chapter 19).
#
# 2. **Inverse-variance weighted mean (Section 4.6):** Given $M$ independent
#    determinations $x_i \pm u_i$ of unequal precision, minimising the variance
#    $\operatorname{var}(\sum_i a_i x_i) = \sum_i a_i^2 u_i^2$ subject to the
#    unbiasedness constraint $\sum_i a_i = 1$ via Lagrange multiplier $\lambda$
#    gives $2 a_i u_i^2 = \lambda$, so $a_i = w_i / \sum_j w_j$ with weights
#    $w_i = 1 / u_i^2$:
#
#    $$ \bar{x}_w = \frac{\sum_{i=1}^M w_i x_i}{\sum_{i=1}^M w_i}, \qquad u_{\bar{x}_w} = \frac{1}{\sqrt{\sum_{i=1}^M w_i}}, \qquad \chi^2_\nu = \frac{1}{M - 1}\sum_{i=1}^M w_i (x_i - \bar{x}_w)^2 . $$
#
# > **Numerical Watch-Outs:**
# > * **Severe floating-point cancellation in $\sum x_i^2 - N\bar{x}^2$:** On a
# >   shifted series $x_i = 10^9 + \delta_i$ with $|\delta_i| \sim 1$, double
# >   precision has only $\approx 15.9$ decimal digits, so $x_i^2 \approx 10^{18}$
# >   truncates $\delta_i^2 \sim 1$ completely. Centring $(x_i - \bar{x})^2$
# >   recovers full precision.
# > * **Zero sample scatter $(s = 0)$:** Identical readings on a coarse digital
# >   instrument give $s = 0$, which never implies $u = 0$; always add Type B
# >   resolution $(\delta / \sqrt{12})$ and calibration uncertainties in
# >   quadrature.
# > * **Blind weighting when $\chi^2_\nu \gg 1$:** Notice that
# >   $u_{\bar{x}_w} = (\sum w_i)^{-1/2}$ depends *only* on the quoted $u_i$,
# >   not on the actual scatter among $x_i$. Two mutually incompatible
# >   measurements $(z = 10)$ still produce a tiny formal $u_{\bar{x}_w}$;
# >   always inspect $\chi^2_\nu$ before accepting a weighted mean.

# %%
def mean_sem_scratch(x) -> tuple[float, float, float]:
    """Cancellation-safe two-pass mean, sample std (ddof=1) and standard error."""
    arr = np.asarray(x, dtype=float)
    mean = float(np.mean(arr))
    dx = arr - mean
    s = float(np.sqrt(np.dot(dx, dx) / (arr.size - 1)))
    return mean, s, float(s / np.sqrt(arr.size))


def weighted_mean_scratch(x, u) -> tuple[float, float, float]:
    """Inverse-variance weighted mean, standard uncertainty and reduced chi-square."""
    x_arr = np.asarray(x, dtype=float)
    u_arr = np.asarray(u, dtype=float)
    w = 1.0 / (u_arr**2)
    w_sum = float(np.sum(w))
    xw = float(np.sum(w * x_arr) / w_sum)
    uw = float(1.0 / np.sqrt(w_sum))
    chi2_red = float(np.sum(w * (x_arr - xw) ** 2) / (x_arr.size - 1))
    return xw, uw, chi2_red


# Demonstrate two-pass precision vs naive one-pass cancellation on 10^9 + small scatter
high_offset = 1.0e9 + np.array([-0.02, -0.01, 0.0, 0.01, 0.02])
_, s_twopass, _ = mean_sem_scratch(high_offset)
var_onepass = float(np.mean(high_offset**2) - np.mean(high_offset) ** 2)
assert abs(s_twopass - np.sqrt(0.00025)) < 1e-6
assert abs(var_onepass - 0.0002) > 1e-4  # naive one-pass collapses to 0.0

# Worked example: ten stopwatch timings of a ball rolling down a ramp (s)
t_ramp = np.array([2.31, 2.27, 2.35, 2.29, 2.33, 2.26, 2.32, 2.30, 2.36, 2.28])
mean, s, sem = ep.mean_sem(t_ramp)
assert np.allclose(mean_sem_scratch(t_ramp), (mean, s, sem), rtol=1e-14)

print(f"mean               = {mean:.4f} s")
print(f"standard deviation = {s:.4f} s   (uncertainty of one reading)")
print(f"standard error     = {sem:.4f} s   (Type A uncertainty of the mean)")
print("Type A result:   t =", ep.format_result(mean, sem, "s"))

# %% [markdown]
# ### 4.2 Seeing the $N^{-1/2}$ law in a synthetic ensemble
#
# The relation $u_{\bar{x}} = \sigma / \sqrt{N}$ predicts the standard
# deviation of sample means across *many independent repetitions of the entire
# experiment of $N$ readings*. Below we simulate $20\,000$ independent experiments
# at each sample size $N$ for a Gaussian process with $\mu = 2.30\ \text{s}$
# and $\sigma = 0.03\ \text{s}$.

# %%
mu, sigma = 2.30, 0.03
n_rep = 20_000

fig, axes = ep.figure(1, 2)
ax = axes[0]
bins = np.linspace(mu - 0.075, mu + 0.075, 85)
pal3 = ep.palette(3)
for (N_val, col) in zip((1, 5, 25), pal3):
    means = rng.normal(mu, sigma, (n_rep, N_val)).mean(axis=1)
    ax.hist(
        means,
        bins=bins,
        density=True,
        histtype="stepfilled",
        alpha=0.42,
        color=col,
        edgecolor=col,
        lw=1.1,
        label=f"$N = {N_val}$",
    )
ax.set_xlabel(r"sample mean $\bar{x}$ of $N$ readings (s)")
ax.set_ylabel(r"probability density (s$^{-1}$)")
ax.set_xlim(mu - 0.075, mu + 0.075)
ax.set_ylim(0.0, 84.0)
ax.legend(loc="upper right")
ep.panel_label(ax, "(a)")

ax = axes[1]
Ns = np.array([1, 2, 3, 5, 10, 20, 50, 100, 200, 500])
spread = np.array([rng.normal(mu, sigma, (n_rep, int(N_val))).mean(axis=1).std(ddof=1) for N_val in Ns])
theory_sem = sigma / np.sqrt(Ns)
assert np.max(np.abs(spread - theory_sem) / theory_sem) < 0.02

ax.loglog(Ns, spread, "o", color=ep.COLORS["cobalt"], label="simulated spread of means")
ax.loglog(Ns, theory_sem, "-", color=ep.COLORS["crimson"], lw=1.4, label=r"exact $\sigma / \sqrt{N}$")
ep.slope_triangle(ax, x0=10.0, y0=0.0052, slope=-0.5, width_decades=0.55, label=r"$N^{-1/2}$", above=False)
ax.set_xlabel(r"number of readings $N$ (-)")
ax.set_ylabel("standard deviation of the mean (s)")
ax.legend(loc="upper right")
ep.panel_label(ax, "(b)", x=0.04, y=0.14)
plt.show()

# %% [markdown]
# ### How to Read Figure 4.1
#
# * **Panel `(a)` (synthetic ensemble histograms):** Empirical probability
#   densities of $\bar{x}$ across $20\,000$ synthetic experiments for $N = 1$
#   (indigo), $N = 5$ (cerulean) and $N = 25$ (crimson). Increasing $N$ by a
#   factor of $25$ narrows the width by a factor of $5$ and raises the peak
#   density fivefold to $\approx 66.5\ \text{s}^{-1}$.
# * **Panel `(b)` (Tier 1 convergence verification on log–log axes):**
#   Empirical standard deviation of $\bar{x}$ (cobalt circles) overlaid on the
#   analytical power law $\sigma / \sqrt{N}$ (crimson line) with an $N^{-1/2}$
#   reference slope triangle. Because precision improves only as $N^{-1/2}$,
#   gaining one extra decimal digit requires $100$ times as many observations;
#   beyond $N \approx 20$, improving the apparatus usually pays far better than
#   collecting thousands of readings.

# %% [markdown]
# ### 4.3 The uncertainty of the uncertainty
#
# Because $s$ is estimated from $N$ finite readings, $s$ itself fluctuates from
# experiment to experiment. For normally distributed readings, Chapter 5 shows
# that $(N - 1)s^2 / \sigma^2 \sim \chi^2_{N-1}$, yielding the asymptotic
# relative standard deviation
#
# $$ \frac{u_s}{s} \approx \frac{1}{\sqrt{2(N - 1)}} . $$
#
# | Sample size $N$ | $3$ | $5$ | $10$ | $20$ | $50$ | $200$ |
# |---|---|---|---|---|---|---|
# | Relative uncertainty $u_s / s$ | $50\ \%$ | $35\ \%$ | $24\ \%$ | $16\ \%$ | $10\ \%$ | $5\ \%$ |
#
# At $N = 10$, the sample standard deviation is known to roughly one quarter of
# its own value — the direct statistical justification for rounding reported
# uncertainties to one or two significant figures (Section 1.5).

# %%
print("  N   simulated u_s/s   1/sqrt(2(N-1))")
for N_val in (3, 5, 10, 20, 50, 200):
    s_values = rng.normal(mu, sigma, (n_rep, N_val)).std(axis=1, ddof=1)
    rel_sim = float(s_values.std(ddof=1) / s_values.mean())
    rel_asy = float(1.0 / np.sqrt(2.0 * (N_val - 1)))
    print(f"{N_val:4d}      {rel_sim:.3f}            {rel_asy:.3f}")
    if N_val >= 10:
        assert abs(rel_sim - rel_asy) / rel_asy < 0.04

# %% [markdown]
# ### 4.4 Small samples and Student's $t$ distribution
#
# If $\sigma$ were known without error, $\bar{x} \pm \sigma / \sqrt{N}$ would
# cover $\mu_{\text{true}}$ in $68.27\ \%$ of experiments and
# $\bar{x} \pm 1.96\,\sigma / \sqrt{N}$ in $95.0\ \%$. Replacing $\sigma$ by a
# noisy small-sample estimate $s$ occasionally produces an unusually small $s$,
# shrinking the interval so that it misses $\mu_{\text{true}}$ too often. For
# Gaussian data, exact coverage probability $p$ is restored by multiplying
# $s / \sqrt{N}$ by Student's $t_{p,\nu}$ quantile with $\nu = N - 1$ degrees
# of freedom (GUM, annex G):
#
# $$ \bar{x} \pm t_{p,\nu}\,\frac{s}{\sqrt{N}} . $$
#
# | Sample size $N$ | $2$ | $3$ | $5$ | $10$ | $20$ | $\infty$ |
# |---|---|---|---|---|---|---|
# | $t_{0.6827,\,N-1}$ (68.3 %) | $1.84$ | $1.32$ | $1.14$ | $1.06$ | $1.03$ | $1.00$ |
# | $t_{0.95,\,N-1}$ (95.0 %) | $12.71$ | $4.30$ | $2.78$ | $2.26$ | $2.09$ | $1.96$ |

# %%
Ns_cov = np.array([2, 3, 4, 5, 7, 10, 15, 20, 30])
cov_plain, cov_t, cov_95_plain, cov_95_t = [], [], [], []
for N_val in Ns_cov:
    x_sim = rng.normal(mu, sigma, (100_000, int(N_val)))
    dev = np.abs(x_sim.mean(axis=1) - mu) / (x_sim.std(axis=1, ddof=1) / np.sqrt(N_val))
    cov_plain.append(float(np.mean(dev < 1.0)))
    cov_t.append(float(np.mean(dev < stats.t.ppf(0.5 + 0.6827 / 2.0, N_val - 1))))
    cov_95_plain.append(float(np.mean(dev < 2.0)))
    cov_95_t.append(float(np.mean(dev < stats.t.ppf(0.975, N_val - 1))))

assert cov_95_plain[1] < 0.86  # N = 3 unexpanded +/- 2 s/sqrt(N) severely under-covers 0.95
assert np.max(np.abs(np.asarray(cov_95_t) - 0.95)) < 0.004
assert np.max(np.abs(np.asarray(cov_t) - 0.6827)) < 0.005

# A constant systematic offset b = +0.02 s does not average away
bias = 0.02
N_run = np.arange(1, 2001)
run = np.cumsum(rng.normal(mu + bias, sigma, N_run.size)) / N_run

fig, axes = ep.figure(1, 2)
ax = axes[0]
ax.plot(Ns_cov, cov_plain, "o-", color=ep.COLORS["cobalt"], label=r"$\bar{x} \pm s/\sqrt{N}$")
ax.plot(Ns_cov, cov_95_plain, "s-", color=ep.COLORS["crimson"], label=r"$\bar{x} \pm 2s/\sqrt{N}$")
ax.plot(Ns_cov, cov_t, "o", mfc="white", mew=1.3, color=ep.COLORS["cobalt"], label=r"Student $t$ (68.3 %)")
ax.plot(Ns_cov, cov_95_t, "s", mfc="white", mew=1.3, color=ep.COLORS["crimson"], label=r"Student $t$ (95.0 %)")
ax.axhline(0.6827, color="#222222", ls=":", lw=1.0)
ax.axhline(0.95, color="#222222", ls=":", lw=1.0)
ax.set_xlabel(r"number of readings $N$ (-)")
ax.set_ylabel("empirical coverage probability (-)")
ax.set_xlim(0.5, 31.5)
ax.set_ylim(0.43, 1.07)
ax.legend(loc="lower right")
ep.panel_label(ax, "(a)", x=0.04, y=0.97)

ax = axes[1]
ax.semilogx(N_run, run, color=ep.COLORS["cobalt"], lw=1.1, label="running mean")
ax.fill_between(
    N_run,
    mu + bias - sigma / np.sqrt(N_run),
    mu + bias + sigma / np.sqrt(N_run),
    color=ep.COLORS["cerulean"],
    alpha=0.25,
    label=r"$\pm \sigma/\sqrt{N}$ band",
)
ax.axhline(mu, color=ep.COLORS["crimson"], lw=1.2, ls="--", label="true value (2.30 s)")
ax.set_xlabel(r"number of readings $N$ (-)")
ax.set_ylabel("running mean (s)")
ax.set_ylim(2.27, 2.375)
ax.legend(loc="upper right")
ep.panel_label(ax, "(b)", x=0.04, y=0.14)
plt.show()

# %% [markdown]
# ### How to Read Figure 4.2
#
# * **Panel `(a)` (Monte Carlo coverage audit across $100\,000$ trials):**
#   Fraction of experiments whose interval captures $\mu_{\text{true}}$. Filled
#   markers show naive normal-multiplier intervals (with $\pm 1\,s/\sqrt{N}$ in
#   cobalt and $\pm 2\,s/\sqrt{N}$ in crimson), which drop to $50\ \%$ at $N = 2$
#   and $82\ \%$ at $N = 3$; open markers apply Student's $t_{p,N-1}$ factor
#   and lie directly on the $0.6827$ and $0.950$ target lines for every $N \ge 2$.
# * **Panel `(b)` (single-realisation biased running mean):** Running average of
#   readings offset by $b = +0.02\ \text{s}$ above $\mu_{\text{true}} = 2.30\ \text{s}$
#   (dashed crimson). The Type A band $\pm \sigma / \sqrt{N}$ (shaded cerulean)
#   collapses onto $2.32\ \text{s}$, leaving the result thirty standard errors
#   away from truth at $N = 2000$.
#
# ### 4.5 Combining Type A scatter with Type B floors
#
# Because $s / \sqrt{N}$ captures only random scatter within the current series,
# a complete combined standard uncertainty adds all independent Type B terms in
# quadrature:
#
# $$ u_c^2 = \underbrace{\frac{s^2}{N}}_{\text{Type A}} + \underbrace{u_{\text{resolution}}^2 + u_{\text{calibration}}^2 + \dots}_{\text{Type B floor}} . $$
#
# For the ten ramp timings of Section 4.1, adding a $0.01\ \text{s}$ digital
# stopwatch resolution and a $0.005\ \text{s}$ calibration uncertainty gives:

# %%
u_A = sem
u_res = 0.01 / np.sqrt(12.0)
u_cal = 0.005
u_total = float(np.sqrt(u_A**2 + u_res**2 + u_cal**2))
assert u_total > max(u_A, u_cal)

print(f"Type A (standard error)  : {u_A:.4f} s")
print(f"Type B (resolution)      : {u_res:.4f} s")
print(f"Type B (calibration)     : {u_cal:.4f} s")
print(f"combined u_c             : {u_total:.4f} s")
print("complete result: t =", ep.format_result(mean, u_total, "s"))

# %% [markdown]
# ### 4.6 Combining results of unequal precision: the weighted mean
#
# Below we combine three independent measurements of a spring constant
# expressed in $\text{N m}^{-1}$ and obtained by static extension, oscillation timing and
# force-transducer calibration, verifying `ep.weighted_mean` against our
# Lagrange derivation and checking mutual consistency via $\chi^2_\nu$.

# %%
k_vals = np.array([24.6, 25.3, 25.05])
u_k = np.array([0.5, 0.4, 0.12])

kw, u_kw, chi2_red = ep.weighted_mean(k_vals, u_k)
assert np.allclose(weighted_mean_scratch(k_vals, u_k), (kw, u_kw, chi2_red), rtol=1e-14)
assert u_kw < float(np.min(u_k))
assert chi2_red < 1.5

print("weighted mean   :", ep.format_result(kw, u_kw, "N/m"), f"   (reduced chi-square = {chi2_red:.2f})")
print("unweighted mean :", ep.format_result(*ep.mean_sem(k_vals)[::2], "N/m"))

# %% [markdown]
# The reduced chi-square $\chi^2_\nu = 0.65$ confirms mutual consistency, and
# the weighted mean $25.04 \pm 0.11\ \text{N m}^{-1}$ appropriately tracks the
# highest-precision determination while improving modestly upon it.
#
# ## Summary and Self-Check Questions
#
# * **Single reading vs mean:** $s$ estimates the random scatter of one
#   reading; $s / \sqrt{N}$ estimates the Type A standard uncertainty of the
#   mean of $N$ *independent* readings.
# * **Precision of $s$:** Because $u_s / s \approx [2(N - 1)]^{-1/2}$, sample
#   uncertainties from $N \sim 10$ readings carry $\approx 24\ \%$ relative
#   uncertainty and merit at most two significant figures.
# * **Small samples $(N \lesssim 10)$:** Expand coverage intervals by Student's
#   $t_{p,N-1}$ to account for fluctuations in $s$.
# * **Type B floor:** $u_c = \sqrt{s^2/N + u_{\text{Type B}}^2}$ approaches
#   $u_{\text{Type B}} > 0$ as $N \to \infty$.
# * **Weighted combinations:** Weight independent consistent determinations by
#   $w_i = 1 / u_i^2$ only after verifying $\chi^2_\nu \approx 1$.
#
# > **Self-Check Question 1:** Why does dividing by $N$ instead of $N - 1$ in
# > the sample variance underestimate $\sigma^2$ on average, especially at
# > $N = 2$ or $N = 3$?
# >
# > *Answer:* For any dataset, $\bar{x}$ is the unique point that minimises the
# > sum of squared deviations $\sum_{i=1}^N (x_i - c)^2$, so
# > $\sum (x_i - \bar{x})^2 = \sum (x_i - \mu)^2 - N(\bar{x} - \mu)^2$ has
# > expectation $N\sigma^2 - N(\sigma^2/N) = (N - 1)\sigma^2$. Dividing by $N$
# > underestimates $\sigma^2$ by a factor of $(N - 1)/N$ (which is $50\ \%$ low at
# > $N = 2$ readings).
#
# > **Self-Check Question 2:** Two laboratories report values of a thermal
# > conductivity: $14.0 \pm 0.1\ \text{W m}^{-1}\ \text{K}^{-1}$ and
# > $15.2 \pm 0.1\ \text{W m}^{-1}\ \text{K}^{-1}$. Blindly feeding both into
# > `ep.weighted_mean` gives $14.600 \pm 0.071\ \text{W m}^{-1}\ \text{K}^{-1}$.
# > Why is reporting $\pm 0.071$ scientifically invalid?
# >
# > *Answer:* The two laboratories disagree by $z = 1.2 / \sqrt{0.02} = 8.49$,
# > giving $\chi^2_\nu = 72 \gg 1$. At least one laboratory suffers from an
# > unmodelled systematic error, yet $u_{\bar{x}_w} = (\sum u_i^{-2})^{-1/2}$
# > ignores the discrepancy between $x_1$ and $x_2$ completely.
#
# > **Self-Check Question 3:** Why must a general-purpose library compute
# > sample variance via centred residuals `dx = x - x.mean()` rather than
# > `np.mean(x**2) - np.mean(x)**2`?
# >
# > *Answer:* When $|\bar{x}| \gg s$ (for instance $|\bar{x}| = 10^9$ with
# > $s = 10^{-2}$ scatter), squaring $x$ requires $22$ significant decimal digits to
# > retain both $\bar{x}^2 = 10^{18}$ and $s^2 = 10^{-4}$, exceeding IEEE
# > 64-bit double precision (about $16$ decimal digits) and destroying $s^2$ by
# > subtractive cancellation.
#
# ## Exercises
#
# [Worked Solutions →](../../solutions/04_solutions.ipynb)
#
# 1. Five calliper readings of a rod length are $12.31$, $12.35$, $12.29$,
#    $12.34$ and $12.32\ \text{mm}$. Report the mean with its Type A standard
#    uncertainty and construct the exact two-sided $95\ \%$ confidence interval
#    using Student's $t$ distribution.
# 2. You have collected $N_1 = 10$ independent readings and wish to halve the
#    Type A standard error. How many *additional* readings are required? If a
#    fixed Type B uncertainty equal to the initial 10-reading standard error
#    is also present, by what percentage does the *combined* standard
#    uncertainty $u_c$ actually decrease after collecting those extra readings?
# 3. Repeat the ensemble study of Section 4.2 replacing the normal generating
#    distribution by a uniform distribution of identical mean $\mu = 2.30\ \text{s}$
#    and standard deviation $\sigma = 0.03\ \text{s}$. Test whether
#    $u_{\bar{x}} = \sigma / \sqrt{N}$ still holds across $N \in [1, 500]$, and
#    quantify how closely the $N = 5$ sample-mean distribution matches a
#    Gaussian density.
# 4. Append a fourth determination $26.9 \pm 0.3\ \text{N m}^{-1}$ to the three
#    spring-constant measurements of Section 4.6. Compute the new weighted
#    mean, formal uncertainty, reduced chi-square $\chi^2_\nu$ and tail probability $p$,
#    and compare with the PDG Birge-ratio scale inflation $\sqrt{\chi^2_\nu}$
#    and leave-one-out diagnostics.

# %% [markdown]
# ***
#
# **Previous:** [3. Propagation of uncertainty](03_propagation_of_uncertainty.ipynb) &nbsp;·&nbsp; **Next:** [5. Probability distributions and the central limit theorem](../part2_probability_statistics/05_probability_distributions.ipynb)
