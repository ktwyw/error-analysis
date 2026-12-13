# %% [markdown]
# # 7. Estimators and maximum likelihood
#
# **Track:** advanced &nbsp;·&nbsp; **Prerequisites:** Chapters 4 and 5, some calculus
#
# **Reading:** Taylor, ch. 5.5 and 7 · Bevington & Robinson, ch. 4.1 and 10 ·
# Fornasini, ch. 7.3 · Rouaud, ch. IV · Cowan, *Statistical Data Analysis*,
# ch. 5 and 6
#
# Every number extracted from data — a mean, a standard deviation, a decay
# lifetime, or a slope — is an **estimator**: a rule that maps noisy
# measurements into a numerical value for an unknown physical parameter.
# Different rules applied to the same dataset give different answers, so we
# need quantitative criteria for judging estimators and a systematic principle
# for constructing efficient ones.
#
# ## Learning Objectives
#
# By the end of this chapter, you will be able to:
# * **Conceptual:** Distinguish estimator bias, variance, and mean-square
#   error, explain why $s^2$ is unbiased while $s$ has expectation
#   $c_4(N)\sigma$, and state the principle of maximum likelihood and the
#   Cramér–Rao variance bound.
# * **Algorithmic:** Implement finite-sample bias corrections, method-of-moments
#   and extreme-value estimators, log-likelihood evaluation, and root-bracketed
#   $\Delta\ln L = 1/2$ profile likelihood intervals transparently in NumPy and
#   SciPy.
# * **Verification:** Verify analytical bias, variance, and mean-square-error
#   formulas against Monte Carlo ensembles, and compare tail miss rates of
#   symmetric curvature intervals against asymmetric likelihood intervals.
#
# ## Physical Principles and Statistical Foundations
#
# In an experiment, $N$ readings $\boldsymbol{x} = (x_1, \dots, x_N)$ are drawn
# from a physical data-generating process governed by a probability density
# $p(x; \theta)$ that depends on a true parameter $\theta$ (such as the mean
# lifetime $\tau$ of an unstable nuclear or atomic state, or the upper edge $a$
# of a bounded detector interval). An estimator $\hat{\theta}(\boldsymbol{x})$
# is a function of the random sample and therefore possesses its own sampling
# distribution across repetitions of the experiment:
#
# $$ b(\hat{\theta}) = \langle \hat{\theta} \rangle - \theta, \qquad
#    \operatorname{var}(\hat{\theta}) = \bigl\langle (\hat{\theta} - \langle\hat{\theta}\rangle)^2 \bigr\rangle, \qquad
#    \mathrm{MSE}(\hat{\theta}) = \bigl\langle (\hat{\theta} - \theta)^2 \bigr\rangle = \operatorname{var}(\hat{\theta}) + b(\hat{\theta})^2 . $$
#
# For independent readings, the joint density evaluated at the observed data
# and viewed as a function of $\theta$ defines the likelihood $L(\theta)$ and
# log-likelihood $\ln L(\theta)$:
#
# $$ L(\theta) = \prod_{i=1}^{N} p(x_i; \theta), \qquad
#    \ln L(\theta) = \sum_{i=1}^{N} \ln p(x_i; \theta) . $$
#
# Under regularity conditions (differentiable density whose support does not
# depend on $\theta$ directly), any unbiased estimator satisfies the Cramér–Rao lower
# bound
#
# $$ \operatorname{var}(\hat{\theta}) \ge \frac{1}{I(\theta)}, \qquad
#    I(\theta) = \left\langle -\frac{\partial^2 \ln L(\theta)}{\partial \theta^2} \right\rangle , $$
#
# where $I(\theta)$ is the Fisher information of the sample of $N$ readings.
#
# | Symbol | Meaning | Units |
# |---|---|---|
# | $x_i,\ t_i$ | Individual measurement or observed decay time | $[x]$ or $\mathrm{s}$ |
# | $\theta,\ \hat{\theta}$ | True physical parameter and estimator computed from data | $[\theta]$ |
# | $b(\hat{\theta})$ | Estimator bias $\langle\hat{\theta}\rangle - \theta$ | $[\theta]$ |
# | $\mathrm{MSE}(\hat{\theta})$ | Mean-square error $\operatorname{var}(\hat{\theta}) + b^2$ | $[\theta]^2$ |
# | $c_4(N)$ | Gaussian sample standard-deviation expectation factor $\langle s\rangle / \sigma$ | $-$ |
# | $a$ | Upper boundary of a uniform distribution on $[0, a]$ | $[x]$ |
# | $\tau,\ \lambda$ | Mean decay lifetime and reciprocal decay rate $\lambda = 1/\tau$ | $\mathrm{s},\ \mathrm{s}^{-1}$ |
# | $L(\theta),\ \ln L(\theta)$ | Likelihood and log-likelihood of parameter $\theta$ | $[x]^{-N},\ -$ |

# %%
from scipy import optimize, special

if (_ip := sys.modules.get("IPython")) is not None and (_sh := _ip.get_ipython()) is not None:
    _sh.run_line_magic("matplotlib", "inline")
    ep.use_style()

rng = np.random.default_rng(107)

# %% [markdown]
# ## 7.1 Bias, variance and mean-square error
#
# An estimator $\hat{\theta}$ computed from random data is itself a random
# variable, with a distribution over imagined repetitions of the experiment.
# Its quality is described by
#
# * the **bias** $b = \langle\hat{\theta}\rangle - \theta$, a systematic error of
#   the estimation rule;
# * the **variance** $\operatorname{var}(\hat{\theta})$, its squared statistical
#   uncertainty;
# * the **mean-square error**
#   $\mathrm{MSE} = \langle(\hat{\theta} - \theta)^2\rangle = \operatorname{var}(\hat{\theta}) + b^2$,
#   which combines both contributions.
#
# An estimator is **consistent** if it converges in probability to $\theta$ as
# $N \to \infty$; when both bias and variance vanish with $N$, consistency is
# assured.
#
# **The variance and the standard deviation.** For $N$ independent readings
# with mean $\mu$ and variance $\sigma^2$,
#
# $$ \Bigl\langle\sum_{i=1}^{N} (x_i - \bar{x})^2\Bigr\rangle = (N - 1)\,\sigma^2 , $$
#
# because $\sum (x_i - \bar{x})^2 = \sum (x_i - \mu)^2 - N(\bar{x} - \mu)^2$ and
# the last term has expectation $N\cdot\sigma^2/N = \sigma^2$. Dividing by
# $N - 1$ makes $s^2$ an unbiased estimator of $\sigma^2$. Its square root is
# *not* unbiased for $\sigma$, because the square root is strictly concave
# — Jensen's inequality implies $\langle\sqrt{s^2}\rangle < \sqrt{\langle s^2\rangle} = \sigma$ —
# for normal data $\langle s\rangle = c_4(N)\,\sigma$, with
#
# $$ c_4(N) = \sqrt{\frac{2}{N - 1}}\;\frac{\Gamma(N/2)}{\Gamma\bigl((N - 1)/2\bigr)} \approx 1 - \frac{1}{4N} . $$
#
# One teaching guide suggests dividing the sum of squares by $N - 1.5$ instead
# of $N - 1$ before taking the square root for small samples. This approximates
# the $1/c_4(N)$ correction closely from about five readings upwards, and
# slightly less well for two or three readings.

# %%
def c4(n_obs):
    """Exact bias factor <s_N> / sigma for N independent Gaussian readings."""
    return np.sqrt(2.0 / (n_obs - 1.0)) * np.exp(
        special.gammaln(0.5 * n_obs) - special.gammaln(0.5 * (n_obs - 1.0))
    )


print("  N    <s>/sigma (simulated)   c4(N)   implied by dividing by N - 1.5")
for N in (2, 3, 5, 10, 30):
    s_sim = rng.normal(0.0, 1.0, (200_000, N)).std(axis=1, ddof=1)
    c4_exact = float(c4(N))
    c4_approx = float(np.sqrt((N - 1.5) / (N - 1.0)))
    assert abs(float(s_sim.mean()) - c4_exact) < 5e-3
    print(f"{N:3d}          {s_sim.mean():.4f}           {c4_exact:.4f}       {c4_approx:.4f}")

# %% [markdown]
# The downward bias of $s$ is about $6\,\%$ for five readings, much smaller than
# its statistical uncertainty (about $35\,\%$, Section 4.3); for a single small
# dataset it is therefore usually neglected. It becomes important when many
# small samples are averaged together, as in industrial statistical quality
# control charts, where $\bar{s}/c_4(N)$ is the standard unbiased estimate.
#
# **Dividing by $N$ or by $N - 1$?** Dividing the sum of squares by $N$ biases
# the variance estimate downwards, yet reduces its sampling variance. Because
# $(x_i - \bar{x})$ follows a $\chi^2_{N-1}$ sum of squares for Gaussian data,
# $\operatorname{var}\bigl(\sum (x_i - \bar{x})^2\bigr) = 2(N - 1)\sigma^4$,
# and the mean-square error of $\hat{\sigma}_d^2 = \sum (x_i - \bar{x})^2 / d$
# is actually minimised at divisor $d = N + 1$. Unbiasedness is a convenient
# convention rather than an absolute requirement: what matters physically is
# how close the estimate lies to the true value.

# %%
N_var, sigma2 = 5, 1.0
x_var = rng.normal(0.0, 1.0, (400_000, N_var))
ss = ((x_var - x_var.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
rmse_by_d = {}
print("divisor   bias of the variance estimate    root-mean-square error")
for d in (N_var - 1, N_var, N_var + 1):
    v = ss / d
    bias_d = float(v.mean() - sigma2)
    rmse_d = float(np.sqrt(np.mean((v - sigma2) ** 2)))
    rmse_by_d[d] = rmse_d
    print(f"  {d}             {bias_d:+.4f}                      {rmse_d:.4f}")

# Verify exact Gaussian RMSE ordering: d = N + 1 < d = N < d = N - 1
assert rmse_by_d[N_var + 1] < rmse_by_d[N_var] < rmse_by_d[N_var - 1]
exact_rmse_np1 = np.sqrt(2.0 / (N_var + 1.0)) * sigma2
assert abs(rmse_by_d[N_var + 1] - exact_rmse_np1) < 5e-3

# %% [markdown]
# ## 7.2 Not all estimators are equally good
#
# **Mean or median?** Both estimate the centre of a symmetric distribution.
# For normal data the median scatters more: its asymptotic variance is
# $\pi\sigma^2 / (2N)$, larger by the factor $\pi/2 \approx 1.571$ than
# $\sigma^2 / N$, so the median discards roughly one third of the effective
# sample size. For distributions with heavier tails the comparison reverses
# (Chapter 9).
#
# **A sharp contrast: the width of a uniform distribution.** Suppose readings
# are uniformly distributed between $0$ and an unknown upper limit $a$ — for
# instance, arrival phases relative to an unsynchronised trigger or arrival
# positions along a linear sensor segment. The *method of moments* equates the
# sample mean $\bar{x}$ to the theoretical mean $a/2$, giving
# $\hat{a}_{\mathrm{MM}} = 2\bar{x}$ with standard deviation
# $a / \sqrt{3N}$. A second estimator takes the largest reading, rescaled to
# remove its finite-sample bias:
# $\hat{a}_{\max} = \frac{N + 1}{N}\max_i x_i$, which has exact standard
# deviation $a / \sqrt{N(N + 2)} \approx a / N$. Both estimators are unbiased.

# %%
a_true = 1.0
print("  N    std of 2*mean     std of (N+1)/N*max    ratio")
Ns = np.array([2, 5, 10, 20, 50, 100, 200])
sd_mm, sd_max = [], []
for N in Ns:
    x_uni = rng.uniform(0.0, a_true, (100_000, int(N)))
    a_mm = 2.0 * x_uni.mean(axis=1)
    a_mx = (N + 1.0) / N * x_uni.max(axis=1)
    sd_mm.append(float(a_mm.std(ddof=1)))
    sd_max.append(float(a_mx.std(ddof=1)))
    print(f"{int(N):4d}      {sd_mm[-1]:.4f}            {sd_max[-1]:.4f}          {sd_mm[-1] / sd_max[-1]:5.1f}")

sd_mm = np.asarray(sd_mm)
sd_max = np.asarray(sd_max)
assert np.allclose(sd_mm, a_true / np.sqrt(3.0 * Ns), rtol=0.02)
assert np.allclose(sd_max, a_true / np.sqrt(Ns * (Ns + 2.0)), rtol=0.02)

# %% [markdown]
# The uncertainty of $2\bar{x}$ decays as $N^{-1/2}$, whereas that of the
# bias-corrected maximum decays as $N^{-1}$. At $N = 100$ readings the second
# estimator is nearly six times more precise, equivalent to collecting $33$
# times as many readings with the method of moments. The largest reading
# carries almost all the information about the upper boundary $a$; averaging
# dilutes that edge information with interior readings. Notice that the faster
# $N^{-1}$ rate does not violate the $N^{-1/2}$ Cramér–Rao scaling because the
# support $[0, a]$ depends on the parameter $a$, breaking the differentiability
# hypothesis of the Cramér–Rao bound.
#
# ## 7.3 The principle of maximum likelihood
#
# Given independent readings $x_1, \dots, x_N$ from $p(x; \theta)$, the
# **maximum-likelihood estimate** (MLE) $\hat{\theta}$ is the parameter value
# that maximises $L(\theta)$, or equivalently $\ln L(\theta)$. Under standard
# regularity conditions the MLE is consistent, invariant under smooth
# reparametrisations $\phi = g(\theta)$ so that $\hat{\phi} = g(\hat{\theta})$,
# and asymptotically normal with variance attaining the Cramér–Rao lower bound
# $1 / I(\theta)$.
#
# **Three foundational reductions.**
#
# *Normal readings with a common $\sigma$.* Here
# $\ln L(\mu) = -\sum (x_i - \mu)^2 / (2\sigma^2) + \text{const}$. Setting
# $\partial \ln L / \partial \mu = 0$ yields $\hat{\mu} = \bar{x}$: the
# arithmetic mean is the maximum-likelihood estimator for Gaussian noise
# (Taylor, ch. 5.5).
#
# *Normal readings with unequal uncertainties $\sigma_i$.* Here
# $\ln L(\mu) = -\sum (x_i - \mu)^2 / (2\sigma_i^2) + \text{const}$, which is
# maximised by the inverse-variance weighted mean with weights $w_i = 1/\sigma_i^2$
# (Section 4.6).
#
# *Data $y_i$ with normal errors around a model $f(x_i; \boldsymbol{\theta})$.*
# Here $\ln L(\boldsymbol{\theta}) = -\frac{1}{2}\sum [y_i - f(x_i; \boldsymbol{\theta})]^2 / \sigma_i^2 + \text{const} = -\frac{1}{2}\chi^2(\boldsymbol{\theta}) + \text{const}$.
# Maximising the likelihood is identical to minimising $\chi^2$: **weighted
# least squares is maximum likelihood under independent Gaussian errors.**
# When errors are non-Gaussian — small Poisson counts, heavy-tailed outliers,
# or asymmetric detector responses — least squares loses optimality and the
# exact log-likelihood should be maximised directly (Chapter 15).
#
# For the uniform distribution on $[0, a]$ of Section 7.2, $L(a) = a^{-N}$ for
# $a \ge \max_i x_i$ and $0$ for $a < \max_i x_i$. Because $a^{-N}$ decreases
# strictly for $a \ge \max_i x_i$, the likelihood peaks at the boundary
# $\hat{a}_{\mathrm{ML}} = \max_i x_i$: maximum likelihood automatically finds
# the $O(N^{-1})$ estimator, biased only by the factor $N/(N + 1)$ in
# expectation.
#
# ## 7.4 Uncertainty from the likelihood
#
# Expanding $\ln L(\theta)$ in a Taylor series around its maximum $\hat{\theta}$
# where $\partial \ln L / \partial \theta|_{\hat{\theta}} = 0$ gives the
# local quadratic approximation
#
# $$ \ln L(\theta) \approx \ln L_{\max} - \frac{(\theta - \hat{\theta})^2}{2\sigma_{\hat{\theta}}^2},
#    \qquad \frac{1}{\sigma_{\hat{\theta}}^2} = -\left.\frac{\partial^2 \ln L}{\partial \theta^2}\right|_{\hat{\theta}} . $$
#
# This expansion yields two practical routes to an uncertainty statement:
#
# 1. **Observed curvature interval:** $\hat{\theta} \pm \sigma_{\hat{\theta}}$
#    from the second derivative at the peak.
# 2. **Likelihood-ratio interval:** the set of parameter values satisfying
#    $\ln L(\theta) \ge \ln L_{\max} - \Delta$, with $\Delta = \frac{1}{2}$
#    for a $68.3\,\%$ $(1\sigma)$ interval and
#    $\Delta = \frac{1}{2}(1.960)^2 \approx 1.921$ for a $95\,\%$ interval.
#
# When $\ln L(\theta)$ is an exact parabola the two definitions coincide. For
# small samples $\ln L(\theta)$ is skewed, and the likelihood-ratio interval
# adapts asymmetrically while remaining strictly invariant under monotone
# parameter transformations $\lambda = 1/\tau$.
#
# ## Inside the Algorithm
#
# Consider $N$ exponential decay times $t_1, \dots, t_N$ (in seconds) drawn from
# $p(t; \tau) = \tau^{-1} e^{-t/\tau}$. The log-likelihood and its derivatives
# are
#
# $$ \ln L(\tau) = -N\ln\tau - \frac{1}{\tau}\sum_{i=1}^{N} t_i, \qquad
#    \frac{\partial \ln L}{\partial \tau} = -\frac{N}{\tau} + \frac{\sum t_i}{\tau^2}, \qquad
#    -\left.\frac{\partial^2 \ln L}{\partial \tau^2}\right|_{\hat{\tau}} = \frac{N}{\hat{\tau}^2} , $$
#
# so $\hat{\tau} = \bar{t}$ and the curvature standard uncertainty is
# $\sigma_{\hat{\tau}} = \hat{\tau} / \sqrt{N}$. To find the asymmetric
# $\Delta\ln L = 1/2$ interval $[\tau_{\mathrm{lo}}, \tau_{\mathrm{hi}}]$, we
# solve $g(\tau) = \ln L(\tau) - [\ln L(\hat{\tau}) - \Delta] = 0$ on the two
# monotone branches $(0, \hat{\tau})$ and $(\hat{\tau}, \infty)$ using Brent's
# root-bracketing algorithm (`scipy.optimize.brentq`).
#
# > **Numerical Watch-Outs:**
# > * **Work in log-likelihood, never raw products:** Multiplying $N = 200$
# >   densities of magnitude $10^{-3}$ underflows IEEE-754 double precision
# >   $(\approx 10^{-308})$, whereas $\ln L(\tau) = \sum \ln p(t_i; \tau)$
# >   remains well-scaled for any sample size.
# > * **Use `gammaln` for factorial and Gamma ratios:** Computing $c_4(N)$ via
# >   `special.gamma(N / 2)` overflows for $N > 343$; differencing
# >   `special.gammaln` before exponentiating is accurate for arbitrarily
# >   large $N$.
# > * **Bracket away from boundary singularities:** Because
# >   $\lim_{\tau \to 0^+} \ln L(\tau) = -\infty$ and
# >   $\lim_{\tau \to \infty} \ln L(\tau) = -\infty$, expand the upper bracket
# >   geometrically until $g(\tau_{\mathrm{upper}}) < 0$ rather than assuming a
# >   fixed multiple of $\hat{\tau}$ suffices for $N = 1$ or $N = 2$.

# %%
tau_true = 2.0  # true mean lifetime (s)
t5 = rng.exponential(tau_true, 5)
tau_hat = float(t5.mean())


def lnL_exp(tau, t_obs):
    """Vectorised log-likelihood ln L(tau) for exponential decay times t_obs (s)."""
    tau_arr = np.asarray(tau, dtype=float)[..., None]
    return np.sum(-np.log(tau_arr) - t_obs / tau_arr, axis=-1)


def likelihood_interval_exp(t_obs, delta=0.5):
    """Exact profile-likelihood interval ln L(tau) >= ln L(tau_hat) - delta via Brent bracketing."""
    th = float(np.mean(t_obs))
    target = float(lnL_exp(th, t_obs)) - float(delta)

    def g(tau_val):
        return float(lnL_exp(tau_val, t_obs)) - target

    lo_bracket = 1e-4 * th
    while g(lo_bracket) > 0.0:
        lo_bracket *= 0.1
    hi_bracket = 4.0 * th
    while g(hi_bracket) > 0.0:
        hi_bracket *= 2.0
    return float(optimize.brentq(g, lo_bracket, th)), float(optimize.brentq(g, th, hi_bracket))


lo, hi = likelihood_interval_exp(t5, delta=0.5)
u_curv = tau_hat / np.sqrt(t5.size)
assert lo < tau_hat < hi
assert (hi - tau_hat) > (tau_hat - lo)  # right-skewed likelihood for small N

print("sorted decay times (s):", np.round(np.sort(t5), 2))
print(
    f"MLE tau_hat = {ep.format_result(tau_hat, u_curv, 's')} (curvature);  "
    f"Delta ln L = 1/2 interval: [{lo:.2f}, {hi:.2f}] s "
    f"(-{tau_hat - lo:.2f} / +{hi - tau_hat:.2f} s)"
)

# Monte Carlo coverage and one-sided tail miss rates across N
print("\n         tau_hat +/- tau_hat/sqrt(N)          Delta ln L = 1/2 interval")
print("  N    coverage  true above  true below    coverage  true above  true below")
cov_rows = []
for N in (2, 3, 5, 10, 30, 100):
    t_mc = rng.exponential(tau_true, (40_000, N))
    th_mc = t_mc.mean(axis=1)
    above_curv = float(np.mean(tau_true > th_mc + th_mc / np.sqrt(N)))
    below_curv = float(np.mean(tau_true < th_mc - th_mc / np.sqrt(N)))
    # tau_true lies inside Delta ln L = 1/2 interval iff ln L(tau_true) >= ln L(th_mc) - 1/2
    inside_lr = -N * np.log(tau_true) - t_mc.sum(axis=1) / tau_true >= -N * np.log(th_mc) - N - 0.5
    above_lr = float(np.mean(~inside_lr & (tau_true > th_mc)))
    below_lr = float(np.mean(~inside_lr & (tau_true < th_mc)))
    cov_rows.append((N, above_curv, below_curv, above_lr, below_lr))
    print(
        f"{N:4d}    {1.0 - above_curv - below_curv:.3f}     {above_curv:.3f}       {below_curv:.3f}       "
        f"{1.0 - above_lr - below_lr:.3f}     {above_lr:.3f}       {below_lr:.3f}"
    )

# Verify asymptotic convergence to nominal 68.27% coverage and 15.87% balanced tails at N = 100
_, a_c100, b_c100, a_l100, b_l100 = cov_rows[-1]
assert abs((1.0 - a_l100 - b_l100) - 0.6827) < 0.015
assert abs(a_l100 - b_l100) < 0.025
# Verify small-sample asymmetry diagnosis at N = 5: likelihood interval balances tails far better
_, a_c5, b_c5, a_l5, b_l5 = cov_rows[2]
assert abs(a_l5 - b_l5) < 0.4 * abs(a_c5 - b_c5)

# %% [markdown]
# The likelihood interval extends further above $\hat{\tau}$ than below it,
# because five short decay times still leave significant probability for a
# longer mean lifetime, whereas very short lifetimes are strongly penalised by
# $-t/\tau$. Both intervals cover $\tau_{\mathrm{true}}$ in roughly $68\,\%$ of
# experiments, yet their failure modes differ markedly. At small $N$ the
# symmetric curvature interval almost never misses on the high side
# $(\tau_{\mathrm{true}} < \hat{\tau} - \hat{\tau}/\sqrt{N})$ and misses on the
# low side $(\tau_{\mathrm{true}} > \hat{\tau} + \hat{\tau}/\sqrt{N})$ in a
# quarter to a third of experiments, systematically understating how long the
# lifetime may be. The $\Delta\ln L = 1/2$ interval balances its upper and
# lower miss rates close to the nominal $15.9\,\%$ each, and also transforms
# identically into the reciprocal interval $[1/\tau_{\mathrm{hi}}, 1/\tau_{\mathrm{lo}}]$
# for the decay rate $\lambda = 1/\tau$.

# %%
fig, axes = ep.figure(2, 2, height=7.2)
pal3 = ep.palette(3)

# (a) Sampling distribution of sample standard deviation s for N = 3, 5, 20
ax = axes[0, 0]
bins_s = np.linspace(0.0, 2.6, 66)
for (N_plot, col) in zip((3, 5, 20), (ep.COLORS["crimson"], ep.COLORS["cobalt"], ep.COLORS["cerulean"])):
    s_draw = rng.normal(0.0, 1.0, (200_000, N_plot)).std(axis=1, ddof=1)
    ax.hist(s_draw, bins=bins_s, density=True, histtype="step", lw=1.5, color=col, label=f"$N = {N_plot}$")
    ax.axvline(s_draw.mean(), color=col, ls="--", lw=1.0)
ax.axvline(1.0, color="0.2", lw=1.0, label=r"true $\sigma = 1$")
ax.set_xlabel(r"sample standard deviation $s/\sigma$ (-)")
ax.set_ylabel("probability density (-)")
ax.legend(loc="upper right")
ep.panel_label(ax, "(a)")

# (b) Log-log precision scaling of uniform-width estimators
ax = axes[0, 1]
ax.loglog(Ns, sd_mm, "o-", color=ep.COLORS["cobalt"], label=r"$2\bar{x}$ (method of moments)")
ax.loglog(Ns, sd_max, "s-", color=ep.COLORS["crimson"], label=r"$\frac{N+1}{N}\max x_i$")
ax.loglog(Ns, a_true / np.sqrt(3.0 * Ns), ":", color=ep.COLORS["cobalt"], lw=1.1)
ax.loglog(Ns, a_true / np.sqrt(Ns * (Ns + 2.0)), ":", color=ep.COLORS["crimson"], lw=1.1)
ep.slope_triangle(ax, x0=22.0, y0=0.16, slope=-0.5, width_decades=0.45, label=r"$N^{-1/2}$", above=True)
ep.slope_triangle(ax, x0=22.0, y0=0.028, slope=-1.0, width_decades=0.45, label=r"$N^{-1}$", above=False)
ax.set_xlabel("number of readings $N$ (-)")
ax.set_ylabel("estimator std. dev. (units of $a$)")
ax.legend(loc="lower left")
ep.panel_label(ax, "(b)", x=0.88)

# (c) Log-likelihood curves for exponential lifetime (5 vs 50 decays)
ax = axes[1, 0]
tt = np.linspace(0.3, 12.0, 600)
ax.plot(tt, lnL_exp(tt, t5) - lnL_exp(tau_hat, t5), color=ep.COLORS["cobalt"], label=r"$\ln L$, $N = 5$ decays")
ax.plot(
    tt,
    -((tt - tau_hat) ** 2) / (2.0 * tau_hat**2 / 5.0),
    ":",
    color=ep.COLORS["cobalt"],
    lw=1.3,
    label="quadratic curvature approx.",
)
t50 = rng.exponential(tau_true, 50)
ax.plot(
    tt,
    lnL_exp(tt, t50) - lnL_exp(t50.mean(), t50),
    color=ep.COLORS["crimson"],
    label=r"$\ln L$, $N = 50$ decays",
)
ax.axhline(-0.5, color="0.25", ls="--", lw=1.0)
ax.text(8.1, -0.36, r"$\Delta\ln L = -1/2$", fontsize=8.5, color="0.2")
ax.set_ylim(-3.0, 0.32)
ax.set_xlim(0.0, 12.0)
ax.set_xlabel(r"mean lifetime $\tau$ (s)")
ax.set_ylabel(r"$\ln L(\tau) - \ln L_{\max}$ (-)")
ax.legend(loc="lower right", fontsize=8.2)
ep.panel_label(ax, "(c)", x=0.88)

# (d) One-sided miss rates of symmetric vs profile-likelihood 68.3% intervals
ax = axes[1, 1]
Nc = [r[0] for r in cov_rows]
ax.semilogx(
    Nc,
    [r[1] for r in cov_rows],
    "o-",
    color=ep.COLORS["crimson"],
    label="curvature: interval below true",
)
ax.semilogx(
    Nc,
    [r[2] for r in cov_rows],
    "o--",
    color=ep.COLORS["crimson"],
    mfc="white",
    label="curvature: interval above true",
)
ax.semilogx(
    Nc,
    [r[3] for r in cov_rows],
    "s-",
    color=ep.COLORS["cobalt"],
    label=r"$\Delta\ln L$: interval below true",
)
ax.semilogx(
    Nc,
    [r[4] for r in cov_rows],
    "s--",
    color=ep.COLORS["cobalt"],
    mfc="white",
    label=r"$\Delta\ln L$: interval above true",
)
ax.axhline(0.1587, color="0.25", ls=":", lw=1.0)
ax.set_xlabel("number of decays $N$ (-)")
ax.set_ylabel("one-sided miss fraction (-)")
ax.set_ylim(0.0, 0.44)
ax.legend(loc="upper right", fontsize=8.0)
ep.panel_label(ax, "(d)", x=0.05, y=0.95)
plt.show()

# %% [markdown]
# ### How to Read the Figures
#
# * **Panel (a) — Tier 1 Monte Carlo verification against exact $c_4(N)$ theory:**
#   Step histograms show $2\times 10^5$ simulated Gaussian sample standard
#   deviations $s/\sigma$ for $N = 3, 5, 20$. Vertical dashed lines mark each
#   empirical mean $\langle s\rangle/\sigma$, which sits below the solid black
#   reference $\sigma = 1$ by the exact factor $c_4(N)$ and converges towards
#   $1$ as $N$ grows.
# * **Panel (b) — Tier 1 scaling comparison on $[0, a]$:** Markers show the
#   empirical standard deviations of $\hat{a}_{\mathrm{MM}} = 2\bar{x}$ and
#   $\hat{a}_{\max} = \frac{N+1}{N}\max_i x_i$ across $10^5$ uniform replicates;
#   dotted curves show the exact closed forms $a/\sqrt{3N}$ and
#   $a/\sqrt{N(N+2)}$, confirmed by the $N^{-1/2}$ and $N^{-1}$ power-law slope
#   triangles.
# * **Panel (c) — Profile log-likelihood vs quadratic curvature:** Solid curves
#   show $\ln L(\tau) - \ln L_{\max}$ for single synthetic decay datasets of
#   $N = 5$ and $N = 50$ readings $(\tau_{\mathrm{true}} = 2.0\,\mathrm{s})$;
#   the dotted parabola is the local second-derivative approximation at $N = 5$,
#   and intersections with the dashed horizontal line $\Delta\ln L = -1/2$
#   define the $68.3\,\%$ likelihood-ratio intervals.
# * **Panel (d) — Tier 1 interval tail-calibration audit:** Curves show the
#   fraction of $4\times 10^4$ simulated experiments in which the entire
#   $68.3\,\%$ interval falls below (solid lines, filled markers) or above
#   (dashed lines, open markers) $\tau_{\mathrm{true}}$, compared against the
#   balanced Gaussian target $0.1587$ (dotted line).
#
# ## Summary and Self-Check Questions
#
# * Judge an estimator by its bias $b$ and variance, or jointly by its
#   mean-square error $\mathrm{MSE} = \operatorname{var}(\hat{\theta}) + b^2$.
# * For normal readings, $s^2$ with divisor $N - 1$ is unbiased for $\sigma^2$,
#   whereas $s$ underestimates $\sigma$ by the factor $c_4(N) \approx 1 - 1/(4N)$
#   and divisor $N + 1$ minimises the MSE of $\hat{\sigma}^2$.
# * Heuristic estimators can waste large fractions of the Fisher information;
#   maximum likelihood constructs asymptotically optimal estimators
#   systematically.
# * The sample mean, inverse-variance weighted mean, and $\chi^2$ least squares
#   are all exact maximum-likelihood estimators under Gaussian noise.
# * Parameter uncertainties follow from the observed curvature
#   $(-\partial^2\ln L/\partial\theta^2)^{-1/2}$ or, with better small-sample
#   tail balance and reparametrisation invariance, from $\Delta\ln L = 1/2$.
#
# > **Self-Check Question 1:** Why is the $\Delta\ln L = 1/2$ interval
# > invariant when transforming from lifetime $\tau$ to decay rate
# > $\lambda = 1/\tau$, whereas the curvature interval
# > $\hat{\tau} \pm \sigma_{\hat{\tau}}$ is not?
# >
# > *Answer:* The log-likelihood is evaluated pointwise without multiplying by
# > a Jacobian density factor, so $\ln L_{\mathrm{rate}}(\lambda) = \ln L_{\mathrm{time}}(1/\lambda)$.
# > Every threshold crossing $\ln L = \ln L_{\max} - 1/2$ therefore maps
# > directly to $\lambda = 1/\tau$. By contrast, the curvature interval
# > linearises $\ln L$ in a specific coordinate; because $\lambda = 1/\tau$ is
# > nonlinear, a symmetric interval in $\tau$ maps to an asymmetric interval in
# > $\lambda$ whose midpoint is not $1/\hat{\tau}$.
#
# > **Self-Check Question 2:** Why was the bias-corrected maximum
# > $\hat{a}_{\max} = \frac{N+1}{N}\max_i x_i$ able to achieve variance scaling
# > as $O(N^{-2})$, faster than the usual $O(N^{-1})$ Cramér–Rao rate?
# >
# > *Answer:* The Cramér–Rao derivation differentiates under the integral sign
# > $\int_0^a p(x; a)\,\mathrm{d}x = 1$. When the integration boundary itself
# > depends on the unknown parameter $a$, Leibniz's rule introduces an extra
# > boundary term that invalidates the standard Fisher-information inequality.
#
# ## References
#
# * G. Cowan, *Statistical Data Analysis* (Oxford University Press, 1998).
# * F. James, *Statistical Methods in Experimental Physics*, 2nd ed. (World
#   Scientific, 2006).
#
# ## Exercises
#
# [Worked Solutions →](../../solutions/07_solutions.ipynb)
#
# 1. **Minimum-MSE variance divisor:** Derive the analytical mean-square error
#    of $\hat{\sigma}_d^2 = \sum_{i=1}^{N}(x_i - \bar{x})^2 / d$ for $N$ normal
#    readings using $\operatorname{var}(\chi^2_\nu) = 2\nu$, prove that it is
#    minimised at $d = N + 1$, and verify the exact MSE curve by Monte Carlo
#    simulation across $d \in \{2, 3, \dots, 9\}$ for $N = 5$.
# 2. **Poisson maximum likelihood:** Derive the maximum-likelihood estimate of
#    the Poisson mean $\mu$ from $N$ independent count observations
#    $n_1, \dots, n_N$ (and for a single count $n$ as well), obtain its uncertainty from
#    the curvature of $\ln L(\mu)$, and compare the curvature interval with the
#    $\Delta\ln L = 1/2$ likelihood interval numerically for a single observed
#    count $n = 4$.
# 3. **Joint Gaussian MLE bias:** For $N$ normal readings with both $\mu$ and
#    $\sigma^2$ unknown, maximise $\ln L(\mu, \sigma^2)$ to obtain
#    $\hat{\sigma}_{\mathrm{ML}}^2$, determine its exact finite-sample bias, and
#    verify both the maximum and the bias numerically across $N \in \{3, 5, 10, 30\}$.
# 4. **Midrange estimator on a shifted uniform interval:** Given $N$ independent
#    readings from a uniform distribution on $[\theta, \theta + 1]$, construct
#    the midrange estimator $\hat{\theta}_{\mathrm{mid}} = \frac{1}{2}(\min_i x_i + \max_i x_i - 1)$,
#    verify that it is unbiased, and compare its standard deviation scaling across
#    $N \in \{5, 10, 20, 50, 100\}$ against the moment estimator
#    $\hat{\theta}_{\mathrm{MM}} = \bar{x} - \frac{1}{2}$.
# 5. **Reparametrisation invariance of likelihood intervals:** Compute the
#    $\Delta\ln L = 1/2$ likelihood interval directly in decay-rate space
#    $\lambda = 1/\tau$ $(\mathrm{s}^{-1})$ for the five decay times `t5` of
#    Section 7.4, verify to machine precision that its endpoints equal
#    $[1/\tau_{\mathrm{hi}}, 1/\tau_{\mathrm{lo}}]$, and show quantitatively how
#    the symmetric curvature interval $\hat{\lambda} \pm \sigma_{\hat{\lambda}}$
#    disagrees with the reciprocal of $\hat{\tau} \pm \sigma_{\hat{\tau}}$.

# %% [markdown]
# ***
#
# **Previous:** [6. Counting statistics](06_counting_statistics.ipynb) &nbsp;·&nbsp; **Next:** [8. Hypothesis tests and goodness of fit](08_hypothesis_tests.ipynb)
