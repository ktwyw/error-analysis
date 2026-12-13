# %% [markdown]
# # 15. Fitting counts: maximum likelihood
#
# **Track:** advanced &nbsp;·&nbsp; **Prerequisites:** Chapters 6, 7 and 14
#
# **Reading:** Bevington & Robinson, ch. 10 · Rouaud, ch. IV.B · Cowan, *Statistical Data Analysis*, ch. 6–7 · James, *Statistical Methods in Experimental Physics*, ch. 9
#
# Weighted least squares is maximum likelihood only when observations carry
# *Gaussian* errors of *known* standard deviation (Section 7.3). Event
# histograms and low-count spectra violate both assumptions simultaneously:
# bin counts follow the discrete Poisson distribution, and the variance of bin
# $i$ equals the unknown expected count $\mu_i(\mathbf{p})$ being fitted. The
# two common least-squares approximations—setting $\sigma_i^2 = n_i$ from the
# data (Neyman's $\chi^2$ objective) or $\sigma_i^2 = \mu_i(\mathbf{p})$ from the model
# (Pearson's $\chi^2$ objective)—introduce systematic parameter biases that persist even
# in histograms with many bins. This chapter quantifies those biases, shows how
# the Baker–Cousins Poisson likelihood-ratio statistic removes them, analyses
# goodness-of-fit testing in the low-count regime, and formulates unbinned
# maximum likelihood for individual event times in a truncated observation
# window.
#
# ## Learning Objectives
#
# By the end of this chapter, you will be able to:
# - **Conceptual:** Explain why Neyman and Pearson $\chi^2$ objectives bias fitted histogram levels by approximately $-1$ and $+1/2$ count per bin respectively, and distinguish parameter estimation from goodness-of-fit calibration in sparse histograms.
# - **Algorithmic:** Implement Poisson maximum-likelihood fitting via signed Baker–Cousins deviance residuals, Fisher-information covariance matrices, and truncated-window unbinned log-likelihoods in NumPy and SciPy.
# - **Verification:** Quantitatively verify constant-level and peak-plus-background biases across $2000$ Monte Carlo histograms, exact Poisson bin moments for $\chi^2_\lambda$ and Pearson's statistic, and $\Delta\ln L = 1/2$ interval coverage for truncated exponential decays.
#
# ## Physical Principles of Counting Likelihoods
#
# Consider a histogram of $k$ independent bins recording non-negative integer
# counts $\mathbf{n} = (n_1, \dots, n_k)$ whose expected values under a
# physical model are $\mu_i(\mathbf{p}) > 0$. Because events arrive
# independently in non-overlapping intervals, the joint probability of
# observing $\mathbf{n}$ is the product of Poisson probabilities,
#
# $$ L(\mathbf{p}) = \prod_{i=1}^{k} \frac{\mu_i(\mathbf{p})^{n_i}\,e^{-\mu_i(\mathbf{p})}}{\Gamma(n_i + 1)} , $$
#
# where $\Gamma(n_i + 1) = 1 \cdot 2 \cdots n_i$ for integer $n_i \ge 1$ and
# $\Gamma(1) = 1$. Following Cash (1979) and Baker and Cousins (1984), dividing
# $L(\mathbf{p})$ by the saturated likelihood $L_{\mathrm{sat}}$ achieved at
# $\mu_i = n_i$ defines the **Poisson likelihood-ratio deviance**
#
# $$ \chi^2_\lambda(\mathbf{p}) = -2\ln\frac{L(\mathbf{p})}{L_{\mathrm{sat}}} = 2\sum_{i=1}^{k} \left[ \mu_i(\mathbf{p}) - n_i + n_i \ln\frac{n_i}{\mu_i(\mathbf{p})} \right] , $$
#
# with the continuous limit $0 \ln(0/\mu_i) = 0$ so an empty bin $(n_i = 0)$
# contributes $2\mu_i(\mathbf{p})$. Because $\ln L_{\mathrm{sat}}$ does not
# depend on $\mathbf{p}$, minimising $\chi^2_\lambda(\mathbf{p})$ yields the
# exact Poisson maximum-likelihood estimator $\hat{\mathbf{p}}$, while
# asymptotically approaching the $\chi^2_{k - m}$ distribution for large
# $\mu_i$.
#
# When $N_{\mathrm{ev}}$ individual event coordinates $t_1, \dots, t_{N_{\mathrm{ev}}}$
# are recorded directly without binning inside an instrumental acceptance
# window $t_{\min} < t < t_{\max}$, the normalised single-event density for an
# exponential decay of lifetime $\tau$ is
#
# $$ p(t; \tau) = \frac{\tau^{-1}\,e^{-t/\tau}}{e^{-t_{\min}/\tau} - e^{-t_{\max}/\tau}} , \qquad t_{\min} < t < t_{\max} , $$
#
# and the unbinned negative log-likelihood is
# $-\ln L(\tau) = -\sum_{j=1}^{N_{\mathrm{ev}}} \ln p(t_j; \tau)$.
#
# | Symbol | Meaning | Units |
# |---|---|---|
# | $n_i, \mu_i(\mathbf{p})$ | Observed integer count and model expectation in bin $i$ | counts |
# | $B, S$ | Flat background count density and integrated Gaussian signal yield | counts/bin, counts |
# | $x_0, w$ | Gaussian signal centroid and standard width | channel |
# | $\chi^2_{\mathrm{N}}, \chi^2_{\mathrm{P}}, \chi^2_\lambda$ | Neyman, Pearson, and Baker–Cousins Poisson deviance statistics | (-) |
# | $d_i(\mathbf{p})$ | Signed deviance residual with $\sum_i d_i^2 = \chi^2_\lambda$ | (-) |
# | $I_{ab}(\mathbf{p})$ | Poisson Fisher information matrix $\sum_i \mu_i^{-1}(\partial\mu_i/\partial p_a)(\partial\mu_i/\partial p_b)$ | $[p_a]^{-1}[p_b]^{-1}$ |
# | $t_j, \tau$ | Recorded decay timestamp and true mean lifetime | s |
# | $t_{\min}, t_{\max}$ | Dead-time lower cutoff and recording-window upper cutoff | s |

# %%
from scipy import optimize, stats

rng = np.random.default_rng(115)

# %% [markdown]
# ## Inside the Algorithm: Deviance Residuals and Fisher Information
#
# ### 15.1 Constant-level closed forms and signed deviance mapping
#
# Compare the three histogram objectives on the simplest model, a constant
# expected level $\mu_i = \mu$ across $k$ bins:
#
# - **Neyman's $\chi^2$**, $\chi^2_{\mathrm{N}}(\mu) = \sum_i (n_i - \mu)^2 / \max(n_i, 1)$: differentiating with respect to $\mu$ sets $\hat{\mu}_{\mathrm{N}} = k / \sum_i [\max(n_i, 1)]^{-1}$, the **harmonic mean** of the modified counts (biased downward by $\approx -1$ count/bin for $\mu \gg 1$ counts).
# - **Pearson's $\chi^2$**, $\chi^2_{\mathrm{P}}(\mu) = \sum_i (n_i - \mu)^2 / \mu$: differentiating with respect to $\mu$ sets $1 - k^{-1}\sum_i n_i^2 / \mu^2 = 0$, giving $\hat{\mu}_{\mathrm{P}} = \sqrt{k^{-1}\sum_i n_i^2}$, the **root-mean-square** count (biased upward by $\approx +1/2$ count/bin because $\mathrm{E}[n^2] = \mu^2 + \mu$, so $\sqrt{\mu^2 + \mu} \approx \mu + 1/2$ counts).
# - **Poisson deviance $\chi^2_\lambda(\mu)$**: differentiating $2\sum_i [\mu - n_i + n_i\ln(n_i/\mu)]$ gives $\sum_i (1 - n_i/\mu) = 0$, so $\hat{\mu}_{\mathrm{ML}} = k^{-1}\sum_i n_i$, the exact **arithmetic mean** (unbiased for every $\mu > 0$ level).
#
# For general nonlinear models $\mu_i(\mathbf{p})$, any Levenberg–Marquardt
# least-squares solver (`scipy.optimize.least_squares`) can minimise
# $\chi^2_\lambda(\mathbf{p})$ directly by supplying the vector of **signed
# deviance residuals**
#
# $$ d_i(\mathbf{p}) = \operatorname{sign}\bigl(n_i - \mu_i(\mathbf{p})\bigr)\,\sqrt{2\left[\mu_i(\mathbf{p}) - n_i + n_i\ln\frac{n_i}{\mu_i(\mathbf{p})}\right]} , $$
#
# since $\sum_{i=1}^{k} d_i(\mathbf{p})^2 = \chi^2_\lambda(\mathbf{p})$ and near
# $\mu_i \approx n_i$ a Taylor expansion gives $d_i \approx (n_i - \mu_i)/\sqrt{\mu_i}$.
# At $\hat{\mathbf{p}}$, the asymptotic covariance matrix equals the inverse of
# the Poisson **Fisher information matrix**
# $I_{ab}(\hat{\mathbf{p}}) = \sum_{i=1}^{k} \mu_i(\hat{\mathbf{p}})^{-1}\,(\partial\mu_i/\partial p_a)(\partial\mu_i/\partial p_b)$.
#
# > **Numerical Watch-Outs:**
# > - **Safe zero-count evaluation $(n_i = 0)$:** Never evaluate `n * np.log(n / m)` directly when `n` contains zeros, because `0 * (-inf)` produces `NaN` in IEEE 754 floating point. Guard the logarithm argument with `np.where(n > 0, n, 1.0)` inside `np.where(n > 0, ..., 0.0)`.
# > - **Positivity of $\mu_i(\mathbf{p})$ during trial steps:** Unconstrained Levenberg–Marquardt steps can probe negative background parameters where $\ln\mu_i$ is undefined. Floor $\mu_i$ at a small positive threshold such as $10^{-12}$ inside the residual evaluation (or use `bounds=(0, np.inf)` with `method="trf"`), and guard radicands with `np.maximum(d, 0.0)` against $10^{-16}$ round-off near $n_i = \mu_i$.
# > - **Pearson variable-weight pitfall:** Minimising $\sum_i (n_i - \mu_i)^2 / \mu_i$ is *not* equivalent to iteratively reweighting with frozen weights: $\partial(1/\mu_i)/\partial\mathbf{p}$ contributes an extra negative gradient term that pulls $\hat{\mu}_i$ upward toward larger model variance.

# %%
mus = np.array([1, 2, 3, 5, 10, 20, 50, 100])
bias = {"Neyman": [], "Pearson": [], "likelihood": []}
for mu in mus:
    n_mat = rng.poisson(mu, (20000, 20))  # 20000 synthetic histograms of 20 bins
    bias["Neyman"].append(float(np.mean(20.0 / np.sum(1.0 / np.maximum(n_mat, 1), axis=1)) - mu))
    bias["Pearson"].append(float(np.mean(np.sqrt(np.mean(n_mat**2, axis=1))) - mu))
    bias["likelihood"].append(float(np.mean(n_mat.mean(axis=1)) - mu))

print("true level   bias of the fitted level (counts per bin)")
print("             Neyman   Pearson   likelihood")
for i, mu in enumerate(mus):
    print(f"   {mu:4d}      {bias['Neyman'][i]:+6.2f}    {bias['Pearson'][i]:+6.2f}     {bias['likelihood'][i]:+6.3f}")

assert -1.10 < bias["Neyman"][-1] < -0.85, "Large-mu Neyman bias must approach -1 count/bin"
assert 0.40 < bias["Pearson"][-1] < 0.58, "Large-mu Pearson bias must approach +0.5 count/bin"
assert max(abs(v) for v in bias["likelihood"]) < 0.08, "Poisson ML constant level must be unbiased"

# %% [markdown]
# Across moderate and high count rates, Neyman's $\chi^2$ underestimates the
# level by roughly $1$ count per bin and Pearson's $\chi^2$ overestimates it by
# roughly $0.5$ count per bin, *regardless of how large $\mu$ becomes*. Although
# the fractional bias scales as $1/\mu$, the statistical standard uncertainty
# of a $k$ bin histogram scales as $\sqrt{\mu/k}$: at $\mu = 100$ across
# $k = 20$ bins, $\sigma_{\hat{\mu}} = \sqrt{100/20} \approx 2.24$ counts, so
# Neyman's bias remains nearly half a standard uncertainty (and exceeds one full
# standard uncertainty once $k > 100$ bins). At $\mu = 1$, Neyman's bias flips
# positive solely because empty bins were assigned the ad-hoc weight
# $\sigma_i^2 = 1$. The Poisson maximum-likelihood estimator is unbiased at all
# count levels.
#
# ### Peak-plus-background spectrum benchmark
#
# Next we test all three estimators on $2000$ synthetic 40-bin spectra
# containing a Gaussian signal of $S = 120$ integrated events centred at
# $x_0 = 20.3$ channel (width $w = 2.0$ channel) on a sparse flat background of
# $B = 3.0$ counts per bin, integrating the exact normal bin probability over
# each unit bin $[x_i, x_{i+1}]$.

# %%
edges = np.arange(0, 41, dtype=float)


def mu_model(p):
    B, S, x0, w = p  # background per bin, integrated signal events, centre, width
    w_safe = max(float(w), 1e-6)
    return B + S * np.diff(stats.norm.cdf(edges, x0, w_safe))


p_true = np.array([3.0, 120.0, 20.3, 2.0])
pnames = ["background B", "peak events S", "centre x0", "width w"]


def residuals(kind, n_obs):
    if kind == "Neyman":
        return lambda p: (n_obs - mu_model(p)) / np.sqrt(np.maximum(n_obs, 1.0))
    if kind == "Pearson":
        return lambda p: (n_obs - mu_model(p)) / np.sqrt(np.maximum(mu_model(p), 1e-9))

    def deviance(p):
        m = np.maximum(mu_model(p), 1e-12)
        n_pos = np.where(n_obs > 0, n_obs, 1.0)
        d = 2.0 * (m - n_obs + np.where(n_obs > 0, n_obs * np.log(n_pos / m), 0.0))
        return np.sign(n_obs - m) * np.sqrt(np.maximum(d, 0.0))

    return deviance


def fisher_cov(p):
    m = np.maximum(mu_model(p), 1e-12)
    J = np.empty((m.size, p.size))
    for k in range(p.size):
        h = 1e-5 * max(1.0, abs(p[k]))
        dp = np.zeros(p.size)
        dp[k] = h
        J[:, k] = (mu_model(p + dp) - mu_model(p - dp)) / (2.0 * h)
    return np.linalg.inv(J.T @ (J / m[:, None]))


kinds = ["Neyman", "Pearson", "likelihood"]
est = {k: [] for k in kinds}
inside = []
gof = {"Pearson at ML": [], "chi2_lambda": []}
for i in range(2000):
    n_hist = rng.poisson(mu_model(p_true))
    if i == 0:
        n_example = n_hist
    for k in kinds:
        r_fn = residuals(k, n_hist)
        p_hat = optimize.least_squares(r_fn, p_true, method="lm").x
        est[k].append(p_hat)
        if k == "likelihood":
            inside.append(np.abs(p_hat - p_true) < np.sqrt(np.diag(fisher_cov(p_hat))))
            m_hat = mu_model(p_hat)
            gof["Pearson at ML"].append(float(np.sum((n_hist - m_hat) ** 2 / m_hat)))
            gof["chi2_lambda"].append(float(np.sum(r_fn(p_hat) ** 2)))

print("mean relative bias over 2000 histograms:")
print("                  " + "  ".join(f"{nm:>14s}" for nm in pnames))
rel_biases = {}
for k in kinds:
    arr = np.array(est[k])
    rel_biases[k] = (arr.mean(axis=0) - p_true) / p_true
    print(f"   {k:12s}  " + "  ".join(f"{b:+14.1%}" for b in rel_biases[k]))
sd_ml = np.array(est["likelihood"]).std(axis=0)
cov_ml = np.mean(inside, axis=0)
print(
    "   (scatter of the likelihood estimates: "
    + ", ".join(f"{v / t:.0%}" for v, t in zip(sd_ml, p_true))
    + " of the true values)"
)
print("likelihood fit, fraction within +/- 1 sigma: " + ", ".join(f"{c:.2f}" for c in cov_ml))

assert rel_biases["Neyman"][0] < -0.20, "Neyman fit must strongly underestimate sparse background B"
assert rel_biases["Pearson"][0] > 0.10, "Pearson fit must overestimate sparse background B"
assert np.all(np.abs(rel_biases["likelihood"]) < 0.02), "Poisson ML must be unbiased across all four parameters"
assert np.all((cov_ml > 0.63) & (cov_ml < 0.73)), "Fisher-information 1-sigma intervals must cover ~68%"

# %% [markdown]
# Both $\chi^2$ approximations recover the high-count peak core reasonably well
# yet bias the sparse background severely: Neyman's fit by roughly $-30\,\%$
# (with $-0.9$ count/bin) and Pearson's fit by roughly $+15\,\%$ (with $+0.45$ count/bin).
# Because the statistical scatter of $B$ in a single 40-bin spectrum is only
# $\approx 0.3$ count/bin, these systematic biases amount to $3\sigma$ and
# $1.5\sigma$ errors that leave no obvious warning sign in a single visual plot.
# Any derived quantity sensitive to the baseline—such as signal-to-background
# ratio or detection limit—inherits the bias directly. The Poisson likelihood
# fit is unbiased to within Monte Carlo noise, and its Fisher-information
# standard uncertainties achieve nominal $68\,\%$ coverage on all four
# parameters.
#
# ## 15.2 Goodness of fit with few counts per bin
#
# Once $\hat{\mathbf{p}}$ has been obtained by Poisson maximum likelihood, one
# still needs a goodness-of-fit test. Asymptotically for large $\mu_i$, both
# $\chi^2_\lambda(\hat{\mathbf{p}})$ and Pearson's statistic evaluated at the
# maximum-likelihood model, $\chi^2_{\mathrm{P}}(\hat{\mathbf{p}}) = \sum_i [n_i - \mu_i(\hat{\mathbf{p}})]^2 / \mu_i(\hat{\mathbf{p}})$,
# follow $\chi^2_\nu$ with $\nu = k - m$ degrees of freedom (where each degree
# of freedom has mean $1$ and variance 2). In the sparse regime
# $\mu_i \sim 1$ – $10$, however, their exact single-bin Poisson moments diverge
# from $(1, 2)$: for known $\mu$, a single bin's Pearson term $(n - \mu)^2/\mu$
# has exact mean $1$ and exact variance $2 + 1/\mu$, whereas the deviance term
# $2[\mu - n + n\ln(n/\mu)]$ has an elevated mean exceeding $1$ around
# $\mu \in [0.8, 10]$. We compute both exact Poisson moments below and compare
# the empirical $5\,\%$ rejection rates on our $2000$ fitted spectra $(\nu = 36)$.

# %%
mu_grid = np.logspace(-1, 2, 60)
moments = {"Pearson": [], "lambda": []}
for mu in mu_grid:
    n_vals = np.arange(0, int(mu + 15.0 * np.sqrt(mu) + 35))
    w_pmf = stats.poisson.pmf(n_vals, mu)
    n_pos = np.where(n_vals > 0, n_vals, 1.0)
    dev = 2.0 * (mu - n_vals + np.where(n_vals > 0, n_vals * np.log(n_pos / mu), 0.0))
    pea = (n_vals - mu) ** 2 / mu
    m_dev = float(np.sum(w_pmf * dev))
    v_dev = float(np.sum(w_pmf * dev**2) - m_dev**2)
    m_pea = float(np.sum(w_pmf * pea))
    v_pea = float(np.sum(w_pmf * pea**2) - m_pea**2)
    moments["lambda"].append((m_dev, v_dev))
    moments["Pearson"].append((m_pea, v_pea))
moments = {k: np.array(v) for k, v in moments.items()}

for mu_probe in (0.3, 1.0, 3.0, 10.0):
    j = int(np.argmin(np.abs(mu_grid - mu_probe)))
    print(
        f"mu = {mu_grid[j]:5.2f}:  chi2_lambda term mean {moments['lambda'][j, 0]:.3f}, var {moments['lambda'][j, 1]:.2f};"
        f"   Pearson term mean {moments['Pearson'][j, 0]:.3f}, var {moments['Pearson'][j, 1]:.2f}"
    )

assert np.allclose(moments["Pearson"][:, 0], 1.0, atol=1e-6)
assert np.allclose(moments["Pearson"][:, 1], 2.0 + 1.0 / mu_grid, atol=1e-5)

dof = edges.size - 1 - 4
crit = float(stats.chi2.ppf(0.95, dof))
rej_rates = {}
for k, vals in gof.items():
    arr = np.array(vals)
    rej_rates[k] = float(np.mean(arr > crit))
    print(
        f"{k:14s} at ML minimum: mean {arr.mean():.1f} (dof {dof}), "
        f"rejected at nominal 5 % level in {rej_rates[k]:.1%}"
    )

assert rej_rates["chi2_lambda"] > 0.08, "Unadjusted chi2_lambda over-rejects sparse correct models"
assert abs(rej_rates["Pearson at ML"] - 0.05) < 0.025, "Pearson evaluated at ML remains near nominal 5% size"

# %% [markdown]
# For bins with $\mu \in [1, 10]$, each bin contributes up to $\approx 1.15$ on
# average to $\chi^2_\lambda$, shifting the summed statistic upward across $30+$
# background bins so that a nominal $5\,\%$ tabular $\chi^2_{36}$ test rejects
# true models roughly twice as often as intended $(\approx 11\,\%)$. Evaluating
# Pearson's statistic *at the unbiased maximum-likelihood fit* preserves unit
# per-bin expectation and stays close to the nominal $5\,\%$ false-rejection
# rate. Even better, in computational work one can calibrate the exact finite-sample
# p-value of $\chi^2_\lambda(\hat{\mathbf{p}})$ via a **parametric bootstrap**
# (Exercise 4): simulate synthetic histograms from $\mu_i(\hat{\mathbf{p}})$,
# refit each by Poisson maximum likelihood, and compare the observed deviance
# against its simulated null distribution.
#
# ## 15.3 Unbinned maximum likelihood in a truncated acceptance window
#
# When individual event timestamps are available, binning is unnecessary and
# discards sub-bin resolution. Unbinned maximum likelihood also accommodates
# instrumental acceptance cuts cleanly. Suppose an unstable nuclear or molecular
# state with true lifetime $\tau = 2.0\text{ s}$ can be recorded only inside the
# window $[t_{\min}, t_{\max}] = [0.5, 4.0]\text{ s}$ due to detector dead time
# below $t_{\min}$ and acquisition gate closure at $t_{\max}$. Minimising the
# renormalised negative log-likelihood
#
# $$ -\ln L(\tau) = N_{\mathrm{ev}} \ln\left[\tau\,\bigl(e^{-t_{\min}/\tau} - e^{-t_{\max}/\tau}\bigr)\right] + \frac{1}{\tau}\sum_{j=1}^{N_{\mathrm{ev}}} t_j $$
#
# accounts for both the lower dead-time cutoff and the missing upper tail
# $t > t_{\max}$. Below we simulate $1000$ experiments of $N_{\mathrm{ev}} = 200$
# accepted decays each and compare three estimators: the raw sample mean
# $\bar{t}$, the dead-time-shifted mean $\bar{t} - t_{\min}$ (which would be
# exact only if $t_{\max} \to \infty$ holds), and the unbinned maximum-likelihood
# estimate $\hat{\tau}$ together with its likelihood-ratio interval
# $-\ln L(\tau) + \ln L(\hat{\tau}) \le 1/2$ (Section 7.4).

# %%
tau_true, t_min, t_max, n_ev = 2.0, 0.5, 4.0, 200


def sample_window(n_target, gen):
    out = np.empty(0)
    while out.size < n_target:
        t_draw = gen.exponential(tau_true, 4 * n_target)
        out = np.concatenate([out, t_draw[(t_draw > t_min) & (t_draw < t_max)]])
    return out[:n_target]


def nll_window(tau, t_arr):
    return float(t_arr.size * np.log(tau * (np.exp(-t_min / tau) - np.exp(-t_max / tau))) + t_arr.sum() / tau)


def ml_lifetime(t_arr):
    tau_hat = float(optimize.minimize_scalar(nll_window, bounds=(0.2, 50.0), args=(t_arr,), method="bounded").x)
    nll_min = nll_window(tau_hat, t_arr)
    f_obj = lambda tau: nll_window(tau, t_arr) - nll_min - 0.5
    lo = float(optimize.brentq(f_obj, 0.2, tau_hat))
    hi = float(optimize.brentq(f_obj, tau_hat, 200.0))
    return tau_hat, lo, hi


rows, cover = [], []
for i in range(1000):
    t_data = sample_window(n_ev, rng)
    tau_hat, lo, hi = ml_lifetime(t_data)
    rows.append((float(t_data.mean()), float(t_data.mean() - t_min), tau_hat))
    cover.append((lo <= tau_true <= hi, tau_true < lo, tau_true > hi))
    if i == 0:
        t_example, example_fit = t_data, (tau_hat, lo, hi)
rows = np.array(rows)
cover = np.array(cover)

for j, label in enumerate(["mean recorded time", "mean minus t_min", "unbinned ML"]):
    print(f"{label:20s}: average {rows[:, j].mean():.3f} s (true {tau_true:.1f} s), scatter {rows[:, j].std():.3f} s")
tau_hat0, lo0, hi0 = example_fit
print(f"first experiment: tau = {tau_hat0:.2f} -{tau_hat0 - lo0:.2f} +{hi0 - tau_hat0:.2f} s")
print(
    f"Delta ln L = 1/2 interval covers {cover[:, 0].mean():.3f};  "
    f"true value below {cover[:, 1].mean():.3f}, above {cover[:, 2].mean():.3f}"
)

assert rows[:, 1].mean() < 1.5, "Mean minus t_min must strongly underestimate tau when t_max truncates the tail"
assert abs(rows[:, 2].mean() - tau_true) < 0.12, "Unbinned ML must recover tau with minimal finite-sample bias"
assert 0.64 <= float(cover[:, 0].mean()) <= 0.73, "Delta ln L = 1/2 interval must achieve ~68.3% coverage"

# %%
c_ml = ep.COLORS["cobalt"]
c_neyman = ep.COLORS["crimson"]
c_pearson = ep.COLORS["coral"]

fig, axes = ep.figure(2, 2, height=7.2)

ax = axes[0, 0]
ax.semilogx(mus, bias["Neyman"], "o-", color=c_neyman, label=r"Neyman $\chi^2$")
ax.semilogx(mus, bias["Pearson"], "s-", color=c_pearson, label=r"Pearson $\chi^2$")
ax.semilogx(mus, bias["likelihood"], "^-", color=c_ml, label="Poisson likelihood")
ax.axhline(0.0, color="#666666", lw=0.8, ls=":")
ax.set_xlabel("true expectation per bin $\\mu$ (counts)")
ax.set_ylabel("bias of fitted level (counts)")
ax.set_ylim(-1.8, 1.0)
ax.legend(loc="lower right")
ep.panel_label(ax, "(a)", x=0.05, y=0.94)

ax = axes[0, 1]
xc = edges[:-1] + 0.5
ax.errorbar(
    xc, n_example, np.sqrt(np.maximum(n_example, 1.0)), fmt="o", ms=3.0, color="#222222", lw=0.8, label="histogram data"
)
for k, col, ls in (("Neyman", c_neyman, "-"), ("Pearson", c_pearson, "--"), ("likelihood", c_ml, "-")):
    m_fit = mu_model(est[k][0])
    ax.step(edges, np.r_[m_fit, m_fit[-1]], where="post", color=col, ls=ls, lw=1.4, label=k)
ax.set_xlabel("bin coordinate $x$ (channel)")
ax.set_ylabel("yield per bin (counts)")
ax.set_ylim(0.0, 42.0)
ax.legend(loc="upper left")
ep.panel_label(ax, "(b)", x=0.88, y=0.94)

ax = axes[1, 0]
ax.semilogx(mu_grid, moments["lambda"][:, 0], color=c_ml, lw=1.6, label=r"$\chi^2_\lambda$ term: mean")
ax.semilogx(mu_grid, moments["lambda"][:, 1] / 2.0, "--", color=c_ml, lw=1.4, label=r"$\chi^2_\lambda$ term: var / 2")
ax.semilogx(mu_grid, moments["Pearson"][:, 0], color=c_pearson, lw=1.6, label="Pearson term: mean")
ax.semilogx(mu_grid, moments["Pearson"][:, 1] / 2.0, "--", color=c_pearson, lw=1.4, label="Pearson term: var / 2")
ax.axhline(1.0, color="#222222", ls=":", lw=1.0)
ax.set_xlabel(r"expected counts per bin $\mu$ (counts)")
ax.set_ylabel("normalised single-bin moment (-)")
ax.set_ylim(0.0, 2.5)
ax.legend(loc="upper right")
ep.panel_label(ax, "(c)", x=0.05, y=0.14)

ax = axes[1, 1]
bins_tau = np.linspace(0.8, 4.0, 55)
ax.hist(rows[:, 0], bins_tau, color=c_neyman, alpha=0.58, label="mean recorded time")
ax.hist(rows[:, 1], bins_tau, color=c_pearson, alpha=0.58, label=r"mean minus $t_{\min}$")
ax.hist(rows[:, 2], bins_tau, color=c_ml, alpha=0.62, label="unbinned ML")
ax.axvline(tau_true, color="#222222", ls=":", lw=1.2, label=r"true $\tau = 2.0\ \mathrm{s}$")
ax.set_xlabel(r"estimated lifetime $\hat{\tau}$ (s)")
ax.set_ylabel("number of experiments (-)")
ax.legend(loc="upper right")
ep.panel_label(ax, "(d)", x=0.05, y=0.94)
plt.show()

# %% [markdown]
# ### How to Read the Figures
#
# - **Panel (a) — Asymptotic constant-level biases:** Mean bias $\mathrm{E}[\hat{\mu}] - \mu$ over $20\,000$ twenty-bin Poisson histograms versus true $\mu$. Neyman's $\chi^2$ approaches $-1$ count/bin, Pearson's $\chi^2$ approaches $+0.5$ count/bin, and Poisson maximum likelihood remains centred at zero.
# - **Panel (b) — Synthetic spectrum recovery:** Single 40-bin realisation (`n_example`) with $\sqrt{\max(n_i, 1)}$ visual guide bars alongside step curves from the three estimators; the systematic downward (Neyman) and upward (Pearson) shifts appear across the $B = 3$ count/bin baseline wings.
# - **Panel (c) — Exact single-bin goodness-of-fit moments:** Exact Poisson expectation and half-variance of a single bin's contribution to $\chi^2_\lambda$ and Pearson's statistic across $\mu \in [0.1, 100]$, compared against the asymptotic $\chi^2_1$ reference line at $1$ (dotted).
# - **Panel (d) — Truncated-window lifetime estimators:** Sampling distributions over $1000$ experiments of $N_{\mathrm{ev}} = 200$ decays accepted in $[0.5, 4.0]\text{ s}$. Both naive moment estimators exhibit severe truncation bias with artificially narrow spread, whereas unbinned maximum likelihood centres on $\tau = 2.0\text{ s}$ with the true physical variance imposed by the finite window.
#
# ## Summary and Self-Check Questions
#
# - Weighting least squares by observed counts (with $\sigma_i^2 = n_i$, Neyman) or model counts (with $\sigma_i^2 = \mu_i$, Pearson) biases fitted baselines by roughly $-1$ and $+1/2$ count per bin; this bias does not vanish relative to the statistical uncertainty as total histogram size grows.
# - Minimising the Baker–Cousins Poisson deviance $\chi^2_\lambda$ via signed deviance residuals gives unbiased maximum-likelihood estimates with Fisher-information or $\Delta\chi^2_\lambda = 1$ uncertainties.
# - For sparse histograms with $\mu_i \sim 1$ to $10$, $\chi^2_\lambda(\hat{\mathbf{p}})$ has an elevated expectation above $\nu = k - m$; evaluate Pearson's statistic at $\hat{\mathbf{p}}$ or calibrate $\chi^2_\lambda$ via parametric bootstrap.
# - When individual events are recorded, unbinned maximum likelihood incorporates finite acceptance windows and instrumental efficiencies directly without binning loss.
#
# > **Self-Check Question 1:** Why does Neyman's $\chi^2$ underestimate a constant count rate even when $\mu = 100$ counts per bin?
# > *Answer:* Assigning weights $w_i = 1/n_i$ gives higher weight to downward Poisson fluctuations $(n_i < \mu)$ than to upward fluctuations $(n_i > \mu)$. Minimising $\sum_i (n_i - \mu)^2/n_i$ yields the harmonic mean of the counts, whose Taylor expansion around $\mu$ has expectation $\mu - 1 + O(\mu^{-1})$.
#
# > **Self-Check Question 2:** Why should parameter estimation and goodness-of-fit testing be decoupled when fitting a sparse Poisson histogram?
# > *Answer:* Minimising $\chi^2_\lambda$ produces unbiased, statistically efficient parameter estimates $\hat{\mathbf{p}}$, whereas the minimum value $\chi^2_\lambda(\hat{\mathbf{p}})$ accumulates a positive per-bin mean shift of $\approx +0.10$ to $+0.15$ per bin around $\mu \in [1, 5]$ that inflates false rejections under tabular $\chi^2_\nu$ thresholds; evaluating Pearson's statistic at $\hat{\mathbf{p}}$ or running a parametric bootstrap avoids both estimation bias and test distortion.
#
# > **Self-Check Question 3:** Why is the unbinned ML distribution in Panel (d) noticeably wider than the distribution of $\bar{t} - t_{\min}$?
# > *Answer:* Truncating observations at $t_{\max} = 4.0\text{ s} = 2\tau$ removes the upper exponential tail where sensitivity to $\tau$ is largest. The naive estimator $\bar{t} - t_{\min}$ has a small variance only because it converges to the wrong, window-clamped value of $\approx 1.07\text{ s}$ instead of $2.0\text{ s}$; the larger spread of $\hat{\tau}_{\mathrm{ML}}$ reflects the genuine Cramér–Rao information loss caused by the short observation gate.
#
# ## References
#
# * S. Baker and R. D. Cousins, "Clarification of the use of chi-square and likelihood functions in fits to histograms", *Nucl. Instrum. Methods* **221**, 437 (1984).
# * P. R. Bevington and D. K. Robinson, *Data Reduction and Error Analysis for the Physical Sciences*, 3rd ed. (McGraw-Hill, 2003), ch. 10.
# * W. Cash, "Parameter estimation in astronomy through application of the likelihood ratio", *Astrophys. J.* **228**, 939 (1979).
# * G. Cowan, *Statistical Data Analysis* (Oxford University Press, 1998), ch. 6–7.
# * F. James, *Statistical Methods in Experimental Physics*, 2nd ed. (World Scientific, 2006), ch. 9.
# * M. Rouaud, *Probability, Statistics and Estimation: Propagation of Uncertainties in Experimental Measurement* (2017), ch. IV.B.
#
# ## Exercises
#
# 1. Show analytically that minimising Neyman's $\chi^2$ for a constant level
#    yields the harmonic mean of the counts and minimising Pearson's $\chi^2$
#    yields the root-mean-square. Expand both expectations for large $\mu$ to
#    obtain the asymptotic biases $-1$ and $+1/2$, and verify numerically across
#    $\mu \in [10, 500]$.
# 2. Prove algebraically that the Baker–Cousins deviance $\chi^2_\lambda(\mathbf{p})$
#    and $-2\ln L(\mathbf{p})$ differ only by a data-dependent constant
#    independent of $\mathbf{p}$ (using $\Gamma(n_i + 1)$ for the Poisson
#    denominator), and verify that their parameter gradients match to machine
#    precision on `n_example`.
# 3. Repeat the peak-plus-background simulation of Section 15.1 with a higher
#    background of $B = 30$ counts per bin. How do the relative and absolute
#    biases of $B$ change, and how big is Neyman's bias in units of the single-fit
#    standard uncertainty $\sigma_B$?
# 4. Implement the parametric bootstrap for the goodness-of-fit deviance
#    $\chi^2_\lambda(\hat{\mathbf{p}})$ of Section 15.2 and compare the
#    bootstrap-calibrated p-value against the nominal tabular $\chi^2_{36}$
#    p-value across simulated sparse spectra.
# 5. In the truncated lifetime problem of Section 15.3, bin the accepted decay
#    times over $[t_{\min}, t_{\max}]$ into $10$, $30$, and $100$ equal bins and
#    fit each histogram by Poisson maximum likelihood. Quantify how the fitted
#    lifetime and $\Delta\chi^2_\lambda = 1$ interval converge toward the
#    unbinned ML solution as bin count increases.
#
# [Worked Solutions →](../../solutions/15_solutions.ipynb)

# %% [markdown]
# * * *
#
# **Previous:** [14. Nonlinear least squares](14_nonlinear_least_squares.ipynb) &nbsp;·&nbsp; **Next:** [16. Rules of thumb, tested](16_rules_of_thumb_tested.ipynb)
