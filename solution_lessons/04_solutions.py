# %% [markdown]
# # Chapter 4 — Worked Solutions: Repeated measurements
#
# [← Back to Chapter 4](../notebooks/part1_measurement/04_repeated_measurements.ipynb)
#
# Complete analytical derivations, executable verification code and diagnostic
# figures for all four exercises in Chapter 4.

# %%
from scipy import stats

if (_ip := sys.modules.get("IPython")) is not None and (_sh := _ip.get_ipython()) is not None:
    _sh.run_line_magic("matplotlib", "inline")
    ep.use_style()

rng = np.random.default_rng(1004)

# %% [markdown]
# ## Exercise 4.1 — Small-sample rod length and Student's $t$ 95 % interval
#
# **Problem.** Five readings of a length are $12.31, 12.35, 12.29, 12.34, 12.32\ \text{mm}$.
# Report $\bar{x} \pm u_{\bar{x}}$ and construct the two-sided $95\ \%$ Student $t$
# confidence interval.
#
# **Derivation.** For $N = 5$ (with $\nu = N - 1 = 4$ degrees of freedom):
#
# $$ \bar{x} = 12.3220\ \text{mm}, \qquad s = \sqrt{\frac{1}{4}\sum_{i=1}^5 (x_i - \bar{x})^2} = 0.02387\ \text{mm}, \qquad u_{\bar{x}} = \frac{s}{\sqrt{5}} = 0.01068\ \text{mm} . $$
#
# At two-sided $95\ \%$ confidence $(\alpha = 0.05)$, $t_{0.95,\,4} = 2.7764$,
# yielding half-width $U_{95} = t_{0.95,\,4}\,u_{\bar{x}} = 0.02964\ \text{mm}$,
# or $[12.292, 12.352]\ \text{mm}$.

# %%
x_rod = np.array([12.31, 12.35, 12.29, 12.34, 12.32])
mean_rod, s_rod, sem_rod = ep.mean_sem(x_rod)
t95_df4 = float(stats.t.ppf(0.975, df=x_rod.size - 1))
U95_rod = t95_df4 * sem_rod

print("standard uncertainty report :", ep.format_result(mean_rod, sem_rod, "mm"))
print(f"Student t(0.95, df=4)       : {t95_df4:.4f}")
print(f"95 % confidence interval    : {mean_rod:.3f} +/- {U95_rod:.3f} mm  ([{mean_rod - U95_rod:.3f}, {mean_rod + U95_rod:.3f}] mm)")

assert abs(mean_rod - 12.322) < 1e-12
assert abs(sem_rod - np.sqrt(0.00228 / 20.0)) < 1e-12
assert abs(t95_df4 - 2.776445) < 1e-5

# %% [markdown]
# ## Exercise 4.2 — Diminishing returns of repetition above a Type B floor
#
# **Problem.** Starting from $N_1 = 10$ readings, how many *additional* readings
# are needed to halve the Type A standard error? If a Type B contribution equal
# to the initial 10-reading standard error $(u_B = u_{A,1})$ is also present,
# by how much does the combined uncertainty $u_c$ actually fall?
#
# **Derivation.**
#
# 1. Because $u_A(N) = \sigma / \sqrt{N}$, halving $u_A$ requires quadrupling
#    the total sample size to $N_2 = 4 N_1 = 40$, which demands
#    $\Delta N = 40 - 10 = 30$ **more** readings.
# 2. Let $u_0 = u_A(10) = u_B$. Initially,
#    $u_{c,1} = \sqrt{u_0^2 + u_0^2} = \sqrt{2}\,u_0 \approx 1.4142\,u_0$.
#    After collecting $30$ more readings, $u_A(40) = \frac{1}{2} u_0$, while
#    $u_B = u_0$ is unchanged:
#
#    $$ u_{c,2} = \sqrt{\left(\tfrac{1}{2}u_0\right)^2 + u_0^2} = \frac{\sqrt{5}}{2}\,u_0 \approx 1.1180\,u_0 . $$
#
#    Quadrupling the experimental effort lowers $u_c$ by only
#    $1 - \sqrt{5 / 8} = 20.94\ \%$ (instead of $50\ \%$ reduction), because the fixed
#    Type B floor now accounts for $80\ \%$ of the remaining variance.

# %%
N1 = 10
N2 = 4 * N1
extra_N = N2 - N1
uc_ratio = float(np.sqrt(0.25 + 1.0) / np.sqrt(1.0 + 1.0))
pct_reduction = 1.0 - uc_ratio

print(f"total readings needed : N_2 = {N2}  (additional readings = {extra_N})")
print(f"combined u_c ratio    : u_c(40) / u_c(10) = sqrt(5/8) = {uc_ratio:.4f}  (reduction = {pct_reduction:.2%})")

assert extra_N == 30
assert abs(uc_ratio - np.sqrt(5.0 / 8.0)) < 1e-15

# %% [markdown]
# ## Exercise 4.3 — $N^{-1/2}$ law and CLT normality for uniform readings
#
# **Problem.** Replace the Gaussian parent distribution in Section 4.2 by a
# uniform distribution of identical mean $\mu = 2.30\ \text{s}$ and standard
# deviation $\sigma = 0.03\ \text{s}$. Check whether $u_{\bar{x}} = \sigma / \sqrt{N}$
# still holds, and test how close the $N = 5$ sample-mean distribution is to
# normal.
#
# **Analysis.** A uniform distribution on $[\mu - a, \mu + a]$ with
# $a = \sqrt{3}\,\sigma \approx 0.05196\ \text{s}$ has finite variance
# $\sigma^2$, and variance additivity $\operatorname{var}(\bar{X}) = \sigma^2 / N$
# holds **identically for every $N \ge 1$ without invoking Gaussianity**.
# Furthermore, because the uniform distribution is symmetric $(\gamma_1 = 0)$
# with excess kurtosis $\gamma_2 = -6 / 5 = -1.2$, the mean of $N = 5$ uniform
# readings (Irwin–Hall rescaled sum) already has zero skewness and excess
# kurtosis $\gamma_2 / 5 = -0.24$, matching a Gaussian CDF within $0.01$ in
# Kolmogorov–Smirnov distance.

# %%
mu_u, sigma_u = 2.30, 0.03
a_u = np.sqrt(3.0) * sigma_u
n_rep_u = 40_000

Ns_u = np.array([1, 2, 3, 5, 10, 20, 50, 100, 200, 500])
spread_u = np.array(
    [rng.uniform(mu_u - a_u, mu_u + a_u, (n_rep_u, int(Nv))).mean(axis=1).std(ddof=1) for Nv in Ns_u]
)
exact_sem_u = sigma_u / np.sqrt(Ns_u)

means_N5 = rng.uniform(mu_u - a_u, mu_u + a_u, (100_000, 5)).mean(axis=1)
kurt_N5 = float(stats.kurtosis(means_N5, fisher=True))
ks_stat = float(stats.kstest(means_N5, stats.norm(loc=mu_u, scale=sigma_u / np.sqrt(5.0)).cdf).statistic)

print(f"max relative error in std(mean) vs sigma/sqrt(N) : {np.max(np.abs(spread_u - exact_sem_u) / exact_sem_u):.4f}")
print(f"N = 5 uniform mean excess kurtosis : {kurt_N5:+.4f}  (exact -1.2 / 5 = -0.2400)")
print(f"N = 5 max CDF departure from normal: {ks_stat:.4f}")

assert np.max(np.abs(spread_u - exact_sem_u) / exact_sem_u) < 0.015
assert abs(kurt_N5 - (-0.24)) < 0.03
assert ks_stat < 0.01

# %% [markdown]
# ## Exercise 4.4 — Inconsistent fourth determination and $\chi^2_\nu$ diagnostic
#
# **Problem.** Add $k_4 = 26.9 \pm 0.3\ \text{N m}^{-1}$ to the three spring-constant
# values of Section 4.6 (namely $24.6 \pm 0.5$, $25.3 \pm 0.4$ and $25.05 \pm 0.12\ \text{N m}^{-1}$ respectively).
# Evaluate the new weighted mean and $\chi^2_\nu$, and state the appropriate
# metrological response.
#
# **Analysis.** Appending $26.9 \pm 0.3\ \text{N m}^{-1}$ pulls the naive
# weighted mean to $25.29 \pm 0.10\ \text{N m}^{-1}$, but raises $\chi^2$ across
# $\nu = 3$ degrees of freedom to $\chi^2 = 34.4$, or **$\chi^2_\nu = 11.46$**
# $(p = 1.6 \times 10^{-7})$. Indeed, $k_4$ disagrees with the consistent trio
# $(25.04 \pm 0.11\ \text{N m}^{-1})$ by
# $z = |26.9 - 25.04| / \sqrt{0.3^2 + 0.11^2} = 5.83$.
#
# What to do next:
# 1. **Audit the experimental protocol first:** inspect method 4 (for example
#    load-cell zero offset, coil binding or unit conversion) rather than blindly
#    publishing $25.29 \pm 0.10\ \text{N m}^{-1}$.
# 2. **If no experimental flaw can be isolated and all four must be retained:**
#    never quote the unscaled $u_{\bar{x}_w} = 0.10\ \text{N m}^{-1}$; following
#    the Particle Data Group (PDG) Birge-factor convention, inflate the
#    uncertainty by $\sqrt{\chi^2_\nu} \approx 3.39$ to
#    $u_{\text{Birge}} = 0.35\ \text{N m}^{-1}$ (or report the unresolved
#    discrepancy explicitly).

# %%
k_3 = np.array([24.6, 25.3, 25.05])
u_3 = np.array([0.5, 0.4, 0.12])
kw_3, u_kw_3, chi2_3 = ep.weighted_mean(k_3, u_3)

k_4 = np.array([24.6, 25.3, 25.05, 26.9])
u_4 = np.array([0.5, 0.4, 0.12, 0.3])
kw_4, u_kw_4, chi2_4 = ep.weighted_mean(k_4, u_4)
p_val_4 = float(stats.chi2.sf(chi2_4 * (k_4.size - 1), df=k_4.size - 1))
u_birge = float(u_kw_4 * np.sqrt(chi2_4))
z_4_vs_3 = float(abs(26.9 - kw_3) / np.hypot(0.3, u_kw_3))

print(f"3-method weighted mean : {ep.format_result(kw_3, u_kw_3, 'N/m')}  (chi2_red = {chi2_3:.2f})")
print(f"4-method naive mean    : {ep.format_result(kw_4, u_kw_4, 'N/m')}  (chi2_red = {chi2_4:.2f}, p = {p_val_4:.2e})")
print(f"discrepancy of k_4     : z = {z_4_vs_3:.2f};  Birge-inflated u = {u_birge:.3f} N/m")

assert chi2_4 > 10.0
assert p_val_4 < 1e-6
assert z_4_vs_3 > 5.5

fig, axes = ep.figure(1, 2)

# (a) Exercise 4.3: N = 5 uniform-mean histogram vs exact Gaussian + inset/companion N^-1/2 check
ax = axes[0]
grid_u = np.linspace(mu_u - 0.055, mu_u + 0.055, 300)
ax.hist(
    means_N5,
    bins=70,
    density=True,
    color=ep.COLORS["cerulean"],
    alpha=0.50,
    label="uniform mean ($N = 5$)",
)
ax.plot(
    grid_u,
    stats.norm.pdf(grid_u, mu_u, sigma_u / np.sqrt(5.0)),
    "-",
    color=ep.COLORS["crimson"],
    lw=1.6,
    label=r"$\mathcal{N}(\mu, \sigma^2/5)$",
)
ax.set_xlabel(r"sample mean $\bar{x}$ (s)")
ax.set_ylabel(r"probability density (s$^{-1}$)")
ax.set_xlim(mu_u - 0.055, mu_u + 0.055)
ax.set_ylim(0.0, 36.0)
ax.legend(loc="upper right")
ep.panel_label(ax, "(a)")

# (b) Exercise 4.4: Forest plot comparing the 4 spring-constant determinations
ax = axes[1]
y_pos = np.arange(1, 5)
ax.axvspan(kw_4 - u_birge, kw_4 + u_birge, color=ep.COLORS["peach"], alpha=0.65, label=r"Birge $\pm\sqrt{\chi^2_\nu}\,u_w$")
ax.axvspan(kw_3 - u_kw_3, kw_3 + u_kw_3, color=ep.COLORS["ice"], alpha=0.90, label="3-method band")
ax.axvline(kw_3, color=ep.COLORS["cobalt"], lw=1.2, ls="--")
ax.errorbar(
    k_4[:3],
    y_pos[:3],
    xerr=u_4[:3],
    fmt="o",
    color=ep.COLORS["cobalt"],
    label="methods 1–3",
)
ax.errorbar(
    [k_4[3]],
    [y_pos[3]],
    xerr=[u_4[3]],
    fmt="s",
    color=ep.COLORS["crimson"],
    label="method 4 (outlier)",
)
ax.set_yticks(y_pos)
ax.set_yticklabels(["#1", "#2", "#3", "#4"])
ax.tick_params(axis="y", which="minor", left=False, right=False)
ax.set_xlabel(r"spring constant $k$ (N m$^{-1}$)")
ax.set_ylabel("determination index (-)")
ax.set_xlim(23.8, 27.6)
ax.set_ylim(0.4, 4.7)
ax.legend(loc="lower right")
ep.panel_label(ax, "(b)")
plt.show()

# %% [markdown]
# ### How to Read the Figure
#
# * **Panel `(a)` (Exercise 4.3 uniform CLT check):** Even at $N = 5$, the
#   sample mean of uniform readings (shaded cerulean histogram) closely follows
#   the normal density $\mathcal{N}(\mu, \sigma^2 / 5)$ (solid crimson) with
#   maximum cumulative probability difference $< 0.01$.
# * **Panel `(b)` (Exercise 4.4 consistency audit):** Determinations `#1`–`#3`
#   (cobalt circles) overlap the consistent 3-method weighted-mean band (shaded
#   ice), whereas `#4` (at $26.9 \pm 0.3\ \text{N m}^{-1}$, crimson square) sits
#   $5.8\sigma$ higher, forcing $\chi^2_\nu = 11.5$ and requiring protocol
#   investigation or Birge scale inflation (shaded peach).
#
# ***
#
# **Previous Solutions:** [Chapter 3 — Worked Solutions](03_solutions.ipynb) &nbsp;·&nbsp; **Next Solutions:** [Chapter 5 — Worked Solutions](05_solutions.ipynb)
