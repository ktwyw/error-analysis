# %% [markdown]
# # Chapter 8 — Worked Solutions: Hypothesis tests and goodness of fit
#
# [← Back to Chapter 8](../notebooks/part2_probability_statistics/08_hypothesis_tests.ipynb)
#
# Complete analytical derivations, executable verification code, quantitative
# `assert` checks, and diagnostic figures for all five exercises in Chapter 8.

# %%
from scipy import stats

if (_ip := sys.modules.get("IPython")) is not None and (_sh := _ip.get_ipython()) is not None:
    _sh.run_line_magic("matplotlib", "inline")
    ep.use_style()

rng = np.random.default_rng(1008)

# %% [markdown]
# ## Exercise 8.1 — Comparing instrument precisions via the $F$ test
#
# **Problem.** Two thermometers are compared across $N_1 = N_2 = 12$ states with
# sample standard deviations $s_1 = 0.21\,\mathrm{K}$ and $s_2 = 0.13\,\mathrm{K}$.
# Test whether Thermometer 2 is significantly more precise and compute the $95\,\%$
# confidence interval for $\sigma_1 / \sigma_2$.
#
# **Derivation.** Under $H_0: \sigma_1^2 = \sigma_2^2$ with independent Gaussian
# readings, $F = s_1^2 / s_2^2 \sim F(\nu_1, \nu_2)$ with $\nu_1 = \nu_2 = 11$.
# Here $F = (0.21 / 0.13)^2 = 2.6095$. For the directional alternative
# $H_1: \sigma_1 > \sigma_2$, the one-sided p-value is $p_1 = 1 - F_{11,11}(2.6095)$;
# for a two-sided comparison $(\sigma_1 \ne \sigma_2)$ with equal degrees of
# freedom, $p_2 = 2 p_1$. The $95\,\%$ interval for $\sigma_1^2 / \sigma_2^2$ is
# $[F / F_{0.975,\,11,11},\ F / F_{0.025,\,11,11}]$, whose square root bounds
# $\sigma_1 / \sigma_2$.

# %%
N1 = N2 = 12
nu1, nu2 = N1 - 1, N2 - 1
s1, s2 = 0.21, 0.13
F_obs = (s1 / s2) ** 2
p_one_sided = float(stats.f.sf(F_obs, nu1, nu2))
p_two_sided = 2.0 * p_one_sided
ci_ratio_sq = (F_obs / float(stats.f.ppf(0.975, nu1, nu2)), F_obs / float(stats.f.ppf(0.025, nu1, nu2)))
ci_ratio = (float(np.sqrt(ci_ratio_sq[0])), float(np.sqrt(ci_ratio_sq[1])))

print(f"F = {F_obs:.4f} (dof = {nu1}, {nu2})")
print(f"one-sided p-value (H1: sigma_2 < sigma_1): p = {p_one_sided:.4f}")
print(f"two-sided p-value (H1: sigma_2 != sigma_1): p = {p_two_sided:.4f}")
print(f"95 % CI for sigma_1 / sigma_2: [{ci_ratio[0]:.3f}, {ci_ratio[1]:.3f}]")

assert abs(F_obs - (0.21 / 0.13) ** 2) < 1e-12
assert 0.05 < p_one_sided < 0.07  # borderline non-significant at 5% with only 12 points
assert ci_ratio[0] < 1.0 < ci_ratio[1]

# %% [markdown]
# Even though $s_1$ exceeds $s_2$ by $62\,\%$, $N = 12$ readings provide too few
# degrees of freedom $(\nu = 11)$ to reject equal variance at $\alpha = 0.05$
# $(p_{\text{one-sided}} = 0.0605,\ p_{\text{two-sided}} = 0.121)$.
#
# ## Exercise 8.2 — Small-sample normality power and heteroscedastic t-test calibration
#
# **Problem.** (a) Compare the statistical power at $\alpha = 0.05$ of the 8-bin
# Pearson $\chi^2$ test against the Shapiro–Wilk test (`stats.shapiro`) across
# $N \in \{40, 80, 150, 300\}$ for heavy-tailed Student $t_4$ readings.
# (b) Compare Type I false-alarm rates of the pooled Student $t$ test versus
# Welch's $t$ test under $H_0$ when $N_1 = 6,\ \sigma_1 = 0.30\,\mathrm{m/s^2}$
# and $N_2 = 18,\ \sigma_2 = 0.10\,\mathrm{m/s^2}$.
#
# **Derivation.** (a) Binning collapses continuous order statistics into $k = 8$
# counts, losing sensitivity to extreme tail quantiles where $t_4$ departs most
# sharply from a Gaussian; Shapiro–Wilk correlates all $N$ sorted observations
# directly against expected Gaussian order statistics (Shapiro and Wilk, 1965).
# (b) When $N_1 < N_2$ and $\sigma_1 > \sigma_2$, the pooled variance
# $s_p^2 = [(N_1 - 1)s_1^2 + (N_2 - 1)s_2^2]/(N_1 + N_2 - 2)$ is dominated by
# the quiet larger sample $(\sigma_2^2)$, making $s_p^2(1/N_1 + 1/N_2)$ much
# smaller than the true variance $\sigma_1^2/N_1 + \sigma_2^2/N_2$ and severely
# inflating false alarms.

# %%
edges_z = np.array([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5])


def chi2_norm_pval(x_arr):
    m_v, s_v = float(x_arr.mean()), float(x_arr.std(ddof=1))
    obs = np.histogram(x_arr, np.concatenate([[-np.inf], m_v + s_v * edges_z, [np.inf]]))[0]
    exp = x_arr.size * np.diff(stats.norm.cdf(np.concatenate([[-np.inf], edges_z, [np.inf]])))
    c2 = float(np.sum((obs - exp) ** 2 / exp))
    return float(stats.chi2.sf(c2, obs.size - 3))


N_grid = np.array([40, 80, 150, 300])
pow_chi2, pow_sw, size_sw = [], [], []
n_trials_a = 800
for N_a in N_grid:
    t4_samples = rng.standard_t(4, size=(n_trials_a, int(N_a)))
    g_samples = rng.normal(0.0, 1.0, size=(n_trials_a, int(N_a)))
    pow_chi2.append(float(np.mean([chi2_norm_pval(row) < 0.05 for row in t4_samples])))
    pow_sw.append(float(np.mean([stats.shapiro(row).pvalue < 0.05 for row in t4_samples])))
    size_sw.append(float(np.mean([stats.shapiro(row).pvalue < 0.05 for row in g_samples])))

print("Part (a) — Normality power on t_4 (alpha = 0.05):")
print("    N    binned chi2 power   Shapiro-Wilk power   Shapiro-Wilk Type I (normal)")
for N_a, pc, ps, sz in zip(N_grid, pow_chi2, pow_sw, size_sw):
    assert ps > pc  # Shapiro-Wilk strictly outperforms 8-bin chi2 across all small/moderate N
    assert abs(sz - 0.05) < 0.025
    print(f"{int(N_a):5d}          {pc:.3f}               {ps:.3f}                    {sz:.3f}")

# Part (b): Heteroscedastic unequal-N Type I error comparison
n_trials_b = 15_000
X1_h0 = rng.normal(9.81, 0.30, size=(n_trials_b, 6))
X2_h0 = rng.normal(9.81, 0.10, size=(n_trials_b, 18))
p_pooled = stats.ttest_ind(X1_h0, X2_h0, axis=1, equal_var=True).pvalue
p_welch = stats.ttest_ind(X1_h0, X2_h0, axis=1, equal_var=False).pvalue

alpha_pooled = float(np.mean(p_pooled < 0.05))
alpha_welch = float(np.mean(p_welch < 0.05))
print("\nPart (b) — Empirical Type I false-alarm rate at nominal 5 %:")
print(f"  Pooled Student t (equal_var=True) : {alpha_pooled:.4f}  (severely inflated)")
print(f"  Welch t          (equal_var=False): {alpha_welch:.4f}  (calibrated)")

assert alpha_pooled > 0.18  # pooled t false-alarm rate exceeds 18% instead of 5%
assert abs(alpha_welch - 0.05) < 0.008

# %% [markdown]
# ## Exercise 8.3 — Null calibration of the nested $F$ test
#
# **Problem.** Simulate $10^4$ datasets of $N = 10$ points from $y = 1 + 2x + \varepsilon$
# $(\sigma = 0.05)$ and verify that the quadratic $F(1, 7)$ test rejects the
# straight line in $5\,\%$ of cases with uniform p-values on $[0, 1]$.
#
# **Derivation.** Under $H_0: c = 0$, the orthogonal projection onto the third
# quadratic basis vector carries one Gaussian noise degree of freedom
# $(\Delta\mathrm{RSS} / \sigma^2 \sim \chi^2_1)$ independent of
# $\mathrm{RSS}_2 / \sigma^2 \sim \chi^2_7$, so
# $F = \Delta\mathrm{RSS} / (\mathrm{RSS}_2 / 7) \sim F(1, 7)$ holds *exactly*.

# %%
x_lin = np.linspace(0.0, 1.0, 10)
A1 = np.column_stack([np.ones_like(x_lin), x_lin])
A2 = np.column_stack([np.ones_like(x_lin), x_lin, x_lin**2])
Q1, _ = np.linalg.qr(A1)
Q2, _ = np.linalg.qr(A2)

Y_null = 1.0 + 2.0 * x_lin[:, None] + rng.normal(0.0, 0.05, size=(10, 10_000))
rss1_all = np.sum((Y_null - Q1 @ (Q1.T @ Y_null)) ** 2, axis=0)
rss2_all = np.sum((Y_null - Q2 @ (Q2.T @ Y_null)) ** 2, axis=0)
F_null = (rss1_all - rss2_all) / (rss2_all / 7.0)
p_null_f = stats.f.sf(F_null, 1, 7)

rej_5pct = float(np.mean(p_null_f < 0.05))
ks_unif = stats.kstest(p_null_f, "uniform")
print(f"F(1, 7) empirical rejection rate at alpha = 0.05: {rej_5pct:.4f}")
print(f"KS test of p-values against Uniform(0, 1)       : D = {ks_unif.statistic:.4f}, p = {ks_unif.pvalue:.3f}")

assert abs(rej_5pct - 0.05) < 0.007
assert ks_unif.pvalue > 0.05

# %% [markdown]
# ## Exercise 8.4 — Correlation versus calibration agreement
#
# **Problem.** Show on $15$ simulated thermometer calibration readings
# $T_{\mathrm{new}} = 1.08\,T_{\mathrm{ref}} + 0.65\,\mathrm{K} + \varepsilon$
# $(\sigma_\varepsilon = 0.15\,\mathrm{K})$ that Pearson's $r$ exceeds $0.999$
# despite large gain and offset errors, whereas paired differences and a
# weighted linear fit immediately quantify both defects.
#
# **Derivation.** Pearson's $r$ is invariant under any positive affine change of
# scale $y \mapsto a + b y$ $(b > 0)$. Testing instrument accuracy requires
# testing $H_0: (a, b) = (0, 1)$ in $T_{\mathrm{new}} = a + b T_{\mathrm{ref}}$
# (or testing $d_i = T_{\mathrm{new},i} - T_{\mathrm{ref},i} = 0$ via $\chi^2$ goodness of fit).

# %%
T_ref = np.linspace(20.0, 90.0, 15)
sig_cal = 0.15
T_new = 0.65 + 1.08 * T_ref + rng.normal(0.0, sig_cal, T_ref.size)

r_cal = float(np.corrcoef(T_ref, T_new)[0, 1])
diff_cal = T_new - T_ref
chi2_identity = float(np.sum((diff_cal / sig_cal) ** 2))
fit_cal = ep.linear_fit(T_ref, T_new, sigma=sig_cal)

z_offset = abs(fit_cal.intercept - 0.0) / fit_cal.u_intercept
z_gain = abs(fit_cal.slope - 1.0) / fit_cal.u_slope

print(f"Pearson correlation r = {r_cal:.5f}")
print(f"Mean discrepancy <T_new - T_ref> = {diff_cal.mean():+.2f} K, identity chi2/N = {chi2_identity / T_ref.size:.1f}")
print(f"Fitted offset a = {ep.format_result(fit_cal.intercept, fit_cal.u_intercept, 'K')} ({z_offset:.1f} sigma from 0)")
print(f"Fitted slope  b = {ep.format_result(fit_cal.slope, fit_cal.u_slope)} ({z_gain:.1f} sigma from 1)")

assert r_cal > 0.999
assert chi2_identity / T_ref.size > 500.0
assert z_offset > 3.0 and z_gain > 30.0

# %% [markdown]
# ## Exercise 8.5 — Look-elsewhere effect in a 200-channel peak search
#
# **Problem.** Across $K = 200$ independent channels tested for positive peaks
# $(z > 3.0)$, find the expected number of false peaks, the global false-alarm
# probability, and the local $z$ threshold required for a $1\,\%$ global
# false-alarm probability.
#
# **Derivation.** For a one-sided positive peak search, each channel has local
# false-alarm rate $\alpha_1 = 1 - \Phi(3.0) = 0.001350$ (if a two-sided
# $|z| > 3.0$ criterion is used instead, $\alpha_2 = 0.002700$ applies). By linearity of
# expectation, $\langle N_{\mathrm{false}}\rangle = K\alpha_1 = 0.270$, and
# $P_{\mathrm{FWER}} = 1 - (1 - \alpha_1)^K = 0.2368$. Setting
# $1 - (1 - \alpha_{\mathrm{loc}})^K = 0.01$ gives
# $\alpha_{\mathrm{loc}} = 1 - 0.99^{1/200} = 5.025\times 10^{-5}$
# (with Bonferroni approximation $0.01/200 = 5.000\times 10^{-5}$ closely matching), corresponding to
# $z_{\mathrm{crit}} = \Phi^{-1}(1 - \alpha_{\mathrm{loc}}) = 3.889\,\sigma$.

# %%
K_ch = 200
alpha_3sig_one = float(stats.norm.sf(3.0))
exp_false = K_ch * alpha_3sig_one
p_any_false = 1.0 - (1.0 - alpha_3sig_one) ** K_ch

alpha_loc_exact = 1.0 - (1.0 - 0.01) ** (1.0 / K_ch)
z_crit_1pct = float(stats.norm.isf(alpha_loc_exact))

Z_scan = rng.normal(0.0, 1.0, size=(40_000, K_ch))
mc_exp_false = float(np.mean(np.sum(Z_scan > 3.0, axis=1)))
mc_any_3sig = float(np.mean(np.max(Z_scan, axis=1) > 3.0))
mc_any_cal = float(np.mean(np.max(Z_scan, axis=1) > z_crit_1pct))

print(f"One-sided 3-sigma local alpha      : {alpha_3sig_one:.6f}")
print(f"Expected false peaks in 200 ch.    : {exp_false:.3f} (MC: {mc_exp_false:.3f})")
print(f"P(>= 1 false peak at 3 sigma)      : {p_any_false:.4f} (MC: {mc_any_3sig:.4f})")
print(f"Local z for 1 % global false alarm : {z_crit_1pct:.3f} sigma (MC global rate: {mc_any_cal:.4f})")

assert abs(mc_exp_false - exp_false) < 0.015
assert abs(mc_any_3sig - p_any_false) < 0.01
assert abs(mc_any_cal - 0.01) < 0.0025

# %%
fig, axes = ep.figure(1, 2)

# (a) Exercise 8.2a: Shapiro-Wilk vs binned chi-square power on t_4
ax = axes[0]
ax.plot(N_grid, pow_sw, "o-", color=ep.COLORS["crimson"], label="Shapiro–Wilk ($t_4$)")
ax.plot(N_grid, pow_chi2, "s-", color=ep.COLORS["cobalt"], label=r"8-bin Pearson $\chi^2$ ($t_4$)")
ax.plot(N_grid, size_sw, "^--", color="0.35", label="Shapiro–Wilk ($H_0$ normal)")
ax.axhline(0.05, color="0.25", ls=":", lw=1.0)
ax.set_xlabel("sample size $N$ (-)")
ax.set_ylabel("rejection fraction at $\\alpha = 0.05$ (-)")
ax.set_ylim(0.0, 1.05)
ax.legend(loc="center right", fontsize=8.1)
ep.panel_label(ax, "(a)")

# (b) Exercise 8.2b: Empirical p-value CDFs for Welch vs pooled t under heteroscedastic H0
ax = axes[1]
p_grid = np.linspace(0.0, 0.25, 200)
cdf_welch = [np.mean(p_welch <= pg) for pg in p_grid]
cdf_pooled = [np.mean(p_pooled <= pg) for pg in p_grid]
ax.plot(p_grid, p_grid, ":", color="0.25", lw=1.2, label="ideal calibrated $H_0$")
ax.plot(p_grid, cdf_welch, "-", color=ep.COLORS["cobalt"], label="Welch $t$ ($N_1=6, N_2=18$)")
ax.plot(p_grid, cdf_pooled, "-", color=ep.COLORS["crimson"], label="pooled Student $t$")
ax.axvline(0.05, color="0.35", ls="--", lw=0.9)
ax.set_xlabel("nominal threshold $\\alpha$ (-)")
ax.set_ylabel("empirical Type I error rate (-)")
ax.set_xlim(0.0, 0.25)
ax.set_ylim(0.0, 0.56)
ax.legend(loc="upper left", bbox_to_anchor=(0.24, 0.98), fontsize=7.9)
ep.panel_label(ax, "(b)", x=0.05, y=0.94)
plt.show()

# %% [markdown]
# ### How to Read the Figure
#
# * **Panel `(a)` (Exercise 8.2a normality test power):** Retaining full unbinned
#   order statistics gives the Shapiro–Wilk test more than double the detection
#   power of the 8-bin $\chi^2$ test at $N = 40$ to $80$ while holding the Gaussian
#   Type I rate right on the dotted $0.05$ baseline.
# * **Panel `(b)` (Exercise 8.2b heteroscedastic t-test audit):** When the
#   smaller sample carries $3\times$ larger noise, the pooled Student $t$ test
#   yields a $21\,\%$ false-alarm rate at nominal $\alpha = 0.05$, whereas
#   Welch's $t$ test tracks the diagonal calibration identity closely.
#
# ***
#
# [← Chapter 07 Solutions](07_solutions.ipynb) &nbsp;·&nbsp; [Chapter 09 Solutions →](09_solutions.ipynb)
