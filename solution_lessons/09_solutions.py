# %% [markdown]
# # Chapter 9 — Worked Solutions: Outliers and the rejection of data
#
# [← Back to Chapter 9](../notebooks/part2_probability_statistics/09_outliers_and_data_rejection.ipynb)
#
# Complete analytical derivations, executable verification code, quantitative
# `assert` checks, and diagnostic figures for all five exercises in Chapter 9.

# %%
from scipy import optimize, stats

if (_ip := sys.modules.get("IPython")) is not None and (_sh := _ip.get_ipython()) is not None:
    _sh.run_line_magic("matplotlib", "inline")
    ep.use_style()

rng = np.random.default_rng(1009)

# %% [markdown]
# ## Exercise 9.1 — Sequential Chauvenet pruning on Taylor's ten lengths
#
# **Problem.** Apply Chauvenet's criterion a second time to Taylor's ten lengths
# (`x10`) after removing $58\,\mathrm{mm}$. Determine what happens to the next
# most extreme reading, the standard deviation, and the standard error, and
# explain why Taylor warns against iterating the criterion.
#
# **Derivation.** Removing $58\,\mathrm{mm}$ leaves $N_2 = 9$ readings with
# $\bar{x}_9 = 44.44\,\mathrm{mm}$ and $s_9 = 2.833\,\mathrm{mm}$ (down from
# $s_{10} = 5.029\,\mathrm{mm}$ initially). Because $s$ shrinks by nearly half, the lowest
# reading $38\,\mathrm{mm}$ now lies $t_2 = |38 - 44.44| / 2.833 = 2.274$
# standard deviations below the mean, giving expected count
# $n_2 = 9 \times 2[1 - \Phi(2.274)] = 0.206 < 0.5$: a second pass rejects
# $38\,\mathrm{mm}$ as well, shrinking the quoted standard error of the mean
# from $1.59\,\mathrm{mm}$ (all 10) to $0.94\,\mathrm{mm}$ (after 1 pass) and
# $0.58\,\mathrm{mm}$ (after 2 passes). Iterating converts random tail variation
# into progressive variance collapse.

# %%
x10 = np.array([46, 48, 44, 38, 45, 47, 58, 44, 45, 43], dtype=float)


def inspect_chauvenet_pass(arr):
    m_v, s_v, sem_v = ep.mean_sem(arr)
    idx = int(np.argmax(np.abs(arr - m_v)))
    t_v = abs(float(arr[idx]) - m_v) / s_v
    n_exp = float(arr.size * 2.0 * stats.norm.sf(t_v))
    return idx, float(arr[idx]), m_v, s_v, sem_v, t_v, n_exp


idx1, val1, m1, s1, sem1, t1, n1 = inspect_chauvenet_pass(x10)
x9 = np.delete(x10, idx1)
idx2, val2, m2, s2, sem2, t2, n2 = inspect_chauvenet_pass(x9)
x8 = np.delete(x9, idx2)
idx3, val3, m3, s3, sem3, t3, n3 = inspect_chauvenet_pass(x8)

print(f"Pass 1 (N=10): suspect {val1:.0f} mm, mean={m1:.2f}, s={s1:.2f}, SEM={sem1:.2f}, t={t1:.2f}, n={n1:.3f} -> reject")
print(f"Pass 2 (N= 9): suspect {val2:.0f} mm, mean={m2:.2f}, s={s2:.2f}, SEM={sem2:.2f}, t={t2:.2f}, n={n2:.3f} -> reject")
print(f"Pass 3 (N= 8): suspect {val3:.0f} mm, mean={m3:.2f}, s={s3:.2f}, SEM={sem3:.2f}, t={t3:.2f}, n={n3:.3f} -> keep")

assert val1 == 58.0 and n1 < 0.5
assert val2 == 38.0 and n2 < 0.5
assert n3 > 0.5
assert sem3 < 0.40 * sem1

# %% [markdown]
# ## Exercise 9.2 — Exact quantile identity for Chauvenet's threshold
#
# **Problem.** Prove that $t_{\mathrm{C}}(N) = \Phi^{-1}(1 - 1/(4N))$ and show
# when `1 - 1/(4N)` loses floating-point precision relative to `isf(0.25 / N)`.
#
# **Derivation.** For a standard normal $Z \sim \mathcal{N}(0, 1)$, symmetry
# gives $\mathbb{P}(|Z| > t) = 2[1 - \Phi(t)]$. Setting expected tail count
# $N \cdot 2[1 - \Phi(t_{\mathrm{C}})] = 1/2$ yields
#
# $$ 1 - \Phi(t_{\mathrm{C}}) = \frac{1}{4N} \iff \Phi(t_{\mathrm{C}}) = 1 - \frac{1}{4N}
#    \iff t_{\mathrm{C}}(N) = \Phi^{-1}\!\left(1 - \frac{1}{4N}\right) . $$

# %%
N_check = np.array([5, 10, 50, 1000, 1_000_000], dtype=float)
t_isf = stats.norm.isf(0.25 / N_check)
t_ppf = stats.norm.ppf(1.0 - 0.25 / N_check)
assert np.allclose(t_isf, t_ppf, rtol=1e-10)

# At N = 10^16, 1.0 - 0.25 / N rounds to 1.0 in IEEE-754 float64, causing ppf -> +inf while isf stays finite
N_huge = 1e16
t_isf_huge = float(stats.norm.isf(0.25 / N_huge))
t_ppf_huge = float(stats.norm.ppf(1.0 - 0.25 / N_huge))
print(f"Max relative diff for N <= 10^6 : {np.max(np.abs(t_isf - t_ppf) / t_isf):.2e}")
print(f"At N = 10^16: isf(0.25/N) = {t_isf_huge:.4f}, ppf(1 - 0.25/N) = {t_ppf_huge}")
assert np.isfinite(t_isf_huge) and np.isinf(t_ppf_huge)

# %% [markdown]
# ## Exercise 9.3 — One-sided asymmetric blunders
#
# **Problem.** Repeat the $N = 20$ contamination simulation when blunders come
# from $\mathcal{N}(+5, 1)$ across $\varepsilon \in \{0, 0.02, 0.05, 0.10, 0.20\}$,
# quantifying bias and RMSE of all five estimators.
#
# **Derivation.** Under one-sided contamination $(1 - \varepsilon)\mathcal{N}(0, 1) + \varepsilon\mathcal{N}(\Delta, 1)$
# with $\Delta = +5$, the population expectation is $\varepsilon\Delta$, so the
# arithmetic mean has exact bias $+5\varepsilon$. Even quantile and bounded-influence
# estimators experience a smaller positive shift because asymmetric contamination
# moves the median of the mixture distribution slightly to the right
# (with shift $\Delta_{\mathrm{med}} \approx \varepsilon / \phi(0) \approx 1.25\,\varepsilon$
# for small $\varepsilon$ fractions), though their bias is roughly $4\times$ smaller than
# that of the mean.

# %%
def chauvenet_once(arr):
    m_v, s_v = float(arr.mean()), float(arr.std(ddof=1))
    i_max = int(np.argmax(np.abs(arr - m_v)))
    if arr.size * 2.0 * stats.norm.sf(abs(arr[i_max] - m_v) / s_v) < 0.5:
        return np.delete(arr, i_max)
    return arr


def huber_custom(arr, c_val=1.345):
    return ep.huber_location(arr, c=c_val)


est_fns = {
    "mean": np.mean,
    "Chauvenet, then mean": lambda a: chauvenet_once(a).mean(),
    "median": np.median,
    "10 % trimmed mean": lambda a: float(stats.trim_mean(a, 0.10)),
    "Huber M-estimate": huber_custom,
}

eps_grid = np.array([0.0, 0.02, 0.05, 0.10, 0.20])
N_s, n_mc = 20, 4000
bias_asym = {k: [] for k in est_fns}
rmse_asym = {k: [] for k in est_fns}

for eps in eps_grid:
    X_a = rng.normal(0.0, 1.0, (n_mc, N_s))
    bad = rng.random((n_mc, N_s)) < eps
    X_a[bad] = rng.normal(5.0, 1.0, int(bad.sum()))
    for name, fn in est_fns.items():
        vals = np.array([fn(row) for row in X_a], dtype=float)
        bias_asym[name].append(float(vals.mean()))
        rmse_asym[name].append(float(np.sqrt(np.mean(vals**2))))

print("Bias under one-sided +5 blunders:")
print("contamination:       " + "  ".join(f"{e:6.0%}" for e in eps_grid))
for name in est_fns:
    print(f"{name:21s}" + "  ".join(f"{b:+6.3f}" for b in bias_asym[name]))

assert abs(bias_asym["mean"][-1] - 1.00) < 0.05  # 0.20 * 5.0 = 1.00
assert bias_asym["Huber M-estimate"][-1] < 0.65 * bias_asym["mean"][-1]
assert bias_asym["median"][-1] < 0.40 * bias_asym["mean"][-1]
assert rmse_asym["Huber M-estimate"][-1] < 0.72 * rmse_asym["mean"][-1]

# %% [markdown]
# ## Exercise 9.4 — Asymptotic efficiency of the sample median
#
# **Problem.** Verify by simulation at $N = 101$ that the relative variance
# efficiency of the median on normal data approaches $2 / \pi \approx 0.6366$.
#
# **Derivation.** For an odd sample size $N = 2m + 1$ from density $f$ with
# median $\mu$, the sample median is asymptotically normal with variance
# $1 / [4 N f(\mu)^2]$. For $f(0) = 1/\sqrt{2\pi\sigma^2}$,
# $\operatorname{var}(\operatorname{median}) \sim \pi\sigma^2 / (2N)$, giving
# efficiency $\operatorname{var}(\bar{x}) / \operatorname{var}(\operatorname{median}) \to 2/\pi$.

# %%
N_med = 101
X_med = rng.normal(0.0, 1.0, (100_000, N_med))
var_mean = float(X_med.mean(axis=1).var(ddof=1))
var_med = float(np.median(X_med, axis=1).var(ddof=1))
eff_sim = var_mean / var_med
eff_asymp = 2.0 / np.pi

print(f"N = {N_med}: var(mean) = {var_mean:.5f}, var(median) = {var_med:.5f}")
print(f"Simulated efficiency = {eff_sim:.4f}, asymptotic 2/pi = {eff_asymp:.4f}")
assert abs(eff_sim - eff_asymp) < 0.015

# %% [markdown]
# ## Exercise 9.5 — Tuning Huber's constant $c$ for $90\,\%$ Gaussian efficiency
#
# **Problem.** Solve for $c_{90}$ giving $90\,\%$ asymptotic efficiency on
# normal data and compare $c_{90}$ with $c = 1.345$ (at $95\,\%$ efficiency) at
# $10\,\%$ symmetric blunder contamination.
#
# **Derivation.** For Huber's score $\psi_c(z) = \max(-c, \min(c, z))$ under
# $Z \sim \mathcal{N}(0, 1)$, M-estimation theory (Huber and Ronchetti, 2009)
# gives asymptotic variance $V(c) = \mathbb{E}[\psi_c(Z)^2] / (\mathbb{E}[\psi_c'(Z)])^2$,
# so the Gaussian efficiency is
#
# $$ e(c) = \frac{1}{V(c)} = \frac{\bigl[2\Phi(c) - 1\bigr]^2}
#    {2\left[\int_0^c z^2 \phi(z)\,\mathrm{d}z + c^2\bigl(1 - \Phi(c)\bigr)\right]} , $$
#
# where $2\int_0^c z^2\phi(z)\,\mathrm{d}z = 2\Phi(c) - 1 - 2c\phi(c)$.

# %%
def huber_gaussian_efficiency(c_val):
    """Exact asymptotic Gaussian variance efficiency e(c) of Huber's location M-estimator."""
    p_in = float(2.0 * stats.norm.cdf(c_val) - 1.0)
    phi_c = float(stats.norm.pdf(c_val))
    e_psi2 = p_in - 2.0 * c_val * phi_c + c_val**2 * (1.0 - p_in)
    return (p_in**2) / e_psi2


c_90 = float(optimize.brentq(lambda c: huber_gaussian_efficiency(c) - 0.90, 0.2, 3.0))
c_95 = float(optimize.brentq(lambda c: huber_gaussian_efficiency(c) - 0.95, 0.2, 3.0))

assert abs(c_95 - 1.345) < 5e-4
assert abs(huber_gaussian_efficiency(c_90) - 0.90) < 1e-12

# Verify finite-sample clean efficiency (N=100) and 10% symmetric contamination RMSE (N=20)
X_clean100 = rng.normal(0.0, 1.0, (3000, 100))
v_m100 = float(X_clean100.mean(axis=1).var(ddof=1))
v_h90_100 = float(np.array([ep.huber_location(r, c=c_90) for r in X_clean100]).var(ddof=1))

X_cont10 = rng.normal(0.0, 1.0, (5000, 20))
bad10 = rng.random((5000, 20)) < 0.10
X_cont10[bad10] = rng.normal(0.0, 10.0, int(bad10.sum()))
rmse_c90 = float(np.sqrt(np.mean([ep.huber_location(r, c=c_90) ** 2 for r in X_cont10])))
rmse_c95 = float(np.sqrt(np.mean([ep.huber_location(r, c=1.345) ** 2 for r in X_cont10])))

print(f"Exact Huber constants: c_90 = {c_90:.4f} (e = 0.900), c_95 = {c_95:.4f} (e = 0.950)")
print(f"Simulated clean efficiency at N = 100 for c_90: {v_m100 / v_h90_100:.3f}")
print(f"RMSE at 10 % N(0, 10^2) contamination (N = 20): c_90 -> {rmse_c90:.4f}, c = 1.345 -> {rmse_c95:.4f}")

assert 0.86 < (v_m100 / v_h90_100) < 0.93
assert rmse_c90 < rmse_c95  # tighter threshold c_90 resists 10% heavy contamination slightly better

# %%
fig, axes = ep.figure(1, 2)

# (a) Exercise 9.3: One-sided (+5) blunder bias across estimators
ax = axes[0]
for (name, b_vals), mk, col in zip(bias_asym.items(), "osD^v", ep.palette(5)):
    ax.plot(100.0 * eps_grid, b_vals, marker=mk, color=col, label=name)
ax.set_xlabel("one-sided blunder fraction (%)")
ax.set_ylabel("estimator bias (-)")
ax.set_ylim(-0.04, 1.35)
ax.legend(loc="upper left", ncol=2, fontsize=7.6, columnspacing=0.8)
ep.panel_label(ax, "(a)", x=0.88, y=0.14)

# (b) Exercise 9.5: Gaussian efficiency vs Huber constant c
ax = axes[1]
c_grid = np.linspace(0.25, 2.6, 200)
eff_curve = [huber_gaussian_efficiency(cv) for cv in c_grid]
ax.plot(c_grid, eff_curve, color=ep.COLORS["cobalt"], label="Gaussian efficiency $e(c)$")
ax.plot([c_90, c_95], [0.90, 0.95], "o", color=ep.COLORS["crimson"], zorder=5)
ax.annotate(f"$c_{{90}} = {c_90:.3f}$", xy=(c_90, 0.90), xytext=(c_90 + 0.25, 0.83), arrowprops={"arrowstyle": "->", "lw": 0.8})
ax.annotate(f"$c_{{95}} = {c_95:.3f}$", xy=(c_95, 0.95), xytext=(c_95 + 0.22, 0.89), arrowprops={"arrowstyle": "->", "lw": 0.8})
ax.axhline(2.0 / np.pi, color="0.3", ls=":", lw=1.0, label=r"median limit $2/\pi$")
ax.set_xlabel("Huber tuning constant $c$ (-)")
ax.set_ylabel("asymptotic Gaussian efficiency (-)")
ax.set_ylim(0.60, 1.02)
ax.legend(loc="lower right", bbox_to_anchor=(0.98, 0.12), fontsize=8.1)
ep.panel_label(ax, "(b)")
plt.show()

# %% [markdown]
# ### How to Read the Figure
#
# * **Panel `(a)` (Exercise 9.3 asymmetric contamination):** One-sided $+5\,\sigma$
#   blunders pull the arithmetic mean linearly $(+5\varepsilon)$, whereas the
#   median, $10\,\%$ trimmed mean, and Huber M-estimator bound the induced bias
#   to roughly a third of the mean's drift.
# * **Panel `(b)` (Exercise 9.5 robustness–efficiency curve):** Lowering Huber's
#   cutoff from $c_{95} = 1.345$ to $c_{90} = 0.982$ trades $5\,\%$ of clean
#   Gaussian efficiency for stronger outlier down-weighting towards the
#   $c \to 0^+$ median limit $2/\pi = 0.637$.
#
# ***
#
# [← Chapter 08 Solutions](08_solutions.ipynb) &nbsp;·&nbsp; [Chapter 10 Solutions →](10_solutions.ipynb)
