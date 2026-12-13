# %% [markdown]
# # Chapter 1 — Worked Solutions: Measurements, errors and how to report a result
#
# [← Back to Chapter 1](../notebooks/part1_measurement/01_measurement_and_uncertainty.ipynb)
#
# Complete analytical derivations, executable verification code and diagnostic
# figures for all four exercises in Chapter 1.

# %%
from scipy import stats

if (_ip := sys.modules.get("IPython")) is not None and (_sh := _ip.get_ipython()) is not None:
    _sh.run_line_magic("matplotlib", "inline")
    ep.use_style()

rng = np.random.default_rng(1001)

# %% [markdown]
# ## Exercise 1.1 — Digital thermometer resolution vs accuracy specification
#
# **Problem.** A digital thermometer reads $T = 23.4\ ^\circ\text{C}$ without
# flickering $(\delta = 0.1\ ^\circ\text{C})$, and the manufacturer quotes an
# accuracy limit of $\pm 0.5\ ^\circ\text{C}$. Find $u_{\text{res}}$,
# $u_{\text{acc}}$ (rectangular) and $u_c$, and identify which dominates.
#
# **Derivation.**
#
# 1. Because the display steps by $\delta = 0.1\ ^\circ\text{C}$ and never
#    flickers, the rounding error lies uniformly in
#    $[-\delta / 2, +\delta / 2] = [-0.05, +0.05]\ ^\circ\text{C}$:
#
#    $$ u_{\text{res}} = \frac{\delta}{\sqrt{12}} = \frac{0.1}{\sqrt{12}}\ ^\circ\text{C} \approx 0.0289\ ^\circ\text{C} . $$
#
# 2. Treating the manufacturer's symmetric bound $a = 0.5\ ^\circ\text{C}$ as a
#    rectangular Type B interval gives
#
#    $$ u_{\text{acc}} = \frac{a}{\sqrt{3}} = \frac{0.5}{\sqrt{3}}\ ^\circ\text{C} \approx 0.2887\ ^\circ\text{C} . $$
#
# 3. Combining the two independent Type B terms in quadrature gives
#
#    $$ u_c = \sqrt{u_{\text{res}}^2 + u_{\text{acc}}^2} = \sqrt{\frac{0.01}{12} + \frac{0.25}{3}} \approx 0.2901\ ^\circ\text{C} . $$
#
#    The accuracy term is ten times larger in standard deviation and accounts
#    for $u_{\text{acc}}^2 / u_c^2 = 100 / 101 \approx 99.0\ \%$ of the total
#    variance; reported to two significant figures in $u_c$,
#    $T = 23.40 \pm 0.29\ ^\circ\text{C}$ (or $23.4 \pm 0.3\ ^\circ\text{C}$ at
#    one figure, matching the tenth-of-a-degree display).

# %%
T_reading = 23.4
delta_T = 0.1
a_acc = 0.5

u_res = float(delta_T / np.sqrt(12.0))
u_acc = float(a_acc / np.sqrt(3.0))
u_c = float(np.hypot(u_res, u_acc))
acc_var_share = float(u_acc**2 / u_c**2)

print(f"u_resolution : {u_res:.4f} degC")
print(f"u_accuracy   : {u_acc:.4f} degC")
print(f"u_combined   : {u_c:.4f} degC  (accuracy variance share = {acc_var_share:.2%})")
print("reported (2 sig figs) :", ep.format_result(T_reading, u_c, "degC", sig=2))
print("reported (1 sig fig)  :", ep.format_result(T_reading, u_c, "degC", sig=1))

assert abs(u_acc / u_res - 10.0) < 1e-12
assert abs(acc_var_share - 100.0 / 101.0) < 1e-12

# %% [markdown]
# ## Exercise 1.2 — GUM two-significant-figure rounding and formatting
#
# **Problem.** Round and report $1.23456 \pm 0.0789\ \text{V}$,
# $299\,792.458 \pm 1.2\ \text{km s}^{-1}$ and
# $6.0221\times 10^{23} \pm 3.1\times 10^{20}\ \text{mol}^{-1}$, and verify
# with `ep.format_result`.
#
# **Derivation.** Keeping two significant figures in $u$:
#
# * $u = 0.0789 \to 0.079$ (three decimal places), so $1.23456 \to 1.235$:
#   $1.235 \pm 0.079\ \text{V}$ or $1.235(79)\ \text{V}$.
# * $u = 1.2$ already has two significant figures (one decimal place), so
#   $299\,792.458 \to 299\,792.5$: $(2.997925 \pm 0.000012)\times 10^{5}\ \text{km s}^{-1}$
#   in scientific notation or $299792.5 \pm 1.2\ \text{km s}^{-1}$ in fixed
#   notation.
# * Factoring out $10^{23}$ gives $(6.0221 \pm 0.0031)\times 10^{23}\ \text{mol}^{-1}$,
#   where $0.0031$ has two significant figures at the fourth decimal place of
#   the mantissa, or $6.0221(31)\times 10^{23}\ \text{mol}^{-1}$.

# %%
cases_12 = [
    (1.23456, 0.0789, "V", False, "1.235 ± 0.079 V"),
    (299_792.458, 1.2, "km/s", False, "299792.5 ± 1.2 km/s"),
    (6.0221e23, 3.1e20, "1/mol", True, "(6.0221 ± 0.0031) × 10^23 1/mol"),
]
for val, unc, unit, sci_flag, expected in cases_12:
    formatted = ep.format_result(val, unc, unit, sig=2, sci=sci_flag)
    concise = ep.format_concise(val, unc, unit, sig=2, sci=sci_flag)
    print(f"{formatted:<36s} | concise: {concise}")
    assert formatted == expected

# %% [markdown]
# ## Exercise 1.3 — Quadrature dominance of the largest term
#
# **Problem.** Three independent uncertainty contributions are $u_1 = 0.50$,
# $u_2 = 0.20$ and $u_3 = 0.10$. Compute $u_c$ and find how much $u_c$ falls if
# $u_3$ is eliminated completely.
#
# **Derivation.**
#
# $$ u_c = \sqrt{0.50^2 + 0.20^2 + 0.10^2} = \sqrt{0.25 + 0.04 + 0.01} = \sqrt{0.30} \approx 0.54772 . $$
#
# Setting $u_3 = 0$ leaves
#
# $$ u_{c,\text{no }3} = \sqrt{0.50^2 + 0.20^2} = \sqrt{0.29} \approx 0.53852 . $$
#
# Eliminating $u_3$ reduces $u_c$ by only $0.00921$, or $1.68\ \%$ (because
# $u_3^2 / u_c^2 = 0.01 / 0.30 = 3.33\ \%$ of the variance, and for small
# shares $\Delta u_c / u_c \approx \frac{1}{2} u_3^2 / u_c^2$ holds).

# %%
u_terms = np.array([0.50, 0.20, 0.10])
uc_all = float(np.linalg.norm(u_terms))
uc_drop_smallest = float(np.linalg.norm(u_terms[:2]))
abs_drop = uc_all - uc_drop_smallest
rel_drop = abs_drop / uc_all

print(f"combined u_c (all three)          : {uc_all:.5f}")
print(f"combined u_c (without u_3 = 0.10) : {uc_drop_smallest:.5f}")
print(f"reduction                         : {abs_drop:.5f} ({rel_drop:.2%})")

assert abs(uc_all - np.sqrt(0.30)) < 1e-14
assert abs(uc_drop_smallest - np.sqrt(0.29)) < 1e-14
assert rel_drop < 0.02

# %% [markdown]
# ## Exercise 1.4 — Detecting and classifying linear instrument drift
#
# **Problem.** Simulate $N = 30$ readings with true value $x_{\text{true}} = 10$,
# random Gaussian noise $\sigma = 0.05$, and a bias that drifts linearly across
# the sequence, $b_k = \alpha\,(k - 1)$ with $\alpha = 0.02$ per reading
# $(k = 1, \dots, 30)$. Classify the drift and demonstrate how to detect it from
# the readings alone.
#
# **Analysis.** A deterministic time-dependent drift $b_k = \alpha\,(k - 1)$ is
# a **systematic** effect: it shifts the expectation value of reading $k$ to
# $x_{\text{true}} + \alpha\,(k - 1)$ and shifts the sample mean by
# $\bar{b} = \frac{1}{2}\alpha\,(N - 1) = +0.290$. If an analyst ignores time
# ordering and collapses the $30$ numbers into a histogram, the drift inflates
# the apparent sample variance to
#
# $$ \langle s^2 \rangle = \sigma^2 + \frac{\alpha^2 N (N + 1)}{12} \approx 0.05^2 + 0.02^2 \frac{30 \times 31}{12} = 0.0025 + 0.0310 = 0.0335 , $$
#
# masquerading as wide random scatter $(s \approx 0.183 \gg \sigma = 0.05)$.
# Plotting readings in acquisition order or testing the linear regression slope
# $\hat{\alpha}$ against reading index $k$ immediately exposes the trend
# (with $t$ statistic exceeding 15), while the variance of successive first differences
# $\operatorname{var}(x_{k+1} - x_k) / 2 \approx \sigma^2 + \frac{1}{2}\alpha^2$
# recovers the true short-term repeatability $\sigma \approx 0.05$.

# %%
N_drift = 30
idx = np.arange(1, N_drift + 1, dtype=float)
x_true_0 = 10.0
sigma_rand = 0.05
alpha_drift = 0.02

y_steady = x_true_0 + rng.normal(0.0, sigma_rand, N_drift)
y_drift = x_true_0 + alpha_drift * (idx - 1.0) + rng.normal(0.0, sigma_rand, N_drift)

mean_d, s_naive, sem_naive = ep.mean_sem(y_drift)
fit_drift = ep.linear_fit(idx - 1.0, y_drift, sigma=np.full(N_drift, sigma_rand))
slope_est, intercept_est = float(fit_drift.slope), float(fit_drift.intercept)
u_slope = float(fit_drift.u_slope)
r_pearson, p_trend = stats.pearsonr(idx, y_drift)
sigma_allan = float(np.sqrt(0.5 * np.mean(np.diff(y_drift) ** 2)))

print(f"naive pooled mean +/- SEM : {mean_d:.3f} +/- {sem_naive:.3f}  (naive s = {s_naive:.3f} vs true sigma = {sigma_rand:.3f})")
print(f"linear trend slope        : {slope_est:.4f} +/- {u_slope:.4f} per reading (true {alpha_drift:.4f}, p = {p_trend:.2e})")
print(f"intercept at k = 1        : {intercept_est:.3f} +/- {fit_drift.u_intercept:.3f} (true {x_true_0:.3f})")
print(f"pair-difference sigma est : {sigma_allan:.4f} (true short-term sigma = {sigma_rand:.4f})")

assert s_naive > 2.5 * sigma_rand
assert abs(slope_est - alpha_drift) < 3.0 * u_slope
assert p_trend < 1e-10
assert abs(sigma_allan - sigma_rand) < 0.025

fig, axes = ep.figure(1, 2)

# (a) Variance dominance in Exercises 1.1 and 1.3
ax = axes[0]
labels_bar = ["Ex 1.1\nresolution", "Ex 1.1\naccuracy", "Ex 1.3\n$u_1=0.5$", "Ex 1.3\n$u_2=0.2$", "Ex 1.3\n$u_3=0.1$"]
shares_bar = [
    100.0 * u_res**2 / u_c**2,
    100.0 * u_acc**2 / u_c**2,
    100.0 * u_terms[0] ** 2 / uc_all**2,
    100.0 * u_terms[1] ** 2 / uc_all**2,
    100.0 * u_terms[2] ** 2 / uc_all**2,
]
cols_bar = [
    ep.COLORS["cerulean"],
    ep.COLORS["crimson"],
    ep.COLORS["cobalt"],
    ep.COLORS["cerulean"],
    ep.COLORS["sky"],
]
ax.bar(labels_bar, shares_bar, color=cols_bar, width=0.56)
for i_b, v_b in enumerate(shares_bar):
    ax.text(i_b, v_b + 2.0, f"{v_b:.1f}%", ha="center", va="bottom", fontsize=8.0)
ax.set_xlabel("uncertainty component (-)")
ax.set_ylabel("share of combined variance (%)")
ax.set_ylim(0.0, 112.0)
ax.tick_params(axis="x", which="minor", bottom=False, top=False)
ep.panel_label(ax, "(a)")

# (b) Time-ordered diagnostic of linear drift vs stationary readings (Exercise 1.4)
ax = axes[1]
ax.plot(idx, y_steady, "o", ms=4.0, color=ep.COLORS["cerulean"], label="stationary readings")
ax.plot(idx, y_drift, "s", ms=4.0, color=ep.COLORS["crimson"], label="drifting readings")
ax.plot(
    idx,
    intercept_est + slope_est * (idx - 1.0),
    "-",
    color=ep.COLORS["cobalt"],
    lw=1.5,
    label="fitted linear drift",
)
ax.axhline(x_true_0, color="#222222", ls=":", lw=1.0, label="true initial value")
ax.set_xlabel("reading index $k$ (-)")
ax.set_ylabel("instrument reading (-)")
ax.set_xlim(0.0, 31.5)
ax.set_ylim(9.80, 10.90)
ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.88))
ep.panel_label(ax, "(b)")
plt.show()

# %% [markdown]
# ### How to Read the Figure
#
# * **Panel `(a)` (variance budget shares for Exercises 1.1 and 1.3):**
#   Quadratic dominance of the largest contributor — the $\pm 0.5\ ^\circ\text{C}$
#   accuracy limit accounts for $99.0\ \%$ of the thermometer variance in
#   Exercise 1.1, and $u_1 = 0.50$ accounts for $83.3\ \%$ of the three-term
#   variance in Exercise 1.3 while $u_3 = 0.10$ contributes just $3.3\ \%$.
# * **Panel `(b)` (run-order drift diagnostic for Exercise 1.4):** Stationary
#   readings (cerulean circles) scatter symmetrically around $x_{\text{true}} = 10$
#   (dotted line), whereas linearly drifting readings (crimson squares) climb
#   along the fitted trend line (solid cobalt), demonstrating why time-series
#   inspection is mandatory before computing $s / \sqrt{N}$.
#
# ***
#
# **Next Solutions:** [Chapter 2 — Worked Solutions](02_solutions.ipynb)
