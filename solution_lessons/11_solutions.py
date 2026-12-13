# %% [markdown]
# # Chapter 11 — Worked Solutions: Fitting a straight line
#
# [← Back to Chapter 11](../notebooks/part3_data_analysis/11_fitting_a_straight_line.ipynb)
#
# Complete analytical derivations, executable verification code, quantitative
# `assert` checks, and diagnostic figures for all four exercises in Chapter 11.

# %%
from scipy import stats

if (_ip := sys.modules.get("IPython")) is not None and (_sh := _ip.get_ipython()) is not None:
    _sh.run_line_magic("matplotlib", "inline")
    ep.use_style()

rng = np.random.default_rng(1011)

# %% [markdown]
# ## Exercise 11.1 — Range contraction versus sample-size reduction
#
# **Problem.** Refit the ten-point spring dataset of Section 11.3 using only the
# five smallest loads (from $50\,\mathrm{g}$ to $250\,\mathrm{g}$ inclusive). Compute the exact
# ratio $\sqrt{S_{xx,10} / S_{xx,5}}$, compare with $u_k^{(5)} / u_k^{(10)}$, and
# explain why $u_k$ grows by nearly $2.9\times$ rather than $\sqrt{2}$.
#
# **Derivation.** For $N$ equally spaced loads $F_i = i\,\Delta F$ $(i = 1, \dots, N)$,
# the centered sum of squares is
#
# $$ S_{xx}(N) = (\Delta F)^2 \sum_{i=1}^{N}\left(i - \frac{N + 1}{2}\right)^2
#    = \frac{N(N^2 - 1)}{12}\,(\Delta F)^2 . $$
#
# Halving $N$ from $10$ to $5$ at fixed step $\Delta F$ both halves the number of
# points *and* cuts the lever-arm span by more than half, giving the exact
# theoretical uncertainty inflation ratio
#
# $$ \sqrt{\frac{S_{xx}(10)}{S_{xx}(5)}} = \sqrt{\frac{10 \times 99}{5 \times 24}}
#    = \sqrt{\frac{990}{120}} = \sqrt{8.25} \approx 2.8723 \gg \sqrt{2} . $$

# %%
# Reproduce exact Chapter 11 spring dataset (seed = 4)
rng_ch11 = np.random.default_rng(4)
g = 9.81
k_true, x0_true, sigma_x = 25.0, 0.0320, 0.0010
mass = np.arange(50, 501, 50) * 1e-3
F10 = mass * g
x10 = x0_true + F10 / k_true + rng_ch11.normal(0.0, sigma_x, F10.size)

fit10 = ep.linear_fit(F10, x10)
fit5 = ep.linear_fit(F10[:5], x10[:5])

k10 = 1.0 / fit10.slope
u_k10 = k10 * fit10.u_slope / fit10.slope
k5 = 1.0 / fit5.slope
u_k5 = k5 * fit5.u_slope / fit5.slope

Sxx_10 = float(np.sum((F10 - F10.mean()) ** 2))
Sxx_5 = float(np.sum((F10[:5] - F10[:5].mean()) ** 2))
exact_ratio = float(np.sqrt(Sxx_10 / Sxx_5))

# Also compare using known sigma_x so random s_3 vs s_8 fluctuation is separated
fit10_known = ep.linear_fit(F10, x10, sigma=sigma_x)
fit5_known = ep.linear_fit(F10[:5], x10[:5], sigma=sigma_x)

print(f"10-load fit: k = {ep.format_result(k10, u_k10, 'N/m')}  (known-sigma u_b = {fit10_known.u_slope:.3e} m/N)")
print(f" 5-load fit: k = {ep.format_result(k5, u_k5, 'N/m')}  (known-sigma u_b = {fit5_known.u_slope:.3e} m/N)")
print(f"Exact sqrt(Sxx_10 / Sxx_5) = sqrt(8.25) = {exact_ratio:.4f}")
print(f"Empirical residual-based ratio u_k5 / u_k10 = {u_k5 / u_k10:.4f}")

assert np.isclose(exact_ratio, np.sqrt(8.25), rtol=1e-12)
assert np.isclose(fit5_known.u_slope / fit10_known.u_slope, exact_ratio, rtol=1e-12)
assert (u_k5 / u_k10) > 2.0  # far exceeds sqrt(2) = 1.414

# %% [markdown]
# ## Exercise 11.2 — Diagnosing mis-scaled error bars from $\chi^2_\nu$
#
# **Problem.** Halve all error bars in Section 11.4's eight-temperature weighted
# fit and refit. Determine how $(\hat{a}, \hat{b})$, $(u_a, u_b)$, and $\chi^2_\nu$
# scale, compute the p-value, and state the experimental diagnosis.
#
# **Derivation.** Multiplying every $\sigma_i \mapsto \frac{1}{2}\sigma_i$ scales
# every weight $w_i \mapsto 4 w_i$. Because $\hat{b}$ and $\hat{a}$ depend only
# on *relative* weights $w_i / \sum w_j$, the best-fit line is completely
# unchanged. Meanwhile $(\mathsf{A}^{\mathsf{T}}\mathsf{W}\mathsf{A})^{-1}$
# scales by $1/4$, halving $u_a$ and $u_b$, while $\chi^2 = \sum w_i r_i^2$ and
# $\chi^2_\nu$ *quadruple* $(\chi^2_\nu \approx 4)$. In a real experiment,
# unstructured residuals paired with $\chi^2_\nu \approx 4$ indicate that the
# experimenter underestimated the random measurement uncertainties by roughly a
# factor of two (whereas structured residuals would indicate a wrong model).

# %%
T_bath = np.linspace(20.0, 90.0, 8)
sigma_y = 0.05 + 0.04 * np.arange(8)
y_rate = 1.2 + 0.085 * T_bath + rng.normal(0.0, sigma_y)

fit_orig = ep.linear_fit(T_bath, y_rate, sigma=sigma_y)
fit_half = ep.linear_fit(T_bath, y_rate, sigma=0.5 * sigma_y)
p_half = float(stats.chi2.sf(fit_half.chi2, fit_half.dof))

print(f"Original sigma : a = {fit_orig.intercept:.4f} +/- {fit_orig.u_intercept:.4f}, b = {fit_orig.slope:.5f} +/- {fit_orig.u_slope:.5f}, chi2_red = {fit_orig.chi2_red:.2f}")
print(f"Halved sigma   : a = {fit_half.intercept:.4f} +/- {fit_half.u_intercept:.4f}, b = {fit_half.slope:.5f} +/- {fit_half.u_slope:.5f}, chi2_red = {fit_half.chi2_red:.2f} (p = {p_half:.4e})")

assert np.isclose(fit_half.intercept, fit_orig.intercept, rtol=1e-12)
assert np.isclose(fit_half.slope, fit_orig.slope, rtol=1e-12)
assert np.isclose(fit_half.u_intercept, 0.5 * fit_orig.u_intercept, rtol=1e-12)
assert np.isclose(fit_half.u_slope, 0.5 * fit_orig.u_slope, rtol=1e-12)
assert np.isclose(fit_half.chi2_red, 4.0 * fit_orig.chi2_red, rtol=1e-12)

# %% [markdown]
# ## Exercise 11.3 — Linearised capacitor discharge: unweighted versus weighted $\ln V$
#
# **Problem.** Simulate $3000$ ten-point discharging-capacitor datasets
# $V(t) = V_0 e^{-t/\tau} + \varepsilon$ (with $V_0 = 5.0\,\mathrm{V}$,
# $\tau = 2.0\,\mathrm{s}$, and $\sigma_V = 0.04\,\mathrm{V}$ on $t \in [0, 5]\,\mathrm{s}$ uniformly)
# and compare unweighted fits versus weighted fits (using $\sigma_V / V_i$ uncertainties) of $\ln V$
# against $t$.
#
# **Derivation.** At $t = 0$, $\sigma_{\ln V} = \sigma_V / V_0 = 0.008$, whereas
# at $t = 5\,\mathrm{s}$, $V(5) \approx 0.41\,\mathrm{V}$ gives
# $\sigma_{\ln V} \approx 0.098$ — more than $12\times$ noisier in log space
# (over $150\times$ smaller inverse-variance weight). Unweighted OLS treats the
# noisy late-time points as equal in precision to $t = 0$, inflating the scatter
# of $\hat{\tau} = -1/\hat{b}$ by more than a factor of two.

# %%
V0_true, tau_true, sig_V = 5.0, 2.0, 0.04
t_cap = np.linspace(0.0, 5.0, 10)
n_mc_cap = 3000
tau_unw = np.empty(n_mc_cap)
tau_wgt = np.empty(n_mc_cap)

for i in range(n_mc_cap):
    V_obs = V0_true * np.exp(-t_cap / tau_true) + rng.normal(0.0, sig_V, t_cap.size)
    ok = V_obs > 0.0
    fu = ep.linear_fit(t_cap[ok], np.log(V_obs[ok]))
    fw = ep.linear_fit(t_cap[ok], np.log(V_obs[ok]), sigma=sig_V / V_obs[ok])
    tau_unw[i] = -1.0 / fu.slope
    tau_wgt[i] = -1.0 / fw.slope

sd_unw = float(tau_unw.std(ddof=1))
sd_wgt = float(tau_wgt.std(ddof=1))

print(f"Unweighted ln(V) fit: mean tau = {tau_unw.mean():.4f} s, std = {sd_unw:.4f} s")
print(f"Weighted   ln(V) fit: mean tau = {tau_wgt.mean():.4f} s, std = {sd_wgt:.4f} s")
print(f"Precision improvement factor sd_unw / sd_wgt = {sd_unw / sd_wgt:.2f}x")

assert sd_wgt < 0.55 * sd_unw

# %% [markdown]
# ## Exercise 11.4 — Extrapolation hazard at double the calibration load
#
# **Problem.** Use `fit.predict(10.0)` on the ten-point spring fit to predict
# pointer position and uncertainty at $F = 10.0\,\mathrm{N}$, and explain why
# this extrapolated number warrants caution even beyond its widened error bar.
#
# **Derivation.** From $u(\hat{x}(F_0)) = s\sqrt{1/N + (F_0 - \bar{F})^2 / S_{xx}}$,
# moving from the centroid $\bar{F} = 2.70\,\mathrm{N}$ out to $F_0 = 10.0\,\mathrm{N}$
# (more than five half-spans away) expands the statistical uncertainty by
# nearly $6\times$. Far more critically, statistical error propagation assumes
# Hooke's linear law remains valid at $10\,\mathrm{N}$: in reality a real coil
# spring may stiffen nonlinearly, reach coil bind, or yield plastically beyond
# its $4.9\,\mathrm{N}$ tested domain. Under the mild quadratic stiffening model
# of Section 11.3 $(-24\,\mathrm{mm}\,(F/F_{\max})^2)$, the unmodelled systematic
# departure at $10\,\mathrm{N}$ reaches nearly $100\,\mathrm{mm}$ — over $50\times$
# larger than the extrapolated statistical error bar.

# %%
x_pred10, u_pred10 = fit10.predict(10.0)
x_cent, u_cent = fit10.predict(float(F10.mean()))
stiff_departure_mm = 0.024 * ((10.0 / F10.max()) ** 2) * 1e3

print(f"At centroid F = {F10.mean():.2f} N : x = {x_cent * 1e3:.2f} +/- {u_cent * 1e3:.2f} mm")
print(f"Extrapolated F = 10.00 N : x = {x_pred10 * 1e3:.2f} +/- {u_pred10 * 1e3:.2f} mm")
print(f"Statistical uncertainty inflation u(10 N) / u(centroid) = {u_pred10 / u_cent:.2f}x")
print(f"Unmodelled stiffening shift at 10 N                     = -{stiff_departure_mm:.1f} mm")

assert u_pred10 > 5.0 * u_cent
assert stiff_departure_mm > 40.0 * (u_pred10 * 1e3)

# %%
fig, axes = ep.figure(1, 2)

# (a) Exercise 11.3: Sampling distributions of tau from unweighted vs weighted ln(V)
ax = axes[0]
bins_tau = np.linspace(1.70, 2.30, 61)
ax.hist(tau_unw, bins=bins_tau, density=True, histtype="step", lw=1.5, color=ep.COLORS["crimson"], label="unweighted $\\ln V$ fit")
ax.hist(tau_wgt, bins=bins_tau, density=True, color=ep.COLORS["sky"], edgecolor="none", label="weighted $\\ln V$ fit")
ax.axvline(tau_true, color="0.2", ls="--", lw=1.1, label=r"true $\tau = 2.00$ s")
ax.set_xlabel(r"estimated time constant $\hat{\tau}$ (s)")
ax.set_ylabel(r"probability density ($\mathrm{s}^{-1}$)")
ax.legend(loc="upper right", fontsize=8.0)
ep.panel_label(ax, "(a)")

# (b) Exercise 11.1 & 11.4: 5-load vs 10-load fit and extrapolation out to 10 N
ax = axes[1]
F_ext = np.linspace(0.0, 10.2, 200)
y10_g, u10_g = fit10.predict(F_ext)
y5_g, u5_g = fit5.predict(F_ext)
y_stiff_true = x0_true + F_ext / k_true - 0.024 * (F_ext / F10.max()) ** 2

ax.fill_between(F_ext, (y5_g - 2 * u5_g) * 1e3, (y5_g + 2 * u5_g) * 1e3, color=ep.COLORS["peach"], alpha=0.75, label="5-load $\\pm 2u$ band")
ax.fill_between(F_ext, (y10_g - 2 * u10_g) * 1e3, (y10_g + 2 * u10_g) * 1e3, color=ep.COLORS["sky"], alpha=0.85, label="10-load $\\pm 2u$ band")
ax.plot(F_ext, y10_g * 1e3, color=ep.COLORS["cobalt"], lw=1.4, label="10-load linear fit")
ax.plot(F_ext, y_stiff_true * 1e3, "--", color=ep.COLORS["crimson"], lw=1.4, label="stiffening spring truth")
ax.plot(F10, x10 * 1e3, "o", color="0.2", ms=4.0)
ax.set_xlabel("load $F$ (N)")
ax.set_ylabel("pointer position $x$ (mm)")
ax.legend(loc="upper left", fontsize=7.8)
ep.panel_label(ax, "(b)", x=0.88, y=0.14)
plt.show()

# %% [markdown]
# ### How to Read the Figure
#
# * **Panel `(a)` (Exercise 11.3 transformed weights):** Weighting $\ln V_i$ by
#   $V_i^2 / \sigma_V^2$ suppresses noisy late-time decay readings and narrows
#   the sampling spread of $\hat{\tau}$ by more than half compared with
#   unweighted log-regression.
# * **Panel `(b)` (Exercises 11.1 and 11.4 lever-arm and extrapolation risks):**
#   Restricting calibration to the five smallest loads widens the $\pm 2u$ cone
#   nearly threefold (peach vs sky band), while extrapolating to $F = 10\,\mathrm{N}$
#   exposes how physical departure from Hooke's law (dashed crimson curve) can
#   dwarf even a properly propagated statistical uncertainty cone.
#
# ***
#
# [← Chapter 10 Solutions](10_solutions.ipynb) &nbsp;·&nbsp; [Chapter 12 Solutions →](12_solutions.ipynb)
