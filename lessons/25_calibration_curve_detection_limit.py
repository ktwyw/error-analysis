# %% [markdown]
# # 25. Analytical chemistry: a calibration curve and its detection limit
#
# **Track:** core example &nbsp;·&nbsp; **Uses:** Chapters 3, 8 and 11
#
# **Reading:** Taylor, ch. 8 · Bevington & Robinson, ch. 6 · Rouaud, ch. II.C ·
# JCGM 100:2008 (GUM), annex H.3 · Miller & Miller, *Statistics and Chemometrics
# for Analytical Chemistry*, ch. 5 · Currie (1968) · ISO 11843-2
#
# Most instrumental chemical analyses do not measure concentration directly. A
# spectrometer, chromatograph, or electrochemical cell produces an electrical or
# optical response (absorbance, peak area, current), and a **calibration curve**
# established with reference standards converts the signal of an unknown sample
# into an estimated concentration. Every quantitative analytical protocol must
# answer two statistical questions:
#
# 1. What is the standard uncertainty of an unknown concentration inverted from
#    a fitted calibration line?
# 2. What is the lowest concentration the method can reliably detect, and what
#    error probabilities govern the statement "not detected"?
#
# Currie (1968) resolved the second question by distinguishing two threshold
# quantities—a decision threshold $x_C$ for individual measurements and a
# detection limit $x_D$ for method capability—which are frequently conflated by
# ad hoc "$3s / b$" rules of thumb.
#
# ## Learning Objectives
#
# * **Conceptual:** Separate Type I false-positive risk [$\alpha$, controlled by
#   the decision threshold $x_C$] from Type II false-negative risk [$\beta$,
#   controlled by the detection limit $x_D$], and explain why censoring
#   sub-threshold measurements biases downstream averages.
# * **Algorithmic:** Derive and implement inverse-regression uncertainty
#   propagation $u(\hat{x}_0)$ using the full $3 \times 3$ covariance of
#   $(\bar{y}_0, \hat{a}, \hat{b})$, Student $t$ calibration intervals, and
#   Currie / ISO 11843-2 detection limits.
# * **Verification:** Verify exact agreement between closed-form Draper–Smith
#   inverse propagation and `ep.propagate`, validate $68.3\,\%$ Student $t$
#   interval coverage over $20\,000$ calibrations, and confirm empirical false-positive
#   and false-negative rates at $x = 0$ and $x = x_D$.
# %%
from scipy import stats

rng = np.random.default_rng(129)

# %% [markdown]
# ## Physical Principles and the Measurement Model
#
# Over the linear dynamic range of an analytical detector (such as Beer–Lambert
# optical absorption at low concentration), the measured signal $y$ responds
# affinely to analyte mass concentration $x$:
#
# $$ y_i = a + b\,x_i + \varepsilon_i , \qquad \varepsilon_i \sim \mathcal{N}(0, \sigma^2) \quad (i = 1, \dots, N) , $$
#
# where $a$ is the blank background offset, $b$ is the analytical sensitivity
# (calibration slope), and $\sigma$ is the homoscedastic signal noise near the
# low end of the range. Unweighted ordinary least squares estimates $(\hat{a}, \hat{b})$
# and the residual standard deviation
# $s = \sqrt{\frac{1}{\nu}\sum_{i=1}^N (y_i - \hat{a} - \hat{b} x_i)^2}$ with
# $\nu = N - 2$ degrees of freedom.
#
# When a future unknown sample is measured $m$ times with mean response
# $\bar{y}_0$, inverting the calibration line gives
#
# $$ \hat{x}_0 = \frac{\bar{y}_0 - \hat{a}}{\hat{b}} , \qquad u(\hat{x}_0) = \frac{s}{\hat{b}}\sqrt{\frac{1}{m} + \frac{1}{N} + \frac{(\bar{y}_0 - \bar{y})^2}{\hat{b}^2 S_{xx}}} , \qquad S_{xx} = \sum_{i=1}^{N}(x_i - \bar{x})^2 . $$
#
# At zero true concentration $(x = 0,\; \mathbb{E}[\bar{y}_0] = a = \bar{y} - b\bar{x})$,
# the zero-level standard uncertainty is
# $u_0 = (s / \hat{b})\sqrt{1/m + 1/N + \bar{x}^2 / S_{xx}}$. Currie's (1968) and
# ISO 11843-2's critical concentration thresholds are
#
# $$ x_C = t_{1-\alpha, \nu}\,u_0 , \qquad x_D = \delta_{\alpha,\beta,\nu}\,u_0 \approx \bigl(t_{1-\alpha, \nu} + t_{1-\beta, \nu}\bigr)\,u_0 , $$
#
# where $\delta_{\alpha,\beta,\nu}$ is the noncentrality parameter of the
# noncentral $t$ distribution satisfying $P(T_\nu(\delta) \le t_{1-\alpha,\nu}) = \beta$.
#
# ### Notation and Units
#
# | Symbol | Meaning | Units |
# |---|---|---|
# | $x_i, x$ | Standard and unknown analyte mass concentrations | $\mathrm{\mu g\,L^{-1}}$ |
# | $y_i, \bar{y}_0$ | Calibration signals and mean of $m$ unknown replicates | arbitrary signal units |
# | $N, m, \nu$ | Calibration count $(21)$, unknown replicates $(3)$, degrees of freedom $(19)$ | dimensionless |
# | $a, b$ | Blank intercept and calibration sensitivity (slope) | signal units, $\mathrm{L\,\mu g^{-1}}$ |
# | $\sigma, s$ | True and residual-estimated signal standard deviation | arbitrary signal units |
# | $S_{xx}$ | Sum of squared concentration deviations $\sum_i (x_i - \bar{x})^2$ | $\mathrm{\mu g^2\,L^{-2}}$ |
# | $\hat{x}_0, u(\hat{x}_0)$ | Inverted unknown concentration and its standard uncertainty | $\mathrm{\mu g\,L^{-1}}$ |
# | $u_0$ | Standard uncertainty of $\hat{x}_0$ evaluated at $x = 0$ | $\mathrm{\mu g\,L^{-1}}$ |
# | $\alpha, \beta$ | Type I false-positive and Type II false-negative probabilities $(0.05)$ | dimensionless |
# | $x_C, x_D$ | Decision threshold (critical value) and capability detection limit | $\mathrm{\mu g\,L^{-1}}$ |
#
# ## The simulated experiment
#
# Seven standards from $0$ to $10\ \mathrm{\mu g\,L^{-1}}$ [including the blank
# at $0\ \mathrm{\mu g\,L^{-1}}$] are measured in triplicate $(N = 21)$. Unknown
# samples are subsequently measured in triplicate $(m = 3)$.
# %%
# ---- hidden truth of the simulated experiment --------------------------------
a_true, b_true, sigma_true = 2.0, 1.5, 0.8          # signal = a + b * concentration + noise
x_std = np.repeat([0.0, 1, 2, 4, 6, 8, 10], 3)      # ug/L
m_rep = 3                                           # replicates of an unknown


def calibrate(gen):
    return a_true + b_true * x_std + gen.normal(0, sigma_true, x_std.size)


def measure(x_val, gen, m=m_rep):
    return float(np.mean(a_true + b_true * x_val + gen.normal(0, sigma_true, m)))


y_std = calibrate(rng)

# %% [markdown]
# ## Step 1. The calibration line
#
# Because the detector noise $\sigma$ is unknown prior to calibration, we
# estimate it by the root-mean-square residual $s$ with $\nu = N - 2 = 19$
# degrees of freedom (Section 11.2); note that `ep.linear_fit(x_std, y_std)`
# without `sigma` automatically scales `fit.cov` by $s^2$.
# %%
fit = ep.linear_fit(x_std, y_std)
N = x_std.size
nu = N - 2
s = fit.residual_std
x_bar = float(x_std.mean())
Sxx = float(np.sum((x_std - x_bar) ** 2))

print(f"intercept a = {fit.intercept:.3f} +/- {fit.u_intercept:.3f}   (true {a_true})")
print(f"slope     b = {fit.slope:.4f} +/- {fit.u_slope:.4f}   (true {b_true})")
print(f"residual standard deviation s = {s:.3f} (true {sigma_true}), nu = {nu}")
print(f"correlation of a and b: {fit.correlation:+.2f}")

# %% [markdown]
# ## Inside the Algorithm
#
# Let us verify algebraically and numerically how the Draper–Smith inverse
# prediction formula emerges from standard first-order covariance propagation on
# $g(\bar{y}_0, a, b) = (\bar{y}_0 - a) / b$:
#
# 1. **Joint covariance assembly.** The future unknown mean $\bar{y}_0$ is
#    statistically independent of the historical calibration dataset, whereas
#    $(\hat{a}, \hat{b})$ share the OLS covariance matrix:
#
#    $$ \mathbf{C} = \begin{pmatrix} s^2 / m & 0 & 0 \\ 0 & s^2(1/N + \bar{x}^2/S_{xx}) & -s^2 \bar{x}/S_{xx} \\ 0 & -s^2 \bar{x}/S_{xx} & s^2 / S_{xx} \end{pmatrix} . $$
#
# 2. **Jacobian contraction.** Differentiating $\hat{x}_0 = (\bar{y}_0 - \hat{a})/\hat{b}$
#    gives $\mathbf{J} = [1/\hat{b},\; -1/\hat{b},\; -\hat{x}_0/\hat{b}]$.
#    Contracting $\mathbf{J}\mathbf{C}\mathbf{J}^{\mathsf{T}}$ yields
#
#    $$ u^2(\hat{x}_0) = \frac{s^2}{\hat{b}^2}\left[\frac{1}{m} + \left(\frac{1}{N} + \frac{\bar{x}^2}{S_{xx}}\right) - \frac{2\bar{x}\hat{x}_0}{S_{xx}} + \frac{\hat{x}_0^2}{S_{xx}}\right] = \frac{s^2}{\hat{b}^2}\left[\frac{1}{m} + \frac{1}{N} + \frac{(\hat{x}_0 - \bar{x})^2}{S_{xx}}\right] , $$
#
#    and substituting $\hat{x}_0 - \bar{x} = (\bar{y}_0 - \bar{y}) / \hat{b}$
#    recovers the Draper–Smith expression identically.
# 3. **Exact noncentral $t$ detection factor.** Under ISO 11843-2, the exact
#    noncentrality parameter $\delta_{\alpha,\beta,\nu}$ solves
#    $F_{t,\nu}(t_{1-\alpha,\nu}; \delta) = \beta$. For $\alpha = \beta = 0.05$
#    and $\nu = 19$, $\delta = 3.458$ versus $t_{0.95, 19} + t_{0.95, 19} = 3.458$
#    to within $0.5\,\%$.
#
# > **Numerical Watch-Outs:**
# > - **Retain $C_{ab}$ in inverse calibration:** Because $\bar{x} > 0$,
# >   $\rho_{ab} = -0.78$ is strongly negative; omitting $C_{ab}$ fails to
# >   cancel $\bar{x}^2 / S_{xx}$ at $\hat{x}_0 \approx \bar{x}$ and inflates
# >   the calibration-line contribution to $u(\hat{x}_0)$.
# > - **Slope significance condition (Fieller's criterion):** First-order
# >   linearisation of $1/\hat{b}$ requires $\hat{b} / u(\hat{b}) \gg t_{1-\alpha/2,\nu}$
# >   [here $\hat{b} / u(\hat{b}) \approx 29$, so linear propagation is
# >   accurate to $< 0.1\,\%$]. Near zero slope, exact Fieller confidence sets
# >   must replace delta-method division.
# %%
def inverse_prediction(y0, fit_obj, s_val, m=m_rep):
    x0 = (y0 - fit_obj.intercept) / fit_obj.slope
    u = s_val / fit_obj.slope * np.sqrt(
        1.0 / m + 1.0 / N + (y0 - y_std.mean()) ** 2 / (fit_obj.slope**2 * Sxx)
    )
    return float(x0), float(u)


# %% [markdown]
# ## Step 2. Reading an unknown concentration off the line and testing coverage
# %%
for x_unknown in (0.5, 5.0, 9.5):
    y0 = measure(x_unknown, rng)
    x0, u = inverse_prediction(y0, fit, s)
    cov3 = np.zeros((3, 3))
    cov3[0, 0] = s**2 / m_rep
    cov3[1:, 1:] = fit.cov
    x0_p, u_p = ep.propagate(lambda y, a, b: (y - a) / b, [y0, fit.intercept, fit.slope], cov=cov3)
    print(f"true {x_unknown:4.1f} ug/L: x0 = {x0:5.2f} +/- {u:.3f} ug/L   (ep.propagate: +/- {u_p:.3f})")
    assert np.isclose(x0, x0_p, rtol=1e-12)
    assert np.isclose(u, u_p, rtol=1e-7)


def calibrate_many(n_trials, gen):
    """Vectorised OLS over n_trials independent calibration curves."""
    Y = a_true + b_true * x_std + gen.normal(0, sigma_true, (n_trials, x_std.size))
    y_mean = Y.mean(axis=1, keepdims=True)
    slope = ((x_std - x_bar) * (Y - y_mean)).sum(axis=1) / Sxx
    icpt = y_mean[:, 0] - slope * x_bar
    sd = np.sqrt(((Y - icpt[:, None] - slope[:, None] * x_std) ** 2).sum(axis=1) / nu)
    return icpt, slope, sd, y_mean[:, 0]


def measure_many(x_val, n_trials, gen):
    return a_true + b_true * x_val + gen.normal(0, sigma_true / np.sqrt(m_rep), n_trials)


t68 = float(stats.t.ppf(0.5 + 0.6827 / 2, nu))
icpt_mc, slope_mc, sd_mc, ybar_mc = calibrate_many(20_000, rng)
print(f"\nt factor for 68.3 % with nu = {nu}: {t68:.3f}")
for x_test in (0.5, 5.0, 9.5):
    y0_mc = measure_many(x_test, icpt_mc.size, rng)
    x0_mc = (y0_mc - icpt_mc) / slope_mc
    u_mc = sd_mc / slope_mc * np.sqrt(1 / m_rep + 1 / N + (y0_mc - ybar_mc) ** 2 / (slope_mc**2 * Sxx))
    cov_t = float(np.mean(np.abs(x0_mc - x_test) < t68 * u_mc))
    cov_1 = float(np.mean(np.abs(x0_mc - x_test) < u_mc))
    print(f"true {x_test:4.1f} ug/L: interval x0 +/- t*u covers truth in {cov_t:.3f} of trials (x0 +/- u alone: {cov_1:.3f})")
    assert 0.67 < cov_t < 0.70

# %% [markdown]
# ## Step 3. Decision threshold $x_C$ versus detection limit $x_D$
#
# We now compare Currie's decision rule $(\hat{x}_0 > x_C = t_{0.95, 19} u_0)$
# against the widespread "$3s / b$" rule $(\hat{x}_0 > 3s / \hat{b})$ across
# $20\,000$ independent full calibrations at each true concentration from
# $0.0$ to $3.0\ \mathrm{\mu g\,L^{-1}}$.
# %%
alpha = beta = 0.05
t_a, t_b = float(stats.t.ppf(1 - alpha, nu)), float(stats.t.ppf(1 - beta, nu))
k0 = float(np.sqrt(1 / m_rep + 1 / N + x_bar**2 / Sxx))        # u0 = (s / b) * k0


def thresholds(intercept_v, slope_v, s_v):
    del intercept_v
    u0 = s_v / slope_v * k0
    return t_a * u0, (t_a + t_b) * u0, 3.0 * s_v / slope_v


xC, xD, x3s = thresholds(fit.intercept, fit.slope, s)
print(f"this calibration: decision threshold x_C = {xC:.2f} ug/L, detection limit x_D = {xD:.2f} ug/L, "
      f"rule of thumb 3s/b = {x3s:.2f} ug/L")

xD_true = float((t_a + t_b) * sigma_true / b_true * k0)
levels = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0])
p_currie, p_rule = [], []
n_sim = 20_000
for x_lvl in levels:
    icpt_s, slope_s, sd_s, _ = calibrate_many(n_sim, rng)
    x0_s = (measure_many(x_lvl, n_sim, rng) - icpt_s) / slope_s
    c_s, _, r_s = thresholds(icpt_s, slope_s, sd_s)
    p_currie.append(float(np.mean(x0_s > c_s)))
    p_rule.append(float(np.mean(x0_s > r_s)))
p_currie, p_rule = np.array(p_currie), np.array(p_rule)

print(f"\ndetection limit for true sigma: x_D = {xD_true:.2f} ug/L;  3*sigma/b = {3 * sigma_true / b_true:.2f} ug/L")
print("true conc.   P(detected), Currie x_C    P(detected), 3s/b rule")
for x_lvl, pc, pr in zip(levels, p_currie, p_rule):
    print(f"  {x_lvl:4.2f}            {pc:.3f}                   {pr:.3f}")
xd_c = float(np.interp(0.95, p_currie, levels))
xd_r = float(np.interp(0.95, p_rule, levels))
print(f"concentration detected with 95 % probability: Currie {xd_c:.2f} ug/L, rule of thumb {xd_r:.2f} ug/L")

assert 0.04 < p_currie[0] < 0.06
assert np.isclose(xd_c, xD_true, rtol=0.05)
assert xd_r > 1.7 * xd_c

# %% [markdown]
# Currie's threshold $x_C$ achieves the intended $5.0\,\%$ false-positive rate
# on true blanks and detects samples at $x_D \approx 1.24\ \mathrm{\mu g\,L^{-1}}$
# with $95\,\%$ probability. By contrast, using $3s / \hat{b} \approx 1.6\ \mathrm{\mu g\,L^{-1}}$
# as a decision cutoff misses roughly half of all samples truly present at
# $1.6\ \mathrm{\mu g\,L^{-1}}$, pushing the $95\,\%$ detectable concentration
# up to $2.4\ \mathrm{\mu g\,L^{-1}}$.
#
# Three reporting guidelines follow directly:
#
# * Report $x_C$ (measurement decision threshold) and $x_D$ (method detection
#   limit) separately, stating $\alpha$, $\beta$, $m$, and $N$.
# * Always archive uncensored numerical estimates $\hat{x}_0 \pm u(\hat{x}_0)$
#   even when $\hat{x}_0 \le x_C$ (including negative noisy estimates); setting
#   sub-threshold values to zero biases environmental and clinical time-averages
#   upward.
# * Concentrating calibration standards near the low end lowers $\bar{x}$ and
#   shrinks $u_0$ whenever trace detection is the primary objective.
# %%
fig, axes = ep.figure(2, 2)

ax = axes[0, 0]
xf = np.linspace(0, 10.5, 200)
ax.plot(x_std, y_std, "o", ms=4.0, color="0.20", label="standards (3 replicates)")
ax.plot(xf, fit.intercept + fit.slope * xf, color=ep.COLORS["cobalt"], label="calibration line")
band = s * np.sqrt(1 / N + (xf - x_bar) ** 2 / Sxx)
ax.fill_between(
    xf,
    fit.intercept + fit.slope * xf - 2 * band,
    fit.intercept + fit.slope * xf + 2 * band,
    color=ep.COLORS["cobalt"], alpha=0.22, lw=0, label=r"line $\pm 2u$",
)
ax.set_xlim(-0.3, 10.6)
ax.set_ylim(0, 20)
ax.set_xlabel("concentration (µg/L)")
ax.set_ylabel("signal (arbitrary units)")
ax.legend(loc="upper left", fontsize=8.0)
ep.panel_label(ax, "(a)", x=0.88, y=0.14)

ax = axes[0, 1]
y0_grid = fit.intercept + fit.slope * xf
u_grid = np.array([inverse_prediction(yv, fit, s)[1] for yv in y0_grid])
u_m = s / fit.slope / np.sqrt(m_rep)
ax.plot(xf, u_grid, color=ep.COLORS["cobalt"], label=r"total $u(\hat{x}_0)$")
ax.axhline(u_m, color=ep.COLORS["crimson"], ls="--", label="unknown replicate noise")
ax.axvline(x_bar, color="0.5", ls=":", lw=1.0, label=r"centroid $\bar{x}$")
ax.set_xlim(0, 10.5)
ax.set_ylim(0, 0.52)
ax.set_xlabel("concentration of unknown (µg/L)")
ax.set_ylabel(r"standard uncertainty $u(\hat{x}_0)$ (µg/L)")
ax.legend(loc="lower right", fontsize=8.0)
ep.panel_label(ax, "(b)", x=0.05, y=0.94)

ax = axes[1, 0]
xx = np.linspace(-1.5, 3.5, 400)
u0_true = sigma_true / b_true * k0
xC_true = t_a * u0_true
ax.plot(xx, stats.norm.pdf(xx, 0, u0_true), color="0.20", label="blank ($x = 0$)")
ax.plot(xx, stats.norm.pdf(xx, xD_true, u0_true), color=ep.COLORS["cobalt"], label="sample at $x_D$")
ax.fill_between(xx[xx > xC_true], stats.norm.pdf(xx[xx > xC_true], 0, u0_true),
                color="0.25", alpha=0.25, lw=0, label=r"false positive ($\alpha$)")
ax.fill_between(xx[xx < xC_true], stats.norm.pdf(xx[xx < xC_true], xD_true, u0_true),
                color=ep.COLORS["cobalt"], alpha=0.25, lw=0, label=r"false negative ($\beta$)")
ax.axvline(xC_true, color=ep.COLORS["crimson"], lw=1.2)
ax.text(xC_true + 0.08, 1.15, "$x_C$", color=ep.COLORS["crimson"], fontweight="bold")
ax.set_xlim(-1.5, 3.5)
ax.set_ylim(0, 1.32)
ax.set_xlabel(r"estimated concentration $\hat{x}_0$ (µg/L)")
ax.set_ylabel("probability density (L / µg)")
ax.legend(loc="upper right", fontsize=7.6)
ep.panel_label(ax, "(c)", x=0.05, y=0.94)

ax = axes[1, 1]
ax.plot(levels, p_currie, "o-", color=ep.COLORS["cobalt"], label=r"Currie: $\hat{x}_0 > x_C$")
ax.plot(levels, p_rule, "s--", color=ep.COLORS["crimson"], label=r"rule of thumb: $\hat{x}_0 > 3s/b$")
ax.axhline(0.95, color="0.55", lw=0.7, ls=":")
ax.axhline(0.05, color="0.55", lw=0.7, ls=":")
ax.axvline(xD_true, color=ep.COLORS["cerulean"], ls=":", lw=1.2, label=r"true $x_D$")
ax.set_xlim(-0.08, 3.15)
ax.set_ylim(-0.03, 1.06)
ax.set_xlabel("true concentration (µg/L)")
ax.set_ylabel("probability of detection")
ax.legend(loc="center right", bbox_to_anchor=(0.98, 0.36), fontsize=8.0)
ep.panel_label(ax, "(d)", x=0.05, y=0.82)
plt.show()

# %% [markdown]
# ### How to Read the Figures
#
# * **Panel (a)** shows the $21$ triplicate standard readings (dark circles),
#   the unweighted OLS calibration line (cobalt curve), and its hyperbolic
#   $\pm 2 u$ confidence band.
# * **Panel (b)** plots the inverted concentration uncertainty $u(\hat{x}_0)$
#   against unknown concentration: it attains its minimum at the calibration
#   centroid $\bar{x} = 4.43\ \mathrm{\mu g\,L^{-1}}$ (dotted vertical line),
#   bounded below by the unknown's triplicate measurement floor
#   $s / (\hat{b}\sqrt{m})$ (crimson dashed line).
# * **Panel (c)** illustrates Currie's two-distribution geometry: the sampling
#   density of $\hat{x}_0$ for a blank [$x = 0$, dark curve] has area
#   $\alpha = 5\,\%$ to the right of $x_C$ (grey shaded tail), while a sample
#   at $x = x_D$ (cobalt curve) has area $\beta = 5\,\%$ to the left of $x_C$
#   (blue shaded tail).
# * **Panel (d)** compares the empirical power curves (probability of detection
#   versus true concentration) over $20\,000$ full calibration-and-measurement
#   cycles. Currie's rule crosses $0.05$ at $x = 0$ and $0.95$ at $x = x_D$
#   (cerulean dotted line), whereas the $3s/b$ cutoff sits near $50\,\%$
#   detection power at its own nominal value.
#
# ## Summary and Self-Check Questions
#
# * Inverse calibration uncertainty combines unknown replicate scatter $1/m$,
#   calibration level uncertainty $1/N$, and calibration slope uncertainty
#   $(\hat{x}_0 - \bar{x})^2 / S_{xx}$ via correlated linear propagation.
# * Student $t$ multipliers with $\nu = N - 2$ degrees of freedom are required
#   whenever detector noise $s$ is estimated from calibration residuals.
# * Distinguish the decision threshold $x_C$ [applied to individual readings to
#   cap false positives at $\alpha$] from the detection limit $x_D \approx 2 x_C$
#   [characterising method sensitivity at false-negative risk $\beta$].
#
# > **Self-Check Question 1:** If an analyst measures the unknown sample $m = 100$
# > times instead of $m = 3$ times without changing the 21-point calibration
# > curve, does $u(\hat{x}_0)$ approach zero?
# >
# > *Answer:* No. Sending $m \to \infty$ eliminates only the $1/m$ term inside
# > $u(\hat{x}_0)$, leaving the calibration-line floor
# > $(s / \hat{b})\sqrt{1/N + (\hat{x}_0 - \bar{x})^2 / S_{xx}} > 0$ shared by
# > every unknown read off that calibration curve.
#
# > **Self-Check Question 2:** Why is a measured value $\hat{x}_0 = 1.5 x_C$
# > confidently "detected" $(\hat{x}_0 > x_C)$ even though $1.5 x_C < x_D$?
# >
# > *Answer:* A blank produces $\hat{x}_0 > x_C$ less than $5\,\%$ of the time,
# > so observing $\hat{x}_0 = 1.5 x_C$ rejects the blank hypothesis at well
# > below the $5\,\%$ level. Being below $x_D$ simply means that *prior* to
# > measurement, a true concentration below $x_D$ was not guaranteed a $95\,\%$
# > chance of crossing $x_C$; once $\hat{x}_0$ *does* cross $x_C$, analyte
# > presence is established.
#
# ## References
#
# * P. R. Bevington and D. K. Robinson, *Data Reduction and Error Analysis for
#   the Physical Sciences*, 3rd ed. (McGraw-Hill, 2003), Chapter 6.
# * L. A. Currie, "Limits for qualitative detection and quantitative
#   determination. Application to radiochemistry", *Anal. Chem.* **40**, 586
#   (1968).
# * N. R. Draper and H. Smith, *Applied Regression Analysis*, 3rd ed. (Wiley,
#   1998).
# * ISO 11843-2:2000, *Capability of detection — Part 2: Methodology in the
#   linear calibration case* (International Organization for Standardization,
#   Geneva).
# * JCGM 100:2008, *Evaluation of measurement data — Guide to the expression of
#   uncertainty in measurement* (GUM), Annex H.3.
# * J. N. Miller and J. C. Miller, *Statistics and Chemometrics for Analytical
#   Chemistry*, 6th ed. (Pearson, 2010), Chapter 5.
# * M. Rouaud, *Probability, Statistics and Estimation: Propagation of
#   Uncertainties in Experimental Measurement* (2017), Chapter II.C.
# * J. R. Taylor, *An Introduction to Error Analysis*, 2nd ed. (University
#   Science Books, 1997), Chapter 8.
#
# ## Exercises
#
# [Worked Solutions →](../../solutions/25_solutions.ipynb)
#
# 1. **Low-concentration standard allocation.** Reallocate the seven triplicate
#    calibration levels from $\{0, 1, 2, 4, 6, 8, 10\}\ \mathrm{\mu g\,L^{-1}}$
#    to $\{0, 0.5, 1.0, 1.5, 6, 8, 10\}\ \mathrm{\mu g\,L^{-1}}$ (keeping
#    $N = 21$ total measurements). Quantify the exact changes in $\bar{x}$,
#    $S_{xx}$, $x_C$, $x_D$, and $u(\hat{x}_0)$ at $9.5\ \mathrm{\mu g\,L^{-1}}$.
# 2. **Heteroscedastic calibration and weighted inverse prediction.** Suppose
#    the signal standard deviation grows above $5\ \mathrm{\mu g\,L^{-1}}$ as
#    $\sigma(x) = \sigma_0$ for $x \le 5\ \mathrm{\mu g\,L^{-1}}$ and
#    $\sigma(x) = \sigma_0\,[1 + 0.25\,(x - 5)]$ for $x > 5\ \mathrm{\mu g\,L^{-1}}$
#    $(\sigma_0 = 0.8)$. Fit the standards by weighted least squares (WLS) and
#    compare WLS versus unweighted OLS uncertainties for both trace detection
#    $(u_0, x_C, x_D)$ and high-end quantification $(x = 9.5\ \mathrm{\mu g\,L^{-1}})$
#    across $10\,000$ simulated calibrations.
# 3. **Exact $x_D = 2 x_C$ limit under known variance and noncentral $t$
#    correction at finite $\nu$.** Prove analytically that when $\sigma$ is
#    known $(\nu \to \infty)$, homoscedastic noise and $\alpha = \beta$ give
#    $x_D = 2 z_{1-\alpha} u_0 = 2 x_C$ [neglecting the tiny slope variation of
#    $u(\hat{x}_0)$ between $x = 0$ and $x = x_D$], and compute the exact
#    noncentral $t$ ratio $x_D^{\mathrm{exact}} / x_C$ as a function of degrees
#    of freedom $\nu \in [3, 100]$ using `scipy.stats.nct`.
# 4. **Upward bias from censoring sub-threshold environmental data.** Simulate
#    $50$ routine monitoring samples of a trace contaminant at true concentration
#    $x_{\mathrm{true}} = 0.50\ \mathrm{\mu g\,L^{-1}}$ [below $x_C$] against a
#    calibration curve, and repeat over $5000$ monitoring campaigns. Compare the
#    sample mean of all uncensored measurements $\hat{x}_0$ (including negative
#    values) against the censored mean where every reading $\hat{x}_0 \le x_C$
#    is replaced by $0$ [or by $x_C / 2$].
# %% [markdown]
# * * *
#
# **Previous:** [24. Nuclear physics: a half-life from decay counts](24_radioactive_decay_counts.ipynb) &nbsp;·&nbsp; **Next:** [26. Mechanical engineering: tolerance stack-up and inspection](26_tolerance_stack_up.ipynb)
