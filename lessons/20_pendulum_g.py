# %% [markdown]
# # 20. Physics: the acceleration of gravity from a pendulum
#
# **Track:** core example &nbsp;·&nbsp; **Uses:** Chapters 1, 3, 4 and 11
#
# **Reading:** Taylor, ch. 3 and 8 · Fornasini, Appendix E.2, E.5 and E.6
#
# The simple pendulum is the traditional first experiment in error analysis,
# and for good reason: with a string, a stopwatch and a ruler one can reach
# an uncertainty of a few parts in a thousand, at which level two systematic
# effects become visible. The example shows
#
# * how to turn raw timings into periods with uncertainties (Type A, pooled);
# * a single-point determination of $g$ with its uncertainty budget;
# * how a systematic error betrays itself as a *trend*;
# * how a straight-line fit separates the systematic offset from the quantity
#   of interest;
# * how to treat a correction that is common to all data points.
#
# The data are simulated, with $g = 9.810\ \mathrm{m\,s^{-2}}$ built in and two
# realistic imperfections that the analyst is not told about at first.
# Simulated data have one great advantage for learning: the right answer is
# known.
#
# ## Learning Objectives
#
# * **Conceptual:** Distinguish point-to-point random timing scatter, constant
#   geometric length offsets absorbed by a linear regression intercept, and
#   common multiplicative corrections (finite release amplitude) shared across
#   all data points.
# * **Algorithmic:** Compute pooled Type A period uncertainties across multiple
#   string lengths, assemble effective dependent-variable variances
#   $\sigma_i^2 = (2 T_i u_T)^2 + (b_0 u_\ell)^2$, and propagate correlated
#   regression parameters $(a, b)$ alongside a common amplitude factor.
# * **Verification:** Diagnose model misspecification via the reduced
#   chi-square statistic of single-length determinations and verify $68.3\,\%$
#   interval coverage across $4000$ Monte Carlo replications of the experiment.
# %%
rng = np.random.default_rng(23)

# %% [markdown]
# ## Physical Principles and the Measurement Model
#
# A small homogeneous sphere of radius $r_{\mathrm{b}}$ hangs on a light
# inextensible string. When the ruler measures the string length $\ell$ from
# the pivot to the *top* of the sphere rather than its centre of mass, the
# distance from the pivot to the centre of mass is $L_{\mathrm{cm}} = \ell + r_{\mathrm{b}}$.
# Including the sphere's rotational inertia $I_{\mathrm{cm}} = \frac{2}{5} m r_{\mathrm{b}}^2$
# about its centre of mass, the effective simple-pendulum length is
# $L_{\mathrm{eff}} = L_{\mathrm{cm}} + \frac{2}{5} r_{\mathrm{b}}^2 / L_{\mathrm{cm}} = \ell + \delta$,
# where the rotational correction $\frac{2}{5} r_{\mathrm{b}}^2 / L_{\mathrm{cm}}$ is below
# $0.3\ \mathrm{mm}$ for $r_{\mathrm{b}} = 15\ \mathrm{mm}$ and $\ell \ge 0.30\ \mathrm{m}$, whereas
# the centre-of-mass offset $r_{\mathrm{b}}$ shifts the length by $15\ \mathrm{mm}$.
#
# Released from rest at an initial angle $\theta_{\mathrm{m}}$, the exact
# undamped period follows from the complete elliptic integral of the first kind:
#
# $$ T(\ell, \theta_{\mathrm{m}}) = 2\pi\sqrt{\frac{\ell + \delta}{g}}\left(1 + \frac{\theta_{\mathrm{m}}^2}{16} + \frac{11\,\theta_{\mathrm{m}}^4}{3072} + \cdots\right) = T_0(\ell)\,c(\theta_{\mathrm{m}}) . $$
#
# Squaring the small-angle period $T_0(\ell) = T(\ell, \theta_{\mathrm{m}}) / c(\theta_{\mathrm{m}})$
# yields an affine relation in the measured string length $\ell$:
#
# $$ T_0^2 = \frac{4\pi^2}{g}\,(\ell + \delta) = b\,\ell + a , \qquad b = \frac{4\pi^2}{g} , \qquad a = \frac{4\pi^2\delta}{g} . $$
#
# ### Notation and Units
#
# | Symbol | Meaning | Units |
# |---|---|---|
# | $\ell$ | Measured string length from support to top of ball | $\mathrm{m}$ |
# | $\delta$ | Unknown offset from top of ball to centre of oscillation | $\mathrm{m}$ |
# | $u_\ell$ | Standard uncertainty of each ruler reading | $\mathrm{m}$ |
# | $N_{\mathrm{osc}}$ | Number of complete oscillations timed per trial | dimensionless |
# | $n_{\mathrm{rep}}$ | Number of repeated stopwatch trials at each length | dimensionless |
# | $T_i, u_T$ | Mean period at length $\ell_i$ and its pooled standard uncertainty | $\mathrm{s}$ |
# | $\theta_{\mathrm{m}}$ | Initial release amplitude from the vertical | $\mathrm{rad}$ |
# | $c(\theta_{\mathrm{m}})$ | Finite-amplitude period factor $1 + \theta_{\mathrm{m}}^2 / 16$ | dimensionless |
# | $a, b$ | Intercept and slope of $T^2$ versus $\ell$ | $\mathrm{s^2}$, $\mathrm{s^2\,m^{-1}}$ |
# | $g$ | Local acceleration of gravity | $\mathrm{m\,s^{-2}}$ |
#
# ## The experiment
#
# For five string lengths, the time of $20$ complete oscillations is measured
# five times with a hand-held stopwatch. The string length $\ell$ is measured
# with a ruler from the support to the *top of the ball*, with a standard
# uncertainty of $1\ \mathrm{mm}$. The pendulum is released from an angle of
# about $10^\circ$.
#
# The next cell is the simulated apparatus. Skip it on first reading.
# %%
# ---- hidden truth of the simulated experiment --------------------------------
g_true = 9.810                      # m/s^2
r_ball = 0.015                      # m; the centre of mass lies r_ball below the top of the ball
angle0 = np.radians(10.0)           # release amplitude (rad)
sigma_t, u_len = 0.10, 0.001        # s (stopwatch, start + stop), m (ruler)
n_osc, n_rep = 20, 5

length_nominal = np.array([0.30, 0.45, 0.60, 0.75, 0.90])
length = np.round(length_nominal + rng.normal(0, u_len, 5), 3)          # ruler readings (m)
T_actual = (2 * np.pi * np.sqrt((length_nominal + r_ball) / g_true)
            * (1 + angle0**2 / 16))                                     # finite-amplitude period
times = np.round(n_osc * T_actual[:, None] + rng.normal(0, sigma_t, (5, n_rep)), 2)

print("string length (m)   time of 20 oscillations (s), five trials")
for L_i, row in zip(length, times):
    print(f"     {L_i:.3f}          " + "  ".join(f"{v:6.2f}" for v in row))

# %% [markdown]
# ## Step 1. Periods and their uncertainties
#
# For each length the period is the mean time divided by $20$. Timing many
# oscillations is itself an application of error analysis: the reaction-time
# error of about $0.1\ \mathrm{s}$ is incurred once per timing, whether one
# oscillation is timed or twenty, so the uncertainty of the period is reduced
# twentyfold.
#
# The scatter of five timings gives a noisy estimate of the standard deviation
# (uncertain by $35\,\%$, Section 4.3). Because the same observer used the same
# stopwatch throughout, there is a single underlying timing scatter, and all
# $25$ timings can be pooled to estimate it. The **pooled** variance is the
# average of the five sample variances and carries $5 \times (5 - 1) = 20$
# degrees of freedom:
#
# $$ s_{\mathrm{pooled}} = \sqrt{\frac{1}{M}\sum_{i=1}^{M} s_i^2} , \qquad u_T = \frac{s_{\mathrm{pooled}}}{N_{\mathrm{osc}}\sqrt{n_{\mathrm{rep}}}} . $$
# %%
s_each = times.std(axis=1, ddof=1)
s_pooled = float(np.sqrt(np.mean(s_each**2)))
print("standard deviation at each length (s):", np.round(s_each, 3))
print(f"pooled standard deviation            : {s_pooled:.3f} s")

T = times.mean(axis=1) / n_osc
u_T = float(s_pooled / np.sqrt(n_rep) / n_osc)
print(f"\nstandard uncertainty of each period  : {u_T * 1e3:.2f} ms")
for L_i, T_i in zip(length, T):
    print(f"  l = {L_i:.3f} m   T = {T_i:.4f} s")

assert 0.05 < s_pooled < 0.16
assert np.isclose(u_T, s_pooled / (n_osc * np.sqrt(n_rep)), rtol=1e-12)

# %% [markdown]
# ## Step 2. A single-length determination
#
# For small oscillations of a point mass on a massless string,
#
# $$ T = 2\pi\sqrt{\frac{\ell}{g}} \qquad\Longrightarrow\qquad g = \frac{4\pi^2\ell}{T^2} . $$
#
# This is a product of powers, so
# $(u_g/g)^2 = (u_\ell/\ell)^2 + 4\,(u_T/T)^2$. Take the middle length first.
# %%
def g_of(l_val, T_val):
    return 4 * np.pi**2 * l_val / T_val**2


rows, g3, u_g3 = ep.budget(g_of, [length[2], T[2]], [u_len, u_T], names=["l (m)", "T (s)"])
print(ep.format_budget(rows, g3, u_g3))
print("\ng =", ep.format_result(g3, u_g3, "m/s^2"))
print(f"discrepancy with the accepted local value 9.810: z = {abs(g3 - 9.810) / u_g3:.1f}")

# %% [markdown]
# The result has a small statistical uncertainty of about $0.3\,\%$, yet it
# disagrees with the accepted value by nearly ten standard uncertainties. By
# the criterion of Section 1.6 this is not a random fluctuation. Either the
# accepted value is wrong, or the uncertainty budget is incomplete. Repeating
# the calculation for all five lengths reveals the mechanism.
# %%
g_single = np.array([ep.propagate(g_of, [l_i, t_i], [u_len, u_T]) for l_i, t_i in zip(length, T)])
for l_i, (gi, ui) in zip(length, g_single):
    print(f"  l = {l_i:.3f} m   g = {ep.format_result(gi, ui)} m/s^2   z = {abs(gi - 9.810) / ui:4.1f}")
gw, u_gw, chi2_red = ep.weighted_mean(g_single[:, 0], g_single[:, 1])
print(f"\nweighted mean: {ep.format_result(gw, u_gw)} m/s^2,  reduced chi-square = {chi2_red:.1f}")

assert chi2_red > 7.0
assert g_single[-1, 0] - g_single[0, 0] > 0.20
assert float(np.corrcoef(length, g_single[:, 0])[0, 1]) > 0.90

# %% [markdown]
# All five values are low, and they are not scattered at random: $g$ rises
# systematically with the string length (panel (b) of the figure below). The
# reduced chi-square of the five values about their weighted mean is nearly $8$,
# so the values are inconsistent with *each other*, not only with the accepted
# value. Averaging them would be invalid (Section 4.6).
#
# A result that depends systematically on an experimental control variable it
# should be independent of is the classic signature of a model bias. The
# formula requires the distance from the support to the *centre of mass*, while
# the ruler was read at the top of the ball. When the true length is
# $\ell + \delta$, the naive formula $4\pi^2\ell/T^2$ underestimates $g$ by the
# fraction $\delta / (\ell + \delta)$, which is largest for the shortest
# strings.
#
# ## Inside the Algorithm
#
# Before calling `ep.linear_fit` and `ep.propagate`, let us write out the two
# core linear-algebra steps explicitly in NumPy:
#
# 1. **Effective variance weighted least squares (WLS).** With independent
#    errors $u_T$ in $T_i$ and $u_\ell$ in $\ell_i$, the effective variance of
#    $y_i = T_i^2$ at preliminary slope $b_0 = 4.0\ \mathrm{s^2\,m^{-1}}$ is
#    $\sigma_i^2 = (2 T_i u_T)^2 + (b_0 u_\ell)^2$. Forming the whitened design
#    matrix $\tilde{\mathbf{A}}_{i,:} = [1, \ell_i] / \sigma_i$ and response
#    $\tilde{y}_i = y_i / \sigma_i$, thin singular-value decomposition
#    $\tilde{\mathbf{A}} = \mathbf{U}\mathbf{S}\mathbf{V}^{\mathsf{T}}$ yields
#    $\hat{\boldsymbol{\beta}} = [a, b]^{\mathsf{T}} = \mathbf{V}\mathbf{S}^{-1}\mathbf{U}^{\mathsf{T}}\tilde{\mathbf{y}}$
#    and covariance matrix
#    $\mathbf{C}_{ab} = \mathbf{V}\mathbf{S}^{-2}\mathbf{V}^{\mathsf{T}}$
#    without squaring the condition number.
# 2. **Correlated propagation for $\delta = a / b$ and common-factor
#    covariance.** Because $\hat{\delta} = a / b$ depends on both regression
#    parameters, its Jacobian is $\mathbf{J}_\delta = [1/b,\; -a/b^2]$ and
#    $u^2(\delta) = \mathbf{J}_\delta \mathbf{C}_{ab} \mathbf{J}_\delta^{\mathsf{T}}$.
#    By contrast, the finite-amplitude correction $c(\theta_{\mathrm{m}}) = 1 + \theta_{\mathrm{m}}^2/16$
#    multiplies *every* period $T_i$ by the exact same factor, so $T_i^2$
#    shares a rank-1 multiplicative shift across all five lengths.
#
# > **Numerical Watch-Outs:**
# > - **Never put a common multiplicative error onto the WLS diagonal:** If the
# >   amplitude uncertainty $u(c^2)$ were added to each $\sigma_i^2$
# >   independently, WLS would treat it as uncorrelated point-to-point scatter
# >   and underestimate its variance contribution by approximately $1/M$.
# >   Because $T_0^2 = T^2 / c^2$ scales the entire vector $\mathbf{y}$
# >   uniformly, the exact propagation multiplies $b$ by $1/c^2$ [hence $g$ by
# >   $c^2$] and adds the relative amplitude uncertainty $2 u_c / c$ in
# >   quadrature *after* the fit.
# > - **Include off-diagonal covariance in parameter ratios:** Here $a$ and $b$
# >   have correlation $\rho_{ab} \approx -0.95$; ignoring $C_{ab}$ in
# >   $\delta = a/b$ misstates $u(\delta)$.
# %%
T2 = T**2
sigma_T2 = np.sqrt((2 * T * u_T)**2 + (4.0 * u_len)**2)

# From-scratch SVD weighted least squares
A_raw = np.column_stack([np.ones_like(length), length])
A_w = A_raw / sigma_T2[:, None]
y_w = T2 / sigma_T2
U_svd, s_svd, Vt_svd = np.linalg.svd(A_w, full_matrices=False)
beta_manual = Vt_svd.T @ ((U_svd.T @ y_w) / s_svd)
cov_manual = (Vt_svd.T / (s_svd**2)) @ Vt_svd
a_man, b_man = float(beta_manual[0]), float(beta_manual[1])

J_delta = np.array([1.0 / b_man, -a_man / b_man**2])
u_delta_manual = float(np.sqrt(J_delta @ cov_manual @ J_delta))

print(f"From-scratch SVD WLS: a = {a_man:.5f} s^2, b = {b_man:.5f} s^2/m")
print(f"From-scratch offset : delta = {a_man / b_man * 1e3:.2f} +/- {u_delta_manual * 1e3:.2f} mm")

# %% [markdown]
# ## Step 3. A fit that separates the offset from $g$
#
# We now verify the from-scratch SVD regression against `ep.linear_fit` and
# `ep.propagate`. A plot of $T^2$ against $\ell$ has slope $b = 4\pi^2 / g$
# regardless of the constant offset $\delta$, while $\delta = a / b$ is
# isolated in the intercept.
# %%
print("contributions to the error bar of T^2 (s^2):")
print("  from timing:", np.round(2 * T * u_T, 4))
print(f"  from length: {4.0 * u_len:.4f} for every point\n")

fit = ep.linear_fit(length, T2, sigma=sigma_T2)
print(fit)

g_fit = 4 * np.pi**2 / fit.slope
u_g_fit = g_fit * fit.u_slope / fit.slope
delta, u_delta = ep.propagate(lambda a, b: a / b, [fit.intercept, fit.slope], cov=fit.cov)

print("\ng from the slope :", ep.format_result(g_fit, u_g_fit, "m/s^2"))
print("length offset    :", ep.format_result(delta * 1e3, u_delta * 1e3, "mm"))

assert np.allclose([fit.intercept, fit.slope], beta_manual, rtol=1e-12)
assert np.allclose(fit.cov, cov_manual, rtol=1e-12)
assert np.isclose(u_delta, u_delta_manual, rtol=1e-6)
assert abs(delta - r_ball) < 1.5 * u_delta

# %% [markdown]
# The reduced chi-square is close to unity: a straight line with a nonzero
# intercept describes the data within their uncertainties. The fit recovers an
# offset of $13.0 \pm 2.4\ \mathrm{mm}$, more than five standard uncertainties
# from zero and consistent with the $15\ \mathrm{mm}$ radius of the ball built
# into the simulation. The trend of Step 2 is explained, and the slope yields
# a value of $g$ unaffected by the offset. The statistical uncertainty is
# larger than in the single-length formula because the same five points now
# determine two parameters rather than one.
#
# ## Step 4. A correction common to all points
#
# For a release angle $\theta_{\mathrm{m}} = 10^\circ$, the period factor
# $c(\theta_{\mathrm{m}}) = 1 + \theta_{\mathrm{m}}^2 / 16$ lengthens $T$ by
# $0.19\,\%$ and lowers the uncorrected slope estimate of $g$ by $0.38\,\%$. We
# apply the correction $g_{\mathrm{corr}} = g_{\mathrm{fit}}\,c(\theta_{\mathrm{m}})^2$.
#
# With $\theta_{\mathrm{m}} = 10^\circ \pm 1^\circ$ (incorporating visual
# release uncertainty and slight air-drag damping over $20$ swings),
# $u(c) = (\theta_{\mathrm{m}} / 8)\,u(\theta_{\mathrm{m}})$ is shared across
# all five string lengths and enters the final budget in quadrature:
#
# $$ u_{\mathrm{total}}(g) = \sqrt{\bigl(c^2\,u_{\mathrm{fit}}(g)\bigr)^2 + \left(g_{\mathrm{corr}}\,\frac{2\,u(c)}{c}\right)^2} . $$
# %%
angle, u_angle = np.radians(10.0), np.radians(1.0)
corr = 1 + angle**2 / 16                      # T = T0 * corr
u_corr = angle * u_angle / 8                  # d(corr)/d(angle) = angle / 8

g_corr = float(g_fit * corr**2)               # g = 4 pi^2 / slope, slope ~ T^2
u_stat = float(u_g_fit * corr**2)
u_amp = float(g_corr * 2 * u_corr / corr)
u_total = float(np.hypot(u_stat, u_amp))

print(f"amplitude correction to g      : {(corr**2 - 1):+.2%}")
print(f"g, corrected                   : {g_corr:.4f} m/s^2")
print(f"  statistical (from the fit)   : {u_stat:.4f} m/s^2")
print(f"  amplitude correction         : {u_amp:.4f} m/s^2")
print(f"  combined                     : {u_total:.4f} m/s^2")
print("\nfinal result: g =", ep.format_result(g_corr, u_total, "m/s^2"))
print(f"discrepancy with 9.810: z = {abs(g_corr - 9.810) / u_total:.1f}")

assert abs(g_corr - g_true) < u_total

# %%
fig, axes = ep.figure(1, 2)

ax = axes[0]
lg = np.linspace(-0.05, 0.95, 100)
yg, ug = fit.predict(lg)
ax.errorbar(length, T2, yerr=sigma_T2, fmt="o", color=ep.COLORS["cobalt"], label="data")
ax.plot(lg, yg, color=ep.COLORS["crimson"], label="weighted fit")
ax.plot(lg, 4 * np.pi**2 / g_true * lg, "k:", lw=1.1, label=r"$4\pi^2\ell/g$, no offset")
ax.axhline(0, color="0.4", lw=0.6)
ax.axvline(0, color="0.4", lw=0.6)
ax.set_xlim(-0.06, 0.96)
ax.set_ylim(-0.25, 4.35)
ax.set_xlabel(r"string length $\ell$ (m)")
ax.set_ylabel(r"squared period $T^2$ (s$^2$)")
ax.legend(loc="lower right")
ep.panel_label(ax, "(a)", x=0.03, y=0.96)

ins = ax.inset_axes([0.14, 0.56, 0.38, 0.30])
ins.errorbar(length, fit.residuals * 1e3, yerr=sigma_T2 * 1e3, fmt="o", ms=3.5, color=ep.COLORS["cobalt"])
ins.axhline(0, color="0.4", lw=0.6)
ins.set_xlim(0.24, 0.96)
ins.set_ylim(-14, 14)
ins.set_title(r"residuals ($10^{-3}$ s$^2$)", fontsize=8)
ins.tick_params(labelsize=7)

ax = axes[1]
ax.errorbar(length, g_single[:, 0], yerr=g_single[:, 1], fmt="o", color=ep.COLORS["cobalt"],
            label=r"single length, $4\pi^2\ell/T^2$")
ax.axhspan(g_corr - u_total, g_corr + u_total, color=ep.COLORS["crimson"], alpha=0.20)
ax.axhline(g_corr, color=ep.COLORS["crimson"], label="fit, amplitude-corrected")
ax.axhline(g_true, color="k", ls="--", lw=1.0, label="value built into simulation")
ll = np.linspace(0.27, 0.93, 80)
ax.plot(ll, g_true * ll / (ll + r_ball) / corr**2, ":", color=ep.COLORS["cerulean"], lw=1.5,
        label="expected unmodeled bias")
ax.set_xlim(0.24, 0.96)
ax.set_ylim(9.18, 10.02)
ax.set_xlabel(r"string length $\ell$ (m)")
ax.set_ylabel(r"estimated $g$ (m s$^{-2}$)")
ax.legend(loc="lower right", fontsize=8.5)
ep.panel_label(ax, "(b)", x=0.04, y=0.96)
plt.show()

# %% [markdown]
# ### How to Read the Figures
#
# * **Panel (a)** plots the squared period $T^2$ (cobalt markers with effective
#   $\pm 1\sigma_i$ bars, invisible on the full scale) against the measured
#   string length $\ell$. The weighted least-squares line (crimson solid curve)
#   has a positive vertical intercept $a$ and crosses $T^2 = 0$ at
#   $\ell = -\hat{\delta} \approx -13\ \mathrm{mm}$, visibly shifted above the
#   zero-offset reference line $4\pi^2\ell/g$ (black dotted line). The upper-left
#   inset magnifies the fit residuals $T_i^2 - (a + b\ell_i)$ in units of
#   $10^{-3}\ \mathrm{s^2}$, confirming structureless scatter within the
#   $\pm\sigma_i$ bars.
# * **Panel (b)** contrasts the five biased single-length determinations
#   $4\pi^2\ell_i / T_i^2$ (cobalt markers) with the theoretical bias curve
#   $g_{\mathrm{true}}\,\ell / [(\ell + r_{\mathrm{b}})\,c(\theta_{\mathrm{m}})^2]$
#   (cerulean dotted curve). As $\ell$ increases, $\delta / \ell$ diminishes
#   and the points climb toward $g_{\mathrm{true}}$ (black dashed line),
#   whereas the slope-based, amplitude-corrected estimate (crimson line and
#   $\pm u_{\mathrm{total}}$ shaded band) recovers $g_{\mathrm{true}}$ across
#   the entire range.
#
# ## Step 5. Is the final uncertainty honest?
#
# One realization within one standard uncertainty of the true value does not
# validate a procedure by itself. With a simulated apparatus we can repeat the
# *entire* experiment and analysis $4000$ times and compare the quoted
# statistical uncertainty against the empirical scatter and coverage.
# %%
def run_experiment(gen):
    """Simulate the five-length pendulum experiment and return (g_corr, u_stat, chi2_red)."""
    l_sim = np.round(length_nominal + gen.normal(0, u_len, 5), 3)
    t_sim = np.round(n_osc * T_actual[:, None] + gen.normal(0, sigma_t, (5, n_rep)), 2)
    sp = np.sqrt(np.mean(t_sim.std(axis=1, ddof=1)**2))
    Tm, uT = t_sim.mean(axis=1) / n_osc, sp / np.sqrt(n_rep) / n_osc
    f = ep.linear_fit(l_sim, Tm**2, sigma=np.sqrt((2 * Tm * uT)**2 + (4.0 * u_len)**2))
    g_val = 4 * np.pi**2 / f.slope * corr**2
    return g_val, g_val * f.u_slope / f.slope, f.chi2_red


res = np.array([run_experiment(rng) for _ in range(4000)])
mean_g_mc = float(res[:, 0].mean())
std_g_mc = float(res[:, 0].std(ddof=1))
med_u_mc = float(np.median(res[:, 1]))
cov_mc = float(np.mean(np.abs(res[:, 0] - g_true) < res[:, 1]))
mean_chi2_mc = float(res[:, 2].mean())

print(f"mean of the final g over 4000 experiments : {mean_g_mc:.4f} m/s^2   (built in: {g_true})")
print(f"actual scatter of the final g             : {std_g_mc:.4f} m/s^2")
print(f"typical quoted statistical uncertainty    : {med_u_mc:.4f} m/s^2")
print(f"fraction within one quoted uncertainty    : {cov_mc:.3f}")
print(f"mean reduced chi-square of the fits       : {mean_chi2_mc:.2f}")

assert abs(mean_g_mc - g_true) < 0.005
assert 0.65 < cov_mc < 0.72
assert 0.85 < mean_chi2_mc < 1.15

# %% [markdown]
# The estimator is unbiased, the median quoted uncertainty agrees with the
# empirical standard deviation to within a few per cent, and the coverage is
# right at the nominal $68.3\,\%$ level (because $\theta_{\mathrm{m}}$ was fixed
# at $10^\circ$ in every simulated run, this ensemble tests the statistical
# component $u_{\mathrm{stat}}$ directly).
#
# ## Summary and Self-Check Questions
#
# | Stage | Outcome | Comment |
# |---|---|---|
# | One length, $4\pi^2\ell/T^2$ | Precise $(0.3\,\%)$ but biased low | Budget covered only random scatter |
# | Five lengths, same formula | Values inconsistent $(\chi^2_\nu \approx 7.9)$, trend with $\ell$ | Monotone trend exposes a systematic length offset |
# | Two-parameter WLS fit $T^2 = a + b\ell$ | Slope isolates $4\pi^2/g$ from offset | Offset $\delta = a/b$ is absorbed into the intercept |
# | Finite-amplitude correction | Unbiased $g_{\mathrm{corr}}$ | Common factor: uncertainty added in quadrature after fit |
# | $4000$ Monte Carlo replications | $68\,\%$ coverage confirmed | Verifies statistical propagation end to end |
#
# 1. A small statistical uncertainty is not evidence of an accurate result.
# 2. Vary control variables over a wide lever arm; at a single string length,
#    nothing inside the data table betrayed the $15\ \mathrm{mm}$ offset.
# 3. Parametrise the regression model so nuisance offsets fall into nuisance
#    parameters orthogonal to the slope of interest.
# 4. Separate point-to-point uncertainties (which enter the regression weights)
#    from common multiplicative uncertainties (which combine in quadrature at
#    the end).
#
# > **Self-Check Question 1:** Why did timing $N_{\mathrm{osc}} = 20$
# > consecutive swings reduce the reaction-time uncertainty of $T$ by a factor
# > of $20$, whereas timing $20$ separate single swings and averaging them would
# > reduce it only by $\sqrt{20}$?
# >
# > *Answer:* Start and stop reaction errors occur only twice per stopwatch run
# > regardless of $N_{\mathrm{osc}}$, so $t_{20} = 20 T + \varepsilon_{\mathrm{react}}$
# > gives $u(T) = \sigma_t / 20$. Timing $20$ separate single swings incurs $20$
# > independent reaction pairs, giving $u(\bar{T}) = \sigma_t / \sqrt{20}$,
# > which is $\sqrt{20} \approx 4.47$ times noisier.
#
# > **Self-Check Question 2:** If the observer miscounted the swings on every
# > trial and timed $19$ oscillations while dividing by $20$, would the linear
# > fit of $T^2$ against $\ell$ absorb this error into the intercept $a$?
# >
# > *Answer:* No. Miscounting $19$ swings as $20$ multiplies every period $T_i$
# > by $19/20$, which scales *both* the slope $b$ and the intercept $a$ by
# > $(19/20)^2 = 0.9025$ while leaving $\chi^2_\nu \approx 1$. Multiplicative
# > biases scale the slope directly and cannot be detected by varying $\ell$
# > alone.
#
# ## References
#
# * P. Fornasini, *The Uncertainty in Physical Measurements: An Introduction to
#   Data Analysis in the Physics Laboratory* (Springer, 2008), Appendices E.2,
#   E.5 and E.6.
# * JCGM 100:2008, *Evaluation of measurement data — Guide to the expression of
#   uncertainty in measurement* (GUM).
# * J. R. Taylor, *An Introduction to Error Analysis*, 2nd ed. (University
#   Science Books, 1997), Chapters 3 and 8.
#
# ## Exercises
#
# [Worked Solutions →](../../solutions/20_solutions.ipynb)
#
# 1. **Omitting and refining the effective-variance length term.** Redo the
#    weighted straight-line fit of $T^2$ versus $\ell$ using only the timing
#    variance $(2 T_i u_T)^2$, omitting $(b_0 u_\ell)^2$. How much do $g$,
#    $u_g$, and $\chi^2_\nu$ change? Then iterate the effective-variance fit
#    twice by replacing the preliminary slope $b_0 = 4.0\ \mathrm{s^2\,m^{-1}}$
#    with the fitted slope $b$, and compare the converged $u_g$.
# 2. **A multiplicative stopwatch calibration bias.** Suppose the stopwatch
#    oscillator runs slow by one part in a thousand, so every recorded time is
#    $t_{\mathrm{rec}} = (1 + \epsilon_t)\,t_{\mathrm{true}}$ with
#    $\epsilon_t = -1.0 \times 10^{-3}$. Derive the exact fractional shift in
#    $g$, verify computationally on the simulated dataset that neither the
#    single-length trend check nor $\chi^2_\nu$ of the two-parameter fit reveals
#    this error, and compute the expanded uncertainty budget when the stopwatch
#    timebase carries a rectangular Type B specification of $\pm 5 \times 10^{-4}$.
# 3. **Direct calliper measurement and origin-constrained fitting.** Suppose the
#    steel ball's diameter is measured with a Vernier calliper as
#    $d_{\mathrm{b}} = 30.0 \pm 0.1\ \mathrm{mm}$ [so $r_{\mathrm{b}} = 15.00\ \mathrm{mm}$
#    with common Type B standard uncertainty $u_r = 0.05\ \mathrm{mm}$], and
#    include the rotational-inertia length term $\frac{2}{5} r_{\mathrm{b}}^2 / (\ell_i + r_{\mathrm{b}})$.
#    Fit the one-parameter line through the origin,
#    $T^2 = b\,L_{\mathrm{eff},i}$, propagate the common radius uncertainty
#    $u_r$ in quadrature with the statistical uncertainty, and explain
#    quantitatively why $u_g$ is roughly three times smaller than in the
#    two-parameter fit.
# 4. **Blind interlaboratory round-robin comparison.** Two student groups
#    measure $g$ in the same laboratory at $\ell_{\mathrm{nom}} = \{0.30, 0.45, 0.60, 0.75, 0.90\}\ \mathrm{m}$
#    [$20$ swings, $5$ trials each, $u_\ell = 1.0\ \mathrm{mm}$,
#    $\sigma_t = 0.10\ \mathrm{s}$]. Group A measures to the top of a brass
#    sphere $(r_{\mathrm{A}} = 18\ \mathrm{mm})$ released at
#    $\theta_{\mathrm{A}} = 8^\circ \pm 1^\circ$; Group B measures to a hook eye
#    located $12\ \mathrm{mm}$ *above* the centre of mass $(\delta_{\mathrm{B}} = -12\ \mathrm{mm})$
#    released at $\theta_{\mathrm{B}} = 14^\circ \pm 1^\circ$. Simulate both
#    blind datasets deterministically with `np.random.default_rng(208)`,
#    recover $(g, \delta)$ for each group by two-parameter WLS, evaluate the
#    interlaboratory $z$ difference and Birge ratio $\sqrt{\chi^2_\nu}$ both
#    before and after applying the finite-amplitude corrections, and compute
#    the combined inverse-variance weighted estimate of $g$.
# %% [markdown]
# * * *
#
# **Previous:** [19. Numerical error](../part4_advanced/19_numerical_error.ipynb) &nbsp;·&nbsp; **Next:** [21. Chemical engineering: viscosity from a falling sphere](21_falling_sphere_viscosity.ipynb)
