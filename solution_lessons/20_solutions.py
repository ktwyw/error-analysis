# %% [markdown]
# # Chapter 20 — Worked Solutions: Physics — the acceleration of gravity from a pendulum
#
# [← Back to Chapter 20](../notebooks/part5_examples/20_pendulum_g.ipynb)
#
# These worked solutions reproduce the simulated five-length pendulum dataset
# of Chapter 20 (`seed = 23`) and solve all four exercises with explicit
# analytical derivations, executable Python verification, and quantitative
# `assert` checks.
# %%
# Reproduce the baseline Chapter 20 dataset identically
rng = np.random.default_rng(23)
g_true = 9.810
r_ball = 0.015
angle0 = np.radians(10.0)
sigma_t, u_len = 0.10, 0.001
n_osc, n_rep = 20, 5

length_nominal = np.array([0.30, 0.45, 0.60, 0.75, 0.90])
length = np.round(length_nominal + rng.normal(0, u_len, 5), 3)
T_actual = 2 * np.pi * np.sqrt((length_nominal + r_ball) / g_true) * (1 + angle0**2 / 16)
times = np.round(n_osc * T_actual[:, None] + rng.normal(0, sigma_t, (5, n_rep)), 2)

s_each = times.std(axis=1, ddof=1)
s_pooled = float(np.sqrt(np.mean(s_each**2)))
T = times.mean(axis=1) / n_osc
u_T = float(s_pooled / np.sqrt(n_rep) / n_osc)
T2 = T**2

corr_10 = 1.0 + np.radians(10.0)**2 / 16.0
u_corr_10 = np.radians(10.0) * np.radians(1.0) / 8.0

sigma_T2_base = np.sqrt((2 * T * u_T)**2 + (4.0 * u_len)**2)
fit_base = ep.linear_fit(length, T2, sigma=sigma_T2_base)
g_fit_base = 4 * np.pi**2 / fit_base.slope
u_g_fit_base = g_fit_base * fit_base.u_slope / fit_base.slope

# %% [markdown]
# ## Exercise 1: Omitting and Refining the Effective-Variance Length Term
#
# ### Mathematical Strategy
#
# In the effective-variance method (Section 13.6), horizontal ruler scatter
# $u_\ell = 1\ \mathrm{mm}$ projects onto $y_i = T_i^2$ with variance
# $(b\,u_\ell)^2 \approx (4.0 \times 10^{-3}\ \mathrm{s^2})^2$. Meanwhile the
# timing term $2 T_i u_T$ ranges from $4.3 \times 10^{-3}\ \mathrm{s^2}$ at
# $\ell = 0.30\ \mathrm{m}$ to $7.3 \times 10^{-3}\ \mathrm{s^2}$ at
# $\ell = 0.90\ \mathrm{m}$. Dropping $(b\,u_\ell)^2$ understates $\sigma_i$ by
# $20\,\%$ to $35\,\%$, inflating $\chi^2_\nu$ and making the quoted statistical
# uncertainty $u_g$ artificially optimistic. Iterating $b^{(k+1)}$ in
# $\sigma_i^{(k)} = \sqrt{(2 T_i u_T)^2 + (b^{(k)} u_\ell)^2}$ converges within
# two steps because $b_0 = 4.0\ \mathrm{s^2\,m^{-1}}$ is already within $1\,\%$
# of $4\pi^2 / g \approx 4.024\ \mathrm{s^2\,m^{-1}}$.
# %%
sigma_timing_only = 2 * T * u_T
fit_no_len = ep.linear_fit(length, T2, sigma=sigma_timing_only)
g_no_len = 4 * np.pi**2 / fit_no_len.slope * corr_10**2
u_g_no_len = g_no_len * fit_no_len.u_slope / fit_no_len.slope

# Two-step iterative effective-variance refinement
b_iter = 4.0
for _ in range(2):
    sig_iter = np.sqrt((2 * T * u_T)**2 + (b_iter * u_len)**2)
    fit_iter = ep.linear_fit(length, T2, sigma=sig_iter)
    b_iter = fit_iter.slope

g_iter = 4 * np.pi**2 / fit_iter.slope * corr_10**2
u_g_iter = g_iter * fit_iter.u_slope / fit_iter.slope
g_base_corr = g_fit_base * corr_10**2
u_g_base_corr = u_g_fit_base * corr_10**2

print(f"Timing-only weights : g = {g_no_len:.4f} +/- {u_g_no_len:.4f} m/s^2,  chi2_red = {fit_no_len.chi2_red:.3f}")
print(f"Preliminary b0=4.0  : g = {g_base_corr:.4f} +/- {u_g_base_corr:.4f} m/s^2,  chi2_red = {fit_base.chi2_red:.3f}")
print(f"Iterated eff.-var.  : g = {g_iter:.4f} +/- {u_g_iter:.4f} m/s^2,  chi2_red = {fit_iter.chi2_red:.3f}")

assert u_g_no_len < u_g_base_corr
assert fit_no_len.chi2_red > fit_base.chi2_red
assert np.isclose(u_g_iter, u_g_base_corr, rtol=1e-2)
assert np.isclose(g_iter, g_base_corr, rtol=1e-4)

# %% [markdown]
# Omitting $(b\,u_\ell)^2$ shrinks $u_g$ from $0.0564\ \mathrm{m\,s^{-2}}$ to
# $0.0445\ \mathrm{m\,s^{-2}}$ (a $21\,\%$ underestimate) while increasing
# $\chi^2_\nu$ by roughly a factor of $1.7$. Two effective-variance iterations
# alter $u_g$ by less than $0.3\,\%$, confirming that $b_0 = 4.0\ \mathrm{s^2\,m^{-1}}$
# is an accurate starting slope.
#
# ## Exercise 2: Multiplicative Stopwatch Calibration Bias
#
# ### Mathematical Strategy
#
# If every recorded stopwatch interval is $t_{\mathrm{rec}} = (1 + \epsilon_t)\,t$,
# then $T_{\mathrm{rec}}^2 = (1 + \epsilon_t)^2 T^2$, which scales *both* the
# intercept $a$ and slope $b$ by $(1 + \epsilon_t)^2$ while scaling $\sigma_{T^2}$
# from timing by the same factor. Consequently:
#
# $$ \hat{g}_{\mathrm{biased}} = \frac{4\pi^2}{b_{\mathrm{rec}}}\,c^2 = \frac{\hat{g}}{(1 + \epsilon_t)^2} \approx \hat{g}\,(1 - 2\epsilon_t) . $$
#
# For $\epsilon_t = -1.0 \times 10^{-3}$ (a slow clock), $\hat{g}$ shifts
# *upward* by $+0.200\,\%$ $(+0.0197\ \mathrm{m\,s^{-2}})$, while $\hat{\delta} = a/b$
# and $\chi^2_\nu$ remain essentially unchanged. Neither varying $\ell$ nor
# fitting an intercept can detect a pure time-scale calibration error. When the
# crystal carries a rectangular tolerance $\pm\Delta_\epsilon = \pm 5 \times 10^{-4}$,
# its Type B relative standard uncertainty is
# $u(\epsilon_t) = \Delta_\epsilon / \sqrt{3}$, contributing
# $u_{\mathrm{clock}}(g) = 2\,g\,u(\epsilon_t)$ in quadrature to the final
# budget.
# %%
eps_t = -1.0e-3
T_slow = T * (1.0 + eps_t)
u_T_slow = u_T * (1.0 + eps_t)
sig_slow = np.sqrt((2 * T_slow * u_T_slow)**2 + (4.0 * u_len)**2)
fit_slow = ep.linear_fit(length, T_slow**2, sigma=sig_slow)

g_slow = 4 * np.pi**2 / fit_slow.slope * corr_10**2
delta_slow = fit_slow.intercept / fit_slow.slope
frac_shift = (g_slow - g_base_corr) / g_base_corr
exact_shift = 1.0 / (1.0 + eps_t)**2 - 1.0

u_eps_clock = 5.0e-4 / np.sqrt(3.0)
u_g_amp = g_base_corr * 2 * u_corr_10 / corr_10
u_g_clock = g_base_corr * 2 * u_eps_clock
u_g_with_clock = float(np.sqrt(u_g_base_corr**2 + u_g_amp**2 + u_g_clock**2))

print(f"Fractional shift in g : observed {frac_shift:+.5%}, analytical {exact_shift:+.5%}")
print(f"Offset delta          : baseline {fit_base.intercept / fit_base.slope * 1e3:.3f} mm, "
      f"slow clock {delta_slow * 1e3:.3f} mm")
print(f"Reduced chi-square    : baseline {fit_base.chi2_red:.4f}, slow clock {fit_slow.chi2_red:.4f}")
print(f"Clock Type B contrib. : {u_g_clock:.4f} m/s^2 -> combined u(g) = {u_g_with_clock:.4f} m/s^2")

assert np.isclose(frac_shift, exact_shift, rtol=2e-3)
assert np.isclose(delta_slow, fit_base.intercept / fit_base.slope, rtol=1e-3)
assert abs(fit_slow.chi2_red - fit_base.chi2_red) < 1e-2

# %% [markdown]
# ## Exercise 3: Calliper Ball Measurement and Origin-Constrained Fitting
#
# ### Mathematical Strategy
#
# When the ball diameter is measured directly as $d_{\mathrm{b}} = 30.0 \pm 0.1\ \mathrm{mm}$,
# the radius is $r_{\mathrm{b}} = 15.00\ \mathrm{mm}$ with Type B standard
# uncertainty $u_r = 0.05\ \mathrm{mm}$ shared across all five lengths. The
# centre-of-oscillation length is
#
# $$ L_{\mathrm{eff},i} = \ell_i + r_{\mathrm{b}} + \frac{2\,r_{\mathrm{b}}^2}{5\,(\ell_i + r_{\mathrm{b}})} , $$
#
# where the rotational term adds $0.29\ \mathrm{mm}$ at $\ell = 0.30\ \mathrm{m}$
# and $0.10\ \mathrm{mm}$ at $\ell = 0.90\ \mathrm{m}$. Fitting the
# one-parameter model $T_i^2 = b\,L_{\mathrm{eff},i}$ by weighted least squares
# gives
#
# $$ \hat{b}_{\mathrm{origin}} = \frac{\sum_i w_i\,L_{\mathrm{eff},i}\,T_i^2}{\sum_i w_i\,L_{\mathrm{eff},i}^2} , \qquad u^2(\hat{b}_{\mathrm{origin}}) = \frac{1}{\sum_i w_i\,L_{\mathrm{eff},i}^2} , \qquad w_i = \frac{1}{\sigma_i^2} . $$
#
# Geometrically, the two-parameter variance of the slope is
# $1 / \sum_i w_i (\ell_i - \bar{\ell}_w)^2$, whereas the origin-constrained
# variance is $1 / \sum_i w_i L_{\mathrm{eff},i}^2$. Because the spread
# $\sqrt{\overline{(\ell - \bar{\ell})^2}} \approx 0.21\ \mathrm{m}$ is roughly
# three times smaller than the root-mean-square lever arm
# $\sqrt{\overline{L^2}} \approx 0.65\ \mathrm{m}$ from the origin, pinning the
# line at the origin reduces the statistical uncertainty of the slope by a
# factor of $\approx 3.1$.
# %%
r_meas, u_r = 0.0150, 0.00005
# Note: the Chapter 20 simulator treated the sphere as a point mass at l + r_ball,
# while in a real sphere L_eff includes (2/5) r^2 / (l + r); we compare both.
L_cm = length + r_meas
L_rot = L_cm + 0.4 * r_meas**2 / L_cm

w = 1.0 / sigma_T2_base**2


def fit_through_origin(L_vec, y_vec, weights):
    b_hat = float(np.sum(weights * L_vec * y_vec) / np.sum(weights * L_vec**2))
    u_b = float(1.0 / np.sqrt(np.sum(weights * L_vec**2)))
    chi2_r = float(np.sum(weights * (y_vec - b_hat * L_vec)**2) / (L_vec.size - 1))
    return b_hat, u_b, chi2_r


b_orig, u_b_orig, chi2_orig = fit_through_origin(L_cm, T2, w)
b_rot, u_b_rot, _ = fit_through_origin(L_rot, T2, w)

# Propagate common radius uncertainty u_r by finite difference on fit_through_origin
b_plus, _, _ = fit_through_origin(L_cm + u_r, T2, w)
b_minus, _, _ = fit_through_origin(L_cm - u_r, T2, w)
db_dr = (b_plus - b_minus) / (2 * u_r)
u_b_radius = abs(db_dr) * u_r

g_orig = 4 * np.pi**2 / b_orig * corr_10**2
u_g_orig_stat = g_orig * u_b_orig / b_orig
u_g_orig_rad = g_orig * u_b_radius / b_orig
u_g_orig_amp = g_orig * 2 * u_corr_10 / corr_10
u_g_orig_tot = float(np.sqrt(u_g_orig_stat**2 + u_g_orig_rad**2 + u_g_orig_amp**2))

g_orig_rot = 4 * np.pi**2 / b_rot * corr_10**2
ratio_stat = u_g_base_corr / u_g_orig_stat

print(f"Two-parameter statistical u(g)   : {u_g_base_corr:.4f} m/s^2")
print(f"Origin-fit statistical u(g)      : {u_g_orig_stat:.4f} m/s^2  (reduction factor {ratio_stat:.2f}x)")
print(f"Common calliper radius u_r(g)    : {u_g_orig_rad:.4f} m/s^2")
print(f"Rotational inertia shift in g    : {g_orig_rot - g_orig:+.4f} m/s^2")
print(f"Origin-fit final g (point-mass)  : {ep.format_result(g_orig, u_g_orig_tot, 'm/s^2')}  (chi2_red = {chi2_orig:.2f})")

assert 2.8 < ratio_stat < 3.4
assert abs(g_orig - g_true) < 1.5 * u_g_orig_tot

# %% [markdown]
# ## Exercise 4: Blind Interlaboratory Round-Robin Comparison
#
# ### Mathematical Strategy
#
# Two groups analyse the same local gravity $g_{\mathrm{true}} = 9.810\ \mathrm{m\,s^{-2}}$
# with distinct undisclosed geometric offsets and release angles:
#
# * **Group A:** $\delta_{\mathrm{A}} = +18.0\ \mathrm{mm}$ (measured to top of
#   brass sphere), $\theta_{\mathrm{A}} = 8^\circ \pm 1^\circ$.
# * **Group B:** $\delta_{\mathrm{B}} = -12.0\ \mathrm{mm}$ (measured to a hook
#   eye above the centre of mass), $\theta_{\mathrm{B}} = 14^\circ \pm 1^\circ$.
#
# A two-parameter WLS fit $T^2 = a + b\ell$ automatically removes *both*
# undisclosed offsets [$\delta_{\mathrm{A}} > 0$ and $\delta_{\mathrm{B}} < 0$],
# leaving only each group's finite-amplitude shift
# $c(\theta_{\mathrm{m}})^2 - 1$ [$+0.24\,\%$ for Group A, $+0.75\,\%$ for
# Group B]. We evaluate the interlaboratory $z$ score
# $|g_{\mathrm{A}} - g_{\mathrm{B}}| / \sqrt{u_{\mathrm{A}}^2 + u_{\mathrm{B}}^2}$
# and the Birge ratio $R_{\mathrm{B}} = \sqrt{\chi^2_\nu}$ before and after the
# amplitude correction.
# %%
rng_rr = np.random.default_rng(208)


def simulate_lab(gen, delta_true, theta_deg):
    theta_rad = np.radians(theta_deg)
    l_obs = np.round(length_nominal + gen.normal(0, u_len, 5), 3)
    T_true_lab = (2 * np.pi * np.sqrt((length_nominal + delta_true) / g_true)
                  * (1 + theta_rad**2 / 16))
    t_obs = np.round(n_osc * T_true_lab[:, None] + gen.normal(0, sigma_t, (5, n_rep)), 2)
    return l_obs, t_obs


def analyse_lab(l_obs, t_obs, theta_deg, u_theta_deg=1.0):
    sp = float(np.sqrt(np.mean(t_obs.std(axis=1, ddof=1)**2)))
    Tm = t_obs.mean(axis=1) / n_osc
    uT = sp / np.sqrt(n_rep) / n_osc
    sig = np.sqrt((2 * Tm * uT)**2 + (4.0 * u_len)**2)
    f = ep.linear_fit(l_obs, Tm**2, sigma=sig)
    g_raw = 4 * np.pi**2 / f.slope
    u_g_raw = g_raw * f.u_slope / f.slope
    delta_est, u_delta_est = ep.propagate(lambda a, b: a / b, [f.intercept, f.slope], cov=f.cov)

    th, u_th = np.radians(theta_deg), np.radians(u_theta_deg)
    c = 1.0 + th**2 / 16.0
    uc = th * u_th / 8.0
    g_c = float(g_raw * c**2)
    u_c = float(np.hypot(u_g_raw * c**2, g_c * 2 * uc / c))
    return {
        "l": l_obs, "T2": Tm**2, "sig": sig, "fit": f,
        "g_raw": float(g_raw), "u_raw": float(u_g_raw),
        "g_corr": g_c, "u_corr": u_c,
        "delta": float(delta_est), "u_delta": float(u_delta_est),
    }


l_A, t_A = simulate_lab(rng_rr, delta_true=+0.018, theta_deg=8.0)
l_B, t_B = simulate_lab(rng_rr, delta_true=-0.012, theta_deg=14.0)

res_A = analyse_lab(l_A, t_A, theta_deg=8.0)
res_B = analyse_lab(l_B, t_B, theta_deg=14.0)

g_wm_raw, u_wm_raw, chi2_raw = ep.weighted_mean(
    [res_A["g_raw"], res_B["g_raw"]], [res_A["u_raw"], res_B["u_raw"]]
)
g_wm_corr, u_wm_corr, chi2_corr = ep.weighted_mean(
    [res_A["g_corr"], res_B["g_corr"]], [res_A["u_corr"], res_B["u_corr"]]
)

z_raw = abs(res_A["g_raw"] - res_B["g_raw"]) / np.hypot(res_A["u_raw"], res_B["u_raw"])
z_corr = abs(res_A["g_corr"] - res_B["g_corr"]) / np.hypot(res_A["u_corr"], res_B["u_corr"])

print(f"Group A: delta = {res_A['delta']*1e3:+6.2f} +/- {res_A['u_delta']*1e3:.2f} mm (true +18.0 mm), "
      f"g_raw = {res_A['g_raw']:.4f}, g_corr = {res_A['g_corr']:.4f} +/- {res_A['u_corr']:.4f} m/s^2")
print(f"Group B: delta = {res_B['delta']*1e3:+6.2f} +/- {res_B['u_delta']*1e3:.2f} mm (true -12.0 mm), "
      f"g_raw = {res_B['g_raw']:.4f}, g_corr = {res_B['g_corr']:.4f} +/- {res_B['u_corr']:.4f} m/s^2")
print(f"Before amplitude corr.: |z| = {z_raw:.2f}, Birge ratio = {np.sqrt(chi2_raw):.2f}, "
      f"weighted mean = {g_wm_raw:.4f} +/- {u_wm_raw:.4f} m/s^2")
print(f"After  amplitude corr.: |z| = {z_corr:.2f}, Birge ratio = {np.sqrt(chi2_corr):.2f}, "
      f"weighted mean = {g_wm_corr:.4f} +/- {u_wm_corr:.4f} m/s^2")

assert res_A["delta"] > 0.010 and res_B["delta"] < -0.005
assert abs(res_A["delta"] - 0.018) < 2.5 * res_A["u_delta"]
assert abs(res_B["delta"] - (-0.012)) < 2.5 * res_B["u_delta"]
assert abs(g_wm_corr - g_true) < 1.5 * u_wm_corr

# %%
fig, axes = ep.figure(1, 2)

ax = axes[0]
lg_grid = np.linspace(-0.04, 0.95, 100)
ax.errorbar(res_A["l"], res_A["T2"], yerr=res_A["sig"], fmt="o", color=ep.COLORS["cobalt"],
            label=r"Group A ($\delta_{\mathrm{A}} = +18$ mm)")
ax.plot(lg_grid, res_A["fit"].predict(lg_grid)[0], "-", color=ep.COLORS["cobalt"])
ax.errorbar(res_B["l"], res_B["T2"], yerr=res_B["sig"], fmt="s", color=ep.COLORS["crimson"],
            label=r"Group B ($\delta_{\mathrm{B}} = -12$ mm)")
ax.plot(lg_grid, res_B["fit"].predict(lg_grid)[0], "--", color=ep.COLORS["crimson"])
ax.set_xlim(-0.05, 0.96)
ax.set_ylim(-0.20, 4.30)
ax.set_xlabel(r"measured string length $\ell$ (m)")
ax.set_ylabel(r"squared period $T^2$ (s$^2$)")
ax.legend(loc="lower right", fontsize=8.5)
ep.panel_label(ax, "(a)", x=0.04, y=0.95)

ax = axes[1]
xpos = np.array([0, 1, 2, 3])
vals_raw = [res_A["g_raw"], res_B["g_raw"]]
errs_raw = [res_A["u_raw"], res_B["u_raw"]]
vals_cor = [res_A["g_corr"], res_B["g_corr"]]
errs_cor = [res_A["u_corr"], res_B["u_corr"]]

ax.errorbar([0, 1], vals_raw, yerr=errs_raw, fmt="o", color=ep.COLORS["coral"],
            label="uncorrected slope")
ax.errorbar([0.18, 1.18], vals_cor, yerr=errs_cor, fmt="s", color=ep.COLORS["cobalt"],
            label="amplitude-corrected")
ax.errorbar([2.1], [g_orig], yerr=[u_g_orig_tot], fmt="^", color=ep.COLORS["plum"],
            label="Ex. 3 origin fit")
ax.errorbar([3.0], [g_wm_corr], yerr=[u_wm_corr], fmt="D", color=ep.COLORS["crimson"],
            label="combined A + B")
ax.axhline(g_true, color="k", ls="--", lw=1.0, label=r"$g_{\mathrm{true}} = 9.810$ m s$^{-2}$")
ax.set_xlim(-0.4, 3.5)
ax.set_ylim(9.64, 9.98)
ax.set_xticks([0.09, 1.09, 2.1, 3.0])
ax.set_xticklabels(["Group A", "Group B", "Origin fit", "A + B mean"])
ax.tick_params(axis="x", which="minor", bottom=False, top=False)
ax.set_ylabel(r"estimated $g$ (m s$^{-2}$)")
ax.legend(loc="lower right", fontsize=8.0)
ep.panel_label(ax, "(b)", x=0.04, y=0.95)
plt.show()

# %% [markdown]
# * **Panel (a)** shows how the two parallel $T^2(\ell)$ lines share the same
#   underlying gravitational slope while their intercepts separate cleanly by
#   $4\pi^2(\delta_{\mathrm{A}} - \delta_{\mathrm{B}})/g \approx 0.12\ \mathrm{s^2}$.
# * **Panel (b)** compares the uncorrected and amplitude-corrected estimates of
#   Groups A and B alongside the Exercise 3 origin-constrained fit and the
#   interlaboratory weighted mean, all consistent with
#   $g_{\mathrm{true}} = 9.810\ \mathrm{m\,s^{-2}}$.
#
# * * *
#
# [← Chapter 19 Solutions](19_solutions.ipynb) &nbsp;·&nbsp; [Chapter 21 Solutions →](21_solutions.ipynb)
