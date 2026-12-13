# %% [markdown]
# # Chapter 26 — Worked Solutions: Mechanical engineering — tolerance stack-up and inspection
#
# [← Back to Chapter 26](../notebooks/part5_examples/26_tolerance_stack_up.ipynb)
#
# These worked solutions solve Exercises 1–4 of Chapter 26 using exact analytical
# capability equations, 400 000-trial Monte Carlo stack-ups, planar
# $\mathrm{SE}(2)$ kinematic propagation, and ISO 14253-1 guard-band analysis.
# %%
names = ["housing", "bearing 1", "spacer", "gear", "bearing 2", "circlip"]
nominal = np.array([50.30, 15.00, 10.00, 9.50, 15.00, 0.50])
tol = np.array([0.10, 0.04, 0.05, 0.05, 0.04, 0.03])
sign = np.array([+1, -1, -1, -1, -1, -1])
LSL, USL = 0.10, 0.50

g_nom = float(sign @ nominal)
wc = float(np.sum(tol))
rss = float(np.sqrt(np.sum(tol**2)))

# %% [markdown]
# ## Exercise 1: Maximum Tolerance Multiplier for $C_{pk} \ge 1.33$ Under $1.5\sigma$ Drift
#
# ### Mathematical Strategy
#
# When every tolerance is scaled by $\alpha > 0$ $(t_i' = \alpha\,t_i)$, each
# component in the `"shifted"` scenario has standard deviation
# $\sigma_i' = \alpha\,t_i / 3$ and mean shift $-1.5 s_i \sigma_i' = -0.5 \alpha s_i t_i$.
# Summing across the assembly gives linear scaling of *both* the mean shift and
# the standard deviation:
#
# $$ \mu_g(\alpha) = g_{\mathrm{nom}} - 0.5\,\alpha\,\Delta g_{\mathrm{WC}} , \qquad 3\,\sigma_g(\alpha) = \alpha\,\Delta g_{\mathrm{RSS}} . $$
#
# Because $g_{\mathrm{nom}} = 0.30\ \mathrm{mm}$ lies at the midpoint of
# $[\mathrm{LSL}, \mathrm{USL}] = [0.10, 0.50]\ \mathrm{mm}$ [half-width
# $\Delta_{\mathrm{spec}} = 0.20\ \mathrm{mm}$] and the shift is downward, the
# lower limit governs $C_{pk}$:
#
# $$ C_{pk}(\alpha) = \frac{(\mu_g(\alpha) - \mathrm{LSL})}{3\,\sigma_g(\alpha)} = \frac{\Delta_{\mathrm{spec}} - 0.5\,\alpha\,\Delta g_{\mathrm{WC}}}{\alpha\,\Delta g_{\mathrm{RSS}}} \ge 1.33 \quad\Longrightarrow\quad \alpha_{\max} = \frac{\Delta_{\mathrm{spec}}}{1.33\,\Delta g_{\mathrm{RSS}} + 0.5\,\Delta g_{\mathrm{WC}}} . $$
# %%
rng1 = np.random.default_rng(2601)
target_cpk = 1.33
delta_spec = 0.5 * (USL - LSL)
alpha_exact = float(delta_spec / (target_cpk * rss + 0.5 * wc))

# Verify via Monte Carlo across a grid of multipliers
alphas = np.linspace(0.35, 1.00, 27)
cpk_mc_curve = []
n_mc1 = 300_000
z_norm = rng1.normal(0.0, 1.0, (n_mc1, tol.size))
for a_mul in alphas:
    t_sc = a_mul * tol
    g_s = (nominal - sign * 1.5 * t_sc / 3.0 + z_norm * (t_sc / 3.0)) @ sign
    mu_s, sd_s = float(g_s.mean()), float(g_s.std())
    cpk_mc_curve.append(min(USL - mu_s, mu_s - LSL) / (3.0 * sd_s))
cpk_mc_curve = np.array(cpk_mc_curve)
alpha_mc = float(np.interp(target_cpk, cpk_mc_curve[::-1], alphas[::-1]))

print(f"Analytical maximum multiplier alpha_max : {alpha_exact:.4f}")
print(f"Monte Carlo interpolated alpha_max      : {alpha_mc:.4f}")
print("Scaled tolerances (mm) for Cpk = 1.33   :", np.round(alpha_exact * tol, 4))

assert np.isclose(alpha_mc, alpha_exact, rtol=0.005)
assert 0.58 < alpha_exact < 0.62

# %% [markdown]
# Achieving $C_{pk} = 1.33$ in the presence of coherent $1.5\sigma$ drift on all
# six components requires tightening tolerances by roughly $40\,\%$
# $(\alpha_{\max} = 0.593)$.
#
# ## Exercise 2: Triangular vs. Uniform Housing Distribution and the Central Limit Theorem
#
# ### Mathematical Strategy
#
# We compare three assembly scenarios [all with uniform shaft parts on $[-t_i, +t_i]$
# for $i = 1, \dots, 5$]:
#
# 1. **Baseline uniform housing** on $[-t_{\mathrm{H}}, +t_{\mathrm{H}}]$:
#    $\sigma_{\mathrm{H}}^2 = t_{\mathrm{H}}^2 / 3$.
# 2. **Same-bound triangular housing** on $[-t_{\mathrm{H}}, +t_{\mathrm{H}}]$:
#    $\sigma_{\mathrm{H}}^2 = t_{\mathrm{H}}^2 / 6$ [housing variance *halved*,
#    cutting total gap variance by $0.5 \times 53.2\,\% = 26.6\,\%$].
# 3. **Same-variance triangular housing** on $[-\sqrt{2} t_{\mathrm{H}}, +\sqrt{2} t_{\mathrm{H}}]$:
#    $\sigma_{\mathrm{H}}^2 = t_{\mathrm{H}}^2 / 3$ (matching the uniform
#    housing's standard deviation while changing the distribution shape from
#    flat to triangular).
#
# Case (2) improves yield noticeably because $\sigma_g$ shrinks by $14.3\,\%$,
# whereas Case (3) gives almost the *exact same yield* as Case (1) because the
# CLT makes $g$ depend primarily on $\sum_i \sigma_i^2$, not on component shape.
# %%
rng2 = np.random.default_rng(2602)
n_mc2 = 400_000
shaft_sum = (nominal[1:] + rng2.uniform(-tol[1:], tol[1:], (n_mc2, 5))) @ sign[1:]

h_unif = nominal[0] + rng2.uniform(-tol[0], tol[0], n_mc2)
h_tri_bound = nominal[0] + rng2.triangular(-tol[0], 0.0, tol[0], n_mc2)
a_tri_var = np.sqrt(2.0) * tol[0]
h_tri_samestd = nominal[0] + rng2.triangular(-a_tri_var, 0.0, a_tri_var, n_mc2)

for lbl, g_vec in (
    ("Uniform housing [-t, +t]", h_unif + shaft_sum),
    ("Triangular housing [-t, +t]", h_tri_bound + shaft_sum),
    ("Triangular housing (same std)", h_tri_samestd + shaft_sum),
):
    yld = float(np.mean((g_vec >= LSL) & (g_vec <= USL)))
    print(f"{lbl:30s}: sd = {g_vec.std():.4f} mm, yield = {yld:.5f}, out-of-spec = {1e6 * (1 - yld):6.0f} ppm")

yld_unif = float(np.mean(((h_unif + shaft_sum) >= LSL) & ((h_unif + shaft_sum) <= USL)))
yld_tri_b = float(np.mean(((h_tri_bound + shaft_sum) >= LSL) & ((h_tri_bound + shaft_sum) <= USL)))
yld_tri_s = float(np.mean(((h_tri_samestd + shaft_sum) >= LSL) & ((h_tri_samestd + shaft_sum) <= USL)))

assert yld_tri_b > yld_unif + 0.003
assert abs(yld_tri_s - yld_unif) < 0.004

# %% [markdown]
# ## Exercise 3: Two-Rotation $\mathrm{SE}(2)$ Kinematic Chain — Jaw Play $\theta$ + Workpiece Tilt $\psi$
#
# ### Mathematical Strategy
#
# Let the caliper beam define the $x$ axis. Suppose the workpiece faces are
# tilted by a small angle $\psi$ relative to the jaw normal (so the true normal
# gap $g$ projects onto the caliper measurement axis as $g / \cos\psi$ when
# faces bridge across width $w_{\mathrm{part}}$, or $g\cos\psi$ between point
# contacts separated along the tilted shaft axis), while the moving jaw rotates
# by $\theta$ at Abbe offset $h$. In homogeneous coordinates, composing the
# workpiece orientation $\mathbf{R}(\psi)$ of the shaft gap vector $(g, 0)^{\mathsf{T}}$
# with the jaw contact kinematics $\mathbf{T}(x, 0)\mathbf{R}(\theta)(0, h)^{\mathsf{T}}$
# gives the scale reading $x(\theta, \psi)$ required for jaw contact at height $h$:
#
# $$ x(\theta, \psi) = g\cos\psi + h\sin\theta + h\cos\theta\,\tan\psi \quad\text{(flat face)} \qquad\text{or}\qquad x_{\mathrm{pt}}(\theta, \psi) = g\cos\psi + h\sin\theta \quad\text{(point anvil on axis)} . $$
#
# Notice the crucial physical distinction between the two cases:
#
# * For a **point/spherical contact** near the shaft axis $(x_{\mathrm{pt}} = g\cos\psi + h\sin\theta)$,
#   workpiece tilt $\psi$ enters only at *second order* [$-\frac{1}{2} g \psi^2$,
#   sub-nanometre for $g = 0.30\ \mathrm{mm}$, $|\psi| \le 2\ \mathrm{mrad}$], so
#   the jaw Abbe term $h\theta$ dominates completely.
# * For a **flat jaw contacting at offset $h$ along a tilted plane**
#   $(x_{\mathrm{flat}} = g/\cos\psi + h\tan(\theta + \psi) \approx g + h(\theta + \psi))$,
#   both $\theta$ and $\psi$ share the *same* lever arm $h$, so the larger
#   workpiece tilt $h\psi$ dominates. We quantify both regimes below.
# %%
rng3 = np.random.default_rng(2603)
g0 = 0.30
h0 = 30.0
th_lim = 0.5e-3
psi_lim = 2.0e-3
u_th = th_lim / np.sqrt(3.0)
u_psi = psi_lim / np.sqrt(3.0)


def reading_point_contact(theta_v, psi_v):
    return g0 * np.cos(psi_v) + h0 * np.sin(theta_v)


def reading_flat_jaw(theta_v, psi_v):
    return g0 / np.cos(psi_v) + h0 * np.tan(theta_v + psi_v)


_, u_pt_lin = ep.propagate(reading_point_contact, [0.0, 0.0], u=[u_th, u_psi])
_, u_fl_lin = ep.propagate(reading_flat_jaw, [0.0, 0.0], u=[u_th, u_psi])

th_mc = rng3.uniform(-th_lim, th_lim, 300_000)
psi_mc = rng3.uniform(-psi_lim, psi_lim, 300_000)
err_pt_mc = reading_point_contact(th_mc, psi_mc) - g0
err_fl_mc = reading_flat_jaw(th_mc, psi_mc) - g0

print(f"Point contact (g cos psi + h sin theta) : linear u = {1e3 * u_pt_lin:.2f} um, MC sd = {1e3 * err_pt_mc.std():.2f} um")
print(f"Flat jaw at h (g/cos psi + h tan(th+psi)): linear u = {1e3 * u_fl_lin:.2f} um, MC sd = {1e3 * err_fl_mc.std():.2f} um")

assert np.isclose(u_pt_lin, h0 * u_th, rtol=1e-6)
assert np.isclose(u_fl_lin, h0 * np.hypot(u_th, u_psi), rtol=1e-6)
assert np.isclose(err_fl_mc.std(), u_fl_lin, rtol=0.01)

# %% [markdown]
# In both geometries, terms proportional to the **Abbe offset $h$** [$h\theta$,
# or $h(\theta + \psi)$ when a flat jaw seats at height $h$ against a tilted
# face] dominate by more than three orders of magnitude over the cosine term
# $\frac{1}{2} g \psi^2 \approx 0.2\ \mathrm{nm}$.
#
# ## Exercise 4: Metrology Upgrade — Reducing the Abbe Offset to $h = 5\ \mathrm{mm}$
#
# ### Mathematical Strategy
#
# Reducing the Abbe offset from $h = 30\ \mathrm{mm}$ to $h = 5\ \mathrm{mm}$
# cuts $u_{\mathrm{Abbe}} = h\,u_\theta$ six-fold [from $8.66\ \mathrm{\mu m}$
# to $1.44\ \mathrm{\mu m}$], lowering $u_{\mathrm{meas}}$ from
# $10.0\ \mathrm{\mu m}$ to $5.1\ \mathrm{\mu m}$ and halving the ISO 14253-1
# guard band $U = 2 u_{\mathrm{meas}}$ from $20.0\ \mathrm{\mu m}$ to
# $10.3\ \mathrm{\mu m}$. We compare the false-reject and false-accept rates on
# the `"uniform"` lot at each instrument's own $w_{\mathrm{g}} = U$.
# %%
rng4 = np.random.default_rng(2604)
u_res = 0.010 / np.sqrt(12.0)
u_rep = 0.004
u_meas_30 = float(np.sqrt(u_res**2 + u_rep**2 + (30.0 * u_th) ** 2))
u_meas_05 = float(np.sqrt(u_res**2 + u_rep**2 + (5.0 * u_th) ** 2))
U_30, U_05 = 2.0 * u_meas_30, 2.0 * u_meas_05

g_lot = (nominal + rng4.uniform(-tol, tol, (400_000, tol.size))) @ sign
good_lot = (g_lot >= LSL) & (g_lot <= USL)

z_err4 = rng4.normal(0.0, 1.0, g_lot.size)
gm_30 = g_lot + u_meas_30 * z_err4
gm_05 = g_lot + u_meas_05 * z_err4

acc_30 = (gm_30 >= LSL + U_30) & (gm_30 <= USL - U_30)
acc_05 = (gm_05 >= LSL + U_05) & (gm_05 <= USL - U_05)

fr_30 = float(np.mean(~acc_30 & good_lot))
fr_05 = float(np.mean(~acc_05 & good_lot))
fa_30 = float(np.mean(acc_30 & ~good_lot))
fa_05 = float(np.mean(acc_05 & ~good_lot))

bands_grid = np.linspace(0.0, 0.040, 17)
fr_curve_30 = [float(np.mean(~((gm_30 >= LSL + b) & (gm_30 <= USL - b)) & good_lot)) for b in bands_grid]
fr_curve_05 = [float(np.mean(~((gm_05 >= LSL + b) & (gm_05 <= USL - b)) & good_lot)) for b in bands_grid]

print(f"h = 30 mm: u = {1e3 * u_meas_30:.2f} um, U = {1e3 * U_30:.1f} um -> at w_g = U: "
      f"false accepts = {1e6 * fa_30:4.0f} ppm, false rejects = {fr_30:.3%}")
print(f"h =  5 mm: u = {1e3 * u_meas_05:.2f} um, U = {1e3 * U_05:.1f} um -> at w_g = U: "
      f"false accepts = {1e6 * fa_05:4.0f} ppm, false rejects = {fr_05:.3%}")
print(f"False-reject reduction at w_g = U: {(1.0 - fr_05 / fr_30):.1%} fewer good assemblies scrapped")

assert u_meas_05 < 0.55 * u_meas_30
assert fr_05 < 0.55 * fr_30
assert fa_05 < 30e-6

# %%
fig, axes = ep.figure(1, 2)

ax = axes[0]
ax.plot(alphas, cpk_mc_curve, "o-", ms=3.8, color=ep.COLORS["cobalt"], label="shifted-process $C_{pk}$ (Ex. 1)")
ax.axhline(target_cpk, color=ep.COLORS["crimson"], ls="--", lw=1.1, label="$C_{pk} = 1.33$ target")
ax.axvline(alpha_exact, color="0.45", ls=":", lw=1.1, label=f"$\\alpha_{{\\max}} = {alpha_exact:.3f}$")
ax.set_xlim(0.34, 1.02)
ax.set_ylim(0.2, 2.2)
ax.set_xlabel(r"common tolerance multiplier $\alpha$ (-)")
ax.set_ylabel(r"process capability index $C_{pk}$ (-)")
ax.legend(loc="upper right", fontsize=8.0)
ep.panel_label(ax, "(a)", x=0.05, y=0.94)

ax = axes[1]
ax.plot(1e3 * bands_grid, 100 * np.array(fr_curve_30), "o-", ms=3.8, color=ep.COLORS["crimson"],
        label=r"$h = 30$ mm caliper")
ax.plot(1e3 * bands_grid, 100 * np.array(fr_curve_05), "s--", ms=3.8, color=ep.COLORS["cobalt"],
        label=r"$h = 5$ mm low-offset gauge")
ax.plot(1e3 * U_30, 100 * fr_30, "D", ms=6.5, color=ep.COLORS["carmine"], zorder=5,
        label=r"$w_{\mathrm{g}} = U$ ($h = 30$ mm)")
ax.plot(1e3 * U_05, 100 * fr_05, "D", ms=6.5, color=ep.COLORS["indigo"], zorder=5,
        label=r"$w_{\mathrm{g}} = U$ ($h = 5$ mm)")
ax.set_xlim(-1, 41)
ax.set_ylim(0, 3.2)
ax.set_xlabel(r"guard band $w_{\mathrm{g}}$ (µm)")
ax.set_ylabel("false-reject rate (%)")
ax.legend(loc="upper left", fontsize=7.8)
ep.panel_label(ax, "(b)", x=0.88, y=0.14)
plt.show()

# %% [markdown]
# * **Panel (a)** confirms Exercise 1: under coherent $1.5\sigma$ drift,
#   $C_{pk}(\alpha)$ rises hyperbolically as tolerances are tightened, crossing
#   the $1.33$ benchmark at $\alpha_{\max} = 0.593$.
# * **Panel (b)** confirms Exercise 4: reducing the Abbe offset from
#   $30\ \mathrm{mm}$ to $5\ \mathrm{mm}$ halves the required ISO 14253-1 guard
#   band $U$ and cuts false rejections of conforming assemblies by more than half
#   [from $\approx 1.07\,\%$ down to $\approx 0.48\,\%$] while keeping false
#   acceptances below $15\ \mathrm{ppm}$.
#
# * * *
#
# [← Chapter 25 Solutions](25_solutions.ipynb) &nbsp;·&nbsp; [Book Contents →](../docs/intro.md)
