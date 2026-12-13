# %% [markdown]
# # Chapter 21 — Worked Solutions: Chemical engineering — viscosity from a falling sphere
#
# [← Back to Chapter 21](../notebooks/part5_examples/21_falling_sphere_viscosity.ipynb)
#
# These worked solutions reproduce the falling-sphere viscometry dataset and
# 8-input GUM budget of Chapter 21 (`seed = 22`) and solve Exercises 1–5 with
# analytical derivations, executable verification, and quantitative `assert`
# checks.
# %%
rng = np.random.default_rng(22)
eta_true = 1.200
names = ["d", "L", "rho_s", "rho_f", "g", "D"]
meas = dict(d=2.000e-3, L=0.2000, rho_s=7800.0, rho_f=1260.0, g=9.810, D=40.0e-3)
unc = dict(d=0.004e-3, L=0.5e-3, rho_s=30.0, rho_f=2.0, g=0.005, D=0.2e-3)
sigma_t, n_drops = 0.15, 8


def faxen(lam):
    return 1 - 2.104 * lam + 2.09 * lam**3 - 0.95 * lam**5


def fall_time(eta, d, L, rho_s, rho_f, g, D):
    v_unbounded = d**2 * (rho_s - rho_f) * g / (18 * eta)
    return L / (v_unbounded * faxen(d / D))


def eta_stokes(t, d, L, rho_s, rho_f, g):
    return d**2 * (rho_s - rho_f) * g * t / (18 * L)


def eta_corrected(t, d, L, rho_s, rho_f, g, D, c):
    return c * eta_stokes(t, d, L, rho_s, rho_f, g) * faxen(d / D)


actual = {k: meas[k] - rng.normal(0, unc[k]) for k in names}
t_drops = np.round(fall_time(eta_true, **actual) + rng.normal(0, sigma_t, n_drops), 2)
t_mean, s_t, u_t = ep.mean_sem(t_drops)

x2 = [t_mean, meas["d"], meas["L"], meas["rho_s"], meas["rho_f"], meas["g"], meas["D"], 1.0]
u2 = [u_t, unc["d"], unc["L"], unc["rho_s"], unc["rho_f"], unc["g"], unc["D"], 0.005]
labels = ["t", "d", "L", "rho_s", "rho_f", "g", "D", "c (model)"]
rows2, eta2, u_eta2 = ep.budget(eta_corrected, x2, u2, names=labels)

# %% [markdown]
# ## Exercise 1: Targeting the Dominant Budget Contributor
#
# ### Mathematical Strategy
#
# Because the inputs are independent, $u_{\mathrm{c}}^2(\eta) = \sum_i u_i^2(\eta)$
# where $u_i(\eta) = |c_i|\,u(x_i)$ and $w_i = u_i^2(\eta) / u_{\mathrm{c}}^2(\eta)$
# is the variance fraction. Scaling the $k$th input uncertainty by $\alpha \in [0, 1]$
# changes the combined uncertainty to
#
# $$ u_{\mathrm{c}}^{\mathrm{new}}(\eta) = u_{\mathrm{c}}(\eta)\,\sqrt{1 - (1 - \alpha^2)\,w_k} . $$
#
# Because $c$, $\rho_{\mathrm{s}}$, and $d$ share nearly equal variance weights
# [$31.6\,\%$, $26.6\,\%$, and $26.3\,\%$], eliminating even the largest single
# contributor [$c$, or among physical apparatus measurements $\rho_{\mathrm{s}}$]
# lowers $u_{\mathrm{c}}(\eta)$ by at most $1 - \sqrt{1 - 0.316} \approx 17.3\,\%$.
# %%
shares = np.array([r["variance_fraction"] for r in rows2])
idx_top = int(np.argmax(shares))
phys_shares = shares[:-1]
idx_top_phys = int(np.argmax(phys_shares))

rel_u0 = u_eta2 / eta2
rel_elim_top = rel_u0 * np.sqrt(1.0 - shares[idx_top])
rel_half_top = rel_u0 * np.sqrt(1.0 - 0.75 * shares[idx_top])
rel_elim_phys = rel_u0 * np.sqrt(1.0 - shares[idx_top_phys])
rel_half_phys = rel_u0 * np.sqrt(1.0 - 0.75 * shares[idx_top_phys])

print(f"Baseline relative uncertainty               : {rel_u0:.3%}")
print(f"Top overall entry: {labels[idx_top]} (share {shares[idx_top]:.1%})")
print(f"  eliminated (u -> 0): {rel_elim_top:.3%}  (reduction {1 - rel_elim_top / rel_u0:.1%})")
print(f"  halved (u -> u/2)  : {rel_half_top:.3%}  (reduction {1 - rel_half_top / rel_u0:.1%})")
print(f"Top apparatus entry: {labels[idx_top_phys]} (share {shares[idx_top_phys]:.1%})")
print(f"  eliminated (u -> 0): {rel_elim_phys:.3%}  (reduction {1 - rel_elim_phys / rel_u0:.1%})")
print(f"  halved (u -> u/2)  : {rel_half_phys:.3%}  (reduction {1 - rel_half_phys / rel_u0:.1%})")

# Verify directly by re-running ep.budget with u[idx_top] = 0
u_test = list(u2)
u_test[idx_top] = 0.0
_, _, u_check = ep.budget(eta_corrected, x2, u_test, names=labels)
assert np.isclose(u_check / eta2, rel_elim_top, rtol=1e-12)
assert labels[idx_top] == "c (model)"
assert labels[idx_top_phys] == "rho_s"

# %% [markdown]
# ## Exercise 2: Sphere-Size Trade-Off — $d = 1.000\ \mathrm{mm}$ vs. $2.000\ \mathrm{mm}$
#
# ### Mathematical Strategy
#
# Halving the sphere diameter from $2.000\ \mathrm{mm}$ to $1.000\ \mathrm{mm}$
# with fixed $D = 40.0\ \mathrm{mm}$ and fixed absolute micrometer uncertainty
# $u(d) = 0.004\ \mathrm{mm}$ acts in opposite directions:
#
# 1. **Smaller wall and timing uncertainty:** $\lambda = d/D$ drops from $0.050$
#    to $0.025$, cutting the wall correction $1 - f(\lambda)$ from $10.5\,\%$ to
#    $5.3\,\%$ [and $u(c) = 0.05(1 - f)$ from $0.52\,\%$ to $0.26\,\%$].
#    Meanwhile the fall time quadruples [$t \propto d^{-2}$ from $\sim 37\ \mathrm{s}$
#    to $\sim 140\ \mathrm{s}$], cutting $u(t)/t$ by four.
# 2. **Larger relative diameter uncertainty:** $u(d)/d$ doubles from $0.20\,\%$
#    to $0.40\,\%$, so $|E_d|\,u(d)/d$ rises to $\approx 0.78\,\%$, dominating
#    the budget.
#
# Sweeping $d \in [0.5, 4.0]\ \mathrm{mm}$ reveals a clear minimum in
# $u_{\mathrm{c}}(\eta)/\eta$ near $d \approx 1.7\text{–}2.0\ \mathrm{mm}$.
# %%
def budget_for_diameter(d_m):
    lam = d_m / meas["D"]
    f_w = faxen(lam)
    u_c_mod = 0.05 * (1.0 - f_w)
    t_nom = fall_time(eta_true, d_m, meas["L"], meas["rho_s"], meas["rho_f"], meas["g"], meas["D"])
    u_t_nom = sigma_t / np.sqrt(n_drops)
    x_d = [t_nom, d_m, meas["L"], meas["rho_s"], meas["rho_f"], meas["g"], meas["D"], 1.0]
    u_d = [u_t_nom, unc["d"], unc["L"], unc["rho_s"], unc["rho_f"], unc["g"], unc["D"], u_c_mod]
    r_d, y_d, uy_d = ep.budget(eta_corrected, x_d, u_d, names=labels)
    return r_d, y_d, uy_d, t_nom, f_w


rows_1mm, eta_1mm, u_1mm, t_1mm, f_1mm = budget_for_diameter(1.0e-3)
rows_2mm, eta_2mm, u_2mm, t_2mm, f_2mm = budget_for_diameter(2.0e-3)

print(f"d = 1.000 mm: t = {t_1mm:6.2f} s, wall f = {f_1mm:.4f}, rel. u(eta) = {u_1mm / eta_1mm:.3%}")
print(f"d = 2.000 mm: t = {t_2mm:6.2f} s, wall f = {f_2mm:.4f}, rel. u(eta) = {u_2mm / eta_2mm:.3%}")
print("\nBudget at d = 1.000 mm:")
print(ep.format_budget(rows_1mm, eta_1mm, u_1mm))

d_grid_mm = np.linspace(0.6, 4.2, 73)
rel_u_grid = np.array([budget_for_diameter(dm * 1e-3)[2] / eta_true for dm in d_grid_mm])
d_opt_mm = float(d_grid_mm[int(np.argmin(rel_u_grid))])
print(f"\nOptimal ball diameter minimising u_c(eta)/eta: d_opt = {d_opt_mm:.2f} mm "
      f"(min rel. u = {rel_u_grid.min():.3%})")

assert u_1mm / eta_1mm > u_2mm / eta_2mm
assert rows_1mm[1]["variance_fraction"] > 0.60
assert 1.5 <= d_opt_mm <= 2.3

# %% [markdown]
# ## Exercise 3: Reynolds Number and Oseen's Inertial Drag Correction
#
# ### Mathematical Strategy
#
# At terminal speed $v = L / t$, the particle Reynolds number is
# $Re = \rho_{\mathrm{f}} v d / \eta$. Oseen's (1910) asymptotic expansion of
# the Navier–Stokes equations in an unbounded fluid gives the drag force
# $F = 3\pi\eta d v\,(1 + \frac{3}{16} Re)$, so at low $Re$ the inertial
# fractional bias in $\eta$ is $\frac{3}{16} Re$. Since
# $v \approx f(\lambda)\,d^2(\rho_{\mathrm{s}} - \rho_{\mathrm{f}}) g / (18\eta)$,
# $Re$ scales as $\eta^{-2}$:
#
# $$ \frac{3}{16}\,Re(\eta) = \frac{3}{16}\,\frac{\rho_{\mathrm{f}}\,f(\lambda)\,d^3(\rho_{\mathrm{s}} - \rho_{\mathrm{f}})\,g}{18\,\eta^2} . $$
#
# Setting $\frac{3}{16} Re(\eta_{\mathrm{crit}}) = 0.005$ $(0.5\,\%)$ gives
# $\eta_{\mathrm{crit}}$ analytically.
# %%
v_exp = meas["L"] / t_mean
Re_exp = float(meas["rho_f"] * v_exp * meas["d"] / eta2)
oseen_frac = float(3.0 / 16.0 * Re_exp)

f_lam = faxen(meas["d"] / meas["D"])
eta_crit = float(np.sqrt(
    (3.0 / 16.0 / 0.005)
    * meas["rho_f"] * f_lam * meas["d"]**3 * (meas["rho_s"] - meas["rho_f"]) * meas["g"] / 18.0
))

print(f"Terminal velocity v = {v_exp * 1e3:.3f} mm/s")
print(f"Reynolds number Re  = {Re_exp:.5f}")
print(f"Oseen drag shift (3/16) Re = {oseen_frac:.4%}  (vs. combined u(eta)/eta = {u_eta2 / eta2:.2%})")
print(f"Critical viscosity where Oseen shift reaches 0.5 %: eta_crit = {eta_crit:.3f} Pa s")

assert 0.015 < Re_exp < 0.030
assert 0.003 < oseen_frac < 0.006
assert 0.95 < eta_crit < 1.25

# %% [markdown]
# At $Re \approx 0.022$, Oseen's unbounded-fluid inertial correction is
# $\frac{3}{16} Re \approx 0.42\,\%$, which is nearly half of the combined
# uncertainty $u_{\mathrm{c}}(\eta)/\eta \approx 0.89\,\%$ and comparable to our
# $0.50\,\%$ wall-model allowance $u(c)$. In a bounded cylinder where
# $Re = 0.022 < \lambda = 0.05$, the tube wall screens Oseen's outer inertial
# wake before it develops fully, so $0.42\,\%$ serves as an upper bound that
# belongs inside the hydrodynamic model-adequacy allowance (or as an explicit
# correction whenever testing liquids below $\eta_{\mathrm{crit}} \approx 1.10\ \mathrm{Pa\,s}$ in viscosity).
#
# ## Exercise 4: Monte Carlo Propagation with Rectangular Type B Priors
#
# ### Mathematical Strategy
#
# Under `ep.monte_carlo`, setting `dist = ["normal", "uniform", "uniform", "uniform", "uniform", "uniform", "uniform", "normal"]`
# matches the mean $x_i$ and standard deviation $u_i$ of every input while
# giving the six instrument/material Type B inputs bounded rectangular priors on
# $[x_i - \sqrt{3} u_i,\; x_i + \sqrt{3} u_i]$. Because $\eta(\mathbf{x})$ is
# nearly linear over $\pm 0.5\,\%$ perturbations and sums three comparable
# independent contributors $(c,\; \rho_{\mathrm{s}},\; d)$, the central limit
# theorem renders the output distribution nearly Gaussian.
# %%
dists = ["normal", "uniform", "uniform", "uniform", "uniform", "uniform", "uniform", "normal"]
mc_samples = ep.monte_carlo(eta_corrected, x2, u=u2, n=200_000, dist=dists, rng=2104)
sum_68 = ep.summarize(mc_samples, level=0.6827)
sum_95 = ep.summarize(mc_samples, level=0.9545)

mc_hw95 = 0.5 * (sum_95["high"] - sum_95["low"])
lin_hw95 = 2.0 * u_eta2

print(f"Linear budget : eta = {eta2:.5f} +/- {u_eta2:.5f} Pa s,  2u = {lin_hw95:.5f} Pa s")
print(f"Monte Carlo   : eta = {sum_68['mean']:.5f} +/- {sum_68['std']:.5f} Pa s,  95.45% half-width = {mc_hw95:.5f} Pa s")

assert np.isclose(sum_68["mean"], eta2, rtol=2e-4)
assert np.isclose(sum_68["std"], u_eta2, rtol=1e-2)
assert abs(mc_hw95 - lin_hw95) / lin_hw95 < 0.04

# %% [markdown]
# ## Exercise 5: Explicit Arrhenius Viscosity–Temperature Coupling
#
# ### Mathematical Strategy
#
# Fitting $\eta_{\mathrm{hb}}(T) = A_\eta \exp(B / T)$ to two handbook points
# $(T_1, \eta_1) = (293.15\ \mathrm{K}, 1.41\ \mathrm{Pa\,s})$ and
# $(T_2, \eta_2) = (303.15\ \mathrm{K}, 0.61\ \mathrm{Pa\,s})$ gives
#
# $$ B = \frac{\ln(\eta_1 / \eta_2)}{1/T_1 - 1/T_2} \approx 7442\ \mathrm{K} . $$
#
# Referring the viscosity measured at $T_{\mathrm{tube}}$ to a fixed reporting
# temperature $T_{\mathrm{ref}} = 295.15\ \mathrm{K}$ $(22.0\ ^\circ\mathrm{C})$
# modifies the measurand to
#
# $$ \eta_{\mathrm{ref}}(\mathbf{x}, T_{\mathrm{tube}}) = \eta_{\mathrm{corr}}(\mathbf{x})\,\exp\!\left[B\left(\frac{1}{T_{\mathrm{ref}}} - \frac{1}{T_{\mathrm{tube}}}\right)\right] . $$
#
# At $T_{\mathrm{tube}} = T_{\mathrm{ref}}$, the exponential factor equals $1$,
# leaving the point estimate unchanged, while its temperature sensitivity
# $\partial \eta_{\mathrm{ref}} / \partial T_{\mathrm{tube}} = +\eta_{\mathrm{ref}}\,B / T_{\mathrm{ref}}^2$
# injects a $(B / T_{\mathrm{ref}}^2)\,u(T_{\mathrm{tube}}) \approx 2.56\,\%$
# relative uncertainty that accounts for nearly $90\,\%$ of the total variance.
# %%
T1, eta_hb1 = 293.15, 1.41
T2, eta_hb2 = 303.15, 0.61
B_arr = float(np.log(eta_hb1 / eta_hb2) / (1.0 / T1 - 1.0 / T2))
T_ref = 295.15
u_T_tube = 0.30


def eta_at_Tref(t, d, L, rho_s, rho_f, g, D, c, T_tube):
    return eta_corrected(t, d, L, rho_s, rho_f, g, D, c) * np.exp(B_arr * (1.0 / T_ref - 1.0 / T_tube))


x3 = x2 + [T_ref]
u3 = u2 + [u_T_tube]
labels3 = labels + ["T_tube"]
rows3, eta3, u_eta3 = ep.budget(eta_at_Tref, x3, u3, names=labels3)
print(f"Fitted Arrhenius parameter B = {B_arr:.1f} K  (d ln eta / dT = {-B_arr / T_ref**2:.4f} K^-1)\n")
print(ep.format_budget(rows3, eta3, u_eta3))

temp_share = rows3[-1]["variance_fraction"]
assert B_arr > 7000.0
assert np.isclose(eta3, eta2, rtol=1e-12)
assert temp_share > 0.85
assert u_eta3 / eta3 > 0.025

# %%
fig, axes = ep.figure(1, 2)

ax = axes[0]
ax.plot(d_grid_mm, rel_u_grid * 100, "-", color=ep.COLORS["cobalt"],
        label=r"combined $u_{\mathrm{c}}(\eta)/\eta$")
ax.plot([1.0, 2.0], [u_1mm / eta_1mm * 100, u_2mm / eta_2mm * 100], "o",
        color=ep.COLORS["crimson"], label=r"$d = 1$ mm and $2$ mm")
ax.axvline(d_opt_mm, color="0.45", ls="--", lw=1.0, label=f"optimum $d = {d_opt_mm:.2f}$ mm")
ax.set_xlabel("sphere diameter $d$ (mm)")
ax.set_ylabel(r"relative uncertainty $u_{\mathrm{c}}(\eta)/\eta$ (%)")
ax.set_xlim(0.5, 4.3)
ax.set_ylim(0.7, 2.0)
ax.legend(loc="upper right", fontsize=8.5)
ep.panel_label(ax, "(a)", x=0.05, y=0.95)

ax = axes[1]
bins_mc = np.linspace(eta2 - 4 * u_eta2, eta2 + 4 * u_eta2, 65)
ax.hist(mc_samples, bins=bins_mc, density=True, color=ep.COLORS["sky"], alpha=0.75,
        label="MC (rectangular Type B)")
grid_eta = np.linspace(bins_mc[0], bins_mc[-1], 300)
gauss_pdf = np.exp(-0.5 * ((grid_eta - eta2) / u_eta2) ** 2) / (u_eta2 * np.sqrt(2 * np.pi))
gauss_T_pdf = np.exp(-0.5 * ((grid_eta - eta3) / u_eta3) ** 2) / (u_eta3 * np.sqrt(2 * np.pi))
ax.plot(grid_eta, gauss_pdf, "-", color=ep.COLORS["cobalt"], lw=1.6, label="linear GUM (fixed $T$)")
ax.plot(grid_eta, gauss_T_pdf, "--", color=ep.COLORS["crimson"], lw=1.5,
        label=r"with $u(T_{\mathrm{tube}}) = 0.3$ K")
ax.set_xlabel(r"dynamic viscosity $\eta$ (Pa s)")
ax.set_ylabel(r"probability density (Pa$^{-1}$ s$^{-1}$)")
ax.set_ylim(0, 46)
ax.legend(loc="upper right", fontsize=8.0)
ep.panel_label(ax, "(b)", x=0.05, y=0.95)
plt.show()

# %% [markdown]
# * **Panel (a)** illustrates the Exercise 2 design optimum: spheres below
#   $1.5\ \mathrm{mm}$ suffer from relative micrometer error $2 u(d)/d$, while
#   spheres above $2.5\ \mathrm{mm}$ incur growing wall-model uncertainty
#   $u(c) \propto d/D$ and shorter fall times.
# * **Panel (b)** confirms in Exercise 4 that the 200 000-trial Monte Carlo
#   posterior with rectangular Type B distributions matches the linearised
#   Gaussian curve closely, whereas adding a $0.3\ \mathrm{K}$ temperature
#   referral uncertainty (Exercise 5, crimson dashed curve) triples the spread.
#
# * * *
#
# [← Chapter 20 Solutions](20_solutions.ipynb) &nbsp;·&nbsp; [Chapter 22 Solutions →](22_solutions.ipynb)
