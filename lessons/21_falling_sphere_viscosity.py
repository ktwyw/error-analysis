# %% [markdown]
# # 21. Chemical engineering: viscosity from a falling sphere
#
# **Track:** core example &nbsp;·&nbsp; **Uses:** Chapters 1, 3 and 4
#
# **Reading:** Taylor, ch. 3 · JCGM 100:2008 (GUM), Annex H · Happel & Brenner,
# *Low Reynolds Number Hydrodynamics*
#
# A small sphere falling slowly through a viscous liquid reaches a terminal
# velocity at which its weight, the buoyancy and the Stokes drag balance.
# Timing the fall between two marks gives the viscosity. The experiment is a
# direct model of a typical engineering measurement: one constitutive formula,
# half a dozen inputs of very different origin, some measured repeatedly
# (Type A) and some taken from calibration certificates and data sheets
# (Type B), together with a hydrodynamic correction for a bounded geometry.
#
# The example shows how to
#
# * build a Type B uncertainty from several pieces of engineering information;
# * set up a complete uncertainty budget and interpret its variance shares;
# * recognise that an unmodeled boundary effect can exceed the entire random
#   budget many times over;
# * include a *model* uncertainty as an explicit input variable;
# * state clearly what the final uncertainty does and does not cover.
#
# The data are simulated. The liquid has a true dynamic viscosity of
# $\eta_{\mathrm{true}} = 1.200\ \mathrm{Pa\,s}$ [typical of glycerol slightly
# above $20\ ^\circ\mathrm{C}$].
#
# ## Learning Objectives
#
# * **Conceptual:** Combine Type A statistical timing uncertainties with Type B
#   instrument, material, and geometric boundary-correction uncertainties, and
#   define the measurand completely (including temperature and composition).
# * **Algorithmic:** Assemble a multi-input GUM sensitivity budget from scale-aware
#   partial derivatives, incorporating Faxén's cylindrical wall-hindrance factor
#   $f(d/D)$ and an explicit multiplicative model-adequacy factor $c$.
# * **Verification:** Validate the linearised variance budget against a
#   20 000-laboratory Monte Carlo ensemble in which each laboratory draws
#   fixed Type B instrument offsets and repeated Type A stopwatch drops.
# %%
rng = np.random.default_rng(22)

# %% [markdown]
# ## Physical Principles and the Measurement Model
#
# Consider a rigid sphere of diameter $d$ and density $\rho_{\mathrm{s}}$
# settling steadily along the axis of a vertical cylindrical tube of inner
# diameter $D$ filled with an incompressible Newtonian liquid of density
# $\rho_{\mathrm{f}}$ and dynamic viscosity $\eta$. In the creeping-flow limit
# $(Re = \rho_{\mathrm{f}} v d / \eta \ll 1)$, inertia is negligible. In an
# unbounded fluid $(d / D \to 0)$, Stokes' drag $F_{\mathrm{d}} = 3\pi\eta d v_\infty$
# balances the net gravitational minus buoyant weight:
#
# $$ \underbrace{3\pi\eta\,d\,v_\infty}_{\text{Stokes drag}} = \underbrace{\tfrac{\pi}{6}d^3(\rho_{\mathrm{s}}-\rho_{\mathrm{f}})\,g}_{\text{weight minus buoyancy}}
#    \qquad\Longrightarrow\qquad
#    \eta_{\mathrm{Stokes}} = \frac{d^2(\rho_{\mathrm{s}}-\rho_{\mathrm{f}})\,g\,t}{18\,L} , $$
#
# where $v = L / t$ is the terminal velocity measured over vertical distance $L$
# in fall time $t$.
#
# In a tube of finite diameter $D$, the upward return flow of displaced liquid
# through the annular gap increases the hydrodynamic resistance and reduces the
# settling speed on the tube axis by Faxén's wall factor $v / v_\infty = f(\lambda)$
# with aspect ratio $\lambda = d / D$:
#
# $$ f(\lambda) = 1 - 2.104\,\lambda + 2.09\,\lambda^3 - 0.95\,\lambda^5 , \qquad \eta = c\,\eta_{\mathrm{Stokes}}\,f\!\left(\frac{d}{D}\right) , $$
#
# where $c$ [nominal value $1.000$] represents the residual inadequacy of the
# axial infinite-cylinder creeping-flow model (off-axis release, free surface,
# and closed tube bottom).
#
# ### Notation and Units
#
# | Symbol | Meaning | Units |
# |---|---|---|
# | $t$ | Mean fall time between fiducial marks (Type A, $8$ drops) | $\mathrm{s}$ |
# | $d$ | Sphere diameter (micrometer, Type B) | $\mathrm{m}$ |
# | $L$ | Vertical distance between tube marks (ruler, Type B) | $\mathrm{m}$ |
# | $\rho_{\mathrm{s}}$ | Steel sphere density (material data sheet, Type B) | $\mathrm{kg\,m^{-3}}$ |
# | $\rho_{\mathrm{f}}$ | Liquid density (pycnometer, Type B) | $\mathrm{kg\,m^{-3}}$ |
# | $g$ | Local gravitational acceleration (Type B) | $\mathrm{m\,s^{-2}}$ |
# | $D$ | Tube inner diameter (calliper, Type B) | $\mathrm{m}$ |
# | $\lambda$ | Sphere-to-tube diameter ratio $d / D$ | dimensionless |
# | $f(\lambda)$ | Faxén axial wall-hindrance factor | dimensionless |
# | $c$ | Multiplicative wall-model adequacy factor | dimensionless |
# | $\eta$ | Dynamic viscosity of the liquid at tube temperature | $\mathrm{Pa\,s}$ |
#
# ## The inputs and their uncertainties
#
# | Quantity | How obtained | Value | Standard uncertainty | Type |
# |---|---|---|---|---|
# | fall time $t$ | $8$ drops, stopwatch | see below | standard error | A |
# | ball diameter $d$ | micrometer | $2.000\ \mathrm{mm}$ | $0.004\ \mathrm{mm}$ | B |
# | fall distance $L$ | two marks on the tube, ruler | $200.0\ \mathrm{mm}$ | $0.5\ \mathrm{mm}$ | B |
# | ball density $\rho_{\mathrm{s}}$ | data sheet for the steel | $7800\ \mathrm{kg\,m^{-3}}$ | $30\ \mathrm{kg\,m^{-3}}$ | B |
# | liquid density $\rho_{\mathrm{f}}$ | pycnometer | $1260\ \mathrm{kg\,m^{-3}}$ | $2\ \mathrm{kg\,m^{-3}}$ | B |
# | gravity $g$ | local value | $9.810\ \mathrm{m\,s^{-2}}$ | $0.005\ \mathrm{m\,s^{-2}}$ | B |
# | tube inner diameter $D$ | calliper | $40.0\ \mathrm{mm}$ | $0.2\ \mathrm{mm}$ | B |
#
# ### Building a Type B uncertainty: the ball diameter
#
# Three pieces of information are available about the diameter, and none of
# them is a sample standard deviation. Each tolerance bound $\pm a_k$ is
# converted to a standard uncertainty with the rectangular-distribution rules of
# Section 1.3 [$a_k / \sqrt{3}$, or $\Delta / \sqrt{12}$ for digital resolution
# $\Delta$] and combined in quadrature.
# %%
u_resolution = 0.001 / np.sqrt(12)      # micrometer reads to 0.001 mm
u_accuracy = 0.004 / np.sqrt(3)         # maker: "accuracy +/- 0.004 mm", rectangular
u_roundness = 0.005 / np.sqrt(3)        # ball grade: diameter variation within +/- 0.005 mm
u_d_mm = float(np.sqrt(u_resolution**2 + u_accuracy**2 + u_roundness**2))
print(f"resolution {u_resolution:.4f} mm, accuracy {u_accuracy:.4f} mm, roundness {u_roundness:.4f} mm")
print(f"combined standard uncertainty of d: {u_d_mm:.4f} mm  ->  use 0.004 mm")

assert 0.0035 < u_d_mm < 0.0040

# %% [markdown]
# The digital resolution, often the first quantity written down, contributes
# less than $1\,\%$ of the variance of $d$. The fall distance is assembled
# similarly: each etched mark is located within $\pm 0.5\ \mathrm{mm}$
# [rectangular, $0.29\ \mathrm{mm}$], two marks in quadrature give
# $0.41\ \mathrm{mm}$, and an allowance for viewing parallax brings
# $u(L)$ to $0.5\ \mathrm{mm}$.
#
# ### The simulated measurement
#
# Skip the next cell on first reading. It creates one laboratory's experiment:
# every instrument has a systematic offset drawn once from its Type B
# uncertainty and held fixed for the entire experiment, while the stopwatch
# readings scatter randomly from drop to drop.
# %%
# ---- the simulated experiment ------------------------------------------------
eta_true = 1.200                                                  # Pa s (hidden)
names = ["d", "L", "rho_s", "rho_f", "g", "D"]
meas = dict(d=2.000e-3, L=0.2000, rho_s=7800.0, rho_f=1260.0, g=9.810, D=40.0e-3)
unc = dict(d=0.004e-3, L=0.5e-3, rho_s=30.0, rho_f=2.0, g=0.005, D=0.2e-3)
sigma_t, n_drops = 0.15, 8


def faxen(lam):
    """Ratio of the fall velocity on the axis of a tube to that in an unbounded liquid."""
    return 1 - 2.104 * lam + 2.09 * lam**3 - 0.95 * lam**5


def fall_time(eta, d, L, rho_s, rho_f, g, D):
    v_unbounded = d**2 * (rho_s - rho_f) * g / (18 * eta)
    return L / (v_unbounded * faxen(d / D))


# Hidden truth: actual dimensions and densities differ from readings by one fixed error per instrument
actual = {k: meas[k] - rng.normal(0, unc[k]) for k in names}
t_drops = np.round(fall_time(eta_true, **actual) + rng.normal(0, sigma_t, n_drops), 2)
print("fall times (s):", t_drops)

# %% [markdown]
# ## Step 1. The fall time (Type A)
# %%
t_mean, s_t, u_t = ep.mean_sem(t_drops)
print(f"mean {t_mean:.3f} s, standard deviation {s_t:.3f} s, standard error {u_t:.3f} s ({u_t / t_mean:.2%})")

# %% [markdown]
# ## Step 2. Stokes' formula and its budget
# %%
def eta_stokes(t, d, L, rho_s, rho_f, g):
    return d**2 * (rho_s - rho_f) * g * t / (18 * L)


x1 = [t_mean] + [meas[k] for k in names[:5]]
u1 = [u_t] + [unc[k] for k in names[:5]]
rows1, eta1, u_eta1 = ep.budget(eta_stokes, x1, u1, names=["t"] + names[:5])
print(ep.format_budget(rows1, eta1, u_eta1))
print("\neta (Stokes) =", ep.format_result(eta1, u_eta1, "Pa s"))
print(f"Stokes result {eta1:.3f} Pa s, true value {eta_true:.3f} Pa s: "
      f"error {eta1 / eta_true - 1:+.1%}, that is {abs(eta1 - eta_true) / u_eta1:.0f} standard uncertainties")

assert abs(eta1 - eta_true) / u_eta1 > 10.0

# %% [markdown]
# The budget is balanced and yields a combined relative uncertainty below
# $0.8\,\%$, yet the result is $11.5\,\%$ too high—fourteen times its stated
# uncertainty. Nothing in the input uncertainties is at fault; the unbounded
# Stokes model omits the tube wall.
#
# ## Inside the Algorithm
#
# When we multiply $\eta_{\mathrm{Stokes}}$ by Faxén's factor $f(d/D)$ and the
# model-adequacy factor $c$, the full measurement function has $m = 8$ inputs
# $\mathbf{x} = (t, d, L, \rho_{\mathrm{s}}, \rho_{\mathrm{f}}, g, D, c)$:
#
# $$ \eta(\mathbf{x}) = c\,\frac{d^2(\rho_{\mathrm{s}}-\rho_{\mathrm{f}})\,g\,t}{18\,L}\,f\!\left(\frac{d}{D}\right) . $$
#
# First-order GUM propagation computes the sensitivity vector
# $c_i = \partial \eta / \partial x_i$, individual uncertainty contributions
# $|c_i|\,u(x_i)$, combined variance $u_{\mathrm{c}}^2(\eta) = \sum_{i=1}^8 c_i^2 u^2(x_i)$,
# and variance shares $w_i = c_i^2 u^2(x_i) / u_{\mathrm{c}}^2(\eta)$. Notice
# how $d$ enters *both* $d^2$ and $\lambda = d/D$, modifying its dimensionless
# elasticity (logarithmic sensitivity):
#
# $$ E_d = \frac{d}{\eta}\frac{\partial \eta}{\partial d} = 2 + \frac{\lambda\,f'(\lambda)}{f(\lambda)} , \qquad f'(\lambda) = -2.104 + 6.27\,\lambda^2 - 4.75\,\lambda^4 . $$
#
# At $\lambda = 0.05$, $E_d \approx 2 - 0.118 = 1.882$ instead of $2$: a slightly
# oversized ball settles faster by $d^2$, which is partially offset by slightly
# stronger wall hindrance.
#
# > **Numerical Watch-Outs:**
# > - **Shared inputs across base formula and correction:** Propagating
# >   $u(\eta_{\mathrm{Stokes}})$ and $u(f)$ separately and combining them in
# >   quadrature treats $d$ in $\eta_{\mathrm{Stokes}}$ as independent of $d$ in
# >   $f(d/D)$, overstating $d$'s contribution by ignoring their negative
# >   coupling. Always differentiate the composite measurement function
# >   $\eta(\mathbf{x})$ with respect to the primitive inputs.
# > - **Scale-aware finite-difference steps:** Here $d = 2\times 10^{-3}\ \mathrm{m}$
# >   and $\rho_{\mathrm{s}} = 7.8\times 10^3\ \mathrm{kg\,m^{-3}}$ differ by six
# >   orders of magnitude. Using a fixed absolute step $h = 10^{-6}$ would step
# >   $d$ by $0.05\,\%$ while stepping $\rho_{\mathrm{s}}$ by $1.3\times 10^{-10}$
# >   relatively, inviting floating-point cancellation. Scale-relative central
# >   differences $h_i = 10^{-5}\max(|x_i|, u_i)$ maintain uniform $\mathcal{O}(h_i^2)$
# >   accuracy across all units.
# %%
def eta_corrected(t, d, L, rho_s, rho_f, g, D, c):
    return c * eta_stokes(t, d, L, rho_s, rho_f, g) * faxen(d / D)


x2 = np.array(x1 + [meas["D"], 1.0], dtype=float)
u2 = np.array(u1 + [unc["D"], 0.005], dtype=float)
labels = ["t", "d", "L", "rho_s", "rho_f", "g", "D", "c (model)"]

# Exact analytical sensitivity vector c_i = d(eta)/d(x_i)
eta0 = float(eta_corrected(*x2))
lam0 = meas["d"] / meas["D"]
f0 = faxen(lam0)
fp0 = -2.104 + 6.27 * lam0**2 - 4.75 * lam0**4

c_exact = np.array([
    eta0 / x2[0],                                       # d(eta)/dt
    eta0 / x2[1] * (2.0 + lam0 * fp0 / f0),             # d(eta)/dd (coupled)
    -eta0 / x2[2],                                      # d(eta)/dL
    eta0 / (x2[3] - x2[4]),                             # d(eta)/drho_s
    -eta0 / (x2[3] - x2[4]),                            # d(eta)/drho_f
    eta0 / x2[5],                                       # d(eta)/dg
    eta0 * (-lam0 * fp0 / f0) / x2[6],                  # d(eta)/dD
    eta0 / x2[7],                                       # d(eta)/dc
])
u_eta_manual = float(np.sqrt(np.sum((c_exact * u2) ** 2)))
print(f"Analytical elasticity wrt d: E_d = {2.0 + lam0 * fp0 / f0:.4f} (unbounded Stokes: 2.0000)")
print(f"Analytical combined u(eta) : {u_eta_manual:.5f} Pa s")

# %% [markdown]
# ## Step 3. The wall correction and model-adequacy budget
#
# For our $2\ \mathrm{mm}$ sphere in a $40\ \mathrm{mm}$ tube $(\lambda = 0.05)$,
# Faxén's factor is $f(0.05) = 0.8951$: the wall slows the sphere by more than
# $10\,\%$. Because the sphere may settle slightly off-axis and the tube has a
# finite length, we judge the wall correction itself to be accurate to about
# $5\,\%$ of $(1 - f) \approx 0.105$, or $0.5\,\%$ of $\eta$, represented by
# $c = 1.000 \pm 0.005$. Let us compute the full budget with `ep.budget` and
# verify agreement with our analytical Jacobian.
# %%
rows2, eta2, u_eta2 = ep.budget(eta_corrected, x2, u2, names=labels)
print(ep.format_budget(rows2, eta2, u_eta2))
print(f"\nwall factor f = {faxen(meas['d'] / meas['D']):.4f}")
print("eta (corrected) =", ep.format_result(eta2, u_eta2, "Pa s"))
print(f"deviation from the true value: {abs(eta2 - eta_true) / u_eta2:.1f} standard uncertainties")

c_ep = np.array([r["sensitivity"] for r in rows2])
assert np.allclose(c_ep, c_exact, rtol=1e-9)
assert np.isclose(u_eta2, u_eta_manual, rtol=1e-11)
assert abs(eta2 - eta_true) < 1.5 * u_eta2

# %% [markdown]
# With Faxén's wall correction applied, the viscosity agrees with the true value
# $\eta_{\mathrm{true}} = 1.200\ \mathrm{Pa\,s}$ well within one standard
# uncertainty. Three structural features of the budget stand out:
#
# * The tube diameter $D$ enters only through $1 - f(d/D) \approx 0.105$; even
#   though $D$ is known to $0.5\,\%$, its relative effect on $\eta$ is
#   $0.5\,\% \times 0.118 \approx 0.06\,\%$, contributing almost zero variance.
# * The model-adequacy factor $c$ is now the single largest contributor alongside
#   $\rho_{\mathrm{s}}$ and $d$, making our engineering judgement transparent in
#   the table.
# * The sensitivity to $d$ is slightly smaller than in unbounded Stokes flow
#   because $E_d = 1.882 < 2$.
# %%
fig, axes = ep.figure(1, 2)

ax = axes[0]
share = np.array([r["variance_fraction"] for r in rows2]) * 100
order = np.argsort(share)
tex = {
    "t": "$t$", "d": "$d$", "L": "$L$",
    "rho_s": r"$\rho_{\mathrm{s}}$", "rho_f": r"$\rho_{\mathrm{f}}$",
    "g": "$g$", "D": "$D$", "c (model)": "wall model $c$",
}
ax.barh([tex[labels[i]] for i in order], share[order], color=ep.COLORS["cobalt"], height=0.6)
ax.set_xlabel(r"share of variance of $\eta$ (%)")
ax.set_ylabel("budget input quantity")
ax.tick_params(axis="y", which="minor", left=False, right=False)
ax.set_xlim(0, 36)
ep.panel_label(ax, "(a)", x=0.88, y=0.14)

ax = axes[1]
ax.errorbar([0], [eta1], yerr=[u_eta1], fmt="o", color=ep.COLORS["crimson"],
            label="unbounded Stokes law")
ax.errorbar([1], [eta2], yerr=[u_eta2], fmt="s", color=ep.COLORS["cobalt"],
            label="with Faxén wall correction")
ax.axhline(eta_true, color="k", ls="--", lw=1.0, label=r"true viscosity ($1.200$ Pa s)")
ax.set_xlim(-0.55, 1.55)
ax.set_xticks([0, 1])
ax.set_xticklabels(["Stokes", "Wall-corrected"])
ax.tick_params(axis="x", which="minor", bottom=False, top=False)
ax.set_ylabel(r"dynamic viscosity $\eta$ (Pa s)")
ax.set_ylim(1.16, 1.38)
ax.legend(loc="upper right", fontsize=8.5)
ep.panel_label(ax, "(b)", x=0.05, y=0.94)
plt.show()

# %% [markdown]
# ### How to Read the Figures
#
# * **Panel (a)** ranks the eight input quantities of `eta_corrected` by their
#   percentage share $c_i^2 u^2(x_i) / u_{\mathrm{c}}^2(\eta)$ of the combined
#   variance. Three Type B terms—the wall-model factor $c$, the steel density
#   $\rho_{\mathrm{s}}$, and the sphere diameter $d$ — account for nearly
#   $85\,\%$ of the total variance, whereas $t$ (Type A), $L$, $D$,
#   $\rho_{\mathrm{f}}$, and $g$ together contribute the remaining $15\,\%$.
# * **Panel (b)** compares the unbounded Stokes estimate $\eta_{\mathrm{Stokes}}$
#   [crimson circle, $\pm 1 u$] against the Faxén wall-corrected estimate
#   $\eta_{\mathrm{corr}}$ [cobalt square, $\pm 1 u$] relative to
#   $\eta_{\mathrm{true}} = 1.200\ \mathrm{Pa\,s}$ (black dashed line). The
#   $10.5\,\%$ wall correction shifts the result by fourteen standard
#   uncertainties onto the true value while expanding the error bar modestly to
#   reflect $u(c)$.
#
# ## Step 4. Testing the budget across an ensemble of laboratories
#
# A Type B error is constant within any single laboratory: one micrometer reads
# $0.003\ \mathrm{mm}$ high every day. Its standard uncertainty describes the
# dispersion across an *ensemble* of independently calibrated laboratories, each
# equipped with its own micrometer, ruler, steel batch, pycnometer, and tube.
# We simulate $20\,000$ such laboratories below.
# %%
n_lab = 20_000
M = {k: meas[k] + rng.normal(0, unc[k], n_lab) for k in names}
t_lab = fall_time(eta_true, **meas) + rng.normal(0, sigma_t / np.sqrt(n_drops), n_lab)
eta_lab = eta_corrected(t_lab, M["d"], M["L"], M["rho_s"], M["rho_f"], M["g"], M["D"], 1.0)

rel_scatter_mc = float(eta_lab.std(ddof=1) / eta_true)
rel_budget_no_c = float(np.sqrt(u_eta2**2 - (0.005 * eta2)**2) / eta2)
rel_budget_with_c = float(u_eta2 / eta2)
rel_bias_mc = float(eta_lab.mean() / eta_true - 1.0)

print(f"scatter of eta over {n_lab} simulated laboratories: {rel_scatter_mc:.3%}")
print(f"budget without the model term                     : {rel_budget_no_c:.3%}")
print(f"budget with the model term                        : {rel_budget_with_c:.3%}")
print(f"mean over laboratories / true value - 1           : {rel_bias_mc:+.4%}")

assert np.isclose(rel_scatter_mc, rel_budget_no_c, rtol=0.03)
assert abs(rel_bias_mc) < 5e-4

# %% [markdown]
# The interlaboratory scatter matches the linear budget excluding $c$ to three
# decimal places, because Faxén's formula was used as the exact forward law of
# the simulator. In real measurements, $u(c)$ accounts for physical departures
# from that idealized geometry, which no simulation built on the same formula
# can test by itself.
#
# ## Step 5. What the uncertainty does not cover
#
# Our reported value $\eta = 1.202 \pm 0.011\ \mathrm{Pa\,s}$ $(0.9\,\%)$ refers
# to the viscosity of the liquid *inside the tube at the moment of the test*.
# Glycerol's viscosity drops from roughly $1.41\ \mathrm{Pa\,s}$ at
# $20\ ^\circ\mathrm{C}$ to $0.61\ \mathrm{Pa\,s}$ at $30\ ^\circ\mathrm{C}$ — about
# $8\,\%\ \mathrm{K^{-1}}$. Reporting the number as "the viscosity at
# $22.0\ ^\circ\mathrm{C}$" with a thermometer uncertain by $u(T) = 0.3\ \mathrm{K}$
# introduces
#
# $$ \frac{u_\eta}{\eta}\bigg|_{\mathrm{temperature}} \approx 0.08\ \mathrm{K^{-1}} \times 0.3\ \mathrm{K} = 2.4\,\% , $$
#
# nearly three times the entire mechanical and timing budget combined. Absorbed
# atmospheric moisture acts similarly because glycerol is hygroscopic. An
# uncertainty budget answers the question posed by its measurement model;
# defining the measurand completely comes first.
#
# ## Summary and Self-Check Questions
#
# * Type B standard uncertainties are converted from tolerances, certificates,
#   and physical bounds into standard deviations and combined in quadrature.
# * A tight random and instrument budget $(< 0.8\,\%)$ cannot protect against an
#   incomplete physical model [$11.5\,\%$ wall bias].
# * Known systematic effects should be corrected explicitly, and the uncertainty
#   of the correction law entered as an explicit budget parameter.
# * Complete specification of the measurand (temperature, purity, shear regime)
#   determines which environmental variables belong inside the model.
#
# > **Self-Check Question 1:** Why does a $0.5\,\%$ uncertainty in the tube
# > diameter $D$ contribute less than $0.2\,\%$ of the variance of $\eta$,
# > whereas a $0.2\,\%$ uncertainty in the ball diameter $d$ contributes more
# > than $20\,\%$?
# >
# > *Answer:* The elasticity of $\eta$ with respect to $D$ is
# > $E_D = -\lambda f'(\lambda)/f(\lambda) \approx +0.118$, whereas
# > $E_d = 2 + \lambda f'(\lambda)/f(\lambda) \approx +1.882$ is sixteen times
# > larger. Thus $|E_D|\,(u_D/D) \approx 0.06\,\%$ while
# > $|E_d|\,(u_d/d) \approx 0.38\,\%$, giving $(0.38/0.06)^2 \approx 40$ times
# > more variance from $d$ than from $D$.
#
# > **Self-Check Question 2:** Why would dropping $32$ balls instead of $8$
# > hardly reduce the combined uncertainty $u_{\mathrm{c}}(\eta)$?
# >
# > *Answer:* In Panel (a), the Type A fall-time variance share is only about
# > $6\,\%$. Quadrupling $n_{\mathrm{drops}}$ cuts the timing variance by four
# > [from $6\,\%$ to $1.5\,\%$], reducing $\sqrt{u_{\mathrm{c}}^2}$ by just
# > $1 - \sqrt{0.955} \approx 2.3\,\%$ because the Type B uncertainties [$c$,
# > $\rho_{\mathrm{s}}$, $d$, $L$] dominate.
#
# ## References
#
# * J. Happel and H. Brenner, *Low Reynolds Number Hydrodynamics* (Prentice-Hall,
#   1965), for Faxén's wall correction to Stokes' law.
# * JCGM 100:2008, *Evaluation of measurement data — Guide to the expression of
#   uncertainty in measurement* (GUM), Annex H.
# * C. W. Oseen, "Über die Stokes'sche Formel, und über eine verwandte Aufgabe
#   in der Hydrodynamik", *Ark. Mat. Astron. Fys.* **6**(29), 1 (1910).
# * J. R. Taylor, *An Introduction to Error Analysis*, 2nd ed. (University
#   Science Books, 1997), Chapter 3.
#
# ## Exercises
#
# [Worked Solutions →](../../solutions/21_solutions.ipynb)
#
# 1. **Targeting the dominant budget contributor.** Identify which single input
#    quantity in `rows2`, if its uncertainty were eliminated completely
#    $(u_i \to 0)$, would reduce $u_{\mathrm{c}}(\eta)$ the most, and compute
#    the resulting relative uncertainty both for $u_i \to 0$ and for halving
#    that input's uncertainty.
# 2. **Sphere-size trade-off [$d = 1.000\ \mathrm{mm}$ vs. $2.000\ \mathrm{mm}$].**
#    Repeat the wall-corrected uncertainty budget for a smaller sphere of
#    diameter $d = 1.000\ \mathrm{mm}$ with the same absolute micrometer
#    uncertainty $u(d) = 0.004\ \mathrm{mm}$, the same stopwatch scatter
#    $\sigma_t = 0.15\ \mathrm{s}$ over $8$ drops, and a reduced wall-model
#    uncertainty $u(c) = 0.05\,(1 - f(d/D))$ (still $5\,\%$ of the wall
#    correction itself). Compare the wall shift, fall time, and combined
#    relative uncertainty $u_{\mathrm{c}}(\eta)/\eta$ across sphere diameters
#    $d \in [0.5, 4.0]\ \mathrm{mm}$.
# 3. **Reynolds number and Oseen's inertial drag correction.** Compute the
#    Reynolds number $Re = \rho_{\mathrm{f}} v d / \eta$ of the $2\ \mathrm{mm}$
#    sphere in the experiment. Using Oseen's (1910) first inertial factor
#    $F / F_{\mathrm{Stokes}} = 1 + \frac{3}{16} Re$ [so $\eta$ is divided by
#    $1 + \frac{3}{16} Re$], determine whether inertia shifts $\eta$ on the
#    scale of $u_{\mathrm{c}}(\eta)$ in glycerol, and find the threshold
#    viscosity $\eta_{\mathrm{crit}}$ below which Oseen's correction exceeds
#    $0.5\,\%$.
# 4. **Monte Carlo propagation with rectangular Type B priors.** Propagate the
#    corrected viscosity model via `ep.monte_carlo` $(n = 200\,000)$, assigning
#    a normal distribution to $t$ and $c$ and rectangular (`"uniform"`)
#    distributions of matching standard deviations to the physical Type B
#    instrument inputs $(d, L, \rho_{\mathrm{s}}, \rho_{\mathrm{f}}, g, D)$.
#    Compare the Monte Carlo mean, standard deviation, and $95\,\%$ coverage
#    interval against the linearised Gaussian approximation.
# 5. **Explicit Arrhenius viscosity–temperature coupling.** Fit the two-parameter
#    relation $\eta(T) = A_\eta \exp(B / T)$ to the handbook glycerol values
#    $\eta(293.15\ \mathrm{K}) = 1.41\ \mathrm{Pa\,s}$ and
#    $\eta(303.15\ \mathrm{K}) = 0.61\ \mathrm{Pa\,s}$. Refer the measured
#    viscosity from tube temperature $T_{\mathrm{tube}} = 295.15\ \mathrm{K}$ to
#    a reference temperature $T_{\mathrm{ref}} = 295.15\ \mathrm{K}$ via
#    $\eta_{\mathrm{ref}} = \eta_{\mathrm{corr}}\exp[B(1/T_{\mathrm{ref}} - 1/T_{\mathrm{tube}})]$
#    when the thermometer reading $T_{\mathrm{tube}}$ has standard uncertainty
#    $u(T_{\mathrm{tube}}) = 0.30\ \mathrm{K}$, and compute the expanded
#    9-input uncertainty budget.
# %% [markdown]
# * * *
#
# **Previous:** [20. Physics: the acceleration of gravity from a pendulum](20_pendulum_g.ipynb) &nbsp;·&nbsp; **Next:** [22. Chemistry: activation energy from an Arrhenius plot](22_arrhenius_activation_energy.ipynb)
