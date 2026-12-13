# %% [markdown]
# # 26. Mechanical engineering: tolerance stack-up and inspection
#
# **Track:** core example &nbsp;·&nbsp; **Uses:** Chapters 3, 10, 12 and 18
#
# **Reading:** Taylor, ch. 3.3–3.6 · Fornasini, appendix E.1 · Rouaud, ch. V ·
# JCGM 100:2008 (GUM), clauses 5.1 and 6 · Creveling, *Tolerance Design* ·
# Bryan (1979) · ISO 14253-1
#
# A mechanical product is assembled from components whose machined dimensions
# vary around their nominal targets. Tolerance allocation is uncertainty
# propagation run in reverse: given functional clearance limits on an assembly,
# the designer specifies how much each part may vary. The three standard
# engineering methods correspond directly to three pillars of error analysis:
#
# * **worst-case stack-up**: linear sum of tolerances $\sum_i t_i$ (the upper
#   bound of Taylor, Section 3.3);
# * **root sum of squares (RSS)**: quadrature sum $\sqrt{\sum_i t_i^2}$ for
#   independent, centred Gaussian processes (Section 3.2);
# * **Monte Carlo stack-up**: direct sampling of realistic non-normal or
#   mean-shifted manufacturing distributions (Chapter 10, JCGM 101).
#
# After comparing these three methods on a six-component shaft assembly, we
# examine the metrology of final inspection: geometric **Abbe offset error**
# versus second-order **cosine misalignment error** derived via planar
# homogeneous transformation matrices, and **guard-banded acceptance rules**
# under ISO 14253-1.
#
# ## Learning Objectives
#
# * **Conceptual:** Contrast worst-case linear addition (required for systematic
#   process mean shifts) with RSS quadrature addition (valid for independent
#   centred variations), and explain Abbe's metrological principle and
#   ISO 14253-1 consumer-risk guard bands.
# * **Algorithmic:** Formulate planar $\mathrm{SE}(2)$ homogeneous kinematic
#   transformations for gauge contact geometry, propagate first-order Abbe and
#   second-order cosine errors linearly and via Monte Carlo, and evaluate
#   false-accept / false-reject rates across guard-band widths.
# * **Verification:** Cross-check linear and Monte Carlo Abbe uncertainties,
#   quantify variance budget shares for cost-effective tolerance tightening, and
#   verify Monte Carlo inspection risks against deterministic 1D guard-band
#   quadrature.
# %%
from scipy import special

rng = np.random.default_rng(126)

# %% [markdown]
# ## Physical Principles and the Measurement Model
#
# ### 1. One-dimensional axial tolerance chain
#
# A housing bore of internal length $L_{\mathrm{H}}$ retains five stacked shaft
# components (two bearings, a spacer, a gear, and a circlip) of lengths
# $L_1, \dots, L_5$. The axial clearance gap is the linear functional
#
# $$ g(\mathbf{L}) = L_{\mathrm{H}} - \sum_{k=1}^{5} L_k = \mathbf{s}^{\mathsf{T}}\mathbf{L} , \qquad \mathbf{s} = (+1, -1, -1, -1, -1, -1)^{\mathsf{T}} , $$
#
# required to satisfy $\mathrm{LSL} \le g \le \mathrm{USL}$ with
# $[\mathrm{LSL}, \mathrm{USL}] = [0.10, 0.50]\ \mathrm{mm}$. For bilateral
# tolerances $\pm t_i$, the worst-case half-range, RSS half-range [assuming
# centred processes with $t_i = 3\sigma_i$], and process capability index
# $C_{pk}$ are
#
# $$ \Delta g_{\mathrm{WC}} = \sum_{i=1}^{6} t_i , \qquad \Delta g_{\mathrm{RSS}} = \sqrt{\sum_{i=1}^{6} t_i^2} , \qquad C_{pk} = \frac{\min(\mathrm{USL} - \mu_g,\; \mu_g - \mathrm{LSL})}{3\,\sigma_g} . $$
#
# ### 2. Planar kinematic chain of caliper inspection (Abbe and cosine errors)
#
# When a Vernier or digital caliper reads scale displacement $x$ along its main
# beam while contacting the workpiece at Abbe offset distance $h$ along the jaw,
# an angular guideway play $\theta$ tilts the moving jaw. In homogeneous
# $\mathrm{SE}(2)$ coordinates, translating by $(x, 0)$, rotating by $\theta$,
# and advancing $(0, h)$ along the jaw maps the contact point to
#
# $$ \begin{pmatrix} x_{\mathrm{c}} \\ y_{\mathrm{c}} \\ 1\end{pmatrix} =
#    \begin{pmatrix} 1 & 0 & x \\ 0 & 1 & 0 \\ 0 & 0 & 1\end{pmatrix}
#    \begin{pmatrix} \cos\theta & -\sin\theta & 0 \\ \sin\theta & \cos\theta & 0 \\ 0 & 0 & 1\end{pmatrix}
#    \begin{pmatrix} 0 \\ h \\ 1\end{pmatrix} =
#    \begin{pmatrix} x - h\sin\theta \\ h\cos\theta \\ 1\end{pmatrix} , $$
#
# creating the first-order **Abbe error** $e_{\mathrm{Abbe}} = x_{\mathrm{c}} - x = -h\sin\theta \approx -h\theta$
# (Bryan 1979). By contrast, tilting the entire gauge axis by angle $\varphi$
# relative to the gap normal produces the even-parity **cosine error**
# $e_{\cos} = g\,(1/\cos\varphi - 1) \approx \frac{1}{2} g \varphi^2$.
#
# ### Notation and Units
#
# | Symbol | Meaning | Units |
# |---|---|---|
# | $L_{\mathrm{H}}, L_1 \dots L_5$ | Housing bore length and five stacked shaft part lengths | $\mathrm{mm}$ |
# | $t_i$ | Bilateral dimensional tolerance $\pm t_i$ of component $i$ | $\mathrm{mm}$ |
# | $g, \mathrm{LSL}, \mathrm{USL}$ | Axial clearance gap and lower/upper specification limits | $\mathrm{mm}$ |
# | $C_{pk}$ | Process capability index | dimensionless |
# | $h$ | Abbe offset from caliper scale axis to jaw contact line | $\mathrm{mm}$ |
# | $\theta$ | Moving-jaw angular guide play — $\pm 0.5\ \mathrm{mrad}$ uniform | $\mathrm{rad}$ |
# | $\varphi$ | Misalignment angle between gauge axis and gap normal | $\mathrm{rad}$ |
# | $u_{\mathrm{meas}}, U$ | Combined standard $(k=1)$ and expanded $(k=2)$ inspection uncertainty | $\mathrm{mm}$ or $\mathrm{\mu m}$ |
# | $w_{\mathrm{g}}$ | ISO 14253-1 inward acceptance guard band | $\mathrm{mm}$ or $\mathrm{\mu m}$ |
#
# ## Step 1. Worst-case, RSS, and Monte Carlo stack-up
# %%
names = ["housing", "bearing 1", "spacer", "gear", "bearing 2", "circlip"]
nominal = np.array([50.30, 15.00, 10.00, 9.50, 15.00, 0.50])     # mm
tol = np.array([0.10, 0.04, 0.05, 0.05, 0.04, 0.03])             # +/- mm
sign = np.array([+1, -1, -1, -1, -1, -1])
LSL, USL = 0.10, 0.50

g_nom = float(sign @ nominal)
wc = float(np.sum(tol))
rss = float(np.sqrt(np.sum(tol**2)))
print(f"nominal gap {g_nom:.2f} mm, specification {LSL:.2f} to {USL:.2f} mm")
print(f"worst case: {g_nom:.2f} +/- {wc:.2f} mm  ->  {g_nom - wc:.2f} to {g_nom + wc:.2f} mm")
print(f"RSS:        {g_nom:.2f} +/- {rss:.3f} mm  ->  {g_nom - rss:.3f} to {g_nom + rss:.3f} mm")

# %% [markdown]
# Worst-case analysis rejects the design $(g \in [-0.01, 0.61]\ \mathrm{mm})$,
# whereas RSS predicts comfortable conformance $(g \in [0.163, 0.437]\ \mathrm{mm})$.
# Monte Carlo simulation tests three concrete shop-floor process models:
#
# 1. **RSS assumptions:** centred normal parts, $\sigma_i = t_i / 3$;
# 2. **Uniform (go/no-go sorted):** rectangular within $\pm t_i$, $\sigma_i = t_i / \sqrt{3}$;
# 3. **Shifted [$1.5\sigma$ drift]:** normal with $\sigma_i = t_i / 3$, each mean
#    drifted by $1.5\sigma_i$ toward closing the clearance gap.
# %%
n_mc = 400_000


def simulate(kind, gen):
    if kind == "RSS assumptions":
        x_m = nominal + gen.normal(0, tol / 3, (n_mc, tol.size))
    elif kind == "uniform":
        x_m = nominal + gen.uniform(-tol, tol, (n_mc, tol.size))
    else:
        x_m = nominal - sign * 1.5 * tol / 3 + gen.normal(0, tol / 3, (n_mc, tol.size))
    return x_m @ sign


scenarios = ["RSS assumptions", "uniform", "shifted"]
gaps = {k: simulate(k, rng) for k in scenarios}
print("scenario           mean gap   sd      yield     Cpk     out of spec (ppm)")
for k in scenarios:
    g_arr = gaps[k]
    mu, sd = float(g_arr.mean()), float(g_arr.std())
    yld = float(np.mean((g_arr >= LSL) & (g_arr <= USL)))
    cpk = min(USL - mu, mu - LSL) / (3 * sd)
    print(f"{k:17s}  {mu:6.3f}   {sd:6.4f}   {yld:7.4f}   {cpk:5.2f}   {1e6 * (1 - yld):8.0f}")

assert np.isclose(gaps["RSS assumptions"].std(), rss / 3.0, rtol=0.01)
assert np.isclose(gaps["uniform"].std(), rss / np.sqrt(3.0), rtol=0.01)
assert np.isclose(gaps["shifted"].mean(), g_nom - 0.5 * wc, atol=0.001)

# %% [markdown]
# Coherent mean shifts add *linearly* $(\Delta\mu_g = -1.5\sum_i \sigma_i = -0.5\,\Delta g_{\mathrm{WC}} = -0.155\ \mathrm{mm})$,
# driving $C_{pk}$ down to $0.33$, whereas independent zero-mean fluctuations
# add in quadrature regardless of whether individual parts are Gaussian or
# uniform.
#
# ## Step 2. Variance budget for tolerance allocation
#
# Because $|\partial g / \partial L_i| = 1$ for every component, component $i$'s
# share of $\mathrm{Var}(g)$ is $t_i^2 / \sum_j t_j^2$ (Chapter 18).
# %%
var_share = tol**2 / np.sum(tol**2)
for nm, t_val, v_sh in zip(names, tol, var_share):
    print(f"  {nm:10s}  +/- {t_val:.2f} mm   variance share {v_sh:5.1%}")
tol2 = tol.copy()
tol2[0] = 0.05
rss2 = float(np.sqrt(np.sum(tol2**2)))
print(f"housing tolerance halved: RSS spread +/- {rss2:.3f} mm (was +/- {rss:.3f} mm)")

assert var_share[0] > 0.50
assert rss2 < 0.82 * rss

# %% [markdown]
# The housing bore alone contributes $53.2\,\%$ of the gap variance; tightening
# its tolerance from $\pm 0.10\ \mathrm{mm}$ to $\pm 0.05\ \mathrm{mm}$ shrinks
# the assembly spread by $22\,\%$.
#
# ## Inside the Algorithm
#
# Before evaluating the caliper inspection budget and ISO 14253-1 decision risks,
# let us examine two algorithmic subtleties in kinematic propagation and
# guard-band risk integration:
#
# 1. **First-order Jacobian vs. second-order geometric nonlinearity.** From our
#    $\mathrm{SE}(2)$ matrix product $x_{\mathrm{c}}(x, \theta; h) = x - h\sin\theta$,
#    the exact derivative at $\theta = 0$ is $\partial x_{\mathrm{c}} / \partial \theta |_{\theta=0} = -h$,
#    so first-order propagation gives $u_{\mathrm{lin}}(x_{\mathrm{c}}) = h\,u(\theta)$ — matching
#    Monte Carlo to $\mathcal{O}(\theta_{\max}^2) \sim 10^{-7}$. Conversely, for
#    cosine misalignment $x_{\cos}(g, \varphi) = g / \cos\varphi$,
#    $\partial x_{\cos} / \partial \varphi |_{\varphi=0} = 0$: first-order GUM
#    propagation returns *identically zero* uncertainty, missing the one-sided
#    positive bias $\mathbb{E}[e_{\cos}] \approx \frac{1}{6} g \varphi_{\max}^2$
#    that Monte Carlo captures automatically.
# 2. **Deterministic quadrature for rare-event guard-band risks.** At guard band
#    $w_{\mathrm{g}} = 2 U$, false-accept rates drop to single-digit parts per
#    million $(\sim 10^{-6})$, where a 400 000-trial Monte Carlo run sees
#    only a handful of events. Because the sum of six independent uniform part
#    tolerances is well approximated by a normal process density $p_G(g)$ [and
#    given any $g$, $g_{\mathrm{meas}} \mid g \sim \mathcal{N}(g, u_{\mathrm{meas}}^2)$],
#    conditioning on the true gap $g$ yields a smooth 1D integral over the exact
#    Gaussian acceptance probability
#
#    $$ P_{\mathrm{acc}}(g; w_{\mathrm{g}}) = \Phi\!\left(\frac{\mathrm{USL} - w_{\mathrm{g}} - g}{u_{\mathrm{meas}}}\right) - \Phi\!\left(\frac{\mathrm{LSL} + w_{\mathrm{g}} - g}{u_{\mathrm{meas}}}\right) , $$
#
#    which resolves sub-ppm tail risks free of Monte Carlo shot noise.
#
# > **Numerical Watch-Outs:**
# > - **Even-parity geometric errors vanish in first-order Jacobians:** Always
# >   check whether $\partial f / \partial x_i = 0$ at nominal alignment
# >   $(\varphi = 0)$; whenever symmetry forces a zero gradient, propagate via
# >   Monte Carlo (`ep.monte_carlo`) or second-order Taylor terms.
# > - **Python loop-variable binding in closures:** When passing
# >   `lambda x, th, h=h: contact_x(x, th, h)` inside a loop over `h_values`,
# >   bind `h=h` as a default argument so the closure captures the current
# >   offset value cleanly.
# %%
def contact_x(x_pos, theta_ang, h_off):
    T_mat = np.array([[1.0, 0.0, x_pos], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    R_mat = np.array([
        [np.cos(theta_ang), -np.sin(theta_ang), 0.0],
        [np.sin(theta_ang), np.cos(theta_ang), 0.0],
        [0.0, 0.0, 1.0],
    ])
    return float((T_mat @ R_mat @ np.array([0.0, h_off, 1.0]))[0])


theta_lim = 0.5e-3                                    # rad, uniform +/- jaw play
u_theta = theta_lim / np.sqrt(3.0)
x_read = 0.30                                         # mm, nominal gap reading
h_values = np.array([0.0, 2.0, 5.0, 10.0, 20.0, 30.0, 40.0])   # mm
u_lin, u_mc, bias_mc = [], [], []
theta_s = rng.uniform(-theta_lim, theta_lim, 200_000)

for h in h_values:
    _, u_val = ep.propagate(lambda x_v, th_v, h=h: contact_x(x_v, th_v, h), [x_read, 0.0], u=[0.0, u_theta])
    err = -h * np.sin(theta_s)
    u_lin.append(float(u_val))
    u_mc.append(float(err.std()))
    bias_mc.append(float(err.mean()))

for h, ul, um in zip(h_values, u_lin, u_mc):
    print(f"Abbe offset h = {h:4.0f} mm: standard uncertainty from jaw play  "
          f"linear {1e3 * ul:5.2f} um,  Monte Carlo {1e3 * um:5.2f} um")

phi_lim = 10e-3
_, u_cos_lin = ep.propagate(lambda g_v, ph: g_v * (1.0 / np.cos(ph) - 1.0), [x_read, 0.0], u=[0.0, phi_lim / np.sqrt(3.0)])
phi = rng.uniform(-phi_lim, phi_lim, 200_000)
cos_err = x_read * (1.0 / np.cos(phi) - 1.0)
print(f"cosine error (+/-10 mrad): first-order linear u = {1e6 * u_cos_lin:.3f} nm, "
      f"MC mean = {1e6 * cos_err.mean():.3f} nm, MC max = {1e6 * cos_err.max():.3f} nm")

assert np.allclose(u_lin, h_values * u_theta, rtol=1e-6, atol=1e-12)
assert np.allclose(u_lin[1:], u_mc[1:], rtol=0.01)
assert u_cos_lin < 1e-12

# %% [markdown]
# ## Step 3. Inspection budget and ISO 14253-1 guard-banded acceptance
#
# Combining digital caliper resolution $(0.010\ \mathrm{mm} / \sqrt{12} = 2.9\ \mathrm{\mu m})$,
# contact repeatability $(4.0\ \mathrm{\mu m})$, and Abbe uncertainty at
# $h = 30\ \mathrm{mm}$ $(8.7\ \mathrm{\mu m})$ yields standard uncertainty
# $u_{\mathrm{meas}} = 10.0\ \mathrm{\mu m}$ and expanded uncertainty
# $U = 2 u_{\mathrm{meas}} = 20\ \mathrm{\mu m}$. We evaluate false-accept and
# false-reject rates across guard bands $w_{\mathrm{g}} \in [0, 2U]$ both by
# Monte Carlo on the `"uniform"` production lot and by smooth 1D CLT quadrature.
# %%
u_res = 0.010 / np.sqrt(12.0)
u_rep = 0.004
u_abbe = u_lin[list(h_values).index(30.0)]
u_meas = float(np.sqrt(u_res**2 + u_rep**2 + u_abbe**2))
print(f"inspection uncertainty: resolution {1e3 * u_res:.1f} um, repeatability {1e3 * u_rep:.1f} um, "
      f"Abbe {1e3 * u_abbe:.1f} um  ->  u = {1e3 * u_meas:.1f} um, U (k=2) = {2e3 * u_meas:.0f} um")

g_true = gaps["uniform"]
g_meas = g_true + rng.normal(0, u_meas, g_true.size)
good = (g_true >= LSL) & (g_true <= USL)
U = 2 * u_meas
bands = np.linspace(0, 2 * U, 9)
fa, fr = [], []
for gb in bands:
    accept = (g_meas >= LSL + gb) & (g_meas <= USL - gb)
    fa.append(float(np.mean(accept & ~good)))
    fr.append(float(np.mean(~accept & good)))
fa, fr = np.array(fa), np.array(fr)


def norm_cdf(z_arr):
    return 0.5 * (1.0 + special.erf(z_arr / np.sqrt(2.0)))


# Smooth 1D CLT quadrature cross-check for false-accept rate at gb = U
sd_unif = rss / np.sqrt(3.0)
g_quad_low = np.linspace(g_nom - 6 * sd_unif, LSL, 2000)
p_g_low = np.exp(-0.5 * ((g_quad_low - g_nom) / sd_unif) ** 2) / (sd_unif * np.sqrt(2 * np.pi))
p_acc_U_low = norm_cdf((USL - U - g_quad_low) / u_meas) - norm_cdf((LSL + U - g_quad_low) / u_meas)
fa_clt_U = 2.0 * float(np.trapezoid(p_g_low * p_acc_U_low, g_quad_low))

print(f"\nactually out of specification: {float(np.mean(~good)):.2%}")
for gb, a_r, r_r in zip(bands, fa, fr):
    print(f"guard band {1e3 * gb:5.1f} um: false accepts {1e6 * a_r:6.0f} ppm, false rejects {r_r:6.2%}")
print(f"1D CLT quadrature cross-check at guard band U: false accepts ~ {1e6 * fa_clt_U:.0f} ppm")

idx_U = 4  # bands[4] == U
assert fa[idx_U] < 0.05 * fa[0]
assert fr[idx_U] > fr[0]

# %%
fig, axes = ep.figure(2, 2)

ax = axes[0, 0]
bins = np.linspace(-0.05, 0.65, 141)
cols_s = [ep.COLORS["cobalt"], ep.COLORS["cerulean"], ep.COLORS["crimson"]]
for k, col in zip(scenarios, cols_s):
    ax.hist(gaps[k], bins, density=True, histtype="step", lw=1.5, color=col, label=k)
ax.axvspan(LSL, USL, color="0.90", zorder=0, label="spec limits")
ax.hlines(10.5, g_nom - wc, g_nom + wc, color="0.20", lw=3.5)
ax.hlines(9.7, g_nom - rss, g_nom + rss, color=ep.COLORS["cobalt"], lw=3.5)
ax.text(g_nom + wc + 0.012, 10.5, "worst case", fontsize=7.8, va="center", color="0.20")
ax.text(g_nom + rss + 0.012, 9.7, "RSS", fontsize=7.8, va="center", color=ep.COLORS["cobalt"])
ax.set_xlim(-0.06, 0.80)
ax.set_ylim(0, 11.4)
ax.set_xlabel("clearance gap $g$ (mm)")
ax.set_ylabel(r"probability density (mm$^{-1}$)")
ax.legend(loc="center right", fontsize=7.8)
ep.panel_label(ax, "(a)", x=0.05, y=0.83)

ax = axes[0, 1]
order = np.argsort(var_share)
ax.barh(np.array(names)[order], 100 * var_share[order], color=ep.COLORS["cobalt"], height=0.6)
ax.tick_params(axis="y", which="minor", left=False, right=False)
ax.set_xlim(0, 60)
ax.set_xlabel("share of gap variance (%)")
ax.set_ylabel("assembly component")
ep.panel_label(ax, "(b)", x=0.88, y=0.14)

ax = axes[1, 0]
ax.plot(h_values, 1e3 * np.array(u_lin), "-", color=ep.COLORS["cobalt"], label="linear propagation")
ax.plot(h_values, 1e3 * np.array(u_mc), "o", color=ep.COLORS["crimson"], label="Monte Carlo")
ax.axhline(1e3 * u_res, color="0.45", ls="--", lw=1.0)
ax.text(21.5, 1e3 * u_res + 0.45, "resolution of the caliper", fontsize=8.0, color="0.30", ha="left")
ax.set_xlim(-1.5, 42.0)
ax.set_ylim(0, 13.2)
ax.set_xlabel("Abbe offset $h$ (mm)")
ax.set_ylabel("jaw-play standard uncertainty (µm)")
ax.legend(loc="upper left", fontsize=8.0)
ep.panel_label(ax, "(c)", x=0.88, y=0.14)

ax = axes[1, 1]
pos = fa > 0
ax.semilogy(1e3 * bands[pos], 1e6 * fa[pos], "o-", color=ep.COLORS["crimson"], label="false accepts (ppm)")
ax.semilogy(1e3 * bands, 1e6 * fr, "s--", color=ep.COLORS["cobalt"], label="false rejects (ppm)")
ax.axvline(1e3 * U, color="0.45", ls=":", lw=1.1)
ax.text(1e3 * U + 0.8, 3.5e4, "$U$", fontsize=9.0, color="0.25", fontweight="bold")
ax.set_xlim(-1.0, 1e3 * 2 * U + 1.5)
ax.set_ylim(1, 3e5)
ax.set_xlabel("guard band $w_{\\mathrm{g}}$ (µm)")
ax.set_ylabel("decision error rate (ppm)")
ax.legend(loc="lower left", fontsize=8.0)
ep.panel_label(ax, "(d)", x=0.88, y=0.94)
plt.show()

# %% [markdown]
# ### How to Read the Figures
#
# * **Panel (a)** compares the 400 000-assembly gap distributions for
#   Gaussian RSS, uniform go/no-go sorted, and mean-shifted manufacturing
#   against the specification window $[0.10, 0.50]\ \mathrm{mm}$ (grey band) and
#   the worst-case and RSS intervals (horizontal bars near the top).
# * **Panel (b)** ranks the six assembly components by their percentage share of
#   $\mathrm{Var}(g)$, confirming that the housing bore accounts for over half
#   the total stack variance.
# * **Panel (c)** plots the standard uncertainty contributed by $\pm 0.5\ \mathrm{mrad}$
#   jaw tilt against the Abbe offset $h$: first-order linear propagation (cobalt
#   line) and Monte Carlo sampling (crimson markers) agree throughout and surpass
#   the digital caliper's resolution floor [$2.9\ \mathrm{\mu m}$, dashed line]
#   for $h > 10\ \mathrm{mm}$.
# * **Panel (d)** shows consumer risk (false accepts, crimson circles) and
#   producer risk (false rejects, cobalt squares) in parts per million as the
#   acceptance limits move inward by guard band $w_{\mathrm{g}}$; at the
#   ISO 14253-1 default $w_{\mathrm{g}} = U = 20\ \mathrm{\mu m}$ (dotted line),
#   false accepts drop fifty-fold from $\sim 850\ \mathrm{ppm}$ to $< 20\ \mathrm{ppm}$.
#
# ## Summary and Self-Check Questions
#
# * Worst-case linear addition governs systematic mean shifts and small-lot
#   safety fits; RSS quadrature governs independent, centred manufacturing
#   processes.
# * Variance budgets $c_i^2 \sigma_i^2 / \sigma_g^2$ pinpoint which single
#   component tolerance merits tighter machining.
# * Homogeneous kinematic chains reveal that off-axis Abbe offsets produce
#   first-order error $-h\theta$, whereas small axis misalignments produce only
#   second-order cosine error $\frac{1}{2} g \varphi^2$.
# * Guard-banding specification limits inward by $U$ controls false-accept risk
#   at an explicit trade-off in false-reject scrap/rework rate.
#
# > **Self-Check Question 1:** Why did replacing normal component distributions
# > $(\sigma_i = t_i / 3)$ with uniform distributions $(\sigma_i = t_i / \sqrt{3})$
# > still yield a nearly bell-shaped Gaussian histogram for the clearance gap $g$
# > in Panel (a)?
# >
# > *Answer:* By the central limit theorem (Section 5.4), the convolution of six
# > independent bounded random variables approaches a normal distribution
# > rapidly; changing from $t_i/3$ to $t_i/\sqrt{3}$ inflates the *variance* by
# > $(3/\sqrt{3})^2 = 3$ [standard deviation by $\sqrt{3} \approx 1.732$] while
# > leaving the sum's shape close to Gaussian.
#
# > **Self-Check Question 2:** Why is a micrometer inherently much less
# > susceptible to jaw/spindle tilt error than a Vernier caliper?
# >
# > *Answer:* A micrometer obeys Abbe's principle $(h = 0)$: its threaded
# > measuring spindle is coaxial with the contact anvils, eliminating the
# > first-order lever arm $-h\sin\theta$ and leaving only negligible second-order
# > cosine misalignment.
#
# ## References
#
# * J. B. Bryan, "The Abbé principle revisited: an updated interpretation",
#   *Precis. Eng.* **1**, 129 (1979).
# * C. M. Creveling, *Tolerance Design: A Handbook for Developing Optimal
#   Specifications* (Addison-Wesley, 1997).
# * P. Fornasini, *The Uncertainty in Physical Measurements* (Springer, 2008),
#   Appendix E.1.
# * ISO 14253-1:2017, *Geometrical product specifications (GPS) — Inspection by
#   measurement of workpieces and measuring equipment — Part 1: Decision rules
#   for verifying conformity or nonconformity with specifications*
#   (International Organization for Standardization, Geneva).
# * JCGM 100:2008, *Evaluation of measurement data — Guide to the expression of
#   uncertainty in measurement* (GUM), Clauses 5.1 and 6.
# * D. C. Montgomery, *Introduction to Statistical Quality Control*, 7th ed.
#   (Wiley, 2012).
# * M. Rouaud, *Probability, Statistics and Estimation: Propagation of
#   Uncertainties in Experimental Measurement* (2017), Chapter V.
# * J. R. Taylor, *An Introduction to Error Analysis*, 2nd ed. (University
#   Science Books, 1997), Sections 3.3–3.6.
# * M. Zhang, Y. Liu, C. Sun, X. Wang and J. Tan, "Measurements error
#   propagation and its sensitivity analysis in the aero-engine multistage rotor
#   assembling process", *Rev. Sci. Instrum.* **90**, 115003 (2019).
#
# ## Exercises
#
# [Worked Solutions →](../../solutions/26_solutions.ipynb)
#
# 1. **Maximum tolerance multiplier for $C_{pk} \ge 1.33$ under $1.5\sigma$ drift.**
#    Suppose every component tolerance is scaled uniformly by $\alpha > 0$
#    $(t_i' = \alpha\,t_i)$ under the `"shifted"` scenario [$\sigma_i' = \alpha t_i / 3$,
#    each mean shifted by $1.5\sigma_i'$ toward closing the gap]. Derive the
#    exact analytical value of $\alpha_{\max}$ that achieves $C_{pk} = 1.33$ and
#    verify it by Monte Carlo simulation.
# 2. **Triangular vs. uniform housing distribution and CLT insensitivity.**
#    Keep the five shaft parts uniformly distributed on $[-t_i, +t_i]$, and
#    compare two distributions for the dominant housing bore $(t_{\mathrm{H}} = 0.10\ \mathrm{mm})$:
#    (a) a symmetric triangular distribution on $[-t_{\mathrm{H}}, +t_{\mathrm{H}}]$
#    $(\sigma_{\mathrm{H}} = t_{\mathrm{H}}/\sqrt{6})$, and (b) a variance-matched
#    triangular distribution with the *same* standard deviation
#    $\sigma_{\mathrm{H}} = t_{\mathrm{H}}/\sqrt{3}$ as the uniform bore.
#    Quantify how much the assembly yield changes in each case and explain the
#    difference via the central limit theorem.
# 3. **Two-rotation $\mathrm{SE}(2)$ kinematic chain [jaw play $\theta$ plus
#    workpiece tilt $\psi$].** Extend the planar homogeneous transformation when
#    the workpiece itself is tilted by a small angle $\psi$ [$\pm 2\ \mathrm{mrad}$
#    uniform] while the caliper jaw tilts by $\theta$ [$\pm 0.5\ \mathrm{mrad}$
#    uniform] at Abbe offset $h = 30\ \mathrm{mm}$ across gap $g = 0.30\ \mathrm{mm}$,
#    so the measured scale reading satisfies
#    $x(\theta, \psi) = g\cos\psi + h\sin\theta$. Propagate $(\theta, \psi)$
#    both linearly via `ep.propagate` and via Monte Carlo, and identify which
#    combination of $\theta$, $\psi$, $g$, and $h$ dominates the error.
# 4. **Metrology upgrade: reducing the Abbe offset from $30\ \mathrm{mm}$ to
#    $5\ \mathrm{mm}$.** Recompute the combined inspection uncertainty
#    $u_{\mathrm{meas}}$ and expanded uncertainty $U = 2 u_{\mathrm{meas}}$ when
#    a depth micrometer / low-offset gauge reduces the Abbe offset to
#    $h = 5\ \mathrm{mm}$ [keeping resolution $0.010\ \mathrm{mm}$ and
#    repeatability $4\ \mathrm{\mu m}$]. Evaluate the false-accept and
#    false-reject rates at guard band $w_{\mathrm{g}} = U_{\mathrm{new}}$ and
#    quantify the reduction in false-reject scrap rate relative to the
#    $h = 30\ \mathrm{mm}$ caliper.
# %% [markdown]
# * * *
#
# **Previous:** [25. Analytical chemistry: a calibration curve and its detection limit](25_calibration_curve_detection_limit.ipynb)
