# %% [markdown]
# # 18. Sensitivity analysis and uncertainty budgets
#
# **Track:** advanced &nbsp;·&nbsp; **Prerequisites:** Chapters 3, 4 and 12
#
# **Reading:** Bevington & Robinson, ch. 3 · JCGM 100:2008 (GUM), clauses 5.1.3–5.1.4 · Saltelli et al., *Global Sensitivity Analysis: The Primer* · Coleman & Steele, *Experimentation, Validation, and Uncertainty Analysis for Engineers*
#
# An uncertainty budget performs two distinct engineering tasks: it quantifies
# the combined standard uncertainty of a measurement or model prediction, and it
# identifies *which inputs drive that uncertainty* so resources can be focused on
# tightening dominant sources rather than polishing negligible ones. The second
# task is **sensitivity analysis**, spanning local derivative budgets around an
# operating point, top-down experimental consistency audits, variance-based
# global Sobol indices for strongly nonlinear models, nested separation of
# physical variability from finite-sample epistemic ignorance, and the treatment
# of structural model-form error.
#
# ## Learning Objectives
#
# By the end of this chapter, you will be able to:
# - **Conceptual:** Distinguish dimensional sensitivity coefficients $c_i$, dimensionless logarithmic elasticities $E_i$, local variance shares, and global first-order $(S_i)$ versus total $(S_{Ti})$ Sobol indices, as well as bottom-up versus top-down budgets and aleatory versus epistemic uncertainty.
# - **Algorithmic:** Implement orifice-meter operating-point budgets, Birge-ratio and one-way ANOVA campaign diagnostics, pick-freeze mean-centred Saltelli/Jansen Sobol estimators, and two-level nested Monte Carlo loops in NumPy and SciPy.
# - **Verification:** Verify analytical orifice elasticities against finite-difference `ep.elasticities`, prove and test affine shift invariance of mean-centred Sobol indices against exact analytical Ishigami benchmarks, and audit top-down detection power over $4000$ synthetic calibration campaigns.
#
# ## Physical Principles: Local Sensitivity, Variance Decomposition and Budgets
#
# ### 18.1 Sensitivity, elasticity and variance importance
#
# For a scalar measurement or engineering model $y = f(x_1, \dots, x_k)$ with
# independent input uncertainties $u_1, \dots, u_k$, three distinct metrics
# characterise input $x_i$ around nominal state $\mathbf{x}$:
#
# - **Dimensional sensitivity coefficient** (GUM clause 5.1.3):
#   $c_i = \partial f / \partial x_i$, measuring output change per unit input
#   change in units of $[y]/[x_i]$.
# - **Normalised logarithmic sensitivity (elasticity)**:
#
#   $$ E_i = \frac{\partial f}{\partial x_i}\,\frac{x_i}{f} = \frac{\partial \ln |f|}{\partial \ln |x_i|} , $$
#
#   giving fractional (percentage) output change per fractional input change
#   (dimensionless, provided $f(\mathbf{x}) \ne 0$; Zhang *et al.*, 2019). For a
#   monomial $f = C\prod_i x_i^{p_i}$, $E_i = p_i$ identically.
# - **Uncertainty contribution (importance)** $|c_i|\,u_i$, whose square divided
#   by $u_c^2(y) = \sum_{j=1}^{k} c_j^2 u_j^2$ gives the local **variance share**
#   $w_i = c_i^2 u_i^2 / u_c^2(y)$ summing to unity.
#
# When input uncertainties span wide nonlinear ranges or variables interact
# multiplicatively, Hoeffding–Sobol functional ANOVA decomposes the global
# output variance $\operatorname{Var}(y)$ across independent inputs into
# main-effect and interaction variances (Sobol' 2001; Saltelli *et al.*, 2008),
# defining the **first-order** and **total-effect** Sobol indices:
#
# $$ S_i = \frac{\operatorname{Var}_{x_i}\!\bigl(\mathrm{E}[\,y \mid x_i\,]\bigr)}{\operatorname{Var}(y)} , \qquad S_{Ti} = \frac{\mathrm{E}_{\mathbf{x}_{\sim i}}\!\bigl[\operatorname{Var}_{x_i}(\,y \mid \mathbf{x}_{\sim i}\,)\bigr]}{\operatorname{Var}(y)} = 1 - \frac{\operatorname{Var}_{\mathbf{x}_{\sim i}}\!\bigl(\mathrm{E}[\,y \mid \mathbf{x}_{\sim i}\,]\bigr)}{\operatorname{Var}(y)} . $$
#
# Here $\sum_{i=1}^{k} S_i \le 1 \le \sum_{i=1}^{k} S_{Ti}$, the gap
# $S_{Ti} - S_i \ge 0$ measures all cooperative interactions involving $x_i$,
# and $S_{Ti} \approx 0$ is the necessary and sufficient condition for fixing
# $x_i$ anywhere within its range without altering $y$.
#
# | Symbol | Meaning | Units |
# |---|---|---|
# | $c_i, E_i$ | Sensitivity coefficient $\partial f / \partial x_i$ and dimensionless elasticity $(x_i / f)\,c_i$ | $[y]/[x_i]$, (-) |
# | $C, \beta$ | Orifice discharge coefficient and diameter ratio $d / D$ | (-), (-) |
# | $\dot{m}, d, D, \rho, \Delta P$ | Mass flow rate, orifice bore, pipe ID, fluid density, differential pressure | kg/s, m, m, kg/m$^3$, Pa |
# | $R_{\mathrm{B}} = s / u$ | Birge ratio comparing top-down empirical scatter $s$ to bottom-up $u$ | (-) |
# | $S_i, S_{Ti}$ | First-order and total-effect variance-based Sobol sensitivity indices | (-), (-) |
# | $t_{\mathrm{i}}, x, D_{\mathrm{cl}}$ | Corrosion initiation time, concrete cover depth, chloride diffusivity | year, mm, mm$^2$/year |
# | $C_s, C_{\mathrm{cr}}$ | Surface and critical threshold chloride concentrations | kg/m$^3$, kg/m$^3$ |

# %%
from scipy import stats
from scipy.special import erfinv

rng = np.random.default_rng(14)

# %% [markdown]
# ## 18.2 Operating-point budget of a sharp-edged orifice flow meter
#
# During gravimetric water calibration of a pipe orifice meter (NIST/SEMATECH
# e-Handbook, Section 2.5.5; Ku 1966), the discharge coefficient $C$ is
# determined from
#
# $$ C = \frac{\dot{m}\sqrt{1 - \beta^4}}{\tfrac{\pi}{4}\,d^2\sqrt{2\rho\,\Delta P}} , \qquad \beta = \frac{d}{D} . $$
#
# Differentiating $\ln C = \ln\dot{m} + \tfrac{1}{2}\ln(1 - \beta^4) - 2\ln d - \tfrac{1}{2}\ln\rho - \tfrac{1}{2}\ln\Delta P - \ln(\tfrac{\pi}{4}\sqrt{2})$
# yields exact closed-form elasticities:
#
# $$ E_{\dot{m}} = +1 , \qquad E_\rho = E_{\Delta P} = -\frac{1}{2} , \qquad E_d = -2 - \frac{2\beta^4}{1 - \beta^4} , \qquad E_D = +\frac{2\beta^4}{1 - \beta^4} . $$
#
# Notice that $E_\rho$ and $E_{\Delta P}$ coincide identically at $-1/2$ across
# all $\beta$, whereas $E_D$ grows steeply as $\beta^4 / (1 - \beta^4)$.

# %%
K_orifice = (np.pi / 4.0) * np.sqrt(2.0)


def discharge_coefficient(m, d, D, rho, dP):
    beta = d / D
    return m * np.sqrt(1.0 - beta**4) / (K_orifice * d**2 * np.sqrt(rho * dP))


def mass_flow(C, d, D, rho, dP):
    """Inverse flow equation used to construct consistent operating points."""
    beta = d / D
    return C / np.sqrt(1.0 - beta**4) * K_orifice * d**2 * np.sqrt(rho * dP)


names = ["m", "d", "D", "rho", "dP"]
labels = {"m": r"$\dot{m}$", "d": "$d$", "D": "$D$", "rho": r"$\rho$", "dP": r"$\Delta P$"}
C_nom, D_pipe, rho_w, dP_nom = 0.606, 0.100, 998.2, 25.0e3  # (-), m, kg/m^3, Pa
rel_u = {"m": 0.0025, "d": 0.0002, "D": 0.0020, "rho": 0.0005, "dP": 0.0030}


def operating_point(beta):
    d_val = beta * D_pipe
    x_pt = np.array([mass_flow(C_nom, d_val, D_pipe, rho_w, dP_nom), d_val, D_pipe, rho_w, dP_nom])
    u_pt = x_pt * np.array([rel_u[k] for k in names])
    return x_pt, u_pt


x05, u05 = operating_point(0.5)
rows, C05, uC05 = ep.budget(discharge_coefficient, x05, u05, names=names)
elast05 = ep.elasticities(discharge_coefficient, x05)
elast05_dict = {k: round(float(v), 3) for k, v in zip(names, elast05)}

print(f"beta = 0.50:  m = {x05[0]:.3f} kg/s,  C = {ep.format_result(C05, uC05)}")
print(ep.format_budget(rows, C05, uC05))
print("\nelasticities:", elast05_dict)

exact_e05 = np.array([1.0, -2.0 - 2.0 * 0.5**4 / (1.0 - 0.5**4), 2.0 * 0.5**4 / (1.0 - 0.5**4), -0.5, -0.5])
assert np.allclose(elast05, exact_e05, rtol=1e-7)

betas = np.linspace(0.2, 0.8, 61)
E = np.array([ep.elasticities(discharge_coefficient, operating_point(b)[0]) for b in betas])
shares = {}
for b_val in (0.5, 0.75):
    x_b, u_b = operating_point(b_val)
    r_b, Cb, uCb = ep.budget(discharge_coefficient, x_b, u_b, names=names)
    shares[b_val] = np.array([row["variance_fraction"] for row in r_b])
    print(
        f"beta = {b_val:.2f}: relative u(C) = {uCb / Cb:.3%};  shares: "
        + ", ".join(f"{k} {s:.0%}" for k, s in zip(names, shares[b_val]))
    )

assert shares[0.5][2] < 0.02 and shares[0.75][2] > 0.25, "Pipe diameter D share must jump strongly from beta=0.5 to 0.75"

# %% [markdown]
# At $\beta = 0.50$, pipe diameter $D$ contributes less than $1\,\%$ of the
# output variance despite carrying a $0.20\,\%$ dimensional uncertainty, because
# $E_D = 0.133$. Shifting the operating point to $\beta = 0.75$ raises $E_D$ to
# $0.926$, promoting $D$ to $28\,\%$ of the total variance without any change in
# metrology. Uncertainty budgets belong to a specific operating point and must
# be re-evaluated whenever operating ratios move.
#
# ## 18.3 Bottom-up versus top-down budgets and the Birge ratio
#
# Propagating component uncertainties through $f(\mathbf{x})$ produces a
# **bottom-up** budget. Repeating the complete end-to-end measurement across
# days, operators, or reassemblies measures **top-down** empirical scatter $s$.
# Comparing the two via the **Birge ratio** $R_{\mathrm{B}} = s / u_{\mathrm{pred}}$
# (Birge 1932), where $(N - 1) R_{\mathrm{B}}^2 \sim \chi^2_{N - 1}$ when the
# run-to-run budget $u_{\mathrm{pred}}$ is complete, tests whether an unmodelled
# physical disturbance is acting outside the assumed input list.
#
# Consider a 5-day calibration campaign (4 runs per day) at $\beta = 0.50$,
# partitioning component uncertainties into within-campaign random jitter
# (with $\dot{m}$: $0.15\,\%$, $\Delta P$: $0.20\,\%$, $\rho$: $0.02\,\%$, predicting
# $u_{\mathrm{run}} = 0.180\,\%$ scatter) and fixed campaign systematics, while the
# simulation injects an unmodelled $0.25\,\%$ **day-to-day reassembly shift**
# (gasket seating and swirl profile disturbance).

# %%
beta_cal = 0.5
d_true = beta_cal * D_pipe
rand = {"m": 0.0015, "dP": 0.0020, "rho": 0.0002}
syst = {"m": 0.0020, "dP": 0.0020, "rho": 0.0005, "d": 0.0002, "D": 0.0020}
E05_map = dict(zip(names, ep.elasticities(discharge_coefficient, operating_point(beta_cal)[0])))
u_run_pred = float(np.sqrt(sum((E05_map[k] * rand[k]) ** 2 for k in rand)))
u_sys_pred = float(np.sqrt(sum((E05_map[k] * syst[k]) ** 2 for k in syst)))
print(f"bottom-up prediction: run-to-run {u_run_pred:.3%}, fixed systematic {u_sys_pred:.3%}")


def campaign(gen, day_sd=0.0025, n_days=5, n_runs=4):
    """Simulate measured C across (n_days, n_runs) with day-level installation disturbance."""
    s_fix = {k: gen.normal(0.0, v) for k, v in syst.items()}
    C_day = C_nom * (1.0 + gen.normal(0.0, day_sd, n_days))
    out = np.empty((n_days, n_runs))
    for i in range(n_days):
        dP_true = dP_nom * gen.uniform(0.9, 1.1, n_runs)
        m_true = mass_flow(C_day[i], d_true, D_pipe, rho_w, dP_true)
        m_meas = m_true * (1.0 + s_fix["m"] + gen.normal(0.0, rand["m"], n_runs))
        dP_meas = dP_true * (1.0 + s_fix["dP"] + gen.normal(0.0, rand["dP"], n_runs))
        rho_meas = rho_w * (1.0 + s_fix["rho"] + gen.normal(0.0, rand["rho"], n_runs))
        out[i] = discharge_coefficient(
            m_meas, d_true * (1.0 + s_fix["d"]), D_pipe * (1.0 + s_fix["D"]), rho_meas, dP_meas
        )
    return out


C_runs = campaign(rng)
rel = C_runs / C_runs.mean() - 1.0
s_all = float(rel.std(ddof=1))
s_within = float(np.sqrt(np.mean(rel.var(axis=1, ddof=1))))
s_daymeans = float(rel.mean(axis=1).std(ddof=1))
n_runs = C_runs.shape[1]

chi2_all = (rel.size - 1) * s_all**2 / u_run_pred**2
chi2_days = (C_runs.shape[0] - 1) * s_daymeans**2 / (u_run_pred**2 / n_runs)
s_day_est = float(np.sqrt(max(s_daymeans**2 - s_within**2 / n_runs, 0.0)))

print(f"top-down: scatter of all 20 runs       {s_all:.3%}   (bottom-up predicts {u_run_pred:.3%})")
print(f"          pooled scatter within days   {s_within:.3%}")
print(f"          scatter of the 5 day means   {s_daymeans:.3%}   (predicted {u_run_pred / np.sqrt(n_runs):.3%})")
print(f"Birge ratio s/u = {s_all / u_run_pred:.2f};  chi2 = {chi2_all:.1f} (19 dof), p = {stats.chi2.sf(chi2_all, 19):.4f}")
print(f"day means vs budget: chi2 = {chi2_days:.1f} (4 dof), p = {stats.chi2.sf(chi2_days, 4):.4f}")
print(f"ANOVA estimated day-to-day component: {s_day_est:.3%}   (true injected: 0.250 %)")


def audit_campaigns(day_sd, n_camp=4000):
    birge_r, p_d = np.empty(n_camp), np.empty(n_camp)
    for i in range(n_camp):
        r = campaign(rng, day_sd=day_sd)
        r = r / r.mean() - 1.0
        birge_r[i] = r.std(ddof=1) / u_run_pred
        c2 = (r.shape[0] - 1) * r.mean(axis=1).var(ddof=1) / (u_run_pred**2 / r.shape[1])
        p_d[i] = stats.chi2.sf(c2, r.shape[0] - 1)
    return birge_r, p_d


birge_ok, pdays_ok = audit_campaigns(0.0)
birge_missing, pdays_missing = audit_campaigns(0.0025)
crit_birge = float(np.sqrt(stats.chi2.ppf(0.95, 19) / 19.0))
print(f"\n95 % critical Birge ratio for 19 dof: {crit_birge:.2f}")
print("                     all 20 runs (Birge)   grouped day means")
print(f"budget complete : flagged in {np.mean(birge_ok > crit_birge):6.1%}            {np.mean(pdays_ok < 0.05):6.1%}")
print(f"term missing    : flagged in {np.mean(birge_missing > crit_birge):6.1%}            {np.mean(pdays_missing < 0.05):6.1%}")

assert abs(float(np.mean(birge_ok > crit_birge)) - 0.05) < 0.015
assert float(np.mean(pdays_missing < 0.05)) > float(np.mean(birge_missing > crit_birge)) > 0.65

# %%
pal_e = [
    ep.COLORS["indigo"],
    ep.COLORS["cobalt"],
    ep.COLORS["coral"],
    ep.COLORS["cerulean"],
    ep.COLORS["carmine"],
]
pal_days = ep.palette(5)

fig, axes = ep.figure(2, 2, height=7.2)

ax = axes[0, 0]
# Plot rho as a thicker solid cerulean curve and Delta P as a contrasting dashed carmine curve
# so both overlapping constant elasticities at -0.5 remain unmistakably distinct.
style_map = {
    "m": ("-", 1.7),
    "d": ("-", 1.7),
    "D": ("-", 1.7),
    "rho": ("-", 2.6),
    "dP": ("--", 1.9),
}
for j, k in enumerate(names):
    ls_k, lw_k = style_map[k]
    ax.plot(betas, E[:, j], ls=ls_k, lw=lw_k, color=pal_e[j], label=labels[k])
ax.axhline(0.0, color="#555555", lw=0.7)
ax.set_xlabel(r"diameter ratio $\beta = d / D$ (-)")
ax.set_ylabel(r"elasticity $E_i$ of $C$ (-)")
ax.set_ylim(-4.3, 2.3)
ax.legend(loc="lower left", ncol=3)
ep.panel_label(ax, "(a)", x=0.05, y=0.94)

ax = axes[0, 1]
xpos = np.arange(len(names))
ax.bar(xpos - 0.18, 100.0 * shares[0.5], width=0.36, color=ep.COLORS["cobalt"], label=r"$\beta = 0.50$")
ax.bar(xpos + 0.18, 100.0 * shares[0.75], width=0.36, color=ep.COLORS["crimson"], label=r"$\beta = 0.75$")
ax.set_xticks(xpos)
ax.set_xticklabels([labels[k] for k in names])
ax.tick_params(axis="x", which="minor", bottom=False, top=False)
ax.set_ylabel("variance share of $C$ (%)")
ax.set_ylim(0.0, 86.0)
ax.legend(loc="upper right")
ep.panel_label(ax, "(b)", x=0.45, y=0.94)

ax = axes[1, 0]
run_index = np.arange(C_runs.size) + 1
for i in range(C_runs.shape[0]):
    idx = run_index[i * n_runs : (i + 1) * n_runs]
    ax.plot(idx, 100.0 * rel[i], "o", color=pal_days[i], ms=4.5)
    ax.hlines(100.0 * rel[i].mean(), idx[0] - 0.35, idx[-1] + 0.35, color=pal_days[i], lw=1.7)
ax.axhspan(-100.0 * u_run_pred, 100.0 * u_run_pred, color="#e4e8ec", zorder=0, label=r"bottom-up $\pm u_{\mathrm{run}}$")
ax.set_xlabel("calibration run index (grouped by day) (-)")
ax.set_ylabel("deviation from campaign mean (%)")
ax.set_ylim(-0.78, 0.78)
ax.legend(loc="lower right")
ep.panel_label(ax, "(c)", x=0.05, y=0.94)

ax = axes[1, 1]
bins_b = np.linspace(0.3, 3.2, 55)
ax.hist(birge_ok, bins=bins_b, density=True, color=ep.COLORS["cobalt"], alpha=0.55, label="budget complete")
ax.hist(birge_missing, bins=bins_b, density=True, color=ep.COLORS["crimson"], alpha=0.55, label="day effect missing")
ax.axvline(crit_birge, color="#222222", ls="--", lw=1.1, label="95 % critical limit")
ax.set_xlabel(r"Birge ratio $R_{\mathrm{B}} = s / u_{\mathrm{run}}$ (-)")
ax.set_ylabel("probability density (-)")
ax.legend(loc="upper right")
ep.panel_label(ax, "(d)", x=0.05, y=0.94)
plt.show()

# %% [markdown]
# ## Inside the Algorithm: Pick-Freeze Matrices and Mean-Centred Sobol Estimators
#
# ### 18.4 Global variance-based sensitivity without black boxes
#
# Evaluating $S_i$ and $S_{Ti}$ by brute-force nested conditioning would cost
# $O(N^2)$ model calls per input. The **pick-freeze** Monte Carlo design
# reduces the cost to $N(k + 2)$ vectorized evaluations across $k$ independent
# inputs:
#
# 1. Draw two independent $N \times k$ input sample matrices $\mathbf{A}$ and $\mathbf{B}$ from the joint distribution of $(x_1, \dots, x_k)$.
# 2. Construct $k$ hybrid matrices $\mathbf{A}_{\mathbf{B}}^{(i)}$ $(i = 1, \dots, k)$ in which all columns come from $\mathbf{A}$ *except* column $i$, which is copied from column $i$ of $\mathbf{B}$.
# 3. Evaluate $f(\mathbf{A})$, $f(\mathbf{B})$, and $f(\mathbf{A}_{\mathbf{B}}^{(i)})$ (each a vector of length $N$ samples), compute the pooled mean $\hat{\mu}$ and pooled sample variance $\widehat{\operatorname{Var}}(y)$ over $[f(\mathbf{A}), f(\mathbf{B})]$, and apply the **mean-centred Saltelli (2010)** first-order estimator and **Jansen (1999)** total-order estimator:
#
# $$ \hat{S}_i = \frac{\frac{1}{N}\sum_{m=1}^{N}\bigl(f(\mathbf{B})_m - \hat{\mu}\bigr)\bigl(f(\mathbf{A}_{\mathbf{B}}^{(i)})_m - f(\mathbf{A})_m\bigr)}{\widehat{\operatorname{Var}}(y)} , \qquad \hat{S}_{Ti} = \frac{\frac{1}{2N}\sum_{m=1}^{N}\bigl(f(\mathbf{A})_m - f(\mathbf{A}_{\mathbf{B}}^{(i)})_m\bigr)^2}{\widehat{\operatorname{Var}}(y)} . $$
#
# > **Numerical Watch-Outs:**
# > - **Why mean-centring `f(B) - mu` is essential:** In exact expectation, $\mathrm{E}[c_0\,(f(\mathbf{A}_{\mathbf{B}}^{(i)}) - f(\mathbf{A}))] = 0$ for any additive constant shift $f \mapsto f + c_0$. In finite samples of size $N$, however, the uncentred estimator $N^{-1}\sum_m f(\mathbf{B})_m\,(f(\mathbf{A}_{\mathbf{B}}^{(i)})_m - f(\mathbf{A})_m)$ multiplies finite-sample cancellation fluctuations by $c_0$, blowing up its Monte Carlo standard error as $O(|c_0|/\sqrt{N})$. Subtracting $\hat{\mu}$ from $f(\mathbf{B})$ restores exact machine-precision affine invariance $f \mapsto c_0 + c_1 f$ $(c_1 \ne 0)$.
# > - **Jansen vs difference estimators for $S_{Ti}$:** Because $(f(\mathbf{A})_m - f(\mathbf{A}_{\mathbf{B}}^{(i)})_m)^2 \ge 0$ term by term, Jansen's $\hat{S}_{Ti}$ is strictly non-negative and achieves optimal variance for small total indices when screening negligible inputs.
# > - **Small negative $\hat{S}_i$ when $S_i = 0$:** Unlike $\hat{S}_{Ti}$, $\hat{S}_i$ is an unbiased cross-product estimator and can fluctuate slightly below zero (within $\pm 2\,\mathrm{SE}$ uncertainty) for pure-interaction variables such as $x_3$ in the Ishigami benchmark.

# %%
def sobol_pick_freeze_demo(fn, sample_fn, n_base, gen, centre_b=True):
    """Transparent pick-freeze Sobol estimator illustrating mean-centring invariance."""
    A = sample_fn(n_base, gen)
    B = sample_fn(n_base, gen)
    k_dim = A.shape[1]
    fA = fn(*A.T)
    fB = fn(*B.T)
    fAB = np.empty((k_dim, n_base))
    for i in range(k_dim):
        AB_i = A.copy()
        AB_i[:, i] = B[:, i]
        fAB[i] = fn(*AB_i.T)
    pooled = np.concatenate([fA, fB])
    var_y = float(np.var(pooled, ddof=1))
    b_factor = (fB - float(np.mean(pooled))) if centre_b else fB
    S_hat = np.mean(b_factor * (fAB - fA), axis=1) / var_y
    ST_hat = 0.5 * np.mean((fA - fAB) ** 2, axis=1) / var_y
    return S_hat, ST_hat


sample_ishigami = lambda n, gen: gen.uniform(-np.pi, np.pi, (n, 3))
shifted_ishigami = lambda x1, x2, x3: ep.ishigami(x1, x2, x3) + 1.0e4

S_cent_0, ST_cent_0 = sobol_pick_freeze_demo(ep.ishigami, sample_ishigami, 2**13, np.random.default_rng(99), True)
S_cent_shift, ST_cent_shift = sobol_pick_freeze_demo(
    shifted_ishigami, sample_ishigami, 2**13, np.random.default_rng(99), True
)
S_uncent_shift, _ = sobol_pick_freeze_demo(
    shifted_ishigami, sample_ishigami, 2**13, np.random.default_rng(99), False
)

print("Ishigami + 1e4 shift test (N = 8192):")
print("  mean-centred S_i (unshifted) :", np.round(S_cent_0, 4))
print("  mean-centred S_i (+1e4 shift):", np.round(S_cent_shift, 4))
print("  uncentred S_i    (+1e4 shift):", np.round(S_uncent_shift, 2))

assert np.allclose(S_cent_0, S_cent_shift, atol=1e-11), "Mean-centred Saltelli estimator must be shift-invariant"
assert np.max(np.abs(S_uncent_shift - S_cent_0)) > 1.0, "Uncentred estimator suffers severe additive-shift blow-up"

# Validate ep.sobol_indices against exact analytical Ishigami indices
res_ish = ep.sobol_indices(ep.ishigami, sample_ishigami, n=2**15, rng=rng)
S_ex, ST_ex = ep.ishigami_exact()
print("\n        S (estimate)      S (exact)   ST (estimate)     ST (exact)")
for i in range(3):
    print(
        f"x{i + 1}   {res_ish['S'][i]:6.3f} +/- {res_ish['S_se'][i]:.3f}    {S_ex[i]:6.3f}    "
        f"{res_ish['ST'][i]:6.3f} +/- {res_ish['ST_se'][i]:.3f}    {ST_ex[i]:6.3f}"
    )
print(f"model evaluations: {res_ish['n_evals']}")

assert np.all(np.abs(res_ish["S"] - S_ex) < 3.5 * res_ish["S_se"] + 0.01)
assert np.all(np.abs(res_ish["ST"] - ST_ex) < 3.5 * res_ish["ST_se"] + 0.01)

# %% [markdown]
# Notice how $x_3$ has $\partial f / \partial x_3 = 0$ everywhere along $x_1 = 0$
# and $S_3 = 0$ individually, yet $S_{T3} = 0.244$: nearly a quarter of the
# output variance arises from its fourth-power interaction with $\sin x_1$.
#
# ## 18.5 Strongly skewed engineering inputs: chloride corrosion initiation in concrete
#
# Under Fickian diffusion of marine or de-icing chlorides through concrete cover
# of thickness $x$ and diffusivity $D_{\mathrm{cl}}$, reinforcement depassivation
# begins when $C(x, t) = C_s[1 - \operatorname{erf}(x / (2\sqrt{D_{\mathrm{cl}} t}))]$
# reaches critical threshold $C_{\mathrm{cr}}$, giving initiation time
#
# $$ t_{\mathrm{i}} = \frac{x^2}{4 D_{\mathrm{cl}}}\left[\operatorname{erf}^{-1}\!\left(1 - \frac{C_{\mathrm{cr}}}{C_s}\right)\right]^{-2} , $$
#
# capped at $1000\text{ years}$ when $C_{\mathrm{cr}} \ge C_s$ (Mahadevan &
# Sarkar 2009). Here $x \sim \mathcal{N}(50, 8^2)\text{ mm}$ (floored at $5\text{ mm}$ minimum),
# $D_{\mathrm{cl}}$ is lognormal with mean $30\text{ mm}^2/\text{year}$ and
# $\mathrm{CV} = 50\,\%$, and $C_s, C_{\mathrm{cr}}$ are lognormal with means
# $3.5$ and $0.9\text{ kg/m}^3$ (each having $\mathrm{CV} = 25\,\%$ spread).

# %%
def lognormal_params(mean_val, cv):
    s_ln = float(np.sqrt(np.log(1.0 + cv**2)))
    return float(np.log(mean_val) - 0.5 * s_ln**2), s_ln


par = {
    "x": (50.0, 8.0),
    "D": lognormal_params(30.0, 0.50),
    "Cs": lognormal_params(3.5, 0.25),
    "Ccr": lognormal_params(0.9, 0.25),
}


def t_init(x_cov, D_cl, Cs, Ccr):
    ratio = np.minimum(Ccr / Cs, 1.0 - 1e-12)
    t_val = x_cov**2 / (4.0 * D_cl * erfinv(1.0 - ratio) ** 2)
    return np.minimum(t_val, 1000.0)


def sample_corrosion(n_pts, gen, mu_lnD=par["D"][0], s_lnD=par["D"][1]):
    return np.column_stack(
        [
            np.maximum(gen.normal(*par["x"], n_pts), 5.0),
            gen.lognormal(mu_lnD, s_lnD, n_pts),
            gen.lognormal(*par["Cs"], n_pts),
            gen.lognormal(*par["Ccr"], n_pts),
        ]
    )


X_corr = sample_corrosion(400_000, rng)
t_sim = t_init(*X_corr.T)
q05, q50, q95 = np.quantile(t_sim, [0.05, 0.5, 0.95])
t_nom = float(t_init(50.0, 30.0, 3.5, 0.9))
print(f"t_i at mean inputs: {t_nom:.1f} years")
print(f"distribution of t_i: median {q50:.1f} years, 90 % interval [{q05:.1f}, {q95:.0f}] years")
print(f"P(t_i < 50 years) = {np.mean(t_sim < 50.0):.3f}")

ln_t = lambda x_cov, D_cl, Cs, Ccr: np.log(t_init(x_cov, D_cl, Cs, Ccr))
means_c = np.array([50.0, 30.0, 3.5, 0.9])
sds_c = np.array([8.0, 15.0, 0.875, 0.225])
rows_t, lt0, u_lt = ep.budget(ln_t, means_c, sds_c, names=["x", "D", "Cs", "Ccr"])
local_share = np.array([r["variance_fraction"] for r in rows_t])
print(f"\nlinear law for ln t_i: {lt0:.3f} +/- {u_lt:.3f};  Monte Carlo: {np.log(t_sim).mean():.3f} +/- {np.log(t_sim).std():.3f}")

res_t = ep.sobol_indices(ln_t, sample_corrosion, n=2**15, rng=rng)
print("\ninput   local share   S (first order)     ST (total)")
for i, k in enumerate(["x", "D", "Cs", "Ccr"]):
    print(
        f"{k:5s}     {local_share[i]:5.2f}       {res_t['S'][i]:5.2f} +/- {res_t['S_se'][i]:.2f}    "
        f"{res_t['ST'][i]:6.3f} +/- {res_t['ST_se'][i]:.3f}"
    )
print(f"sum of first-order indices: {res_t['S'].sum():.2f} +/- {np.sqrt(np.sum(res_t['S_se'] ** 2)):.2f}")

assert abs(float(res_t["S"].sum()) - 1.0) < 0.05, "Log-transformed initiation time should be nearly additive"
assert local_share[1] > res_t["S"][1] + 0.05, "Local derivative budget overstates lognormal D share relative to Sobol"

# %% [markdown]
# ## 18.6 Separating aleatory variability from epistemic ignorance via nested Monte Carlo
#
# Spatial and structural heterogeneity of $(x, D_{\mathrm{cl}}, C_s, C_{\mathrm{cr}})$
# is **aleatory** variability—gathering more drill cores maps it more accurately
# without shrinking it. When the lognormal parameters $(\mu_{\ln D}, \sigma_{\ln D})$
# of $D_{\mathrm{cl}}$ must themselves be estimated from only $n_c = 8$ concrete
# cores, those distribution parameters carry **epistemic** uncertainty that *does*
# shrink with sample size. A two-loop **nested Monte Carlo** simulation
# propagates epistemic posterior draws $\sigma^2 = (n_c - 1)s_z^2 / \chi^2_{n_c - 1}$,
# $\mu \sim \mathcal{N}(\bar{z}, \sigma^2 / n_c)$ in the outer loop and aleatory
# corrosion lifetimes in the inner loop, yielding a confidence band on the entire
# failure-probability curve $P(t_{\mathrm{i}} < t)$.

# %%
cores = rng.lognormal(*par["D"], 8)
z_cores = np.log(cores)
zbar, s_z, n_c = float(z_cores.mean()), float(z_cores.std(ddof=1)), z_cores.size
print("8 measured core diffusivities (mm^2/year):", np.round(np.sort(cores), 1))
print(f"ln D sample mean {zbar:.3f}, sd {s_z:.3f}   (true {par['D'][0]:.3f}, {par['D'][1]:.3f})")

t_grid = np.logspace(0.0, 3.0, 200)
n_outer, n_inner = 400, 20_000
Pf = np.empty(n_outer)
cdfs = np.empty((n_outer, t_grid.size))
for j in range(n_outer):
    sigma_draw = float(np.sqrt((n_c - 1) * s_z**2 / rng.chisquare(n_c - 1)))
    mu_draw = float(rng.normal(zbar, sigma_draw / np.sqrt(n_c)))
    tt = np.sort(t_init(*sample_corrosion(n_inner, rng, mu_draw, sigma_draw).T))
    Pf[j] = float(np.mean(tt < 50.0))
    cdfs[j] = np.searchsorted(tt, t_grid) / n_inner

t_plug = np.sort(t_init(*sample_corrosion(200_000, rng, zbar, s_z).T))
cdf_plug = np.searchsorted(t_plug, t_grid) / t_plug.size
cdf_true = np.searchsorted(np.sort(t_sim), t_grid) / t_sim.size
pf_true = float(np.mean(t_sim < 50.0))
pf_lo, pf_hi = np.quantile(Pf, [0.05, 0.95])
print(f"\nP(t_i < 50 y) under true D distribution : {pf_true:.3f}")
print(f"plug-in point estimate (8 cores)        : {np.mean(t_plug < 50.0):.3f}")
print(f"nested Monte Carlo: median {np.median(Pf):.3f}, 90 % epistemic interval [{pf_lo:.3f}, {pf_hi:.3f}]")

assert pf_lo <= pf_true <= pf_hi

# %%
fig, axes = ep.figure(2, 2, height=7.2)

ax = axes[0, 0]
ax.hist(
    t_sim,
    bins=np.logspace(0.0, 3.0, 61),
    weights=np.full(t_sim.size, 1.0 / t_sim.size),
    color=ep.COLORS["cobalt"],
    alpha=0.60,
)
ax.axvline(t_nom, color=ep.COLORS["crimson"], ls="--", lw=1.3, label="at mean inputs")
ax.axvline(q50, color="#222222", lw=1.3, label="median")
ax.axvline(50.0, color="#666666", ls=":", lw=1.3, label="50-year life")
ax.set_xscale("log")
ax.set_xlabel(r"initiation time $t_{\mathrm{i}}$ (years)")
ax.set_ylabel("fraction of cases per bin (-)")
ax.legend(loc="upper left")
ep.panel_label(ax, "(a)", x=0.88, y=0.94)

ax = axes[0, 1]
lab_c = ["$x$", "$D_{\\mathrm{cl}}$", "$C_s$", r"$C_{\mathrm{cr}}$"]
xp = np.arange(4)
ax.bar(xp - 0.27, local_share, width=0.27, color="#888888", label="local budget share")
ax.bar(xp, res_t["S"], width=0.27, yerr=res_t["S_se"], color=ep.COLORS["cobalt"], label="first-order $S_i$")
ax.bar(xp + 0.27, res_t["ST"], width=0.27, yerr=res_t["ST_se"], color=ep.COLORS["crimson"], label="total $S_{Ti}$")
ax.set_xticks(xp)
ax.set_xticklabels(lab_c)
ax.tick_params(axis="x", which="minor", bottom=False, top=False)
ax.set_ylabel(r"variance fraction of $\ln t_{\mathrm{i}}$ (-)")
ax.set_ylim(0.0, 0.80)
ax.legend(loc="upper right")
ep.panel_label(ax, "(b)", x=0.05, y=0.94)

ax = axes[1, 0]
lo_band, hi_band = np.quantile(cdfs, [0.05, 0.95], axis=0)
ax.fill_between(t_grid, lo_band, hi_band, color=ep.COLORS["sky"], alpha=0.55, label="nested MC, 90 % band")
ax.plot(t_grid, np.median(cdfs, axis=0), color=ep.COLORS["cobalt"], lw=1.5, label="nested MC, median")
ax.plot(t_grid, cdf_plug, "--", color=ep.COLORS["crimson"], lw=1.4, label="plug-in (8 cores)")
ax.plot(t_grid, cdf_true, ":", color="#222222", lw=1.5, label="true $D_{\\mathrm{cl}}$ distribution")
ax.axvline(50.0, color="#666666", ls=":", lw=1.0)
ax.set_xscale("log")
ax.set_xlabel("service time $t$ (years)")
ax.set_ylabel(r"cumulative failure probability $P(t_{\mathrm{i}} < t)$ (-)")
ax.legend(loc="upper left")
ep.panel_label(ax, "(c)", x=0.88, y=0.14)

ax = axes[1, 1]
ax.hist(Pf, bins=np.linspace(0.0, 1.0, 41), density=True, color=ep.COLORS["cobalt"], alpha=0.60, label="nested MC")
ax.axvline(np.mean(t_plug < 50.0), color=ep.COLORS["crimson"], ls="--", lw=1.4, label="plug-in")
ax.axvline(pf_true, color="#222222", ls=":", lw=1.5, label="true probability")
ax.set_xlabel(r"50-year initiation probability $P(t_{\mathrm{i}} < 50\ \mathrm{years})$ (-)")
ax.set_ylabel("epistemic probability density (-)")
ax.legend(loc="upper left")
ep.panel_label(ax, "(d)", x=0.88, y=0.94)
plt.show()

# %% [markdown]
# ### How to Read the Figures
#
# - **Figure 1, Panel (a) — Orifice elasticities vs diameter ratio $\beta$:** Analytical/Jacobian elasticities $E_i$ across $\beta \in [0.2, 0.8]$. Notice that $E_\rho$ (thick solid cerulean) and $E_{\Delta P}$ (dashed carmine) lie identically at $-0.5$, $E_{\dot{m}} = +1$, while $E_D$ and $|E_d|$ steepen rapidly at high $\beta$.
# - **Figure 1, Panel (b) — Operating-point variance redistribution:** Percentage shares of $u_c^2(C)$ at $\beta = 0.50$ versus $\beta = 0.75$, showing pipe bore $D$ jumping from $<1\,\%$ to $28\,\%$.
# - **Figure 1, Panel (c) — Hierarchical calibration campaign:** Twenty calibration runs across 5 days (coloured markers and horizontal day means) overlaid on the bottom-up run-to-run $\pm u_{\mathrm{run}}$ grey band; between-day offsets visibly exceed within-day scatter.
# - **Figure 1, Panel (d) — Birge-ratio audit over $4000$ campaigns:** Sampling distributions of $R_{\mathrm{B}} = s / u_{\mathrm{run}}$ with and without the unmodelled $0.25\,\%$ day disturbance relative to the $95\,\%$ $\chi^2_{19}$ threshold.
# - **Figure 2, Panels (a–d) — Global sensitivity and nested aleatory/epistemic propagation:** **(a)** Skewed distribution of $t_{\mathrm{i}}$ across two decades; **(b)** local linear shares versus Sobol $S_i$ and $S_{Ti}$ on $\ln t_{\mathrm{i}}$; **(c)** $90\,\%$ epistemic band on the CDF $P(t_{\mathrm{i}} < t)$ from $8$ drill cores enclosing the true curve; **(d)** epistemic posterior density of the 50-year failure probability.
#
# ## 18.7 Structural model-form error
#
# Every uncertainty budget above propagates *input* distributions through a model
# equation treated as exact. Mahadevan and Sarkar (2009) decompose the total
# discrepancy between prediction and validation measurement into
#
# $$ \varepsilon_{\mathrm{obs}} = \varepsilon_{\mathrm{num}} + \varepsilon_{\mathrm{model}} - \varepsilon_{\mathrm{exp}} , $$
#
# separating numerical error (estimated by grid/step convergence studies,
# Section 19.5), experimental uncertainty (estimated by measurement budgets), and
# **model-form error** $\varepsilon_{\mathrm{model}}$. Model-form error—such as
# neglected wall drag in Stokes viscometry (Chapter 21) or aging diffusivity and
# microcracking in concrete—is invisible to input propagation, does not average
# down with sample size, and can only be bounded by comparing predictions
# against independent validation experiments or competing physical closures.
#
# ## Summary and Self-Check Questions
#
# - Local elasticity $E_i = (\partial \ln |f| / \partial \ln |x_i|)$ ranks dimensionless structural sensitivity at an operating point, whereas variance importance $(c_i u_i)^2 / u_c^2$ combines sensitivity with current metrological precision.
# - Reconciling bottom-up propagation against top-down multi-day scatter via the Birge ratio (Birge 1932) and grouped ANOVA exposes unmodelled installation and environmental disturbances.
# - Variance-based Sobol indices $(S_i, S_{Ti})$ capture nonlinear curvature and cooperative variable interactions across wide input distributions; mean-centring $f(\mathbf{B}) - \hat{\mu}$ guarantees exact affine invariance in pick-freeze Monte Carlo.
# - Nested two-loop Monte Carlo keeps irreducible physical variability (aleatory) separate from finite-sample parameter ignorance (epistemic), while independent validation is required to bound structural model-form error.
#
# > **Self-Check Question 1:** Why do $\rho$ and $\Delta P$ share the exact same elasticity $E_\rho = E_{\Delta P} = -0.5$ in the orifice equation across every diameter ratio $\beta$, yet contribute very different variance shares to $u_c^2(C)$?
# > *Answer:* Both variables appear solely inside $(\rho\,\Delta P)^{-1/2}$, fixing both exponents at $-1/2$ independently of $\beta = d / D$. Their variance shares $w_i \propto (E_i\,u_i / x_i)^2$ differ by a factor of $(0.30\,\% / 0.05\,\%)^2 = 36$ because differential pressure carries six times larger relative measurement uncertainty than water density.
#
# > **Self-Check Question 2:** Why did grouping the $20$ orifice runs by day detect the missing $0.25\,\%$ installation disturbance much more reliably than computing the overall Birge ratio across all $20$ runs?
# > *Answer:* Pooling all $19$ degrees of freedom dilutes the $4$ between-day degrees of freedom with $15$ within-day degrees of freedom that contain no installation disturbance. Testing the variance of the $5$ day means against $u_{\mathrm{run}}^2 / 4$ concentrates statistical power onto the exact hierarchical level where reassembly acts.
#
# > **Self-Check Question 3:** Why must `f(B)` be mean-centred (`f(B) - mu`) in the Saltelli pick-freeze estimator for $S_i$, whereas Jansen's estimator for $S_{Ti}$ needs no mean subtraction?
# > *Answer:* Jansen's estimator averages squared differences $(f(\mathbf{A}) - f(\mathbf{A}_{\mathbf{B}}^{(i)}))^2$, in which any additive shift $f \mapsto f + c_0$ cancels algebraically sample-by-sample. Saltelli's estimator multiplies $f(\mathbf{B})$ by $(f(\mathbf{A}_{\mathbf{B}}^{(i)}) - f(\mathbf{A}))$; without subtracting $\hat{\mu}$ from $f(\mathbf{B})$, $c_0$ multiplies zero-mean finite-sample noise and inflates the estimator's variance as $O(c_0^2 / N)$.
#
# ## References
#
# * P. R. Bevington and D. K. Robinson, *Data Reduction and Error Analysis for the Physical Sciences*, 3rd ed. (McGraw-Hill, 2003), ch. 3.
# * R. T. Birge, "Probable values of the general physical constants", *Phys. Rev.* **40**, 207 (1932).
# * H. W. Coleman and W. G. Steele, *Experimentation, Validation, and Uncertainty Analysis for Engineers*, 4th ed. (Wiley, 2018).
# * T. Ishigami and T. Homma, "An importance quantification technique in uncertainty analysis for computer models", *Proc. ISUMA '90*, 398 (1990).
# * M. J. W. Jansen, "Analysis of variance designs for model output", *Comput. Phys. Commun.* **117**, 35 (1999).
# * JCGM 100:2008, *Evaluation of measurement data — Guide to the expression of uncertainty in measurement* (GUM), clauses 5.1.3–5.1.4.
# * H. H. Ku, "Notes on the use of propagation of error formulas", *J. Res. Natl. Bur. Stand.* **70C**, 263 (1966).
# * S. Mahadevan and S. Sarkar, *Uncertainty Analysis Methods*, report CBP-TR-2009-002, Vanderbilt University (2009).
# * NIST/SEMATECH e-Handbook of Statistical Methods, Section 2.5.5, "Propagation of error considerations".
# * A. Saltelli, M. Ratto, T. Andres, F. Campolongo, J. Cariboni, D. Gatelli, M. Saisana and S. Tarantola, *Global Sensitivity Analysis: The Primer* (Wiley, 2008).
# * A. Saltelli, P. Annoni, I. Azzini, F. Campolongo, M. Ratto and S. Tarantola, "Variance based sensitivity analysis of model output. Design and estimator for the total sensitivity index", *Comput. Phys. Commun.* **181**, 259 (2010).
# * I. M. Sobol', "Global sensitivity indices for nonlinear mathematical models and their Monte Carlo estimates", *Math. Comput. Simul.* **55**, 271 (2001).
# * M. Zhang, Y. Liu, C. Sun, X. Wang and J. Tan, "Measurements error propagation and its sensitivity analysis in the aero-engine multistage rotor assembling process", *Rev. Sci. Instrum.* **90**, 115003 (2019).
#
# ## Exercises
#
# 1. In the orifice meter of Section 18.2, suppose both bore $d$ and pipe
#    diameter $D$ are measured with the same internal micrometer, introducing a
#    shared multiplicative scale factor $\lambda$ (with $d \mapsto \lambda d$,
#    $D \mapsto \lambda D$ scaling). Derive the exact elasticity $E_\lambda$ of $C$ with
#    respect to $\lambda$, explain physically why it is independent of $\beta$,
#    and verify numerically with `ep.propagate` using the correlated covariance
#    matrix of $(d, D)$ across $\beta \in [0.2, 0.8]$.
# 2. Keeping the total effort fixed at $20$ runs, compare a campaign of $10$ days
#    with $2$ runs per day against the baseline $5$ days with $4$ runs per day.
#    Quantify how the detection power for the $0.25\,\%$ day disturbance and the
#    precision of the ANOVA day-variance estimator change across $4000$
#    simulated campaigns.
# 3. Compute the first-order and total Sobol indices of the raw initiation time
#    $t_{\mathrm{i}}$ itself (capped at $200\text{ years}$ horizon), rather than
#    $\ln t_{\mathrm{i}}$. Explain why strong interactions $(S_{Ti} > S_i)$
#    appear on $t_{\mathrm{i}}$ even though $\ln t_{\mathrm{i}}$ was nearly
#    additive, and discuss which output metric better serves service-life
#    decisions.
# 4. Group the concentration ratio $R_c = C_{\mathrm{cr}} / C_s$ into a single
#    composite input so the corrosion model takes three independent inputs
#    $(x, D_{\mathrm{cl}}, R_c)$. Compute $S_{R_c}$ for $\ln t_{\mathrm{i}}$,
#    compare it quantitatively with $S_{C_s} + S_{C_{\mathrm{cr}}}$ from
#    Section 18.5, and interpret the difference as the two-variable interaction
#    $S_{C_s, C_{\mathrm{cr}}}$.
# 5. Repeat the nested epistemic/aleatory Monte Carlo analysis of Section 18.6
#    with $n_c = 30$ concrete cores instead of $8$. Quantify by what factor the
#    $90\,\%$ epistemic interval on $P(t_{\mathrm{i}} < 50\ \mathrm{years})$
#    narrows, while confirming that the underlying aleatory lifetime spread does
#    not shrink.
#
# [Worked Solutions →](../../solutions/18_solutions.ipynb)

# %% [markdown]
# * * *
#
# **Previous:** [17. Correlated data and block averaging](17_correlated_data_and_block_averaging.ipynb) &nbsp;·&nbsp; **Next:** [19. Numerical error](19_numerical_error.ipynb)
