# %% [markdown]
# # Chapter 18 — Worked Solutions: Sensitivity analysis and uncertainty budgets
#
# [← Back to Chapter 18](../notebooks/part4_advanced/18_sensitivity_analysis_and_budgets.ipynb)
#
# Complete analytical derivations and self-verifying computational solutions for
# Exercises 1 through 5 of Chapter 18.

# %%
from scipy import stats
from scipy.special import erfinv

rng = np.random.default_rng(180)

K_orifice = (np.pi / 4.0) * np.sqrt(2.0)


def discharge_coefficient(m, d, D, rho, dP):
    beta = d / D
    return m * np.sqrt(1.0 - beta**4) / (K_orifice * d**2 * np.sqrt(rho * dP))


def mass_flow(C, d, D, rho, dP):
    beta = d / D
    return C / np.sqrt(1.0 - beta**4) * K_orifice * d**2 * np.sqrt(rho * dP)


# %% [markdown]
# ## Exercise 1 — Common bore-gauge scale factor $\lambda$ on $(d, D)$
#
# **Mathematical derivation.** Multiplying both diameters by a common scale
# factor $\lambda$ (with $d \mapsto \lambda d$, $D \mapsto \lambda D$ scaling) leaves their
# dimensionless ratio $\beta = (\lambda d)/(\lambda D) = d / D$ strictly
# invariant, so $\sqrt{1 - \beta^4}$ does not depend on $\lambda$ at all. The
# remaining dependence in $C \propto d^{-2}$ scales as $(\lambda d)^{-2} = \lambda^{-2} d^{-2}$,
# giving exact elasticity
#
# $$ E_\lambda = \frac{\partial \ln C}{\partial \ln \lambda} = E_d + E_D = \left(-2 - \frac{2\beta^4}{1 - \beta^4}\right) + \frac{2\beta^4}{1 - \beta^4} = -2 , $$
#
# completely independent of $\beta$. Equivalently, if $(d, D)$ share a pure
# proportional gauge calibration uncertainty $u_\lambda$, their covariance matrix
# is $C_{d,D} = u_\lambda^2 \begin{pmatrix} d^2 & d D \\ d D & D^2 \end{pmatrix}$,
# and first-order propagation yields $u(C)/C = 2 u_\lambda$ at every $\beta$.

# %%
C_nom, D_pipe, rho_w, dP_nom = 0.606, 0.100, 998.2, 25.0e3
u_lam = 0.0015  # 0.15% shared gauge scale uncertainty

for b_val in (0.25, 0.50, 0.75):
    d_val = b_val * D_pipe
    m_val = mass_flow(C_nom, d_val, D_pipe, rho_w, dP_nom)
    e_lam = float(
        ep.elasticities(
            lambda lam, d_val=d_val, m_val=m_val: discharge_coefficient(m_val, lam * d_val, lam * D_pipe, rho_w, dP_nom),
            [1.0],
        )[0]
    )
    cov_dD = (u_lam**2) * np.array([[d_val**2, d_val * D_pipe], [d_val * D_pipe, D_pipe**2]])
    c_val, uc_corr = ep.propagate(
        lambda d_arg, D_arg, m_val=m_val: discharge_coefficient(m_val, d_arg, D_arg, rho_w, dP_nom),
        [d_val, D_pipe],
        cov=cov_dD,
    )
    _, uc_uncorr = ep.propagate(
        lambda d_arg, D_arg, m_val=m_val: discharge_coefficient(m_val, d_arg, D_arg, rho_w, dP_nom),
        [d_val, D_pipe],
        u=[u_lam * d_val, u_lam * D_pipe],
    )
    print(
        f"beta = {b_val:.2f}: E_lambda = {e_lam:+.6f},  shared-gauge rel. u(C) = {uc_corr / c_val:.4%} "
        f"(uncorrelated gauges would give {uc_uncorr / c_val:.4%})"
    )
    assert np.isclose(e_lam, -2.0, rtol=1e-9)
    assert np.isclose(uc_corr / c_val, 2.0 * u_lam, rtol=1e-8)

# %% [markdown]
# ## Exercise 2 — Campaign experimental design: $10 \times 2$ versus $5 \times 4$ runs
#
# Keeping total experimental cost fixed at $N_{\mathrm{tot}} = 20$ runs with
# within-day random uncertainty $u_{\mathrm{run}} \approx 0.1803\,\%$ and
# day-to-day disturbance $\sigma_{\mathrm{day}} = 0.25\,\%$:
# - Under $n_d = 5$ days $\times$ $n_r = 4$ runs, day means have variance $\sigma_{\mathrm{day}}^2 + u_{\mathrm{run}}^2 / 4$ tested on only $\nu = 4$ degrees of freedom.
# - Under $n_d = 10$ days $\times$ $n_r = 2$ runs, $\nu = 9$ between-day degrees of freedom more than double, boosting the detection power of the day-means $\chi^2$ test and reducing the root-mean-square error (RMSE) of the one-way ANOVA day-component estimator $\hat{\sigma}_{\mathrm{day}} = \sqrt{\max(s_{\mathrm{daymeans}}^2 - s_{\mathrm{within}}^2 / n_r, 0)}$.

# %%
rand = {"m": 0.0015, "dP": 0.0020, "rho": 0.0002}
syst = {"m": 0.0020, "dP": 0.0020, "rho": 0.0005, "d": 0.0002, "D": 0.0020}
d05 = 0.5 * D_pipe
m05 = mass_flow(C_nom, d05, D_pipe, rho_w, dP_nom)
E05 = dict(
    zip(
        ["m", "d", "D", "rho", "dP"],
        ep.elasticities(discharge_coefficient, [m05, d05, D_pipe, rho_w, dP_nom]),
    )
)
u_run_pred = float(np.sqrt(sum((E05[k] * rand[k]) ** 2 for k in rand)))


def simulate_design(n_days, n_runs, day_sd=0.0025, n_camp=4000):
    power_hits = 0
    est_day = np.empty(n_camp)
    for c_idx in range(n_camp):
        c_day = C_nom * (1.0 + rng.normal(0.0, day_sd, (n_days, 1)))
        dP_t = dP_nom * rng.uniform(0.9, 1.1, (n_days, n_runs))
        m_t = mass_flow(c_day, d05, D_pipe, rho_w, dP_t)
        m_m = m_t * (1.0 + rng.normal(0.0, rand["m"], (n_days, n_runs)))
        dP_m = dP_t * (1.0 + rng.normal(0.0, rand["dP"], (n_days, n_runs)))
        rho_m = rho_w * (1.0 + rng.normal(0.0, rand["rho"], (n_days, n_runs)))
        c_mat = discharge_coefficient(m_m, d05, D_pipe, rho_m, dP_m)
        rel_mat = c_mat / c_mat.mean() - 1.0
        v_daymeans = float(rel_mat.mean(axis=1).var(ddof=1))
        v_within = float(np.mean(rel_mat.var(axis=1, ddof=1)))
        chi2_d = (n_days - 1) * v_daymeans / (u_run_pred**2 / n_runs)
        if stats.chi2.sf(chi2_d, n_days - 1) < 0.05:
            power_hits += 1
        est_day[c_idx] = np.sqrt(max(v_daymeans - v_within / n_runs, 0.0))
    rmse = float(np.sqrt(np.mean((est_day - day_sd) ** 2)))
    return power_hits / n_camp, rmse, est_day


pow_5x4, rmse_5x4, _ = simulate_design(5, 4)
pow_10x2, rmse_10x2, _ = simulate_design(10, 2)
exact_pow_5x4 = float(stats.chi2.sf(stats.chi2.ppf(0.95, 4) / (1.0 + 4 * (0.0025 / u_run_pred) ** 2), 4))
exact_pow_10x2 = float(stats.chi2.sf(stats.chi2.ppf(0.95, 9) / (1.0 + 2 * (0.0025 / u_run_pred) ** 2), 9))
print(f"5 days x 4 runs : detection power = {pow_5x4:.1%} (exact {exact_pow_5x4:.1%}),  ANOVA day_sd RMSE = {rmse_5x4:.4%}")
print(f"10 days x 2 runs: detection power = {pow_10x2:.1%} (exact {exact_pow_10x2:.1%}),  ANOVA day_sd RMSE = {rmse_10x2:.4%}")

assert abs(pow_5x4 - exact_pow_5x4) < 0.025 and abs(pow_10x2 - exact_pow_10x2) < 0.025
assert pow_10x2 > pow_5x4 + 0.025, "10x2 design must achieve higher day-effect detection power than 5x4"
assert rmse_10x2 < rmse_5x4, "10x2 design must estimate day-to-day component more precisely"

# %% [markdown]
# ## Exercise 3 — Sobol indices of raw initiation time $t_{\mathrm{i}}$ (capped at $200\text{ years}$ horizon)
#
# Unlike $\ln t_{\mathrm{i}} = 2\ln x - \ln D_{\mathrm{cl}} - 2\ln\operatorname{erf}^{-1}(1 - C_{\mathrm{cr}}/C_s) - \ln 4$,
# which separates additively into individual input terms, raw $t_{\mathrm{i}}$
# multiplies $x^2$, $D_{\mathrm{cl}}^{-1}$, and $[\operatorname{erf}^{-1}(1 - C_{\mathrm{cr}}/C_s)]^{-2}$.
# Simultaneous combinations of thick cover $x$, low diffusivity $D_{\mathrm{cl}}$,
# and high $C_{\mathrm{cr}}/C_s$ produce extreme right-tail lifetimes (up to the
# $200\text{ year}$ cap), creating substantial multiplicative interactions
# (giving $S_{Ti} - S_i > 0$ and $\sum_i S_i < 1$ overall). For service-life risk decisions
# (e.g. $P(t_{\mathrm{i}} < 50\ \mathrm{years})$ target), $\ln t_{\mathrm{i}}$ (or a
# binary indicator / smooth hazard near the target horizon) avoids letting rare
# multi-century right-tail outliers dominate the variance decomposition.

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


def t_init_cap(x_cov, D_cl, Cs, Ccr, cap_yr=200.0):
    ratio = np.minimum(Ccr / Cs, 1.0 - 1e-12)
    t_val = x_cov**2 / (4.0 * D_cl * erfinv(1.0 - ratio) ** 2)
    return np.minimum(t_val, cap_yr)


def sample_corrosion(n_pts, gen, mu_lnD=par["D"][0], s_lnD=par["D"][1]):
    return np.column_stack(
        [
            np.maximum(gen.normal(*par["x"], n_pts), 5.0),
            gen.lognormal(mu_lnD, s_lnD, n_pts),
            gen.lognormal(*par["Cs"], n_pts),
            gen.lognormal(*par["Ccr"], n_pts),
        ]
    )


res_raw200 = ep.sobol_indices(
    lambda x_c, D_c, Cs, Ccr: t_init_cap(x_c, D_c, Cs, Ccr, 200.0),
    sample_corrosion,
    n=2**15,
    rng=rng,
)
print("Raw t_i (capped at 200 y) Sobol indices:")
for i, nm in enumerate(["x", "D_cl", "C_s", "C_cr"]):
    gap = float(res_raw200["ST"][i] - res_raw200["S"][i])
    print(f"  {nm:5s}: S = {res_raw200['S'][i]:.3f},  ST = {res_raw200['ST'][i]:.3f},  interaction ST - S = {gap:.3f}")
print(f"Sum of first-order indices on raw t_i: {res_raw200['S'].sum():.3f}")

assert float(res_raw200["S"].sum()) < 0.90, "Multiplicative raw t_i must exhibit non-negligible interactions (sum S_i < 1)"
assert np.all(res_raw200["ST"] - res_raw200["S"] > 0.04)

# %% [markdown]
# ## Exercise 4 — Grouped Sobol index of the composite ratio $R_c = C_{\mathrm{cr}} / C_s$
#
# By Hoeffding–Sobol ANOVA orthogonality, the first-order variance explained by
# the pair $(C_s, C_{\mathrm{cr}})$ acting jointly through $R_c = C_{\mathrm{cr}} / C_s$
# equals
#
# $$ S_{(C_s, C_{\mathrm{cr}})} = S_{R_c} = S_{C_s} + S_{C_{\mathrm{cr}}} + S_{C_s, C_{\mathrm{cr}}} . $$
#
# Using common random seeds and $N = 2^{16}$ base evaluations on $\ln t_{\mathrm{i}}$
# (capped at $1000\text{ years}$ horizon), we compare $S_{R_c}$ from the 3-input model
# $(x, D_{\mathrm{cl}}, R_c)$ against $S_{C_s} + S_{C_{\mathrm{cr}}}$ from the
# 4-input model.

# %%
ln_t1000 = lambda x_c, D_c, Cs, Ccr: np.log(t_init_cap(x_c, D_c, Cs, Ccr, 1000.0))


def sample_3input(n_pts, gen):
    raw4 = sample_corrosion(n_pts, gen)
    rc = raw4[:, 3] / raw4[:, 2]
    return np.column_stack([raw4[:, 0], raw4[:, 1], rc])


def ln_t_grouped(x_c, D_c, rc):
    ratio = np.minimum(rc, 1.0 - 1e-12)
    t_val = np.minimum(x_c**2 / (4.0 * D_c * erfinv(1.0 - ratio) ** 2), 1000.0)
    return np.log(t_val)


res_4in = ep.sobol_indices(ln_t1000, sample_corrosion, n=2**16, rng=np.random.default_rng(818), n_boot=100)
res_3in = ep.sobol_indices(ln_t_grouped, sample_3input, n=2**16, rng=np.random.default_rng(819), n_boot=100)

S_pair_sum = float(res_4in["S"][2] + res_4in["S"][3])
S_rc = float(res_3in["S"][2])
S_inter_est = S_rc - S_pair_sum
print(f"S_Cs + S_Ccr (4-input)      = {S_pair_sum:.4f}")
print(f"Grouped S_(Ccr/Cs) (3-input)= {S_rc:.4f}")
print(f"Pair interaction S_(Cs,Ccr) = {S_inter_est:+.4f}")

# Because ln t_i = 2 ln x - ln D - 2 ln erf^-1(1 - R_c) - ln 4 (modulo rare 1000 y cap),
# x, D, and R_c are virtually additive: S_x + S_D + S_Rc == 1.
assert abs(float(res_3in["S"].sum()) - 1.0) < 0.015
assert -0.01 <= S_inter_est <= 0.04

# %% [markdown]
# ## Exercise 5 — Nested Monte Carlo with $n_c = 30$ cores versus $n_c = 8$ cores
#
# Quadrupling the core sample size from $n_c = 8$ to $n_c = 30$ shrinks the
# posterior uncertainty of $(\mu_{\ln D}, \sigma_{\ln D})$ by roughly
# $\sqrt{30 / 8} \approx 1.94$, narrowing the $90\,\%$ epistemic confidence
# interval on $P(t_{\mathrm{i}} < 50\ \mathrm{years})$ by nearly a factor of two
# while leaving the inner aleatory 90 % spread of $t_{\mathrm{i}}$ across
# locations unchanged.

# %%
rng_cores = np.random.default_rng(14)
cores_30 = rng_cores.lognormal(*par["D"], 30)
cores_8 = cores_30[:8]


def run_nested_pf(core_sample, n_out=500, n_in=20_000):
    z_c = np.log(core_sample)
    zb, sz, nc = float(z_c.mean()), float(z_c.std(ddof=1)), z_c.size
    pf_arr = np.empty(n_out)
    aleatory_widths = np.empty(n_out)
    gen_n = np.random.default_rng(900 + nc)
    for j in range(n_out):
        sig_d = float(np.sqrt((nc - 1) * sz**2 / gen_n.chisquare(nc - 1)))
        mu_d = float(gen_n.normal(zb, sig_d / np.sqrt(nc)))
        tt = t_init_cap(*sample_corrosion(n_in, gen_n, mu_d, sig_d).T, 1000.0)
        pf_arr[j] = float(np.mean(tt < 50.0))
        q5, q95 = np.quantile(tt, [0.05, 0.95])
        aleatory_widths[j] = q95 - q5
    return pf_arr, float(np.median(aleatory_widths))


pf_8, alea_8 = run_nested_pf(cores_8)
pf_30, alea_30 = run_nested_pf(cores_30)
w8 = float(np.quantile(pf_8, 0.95) - np.quantile(pf_8, 0.05))
w30 = float(np.quantile(pf_30, 0.95) - np.quantile(pf_30, 0.05))

print(f"8 cores : P(t_i < 50 y) 90 % epistemic interval [{np.quantile(pf_8, 0.05):.3f}, {np.quantile(pf_8, 0.95):.3f}] (width {w8:.3f}); median aleatory 90 % span = {alea_8:.0f} y")
print(f"30 cores: P(t_i < 50 y) 90 % epistemic interval [{np.quantile(pf_30, 0.05):.3f}, {np.quantile(pf_30, 0.95):.3f}] (width {w30:.3f}); median aleatory 90 % span = {alea_30:.0f} y")
print(f"Epistemic interval shrinkage factor w8 / w30 = {w8 / w30:.2f}")

assert 1.5 < (w8 / w30) < 3.0, "30 cores must narrow epistemic failure-probability uncertainty by ~2x"
assert alea_30 > 100.0, "Irreducible aleatory spread across structure locations exceeds a century"

# %%
fig, axes = ep.figure(1, 2)

ax = axes[0]
xp = np.arange(4)
lab_c = ["$x$", "$D_{\\mathrm{cl}}$", "$C_s$", r"$C_{\mathrm{cr}}$"]
ax.bar(xp - 0.18, res_raw200["S"], width=0.35, yerr=res_raw200["S_se"], color=ep.COLORS["cobalt"], label="first-order $S_i$")
ax.bar(xp + 0.18, res_raw200["ST"], width=0.35, yerr=res_raw200["ST_se"], color=ep.COLORS["crimson"], label="total $S_{Ti}$")
ax.set_xticks(xp)
ax.set_xticklabels(lab_c)
ax.tick_params(axis="x", which="minor", bottom=False, top=False)
ax.set_ylabel(r"Sobol index on raw $t_{\mathrm{i}}$ ($\leq 200\ \mathrm{y}$) (-)")
ax.set_ylim(0.0, 0.65)
ax.legend(loc="upper right")
ep.panel_label(ax, "(a)", x=0.05, y=0.94)

ax = axes[1]
bins_pf = np.linspace(0.0, 0.9, 37)
ax.hist(pf_8, bins=bins_pf, density=True, color=ep.COLORS["coral"], alpha=0.55, label="$n_c = 8$ cores")
ax.hist(pf_30, bins=bins_pf, density=True, color=ep.COLORS["cobalt"], alpha=0.60, label="$n_c = 30$ cores")
pf_truth = float(np.mean(t_init_cap(*sample_corrosion(300_000, np.random.default_rng(1)).T, 1000.0) < 50.0))
ax.axvline(pf_truth, color="#222222", ls=":", lw=1.4, label="true $P_f$")
ax.set_xlabel(r"50-year failure probability $P(t_{\mathrm{i}} < 50\ \mathrm{years})$ (-)")
ax.set_ylabel("epistemic probability density (-)")
ax.legend(loc="upper left")
ep.panel_label(ax, "(b)", x=0.88, y=0.94)
plt.show()

# %% [markdown]
# ### How to Read the Figure
#
# - **Panel (a) — Exercise 3, interactions on untransformed $t_{\mathrm{i}}$:** First-order $S_i$ (cobalt) versus total $S_{Ti}$ (crimson) Sobol indices for raw initiation time capped at $200\text{ years}$; every variable displays a clear interaction excess $S_{Ti} > S_i$ caused by multiplicative amplification in $x^2 / (D_{\mathrm{cl}}\,[\operatorname{erf}^{-1}(\cdot)]^2)$.
# - **Panel (b) — Exercise 5 (Value of additional core testing):** Epistemic posterior distributions of $P(t_{\mathrm{i}} < 50\ \mathrm{years})$ from $8$ versus $30$ concrete cores; increasing sample size sharpens our confidence in $P_f$ around the true probability without reducing physical variability from location to location.
#
# * * *
#
# [← Chapter 17 Solutions](17_solutions.ipynb) &nbsp;·&nbsp; [Chapter 19 Solutions →](19_solutions.ipynb)
