# %% [markdown]
# # Chapter 22 — Worked Solutions: Chemistry — activation energy from an Arrhenius plot
#
# [← Back to Chapter 22](../notebooks/part5_examples/22_arrhenius_activation_energy.ipynb)
#
# These worked solutions reproduce the simulated Arrhenius dataset of
# Chapter 22 (`seed = 24`) and solve Exercises 1–4 with analytical derivations,
# Monte Carlo verification, and quantitative `assert` checks.
# %%
rng = np.random.default_rng(24)
R = 8.314462618
Ea_true, A_true, rel_k = 80.0e3, 1.0e11, 0.05
T_base = np.arange(300.0, 351.0, 10.0)
k_base = A_true * np.exp(-Ea_true / (R * T_base)) * np.exp(rng.normal(0, rel_k, T_base.size))
x_base = 1.0 / T_base
fit_base = ep.linear_fit(x_base, np.log(k_base), sigma=rel_k)

# %% [markdown]
# ## Exercise 1: Halving the Reciprocal-Temperature Lever Arm
#
# ### Mathematical Strategy
#
# For $N = 6$ points with uniform $\sigma = 0.05$ on $\ln k$, the parameter
# uncertainties depend *only* on the design vector $\mathbf{x} = 1 / \mathbf{T}$:
#
# $$ u(E_\mathrm{a}) = \frac{R\,\sigma}{\sqrt{S_{xx}}} , \qquad u(\ln A) = \sigma\sqrt{\frac{1}{N} + \frac{\bar{x}^2}{S_{xx}}} , \qquad u(\ln k(T^{\ast})) = \sigma\sqrt{\frac{1}{N} + \frac{(1/T^{\ast} - \bar{x})^2}{S_{xx}}} . $$
#
# Shrinking the window from $[300, 350]\ \mathrm{K}$ to $[300, 325]\ \mathrm{K}$
# roughly halves the spread $\sqrt{S_{xx}}$ [more precisely by a factor of
# $\approx 1.86$ because $1/T$ is denser near $300\ \mathrm{K}$], almost doubling
# both $u(E_\mathrm{a})$ and $u(\ln A)$. By contrast, at the new midpoint
# $T^{\ast} = 312.5\ \mathrm{K} \approx T_{\mathrm{ref,narrow}}$, the quadratic
# extrapolation term $(1/T^{\ast} - \bar{x})^2 / S_{xx}$ vanishes, leaving
# $u(\ln k) \approx \sigma / \sqrt{N} = 0.05 / \sqrt{6} \approx 2.04\,\%$ — predictable
# immediately without calculation because six $5\,\%$ measurements at the
# centroid always average down by $\sqrt{6}$.
# %%
T_narrow = np.linspace(300.0, 325.0, 6)
x_narrow = 1.0 / T_narrow
# Use the exact covariance formula via linear_fit (covariance depends only on x and sigma)
k_narrow = A_true * np.exp(-Ea_true / (R * T_narrow)) * np.exp(rng.normal(0, rel_k, T_narrow.size))
fit_narrow = ep.linear_fit(x_narrow, np.log(k_narrow), sigma=rel_k)

u_Ea_base = R * fit_base.u_slope / 1e3
u_Ea_nar = R * fit_narrow.u_slope / 1e3
u_lnA_base = fit_base.u_intercept
u_lnA_nar = fit_narrow.u_intercept

u_k312_base = float(fit_base.predict(1.0 / 312.5)[1])
u_k312_nar = float(fit_narrow.predict(1.0 / 312.5)[1])

print(f"u(Ea)         : 300-350 K -> {u_Ea_base:.3f} kJ/mol | 300-325 K -> {u_Ea_nar:.3f} kJ/mol "
      f"(ratio {u_Ea_nar / u_Ea_base:.2f}x)")
print(f"u(ln A)       : 300-350 K -> {u_lnA_base:.3f}        | 300-325 K -> {u_lnA_nar:.3f}        "
      f"(ratio {u_lnA_nar / u_lnA_base:.2f}x)")
print(f"u(ln k)@312.5K: 300-350 K -> {u_k312_base:.3%}      | 300-325 K -> {u_k312_nar:.3%}      "
      f"(0.05/sqrt(6) = {rel_k / np.sqrt(6):.3%})")

assert 1.8 < (u_Ea_nar / u_Ea_base) < 2.0
assert 1.9 < (u_lnA_nar / u_lnA_base) < 2.1
assert np.isclose(u_k312_nar, rel_k / np.sqrt(6), rtol=2e-3)

# %% [markdown]
# ## Exercise 2: Uncertainty of the Rate-Constant Ratio $k(350\ \mathrm{K}) / k(300\ \mathrm{K})$
#
# ### Mathematical Strategy
#
# Taking the logarithm of the predicted ratio
# $r = k(T_2) / k(T_1)$ between $T_1 = 300\ \mathrm{K}$ and $T_2 = 350\ \mathrm{K}$:
#
# $$ \ln r = (a + b\,x_2) - (a + b\,x_1) = b\,(x_2 - x_1) = -\frac{E_\mathrm{a}}{R}\left(\frac{1}{T_2} - \frac{1}{T_1}\right) . $$
#
# The intercept $a = \ln A$ cancels identically: $\partial \ln r / \partial a = 0$.
# Therefore $u(\ln r) = u(r)/r = |x_2 - x_1|\,u_b = |1/T_2 - 1/T_1|\,u(E_\mathrm{a})/R$,
# depending solely on the activation energy uncertainty. Propagating $(a, b)$
# with `cov = fit_base.cov` reproduces this cancellation to machine precision,
# whereas propagating $(a, b)$ *without* `cov` through $\exp(a + b x_2)/\exp(a + b x_1)$
# still cancels $a$ if simplified first—or fails badly if $k(350)$ and $k(300)$
# are evaluated separately and treated as independent.
# %%
T1, T2 = 300.0, 350.0
dx = 1.0 / T2 - 1.0 / T1

r_est, u_r_prop = ep.propagate(
    lambda a, b: np.exp(a + b / T2) / np.exp(a + b / T1),
    [fit_base.intercept, fit_base.slope],
    cov=fit_base.cov,
)
rel_u_r_exact = abs(dx) * fit_base.u_slope

# Naive mistake: treating predicted k(350) and k(300) as independent quantities
u_lnk_300 = float(fit_base.predict(1.0 / T1)[1])
u_lnk_350 = float(fit_base.predict(1.0 / T2)[1])
rel_u_r_indep_k = float(np.hypot(u_lnk_300, u_lnk_350))

print(f"Ratio k(350 K) / k(300 K)        : {r_est:.3f} +/- {u_r_prop:.3f}")
print(f"Relative u(r)/r (ep.propagate)   : {u_r_prop / r_est:.4%}")
print(f"Analytical |1/T2 - 1/T1| u_b     : {rel_u_r_exact:.4%}")
print(f"If k(350), k(300) treated indep. : {rel_u_r_indep_k:.4%}")

assert np.isclose(u_r_prop / r_est, rel_u_r_exact, rtol=1e-7)

# %% [markdown]
# ## Exercise 3: Constant Additive Noise on $k(T)$ vs. Multiplicative Noise
#
# ### Mathematical Strategy
#
# With homoscedastic *additive* detector noise
# $\sigma_k = 0.05\,k_{\mathrm{true}}(350\ \mathrm{K})$, the low-temperature
# rate constant $k_{\mathrm{true}}(300\ \mathrm{K})$ is nearly $98$ times smaller
# than $k_{\mathrm{true}}(350\ \mathrm{K})$, so at $300\ \mathrm{K}$ the noise
# $\sigma_k$ is nearly *five times larger* than the true signal
# $(\sigma_k / k_{\mathrm{true}}(300\ \mathrm{K}) \approx 4.9)$. Consequently:
#
# 1. **Unweighted OLS on $\ln k$** [dropping non-positive readings $k_i \le 0$]
#    gives equal weight to the noise-swamped low-temperature points, causing massive
#    downward slope bias and huge scatter.
# 2. **Weighted WLS on $\ln k$** with observed weights
#    $\sigma_{\ln k, i} = \sigma_k / k_i$ [for $k_i > 0$] downweights low-temperature
#    points but still suffers nonlinear transformation bias $(\mathbb{E}[\ln k_i] \ne \ln \mathbb{E}[k_i])$
#    and positive-selection bias when $k_i \le 0$ is discarded.
# 3. **Direct nonlinear least squares** on $k_i = A \exp(-E_\mathrm{a}/(RT_i)) = k_{\mathrm{ref}}\exp[-(E_\mathrm{a}/R)(1/T_i - 1/T_{\mathrm{ref}})]$
#    with uniform $\sigma_k$ retains *all* data points [including negative
#    noisy readings at $300\ \mathrm{K}$] and is the maximum-likelihood
#    estimator under Gaussian additive errors.
# %%
rng_add = np.random.default_rng(2203)
k_true_vec = A_true * np.exp(-Ea_true / (R * T_base))
sigma_add = float(0.05 * k_true_vec[-1])
x_ref0 = float(x_base.mean())
k_ref_true = float(A_true * np.exp(-Ea_true * x_ref0 / R))


def arrhenius_centred_model(T_arr, k_ref_p, Ea_kJ_p):
    return k_ref_p * np.exp(-(Ea_kJ_p * 1e3 / R) * (1.0 / T_arr - x_ref0))


n_mc_add = 1200
res_ols, res_wls, res_nls = [], [], []

for _ in range(n_mc_add):
    k_obs = k_true_vec + rng_add.normal(0.0, sigma_add, T_base.size)
    pos = k_obs > 0.0
    if np.sum(pos) >= 3:
        f_ols = ep.linear_fit(x_base[pos], np.log(k_obs[pos]))
        res_ols.append((-R * f_ols.slope / 1e3, R * f_ols.u_slope / 1e3))

        f_wls = ep.linear_fit(x_base[pos], np.log(k_obs[pos]), sigma=sigma_add / k_obs[pos])
        res_wls.append((-R * f_wls.slope / 1e3, R * f_wls.u_slope / 1e3))

    f_nls = ep.nonlinear_fit(
        arrhenius_centred_model, T_base, k_obs, sigma=sigma_add,
        p0=[k_ref_true, Ea_true / 1e3],
    )
    res_nls.append((float(f_nls.params[1]), float(f_nls.errors[1])))

arr_ols = np.array(res_ols)
arr_wls = np.array(res_wls)
arr_nls = np.array(res_nls)

print(f"Additive sigma_k = {sigma_add:.3e} 1/s  (true k(300 K) = {k_true_vec[0]:.3e} 1/s)\n")
print("Estimator              mean Ea (kJ/mol)   bias     scatter   mean u   68.3% coverage")
for label_m, arr in (("Unweighted ln k", arr_ols), ("Weighted ln k", arr_wls), ("Nonlinear fit on k", arr_nls)):
    est, u_est = arr[:, 0], arr[:, 1]
    cov68 = float(np.mean(np.abs(est - 80.0) < u_est))
    print(f"{label_m:20s}      {est.mean():8.2f}      {est.mean() - 80.0:+6.2f}     {est.std(ddof=1):6.2f}    {u_est.mean():6.2f}       {cov68:.3f}")

rmse_ols = float(np.sqrt(np.mean((arr_ols[:, 0] - 80.0) ** 2)))
rmse_wls = float(np.sqrt(np.mean((arr_wls[:, 0] - 80.0) ** 2)))
rmse_nls = float(np.sqrt(np.mean((arr_nls[:, 0] - 80.0) ** 2)))
assert abs(arr_nls[:, 0].mean() - 80.0) < 0.6
assert rmse_nls < 0.45 * rmse_ols
assert rmse_nls < 0.80 * rmse_wls
assert 0.63 < float(np.mean(np.abs(arr_nls[:, 0] - 80.0) < arr_nls[:, 1])) < 0.74

# %% [markdown]
# ## Exercise 4: Eyring Equation and $\Delta H^\ddagger$ – $\Delta S^\ddagger$ Correlation
#
# ### Mathematical Strategy
#
# Rearranging the Eyring equation gives
#
# $$ \ln\!\left(\frac{k}{T}\right) = \left[\ln\!\left(\frac{k_{\mathrm{B}}}{h}\right) + \frac{\Delta S^\ddagger}{R}\right] - \frac{\Delta H^\ddagger}{R}\,\frac{1}{T} = a_{\mathrm{E}} + b_{\mathrm{E}}\,x , $$
#
# with $u[\ln(k/T)] = u(\ln k) = 0.05$ when $T$ is exact. Thus
# $\Delta H^\ddagger = -R\,b_{\mathrm{E}}$ and
# $\Delta S^\ddagger = R\,[a_{\mathrm{E}} - \ln(k_{\mathrm{B}}/h)]$. Because the
# design matrix $\mathbf{A} = [\mathbf{1},\; \mathbf{x}]$ and weights $\sigma = 0.05$
# are *identical* to the Arrhenius regression, the covariance matrix
# $\mathbf{C}_{ab}$ is unchanged, so
# $\rho(\Delta H^\ddagger, \Delta S^\ddagger) = -\rho_{ab} = \rho(E_\mathrm{a}, \ln A) = +0.9986$
# identically. Moreover, since $\mathrm{d}(\ln T)/\mathrm{d}(1/T) = -T \approx -T_{\mathrm{ref}}$,
# subtracting $\ln T$ from $\ln k$ shifts the slope by $+T_{\mathrm{ref}}$,
# yielding $E_\mathrm{a} - \Delta H^\ddagger \approx R T_{\mathrm{ref}}$.
# %%
k_B = 1.380649e-23
h_planck = 6.62607015e-34

fit_eyring = ep.linear_fit(x_base, np.log(k_base / T_base), sigma=rel_k)
dH = float(-R * fit_eyring.slope)
u_dH = float(R * fit_eyring.u_slope)
dS = float(R * (fit_eyring.intercept - np.log(k_B / h_planck)))
u_dS = float(R * fit_eyring.u_intercept)
rho_HS = float(-fit_eyring.correlation)

Ea_fit = float(-R * fit_base.slope)
T_ref_base = float(1.0 / x_base.mean())

print(f"Delta H^‡ = {dH / 1e3:.3f} +/- {u_dH / 1e3:.3f} kJ/mol")
print(f"Delta S^‡ = {dS:.2f} +/- {u_dS:.2f} J/(mol K)")
print(f"Correlation rho(Delta H^‡, Delta S^‡) = {rho_HS:+.6f}  (Arrhenius rho = {-fit_base.correlation:+.6f})")
print(f"Ea - Delta H^‡ = {(Ea_fit - dH) / 1e3:.3f} kJ/mol  vs.  R * T_ref = {R * T_ref_base / 1e3:.3f} kJ/mol")

assert np.isclose(rho_HS, -fit_base.correlation, rtol=1e-12)
assert np.isclose(Ea_fit - dH, R * T_ref_base, rtol=0.01)

# %%
fig, axes = ep.figure(1, 2)

ax = axes[0]
Tg_plot = np.linspace(270, 380, 200)
u_full_curve = np.array([fit_base.predict(1.0 / Ti)[1] for Ti in Tg_plot]) * 100
u_nar_curve = np.array([fit_narrow.predict(1.0 / Ti)[1] for Ti in Tg_plot]) * 100
ax.semilogy(Tg_plot, u_full_curve, "-", color=ep.COLORS["cobalt"], label="300–350 K design (Ex. 1)")
ax.semilogy(Tg_plot, u_nar_curve, "--", color=ep.COLORS["crimson"], label="300–325 K design (Ex. 1)")
ax.axvspan(300, 325, color="0.90", zorder=0, label="300–325 K window")
ax.set_xlim(270, 380)
ax.set_ylim(1.5, 45)
ax.set_xlabel("temperature $T$ (K)")
ax.set_ylabel("relative uncertainty of predicted $k$ (%)")
ax.legend(loc="upper right", fontsize=8.0)
ep.panel_label(ax, "(a)", x=0.04, y=0.95)

ax = axes[1]
bins_ea = np.linspace(40, 105, 53)
ax.hist(arr_ols[:, 0], bins=bins_ea, density=True, histtype="step", lw=1.4,
        color=ep.COLORS["coral"], label="unweighted $\\ln k$ (Ex. 3)")
ax.hist(arr_wls[:, 0], bins=bins_ea, density=True, histtype="step", lw=1.4,
        color=ep.COLORS["cerulean"], label="weighted $\\ln k$ (Ex. 3)")
ax.hist(arr_nls[:, 0], bins=bins_ea, density=True, histtype="step", lw=1.6,
        color=ep.COLORS["cobalt"], label="nonlinear fit on $k$ (Ex. 3)")
ax.axvline(80.0, color="k", ls="--", lw=1.0, label=r"$E_{\mathrm{a,true}} = 80$ kJ mol$^{-1}$")
ax.set_xlim(40, 105)
ax.set_ylim(0, 0.145)
ax.set_xlabel(r"estimated $E_\mathrm{a}$ (kJ mol$^{-1}$)")
ax.set_ylabel(r"probability density (mol kJ$^{-1}$)")
ax.legend(loc="upper left", fontsize=8.0)
ep.panel_label(ax, "(b)", x=0.88, y=0.95)
plt.show()

# %% [markdown]
# * **Panel (a)** confirms Exercise 1: halving the temperature range leaves the
#   minimum prediction uncertainty $\sigma/\sqrt{N} = 2.04\,\%$ unchanged at the
#   new centroid $(312.5\ \mathrm{K})$, while nearly doubling the slope of the
#   extrapolation wings outside $[300, 325]\ \mathrm{K}$.
# * **Panel (b)** confirms Exercise 3: under constant additive detector noise,
#   unweighted and weighted logarithmic fits suffer severe downward bias and
#   broad tails, whereas direct nonlinear least squares on $k(T)$ remains
#   unbiased and tightly concentrated around $80.0\ \mathrm{kJ\,mol^{-1}}$.
#
# * * *
#
# [← Chapter 21 Solutions](21_solutions.ipynb) &nbsp;·&nbsp; [Chapter 23 Solutions →](23_solutions.ipynb)
