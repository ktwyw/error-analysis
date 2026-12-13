# %% [markdown]
# # 22. Chemistry: activation energy from an Arrhenius plot
#
# **Track:** advanced example &nbsp;·&nbsp; **Uses:** Chapters 11, 12 and 13
#
# **Reading:** Taylor, ch. 8.6 · Bevington & Robinson, ch. 6 · Rouaud, ch. II.C ·
# Krug, Hunter & Grieger (1976)
#
# The temperature dependence of a chemical rate constant is summarised by the
# Arrhenius equation
#
# $$ k = A\,e^{-E_\mathrm{a}/(RT)} . $$
#
# The same regression geometry governs any thermally activated observable:
# self-diffusion coefficients, Newtonian melt viscosities, ionic conductivities,
# saturation vapour pressures (Clausius–Clapeyron), and chemical equilibrium
# constants (van 't Hoff). In every case two parameters are extracted from
# measurements spanning a narrow window of reciprocal temperature $1/T$, and
# those two parameters emerge almost perfectly correlated. This makes the
# Arrhenius plot a canonical demonstration of why fitted parameters cannot be
# propagated as independent numbers.
#
# The example shows
#
# * the exact weights for the logarithmic linearisation;
# * why $E_\mathrm{a}$ is tightly constrained while $A$ is poorly constrained;
# * why predicting a rate constant from $A \pm u_A$ and $E_\mathrm{a} \pm u_{E}$
#   without their covariance inflates the uncertainty by more than an order of
#   magnitude;
# * an orthogonal reference-temperature parametrisation that eliminates the
#   correlation;
# * how correlated estimation errors generate an apparent kinetic
#   "compensation effect".
#
# The data are simulated from $E_\mathrm{a} = 80.0\ \mathrm{kJ\,mol^{-1}}$ and
# $A = 1.0\times 10^{11}\ \mathrm{s^{-1}}$, with a constant relative standard
# uncertainty of $5\,\%$ on every measured rate constant.
#
# ## Learning Objectives
#
# * **Conceptual:** Explain geometrically why narrow reciprocal-temperature
#   leverage produces near-unit correlation $(\rho \approx +0.999)$ between
#   $E_\mathrm{a}$ and $\ln A$, log-normal skewness in $A$, and artificial
#   enthalpy–entropy or Arrhenius compensation lines.
# * **Algorithmic:** Implement weighted logarithmic regression in both
#   uncentred $(1/T)$ and centred $(1/T - 1/T_{\mathrm{ref}})$ coordinates, and
#   propagate the $2 \times 2$ parameter covariance matrix into predicted rate
#   constants.
# * **Verification:** Verify algebraic invariance of predicted rate-constant
#   uncertainties under coordinate centring and validate single-fit error bars
#   against a 2000-experiment Monte Carlo ensemble.
# %%
rng = np.random.default_rng(24)
R = 8.314462618            # J / (mol K)

# %% [markdown]
# ## Physical Principles and the Measurement Model
#
# For an elementary or apparent first-order thermally activated reaction, the
# rate constant $k(T)$ satisfies
#
# $$ k(T) = A\,\exp\!\left(-\frac{E_\mathrm{a}}{R T}\right) \qquad\Longleftrightarrow\qquad \ln k = \ln A - \frac{E_\mathrm{a}}{R}\,\frac{1}{T} = a + b\,x , $$
#
# where $x = 1/T$, intercept $a = \ln(A / \mathrm{s^{-1}})$, and slope
# $b = -E_\mathrm{a} / R$. Under multiplicative experimental noise of constant
# relative standard deviation $\sigma_{\mathrm{rel}} = u(k)/k$, first-order
# logarithmic transformation yields homoscedastic variance
# $u(\ln k) = u(k)/k = \sigma_{\mathrm{rel}}$ across all temperatures.
#
# Shifting the origin of reciprocal temperature to the weighted centroid
# $x_{\mathrm{ref}} = \bar{x} = 1 / T_{\mathrm{ref}}$ (where $T_{\mathrm{ref}}$
# is the harmonic mean of the experimental temperatures) reparametrises the
# model into orthogonal parameters $(a_{\mathrm{c}}, b)$:
#
# $$ \ln k = \ln k_{\mathrm{ref}} - \frac{E_\mathrm{a}}{R}\left(\frac{1}{T} - \frac{1}{T_{\mathrm{ref}}}\right) , \qquad k_{\mathrm{ref}} = k(T_{\mathrm{ref}}) . $$
#
# ### Notation and Units
#
# | Symbol | Meaning | Units |
# |---|---|---|
# | $T$ | Absolute reaction temperature | $\mathrm{K}$ |
# | $x$ | Reciprocal temperature $1 / T$ | $\mathrm{K^{-1}}$ |
# | $R$ | Molar gas constant $(8.314462618)$ | $\mathrm{J\,mol^{-1}\,K^{-1}}$ |
# | $k(T)$ | First-order reaction rate constant | $\mathrm{s^{-1}}$ |
# | $\sigma_{\mathrm{rel}}$ | Relative standard uncertainty $u(k)/k$ of each measurement | dimensionless |
# | $E_\mathrm{a}$ | Arrhenius activation energy | $\mathrm{J\,mol^{-1}}$ or $\mathrm{kJ\,mol^{-1}}$ |
# | $A$ | Pre-exponential frequency factor | $\mathrm{s^{-1}}$ |
# | $T_{\mathrm{ref}}$ | Reference temperature $(\overline{1/T})^{-1}$ | $\mathrm{K}$ |
# | $k_{\mathrm{ref}}$ | Rate constant at $T_{\mathrm{ref}}$ | $\mathrm{s^{-1}}$ |
# | $a, b$ | Linear-fit intercept $\ln A$ and slope $-E_\mathrm{a}/R$ | dimensionless, $\mathrm{K}$ |
# %%
Ea_true, A_true, rel_k = 80.0e3, 1.0e11, 0.05
T = np.arange(300.0, 351.0, 10.0)                      # K


def experiment():
    """Rate constants with multiplicative (log-normal) noise of 5 %."""
    return A_true * np.exp(-Ea_true / (R * T)) * np.exp(rng.normal(0, rel_k, T.size))


k = experiment()
print("  T (K)     k (1/s)      u_k (1/s)")
for Ti, ki in zip(T, k):
    print(f"  {Ti:.0f}    {ki:.4e}   {rel_k * ki:.1e}")

# %% [markdown]
# ## Inside the Algorithm
#
# Let $x_i = 1/T_i$ for $i = 1, \dots, N$ with mean $\bar{x} = \frac{1}{N}\sum_i x_i$
# and centred sum of squares $S_{xx} = \sum_i (x_i - \bar{x})^2$. With uniform
# uncertainty $\sigma = \sigma_{\mathrm{rel}}$ on $y_i = \ln k_i$, the
# uncentred design matrix $\mathbf{A} = [\mathbf{1},\; \mathbf{x}]$ has Fisher
# information matrix and inverse covariance
#
# $$ \mathbf{C}_{ab} = \sigma^2 (\mathbf{A}^{\mathsf{T}}\mathbf{A})^{-1} = \sigma^2 \begin{pmatrix} \dfrac{1}{N} + \dfrac{\bar{x}^2}{S_{xx}} & -\dfrac{\bar{x}}{S_{xx}} \\[8pt] -\dfrac{\bar{x}}{S_{xx}} & \dfrac{1}{S_{xx}} \end{pmatrix} , \qquad \rho_{ab} = -\frac{\bar{x}}{\sqrt{S_{xx}/N + \bar{x}^2}} . $$
#
# Because our temperatures span $300\text{–}350\ \mathrm{K}$, the spread
# $\sqrt{S_{xx}/N} \approx 1.66\times 10^{-4}\ \mathrm{K^{-1}}$ is only $5.3\,\%$
# of $\bar{x} \approx 3.10\times 10^{-3}\ \mathrm{K^{-1}}$, forcing
# $\rho_{ab} = -0.9986$ [hence $\rho(E_\mathrm{a}, \ln A) = +0.9986$]. When
# predicting $\ln k^{\ast} = a + b x^{\ast}$ at $x^{\ast} = 1/T^{\ast}$,
# substituting $\mathbf{C}_{ab}$ into
# $u^2(\ln k^{\ast}) = C_{aa} + 2 x^{\ast} C_{ab} + (x^{\ast})^2 C_{bb}$
# produces an exact algebraic cancellation of $\bar{x}^2 / S_{xx}$:
#
# $$ u^2(\ln k^{\ast}) = \sigma^2\left[\frac{1}{N} + \frac{(x^{\ast} - \bar{x})^2}{S_{xx}}\right] , $$
#
# which is identical to the variance obtained directly from the diagonal
# covariance $\mathbf{C}_{\mathrm{c}} = \sigma^2\,\operatorname{diag}(1/N,\; 1/S_{xx})$
# of the centred design matrix $\mathbf{A}_{\mathrm{c}} = [\mathbf{1},\; \mathbf{x} - \bar{x}\mathbf{1}]$.
#
# > **Numerical Watch-Outs:**
# > - **Conditioning of uncentred normal equations:** Forming
# >   $\mathbf{A}^{\mathsf{T}}\mathbf{A}$ directly in uncentred $1/T$ coordinates
# >   squares the design condition number $(\kappa(\mathbf{A}^{\mathsf{T}}\mathbf{A}) = \kappa(\mathbf{A})^2 \sim 10^6)$.
# >   Solving via thin SVD (as in `ep.linear_fit`) or centring $x - \bar{x}$
# >   preserves full floating-point precision.
# > - **Severe overestimation when $C_{ab}$ is omitted:** At $x^{\ast} \approx \bar{x}$,
# >   $C_{aa} \approx \sigma^2 \bar{x}^2 / S_{xx}$ and $(x^{\ast})^2 C_{bb} \approx \sigma^2 \bar{x}^2 / S_{xx}$
# >   are each $(3.10 / 0.166)^2 \approx 350$ times larger than $\sigma^2 / N$,
# >   and $2 x^{\ast} C_{ab} \approx -2\sigma^2 \bar{x}^2 / S_{xx}$ cancels
# >   $99.86\,\%$ of their sum.
# %%
x = 1.0 / T
y_lnk = np.log(k)
x_bar = float(x.mean())
Sxx = float(np.sum((x - x_bar) ** 2))

# From-scratch analytical uncentred and centred covariance matrices
cov_uncentred_exact = (rel_k**2) * np.array([
    [1.0 / x.size + x_bar**2 / Sxx, -x_bar / Sxx],
    [-x_bar / Sxx, 1.0 / Sxx],
])
cov_centred_exact = (rel_k**2) * np.diag([1.0 / x.size, 1.0 / Sxx])
A_uncentred = np.column_stack([np.ones_like(x), x])
A_centred = np.column_stack([np.ones_like(x), x - x_bar])

print(f"Condition number kappa(A)         : uncentred {np.linalg.cond(A_uncentred):.1f}, "
      f"centred {np.linalg.cond(A_centred):.1f} (after column scaling: 1.0)")
print(f"Analytical parameter correlation  : rho_ab = {cov_uncentred_exact[0, 1] / np.sqrt(cov_uncentred_exact[0, 0] * cov_uncentred_exact[1, 1]):+.6f}")

# %% [markdown]
# ## Step 1. Linear form and weights
#
# Rate constants spanning nearly two decades with a constant *relative*
# uncertainty $\sigma_{\mathrm{rel}} = 0.05$ yield constant uncertainty
# $u(\ln k) = 0.05$ on the logarithmic scale (Section 13.4). Had the *absolute*
# uncertainty $u(k)$ been constant instead, the weights $w_i = (k_i / u(k))^2$
# would vary across four orders of magnitude.
# %%
fit = ep.linear_fit(x, y_lnk, sigma=rel_k)
print(fit)

Ea, u_Ea = -R * fit.slope, R * fit.u_slope
lnA, u_lnA = fit.intercept, fit.u_intercept
print("\nEa   =", ep.format_result(Ea / 1e3, u_Ea / 1e3, "kJ/mol"), f"   (true {Ea_true / 1e3})")
print("ln A =", ep.format_result(lnA, u_lnA), f"         (true {np.log(A_true):.2f})")

assert np.allclose(fit.cov, cov_uncentred_exact, rtol=1e-12)
assert abs(Ea - Ea_true) < 2.0 * u_Ea

# %% [markdown]
# ## Step 2. Why $A$ is so poorly known
#
# The activation energy is determined to $1.2\,\%$. By contrast, an uncertainty
# of $0.38$ in $\ln A$ corresponds to a multiplicative factor of
# $e^{0.38} \approx 1.47$ in $A$.
#
# The reason is geometric. The intercept is the height of the line at $1/T = 0$
# (infinite temperature). The measurements occupy
# $1/T \in [2.86, 3.33]\times 10^{-3}\ \mathrm{K^{-1}}$, so the intercept lies
# six full data-widths away from the nearest point. Any slight tilt of the
# fitted slope pivots around $(\bar{x}, \overline{\ln k})$ and swings $\ln A$
# widely, producing $\rho(E_\mathrm{a}, \ln A) = +0.9986$.
#
# ### Reporting $A$
#
# Because $\ln A$ has a normal sampling distribution, $A = \exp(\ln A)$ is
# log-normal (Section 12.3). Linear propagation $u_A = A\,u_{\ln A}$ gives a
# symmetric interval that misrepresents the skewed tail; a multiplicative factor
# interval $[A / f,\; A \times f]$ with $f = \exp(u_{\ln A})$ is exact.
# %%
A = float(np.exp(lnA))
factor = float(np.exp(u_lnA))
print(f"A = {A:.2e} 1/s, uncertain by a factor of {factor:.2f}")
print(f"    68 % interval: {A / factor:.2e} to {A * factor:.2e} 1/s   (true {A_true:.1e})")

# %% [markdown]
# ## Step 3. Predicting a rate constant
#
# To predict $k$ at a target temperature $T^{\ast}$ $(x^{\ast} = 1/T^{\ast})$:
#
# $$ \ln k^{\ast} = a + b\,x^{\ast} , \qquad u^2(\ln k^{\ast}) = u_a^2 + (x^{\ast})^2 u_b^2 + 2 x^{\ast} u_{ab} . $$
#
# The first two terms are each large, and the negative cross-term $2 x^{\ast} u_{ab}$
# cancels almost all of their sum. Dropping it overestimates $u(k)$ by more
# than an order of magnitude.
# %%
def u_lnk(T_star, with_cov=True):
    xs = 1.0 / np.asarray(T_star, dtype=float)
    C = fit.cov
    var = C[0, 0] + xs**2 * C[1, 1] + (2 * xs * C[0, 1] if with_cov else 0.0)
    return np.sqrt(var)


print("   T (K)    k predicted (1/s)   rel. u with covariance   rel. u without")
for Ts in (250, 300, 325, 350, 400):
    ks = float(np.exp(fit.predict(1 / Ts)[0]))
    print(f"   {Ts}       {ks:.3e}            {float(u_lnk(Ts)):7.1%}               {float(u_lnk(Ts, False)):6.0%}")

ratio_325 = float(u_lnk(325.0, False) / u_lnk(325.0, True))
assert ratio_325 > 25.0
assert float(u_lnk(325.0, True)) < rel_k

# %% [markdown]
# At $325\ \mathrm{K}$, near the centre of the measurements, $k$ is known to
# $2.0\,\%$ — more precise than any single data point $(5.0\,\%)$ because six
# points have been pooled. Omitting $u_{ab}$ inflates the claimed uncertainty to
# $54\,\%$, more than twenty-five times too large. Literature tables that print
# only $E_\mathrm{a} \pm u_{E}$ and $\ln A \pm u_{\ln A}$ without $T_{\mathrm{ref}}$
# or $u_{ab}$ discard most of the experimental precision.
#
# ## Step 4. An orthogonal reference-temperature parametrisation
#
# Measuring $1/T$ relative to $1/T_{\mathrm{ref}} = \bar{x}$ (Section 13.3)
# diagonalises the covariance matrix so $(k_{\mathrm{ref}}, E_\mathrm{a})$ have
# zero correlation and propagate by ordinary quadrature.
# %%
T_ref = float(1.0 / x_bar)
fit_c = ep.linear_fit(x - x_bar, y_lnk, sigma=rel_k)
k_ref, rel_k_ref = float(np.exp(fit_c.intercept)), fit_c.u_intercept
print(f"T_ref = {T_ref:.1f} K")
print(f"k_ref = {k_ref:.3e} 1/s  with relative uncertainty {rel_k_ref:.1%}")
print("Ea    =", ep.format_result(-R * fit_c.slope / 1e3, R * fit_c.u_slope / 1e3, "kJ/mol"))
print(f"correlation of the two parameters: {fit_c.correlation:+.3f}")

# Prediction at 400 K from the two uncorrelated parameters
lnk400, u400 = ep.propagate(
    lambda lk, Ea_: lk - Ea_ / R * (1 / 400 - 1 / T_ref),
    [fit_c.intercept, -R * fit_c.slope],
    [fit_c.u_intercept, R * fit_c.u_slope],
)
print(f"\nk(400 K) = {np.exp(lnk400):.3e} 1/s, relative uncertainty {u400:.1%}  (no covariance needed)")

assert abs(fit_c.correlation) < 1e-14
assert np.allclose(fit_c.cov, cov_centred_exact, rtol=1e-12)
assert np.isclose(u400, float(u_lnk(400.0, True)), rtol=1e-10)

# %% [markdown]
# ## Step 5. The joint distribution and the kinetic compensation artefact
#
# Repeating the simulated experiment $2000$ times reveals the joint sampling
# distribution of $(E_\mathrm{a}, \ln A)$ directly.
# %%
n_rep = 2000
par = np.empty((n_rep, 2))
for i in range(n_rep):
    f_i = ep.linear_fit(x, np.log(experiment()), sigma=rel_k)
    par[i] = -R * f_i.slope / 1e3, f_i.intercept           # Ea (kJ/mol), ln A

emp_corr = float(np.corrcoef(par.T)[0, 1])
slope_c = float(np.polyfit(par[:, 0], par[:, 1], 1)[0])
exact_comp_slope = float(1e3 / (R * T_ref))

print(f"scatter of Ea  : {par[:, 0].std(ddof=1):.2f} kJ/mol   (quoted by the single fit: {u_Ea / 1e3:.2f})")
print(f"scatter of ln A: {par[:, 1].std(ddof=1):.3f}          (quoted by the single fit: {u_lnA:.3f})")
print(f"correlation    : {emp_corr:+.4f}")
print(f"slope of ln A against Ea: {slope_c:.4f} mol/kJ;  1/(R T_ref) = {exact_comp_slope:.4f} mol/kJ")

assert emp_corr > 0.997
assert np.isclose(slope_c, exact_comp_slope, rtol=0.01)

# %%
fig, axes = ep.figure(2, 2)

ax = axes[0, 0]
Tg = np.linspace(255, 420, 200)
yg, ug = fit.predict(1 / Tg)
ax.errorbar(1e3 / T, y_lnk, yerr=rel_k, fmt="o", color=ep.COLORS["cobalt"], label="data")
ax.plot(1e3 / Tg, yg, color=ep.COLORS["crimson"], lw=1.4, label="linear fit")
ax.fill_between(1e3 / Tg, yg - 2 * ug, yg + 2 * ug, color=ep.COLORS["crimson"], alpha=0.22,
                label=r"$\pm 2u$ band")
ax.set_xlabel(r"$1000/T$ (K$^{-1}$)")
ax.set_ylabel(r"$\ln(k / \mathrm{s^{-1}})$")
ax.legend(loc="lower left", fontsize=8.5)
ep.panel_label(ax, "(a)", x=0.88, y=0.94)

ax = axes[0, 1]
ax.plot(par[:, 0], par[:, 1], ".", ms=2.5, color="0.60", label="2000 experiments")
ee = np.linspace(75.5, 84.5, 20)
ax.plot(ee, np.log(A_true) + (ee - Ea_true / 1e3) * 1e3 / (R * T_ref), "-",
        color=ep.COLORS["crimson"], lw=1.3, label=r"slope $1/(R T_{\mathrm{ref}})$")
ax.errorbar(Ea_true / 1e3, np.log(A_true), xerr=u_Ea / 1e3, yerr=u_lnA, fmt="none", color="k",
            lw=1.3, zorder=5, label=r"$\pm u_{E}$, $\pm u_{\ln A}$ alone")
ax.set_xlabel(r"$E_\mathrm{a}$ (kJ mol$^{-1}$)")
ax.set_ylabel(r"$\ln(A / \mathrm{s^{-1}})$")
ax.legend(loc="upper left", fontsize=8.0)
ep.panel_label(ax, "(b)", x=0.88, y=0.14)

ax = axes[1, 0]
Tg2 = np.linspace(240, 420, 200)
ax.semilogy(Tg2, u_lnk(Tg2) * 100, color=ep.COLORS["cobalt"], label="with covariance")
ax.semilogy(Tg2, u_lnk(Tg2, False) * 100, "--", color=ep.COLORS["crimson"], label="covariance ignored")
ax.axvspan(T.min(), T.max(), color="0.90", zorder=0, label="measured $T$ range")
ax.axhline(rel_k * 100, color="k", ls=":", lw=1.0)
ax.text(244, 4.1, "one measurement (5 %)", fontsize=8.0, va="top", color="0.2")
ax.set_xlim(240, 420)
ax.set_ylim(1.2, 320)
ax.set_xlabel("temperature $T$ (K)")
ax.set_ylabel("relative uncertainty of predicted $k$ (%)")
ax.legend(loc="upper right", fontsize=8.0)
ep.panel_label(ax, "(c)", x=0.04, y=0.94)

ax = axes[1, 1]
A_rep = np.exp(par[:, 1]) / 1e11
ax.hist(A_rep, bins=np.linspace(0, 4, 61), density=True, color=ep.COLORS["sky"], alpha=0.75,
        label="2000 experiments")
g_grid = np.linspace(0.01, 4, 400)
s_ln = float(par[:, 1].std(ddof=1))
ax.plot(g_grid, np.exp(-0.5 * (np.log(g_grid) / s_ln)**2) / (g_grid * s_ln * np.sqrt(2 * np.pi)),
        color=ep.COLORS["cobalt"], label="log-normal")
ax.plot(g_grid, np.exp(-0.5 * ((g_grid - 1) / s_ln)**2) / (s_ln * np.sqrt(2 * np.pi)),
        "--", color=ep.COLORS["crimson"], label="linear propagation")
ax.set_xlim(0, 4.0)
ax.set_ylim(0, 1.35)
ax.set_xlabel(r"$A$ ($10^{11}$ s$^{-1}$)")
ax.set_ylabel(r"probability density ($10^{-11}$ s)")
ax.legend(loc="upper right", fontsize=8.0)
ep.panel_label(ax, "(d)", x=0.88, y=0.55)
plt.show()

# %% [markdown]
# ### How to Read the Figures
#
# * **Panel (a)** displays the linearised Arrhenius data $\ln k$ versus
#   $1000/T$ (cobalt circles, $\pm 0.05$ error bars) together with the weighted
#   fit (crimson line) and its $\pm 2 u(\ln k^{\ast})$ confidence band, which
#   pinches to a waist at $1000 / T_{\mathrm{ref}}$ and flares outside the
#   sampled window.
# * **Panel (b)** plots the $2000$ Monte Carlo parameter pairs
#   $(E_\mathrm{a}, \ln A)$ (grey dots). Because every fitted line passes close
#   to $(\bar{x}, \overline{\ln k})$, the cloud collapses onto a thin needle of
#   analytical slope $1 / (R T_{\mathrm{ref}})$ (crimson line), whereas the
#   marginal error cross $\pm u_{E}, \pm u_{\ln A}$ (black cross) spans an
#   almost empty bounding rectangle.
# * **Panel (c)** plots the relative prediction uncertainty $u(k^{\ast})/k^{\ast}$
#   on a logarithmic scale across $240\text{–}420\ \mathrm{K}$. Retaining
#   $C_{ab}$ (cobalt curve) brings the uncertainty down to $2.0\,\%$ inside the
#   measured grey band—well below a single $5\,\%$ measurement (dotted line)—whereas
#   ignoring $C_{ab}$ (crimson dashed curve) yields $46\,\%$ to $67\,\%$
#   everywhere.
# * **Panel (d)** compares the empirical histogram of $A = \exp(\ln A)$ across
#   the $2000$ replications against the exact log-normal density (cobalt solid
#   curve) and the symmetric normal approximation from linear propagation
#   (crimson dashed curve), showing the pronounced right tail of $A$.
#
# ### A warning about kinetic compensation plots
#
# If the $2000$ points of Panel (b) were measurements on $2000$ chemically
# similar catalysts or solvents studied over the same temperature bath
# $300\text{–}350\ \mathrm{K}$, plotting $\ln A$ against $E_\mathrm{a}$ would
# display a tight linear trend with apparent "isokinetic temperature"
# $T_{\mathrm{iso}} = T_{\mathrm{ref}}$. As Krug, Hunter and Grieger (1976)
# demonstrated, estimation covariance alone produces that line whenever
# $T_{\mathrm{iso}} \approx T_{\mathrm{ref}}$; a genuine physical compensation
# effect must be tested in the orthogonal plane $(E_\mathrm{a}, \ln k_{\mathrm{ref}})$.
#
# ## Summary and Self-Check Questions
#
# * Under constant relative rate-constant uncertainty $u(k)/k$, fit $\ln k$
#   against $1/T$ with uniform weights $\sigma = u(k)/k$.
# * $E_\mathrm{a}$ is determined by the local slope and is well constrained;
#   $\ln A$ is a six-interval extrapolation to $1/T = 0$ and should be reported
#   multiplicatively on $A$ or replaced by $k_{\mathrm{ref}}$ at $T_{\mathrm{ref}}$.
# * Because $\rho(E_\mathrm{a}, \ln A) \approx +0.999$, propagating $E_\mathrm{a}$
#   and $\ln A$ without their covariance overstates $u(k)$ by a factor exceeding
#   $25$ inside the measured temperature window.
# * Centring reciprocal temperature at $1/T_{\mathrm{ref}} = \overline{1/T}$
#   renders $\ln k_{\mathrm{ref}}$ and $E_\mathrm{a}$ uncorrelated.
#
# > **Self-Check Question 1:** Why is the correlation between slope $b = -E_\mathrm{a}/R$
# > and intercept $a = \ln A$ *negative* $(\rho_{ab} = -0.999)$, whereas the
# > correlation between $E_\mathrm{a}$ and $\ln A$ is *positive* $(+0.999)$?
# >
# > *Answer:* Because $x = 1/T > 0$, tilting the line to a *more negative* slope
# > $b$ around the pivot $(\bar{x}, \bar{y})$ raises the intercept $a$ at
# > $x = 0$, giving $\rho_{ab} < 0$. Since $E_\mathrm{a} = -R b$ reverses the
# > sign of $b$, a steeper negative slope corresponds to a *larger* positive
# > $E_\mathrm{a}$ paired with a *larger* $\ln A$, making
# > $\rho(E_\mathrm{a}, \ln A) = -\rho_{ab} = +0.999$.
#
# > **Self-Check Question 2:** At what temperature $T^{\ast}$ is the predicted
# > $\ln k(T^{\ast})$ most precise, and why is it slightly lower than the
# > arithmetic mean of the experimental temperatures?
# >
# > *Answer:* Prediction variance $\sigma^2 [1/N + (1/T^{\ast} - \overline{1/T})^2 / S_{xx}]$
# > reaches its minimum $\sigma^2 / N$ at $T^{\ast} = T_{\mathrm{ref}} = (\overline{1/T})^{-1}$,
# > the *harmonic* mean $(322.2\ \mathrm{K})$, which by Jensen's inequality is
# > strictly smaller than the arithmetic mean $(325.0\ \mathrm{K})$.
#
# ## References
#
# * P. R. Bevington and D. K. Robinson, *Data Reduction and Error Analysis for
#   the Physical Sciences*, 3rd ed. (McGraw-Hill, 2003), Chapter 6.
# * R. R. Krug, W. G. Hunter and R. A. Grieger, "Enthalpy-entropy compensation.
#   1. Some fundamental statistical problems associated with the analysis of
#   van't Hoff and Arrhenius data", *J. Phys. Chem.* **80**, 2335 (1976).
# * M. Rouaud, *Probability, Statistics and Estimation: Propagation of
#   Uncertainties in Experimental Measurement* (2017), Chapter II.C.
# * J. R. Taylor, *An Introduction to Error Analysis*, 2nd ed. (University
#   Science Books, 1997), Section 8.6.
#
# ## Exercises
#
# [Worked Solutions →](../../solutions/22_solutions.ipynb)
#
# 1. **Halving the reciprocal-temperature lever arm.** Repeat the six-point
#    Arrhenius design over half the temperature span [$300\ \mathrm{K}$ to
#    $325\ \mathrm{K}$, six equally spaced temperatures, $5\,\%$ relative noise
#    on $k$]. Compute the exact ratio of $u(E_\mathrm{a})$, $u(\ln A)$, and
#    $u(\ln k)$ at the midpoint $312.5\ \mathrm{K}$ relative to the
#    $300\text{–}350\ \mathrm{K}$ design, and explain which of the three
#    remains nearly unchanged without running a simulation.
# 2. **Uncertainty of a rate-constant ratio.** Derive and compute the relative
#    uncertainty of the ratio $r = k(350\ \mathrm{K}) / k(300\ \mathrm{K})$ from
#    the Chapter 22 fit, both analytically and via `ep.propagate` with
#    `cov = fit.cov`. Show why $r$ depends exclusively on $E_\mathrm{a}$ and is
#    completely independent of $\ln A$.
# 3. **Homoscedastic additive noise on $k(T)$ instead of multiplicative noise.**
#    Suppose an absorbance-rate detector has constant *absolute* noise
#    $\sigma_k = 0.05\,k_{\mathrm{true}}(350\ \mathrm{K})$ at all six
#    temperatures $300\text{–}350\ \mathrm{K}$. Over $1500$ Monte Carlo
#    replications, compare the bias, empirical scatter, and $68.3\,\%$ coverage
#    of $E_\mathrm{a}$ across three estimators: (a) unweighted OLS on $\ln k$,
#    (b) weighted WLS on $\ln k$ with $\sigma_{\ln k, i} = \sigma_k / k_i$, and
#    (c) direct nonlinear least squares on $k(T)$ via `ep.nonlinear_fit`.
# 4. **Eyring transition-state equation and $\Delta H^\ddagger$ – $\Delta S^\ddagger$
#    correlation.** Fit the Chapter 22 dataset to the Eyring equation,
#    $k = (k_{\mathrm{B}} T / h)\,\exp(\Delta S^\ddagger / R)\,\exp(-\Delta H^\ddagger / (RT))$,
#    by linearising $\ln(k / T)$ against $1/T$ [using CODATA constants
#    $k_{\mathrm{B}} = 1.380649\times 10^{-23}\ \mathrm{J\,K^{-1}}$ and
#    $h = 6.62607015\times 10^{-34}\ \mathrm{J\,s}$]. Extract
#    $\Delta H^\ddagger$, $\Delta S^\ddagger$, their correlation coefficient,
#    and verify the exact relation $E_\mathrm{a} - \Delta H^\ddagger \approx R T_{\mathrm{ref}}$.
# %% [markdown]
# * * *
#
# **Previous:** [21. Chemical engineering: viscosity from a falling sphere](21_falling_sphere_viscosity.ipynb) &nbsp;·&nbsp; **Next:** [23. Molecular simulation: pressure and diffusion in a Lennard-Jones liquid](23_md_lennard_jones.ipynb)
