# %% [markdown]
# # Chapter 12 — Worked Solutions: Covariance and the limits of linearisation
#
# [← Back to Chapter 12](../notebooks/part3_data_analysis/12_covariance_and_limits_of_linearisation.ipynb)
#
# Complete analytical derivations, executable verification code, quantitative
# `assert` checks, and diagnostic figures for all four exercises in Chapter 12.

# %%
if (_ip := sys.modules.get("IPython")) is not None and (_sh := _ip.get_ipython()) is not None:
    _sh.run_line_magic("matplotlib", "inline")
    ep.use_style()

rng = np.random.default_rng(1012)

# %% [markdown]
# ## Exercise 12.1 — Shared balance calibration in mass sums and differences
#
# **Problem.** Two masses $(m_1 = 25.00\,\mathrm{g},\ m_2 = 15.00\,\mathrm{g})$
# are weighed on the same balance with common calibration uncertainty
# $b_{\mathrm{sys}} = 0.030\,\mathrm{g}$ and independent repeatability
# $s = 0.010\,\mathrm{g}$. Find $\mathsf{C}_m$, $\rho$, $u(m_1 + m_2)$, and
# $u(m_1 - m_2)$.
#
# **Derivation.** Writing $\delta m_i = \varepsilon_i + \beta$ with independent
# $\operatorname{var}(\varepsilon_i) = s^2$ and shared
# $\operatorname{var}(\beta) = b_{\mathrm{sys}}^2$ gives
#
# $$ u_1^2 = u_2^2 = s^2 + b_{\mathrm{sys}}^2 = 0.0010\,\mathrm{g^2} \implies u_i = 0.03162\,\mathrm{g}, $$
# $$ u_{12} = b_{\mathrm{sys}}^2 = 0.0009\,\mathrm{g^2}, \qquad
#    \rho = \frac{b_{\mathrm{sys}}^2}{s^2 + b_{\mathrm{sys}}^2} = \frac{9}{10} = +0.900 . $$
#
# Propagating $m_1 + m_2$ and $m_1 - m_2$:
#
# $$ u(m_1 + m_2) = \sqrt{2s^2 + 4b_{\mathrm{sys}}^2} = \sqrt{0.0038} = 0.06164\,\mathrm{g}, $$
# $$ u(m_1 - m_2) = \sqrt{2s^2} = \sqrt{0.0002} = 0.01414\,\mathrm{g} . $$

# %%
s_rep, b_cal = 0.010, 0.030  # g
C_mass = np.array([[s_rep**2 + b_cal**2, b_cal**2], [b_cal**2, s_rep**2 + b_cal**2]])
rho_mass = C_mass[0, 1] / C_mass[0, 0]

_, u_sum_cov = ep.propagate(lambda m1, m2: m1 + m2, [25.0, 15.0], cov=C_mass)
_, u_dif_cov = ep.propagate(lambda m1, m2: m1 - m2, [25.0, 15.0], cov=C_mass)

# Equivalent 3-input independent formulation (m1_ind, m2_ind, beta_cal)
_, u_sum_3in = ep.propagate(lambda e1, e2, b_s: (e1 + b_s) + (e2 + b_s), [25.0, 15.0, 0.0], [s_rep, s_rep, b_cal])
_, u_dif_3in = ep.propagate(lambda e1, e2, b_s: (e1 + b_s) - (e2 + b_s), [25.0, 15.0, 0.0], [s_rep, s_rep, b_cal])

print(f"Correlation rho = {rho_mass:+.3f}")
print(f"u(m1 + m2) = {u_sum_cov:.5f} g  (3-input check: {u_sum_3in:.5f} g)")
print(f"u(m1 - m2) = {u_dif_cov:.5f} g  (3-input check: {u_dif_3in:.5f} g)")

assert np.isclose(rho_mass, 0.90, rtol=1e-12)
assert np.isclose(u_sum_cov, np.sqrt(2.0 * s_rep**2 + 4.0 * b_cal**2), rtol=1e-12)
assert np.isclose(u_dif_cov, np.sqrt(2.0 * s_rep**2), rtol=1e-12)
assert np.isclose(u_sum_cov, u_sum_3in, rtol=1e-12)
assert np.isclose(u_dif_cov, u_dif_3in, rtol=1e-12)

# %% [markdown]
# ## Exercise 12.2 — Second-order variance correction for $f(x) = x^2$
#
# **Problem.** Derive $\operatorname{var}(y) \approx f'^2 u^2 + \frac{1}{2}f''^2 u^4$
# for Gaussian $\delta x \sim \mathcal{N}(0, u^2)$ and verify it by Monte Carlo
# for $f(x) = x^2$ at $x_0 = 1.0$, $u = 0.3$.
#
# **Derivation.** Expand $\Delta y = y - \langle y\rangle$: since
# $y = f_0 + f'\delta x + \frac{1}{2}f''\delta x^2$ (exact for a quadratic, as
# $f^{(k)} \equiv 0$ for all $k \ge 3$ terms) and $\langle y\rangle = f_0 + \frac{1}{2}f'' u^2$,
# subtracting gives $\Delta y = f'\delta x + \frac{1}{2}f''(\delta x^2 - u^2)$.
# Squaring and taking expectations with $\langle\delta x^3\rangle = 0$ and
# $\langle(\delta x^2 - u^2)^2\rangle = \langle\delta x^4\rangle - u^4 = 3u^4 - u^4 = 2u^4$:
#
# $$ \operatorname{var}(y) = (f')^2 u^2 + \frac{1}{4}(f'')^2 (2u^4)
#    = (f')^2 u^2 + \frac{1}{2}(f'')^2 u^4 . $$
#
# For $f(x) = x^2$ at $x_0 = 1.0, u = 0.3$, $f'(1) = 2$ and $f''(1) = 2$, so
# $\langle y\rangle = 1 + 0.09 = 1.0900$ and
# $\operatorname{var}(y) = 4(0.09) + 2(0.0081) = 0.3762$ (giving $\operatorname{std}(y) = 0.61335$ exactly,
# versus linear $u_y = 0.6000$ estimate).

# %%
x0_q, u_q = 1.0, 0.3
y_q_mc = ep.monte_carlo(lambda x: x**2, [x0_q], [u_q], n=500_000, rng=rng)
_, u_q_lin = ep.propagate(lambda x: x**2, [x0_q], [u_q])

mean_q_exact = x0_q**2 + u_q**2
var_q_exact = 4.0 * x0_q**2 * u_q**2 + 2.0 * u_q**4

print(f"Exact mean = {mean_q_exact:.4f}, MC mean = {y_q_mc.mean():.4f}")
print(f"Linear u_y = {u_q_lin:.5f}, 2nd-order exact std = {np.sqrt(var_q_exact):.5f}, MC std = {y_q_mc.std(ddof=1):.5f}")

assert abs(float(y_q_mc.mean()) - mean_q_exact) < 3e-3
assert abs(float(y_q_mc.var(ddof=1)) - var_q_exact) < 3e-3

# %% [markdown]
# ## Exercise 12.3 — Relative humidity from a single thermometer: covariance cancellation
#
# **Problem.** Relative humidity $\mathrm{RH} = 100\,p_{\mathrm{sat}}(T_d)/p_{\mathrm{sat}}(T_a)$
# is evaluated at $T_d = 12.0\,^{\circ}\mathrm{C}$ and $T_a = 20.0\,^{\circ}\mathrm{C}$
# read on the same thermometer (with $u_{\mathrm{cal}} = 0.50\,\mathrm{K}$ shared,
# $u_{\mathrm{rand}} = 0.10\,\mathrm{K}$ independent), using
# $p_{\mathrm{sat}}(T) = 0.61094\exp[17.625\,T/(T + 243.04)]\,\mathrm{kPa}$.
# Argue why calibration error matters far less than random error and verify
# quantitatively.
#
# **Derivation.** Taking logarithms, $\ln(\mathrm{RH}/100) = \ln p_{\mathrm{sat}}(T_d) - \ln p_{\mathrm{sat}}(T_a)$.
# Define $\alpha(T) = \mathrm{d}\ln p_{\mathrm{sat}} / \mathrm{d}T = 17.625 \times 243.04 / (T + 243.04)^2$
# (giving $\approx 0.0658\,\mathrm{K}^{-1}$ at $12\,^{\circ}\mathrm{C}$ and
# $0.0619\,\mathrm{K}^{-1}$ at $20\,^{\circ}\mathrm{C}$ respectively). Under fluctuations
# $\delta T_d = \varepsilon_d + \beta$ and $\delta T_a = \varepsilon_a + \beta$,
#
# $$ \frac{\delta\mathrm{RH}}{\mathrm{RH}} \approx \alpha(T_d)\,\varepsilon_d - \alpha(T_a)\,\varepsilon_a + \bigl[\alpha(T_d) - \alpha(T_a)\bigr]\beta . $$
#
# Because $\alpha(T)$ varies slowly with temperature, the shared calibration
# offset $\beta$ multiplies the small *difference* of slopes
# $\alpha(T_d) - \alpha(T_a) \approx 0.0039\,\mathrm{K}^{-1}$ (more than $15\times$
# smaller than $\alpha$ itself), cancelling over $94\,\%$ of $\beta$, whereas
# independent random errors $\varepsilon_d, \varepsilon_a$ add in quadrature
# with full weight $\sqrt{\alpha(T_d)^2 + \alpha(T_a)^2} \approx 0.090\,\mathrm{K}^{-1}$.

# %%
def p_sat_magnus(T_c):
    return 0.61094 * np.exp(17.625 * T_c / (T_c + 243.04))


def rh_from_2T(Td, Ta):
    return 100.0 * p_sat_magnus(Td) / p_sat_magnus(Ta)


def rh_from_3in(ed, ea, beta_cal):
    return rh_from_2T(12.0 + ed + beta_cal, 20.0 + ea + beta_cal)


Td0, Ta0 = 12.0, 20.0
u_cal, u_rand = 0.50, 0.10
C_T = np.array([[u_rand**2 + u_cal**2, u_cal**2], [u_cal**2, u_rand**2 + u_cal**2]])

rh_val, u_rh_corr = ep.propagate(rh_from_2T, [Td0, Ta0], cov=C_T)
_, u_rh_nocov = ep.propagate(rh_from_2T, [Td0, Ta0], u=np.sqrt(np.diag(C_T)))
rows_rh, _, u_rh_3in = ep.budget(rh_from_3in, [0.0, 0.0, 0.0], [u_rand, u_rand, u_cal], names=["rand_Td", "rand_Ta", "shared_cal"])
rh_mc = ep.monte_carlo(rh_from_2T, [Td0, Ta0], cov=C_T, n=400_000, rng=rng)

print(f"RH = {rh_val:.2f} %")
print(f"  u(RH) with shared-thermometer covariance : {u_rh_corr:.3f} % RH (MC std: {rh_mc.std(ddof=1):.3f} % RH)")
print(f"  u(RH) ignoring covariance (2 thermometers): {u_rh_nocov:.3f} % RH")
print("\nVariance budget separating random vs shared calibration error:")
print(ep.format_budget(rows_rh, rh_val, u_rh_3in))

cal_share = rows_rh[2]["variance_fraction"]
assert np.isclose(u_rh_corr, u_rh_3in, rtol=1e-10)
assert abs(float(rh_mc.std(ddof=1)) - u_rh_corr) / u_rh_corr < 0.015
assert cal_share < 0.06  # 0.50 K shared calibration contributes < 6% of total RH variance
assert u_rh_nocov > 4.9 * u_rh_corr

# %% [markdown]
# Even though $u_{\mathrm{cal}} = 0.50\,\mathrm{K}$ is $5\times$ larger than
# $u_{\mathrm{rand}} = 0.10\,\mathrm{K}$, the shared calibration offset accounts
# for only $4.4\,\%$ of the variance of $\mathrm{RH}$ (yielding $u(\mathrm{RH}) = 0.54\,\%\ \mathrm{RH}$,
# versus $2.73\,\%\ \mathrm{RH}$ if two independent uncalibrated thermometers
# had been used).
#
# ## Exercise 12.4 — Bounded uniform versus unbounded Gaussian denominator
#
# **Problem.** Replace the Gaussian denominator $b = 1.0 \pm 0.3$ in $y = a/b$
# $(a = 1.00 \pm 0.05)$ by a uniform distribution of identical standard
# deviation (`dist=["normal", "uniform"]`). Prove why the output variance is now
# finite and verify stability across $M \in \{10^4, 10^5, 10^6\}$.
#
# **Derivation.** A uniform distribution with mean $\mu_b = 1.0$ and standard
# deviation $u_b = 0.3$ has half-width $\Delta b = \sqrt{3}\,u_b = 0.5196$, so
# $b \in [0.4804,\ 1.5196]$ is bounded *strictly away from zero* $(1/b \le 2.082)$.
# Because $a$ and $1/b$ are independent and $1/b$ lies on a compact positive
# interval, all moments exist in closed form:
#
# $$ \langle b^{-1}\rangle = \frac{1}{2\Delta b}\ln\!\left(\frac{\mu_b + \Delta b}{\mu_b - \Delta b}\right) = 1.1079, \qquad
#    \langle b^{-2}\rangle = \frac{1}{\mu_b^2 - \Delta b^2} = 1.3699 , $$
#
# giving $\operatorname{var}(a/b) = (\mu_a^2 + u_a^2)\langle b^{-2}\rangle - \mu_a^2\langle b^{-1}\rangle^2 = 0.1459$
# $(\operatorname{std}(a/b) = 0.3820)$.

# %%
mu_a, u_a_r, mu_b, u_b_r = 1.00, 0.05, 1.00, 0.30
db = np.sqrt(3.0) * u_b_r
inv_b_mean = float(np.log((mu_b + db) / (mu_b - db)) / (2.0 * db))
inv_b2_mean = float(1.0 / (mu_b**2 - db**2))
exact_std_unif = float(np.sqrt((mu_a**2 + u_a_r**2) * inv_b2_mean - (mu_a * inv_b_mean) ** 2))

print(f"Uniform b support: [{mu_b - db:.4f}, {mu_b + db:.4f}] (strictly > 0)")
print(f"Exact analytical std(a / b) = {exact_std_unif:.4f}")
for M_test in (10_000, 100_000, 1_000_000):
    y_u = ep.monte_carlo(lambda a, b: a / b, [mu_a, mu_b], [u_a_r, u_b_r], n=M_test, dist=["normal", "uniform"], rng=rng)
    y_g = ep.monte_carlo(lambda a, b: a / b, [mu_a, mu_b], [u_a_r, u_b_r], n=M_test, dist=["normal", "normal"], rng=rng)
    print(f"  M = {M_test:9,d}: uniform-b std = {y_u.std(ddof=1):.4f}  |  Gaussian-b std = {y_g.std(ddof=1):7.2f}")

assert abs(float(y_u.std(ddof=1)) - exact_std_unif) < 3e-3

# %%
fig, axes = ep.figure(1, 2)

# (a) Exercise 12.3: u(RH) vs shared calibration error u_cal (single vs two thermometers)
ax = axes[0]
ucal_grid = np.linspace(0.0, 1.0, 100)
u_single, u_dual = [], []
for uc in ucal_grid:
    Ct = np.array([[u_rand**2 + uc**2, uc**2], [uc**2, u_rand**2 + uc**2]])
    u_single.append(ep.propagate(rh_from_2T, [Td0, Ta0], cov=Ct)[1])
    u_dual.append(ep.propagate(rh_from_2T, [Td0, Ta0], u=np.sqrt(np.diag(Ct)))[1])
ax.plot(ucal_grid, u_single, color=ep.COLORS["cobalt"], label="same thermometer (correlated)")
ax.plot(ucal_grid, u_dual, "--", color=ep.COLORS["crimson"], label="two thermometers (uncorrelated)")
ax.axvline(0.50, color="0.3", ls=":", lw=1.0)
ax.set_xlabel(r"calibration uncertainty $u_{\mathrm{cal}}$ (K)")
ax.set_ylabel("humidity uncertainty $u(\\mathrm{RH})$ (% RH)")
ax.legend(loc="upper left", fontsize=8.0)
ep.panel_label(ax, "(a)", x=0.88, y=0.14)

# (b) Exercise 12.4: Ratio a/b density for uniform vs Gaussian denominator
ax = axes[1]
bins_r = np.linspace(0.2, 3.2, 101)
ax.hist(y_g, bins=bins_r, density=True, histtype="step", lw=1.5, color=ep.COLORS["crimson"], label="Gaussian $b$ (infinite var.)")
ax.hist(y_u, bins=bins_r, density=True, color=ep.COLORS["sky"], edgecolor="none", label="uniform $b$ (bounded $> 0.48$)")
ax.axvline(mu_a * inv_b_mean, color=ep.COLORS["indigo"], ls="--", lw=1.1, label=f"uniform mean {mu_a * inv_b_mean:.2f}")
ax.set_xlabel("ratio $y = a/b$ (-)")
ax.set_ylabel("probability density (-)")
ax.legend(loc="upper right", fontsize=8.0)
ep.panel_label(ax, "(b)")
plt.show()

# %% [markdown]
# ### How to Read the Figure
#
# * **Panel `(a)` (Exercise 12.3 psychrometric covariance cancellation):** Using
#   a single thermometer cancels nearly all calibration offset between $T_d$ and
#   $T_a$, holding $u(\mathrm{RH})$ nearly flat even at $u_{\mathrm{cal}} = 1.0\,\mathrm{K}$,
#   whereas two independent thermometers see $u(\mathrm{RH})$ grow fivefold.
# * **Panel `(b)` (Exercise 12.4 compact denominator support):** Replacing
#   Gaussian $b$ with uniform $b \in [0.480, 1.520]$ truncates the upper ratio
#   tail near $1/0.480 \approx 2.08$, ensuring rapid convergence of all output
#   moments to $\operatorname{std}(a/b) = 0.382$.
#
# ***
#
# [← Chapter 11 Solutions](11_solutions.ipynb) &nbsp;·&nbsp; [Chapter 13 Solutions →](13_solutions.ipynb)
