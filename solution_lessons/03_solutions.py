# %% [markdown]
# # Chapter 3 — Worked Solutions: Propagation of uncertainty
#
# [← Back to Chapter 3](../notebooks/part1_measurement/03_propagation_of_uncertainty.ipynb)
#
# Complete analytical derivations, executable verification code and diagnostic
# figures for all four exercises in Chapter 3.

# %%
from scipy import stats

if (_ip := sys.modules.get("IPython")) is not None and (_sh := _ip.get_ipython()) is not None:
    _sh.run_line_magic("matplotlib", "inline")
    ep.use_style()

rng = np.random.default_rng(1003)

# %% [markdown]
# ## Exercise 3.1 — Gravitational acceleration from a simple pendulum
#
# **Problem.** From $T = 2\pi\sqrt{L / g}$ with $L = 0.750 \pm 0.002\ \text{m}$
# and $T = 1.738 \pm 0.004\ \text{s}$, compute $g = 4\pi^2 L / T^2$ and $u_g$
# analytically and with `ep.propagate` / `ep.budget`. Identify which input
# controls $u_g$.
#
# **Derivation.** Because $g = 4\pi^2 L^1 T^{-2}$ is a power-law monomial with
# exponents $+1$ and $-2$,
#
# $$ \left(\frac{u_g}{g}\right)^2 = \left(\frac{u_L}{L}\right)^2 + 4\left(\frac{u_T}{T}\right)^2 . $$
#
# Numerically, $u_L / L = 0.002 / 0.750 = 0.2667\ \%$ and
# $2\,u_T / T = 2 \times 0.004 / 1.738 = 0.4603\ \%$, giving
# $g = 9.8025\ \text{m s}^{-2}$, $u_g / g = 0.5320\ \%$, and
# $u_g = 0.0521\ \text{m s}^{-2}$ $(g = 9.803 \pm 0.052\ \text{m s}^{-2})$.
# Period $T$ accounts for $(0.4603 / 0.5320)^2 = 74.9\ \%$ of the output
# variance and should be improved first (for example by timing $20$ swings
# consecutively).

# %%
L_val, u_L = 0.750, 0.002
T_val, u_T = 1.738, 0.004


def pendulum_g(L_in: float, T_in: float) -> float:
    return 4.0 * np.pi**2 * L_in / (T_in**2)


g_hand = 4.0 * np.pi**2 * L_val / (T_val**2)
u_g_hand = float(g_hand * np.hypot(u_L / L_val, 2.0 * u_T / T_val))
rows_g, g_pkg, u_g_pkg = ep.budget(pendulum_g, [L_val, T_val], [u_L, u_T], names=["L (m)", "T (s)"])

print("reported g :", ep.format_result(g_pkg, u_g_pkg, "m/s^2"))
print(ep.format_budget(rows_g, g_pkg, u_g_pkg))

assert abs(g_hand - g_pkg) < 1e-14
assert abs(u_g_hand - u_g_pkg) / u_g_pkg < 1e-9
assert rows_g[1]["variance_fraction"] > 0.74

# %% [markdown]
# ## Exercise 3.2 — Resistance, electrical power and hidden covariance in $P = I^2 R$
#
# **Problem.** For $V = 5.02 \pm 0.02\ \text{V}$ and
# $I = 0.251 \pm 0.002\ \text{A}$, compute $R = V / I$ and $P = V I$ with
# standard uncertainties. Explain why substituting $R$ into $P = I^2 R$ as if
# $I$ and $R$ were independent gives the wrong $u_P$, and compare numerically.
#
# **Derivation.** From independent primary observables $(V, I)$:
#
# $$ R = \frac{V}{I} = 20.00\ \Omega, \qquad \frac{u_R}{R} = \sqrt{\left(\frac{u_V}{V}\right)^2 + \left(\frac{u_I}{I}\right)^2} = 0.891\ \% \implies u_R = 0.178\ \Omega , $$
#
# $$ P = V I = 1.2600\ \text{W}, \qquad \frac{u_P}{P} = \sqrt{\left(\frac{u_V}{V}\right)^2 + \left(\frac{u_I}{I}\right)^2} = 0.891\ \% \implies u_P = 0.0112\ \text{W} . $$
#
# Why does $P = I^2 R$ with "independent" $(I, R)$ fail? Because $R = V / I$
# was computed from the *same* current $I$: a $+1\ \%$ random fluctuation in
# $I$ simultaneously lowers $R = V / I$ by $-1\ \%$, so $(I, R)$ are negatively
# correlated with $\operatorname{cov}(I, R) = (\partial I / \partial I)(\partial R / \partial I)\,u_I^2 = -(V / I^2)\,u_I^2 = -(R / I)\,u_I^2$.
# Ignoring that negative covariance double-counts $u_I$:
#
# $$ \left(\frac{u_P^{\text{naive}}}{P}\right)^2 = 4\left(\frac{u_I}{I}\right)^2 + \left(\frac{u_R}{R}\right)^2 = \left(\frac{u_V}{V}\right)^2 + 5\left(\frac{u_I}{I}\right)^2 , $$
#
# overestimating $u_P$ by more than a factor of two (giving $0.0230\ \text{W}$ instead
# of $0.0112\ \text{W}$ true). Propagating the full $2 \times 2$ covariance matrix of
# $(I, R)$ into $P = I^2 R$ restores the exact primary value $0.0112\ \text{W}$.

# %%
V_val, u_V = 5.02, 0.02
I_val, u_I = 0.251, 0.002

R_val, u_R = ep.propagate(lambda v, i: v / i, [V_val, I_val], [u_V, u_I])
P_val, u_P = ep.propagate(lambda v, i: v * i, [V_val, I_val], [u_V, u_I])

# Naive uncorrelated propagation of P = I^2 * R
P_naive, u_P_naive = ep.propagate(lambda i, r: i**2 * r, [I_val, R_val], [u_I, u_R])

# Joint vector mapping (V, I) -> (I, R) followed by full covariance propagation into I^2 * R
IR_vec, cov_IR = ep.propagate(lambda v, i: np.array([i, v / i]), [V_val, I_val], [u_V, u_I])
P_cov, u_P_cov = ep.propagate(lambda i, r: i**2 * r, IR_vec, cov=cov_IR)

print("R =", ep.format_result(R_val, u_R, "ohm"))
print("P (direct V*I)             =", ep.format_result(P_val, u_P, "W"))
print("P (naive uncorrelated I^2R) =", ep.format_result(P_naive, u_P_naive, "W"), "  [wrong: ignores cov(I, R) < 0]")
print("P (correlated I^2R)         =", ep.format_result(P_cov, u_P_cov, "W"))

assert u_P_naive > 2.0 * u_P
assert abs(u_P_cov - u_P) / u_P < 1e-8

# %% [markdown]
# ## Exercise 3.3 — Uncertainty propagation from pH to $[\mathrm{H^+}]$
#
# **Problem.** Given $\text{pH} = -\log_{10}([\mathrm{H^+}] / c^\circ)$, prove
# that $u_{\text{pH}} = 0.02$ implies a $4.61\ \%$ relative uncertainty in
# concentration $[\mathrm{H^+}]$.
#
# **Derivation.** Inverting the definition gives
# $[\mathrm{H^+}] = c^\circ\,10^{-\text{pH}} = c^\circ\,\exp(-\text{pH}\ln 10)$.
# Differentiating with respect to $\text{pH}$,
#
# $$ \left|\frac{\mathrm{d}[\mathrm{H^+}]}{\mathrm{d}(\text{pH})}\right| = (\ln 10)\,[\mathrm{H^+}] \implies \frac{u_{[\mathrm{H^+]}}}{[\mathrm{H^+}]} = (\ln 10)\,u_{\text{pH}} . $$
#
# For $u_{\text{pH}} = 0.02$, $(\ln 10) \times 0.02 = 2.302585 \times 0.02 = 0.04605 = 4.61\ \%$,
# independent of the nominal pH value.

# %%
u_pH = 0.02
rel_exact_pH = float(np.log(10.0) * u_pH)

for pH_nom in (4.00, 7.40):
    c_H, u_c_H = ep.propagate(lambda ph: 10.0 ** (-ph), [pH_nom], [u_pH])
    rel_num = u_c_H / c_H
    print(f"pH = {pH_nom:4.2f}: [H+] = {ep.format_result(c_H, u_c_H, 'mol/L', sci=True)},  rel. u = {rel_num:.3%}")
    assert abs(rel_num - rel_exact_pH) < 1e-9

assert abs(rel_exact_pH - 0.0460517) < 1e-6

# %% [markdown]
# ## Exercise 3.4 — Breakdown of linearisation at $50\times$ input uncertainties
#
# **Problem.** Multiply $(u_m, u_d, u_h)$ of the metal cylinder in Section 3.4
# by $50$ and compare first-order GUM propagation against Monte Carlo sampling.
#
# **Analysis.** Multiplying the uncertainties by $50$ raises $u_d / d$ from
# $0.20\ \%$ to $10.0\ \%$ and $u_h / h$ from $0.14\ \%$ to $7.1\ \%$. Because
# $\rho(m, d, h) = 4m / (\pi d^2 h)$ is strictly convex in $d$ and $h$
# (since $\partial^2 (d^{-2}) / \partial d^2 = 6 d^{-4} > 0$ and
# $\partial^2 (h^{-1}) / \partial h^2 = 2 h^{-3} > 0$ everywhere), downward fluctuations
# in diameter inflate $\rho$ much more strongly than upward fluctuations
# depress it. By Jensen's inequality:
#
# 1. The distribution of $\rho$ becomes strongly **positively skewed**
#    (with $\gamma_1 \approx +1.06$, heavy upper tail).
# 2. The Monte Carlo expectation exceeds the nominal plug-in estimate by
#    $\langle\rho\rangle / \rho_0 \approx 1 + 3(u_d/d)^2 + (u_h/h)^2 \approx 1 + 0.030 + 0.005 = 1.035$
#    (a $+3.5\ \%$ upward curvature shift), whereas the Monte Carlo median stays
#    much closer to $\rho_0$.
# 3. The Monte Carlo standard deviation exceeds the linearised $u_\rho$ by
#    nearly $10\ \%$.

# %%
m0, d0, h0 = 23.45e-3, 9.98e-3, 35.10e-3
u_large = [50.0 * 0.01e-3, 50.0 * 0.02e-3, 50.0 * 0.05e-3]


def cyl_density(m_in, d_in, h_in):
    return 4.0 * m_in / (np.pi * d_in**2 * h_in)


rho_lin, u_rho_lin = ep.propagate(cyl_density, [m0, d0, h0], u_large)
samples_50x = ep.monte_carlo(cyl_density, [m0, d0, h0], u_large, n=250_000, rng=rng)
mc_50x = ep.summarize(samples_50x)
skew_50x = float(stats.skew(samples_50x))

# Second-order analytical mean bias check: E[rho]/rho0 ≈ 1 + 3*(u_d/d)^2 + (u_h/h)^2
bias_ratio_2nd = 1.0 + 3.0 * (u_large[1] / d0) ** 2 + (u_large[2] / h0) ** 2

print(f"GUM linearisation : rho = {rho_lin:.1f} +/- {u_rho_lin:.1f} kg/m^3")
print(
    f"Monte Carlo (50x) : mean = {mc_50x['mean']:.1f} (2nd-order theory {rho_lin * bias_ratio_2nd:.1f}), "
    f"median = {mc_50x['median']:.1f}, std = {mc_50x['std']:.1f} kg/m^3"
)
print(f"68.3% MC interval : [{mc_50x['low']:.1f}, {mc_50x['high']:.1f}] kg/m^3,  skewness = {skew_50x:+.3f}")

assert mc_50x["mean"] - rho_lin > 250.0
assert mc_50x["std"] > 1.06 * u_rho_lin
assert skew_50x > 0.70

fig, axes = ep.figure(1, 2)

# (a) Exercise 3.2: Comparison of u_P from direct V*I, naive uncorrelated I^2*R, and correlated I^2*R
ax = axes[0]
methods_32 = ["direct\n$P = V I$", "naive\n$P = I^2 R$", "correlated\n$P = I^2 R$"]
u_vals_32 = [u_P * 1e3, u_P_naive * 1e3, u_P_cov * 1e3]
cols_32 = [ep.COLORS["cobalt"], ep.COLORS["crimson"], ep.COLORS["cerulean"]]
ax.bar(methods_32, u_vals_32, color=cols_32, width=0.50)
for idx_b, val_b in enumerate(u_vals_32):
    ax.text(idx_b, val_b + 0.6, f"{val_b:.1f} mW", ha="center", va="bottom", fontsize=8.5)
ax.set_xlabel("propagation formulation (-)")
ax.set_ylabel(r"power uncertainty $u_P$ (mW)")
ax.set_ylim(0.0, 27.5)
ax.tick_params(axis="x", which="minor", bottom=False, top=False)
ep.panel_label(ax, "(a)")

# (b) Exercise 3.4: Skewed Monte Carlo density vs symmetric Gaussian at 50x uncertainty
ax = axes[1]
grid_50 = np.linspace(3500.0, 17500.0, 400)
ax.hist(
    samples_50x[(samples_50x >= 3500.0) & (samples_50x <= 17500.0)],
    bins=90,
    density=True,
    color=ep.COLORS["cerulean"],
    alpha=0.50,
    label="Monte Carlo (50x $u$)",
)
ax.plot(
    grid_50,
    stats.norm.pdf(grid_50, rho_lin, u_rho_lin),
    "--",
    color=ep.COLORS["crimson"],
    lw=1.6,
    label="GUM Gaussian",
)
ax.axvline(rho_lin, color="#222222", ls=":", lw=1.1, label=r"plug-in $\rho_0$")
ax.axvline(mc_50x["mean"], color=ep.COLORS["cobalt"], ls="-", lw=1.2, label="MC mean")
ax.set_xlabel(r"density $\rho$ (kg m$^{-3}$)")
ax.set_ylabel(r"probability density ($10^{-4}$ m$^3$ kg$^{-1}$)")
# Format y-ticks in units of 10^-4 for visual clarity
yticks_raw = np.array([0.0, 1.0e-4, 2.0e-4, 3.0e-4])
ax.set_ylim(0.0, 3.3e-4)
ax.set_yticks(yticks_raw)
ax.set_yticklabels(["0.0", "1.0", "2.0", "3.0"])
ax.legend(loc="upper right")
ep.panel_label(ax, "(b)")
plt.show()

# %% [markdown]
# ### How to Read the Figure
#
# * **Panel `(a)` (Exercise 3.2 covariance audit):** Propagating $P = I^2 R$
#   while treating $I$ and $R = V / I$ as independent (crimson bar,
#   at $23.0\ \text{mW}$ height) more than doubles the true uncertainty (namely $11.2\ \text{mW}$,
#   cobalt) because it misses the cancelling negative covariance between $I$
#   and $V / I$; including `cov_IR` (cerulean bar) recovers $11.2\ \text{mW}$
#   identically.
# * **Panel `(b)` (Exercise 3.4 breakdown of linearisation at $u_d / d = 10\ \%$ input spread):**
#   When input uncertainties are large, $d^{-2}$ convexity skews the true output
#   distribution (cerulean histogram, with skewness $+1.06$ positive) well to the right of the
#   symmetric GUM Gaussian (dashed crimson) and shifts the Monte Carlo mean
#   (solid cobalt vertical line) $+300\ \text{kg m}^{-3}$ above the plug-in
#   estimate $\rho_0$ (dotted line).
#
# ***
#
# **Previous Solutions:** [Chapter 2 — Worked Solutions](02_solutions.ipynb) &nbsp;·&nbsp; **Next Solutions:** [Chapter 4 — Worked Solutions](04_solutions.ipynb)
