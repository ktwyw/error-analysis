# %% [markdown]
# # 3. Propagation of uncertainty
#
# **Track:** core &nbsp;·&nbsp; **Prerequisites:** Chapter 1, partial derivatives
#
# **Reading:** Taylor, ch. 3 · Bevington & Robinson, ch. 3 · Fornasini, ch.
# 8.1–8.3 · Rouaud, ch. II.B · JCGM 100:2008 (GUM), clause 5.1
#
# Most physical quantities of interest are not observed directly. Density is
# calculated from a mass and geometric dimensions, a chemical rate constant
# from concentrations and elapsed times, and fluid viscosity from terminal
# settling velocity. Whenever the measured inputs carry uncertainty, the
# derived output inherits uncertainty through the measurement equation.
# *Propagation of uncertainty* is the calculus that maps input standard
# uncertainties onto the output.
#
# ## Learning Objectives
#
# By the end of this chapter, you will be able to:
#
# * **Conceptual:** Derive the first-order GUM law of propagation of
#   uncertainty for independent inputs, extract the closed-form rules for sums,
#   products and power laws, and diagnose relative-precision loss in
#   subtractive cancellation (in $y = a - b$ when $a \approx b$ closely).
# * **Algorithmic:** Implement scale-aware central-difference sensitivity
#   coefficients (`jacobian`) and variance-share budgets from scratch in NumPy
#   before applying `ep.jacobian`, `ep.propagate` and `ep.budget`.
# * **Verification:** Cross-check analytical power-law propagation, numerical
#   finite-difference propagation and 200 000-trial Monte Carlo sampling
#   (`ep.monte_carlo`) on a three-input metrological benchmark.

# %%
if (_ip := sys.modules.get("IPython")) is not None and (_sh := _ip.get_ipython()) is not None:
    _sh.run_line_magic("matplotlib", "inline")
    ep.use_style()

rng = np.random.default_rng(2)

# %% [markdown]
# ## Physical Principles of Uncertainty Propagation
#
# Suppose an output quantity $y$ is determined from $n$ measured input
# quantities $\mathbf{x} = (x_1, x_2, \dots, x_n)^{\mathsf{T}}$ through a
# smooth measurement model $y = f(x_1, x_2, \dots, x_n)$. Each input estimate
# $x_i$ differs from its true value by a small perturbation $\delta x_i$ of
# zero mean and variance $\langle \delta x_i^2 \rangle = u_i^2$.
#
# ### Notation and Units
#
# | Symbol | Meaning | Units |
# |---|---|---|
# | $x_i, u_i$ | Best estimate and standard uncertainty of input $i$ | unit of $x_i$ |
# | $y = f(x_1, \dots, x_n)$ | Derived output measurand | unit of $y$ |
# | $c_i = \partial f / \partial x_i$ | First-order sensitivity coefficient at $\mathbf{x}$ | $(\text{unit of } y) / (\text{unit of } x_i)$ |
# | $\mathbf{J}$ | Jacobian row vector $[c_1, \dots, c_n]$ (or $m \times n$ matrix) | $(\text{unit of } y) / (\text{unit of } x_i)$ |
# | $\mathbf{C}_x$ | Input covariance matrix (equal to $\operatorname{diag}(u_1^2, \dots, u_n^2)$ if independent) | $(\text{unit of } x_i)(\text{unit of } x_j)$ |
# | $u_y$ | Propagated standard uncertainty of $y$ | unit of $y$ |
# | $\lvert c_i \rvert u_i$ | Linear contribution of input $i$ to output uncertainty | unit of $y$ |
# | $(c_i u_i)^2 / u_y^2$ | Fractional share of output variance due to input $i$ | dimensionless (-) |
#
# ### 3.1 One input quantity
#
# For a scalar function $y = f(x)$, expanding $f$ in a Taylor series around the
# measured estimate $x$ gives
#
# $$ f(x + \delta x) = f(x) + f'(x)\,\delta x + \tfrac{1}{2} f''(x)\,\delta x^2 + \dots $$
#
# Provided $u_x$ is small enough that curvature $\frac{1}{2}\lvert f''(x)\rvert u_x^2$
# is negligible relative to the linear slope term $\lvert f'(x)\rvert u_x$, the
# output perturbation is $\delta y \approx f'(x)\,\delta x$. Taking the root
# mean square yields the single-variable propagation rule:
#
# $$ u_y = \lvert f'(x) \rvert\,u_x . $$
#
# The derivative $c = f'(x)$ is the **sensitivity coefficient**. For the area
# of a circle $A = \pi r^2$, $c = 2\pi r$, so $u_A = 2\pi r\,u_r$, or in
# relative form $u_A / A = 2\,u_r / r$: a $1\ \%$ uncertainty in radius becomes
# $2\ \%$ in area. For a natural logarithm $y = \ln x$ $(x > 0)$, $c = 1 / x$,
# so $u_y = u_x / x$: the absolute uncertainty of $\ln x$ equals the *relative*
# uncertainty of $x$.
#
# ### 3.2 Several input quantities
#
# Expanding $y = f(x_1, \dots, x_n)$ to first order about the measured vector
# $\mathbf{x}$ gives
#
# $$ \delta y \approx \sum_{i=1}^{n} \frac{\partial f}{\partial x_i}\,\delta x_i \equiv \sum_{i=1}^{n} c_i\,\delta x_i . $$
#
# Squaring and taking the expectation across an ensemble of repetitions yields
#
# $$ \langle \delta y^2 \rangle
#  = \sum_{i=1}^{n} c_i^2 \langle \delta x_i^2\rangle
#  + \sum_{i \ne j} c_i c_j \langle \delta x_i\,\delta x_j\rangle . $$
#
# Here $\langle \delta x_i^2 \rangle = u_i^2$ are the input variances and
# $\langle \delta x_i\,\delta x_j \rangle = \operatorname{cov}(x_i, x_j)$ are
# the input covariances. When the inputs are measured **independently**, all
# off-diagonal covariances vanish, leaving the classical GUM propagation law
# (JCGM 100:2008, clause 5.1.2):
#
# $$ u_y^2 = \sum_{i=1}^{n} \left(\frac{\partial f}{\partial x_i}\right)^{2} u_i^2 = \sum_{i=1}^{n} (c_i u_i)^2 . $$
#
# Each input contributes $|c_i| u_i$ in quadrature. Both underlying hypotheses
# — local linearity over $\pm u_i$ and zero covariance between inputs — are
# examined critically and generalised in
# [Chapter 12](../part3_data_analysis/12_covariance_and_limits_of_linearisation.ipynb).
#
# ### 3.3 Special rules for sums, products and power laws
#
# Three algebraic forms cover the majority of back-of-the-envelope checks:
#
# * **Sums and differences $(y = a \pm b)$:** Since $\partial y / \partial a = 1$
#   and $\partial y / \partial b = \pm 1$,
#
#   $$ u_y^2 = u_a^2 + u_b^2 . $$
#
#   *Absolute* uncertainties combine in quadrature for subtraction just as for
#   addition; independent uncertainties never cancel by subtraction.
# * **Products and quotients (for $y = a b$ or $y = a / b$ with non-zero $a, b$ values):**
#   Here $\lvert\partial y / \partial a\rvert = \lvert y / a\rvert$ and
#   $\lvert\partial y / \partial b\rvert = \lvert y / b\rvert$; dividing by
#   $y^2$ gives
#
#   $$ \left(\frac{u_y}{y}\right)^{2} = \left(\frac{u_a}{a}\right)^{2} + \left(\frac{u_b}{b}\right)^{2} . $$
#
#   *Relative* uncertainties combine in quadrature.
# * **Monomials and power laws (for $y = C\,a^p b^q c^r \cdots$ with exact prefactor $C$ fixed):**
#   Logarithmic differentiation $\delta y / y = p\,\delta a / a + q\,\delta b / b + r\,\delta c / c + \dots$
#   yields immediately
#
#   $$ \left(\frac{u_y}{y}\right)^{2}
#    = p^2\left(\frac{u_a}{a}\right)^{2} + q^2\left(\frac{u_b}{b}\right)^{2} + r^2\left(\frac{u_c}{c}\right)^{2} + \dots $$
#
#   Variables carrying larger exponents $|p|$ receive quadratic weight $p^2$ in
#   the output variance and demand the highest metrological care.

# %% [markdown]
# ## Inside the Algorithm
#
# ### Finite-difference Jacobians and variance-covariance propagation
#
# Hand differentiation is instructive for short monomials, but error-prone for
# multi-step thermodynamic equations of state, coordinate transformations or
# implicit numerical solvers. In matrix notation, for any vector-valued model
# $\mathbf{y} = \mathbf{f}(\mathbf{x})$ with Jacobian
# $J_{ki} = \partial f_k / \partial x_i$ and symmetric positive semi-definite
# input covariance $\mathbf{C}_x$, first-order propagation is the congruence
# product
#
# $$ \mathbf{C}_y = \mathbf{J}\,\mathbf{C}_x\,\mathbf{J}^{\mathsf{T}} . $$
#
# Approximating column $i$ of $\mathbf{J}$ by a second-order central difference,
#
# $$ \frac{\partial \mathbf{f}}{\partial x_i} = \frac{\mathbf{f}(\mathbf{x} + h_i \mathbf{e}_i) - \mathbf{f}(\mathbf{x} - h_i \mathbf{e}_i)}{2 h_i} + \mathcal{O}(h_i^2) , $$
#
# requires choosing a perturbation step $h_i$ that balances $\mathcal{O}(h_i^2)$
# Taylor truncation error against $\mathcal{O}(\varepsilon_{\text{mach}} / h_i)$
# floating-point subtraction roundoff (where
# $\varepsilon_{\text{mach}} \approx 2.22 \times 10^{-16}$ in IEEE double
# precision). Setting a scale-aware step
#
# $$ s_i = \max\bigl(\lvert x_i \rvert, u_i\bigr) \quad (\text{or } 1 \text{ if both vanish}), \qquad h_i = \max\bigl(\eta\,s_i,\; \sqrt{\varepsilon_{\text{mach}}}\,\lvert x_i \rvert\bigr) $$
#
# with $\eta = 10^{-5}$ keeps truncation error near $10^{-10}$ while avoiding
# step collapse at $x_i = 0$.
#
# > **Numerical Watch-Outs:**
# > * **Zero-valued inputs $(x_i = 0)$:** A naive multiplicative step
# >   $h_i = \eta\,\lvert x_i \rvert$ evaluates to $h_i = 0$ whenever an input
# >   sits at zero (such as a gauge pressure, angle or baseline offset),
# >   causing division by zero (`0.0 / 0.0 -> NaN`). Including the physical
# >   uncertainty scale $u_i$ inside $s_i = \max(\lvert x_i \rvert, u_i)$ gives
# >   a physically scaled non-zero step even at $x_i = 0$.
# > * **Representable floating-point step:** In binary floating-point,
# >   `(x_i + h_i) - (x_i - h_i)` differs slightly from `2 * h_i` in the last
# >   bits; dividing by the exact difference `dx = xp[i] - xm[i]` reduces
# >   roundoff jitter.
# > * **Step-size extremes:** Choosing $\eta \lesssim 10^{-12}$ destroys
# >   derivatives via subtractive cancellation in $f(x_i + h_i) - f(x_i - h_i)$,
# >   whereas choosing $h_i \gg u_i$ on strongly curved functions folds second-
# >   and third-order nonlinearity into a nominally local tangent slope.

# %%
def jacobian_scratch(f, x, u=None, rel_step: float = 1e-5) -> np.ndarray:
    """Transparent central-difference Jacobian matching ep.jacobian."""
    x_arr = np.asarray(x, dtype=float)
    u_arr = np.zeros_like(x_arr) if u is None else np.asarray(u, dtype=float)
    y0 = np.atleast_1d(np.asarray(f(*x_arr), dtype=float))
    J = np.empty((y0.size, x_arr.size), dtype=float)
    sqrt_eps = float(np.sqrt(np.finfo(float).eps))
    for i in range(x_arr.size):
        scale = max(abs(float(x_arr[i])), float(u_arr[i]))
        if scale == 0.0:
            scale = 1.0
        h = max(rel_step * scale, sqrt_eps * max(abs(float(x_arr[i])), 1e-300))
        xp, xm = x_arr.copy(), x_arr.copy()
        xp[i] += h
        xm[i] -= h
        dx = xp[i] - xm[i]
        J[:, i] = (np.atleast_1d(f(*xp)) - np.atleast_1d(f(*xm))) / dx
    return J


def density(m: float, d: float, h: float) -> float:
    """Density of a right circular cylinder of mass m, diameter d, height h."""
    return 4.0 * m / (np.pi * d**2 * h)


# Worked example: density of a metal cylinder
m, u_m = 23.45e-3, 0.01e-3   # kg
d, u_d = 9.98e-3, 0.02e-3    # m
h, u_h = 35.10e-3, 0.05e-3   # m
x_cyl = [m, d, h]
u_cyl = [u_m, u_d, u_h]

# 1. Analytical power-law derivation (exponents +1, -2, -1)
rho_exact = 4.0 * m / (np.pi * d**2 * h)
J_exact = np.array([[rho_exact / m, -2.0 * rho_exact / d, -rho_exact / h]])
rel_exact = float(np.sqrt((u_m / m) ** 2 + 4.0 * (u_d / d) ** 2 + (u_h / h) ** 2))
u_rho_exact = float(rho_exact * rel_exact)

# 2. Scratch central-difference Jacobian & congruence propagation
J_num = jacobian_scratch(density, x_cyl, u=u_cyl)
u_rho_scratch = float(np.sqrt((J_num @ np.diag(np.square(u_cyl)) @ J_num.T)[0, 0]))

# 3. Package helpers ep.jacobian, ep.propagate, ep.budget
J_pkg = ep.jacobian(density, x_cyl, u=u_cyl)
rho, u_rho = ep.propagate(density, x_cyl, u_cyl)
rows, rho_b, u_rho_b = ep.budget(density, x_cyl, u_cyl, names=["m (kg)", "d (m)", "h (m)"])

# Also verify zero-input stability at x_0 = 0
assert np.allclose(ep.jacobian(lambda z: np.sin(z), [0.0], u=[0.01]), [[1.0]], rtol=1e-9)
assert np.allclose(J_num, J_pkg, rtol=1e-13)
assert np.allclose(J_pkg, J_exact, rtol=1e-9)
assert abs(u_rho - u_rho_exact) / u_rho_exact < 1e-9
assert abs(u_rho_scratch - u_rho) < 1e-13

print(f"relative uncertainties: m {u_m / m:.3%},  d {u_d / d:.3%},  h {u_h / h:.3%}")
print("reported density:      rho =", ep.format_result(rho, u_rho, "kg/m^3"))
print("\nUncertainty budget:")
print(ep.format_budget(rows, rho_b, u_rho_b))

# %% [markdown]
# ### 3.4 Interpreting the uncertainty budget and Monte Carlo verification
#
# Examine the uncertainty budget table above:
#
# | Input quantity | Measured value | Standard uncertainty $u_i$ | Relative $u_i / \lvert x_i \rvert$ | Variance share |
# |---|---|---|---|---|
# | mass $m$ | $23.45\ \text{g}$ | $0.01\ \text{g}$ | $0.043\ \%$ | $1.0\ \%$ |
# | diameter $d$ | $9.98\ \text{mm}$ | $0.02\ \text{mm}$ | $0.200\ \%$ | $87.9\ \%$ |
# | height $h$ | $35.10\ \text{mm}$ | $0.05\ \text{mm}$ | $0.142\ \%$ | $11.1\ \%$ |
#
# Although the diameter's relative uncertainty $(0.20\ \%)$ is only slightly
# larger than the height's $(0.14\ \%)$, $d$ enters $\rho = 4m / (\pi d^2 h)$
# with exponent $-2$, multiplying its relative sensitivity by $2$ and its
# variance weight by $4$. As a result, diameter uncertainty accounts for
# **87.9 %** of the total output variance. Purchasing a finer analytical
# balance would leave $u_\rho$ virtually unchanged; switching from vernier
# callipers to a micrometer for $d$ immediately cuts $u_\rho$ by more than half.
#
# **Independent Monte Carlo verification.** Because first-order propagation
# replaces $f(\mathbf{x})$ by its tangent hyperplane, we check its validity by
# drawing $200\,000$ synthetic realisations of $(m, d, h)$ from independent
# Gaussian distributions (JCGM 101:2008) via `ep.monte_carlo`.

# %%
samples = ep.monte_carlo(density, x_cyl, u_cyl, n=200_000, rng=rng)
mc = ep.summarize(samples)
print(f"Monte Carlo (200 000 trials) : mean {mc['mean']:.2f}, std {mc['std']:.2f} kg/m^3")
print(f"First-order GUM formula      : rho  {rho:.2f}, u   {u_rho:.2f} kg/m^3")
assert abs(mc["mean"] - rho) < 0.5
assert abs(mc["std"] - u_rho) / u_rho < 0.01

fig, axes = ep.figure(1, 2)

# (a) Univariate tangent-line mapping of an input interval to an output interval
ax = axes[0]
area_fn = lambda r: np.pi * r**2
r0, ur = 2.0, 0.25
rr = np.linspace(1.2, 2.8, 200)
slope0 = 2.0 * np.pi * r0
ax.plot(rr, area_fn(rr), color=ep.COLORS["cobalt"], label=r"$A = \pi r^2$")
ax.plot(
    rr,
    area_fn(r0) + slope0 * (rr - r0),
    "--",
    color=ep.COLORS["crimson"],
    lw=1.3,
    label=r"tangent at $r_0$",
)
for s in (-1, 1):
    y_lin = area_fn(r0) + s * slope0 * ur
    ax.plot([r0 + s * ur, r0 + s * ur], [0.0, y_lin], ":", color="#444444", lw=1.0)
    ax.plot([1.2, r0 + s * ur], [y_lin, y_lin], ":", color="#444444", lw=1.0)
ax.plot(r0, area_fn(r0), "o", color="#222222", ms=5)
ax.annotate(
    "",
    xy=(r0 - ur, 3.0),
    xytext=(r0 + ur, 3.0),
    arrowprops={"arrowstyle": "<->", "color": "#222222"},
)
ax.text(r0, 3.8, r"$2u_r$", ha="center")
ax.annotate(
    "",
    xy=(1.32, area_fn(r0) - slope0 * ur),
    xytext=(1.32, area_fn(r0) + slope0 * ur),
    arrowprops={"arrowstyle": "<->", "color": "#222222"},
)
ax.text(1.37, area_fn(r0), r"$2u_A = 2\,|f'(r_0)|\,u_r$", va="center")
ax.set_xlim(1.2, 2.8)
ax.set_ylim(1.5, 25.0)
ax.set_xlabel(r"radius $r$ (cm)")
ax.set_ylabel(r"area $A$ (cm$^2$)")
ax.legend(loc="lower right")
ep.panel_label(ax, "(a)")

# (b) Monte Carlo output distribution vs Gaussian predicted by GUM linearisation
ax = axes[1]
ax.hist(
    samples,
    bins=80,
    density=True,
    color=ep.COLORS["cerulean"],
    alpha=0.50,
    label="Monte Carlo",
)
g_grid = np.linspace(rho - 4.0 * u_rho, rho + 4.0 * u_rho, 300)
gauss_pdf = np.exp(-0.5 * ((g_grid - rho) / u_rho) ** 2) / (u_rho * np.sqrt(2.0 * np.pi))
ax.plot(g_grid, gauss_pdf, color=ep.COLORS["crimson"], lw=1.7, label="GUM formula")
ax.set_xlabel(r"density $\rho$ (kg m$^{-3}$)")
ax.set_ylabel(r"probability density (m$^3$ kg$^{-1}$)")
ax.set_ylim(0.0, 0.0155)
ax.legend(loc="upper right")
ep.panel_label(ax, "(b)")
plt.show()

# %% [markdown]
# ### How to Read Figure 3.1
#
# * **Panel `(a)` (geometric kinematic schematic of linearisation):** Exact
#   parabola $A(r) = \pi r^2$ (solid cobalt) and its first-order tangent
#   approximation at $r_0 = 2.0\ \text{cm}$ (dashed crimson). Dotted projection
#   lines map the input width $2 u_r$ horizontally onto the linearised output
#   width $2 u_A = 2 \lvert f'(r_0) \rvert u_r$.
# * **Panel `(b)` (Tier 1 Monte Carlo vs analytical verification):** Normalised
#   histogram of $200\,000$ nonlinear evaluations $\rho(m, d, h)$ (shaded
#   cerulean) overlaid with the analytical Gaussian density
#   $\mathcal{N}(\rho, u_\rho^2)$ predicted by first-order GUM propagation
#   (solid crimson). Because all input relative uncertainties are $\le 0.2\ \%$,
#   second-order curvature is negligible and the two agree within $0.3\ \%$.

# %% [markdown]
# ### 3.5 A metrological trap: subtracting two nearly equal numbers
#
# For a difference $y = a - b$ of independent measurements, the absolute
# uncertainty $u_y = \sqrt{u_a^2 + u_b^2}$ stays fixed as $b \to a$, whereas
# the signal $|a - b|$ shrinks toward zero. Consequently, the **relative
# uncertainty**
#
# $$ \frac{u_y}{|y|} = \frac{\sqrt{u_a^2 + u_b^2}}{|a - b|} $$
#
# diverges hyperbolically as $b / a \to 1$.
#
# Consider finding the mass of a liquid aliquot by weighing a beaker full
# $(a = 152.36 \pm 0.01\ \text{g})$ and empty $(b = 150.21 \pm 0.01\ \text{g})$.
# Each individual weighing achieves a relative uncertainty of $0.0066\ \%$, yet
# the net mass $a - b = 2.15 \pm 0.014\ \text{g}$ has a relative uncertainty of
# $0.66\ \%$ — a hundredfold loss of relative precision. Identical amplification
# affects small temperature differences read from two separate thermometers,
# reaction enthalpies computed from large heats of combustion, and surface
# adsorption energies obtained by subtracting large DFT slab energies.

# %%
a_mass, u_a_mass = 152.36, 0.01  # g
b_values = np.linspace(0.0, 152.0, 400)
rel_diff = np.hypot(u_a_mass, u_a_mass) / (a_mass - b_values)
rel_beaker = float(np.hypot(u_a_mass, u_a_mass) / (152.36 - 150.21) * 100.0)
assert rel_beaker > 95.0 * (u_a_mass / a_mass * 100.0)

fig, axes = ep.figure(1, 2)

# (a) Variance-share budget bar chart for cylinder density
ax = axes[0]
shares = [r["variance_fraction"] * 100.0 for r in rows]
bar_colors = [ep.COLORS["cobalt"], ep.COLORS["crimson"], ep.COLORS["cobalt"]]
ax.bar(["mass $m$", "diameter $d$", "height $h$"], shares, color=bar_colors, width=0.52)
for idx, val in enumerate(shares):
    ax.text(idx, val + 2.2, f"{val:.1f} %", ha="center", va="bottom", fontsize=8.5)
ax.set_xlabel("measured input quantity (-)")
ax.set_ylabel(r"share of variance of $\rho$ (%)")
ax.set_ylim(0.0, 108.0)
ax.tick_params(axis="x", which="minor", bottom=False, top=False)
ep.panel_label(ax, "(a)")

# (b) Relative-uncertainty amplification as b/a -> 1
ax = axes[1]
ax.semilogy(b_values / a_mass, rel_diff * 100.0, color=ep.COLORS["cobalt"], label=r"$u_{a-b}/(a - b)$")
single_rel_pct = u_a_mass / a_mass * 100.0
ax.axhline(single_rel_pct, color="#222222", ls=":", lw=1.0)
ax.text(0.04, single_rel_pct * 0.52, "single weighing (0.0066 %)", fontsize=8.5)
x_bk = 150.21 / a_mass
ax.plot(x_bk, rel_beaker, "o", color=ep.COLORS["crimson"], ms=5.5)
ax.annotate(
    "beaker difference\n(0.66 %)",
    xy=(x_bk, rel_beaker),
    xytext=(0.48, 1.35),
    fontsize=8.5,
    ha="center",
    arrowprops={"arrowstyle": "->", "lw": 0.85, "color": "#444444"},
)
ax.set_xlabel(r"mass ratio $b / a$ (-)")
ax.set_ylabel(r"relative uncertainty of $a - b$ (%)")
ax.set_xlim(0.0, 1.02)
ax.set_ylim(2e-3, 35.0)
ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.88))
ep.panel_label(ax, "(b)")
plt.show()

# %% [markdown]
# ### How to Read Figure 3.2
#
# * **Panel `(a)` (variance budget decomposition):** Percentage variance shares
#   $(c_i u_i)^2 / u_\rho^2$ from `ep.budget` for the metal cylinder, showing
#   the quadratic dominance $(87.9\ \%)$ of diameter $d$ over height $h$
#   $(11.1\ \%)$ and mass $m$ $(1.0\ \%)$.
# * **Panel `(b)` (analytical cancellation curve):** Relative uncertainty of
#   $a - b$ (solid cobalt) versus $b / a$ for two independent weighings of
#   equal absolute uncertainty $u_a = u_b = 0.01\ \text{g}$ at
#   $a = 152.36\ \text{g}$. The dotted baseline marks $u_a / a = 0.0066\ \%$,
#   and the crimson marker highlights the hundredfold amplification at
#   $b = 150.21\ \text{g}$. Designing a differential measurement (taring the
#   recipient vessel or using a differential thermocouple) measures the small
#   increment directly and avoids subtracting two large independent readings.
#
# ## Summary and Self-Check Questions
#
# * **GUM propagation law:** For independent inputs,
#   $u_y = \sqrt{\sum_i (\partial f / \partial x_i)^2 u_i^2}$.
# * **Algebraic shortcuts:** Absolute uncertainties combine in quadrature for
#   $a \pm b$; relative uncertainties combine in quadrature for $a b$ and
#   $a / b$, weighted by $p^2$ in variance for powers $a^p$.
# * **Uncertainty budgets:** Ranking $(c_i u_i)^2 / u_y^2$ pinpoints which
#   physical measurement controls the final precision.
# * **Monte Carlo cross-check:** Propagating input distributions directly with
#   `ep.monte_carlo` validates first-order linearisation without derivatives.
# * **Subtractive loss of relative precision:** Small differences of large
#   independent measurements suffer $1 / |a - b|$ relative-error inflation.
#
# > **Self-Check Question 1:** Volume flow rate through a capillary tube obeys
# > the Hagen–Poiseuille law $Q = \pi R^4 \Delta p / (8 \mu L)$. If tube radius
# > $R$, pressure drop $\Delta p$ and length $L$ are each measured to $1\ \%$
# > relative uncertainty (assuming known viscosity $\mu$ without error), what is the relative
# > uncertainty of $Q$, and what share of $\operatorname{var}(Q)$ comes from
# > $R$?
# >
# > *Answer:* Because $R$ carries exponent $4$,
# > $u_Q / Q = \sqrt{4^2 (1\ \%)^2 + 1^2 (1\ \%)^2 + (-1)^2 (1\ \%)^2} = \sqrt{18}\ \% \approx 4.24\ \%$.
# > Radius alone accounts for $16 / 18 = 88.9\ \%$ of the output variance.
#
# > **Self-Check Question 2:** Why does `ep.jacobian` scale its finite-difference
# > perturbation by $\max(|x_i|, u_i)$ rather than simply $10^{-5}|x_i|$?
# >
# > *Answer:* Whenever a valid physical input happens to equal zero $(x_i = 0)$,
# > $10^{-5}|x_i|$ vanishes and `(f(x+h) - f(x-h)) / (2h)` divides zero by zero;
# > falling back to $u_i$ supplies the natural physical length scale of the
# > input distribution around zero.
#
# > **Self-Check Question 3:** A student writes $y = x - x = 0$ and applies
# > $u_{a-b} = \sqrt{u_a^2 + u_b^2}$ to conclude $u_y = \sqrt{2}\,u_x \ne 0$.
# > Which hypothesis of the independent-input GUM formula was violated?
# >
# > *Answer:* Independence. Two copies of the *same* measured quantity $x$ are
# > 100 % positively correlated $(\operatorname{cov}(x, x) = u_x^2)$, so the
# > cross term $+2 c_1 c_2 u_x^2 = -2 u_x^2$ cancels $u_x^2 + u_x^2$ identically
# > to give $u_y = 0$.
#
# ## Exercises
#
# [Worked Solutions →](../../solutions/03_solutions.ipynb)
#
# 1. The small-angle period of a simple pendulum is $T = 2\pi\sqrt{L / g}$.
#    Given $L = 0.750 \pm 0.002\ \text{m}$ and $T = 1.738 \pm 0.004\ \text{s}$,
#    compute $g = 4\pi^2 L / T^2$ and its standard uncertainty both analytically
#    and with `ep.propagate` / `ep.budget`. Which measurement should be improved
#    first?
# 2. The resistance of a wire is $R = V / I$ and its dissipated electrical power
#    is $P = V I$. For $V = 5.02 \pm 0.02\ \text{V}$ and
#    $I = 0.251 \pm 0.002\ \text{A}$, evaluate $R \pm u_R$ and $P \pm u_P$.
#    Explain quantitatively why substituting your derived $R$ into $P = I^2 R$
#    and propagating as if $I$ and $R$ were independent gives the wrong $u_P$,
#    and verify by computing both values.
# 3. Solution pH is defined as $\text{pH} = -\log_{10}([\mathrm{H^+}] / c^\circ)$
#    with $c^\circ = 1\ \text{mol L}^{-1}$. Prove analytically that a standard
#    uncertainty $u_{\text{pH}} = 0.02$ corresponds to a relative uncertainty
#    $(\ln 10)\,u_{\text{pH}} \approx 4.61\ \%$ in $[\mathrm{H^+}]$, and check
#    numerically at $\text{pH} = 4.00$ and $\text{pH} = 7.40$.
# 4. Repeat the Monte Carlo density check of Section 3.4 with every input
#    uncertainty $(u_m, u_d, u_h)$ multiplied by $50$. Compare the Monte Carlo
#    mean, median, standard deviation and skewness against first-order GUM
#    linearisation, and explain the sign of the bias and skewness from the
#    convexity of $d^{-2} h^{-1}$.

# %% [markdown]
# ***
#
# **Previous:** [2. Measuring instruments](02_measuring_instruments.ipynb) &nbsp;·&nbsp; **Next:** [4. Repeated measurements](04_repeated_measurements.ipynb)
