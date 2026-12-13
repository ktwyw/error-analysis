# %% [markdown]
# # Chapter 14 — Worked Solutions: Nonlinear least squares
#
# [← Back to Chapter 14](../notebooks/part3_data_analysis/14_nonlinear_least_squares.ipynb)
#
# Complete analytical derivations and self-verifying computational solutions for
# Exercises 1 through 5 of Chapter 14.

# %%
from scipy.optimize import brentq

rng = np.random.default_rng(114)


def model_centred(x, b0, b1, b2, H, x0, G):
    u = x - 5.0
    return b0 + b1 * u + b2 * u**2 + H * (G / 2.0) ** 2 / ((x - x0) ** 2 + (G / 2.0) ** 2)


def model_uncentred(x, a0, a1, a2, H, x0, G):
    return a0 + a1 * x + a2 * x**2 + H * (G / 2.0) ** 2 / ((x - x0) ** 2 + (G / 2.0) ** 2)


x = np.linspace(0.0, 10.0, 61)
p_strong = np.array([40.0, -1.5, 0.25, 150.0, 5.6, 1.2])
p_weak = p_strong.copy()
p_weak[3] = 40.0


def simulate(p, gen):
    mu = model_centred(x, *p)
    sigma = np.sqrt(mu)
    return mu + gen.normal(0.0, sigma), sigma


y_s, s_s = simulate(p_strong, rng)
y_w, s_w = simulate(p_weak, np.random.default_rng(7))

# %% [markdown]
# ## Exercise 1 — Centred versus uncentred background coordinates
#
# **Mathematical derivation.** Expanding $b_0 + b_1(x - 5) + b_2(x - 5)^2 = a_0 + a_1 x + a_2 x^2$
# maps parameters linearly via
#
# $$ a_0 = b_0 - 5 b_1 + 25 b_2 , \qquad a_1 = b_1 - 10 b_2 , \qquad a_2 = b_2 , $$
#
# leaving $(H, x_0, \Gamma)$ and every predicted point $y(x_i)$ invariant. Hence
# $\chi^2_{\min}$ and the peak parameters $(H, x_0, \Gamma)$ must match to
# machine tolerance, whereas $(a_0, a_1, a_2)$ acquire strong off-diagonal
# correlations [with $|r_{a_1, a_2}| > 0.95$] because $1, x, x^2$ on $[0, 10]$ are
# non-orthogonal on the positive half-line.

# %%
start_c = [40.0, 0.0, 0.0, 100.0, 6.8, 3.0]
start_u = [40.0, 0.0, 0.0, 100.0, 6.8, 3.0]

fit_c = ep.nonlinear_fit(model_centred, x, y_s, s_s, start_c)
fit_u = ep.nonlinear_fit(model_uncentred, x, y_s, s_s, start_u)

print(f"Centred fit   : chi2 = {fit_c.chi2:.6f}, nfev = {fit_c.nfev}")
print(f"Uncentred fit : chi2 = {fit_u.chi2:.6f}, nfev = {fit_u.nfev}")
print("Centred background correlations (b0, b1, b2):")
print(np.array2string(fit_c.correlation[:3, :3], precision=3, suppress_small=True))
print("Uncentred background correlations (a0, a1, a2):")
print(np.array2string(fit_u.correlation[:3, :3], precision=3, suppress_small=True))

b0_h, b1_h, b2_h = fit_c.params[:3]
expected_a = np.array([b0_h - 5.0 * b1_h + 25.0 * b2_h, b1_h - 10.0 * b2_h, b2_h])
assert np.isclose(fit_c.chi2, fit_u.chi2, rtol=1e-7)
assert np.allclose(fit_u.params[:3], expected_a, rtol=1e-4)
assert np.allclose(fit_u.params[3:], fit_c.params[3:], rtol=1e-4)
assert abs(fit_u.correlation[1, 2]) > 0.95
assert abs(fit_c.correlation[1, 2]) < 0.35

# %% [markdown]
# ## Exercise 2 — Gaussian versus Lorentzian line shape correlations
#
# **Mathematical derivation.** Parameterised by the same full width at half
# maximum $\Gamma$ (where $\sigma_{\mathrm{G}} = \Gamma / \sqrt{8\ln 2}$ width), a
# Gaussian peak reads
#
# $$ y_{\mathrm{G}}(x) = b_0 + b_1 u + b_2 u^2 + H\,\exp\!\left[-4\ln 2\,\frac{(x - x_0)^2}{\Gamma^2}\right] . $$
#
# Because $\exp(-4\ln 2\,(x - x_0)^2/\Gamma^2)$ decays super-exponentially in
# the wings while a Lorentzian decays algebraically as $(\Gamma / 2)^2 / (x - x_0)^2$,
# the Gaussian width $\Gamma$ decouples strongly from the background offset
# $b_0$ and curvature $b_2$, reducing $|r_{\Gamma, b_0}|$ and $|r_{\Gamma, b_2}|$
# substantially while retaining the negative amplitude–width correlation
# $r_{H, \Gamma} < 0$.

# %%
def model_gaussian(xx, b0, b1, b2, H, x0, G):
    u = xx - 5.0
    return b0 + b1 * u + b2 * u**2 + H * np.exp(-4.0 * np.log(2.0) * (xx - x0) ** 2 / G**2)


rng_g = np.random.default_rng(214)
mu_g = model_gaussian(x, *p_strong)
sig_g = np.sqrt(mu_g)
y_g = mu_g + rng_g.normal(0.0, sig_g)

fit_gauss = ep.nonlinear_fit(model_gaussian, x, y_g, sig_g, p_strong)
print("Lorentzian correlations of Gamma with (b0, b1, b2, H, x0):")
print(np.round(fit_c.correlation[5, :5], 3))
print("Gaussian correlations of Gamma with   (b0, b1, b2, H, x0):")
print(np.round(fit_gauss.correlation[5, :5], 3))

assert abs(fit_gauss.correlation[5, 0]) < 0.65 * abs(fit_c.correlation[5, 0])
assert abs(fit_gauss.correlation[5, 2]) < 0.65 * abs(fit_c.correlation[5, 2])
assert fit_gauss.correlation[3, 5] < -0.30

# %% [markdown]
# ## Exercise 3 — Profile asymmetry and multistart basin size versus peak height
#
# We sweep peak height $H \in \{150, 110, 80, 55, 35, 20\}$ counts on the same
# quadratic background, computing at each height:
# 1. the upper-to-lower profile $\Delta\chi^2 = 1$ asymmetry ratio
#    $(\Gamma_+ - \hat{\Gamma})/(\hat{\Gamma} - \Gamma_-)$ for width $\Gamma$, and
# 2. the fraction of $120$ randomised initial guesses reaching the global minimum.

# %%
def profile_1d(fit_res, model_fn, k_idx, vals, xd, yd, sd):
    out = []
    p0_free = np.delete(fit_res.params, k_idx)
    for val in vals:
        def m_sub(xx, *q, val=val):
            return model_fn(xx, *np.insert(np.array(q), k_idx, val))

        out.append(ep.nonlinear_fit(m_sub, xd, yd, sd, p0_free).chi2 - fit_res.chi2)
    return np.array(out)


def profile_interval(fit_res, model_fn, k_idx, xd, yd, sd, level=1.0):
    p_hat, e_hat = float(fit_res.params[k_idx]), float(fit_res.errors[k_idx])
    f_root = lambda v: profile_1d(fit_res, model_fn, k_idx, [v], xd, yd, sd)[0] - level
    lo = float(brentq(f_root, max(0.05, p_hat - 3.5 * e_hat), p_hat))
    hi = float(brentq(f_root, p_hat, p_hat + 6.5 * e_hat))
    return lo, hi


heights = np.array([150.0, 110.0, 80.0, 55.0, 35.0, 20.0])
asym_vs_H = []
basin_vs_H = []

for idx_h, H_val in enumerate(heights):
    p_cur = p_strong.copy()
    p_cur[3] = H_val
    yd, sd = simulate(p_cur, np.random.default_rng(70 + idx_h))
    f_best = ep.nonlinear_fit(model_centred, x, yd, sd, p_cur)
    lo_g, hi_g = profile_interval(f_best, model_centred, 5, x, yd, sd)
    asym_vs_H.append((hi_g - f_best.params[5]) / (f_best.params[5] - lo_g))

    rng_ms = np.random.default_rng(500 + idx_h)
    hits = 0
    n_starts = 120
    for _ in range(n_starts):
        st = [40.0, 0.0, 0.0, H_val, rng_ms.uniform(0.5, 9.5), rng_ms.uniform(0.3, 3.8)]
        try:
            g_try = ep.nonlinear_fit(model_centred, x, yd, sd, st, max_nfev=400)
            if g_try.chi2 <= f_best.chi2 + 1e-2:
                hits += 1
        except np.linalg.LinAlgError:
            pass
    basin_vs_H.append(hits / n_starts)
    print(f"H = {H_val:5.1f} counts: Gamma asymmetry = {asym_vs_H[-1]:.3f}, global-minimum rate = {basin_vs_H[-1]:.1%}")

asym_vs_H = np.array(asym_vs_H)
basin_vs_H = np.array(basin_vs_H)
assert asym_vs_H[-1] > asym_vs_H[0] + 0.25, "Profile asymmetry must grow as peak height drops"
assert basin_vs_H[0] > basin_vs_H[-1], "Multistart basin of attraction shrinks at low signal-to-noise"

# %% [markdown]
# ## Exercise 4 — Profile $\Delta\chi^2 = 1$ interval for the weak-peak integrated area
#
# Rewriting $H = 2A / (\pi\Gamma)$ makes the integrated area $A$ parameter index
# `3`. We compute the exact profile curve $\Delta\chi^2(A)$ for the weak peak
# (`y_w, s_w`) and compare its $\Delta\chi^2 = 1$ endpoints against
# $\hat{A} \pm \sigma_A$.

# %%
def model_area(xx, b0, b1, b2, A, x0, G):
    return model_centred(xx, b0, b1, b2, 2.0 * A / (np.pi * G), x0, G)


fit_w_base = ep.nonlinear_fit(model_centred, x, y_w, s_w, p_weak)
A_w0 = float(np.pi * fit_w_base.params[3] * fit_w_base.params[5] / 2.0)
fit_w_A = ep.nonlinear_fit(model_area, x, y_w, s_w, [*fit_w_base.params[:3], A_w0, *fit_w_base.params[4:]])

A_hat, u_A = float(fit_w_A.params[3]), float(fit_w_A.errors[3])
lo_A, hi_A = profile_interval(fit_w_A, model_area, 3, x, y_w, s_w)
z_A = np.linspace(-2.5, 2.8, 29)
A_grid = A_hat + z_A * u_A
dchi2_A = profile_1d(fit_w_A, model_area, 3, A_grid, x, y_w, s_w)

print(f"Weak-peak area (linearised): A = {A_hat:.2f} +/- {u_A:.2f} counts*channel")
print(
    f"Profile Delta chi2 = 1     : [{lo_A:.2f}, {hi_A:.2f}] = "
    f"{A_hat:.2f} -{A_hat - lo_A:.2f} +{hi_A - A_hat:.2f} counts*channel"
)

assert (hi_A - A_hat) > 1.15 * (A_hat - lo_A), "Weak-peak area profile must skew upward like width Gamma"
assert abs(0.5 * (hi_A - lo_A) - u_A) / u_A < 0.15

# %% [markdown]
# ## Exercise 5 — Derivation and numerical check of the Gauss–Newton normal equations
#
# **Mathematical derivation.** Linearising $y_i(\mathbf{p} + \boldsymbol{\delta}) \approx y_i(\mathbf{p}) + \sum_{l=1}^{m} J_{0,il}\,\delta_l$
# with unweighted Jacobian $J_{0,il} = \partial y(x_i; \mathbf{p})/\partial p_l$
# gives the quadratic objective
#
# $$ \chi^2_{\mathrm{lin}}(\boldsymbol{\delta}) = \sum_{i=1}^{N} w_i \left( \Delta y_i - \sum_{l=1}^{m} J_{0,il}\,\delta_l \right)^2 , \qquad w_i = \frac{1}{\sigma_i^2} , \quad \Delta y_i = y_i - y(x_i; \mathbf{p}) . $$
#
# Differentiating with respect to $\delta_k$ and setting the gradient to zero yields
#
# $$ \frac{\partial \chi^2_{\mathrm{lin}}}{\partial \delta_k} = -2\sum_{i=1}^{N} w_i J_{0,ik}\left(\Delta y_i - \sum_{l=1}^{m} J_{0,il}\,\delta_l\right) = 0 \quad \Longrightarrow \quad \bigl(J_0^T W J_0\bigr)\boldsymbol{\delta} = J_0^T W \Delta\mathbf{y} . $$
#
# Defining the uncertainty-weighted Jacobian $J_{ik} = J_{0,ik}/\sigma_i$ and
# weighted residual $r_i = \Delta y_i / \sigma_i$ writes this identically as
# $(J^T J)\boldsymbol{\delta} = J^T \mathbf{r}$. Below we verify this analytical
# Jacobian step against finite-difference Gauss–Newton near the strong-peak
# minimum.

# %%
def analytic_unweighted_jac(xx, p_vec):
    _, _, _, H, x0, G = p_vec
    u = xx - 5.0
    half_g = 0.5 * G
    denom = (xx - x0) ** 2 + half_g**2
    lor = half_g**2 / denom
    J0 = np.empty((xx.size, 6))
    J0[:, 0] = 1.0
    J0[:, 1] = u
    J0[:, 2] = u**2
    J0[:, 3] = lor
    J0[:, 4] = H * half_g**2 * 2.0 * (xx - x0) / (denom**2)
    J0[:, 5] = H * half_g * (xx - x0) ** 2 / (denom**2)
    return J0


p_trial = fit_c.params * np.array([1.01, 0.98, 1.02, 0.99, 1.002, 0.98])
J0 = analytic_unweighted_jac(x, p_trial)
W_diag = 1.0 / (s_s**2)
dy = y_s - model_centred(x, *p_trial)
delta_analytic = np.linalg.solve(J0.T @ (W_diag[:, None] * J0), J0.T @ (W_diag * dy))

# Compare against finite-difference weighted Jacobian step
J_fd = ep.jacobian(lambda *q: model_centred(x, *q), p_trial) / s_s[:, None]
r_vec = dy / s_s
delta_fd = np.linalg.solve(J_fd.T @ J_fd, J_fd.T @ r_vec)

chi2_before = float(np.sum(r_vec**2))
chi2_after = float(np.sum(((y_s - model_centred(x, *(p_trial + delta_analytic))) / s_s) ** 2))
step_contraction = float(
    np.linalg.norm(p_trial + delta_analytic - fit_c.params) / np.linalg.norm(p_trial - fit_c.params)
)
print(
    "Max relative difference between analytical and FD Gauss-Newton step:",
    np.max(np.abs(delta_analytic - delta_fd) / np.abs(delta_analytic)),
)
print(f"Single-step chi2: {chi2_before:.4f} -> {chi2_after:.4f} (distance ratio = {step_contraction:.4f})")
assert np.allclose(delta_analytic, delta_fd, rtol=1e-7)
assert chi2_after < chi2_before and step_contraction < 0.25

# %%
c_blue = ep.COLORS["cobalt"]
c_red = ep.COLORS["crimson"]

fig, axes = ep.figure(1, 2)

ax = axes[0]
ax.plot(heights, asym_vs_H, "o-", color=c_red, lw=1.6, label=r"profile asymmetry $\Delta_{+} / \Delta_{-}$")
ax.set_xlabel("peak amplitude $H$ (counts)")
ax.set_ylabel("width profile asymmetry ratio (-)", color=c_red)
ax.set_ylim(0.95, 2.20)
ax_r = ax.twinx()
ax_r.plot(heights, 100.0 * basin_vs_H, "s--", color=c_blue, lw=1.5, label="global-min convergence")
ax_r.set_ylabel("multistart success rate (%)", color=c_blue)
ax_r.set_ylim(0.0, 80.0)
ep.panel_label(ax, "(a)", x=0.05, y=0.94)

ax = axes[1]
ax.plot(A_grid, dchi2_A, color=c_red, lw=1.7, label=r"profile $\Delta\chi^2(A)$")
ax.plot(A_grid, z_A**2, ":", color="#222222", lw=1.2, label="linearised parabola")
ax.axhline(1.0, color="#666666", ls="--", lw=0.9, label=r"$\Delta\chi^2 = 1$ (68.3 %)")
ax.set_xlabel(r"integrated peak area $A$ (counts $\cdot$ channel)")
ax.set_ylabel(r"profile $\Delta\chi^2$ (-)")
ax.set_ylim(0.0, 6.5)
ax.legend(loc="upper center")
ep.panel_label(ax, "(b)", x=0.88, y=0.14)
plt.show()

# %% [markdown]
# ### How to Read the Figure
#
# - **Panel (a) — Exercise 3 (Signal-to-background sweep):** As peak amplitude $H$ decreases from $150$ to $20$ counts, the $\Delta\chi^2 = 1$ width asymmetry ratio $\Delta_{+} / \Delta_{-}$ (solid crimson, left axis) climbs strongly above unity while the fraction of random multistart guesses finding the global minimum (dashed cobalt, right axis) declines.
# - **Panel (b) — Exercise 4 (Weak-peak area profile):** Exact reparametrised profile $\Delta\chi^2(A)$ (solid crimson) versus the symmetric quadratic approximation $((A - \hat{A})/\sigma_A)^2$ (dotted black), showing upward skewness inherited from the positive tail of $\Gamma$.
#
# * * *
#
# [← Chapter 13 Solutions](13_solutions.ipynb) &nbsp;·&nbsp; [Chapter 15 Solutions →](15_solutions.ipynb)
