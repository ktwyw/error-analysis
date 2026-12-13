# %% [markdown]
# # 14. Nonlinear least squares
#
# **Track:** advanced &nbsp;·&nbsp; **Prerequisites:** Chapters 11 to 13
#
# **Reading:** Bevington & Robinson, ch. 8, 9 and 11.5 · Rouaud, ch. II.D · Press et al., *Numerical Recipes*, ch. 15.4–15.6 · James, *Statistical Methods in Experimental Physics*, ch. 9
#
# Chapters 11 and 13 fitted models that are *linear in the parameters*, such
# as $y = a + bx + cx^2$. For linear models, $\chi^2$ is an exact quadratic
# function of the parameters, the minimum is found in one step by solving
# linear equations, and the covariance $(A^T W A)^{-1}$ is exact. Many
# physical models are not linear in their parameters: a spectral peak whose
# centroid and width are unknown, an exponential decay with an unknown rate,
# or a saturating dose–response curve. For these, $\chi^2$ must be minimised
# iteratively, and three new metrological questions arise: will the iteration
# reach a minimum, is that minimum the global one rather than a spurious local
# trap, and does the linearised covariance matrix at the minimum still
# describe the parameter uncertainty faithfully?
#
# ## Learning Objectives
#
# By the end of this chapter, you will be able to:
# - **Conceptual:** Explain why nonlinear least-squares surfaces admit multiple local minima and asymmetric confidence regions, and relate profile $\Delta\chi^2$ contours to linearised $(J^T W J)^{-1}$ covariance ellipses.
# - **Algorithmic:** Implement damped Levenberg–Marquardt optimisation, multistart global-minimum verification, and 1D/2D profile $\chi^2$ scans transparently in NumPy and SciPy before using `ep.nonlinear_fit`.
# - **Verification:** Quantitatively verify covariance propagation against direct model reparametrisation for derived observables (peak area) and test frequentist coverage of linearised versus profile intervals by Monte Carlo simulation.
#
# ## Physical Principles and Metrological Formulation
#
# Given $N$ independent measurements $(x_i, y_i)$ with known Gaussian standard
# uncertainties $\sigma_i > 0$ and a smooth parametric model $y(x; \mathbf{p})$
# depending nonlinearly on $m$ parameters $\mathbf{p} = (p_1, \dots, p_m)^T$,
# maximum likelihood is equivalent to minimising the weighted sum of squares
#
# $$ \chi^2(\mathbf{p}) = \sum_{i=1}^{N} \left[ \frac{y_i - y(x_i; \mathbf{p})}{\sigma_i} \right]^2 = \mathbf{r}(\mathbf{p})^T \mathbf{r}(\mathbf{p}) , $$
#
# where $r_i(\mathbf{p}) = [y_i - y(x_i; \mathbf{p})]/\sigma_i$ is the
# dimensionless weighted residual.
#
# The running physical system in this chapter is a spectroscopic resonance: a
# Lorentzian (Breit–Wigner) absorption or emission peak superposed on a smooth
# quadratic background (Bevington & Robinson, ch. 9.1),
#
# $$ y(x; \mathbf{p}) = b_0 + b_1 u + b_2 u^2 + \frac{H\,(\Gamma/2)^2}{(x - x_0)^2 + (\Gamma/2)^2}, \qquad u = x - 5 , $$
#
# across $N = 61$ spectrometer channels spanning $x \in [0, 10]$. Centering the
# background coordinate $u = x - 5$ at the midpoint of the scan reduces artificial
# off-diagonal correlation among $(b_0, b_1, b_2)$ (Section 13.3). The model is
# linear in $(b_0, b_1, b_2, H)$ and nonlinear in the centroid $x_0$ and full
# width at half maximum $\Gamma$.
#
# | Symbol | Meaning | Units |
# |---|---|---|
# | $x_i, u_i$ | Spectrometer channel coordinate and centred coordinate $x_i - 5$ | channel |
# | $y_i, \sigma_i$ | Observed count yield and known standard uncertainty | counts |
# | $b_0, b_1, b_2$ | Centred background polynomial coefficients | counts, counts/channel, counts/channel$^2$ |
# | $H$ | Lorentzian peak amplitude above background at $x = x_0$ | counts |
# | $x_0, \Gamma$ | Peak centroid position and full width at half maximum (FWHM) | channel |
# | $A = \pi H \Gamma / 2$ | Integrated Lorentzian peak area | counts $\cdot$ channel |
# | $J_{ik}$ | Weighted sensitivity matrix $\sigma_i^{-1}\,\partial y(x_i;\mathbf{p})/\partial p_k$ | $[p_k]^{-1}$ |
# | $\lambda$ | Levenberg–Marquardt diagonal damping parameter | (-) |

# %%
rng = np.random.default_rng(114)


def model(x, b0, b1, b2, H, x0, G):
    u = x - 5.0
    return b0 + b1 * u + b2 * u**2 + H * (G / 2.0) ** 2 / ((x - x0) ** 2 + (G / 2.0) ** 2)


names = ["b0", "b1", "b2", "H", "x0", "Gamma"]
x = np.linspace(0.0, 10.0, 61)
p_strong = np.array([40.0, -1.5, 0.25, 150.0, 5.6, 1.2])
p_weak = p_strong.copy()
p_weak[3] = 40.0


def simulate(p, gen):
    """Counts-like Gaussian benchmark: known sigma = sqrt(expected value)."""
    mu = model(x, *p)
    sigma = np.sqrt(mu)
    return mu + gen.normal(0.0, sigma), sigma


y, s = simulate(p_strong, rng)
y_w, s_w = simulate(p_weak, np.random.default_rng(7))

# %% [markdown]
# The benchmark datasets are generated with known standard uncertainties
# $\sigma_i = \sqrt{\mu_i}$ determined by the true expected yield $\mu_i$. Two
# signal-to-background regimes are examined: a **strong** resonance with peak
# height $H = 150$ counts above a background near $40$ counts, and a **weak**
# resonance with $H = 40$ counts on the same background. (Estimating $\sigma_i$
# directly from small observed integer counts introduces systematic weighting
# bias; Chapter 15 treats exact Poisson maximum likelihood.)
#
# ## Inside the Algorithm: Gauss–Newton and Levenberg–Marquardt
#
# ### 14.1 Local linearisation versus adaptive damping
#
# Near a trial parameter vector $\mathbf{p}$, a first-order Taylor expansion of
# the model gives
# $y(x_i; \mathbf{p} + \boldsymbol{\delta}) \approx y(x_i; \mathbf{p}) + \sum_{k=1}^{m} (\partial y_i / \partial p_k)\,\delta_k$.
# Introducing the uncertainty-weighted Jacobian $J_{ik} = \sigma_i^{-1}\,\partial y(x_i;\mathbf{p})/\partial p_k$
# (or equivalently $W = \operatorname{diag}(1/\sigma_i^2)$ with unscaled derivatives),
# minimising the linearised $\chi^2$ yields the normal equations for the step
# $\boldsymbol{\delta}$:
#
# $$ (J^T J)\,\boldsymbol{\delta} = J^T \mathbf{r}(\mathbf{p}) . $$
#
# Iterating $\mathbf{p} \leftarrow \mathbf{p} + \boldsymbol{\delta}$ is the
# **Gauss–Newton** method. Close to a well-conditioned minimum it converges
# rapidly; far from the minimum, where the model curvature is strong or columns
# of $J$ become nearly collinear, the linearised step overshoots and the
# iteration frequently diverges.
#
# The **Levenberg–Marquardt** algorithm (Levenberg 1944; Marquardt 1963;
# Bevington & Robinson, ch. 8.6) regularises the step with scale-invariant
# diagonal damping:
#
# $$ \bigl(J^T J + \lambda\,\operatorname{diag}(J^T J)\bigr)\,\boldsymbol{\delta} = J^T \mathbf{r}(\mathbf{p}) . $$
#
# When $\lambda$ is large, $\boldsymbol{\delta}$ takes a short, safe step
# scaled along the steepest-descent components of $\chi^2$; as $\lambda \to 0$,
# it smoothly recovers the quadratic Gauss–Newton step. After every trial step
# that lowers $\chi^2$, $\lambda$ is decreased (here by a factor of 10); if a
# trial step would raise $\chi^2$, the step is rejected and $\lambda$ is
# increased until descent is achieved.
#
# > **Numerical Watch-Outs:**
# > - **Finite-difference step scaling:** Central differences for $J_{ik}$ must scale with $\max(1, |p_k|)$ (or parameter uncertainty scales) so parameters of different magnitudes neither underflow machine precision nor incur large truncation errors.
# > - **Parameter sign and permutation symmetries:** Here $\Gamma$ enters the Lorentzian solely through $(\Gamma/2)^2$, so $+\Gamma$ and $-\Gamma$ produce identical $\chi^2$. Unconstrained solvers may converge to $\hat{\Gamma} < 0$; either enforce bounds (`bounds=...`, switching to Trust Region Reflective) or report $|\hat{\Gamma}|$.
# > - **Avoid forming $(J^T J)^{-1}$ directly for covariance:** At convergence, `ep.nonlinear_fit` computes $C_p = (J^T J)^{-1}$ via the singular value decomposition $J = U \Sigma V^T$ as $C_p = V \Sigma^{-2} V^T$, avoiding condition-number squaring (Chapter 19) and flagging rank-deficient Jacobians cleanly.

# %%
def chi2_of(p, xd=x, yd=y, sd=s):
    r = (yd - model(xd, *p)) / sd
    return float(r @ r)


def jac_weighted(p, xd=x, sd=s, h=1e-6):
    J = np.empty((xd.size, p.size))
    for k in range(p.size):
        dp = np.zeros(p.size)
        dp[k] = h * max(1.0, abs(p[k]))
        J[:, k] = (model(xd, *(p + dp)) - model(xd, *(p - dp))) / (2.0 * dp[k]) / sd
    return J


def iterate(p0, damped, n=25, lam=1e-2):
    p = np.array(p0, dtype=float)
    history = [chi2_of(p)]
    for _ in range(n):
        J = jac_weighted(p)
        r = (y - model(x, *p)) / s
        A, g = J.T @ J, J.T @ r
        try:
            if not damped:  # undamped Gauss-Newton
                p = p + np.linalg.solve(A, g)
            else:  # damped Levenberg-Marquardt
                while lam < 1e12:
                    diag_A = np.diag(np.maximum(np.diag(A), 1e-30))
                    p_new = p + np.linalg.solve(A + lam * diag_A, g)
                    if chi2_of(p_new) < history[-1]:
                        p, lam = p_new, lam / 10.0
                        break
                    lam *= 10.0
        except np.linalg.LinAlgError:
            break
        history.append(chi2_of(p))
    return np.array(history), p


start_A = [40.0, 0.0, 0.0, 100.0, 6.8, 3.0]  # peak centroid and width poorly guessed
start_B = [40.0, 0.0, 0.0, 100.0, 1.0, 0.5]  # peak guessed near left boundary of scan
with np.errstate(all="ignore"):
    hist_gn, p_gn = iterate(start_A, damped=False)
hist_lmA, p_lmA = iterate(start_A, damped=True)
hist_lmB, p_lmB = iterate(start_B, damped=True)

print(
    f"start A, Gauss-Newton:        chi2 after 1, 3, 25 steps = "
    f"{hist_gn[1]:.3g}, {hist_gn[3]:.3g}, {hist_gn[-1]:.3g}"
)
print(
    f"start A, Levenberg-Marquardt: chi2 after 1, 3, 25 steps = "
    f"{hist_lmA[1]:.1f}, {hist_lmA[3]:.1f}, {hist_lmA[-1]:.1f};"
    f"  x0 = {p_lmA[4]:.3f}, Gamma = {p_lmA[5]:.3f}"
)
print(
    f"start B, Levenberg-Marquardt: chi2 after 25 steps = {hist_lmB[-1]:.1f};"
    f"  H = {p_lmB[3]:.1f}, x0 = {p_lmB[4]:.3f}, |Gamma| = {abs(p_lmB[5]):.3f}"
)

assert hist_gn[-1] > 1e8, "Undamped Gauss-Newton from start A should diverge strongly"
assert np.all(np.diff(hist_lmA) <= 1e-12), "Levenberg-Marquardt must be monotonically non-increasing in chi2"
assert hist_lmB[-1] > hist_lmA[-1] + 100.0, "Start B must trap LM in a higher-chi2 local minimum"

# %% [markdown]
# From `start_A`, undamped Gauss–Newton overshoots on the very first step and
# diverges to $\chi^2 > 10^8$, whereas Levenberg–Marquardt descends
# monotonically to the global minimum within a handful of iterations. From
# `start_B`, Levenberg–Marquardt also converges smoothly, yet it settles into a
# spurious **local minimum** $(\chi^2 \approx 413)$ in which a peak near the
# edge of the scan conspires with the quadratic background to mimic the flank of
# the data. No local gradient-based optimiser can distinguish a local minimum
# from the global minimum using local derivatives alone.
#
# **Starting values and multistart verification.** Reliable nonlinear fitting
# pairs physically informed starting values with a multistart check. Starting
# values are extracted directly from the data: background level from the median
# yield, centroid $x_0$ from the channel of maximum counts, amplitude $H$ from
# the excess above median, and width $\Gamma$ from the span of channels above
# half-height. We verify against `ep.nonlinear_fit` across $200$ randomised
# starting points.

# %%
fit = ep.nonlinear_fit(model, x, y, s, start_A)
assert np.isclose(hist_lmA[-1], fit.chi2, rtol=1e-4)

chi2_found = []
for _ in range(200):
    st = [40.0, 0.0, 0.0, 100.0, rng.uniform(0.0, 10.0), rng.uniform(0.2, 4.0)]
    g_try = ep.nonlinear_fit(model, x, y, s, st)
    chi2_found.append(g_try.chi2)
chi2_found = np.array(chi2_found)
frac_global = float(np.mean(chi2_found < fit.chi2 + 1e-3))
print(f"random starting points reaching the global minimum: {frac_global:.0%}")
print(f"chi2 at some of the other minima: {np.unique(np.round(chi2_found[chi2_found > fit.chi2 + 1e-3]))[:6]}")

i_max = int(np.argmax(y))
half = y > (y[i_max] + np.median(y)) / 2.0
guess = [float(np.median(y)), 0.0, 0.0, float(y[i_max] - np.median(y)), float(x[i_max]), float(np.ptp(x[half]))]
g_plot = ep.nonlinear_fit(model, x, y, s, guess)
print(
    f"plot-based guess x0 = {guess[4]:.2f}, Gamma = {guess[5]:.2f}  ->  "
    f"chi2 = {g_plot.chi2:.2f} (global minimum {fit.chi2:.2f})"
)
assert abs(g_plot.chi2 - fit.chi2) < 1e-6
assert 0.10 < frac_global < 0.70

# %% [markdown]
# Fewer than half of blind random starting points reach the global minimum; the
# remainder become trapped in local minima with the peak parked at a boundary,
# pushed outside the scan range, or inverted into a dip with $H < 0$. By
# contrast, the simple data-driven initial guess converges directly to the
# global minimum. Convergence of the solver is never by itself proof of a valid
# fit: always inspect the fitted curve against the data and verify that
# $\chi^2 / \nu$ and the weighted residuals behave sensibly.
#
# ## 14.2 The fitted parameters and their linearised covariance
#
# At the converged minimum $\hat{\mathbf{p}}$, expanding $\chi^2(\mathbf{p})$ to
# second order around $\hat{\mathbf{p}}$ while neglecting second derivatives of
# the model yields the asymptotic parameter covariance matrix (Bevington &
# Robinson, ch. 8.5):
#
# $$ C_p = (J^T J)^{-1} = \bigl(J_0^T W J_0\bigr)^{-1} , $$
#
# where $J_0$ is the unweighted Jacobian $\partial y_i / \partial p_k$ and
# $W = \operatorname{diag}(1/\sigma_i^2)$. This covariance is exact only when
# $y(x; \mathbf{p})$ is effectively linear over the region of parameter space
# supported by the data. `ep.nonlinear_fit` evaluates $C_p$ via SVD of the
# converged weighted Jacobian and reports parameter uncertainties, correlations,
# $\chi^2$, and the goodness-of-fit p-value.

# %%
for k, nm in enumerate(names):
    print(f"  {nm:6s} = {fit.params[k]:8.3f} +/- {fit.errors[k]:.3f}    (true {p_strong[k]:g})")
print(f"chi2 = {fit.chi2:.1f} for {fit.dof} degrees of freedom, p = {fit.p_value:.2f}")
print("correlation matrix:")
print(np.array2string(fit.correlation, precision=2, suppress_small=True))

assert np.all(np.abs(fit.params - p_strong) < 2.0 * fit.errors)
assert fit.correlation[3, 5] < -0.35, "Height H and width Gamma must be negatively correlated"
assert abs(fit.correlation[4, 5]) < 0.15, "Centroid x0 and width Gamma should be nearly uncorrelated"

# %% [markdown]
# The fit is statistically consistent with the generating model, with $\chi^2$
# close to the $\nu = 55$ degrees of freedom and every parameter within $1.2$
# standard uncertainties of its true value. The correlation matrix reflects the
# geometry of a peak on a curved background: the width $\Gamma$ correlates
# negatively with the background intercept $b_0$ and positively with the
# curvature $b_2$, because broadening the Lorentzian wings trades off against
# lowering and curving the background; $\Gamma$ is also negatively correlated
# with the peak height $H$. Because the peak sits near the symmetry centre of
# the scan, the centroid $x_0$ is nearly orthogonal to all amplitude, width,
# and even-background parameters.
#
# ## 14.3 Testing linearisation: profile $\Delta\chi^2$ intervals and contours
#
# An uncertainty interval that does not rely on linearising the model is
# obtained from the **profile $\chi^2$ curve**. Fixing a single parameter $p_k$
# at a trial value and re-minimising $\chi^2$ over all remaining $m - 1$
# nuisance parameters defines $\chi^2_{\min}(p_k)$. By Wilks' likelihood-ratio
# theorem (Section 7.4; Avni 1976; Bevington & Robinson, ch. 11.5), the set of
# values satisfying
#
# $$ \Delta\chi^2(p_k) = \chi^2_{\min}(p_k) - \chi^2_{\min} \le 1 $$
#
# forms a $68.3\,\%$ confidence interval for $p_k$ alone, while
# $\Delta\chi^2 \le 4$ forms a $95.4\,\%$ interval. For a *joint* two-parameter
# confidence region on $(p_j, p_k)$, $\Delta\chi^2$ follows a $\chi^2$
# distribution with $2$ degrees of freedom, giving thresholds
# $\Delta\chi^2 = 2.30$ for $68.3\,\%$ and $\Delta\chi^2 = 6.18$ for $95.4\,\%$.
# When linearisation holds, $\Delta\chi^2(p_k) = (p_k - \hat{p}_k)^2 / \sigma_k^2$
# is an exact parabola; asymmetry or curvature deviation directly diagnoses
# breakdown of the quadratic approximation, as implemented in the MINOS routine
# of CERN's MINUIT package (James 2006).

# %%
from scipy.optimize import brentq

fit_w = ep.nonlinear_fit(model, x, y_w, s_w, p_weak)


def profile(fit_res, k, values, xd, yd, sd):
    """Delta chi^2 with parameter k fixed at each entry of `values`, others refitted."""
    out = []
    p_free0 = np.delete(fit_res.params, k)
    for v in values:
        def m(xx, *q, v=v):
            return model(xx, *np.insert(np.array(q), k, v))

        out.append(ep.nonlinear_fit(m, xd, yd, sd, p_free0).chi2 - fit_res.chi2)
    return np.array(out)


def crossing(fit_res, k, xd, yd, sd, level=1.0):
    p_hat, err = fit_res.params[k], fit_res.errors[k]
    f_obj = lambda v: profile(fit_res, k, [v], xd, yd, sd)[0] - level
    return float(brentq(f_obj, p_hat - 3.0 * err, p_hat)), float(brentq(f_obj, p_hat, p_hat + 4.5 * err))


z = np.linspace(-2.6, 2.6, 27)
prof = {}
asym_ratios = {}
for label, f_, yd, sd in (("strong", fit, y, s), ("weak", fit_w, y_w, s_w)):
    prof[label] = profile(f_, 5, f_.params[5] + z * f_.errors[5], x, yd, sd)
    lo, hi = crossing(f_, 5, x, yd, sd)
    G_hat, e_G = f_.params[5], f_.errors[5]
    asym_ratios[label] = (hi - G_hat) / (G_hat - lo)
    print(
        f"{label:6s} peak: Gamma = {G_hat:.3f} +/- {e_G:.3f};  Delta chi2 = 1 interval [{lo:.3f}, {hi:.3f}]"
        f" = {G_hat:.3f} -{G_hat - lo:.3f} +{hi - G_hat:.3f} (upper/lower = {asym_ratios[label]:.2f})"
    )

assert abs(asym_ratios["strong"] - 1.0) < 0.12
assert asym_ratios["weak"] > 1.25

# %% [markdown]
# For the strong resonance, the upper and lower profile half-widths agree with
# $\sigma_\Gamma$ to within a few per cent: the parabolic approximation is
# accurate. For the weak resonance, $\Gamma$ has a relative uncertainty near
# $25\,\%$ and the profile is distinctly asymmetric: the upper half-interval is
# notably longer than the lower half-interval because a broader, shallower peak
# trades off more easily against the quadratic background than a sharp spike. We
# now compute the full 2D joint profile surface $\Delta\chi^2(x_0, \Gamma)$ for
# the weak peak and compare its $68.3\,\%$ and $95.4\,\%$ contours against the
# Gaussian covariance ellipses implied by $C_p$.

# %%
gx = fit_w.params[4] + fit_w.errors[4] * np.linspace(-3.0, 3.0, 33)
gG = fit_w.params[5] + fit_w.errors[5] * np.linspace(-2.8, 4.6, 37)
D = np.empty((gG.size, gx.size))
for i, G_val in enumerate(gG):
    for j, x0_val in enumerate(gx):
        def m(xx, b0, b1, b2, H, x0_val=x0_val, G_val=G_val):
            return model(xx, b0, b1, b2, H, x0_val, G_val)

        D[i, j] = ep.nonlinear_fit(m, x, y_w, s_w, fit_w.params[:4]).chi2 - fit_w.chi2

Cxy = fit_w.cov[np.ix_([4, 5], [4, 5])]
Ci = np.linalg.inv(Cxy)
dX, dG = np.meshgrid(gx - fit_w.params[4], gG - fit_w.params[5])
D_lin = Ci[0, 0] * dX**2 + 2.0 * Ci[0, 1] * dX * dG + Ci[1, 1] * dG**2
print(f"weak peak: grid of {D.size} profile fits computed; minimum Delta chi2 on grid = {D.min():.3f}")
assert D.min() < 0.05

# %% [markdown]
# ## 14.4 Derived observables and reparametrisation: integrated peak area
#
# Often the physical measurand of interest—such as a reaction cross-section or
# transition intensity—is the integrated Lorentzian area
#
# $$ A = \int_{-\infty}^{\infty} \frac{H\,(\Gamma/2)^2}{(x - x_0)^2 + (\Gamma/2)^2}\,\mathrm{d}x = \frac{\pi}{2}\,H\,\Gamma , $$
#
# rather than $H$ or $\Gamma$ individually. We compare three ways to evaluate
# $u(A)$:
#
# 1. **Full covariance propagation** (Section 12.1), $u_{\mathrm{full}}(A) = \sqrt{\mathbf{g}^T C_{H,\Gamma}\,\mathbf{g}}$ with gradient $\mathbf{g} = (\pi\Gamma/2,\; \pi H/2)^T$;
# 2. **Correlation-neglecting propagation**, dropping the off-diagonal covariance $\operatorname{cov}(H, \Gamma)$;
# 3. **Direct model reparametrisation**, substituting $H = 2A/(\pi\Gamma)$ into the model and refitting with $A$ as a primary parameter.
#
# Methods 1 and 3 are mathematically identical to first order (Tellinghuisen
# 2001) because a smooth change of coordinates leaves the minimum and local
# curvature invariant while transforming the Jacobian by the chain rule.
# Reparametrisation also enables direct 1D profile $\chi^2$ intervals on $A$
# itself (Exercise 4).

# %%
H_hat, G_hat = fit.params[3], fit.params[5]
area = float(np.pi * H_hat * G_hat / 2.0)
g_vec = np.array([np.pi * G_hat / 2.0, np.pi * H_hat / 2.0])
C_HG = fit.cov[np.ix_([3, 5], [3, 5])]
u_full = float(np.sqrt(g_vec @ C_HG @ g_vec))
u_nocorr = float(np.sqrt(g_vec @ np.diag(np.diag(C_HG)) @ g_vec))


def model_area(xx, b0, b1, b2, A, x0, G):
    return model(xx, b0, b1, b2, 2.0 * A / (np.pi * G), x0, G)


fit_A = ep.nonlinear_fit(model_area, x, y, s, [*fit.params[:3], area, *fit.params[4:]])
print(f"area = {area:.1f} counts*channel  (true {np.pi * p_strong[3] * p_strong[5] / 2.0:.1f})")
print(f"  1. full covariance:          u = {u_full:.2f}")
print(f"  2. correlation ignored:      u = {u_nocorr:.2f}")
print(f"  3. refit with area as param: A = {fit_A.params[3]:.1f} +/- {fit_A.errors[3]:.2f}")
print(f"correlation of H and Gamma: {fit.correlation[3, 5]:+.2f}")

assert np.isclose(fit_A.params[3], area, rtol=1e-4)
assert np.isclose(fit_A.errors[3], u_full, rtol=2e-3)
assert u_nocorr > 1.25 * u_full

# %% [markdown]
# Because $H$ and $\Gamma$ are negatively correlated $(r_{H,\Gamma} \approx -0.58)$,
# statistical fluctuations that push the fitted height upward simultaneously pull
# the fitted width downward, partially cancelling in their product. Ignoring
# that covariance overstates $u(A)$ by roughly $30\,\%$, whereas refitting the
# reparametrised model reproduces the full covariance propagation to four
# significant figures.
#
# ## 14.5 Frequentist coverage verification by Monte Carlo simulation
#
# The decisive verification of any uncertainty procedure is whether its nominal
# $68.3\,\%$ intervals cover the true generating parameter at the claimed rate
# across repeated synthetic experiments. Below we simulate $1000$ independent
# realisations for both the strong and weak peaks, recording the parameter
# **pulls** $(\hat{p}_k - p_k)/\sigma_k$ and testing whether the true width
# $\Gamma_{\mathrm{true}}$ satisfies $\Delta\chi^2(\Gamma_{\mathrm{true}}) \le 1$.

# %%
def coverage_study(p_true, n_trials, gen):
    pulls, prof_in, prof_side = [], [], []
    for _ in range(n_trials):
        yd, sd = simulate(p_true, gen)
        f_ = ep.nonlinear_fit(model, x, yd, sd, p_true)
        pulls.append((f_.params - p_true) / f_.errors)
        d = profile(f_, 5, [p_true[5]], x, yd, sd)[0]
        prof_in.append(d <= 1.0)
        prof_side.append(np.sign(f_.params[5] - p_true[5]))
    return np.array(pulls), np.array(prof_in), np.array(prof_side)


cov_stats = {}
for label, p_true in (("strong", p_strong), ("weak", p_weak)):
    pulls, prof_in, side = coverage_study(p_true, 1000, rng)
    cov_stats[label] = (pulls, prof_in, side)
    print(f"{label} peak, 1000 synthetic datasets:")
    print(
        "   fraction with |pull| < 1: "
        + ", ".join(f"{nm} {c:.2f}" for nm, c in zip(names, np.mean(np.abs(pulls) < 1.0, axis=0)))
    )
    miss_above_sym = float(np.mean(pulls[:, 5] < -1.0))
    miss_below_sym = float(np.mean(pulls[:, 5] > 1.0))
    miss_above_prof = float(np.mean(~prof_in & (side < 0)))
    miss_below_prof = float(np.mean(~prof_in & (side > 0)))
    print(
        f"   Gamma: pull mean {pulls[:, 5].mean():+.2f}, sd {pulls[:, 5].std():.2f};"
        f"  symmetric misses: true above {miss_above_sym:.3f}, below {miss_below_sym:.3f}"
    )
    print(
        f"   Gamma, profile interval: covers {prof_in.mean():.3f};"
        f"  misses: true above {miss_above_prof:.3f}, below {miss_below_prof:.3f}"
    )

assert 0.63 <= float(np.mean(np.abs(cov_stats["strong"][0][:, 5]) < 1.0)) <= 0.73
weak_pulls, weak_prof_in, weak_side = cov_stats["weak"]
sym_imbalance = abs(float(np.mean(weak_pulls[:, 5] < -1.0)) - float(np.mean(weak_pulls[:, 5] > 1.0)))
prof_imbalance = abs(float(np.mean(~weak_prof_in & (weak_side < 0))) - float(np.mean(~weak_prof_in & (weak_side > 0))))
assert prof_imbalance < sym_imbalance, "Profile interval must balance upper and lower tail misses better than +/- sigma"

# %%
c_strong = ep.COLORS["cobalt"]
c_weak = ep.COLORS["crimson"]
c_alt = ep.COLORS["coral"]

fig, axes = ep.figure(2, 2, height=7.2)

ax = axes[0, 0]
xf = np.linspace(0.0, 10.0, 400)
ax.errorbar(x, y, s, fmt="o", ms=3.2, color=c_strong, lw=0.8, label="strong peak")
ax.errorbar(x, y_w, s_w, fmt="s", ms=3.0, color=c_weak, lw=0.8, label="weak peak")
ax.plot(xf, model(xf, *fit.params), color=c_strong, lw=1.6)
ax.plot(xf, model(xf, *fit_w.params), color=c_weak, lw=1.6)
bg = fit.params.copy()
bg[3] = 0.0
ax.plot(xf, model(xf, *bg), "--", color=c_strong, lw=1.1, label="fitted background")
ax.set_xlabel("channel $x$ (channel)")
ax.set_ylabel("count yield $y$ (counts)")
ax.legend(loc="upper left")
ep.panel_label(ax, "(a)", x=0.88, y=0.95)

ax = axes[0, 1]
with np.errstate(all="ignore"):
    gn_plot = np.where(np.isfinite(hist_gn), hist_gn, np.nan)
    ax.semilogy(np.arange(hist_gn.size), gn_plot, "o-", ms=3.2, color=c_weak, label="Gauss–Newton, start A")
ax.semilogy(np.arange(hist_lmA.size), hist_lmA, "o-", ms=3.2, color=c_strong, label="Levenberg–Marquardt, start A")
ax.semilogy(np.arange(hist_lmB.size), hist_lmB, "s-", ms=3.2, color=c_alt, label="Levenberg–Marquardt, start B")
ax.axhline(fit.dof, color="#333333", ls=":", lw=1.1, label=r"degrees of freedom $\nu$")
ax.set_xlabel("iteration (-)")
ax.set_ylabel(r"objective $\chi^2$ (-)")
ax.set_ylim(10.0, 2e6)
ax.legend(loc="upper right")
ep.panel_label(ax, "(b)", x=0.88, y=0.22)

ax = axes[1, 0]
ax.contour(gx, gG, D, levels=[2.30, 6.18], colors=[c_weak], linewidths=1.5)
ax.contour(gx, gG, D_lin, levels=[2.30, 6.18], colors=["#222222"], linestyles="--", linewidths=1.0)
ax.plot(fit_w.params[4], fit_w.params[5], "+", color=c_weak, ms=9, mew=1.6)
ax.plot(p_weak[4], p_weak[5], "*", color="#222222", ms=8)
ax.plot([], [], color=c_weak, lw=1.5, label=r"profile $\Delta\chi^2 = 2.30, 6.18$")
ax.plot([], [], "--", color="#222222", lw=1.0, label="linearised ellipses")
ax.set_xlabel(r"position $x_0$ (channel)")
ax.set_ylabel(r"width $\Gamma$ (channel)")
ax.set_ylim(gG[0], gG[-1] + 0.65)
ax.legend(loc="upper left")
ep.panel_label(ax, "(c)", x=0.88, y=0.14)

ax = axes[1, 1]
ax.plot(z, z**2, ":", color="#222222", lw=1.2, label="quadratic parabola")
ax.plot(z, prof["strong"], color=c_strong, lw=1.7, label="strong peak")
ax.plot(z, prof["weak"], color=c_weak, lw=1.7, label="weak peak")
ax.axhline(1.0, color="#666666", lw=0.8, ls="--")
ax.set_xlabel(r"normalised shift $(\Gamma - \hat{\Gamma})/\sigma_\Gamma$ (-)")
ax.set_ylabel(r"profile $\Delta\chi^2$ (-)")
ax.set_ylim(0.0, 6.2)
ax.legend(loc="upper center")
ep.panel_label(ax, "(d)", x=0.88, y=0.14)
plt.show()

# %% [markdown]
# ### How to Read the Figures
#
# - **Panel (a) — Synthetic recovery of strong and weak resonances:** Circle and square markers show single synthetic realisations $(x_i, y_i \pm \sigma_i)$ generated from `simulate(p_strong)` and `simulate(p_weak)`; solid curves show the converged `ep.nonlinear_fit` models and the dashed curve isolates the quadratic background component of the strong-peak fit.
# - **Panel (b) — Solver convergence histories:** Objective $\chi^2$ versus iteration index from `iterate`. Undamped Gauss–Newton from `start_A` overshoots immediately above $10^6$, whereas Levenberg–Marquardt from `start_A` reaches the global minimum near $\nu = 55$ (dotted horizontal line) and from `start_B` stalls in a local minimum at $\chi^2 \approx 413$.
# - **Panel (c) — Joint 2D confidence contours for the weak peak:** Solid crimson contours mark exact re-optimised profile thresholds $\Delta\chi^2(x_0, \Gamma) \in \{2.30, 6.18\}$ (with $68.3\,\%$ and $95.4\,\%$ joint regions); dashed black ellipses show the quadratic approximation from $C_p$; the cross marks $(\hat{x}_0, \hat{\Gamma})$ and the star marks the true generating point $(5.6, 1.2)$ channel.
# - **Panel (d) — 1D profile nonlinearity check:** Profile $\Delta\chi^2(\Gamma)$ plotted against normalised displacement $(\Gamma - \hat{\Gamma})/\sigma_\Gamma$. The strong peak closely tracks the exact linear-theory parabola $z^2$ (dotted), whereas the weak peak bends shallower for $\Gamma > \hat{\Gamma}$ and steeper for $\Gamma < \hat{\Gamma}$.
#
# ## Summary and Self-Check Questions
#
# - Nonlinear least-squares models require iterative minimisation. Levenberg–Marquardt stabilises Gauss–Newton far from the minimum, yet local solvers still require data-driven starting values and multistart checks to avoid spurious local minima.
# - The linearised covariance $C_p = (J^T J)^{-1}$ at convergence encodes physical trade-offs between peak and background parameters; full off-diagonal terms must be retained when propagating uncertainty to derived quantities such as integrated peak area.
# - Profile intervals $\Delta\chi^2 \le 1$ (and $\Delta\chi^2 \le 2.30$ jointly for two parameters) remain valid under smooth nonlinear reparametrisations and capture parameter asymmetry when signal-to-noise is low.
#
# > **Self-Check Question 1:** Why does Levenberg–Marquardt guarantee non-increasing $\chi^2$ steps when the linearised Gauss–Newton step overshoots?
# > *Answer:* Adding $\lambda\,\operatorname{diag}(J^T J)$ shrinks the step length and rotates it toward the negative gradient $-\nabla\chi^2$ as $\lambda$ increases. Because $-\nabla\chi^2$ is a strict descent direction whenever $\nabla\chi^2 \ne \mathbf{0}$, sufficiently large $\lambda$ is guaranteed by Taylor's theorem to reduce $\chi^2$.
#
# > **Self-Check Question 2:** Why is the uncertainty of the integrated Lorentzian area $A = \pi H \Gamma / 2$ smaller than the naive quadrature formula $(\pi/2)\sqrt{(\Gamma\sigma_H)^2 + (H\sigma_\Gamma)^2}$ predicts?
# > *Answer:* Height $H$ and width $\Gamma$ have a strong negative correlation $(r_{H,\Gamma} \approx -0.58)$: perturbations that increase $H$ simultaneously decrease $\Gamma$ to preserve the fit across the peak core and flanks, so $2\,(\partial A/\partial H)(\partial A/\partial\Gamma)\,\operatorname{cov}(H, \Gamma) < 0$ subtracts from the variance of $A$.
#
# > **Self-Check Question 3:** Why does the $\Delta\chi^2 = 1$ profile interval for $\Gamma$ extend further above $\hat{\Gamma}$ than below $\hat{\Gamma}$ for a weak peak on a curved background?
# > *Answer:* Widening the peak lowers its curvature so the quadratic background parameters $(b_0, b_2)$ can absorb part of the change with only a modest rise in $\chi^2$, whereas narrowing $\Gamma$ concentrates the peak onto fewer channels where residuals climb steeply.
#
# ## References
#
# * Y. Avni, "Energy spectra of X-ray clusters of galaxies", *Astrophys. J.* **210**, 642 (1976).
# * P. R. Bevington and D. K. Robinson, *Data Reduction and Error Analysis for the Physical Sciences*, 3rd ed. (McGraw-Hill, 2003), ch. 8, 9 and 11.5.
# * F. James, *Statistical Methods in Experimental Physics*, 2nd ed. (World Scientific, 2006), ch. 9.
# * K. Levenberg, "A method for the solution of certain non-linear problems in least squares", *Q. Appl. Math.* **2**, 164 (1944).
# * D. W. Marquardt, "An algorithm for least-squares estimation of nonlinear parameters", *J. Soc. Ind. Appl. Math.* **11**, 431 (1963).
# * W. H. Press, S. A. Teukolsky, W. T. Vetterling and B. P. Flannery, *Numerical Recipes*, 3rd ed. (Cambridge University Press, 2007), ch. 15.4–15.6.
# * M. Rouaud, *Probability, Statistics and Estimation: Propagation of Uncertainties in Experimental Measurement* (2017), ch. II.D.
# * J. Tellinghuisen, "Statistical error propagation", *J. Phys. Chem. A* **105**, 3917 (2001).
#
# ## Exercises
#
# 1. Fit the strong-peak data with the background written in powers of $x$
#    instead of $u = x - 5$. Compare the correlation matrices and the number
#    of function evaluations.
# 2. Replace the Lorentzian by a Gaussian of the same full width at half
#    maximum $\Gamma$. Which parameter correlations change, and why?
# 3. Reduce the peak height step by step from $150$ to $20$ counts and plot,
#    against the height, the asymmetry ratio of the $\Delta\chi^2 = 1$ profile
#    interval of $\Gamma$ and the fraction of random starting points that find
#    the global minimum.
# 4. Find the profile $\Delta\chi^2 = 1$ interval of the integrated area $A$
#    for the weak peak using the reparametrised model `model_area`, and compare
#    it with the symmetric linearised interval $\hat{A} \pm \sigma_A$.
# 5. Derive the Gauss–Newton normal equations from the stationarity condition
#    $\partial\chi^2/\partial\boldsymbol{\delta} = \mathbf{0}$ for the
#    linearised model and verify your formula numerically against a single step
#    of `iterate(..., damped=False)` near the converged minimum.
#
# [Worked Solutions →](../../solutions/14_solutions.ipynb)

# %% [markdown]
# * * *
#
# **Previous:** [13. Fit parameters and their covariance](13_fit_parameter_covariance.ipynb) &nbsp;·&nbsp; **Next:** [15. Fitting counts: maximum likelihood](15_maximum_likelihood_fitting.ipynb)
