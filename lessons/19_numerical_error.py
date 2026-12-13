# %% [markdown]
# # 19. Numerical error
#
# **Track:** advanced &nbsp;·&nbsp; **Prerequisites:** Chapters 3, 12 and 18
#
# **Reading:** Bevington & Robinson, Appendix A.3 · Press et al., *Numerical Recipes*, ch. 1.1 and 5.7 · Higham, *Accuracy and Stability of Numerical Algorithms*, ch. 1–2
#
# Modern experimental and computational results pass through floating-point
# algorithms between sensor acquisition and final reporting, and the numerical
# pipeline introduces deterministic and stochastic errors of its own:
#
# - **Floating-point rounding and cancellation error:** IEEE 754 binary64 numbers retain $53$ significand bits (with $\approx 16$ decimal digits), and subtracting nearly equal quantities amplifies relative round-off dramatically;
# - **Matrix ill-conditioning:** Poorly centred polynomial bases amplify both data noise and round-off by the condition number $\kappa(A)$ — or $\kappa(A)^2$ when normal equations $A^T A$ are formed explicitly;
# - **Truncation and discretisation error:** Finite-difference Jacobians, quadrature rules, and ODE/MD time integrators replace continuum operators with step size $h$, trading $O(h^p)$ truncation error against $O(u / h)$ round-off or secular energy drift.
#
# Unlike physical instrument noise, numerical error is directly controllable and
# verifiable by the analyst. This chapter establishes how to diagnose, bound,
# extrapolate, and enter numerical error into an uncertainty budget.
#
# ## Learning Objectives
#
# By the end of this chapter, you will be able to:
# - **Conceptual:** Explain subtractive cancellation, problem conditioning versus algorithmic stability, the truncation–round-off trade-off in finite differences, asymptotic observed convergence order, and symplectic energy boundedness in long integrations.
# - **Algorithmic:** Implement Welford's one-pass variance recurrence, QR/SVD versus normal-equation polynomial solvers, optimal central-difference step sizing, three-grid Richardson extrapolation, and velocity-Verlet versus RK4 pendulum integrators in NumPy.
# - **Verification:** Quantitatively verify $O(u(\bar{x}/s)^2)$ variance cancellation scaling, $\kappa(A^T A) = \kappa(A)^2 > 10^{20}$ normal-equation breakdown on uncentred years, $O(u^{2/3})$ central-difference accuracy at $h = 10^{-5}$, Roache observed order $p \approx 4$ for RK4, and bounded symplectic energy error over $1000\text{ s}$.
#
# ## Physical Principles of Floating-Point, Conditioning and Discretisation Error
#
# ### 19.1 Unit round-off, condition number, and asymptotic truncation laws
#
# In IEEE 754 double precision (`binary64`), every nonzero real number within
# normal range is stored with a 53-bit significand, bounding the unit round-off
# at $u = 2^{-53} \approx 1.11 \times 10^{-16}$ and the spacing above unity
# (machine epsilon) at $\varepsilon_{\mathrm{mach}} = 2u = 2^{-52} \approx 2.22 \times 10^{-16}$
# (Goldberg 1991).
#
# The sensitivity of a mathematical problem $y = f(x)$ to small input
# perturbations—whether measurement noise or representation round-off—is
# governed by its relative **condition number**
#
# $$ \kappa_f(x) = \left|\frac{x\,f'(x)}{f(x)}\right| , $$
#
# which coincides identically with the magnitude of the elasticity $|E|$ of
# Section 18.1. For a full-rank linear least-squares design matrix $A$, the
# 2-norm condition number $\kappa(A) = \sigma_{\max}(A)/\sigma_{\min}(A)$ bounds
# coefficient sensitivity, while forming the normal matrix $A^T A$ squares the
# condition number to $\kappa(A^T A) = \kappa(A)^2$ (Higham 2002).
#
# When an operator is approximated with discretisation parameter $h > 0$ by a
# smooth scheme of formal order $p$, its asymptotic expansion reads
# $f_h = f_{\mathrm{exact}} + C h^p + O(h^{p+1})$. Combining three nested grids
# $(h, r h, r^2 h)$ with refinement ratio $r > 1$ determines both the empirical
# **observed order of convergence** (Roache 1998) and the **Richardson
# extrapolation** error estimate (Richardson 1911) without knowing
# $f_{\mathrm{exact}}$ a priori:
#
# $$ \hat{p} = \frac{\ln\bigl[(f_{r^2 h} - f_{r h}) / (f_{r h} - f_h)\bigr]}{\ln r} , \qquad \hat{E}(h) = \frac{f_h - f_{r h}}{r^p - 1} , \qquad f_{\mathrm{Rich}} = f_h + \hat{E}(h) . $$
#
# For long-time Hamiltonian dynamics of a nonlinear planar pendulum of mass
# $m = 1\text{ kg}$, length $L = 1\text{ m}$, and reduced gravity
# $g / L = 1\text{ s}^{-2}$ $(\ddot{\theta} = -\sin\theta)$, the total
# mechanical energy $E(\theta, \dot{\theta}) = \tfrac{1}{2}\dot{\theta}^2 - \cos\theta$
# (in joules) is an exact invariant of the continuum ODE whose preservation tests
# geometric structure over hundreds of periods (Hairer, Lubich & Wanner 2006).
#
# | Symbol | Meaning | Units |
# |---|---|---|
# | $u, \varepsilon_{\mathrm{mach}}$ | IEEE 754 binary64 unit round-off $2^{-53}$ and machine epsilon $2^{-52}$ | (-), (-) |
# | $\bar{x} / s$ | Offset-to-spread ratio in sample variance evaluation | (-) |
# | $\kappa(A)$ | Spectral 2-norm condition number $\sigma_{\max}(A)/\sigma_{\min}(A)$ | (-) |
# | $h, h_{\mathrm{opt}}$ | Finite-difference or ODE step size and round-off/truncation optimum | (-) or s |
# | $p, \hat{p}$ | Formal and three-grid observed order of convergence | (-), (-) |
# | $\theta(t), \dot{\theta}(t)$ | Pendulum angular displacement and angular velocity | rad, rad/s |
# | $E(t)$ | Mechanical energy $\tfrac{1}{2}\dot{\theta}^2 - \cos\theta$ (with $m = 1\text{ kg}, L = 1\text{ m}, g = 1\text{ m s}^{-2}$ units) | J |

# %%
rng = np.random.default_rng(119)

eps64 = float(np.finfo(float).eps)
eps32 = float(np.finfo(np.float32).eps)
print(f"machine epsilon (binary64): {eps64:.3e};  single precision (binary32): {eps32:.3e}")
print(f"0.1 + 0.2 == 0.3: {0.1 + 0.2 == 0.3};  residual {(0.1 + 0.2) - 0.3:+.2e}")
print(f"1e16 + 1.0 - 1e16 = {(1e16 + 1.0) - 1e16:.1f}")

assert eps64 < 2.5e-16 and (1e16 + 1.0) - 1e16 == 0.0

# %% [markdown]
# ## Inside the Algorithm: Welford Recurrence, Central Differences, and Grid Extrapolation
#
# Before applying package utilities such as `ep.jacobian`, `ep.observed_order`,
# and `ep.richardson`, we examine the three core numerical stabilization patterns
# side by side:
#
# 1. **Welford's single-pass variance update (Welford 1962; Chan, Golub & LeVeque 1983):**
#    Evaluating $s^2 = (N - 1)^{-1}[\sum x_i^2 - N\bar{x}^2]$ subtracts two numbers
#    of magnitude $N\bar{x}^2$ whose leading digits match to $(\bar{x}/s)^2$,
#    losing all precision once $\bar{x}/s \gtrsim 10^8$. Updating running mean
#    $m_k = m_{k-1} + (x_k - m_{k-1})/k$ and centred sum of squares
#    $M_{2,k} = M_{2,k-1} + (x_k - m_{k-1})(x_k - m_k)$ keeps every intermediate
#    difference at scale $O(s)$ in a single pass.
# 2. **Optimal central-difference step sizing (`ep.jacobian`):**
#    For $D_c(h) = [f(x + h) - f(x - h)]/(2h)$, Taylor truncation contributes
#    $\tfrac{1}{6}h^2 |f'''(x)|$ while function round-off $\pm u|f(x)|$ contributes
#    $\approx u|f(x)|/h$. Minimising $C_2 h^2 + C_{-1} h^{-1}$ sets
#    $h_{\mathrm{opt}} \sim u^{1/3}|x| \approx 5\times 10^{-6}|x|$ with minimum
#    relative error $O(u^{2/3}) \approx 10^{-11}$, motivating `rel_step=1e-5` in
#    `ep.jacobian`.
# 3. **Monotone three-grid order verification (`ep.observed_order`, `ep.richardson`):**
#    Richardson's error formula $(f_h - f_{2h})/(2^p - 1)$ is trustworthy *only*
#    inside the asymptotic regime where $(f_{4h} - f_{2h})$ and $(f_{2h} - f_h)$
#    share the same sign and yield $\hat{p} \approx p$.
#
# > **Numerical Watch-Outs:**
# > - **Never use $\sum x_i^2 - N\bar{x}^2$ on offset data:** For a $1\text{ m}$ length measured to $1\ \mu\text{m}$ $(\bar{x}/s = 10^6)$, one-pass $\sum x_i^2 - N\bar{x}^2$ loses $12$ of $16$ digits and can return *negative* sample variances when $\bar{x}/s \ge 10^8$.
# > - **Finite-difference step underflow on noisy inner solvers:** If $f(x)$ is itself output by an iterative PDE or root solver converged to tolerance $\tau_{\mathrm{sol}} = 10^{-8} \gg u$, replace $u$ by $\tau_{\mathrm{sol}}$: the optimal central-difference step rises to $\tau_{\mathrm{sol}}^{1/3}|x| \approx 2\times 10^{-3}|x|$.
# > - **Sign-reversal guard in `ep.observed_order`:** At coarse steps where oscillatory ODE errors cross zero, $(f_{4h} - f_{2h})(f_{2h} - f_h) \le 0$ makes $\ln[(f_{4h}-f_{2h})/(f_{2h}-f_h)]$ undefined; `ep.observed_order` raises `ValueError` deliberately rather than reporting meaningless orders.
#
# ## 19.2 Subtractive cancellation in sample variance

# %%
def var_textbook(arr):
    n = arr.size
    return float((np.sum(arr**2) - n * np.mean(arr) ** 2) / (n - 1))


def var_two_pass(arr):
    return float(np.sum((arr - arr.mean()) ** 2) / (arr.size - 1))


def var_welford(arr):
    mean_k, m2_k = 0.0, 0.0
    for k, xi in enumerate(arr, start=1):
        d = float(xi) - mean_k
        mean_k += d / k
        m2_k += d * (float(xi) - mean_k)
    return float(m2_k / (arr.size - 1))


offsets = np.logspace(0.0, 10.0, 21)
noise = rng.normal(0.0, 1.0, 1000)
v_true = float(np.var(noise, ddof=1))
rel_err = {"one-pass textbook": [], "two-pass": [], "Welford": []}
for off in offsets:
    x_shifted = off + noise
    for key, fn_v in zip(rel_err, (var_textbook, var_two_pass, var_welford)):
        rel_err[key].append(abs(fn_v(x_shifted) - v_true) / v_true)
rel_err = {k: np.maximum(np.array(v), 1e-17) for k, v in rel_err.items()}

for off_probe in (1e3, 1e6, 1e8):
    j = int(np.argmin(np.abs(offsets - off_probe)))
    print(
        f"offset/spread = {offsets[j]:.0e}: rel. error  textbook {rel_err['one-pass textbook'][j]:.1e},"
        f"  two-pass {rel_err['two-pass'][j]:.1e},  Welford {rel_err['Welford'][j]:.1e}"
    )

j_1e8 = int(np.argmin(np.abs(offsets - 1e8)))
assert rel_err["one-pass textbook"][j_1e8] > 0.5, "One-pass textbook variance fails completely at offset 1e8"
assert rel_err["two-pass"][j_1e8] < 1e-7 and rel_err["Welford"][j_1e8] < 1e-7

# %% [markdown]
# ## 19.3 Matrix conditioning and polynomial centering in least squares
#
# Fitting a cubic polynomial to $21$ exact noise-free annual observations
# $t \in \{2000, \dots, 2020\}$ illustrates how coordinate choice and linear
# algebra interact. With raw calendar years, columns $[1, t, t^2, t^3]$ point in
# nearly the same direction $(\kappa(A) \sim 10^{12})$, and squaring into normal
# equations produces $\kappa(A^T A) > 10^{20} \gg 1/u$, destroying all $16$
# digits. Centering and scaling to $(t - 2010)/10$ lowers $\kappa(A)$ below $10$
# so both orthogonal QR/SVD (`np.linalg.lstsq`) and normal equations recover
# machine precision (reinforcing Section 13.3).

# %%
from numpy.polynomial import Polynomial

years = np.arange(2000, 2021, dtype=float)
cubic = Polynomial([5.0, 0.3, -0.02, 0.001])
y_data = cubic(years - 2010.0)

print("variable               cond(A)   cond(A^T A)   relative error of fitted coefficients")
print("                                                normal equations      QR/SVD lstsq")
cond_records = {}
err_records = {}
for label, c_shift, sc in (
    ("year as is", 0.0, 1.0),
    ("year - 1900", 1900.0, 1.0),
    ("year - 2010", 2010.0, 1.0),
    ("(year - 2010)/10", 2010.0, 10.0),
):
    t_var = (years - c_shift) / sc
    exact = cubic(Polynomial([c_shift - 2010.0, sc])).coef
    A = np.vander(t_var, 4, increasing=True)
    cond_a = float(np.linalg.cond(A))
    cond_ata = float(np.linalg.cond(A.T @ A))
    p_ne = np.linalg.solve(A.T @ A, A.T @ y_data)
    p_qr = np.linalg.lstsq(A, y_data, rcond=None)[0]

    def rel_coef_err(q, ref=exact):
        return float(np.linalg.norm(q - ref) / np.linalg.norm(ref))

    e_ne, e_qr = rel_coef_err(p_ne), rel_coef_err(p_qr)
    cond_records[label] = (cond_a, cond_ata)
    err_records[label] = (e_ne, e_qr)
    print(f"{label:18s}   {cond_a:8.1e}   {cond_ata:8.1e}         {e_ne:8.1e}            {e_qr:8.1e}")

assert cond_records["year as is"][1] > 1e20, "Uncentred normal matrix A^T A must have condition number > 1e20"
assert cond_records["(year - 2010)/10"][1] < 100.0
assert err_records["year - 1900"][1] < 1e-3 * err_records["year - 1900"][0], "QR/SVD must outperform normal equations on year-1900"
assert err_records["(year - 2010)/10"][1] < 1e-14

# %% [markdown]
# ## 19.4 Numerical differentiation: balancing truncation against round-off
#
# Differentiating $f(x) = x e^x$ at $x_0 = 1$ (exact derivative $f'(1) = 2e$,
# third derivative $f'''(1) = 4e$ exactly) across $h \in [10^{-14}, 10^{-1}]$ displays
# the classic V-shaped error crossover between $O(h)$ or $O(h^2)$ truncation on
# the right and $O(u / h)$ cancellation on the left.

# %%
f_exp = lambda x_arg: x_arg * np.exp(x_arg)
x0 = 1.0
d_true = float(2.0 * np.e)
hs = np.logspace(-14.0, -1.0, 53)
err_c = np.maximum(np.abs((f_exp(x0 + hs) - f_exp(x0 - hs)) / (2.0 * hs) - d_true) / d_true, 1e-17)
err_f = np.maximum(np.abs((f_exp(x0 + hs) - f_exp(x0)) / hs - d_true) / d_true, 1e-17)

J_ep = float(ep.jacobian(f_exp, [x0])[0, 0])
rel_err_ep = abs(J_ep - d_true) / d_true
print(
    f"central difference: best step {hs[np.argmin(err_c)]:.1e}, min rel. error {err_c.min():.1e};"
    f"  at h = 1e-5: {err_c[np.argmin(np.abs(hs - 1e-5))]:.1e}"
)
print(f"forward difference: best step {hs[np.argmin(err_f)]:.1e}, min rel. error {err_f.min():.1e}")
print(f"ep.jacobian (rel_step = 1e-5): rel. error {rel_err_ep:.1e}")

assert rel_err_ep < 1e-10
assert err_c.min() < 1e-2 * err_f.min()

# %% [markdown]
# ## 19.5 Discretisation convergence and Richardson extrapolation
#
# We integrate the large-amplitude nonlinear pendulum $\ddot{\theta} = -\sin\theta$
# released from rest at $\theta(0) = 120^\circ = 2\pi/3\text{ rad}$ up to
# $t_{\mathrm{end}} = 10\text{ s}$ using fourth-order Runge–Kutta (RK4) and
# first-order forward Euler across dyadic step sequences, comparing
# `ep.richardson` error estimates against a fine-step reference (with $h = 10^{-4}\text{ s}$ fixed).

# %%
def rhs_pendulum(state):
    return np.array([state[1], -np.sin(state[0])])


def integrate(step_fn, h, t_end=10.0, s0=None):
    if s0 is None:
        s0 = (np.radians(120.0), 0.0)
    n_steps = round(t_end / h)
    state = np.array(s0, dtype=float)
    for _ in range(n_steps):
        state = step_fn(state, h)
    return state


def euler(state, h):
    return state + h * rhs_pendulum(state)


def rk4(state, h):
    k1 = rhs_pendulum(state)
    k2 = rhs_pendulum(state + 0.5 * h * k1)
    k3 = rhs_pendulum(state + 0.5 * h * k2)
    k4 = rhs_pendulum(state + h * k3)
    return state + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


theta_ref = float(integrate(rk4, 1e-4)[0])
steps = 0.4 / (2.0 ** np.arange(0, 8))
h_euler = np.r_[steps[2:], steps[-1] / (2.0 ** np.arange(1, 5))]
theta = {
    "RK4": np.array([integrate(rk4, h)[0] for h in steps]),
    "Euler": np.array([integrate(euler, h)[0] for h in h_euler]),
}

print(f"reference angle at t = 10 s: {theta_ref:.10f} rad")
print("  RK4:   h (s)    theta(10) (rad)  true error   Richardson est.  observed order")
p_rk4_last, e_rk4_last, true_rk4_last = 0.0, 0.0, 0.0
for i in range(2, steps.size):
    _, e_est = ep.richardson(theta["RK4"][i], theta["RK4"][i - 1], 4)
    e_true = abs(float(theta["RK4"][i]) - theta_ref)
    try:
        p_obs = ep.observed_order(theta["RK4"][i], theta["RK4"][i - 1], theta["RK4"][i - 2])
        p_str = f"{p_obs:5.2f}"
        p_rk4_last = p_obs
    except ValueError:
        p_str = "  n/a (non-monotone)"
    print(f"      {steps[i]:.4f}   {theta['RK4'][i]:.10f}   {e_true:.2e}      {e_est:.2e}          {p_str}")
    e_rk4_last, true_rk4_last = e_est, e_true

i_eu = h_euler.size - 1
p_eu_last = ep.observed_order(theta["Euler"][i_eu], theta["Euler"][i_eu - 1], theta["Euler"][i_eu - 2])
_, e_eu_last = ep.richardson(theta["Euler"][i_eu], theta["Euler"][i_eu - 1], 1)
true_eu_last = abs(float(theta["Euler"][i_eu]) - theta_ref)
print(
    f"  Euler: h = {h_euler[i_eu]:.5f} s: true error {true_eu_last:.2e}, "
    f"Richardson est. {e_eu_last:.2e}, observed order {p_eu_last:.2f}"
)

assert abs(p_rk4_last - 4.0) < 0.12
assert abs(e_rk4_last - true_rk4_last) / true_rk4_last < 0.08
assert abs(p_eu_last - 1.0) < 0.03
assert abs(e_eu_last - true_eu_last) / true_eu_last < 0.05

# %% [markdown]
# ## 19.6 Long-time integration structure: secular drift versus symplectic oscillation
#
# Integrating over $t_{\mathrm{long}} = 1000\text{ s}$ (with $\approx 140$ large-amplitude
# periods) compares explicit Euler $(p = 1)$, RK4 (with $p = 4$, four force
# evaluations per step), and symplectic **velocity Verlet** (with $p = 2$, one new
# force evaluation per step, tested at both $h = 0.1\text{ s}$ and equal-cost
# $h / 4 = 0.025\text{ s}$ step). Because velocity Verlet exactly preserves a shadow
# Hamiltonian $H_h = E + O(h^2)$, its energy error oscillates inside a bounded
# band indefinitely, whereas RK4 dissipates energy linearly in $t$.

# %%
def verlet(state, h):
    v_half = state[1] + 0.5 * h * (-np.sin(state[0]))
    th_new = state[0] + h * v_half
    return np.array([th_new, v_half + 0.5 * h * (-np.sin(th_new))])


def energy(state):
    return float(0.5 * state[1] ** 2 - np.cos(state[0]))


h_long, t_long = 0.1, 1000.0
drift = {}
t_axis = {}
runs = (
    ("Euler", euler, h_long),
    ("RK4", rk4, h_long),
    ("Verlet", verlet, h_long),
    ("Verlet, h/4", verlet, h_long / 4.0),
)
for name, step_fn, h_val in runs:
    n_pts = round(t_long / h_val)
    st = np.array([np.radians(120.0), 0.0])
    E0 = energy(st)
    e_hist = np.empty(n_pts)
    for k in range(n_pts):
        st = step_fn(st, h_val)
        e_hist[k] = energy(st) - E0
    drift[name] = e_hist
    t_axis[name] = h_val * np.arange(1, n_pts + 1)
    late_max = float(np.abs(e_hist[t_axis[name] > 900.0]).max())
    samples_str = ", ".join(f"{e_hist[round(T / h_val) - 1]:+.1e}" for T in (10.0, 100.0, 1000.0))
    print(f"{name:12s} (h = {h_val:.3f} s): dE at 10, 100, 1000 s: {samples_str};  late max |dE| = {late_max:.1e} J")

# Verify RK4 linear energy drift vs Verlet bounded shadow-Hamiltonian envelope
rk4_early = float(np.abs(drift["RK4"][(t_axis["RK4"] > 50.0) & (t_axis["RK4"] <= 100.0)]).max())
rk4_late = float(np.abs(drift["RK4"][t_axis["RK4"] > 900.0]).max())
ver_early = float(np.abs(drift["Verlet, h/4"][(t_axis["Verlet, h/4"] > 50.0) & (t_axis["Verlet, h/4"] <= 100.0)]).max())
ver_late = float(np.abs(drift["Verlet, h/4"][t_axis["Verlet, h/4"] > 900.0]).max())
assert rk4_late > 8.0 * rk4_early, "RK4 energy error must grow secularly (~linearly in time)"
assert abs(ver_late - ver_early) / ver_early < 0.02, "Symplectic Verlet energy envelope must stay bounded"

# %% [markdown]
# ## 19.7 Entering numerical error in the uncertainty budget
#
# Numerical error is budgeted using the exact same criteria as experimental
# components (Chapter 18):
#
# 1. **Quantify via refinement or method comparison:** Halve $h$ and confirm $\hat{p} \approx p$ before trusting $\hat{E}(h)$, tighten solver tolerances by $10\times$, or compare `float64` against shifted/orthogonal implementations.
# 2. **Negligibility rule $(< u_{\mathrm{exp}} / 10)$:** Whenever numerical error is below one tenth of the combined experimental uncertainty, it adds less than $0.5\,\%$ in quadrature—document the check and omit it from the table.
# 3. **Correction or Type B inclusion:** When refining further is computationally prohibitive, apply the signed Richardson correction $f_{\mathrm{Rich}} = f_h + \hat{E}(h)$ and enter the residual uncertainty of that correction as a Type B budget component.

# %%
c_blue = ep.COLORS["cobalt"]
c_red = ep.COLORS["crimson"]
c_coral = ep.COLORS["coral"]
c_sky = ep.COLORS["cerulean"]
c_plum = ep.COLORS["plum"]

fig, axes = ep.figure(2, 2, height=7.4)

ax = axes[0, 0]
for (k, v_arr), col, mk in zip(rel_err.items(), (c_red, c_blue, c_coral), ("o", "s", "^")):
    ax.loglog(offsets, v_arr, mk + "-", ms=3.5, color=col, label=k)
ax.loglog(offsets, 1.11e-16 * offsets**2, ":", color="#222222", lw=1.1, label=r"$u\,(\bar{x}/s)^2$")
ax.set_xlabel(r"offset-to-spread ratio $\bar{x} / s$ (-)")
ax.set_ylabel("relative variance error (-)")
ax.set_ylim(1e-17, 1e3)
ax.legend(loc="upper left")
ep.panel_label(ax, "(a)", x=0.88, y=0.14)

ax = axes[0, 1]
ax.loglog(hs, err_f, "o", ms=3.0, color=c_red, label="forward difference")
ax.loglog(hs, err_c, "s", ms=3.0, color=c_blue, label="central difference")
ax.loglog(hs, 1.11e-16 / hs, ":", color="#222222", lw=1.0, label=r"round-off $\propto u / h$")
ax.loglog(hs, hs**2 * (4.0 * np.e / 6.0) / d_true, "--", color="#555555", lw=1.0, label=r"truncation $\propto h^2$")
ax.axvline(1e-5, color="#666666", lw=0.9, ls="-.")
# Place annotation in the wide open lower-right quadrant (h ~ 5e-4..1e-1, y ~ 1e-11)
# with a clean horizontal arrow pointing left to h = 1e-5 so neither h=1e-5 nor u/h touches the text.
ax.annotate(
    "default step\nof ep.jacobian",
    xy=(1e-5, 2.0e-11),
    xytext=(2.5e-4, 2.0e-11),
    fontsize=7.9,
    color="#222222",
    va="center",
    arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 0.9},
)
ax.set_xlabel("finite-difference step $h$ (-)")
ax.set_ylabel("relative derivative error (-)")
ax.set_xlim(3e-15, 6e-1)
ax.set_ylim(1e-13, 1e2)
ax.legend(loc="upper left")
ep.panel_label(ax, "(b)", x=0.05, y=0.14)

ax = axes[1, 0]
ax.loglog(steps, np.abs(theta["RK4"] - theta_ref), "s-", ms=4.0, color=c_blue, label="RK4, true error")
rk_est = [ep.richardson(theta["RK4"][i], theta["RK4"][i - 1], 4)[1] for i in range(1, steps.size)]
ax.loglog(steps[1:], rk_est, "x", ms=7.0, mew=1.3, color="#222222", label="Richardson estimate")
ax.loglog(h_euler, np.abs(theta["Euler"] - theta_ref), "o-", ms=4.0, color=c_red, label="Euler, true error")
eu_est = [ep.richardson(theta["Euler"][i], theta["Euler"][i - 1], 1)[1] for i in range(1, h_euler.size)]
ax.loglog(h_euler[1:], eu_est, "x", ms=7.0, mew=1.3, color="#222222")
ep.slope_triangle(ax, 1.2e-2, 1.5e-9, 4.0, width_decades=0.45, label=r"$h^4$", above=False)
ep.slope_triangle(ax, 1.2e-3, 1.2e-2, 1.0, width_decades=0.50, label=r"$h^1$", above=True)
ax.set_xlabel("time step $h$ (s)")
ax.set_ylabel(r"angle error $|\theta_h(10) - \theta_{\mathrm{ref}}(10)|$ (rad)")
ax.legend(loc="lower right")
ep.panel_label(ax, "(c)", x=0.05, y=0.94)

ax = axes[1, 1]
for name, col, lw_c in (
    ("Euler", c_red, 1.2),
    ("Verlet", c_coral, 0.45),
    ("Verlet, h/4", c_sky, 0.45),
    ("RK4", c_blue, 1.7),
):
    ax.loglog(t_axis[name], np.abs(drift[name]), color=col, lw=lw_c, label=name)
ax.set_xlabel("integration time $t$ (s)")
ax.set_ylabel("energy error $|E(t) - E(0)|$ (J)")
ax.set_xlim(0.1, 1000.0)
ax.set_ylim(1e-9, 6e2)
ax.legend(loc="upper left")
# Top-right whitespace sits cleanly above Euler (~10 J) and completely clear of Verlet oscillations below 1e-2 J.
ep.panel_label(ax, "(d)", x=0.95, y=0.94, ha="right")
plt.show()

# %% [markdown]
# ### How to Read the Figures
#
# - **Panel (a) — Variance cancellation scaling:** Relative error of sample variance across $1000$ unit-spread Gaussian readings shifted by $\bar{x} \in [1, 10^{10}]$. The one-pass textbook formula grows as $u(\bar{x}/s)^2$ (dotted black) and loses all precision by $\bar{x}/s = 10^8$, whereas two-pass and Welford remain near data representation round-off $O(u\,\bar{x}/s)$.
# - **Panel (b) — Finite-difference truncation vs round-off V-curves:** Relative derivative error for $f(x) = x e^x$ at $x_0 = 1$. Central differences follow $\propto h^2$ truncation (dashed) down to $h_{\mathrm{opt}} \approx 10^{-5}$ (dash-dotted vertical line used by `ep.jacobian`) before rising along $\propto u/h$ cancellation (dotted).
# - **Panel (c) — Asymptotic ODE convergence and Richardson error bars:** True end-time angle error $|\theta_h(10) - \theta_{\mathrm{ref}}(10)|$ for RK4 $(\propto h^4)$ and Euler $(\propto h^1)$, with two-grid `ep.richardson` error estimates (`x` markers) matching true errors across the asymptotic regime.
# - **Panel (d) — Secular vs symplectic long-time energy error:** Mechanical energy drift $|E(t) - E(0)|$ over $1000\text{ s}$. Explicit Euler heats unstably into continuous rotation; RK4 drifts linearly $\propto t$; symplectic velocity Verlet (with $h = 0.1\text{ s}$ and equal-work $h / 4 = 0.025\text{ s}$ step) oscillates within a time-invariant shadow-energy band.
#
# ## Summary and Self-Check Questions
#
# - Subtracting nearly equal floating-point numbers magnifies relative round-off; always centre data or use two-pass / Welford recurrences for variances and sums of squares.
# - The condition number $\kappa$ equals output elasticity $|E|$ for scalar functions and squares to $\kappa(A)^2$ when normal equations $A^T A$ are formed; centre and scale regression coordinates and use QR/SVD solvers.
# - Central differences achieve $O(u^{2/3}) \approx 10^{-11}$ accuracy near $h \approx 10^{-5}|x|$; steps much smaller than $u^{1/3}|x|$ degrade rapidly from subtractive cancellation.
# - Verify observed order $\hat{p}$ across three grids before trusting Richardson error estimates $\hat{E}(h)$, and use symplectic integrators to prevent secular invariant drift in long Hamiltonian trajectories.
#
# > **Self-Check Question 1:** Why does `np.linalg.lstsq` recover four more significant digits than `np.linalg.solve(A.T @ A, A.T @ y)` when fitting a cubic in `year - 1900`?
# > *Answer:* `year - 1900` around 2000 to 2020 gives $\kappa(A) \approx 5 \times 10^4$. Orthogonal QR/SVD factorisation solves the least-squares problem directly on $A$ with error amplification $\propto \kappa(A) u \approx 5 \times 10^{-12}$, whereas explicitly multiplying $A^T A$ squares the condition number to $\kappa(A)^2 \approx 2.5 \times 10^9$ in 53-bit arithmetic before the solver even begins.
#
# > **Self-Check Question 2:** Why is `ep.jacobian`'s default relative step $10^{-5}$ unsuitable if the wrapped function $f(x)$ internally runs a numerical root-finder with stopping tolerance $10^{-7}$?
# > *Answer:* Effective evaluation noise is $\tau = 10^{-7}$ rather than machine round-off $u \approx 1.1 \times 10^{-16}$. At $h = 10^{-5}$, noise amplification $\tau / (2h) \approx 5 \times 10^{-3}$ corrupts the derivative; setting `rel_step` near $\tau^{1/3} \approx 5 \times 10^{-3}$ balances truncation against solver tolerance at $O(\tau^{2/3}) \approx 2 \times 10^{-5}$ accuracy.
#
# > **Self-Check Question 3:** Why do molecular dynamics codes choose second-order velocity Verlet over fourth-order RK4 even when RK4 has a smaller energy error over the first $100\text{ s}$?
# > *Answer:* Velocity Verlet is symplectic and time-reversible, so it conserves an exact nearby shadow Hamiltonian and keeps energy fluctuations bounded forever at one force evaluation per step. RK4 is non-symplectic: its energy drifts secularly $(\propto t)$, eventually overtaking Verlet's bounded envelope and violating microcanonical phase-space volume conservation over million-step runs.
#
# ## References
#
# * P. R. Bevington and D. K. Robinson, *Data Reduction and Error Analysis for the Physical Sciences*, 3rd ed. (McGraw-Hill, 2003), Appendix A.3.
# * T. F. Chan, G. H. Golub and R. J. LeVeque, "Algorithms for computing the sample variance: analysis and recommendations", *Am. Stat.* **37**, 242 (1983).
# * D. Goldberg, "What every computer scientist should know about floating-point arithmetic", *ACM Comput. Surv.* **23**, 5 (1991).
# * E. Hairer, C. Lubich and G. Wanner, *Geometric Numerical Integration*, 2nd ed. (Springer, 2006).
# * N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed. (SIAM, 2002), ch. 1–2.
# * W. H. Press, S. A. Teukolsky, W. T. Vetterling and B. P. Flannery, *Numerical Recipes*, 3rd ed. (Cambridge University Press, 2007), ch. 1.1 and 5.7.
# * L. F. Richardson, "The approximate arithmetical solution by finite differences of physical problems involving differential equations, with an application to the stresses in a masonry dam", *Phil. Trans. R. Soc. Lond. A* **210**, 307 (1911).
# * P. J. Roache, *Verification and Validation in Computational Science and Engineering* (Hermosa, 1998).
# * B. P. Welford, "Note on a method for calculating corrected sums of squares and products", *Technometrics* **4**, 419 (1962).
#
# ## Exercises
#
# 1. Repeat the variance cancellation study of Section 19.2 in IEEE 754 single
#    precision (`np.float32`, $u_{32} = 2^{-24} \approx 5.96 \times 10^{-8}$ round-off).
#    Determine theoretically and numerically the offset-to-spread ratio
#    $\bar{x}/s$ at which the one-pass textbook formula loses all accuracy, and
#    compare it against two-pass and Welford single-precision accumulators.
# 2. Prove that the relative condition number of $f(x) = x - 1$ is
#    $\kappa_f(x) = |x / (x - 1)|$, evaluate its divergence as $x \to 1$, and
#    show quantitatively how it explains subtractive cancellation when $x$
#    carries a relative representation error $u$.
# 3. Derive the analytical optimal step sizes $h_{\mathrm{opt}}$ and minimum
#    achievable relative errors for both forward differences
#    $[f(x + h) - f(x)]/h$ and central differences $[f(x + h) - f(x - h)]/(2h)$
#    by minimising the sum of Taylor truncation and round-off bounds, and verify
#    both prefactors against numerical sweeps on $f(x) = \sin x$ at $x_0 = 1$.
# 4. Apply Richardson extrapolation `ep.richardson` to the RK4 pendulum sequence
#    of Section 19.5 to construct fifth/sixth-order extrapolated estimates of
#    $\theta(10)$, compute the observed convergence order of the *extrapolated*
#    sequence itself, and quantify how many orders of magnitude of accuracy are
#    gained at $h = 0.025\text{ s}$.
# 5. In the $1000\text{ s}$ pendulum integration of Section 19.6, halve the step
#    size from $h = 0.10\text{ s}$ to $h = 0.05\text{ s}$ for RK4 and velocity
#    Verlet (and compare fine-step Euler). Quantify the factor by which the
#    late-time energy error changes for each integrator and verify whether each
#    factor matches $2^p$ for the method's formal order $p$.
#
# [Worked Solutions →](../../solutions/19_solutions.ipynb)

# %% [markdown]
# * * *
#
# **Previous:** [18. Sensitivity analysis and uncertainty budgets](18_sensitivity_analysis_and_budgets.ipynb) &nbsp;·&nbsp; **Next:** [20. Physics: the acceleration of gravity from a pendulum](../part5_examples/20_pendulum_g.ipynb)
