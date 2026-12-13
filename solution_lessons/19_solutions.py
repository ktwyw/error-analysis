# %% [markdown]
# # Chapter 19 — Worked Solutions: Numerical error
#
# [← Back to Chapter 19](../notebooks/part4_advanced/19_numerical_error.ipynb)
#
# Complete analytical derivations and self-verifying computational solutions for
# Exercises 1 through 5 of Chapter 19.

# %%
rng = np.random.default_rng(190)

# %% [markdown]
# ## Exercise 1 — Variance cancellation in IEEE 754 single precision (`np.float32`)
#
# **Mathematical analysis.** IEEE 754 `binary32` stores a 24-bit significand with
# unit round-off $u_{32} = 2^{-24} \approx 5.96 \times 10^{-8}$ (machine epsilon
# $\varepsilon_{32} = 2^{-23} \approx 1.19 \times 10^{-7}$ epsilon). In the one-pass
# textbook formula $s^2 = (N - 1)^{-1}[\sum x_i^2 - N\bar{x}^2]$, relative error
# scales as $u_{32}(\bar{x} / s)^2$, so $100\,\%$ precision loss occurs once
#
# $$ \frac{\bar{x}}{s} \sim u_{32}^{-1/2} = 2^{12} = 4096 \approx 4 \times 10^3 , $$
#
# four orders of magnitude earlier than in `binary64` $(2^{26.5} \approx 10^8)$.
# Two-pass and Welford accumulators in `float32` avoid squaring the offset and
# retain precision until the shifted input $x_i = \bar{x} + \delta_i$ itself
# suffers storage quantisation at $\bar{x}/s \sim u_{32}^{-1} \approx 1.7 \times 10^7$.

# %%
def var_textbook_32(arr32):
    n = np.float32(arr32.size)
    m = np.mean(arr32, dtype=np.float32)
    s2 = np.sum(arr32 * arr32, dtype=np.float32)
    return float((s2 - n * m * m) / np.float32(arr32.size - 1))


def var_two_pass_32(arr32):
    m = np.mean(arr32, dtype=np.float32)
    d = arr32 - m
    return float(np.sum(d * d, dtype=np.float32) / np.float32(arr32.size - 1))


def var_welford_32(arr32):
    mean_k = np.float32(0.0)
    m2_k = np.float32(0.0)
    for k, xi in enumerate(arr32, start=1):
        d = xi - mean_k
        mean_k = np.float32(mean_k + d / np.float32(k))
        m2_k = np.float32(m2_k + d * (xi - mean_k))
    return float(m2_k / np.float32(arr32.size - 1))


u32 = 0.5 * float(np.finfo(np.float32).eps)
noise64 = rng.normal(0.0, 1.0, 1000)
v_true64 = float(np.var(noise64, ddof=1))

offsets32 = np.logspace(0.0, 6.0, 19)
err32 = {"one-pass float32": [], "two-pass float32": [], "Welford float32": []}
for off in offsets32:
    x32 = (np.float32(off) + noise64.astype(np.float32)).astype(np.float32)
    for k_name, fn32 in zip(err32, (var_textbook_32, var_two_pass_32, var_welford_32)):
        err32[k_name].append(max(abs(fn32(x32) - v_true64) / v_true64, 1e-8))
err32 = {k: np.array(v) for k, v in err32.items()}

for probe in (1e2, 4e3, 1e5):
    j = int(np.argmin(np.abs(offsets32 - probe)))
    print(
        f"float32 offset/spread = {offsets32[j]:7.0f}: rel. error  one-pass {err32['one-pass float32'][j]:.2e}, "
        f"two-pass {err32['two-pass float32'][j]:.2e}, Welford {err32['Welford float32'][j]:.2e}"
    )

j_fail = int(np.argmin(np.abs(offsets32 - 4642.0)))
assert err32["one-pass float32"][j_fail] > 0.3, "float32 one-pass variance must fail near u32^(-1/2) ~ 4096"
assert err32["two-pass float32"][j_fail] < 1e-3 and err32["Welford float32"][j_fail] < 1e-3

# %% [markdown]
# ## Exercise 2 — Condition number of $f(x) = x - 1$ near $x = 1$
#
# **Mathematical proof.** Differentiating $f(x) = x - 1$ gives $f'(x) = 1$, so
# the relative condition number is
#
# $$ \kappa_f(x) = \left|\frac{x\,f'(x)}{f(x)}\right| = \left|\frac{x}{x - 1}\right| . $$
#
# Writing $x = 1 + \delta$ with $|\delta| \ll 1$, $\kappa_f(1 + \delta) \approx 1 / |\delta| \to \infty$
# as $\delta \to 0$. Even though floating-point subtraction `fl(x - 1)` is exact
# when $x \in [1/2, 2]$ (Sterbenz's lemma), any relative representation or
# upstream rounding error $\tilde{x} = x(1 + \epsilon)$ with $|\epsilon| \le u$
# produces relative output error
# $|(\tilde{x} - 1) - (x - 1)| / |x - 1| = |x \epsilon / (x - 1)| = \kappa_f(x)\,|\epsilon| \approx |\epsilon| / |\delta|$.
# In Section 19.2, $\sum x_i^2$ and $N\bar{x}^2$ play the role of $x$ and $1$
# with fractional separation $\delta = (N - 1)s^2 / (N\bar{x}^2) \sim (s / \bar{x})^2$,
# yielding $\kappa \sim (\bar{x} / s)^2$ and relative error $u(\bar{x}/s)^2$.

# %%
deltas = np.logspace(-15.0, -2.0, 14)
x_near1 = 1.0 + deltas  # rounding 1.0 + delta into binary64 injects representation error ~ u
rel_out_err = np.abs((x_near1 - 1.0) - deltas) / deltas
kappa_exact = np.abs((1.0 + deltas) / deltas)
bound_err = kappa_exact * (0.5 * float(np.finfo(float).eps))

print(f"At delta = 1e-15: observed rel. error = {rel_out_err[0]:.2e}, condition bound kappa*u = {bound_err[0]:.2e}")
print(f"At delta = 1e-12: observed rel. error = {rel_out_err[3]:.2e}, condition bound kappa*u = {bound_err[3]:.2e}")
assert np.all(rel_out_err <= 1.05 * bound_err)
assert rel_out_err[0] > 1e-2 and rel_out_err[1] > 5e-4, "Near x = 1, kappa ~ 1/|delta| amplifies unit round-off strongly"

# %% [markdown]
# ## Exercise 3 — Optimal step sizes for forward and central finite differences
#
# **Mathematical derivation.** Let smoothed evaluations satisfy
# $\tilde{f}(x) = f(x) + \eta(x)$ with worst-case round-off $|\eta(x)| \le u|f(x)|$:
#
# 1. **Forward difference** $D_+(h) = [\tilde{f}(x + h) - \tilde{f}(x)] / h$:
#    $$ |D_+(h) - f'(x)| \le \frac{|f''(x)|}{2}\,h + \frac{2 u |f(x)|}{h} . $$
#    Setting $\frac{\mathrm{d}}{\mathrm{d}h}\bigl(\frac{1}{2}|f''|h + 2u|f|/h\bigr) = 0$ yields
#    $$ h_{\mathrm{opt,fwd}} = 2\sqrt{\frac{u\,|f(x)|}{|f''(x)|}} \propto u^{1/2} , \qquad \frac{|D_+ - f'|_{\min}}{|f'(x)|} = \frac{2\sqrt{u\,|f(x)|\,|f''(x)|}}{|f'(x)|} \propto u^{1/2} . $$
# 2. **Central difference** $D_c(h) = [\tilde{f}(x + h) - \tilde{f}(x - h)] / (2h)$:
#    $$ |D_c(h) - f'(x)| \le \frac{|f'''(x)|}{6}\,h^2 + \frac{u |f(x)|}{h} . $$
#    Setting $\frac{\mathrm{d}}{\mathrm{d}h}\bigl(\frac{1}{6}|f'''|h^2 + u|f|/h\bigr) = 0$ yields
#    $$ h_{\mathrm{opt,cen}} = \left(\frac{3 u\,|f(x)|}{|f'''(x)|}\right)^{1/3} \propto u^{1/3} , \qquad \frac{|D_c - f'|_{\min}}{|f'(x)|} = \frac{3}{2}\frac{(u\,|f(x)|)^{2/3}(|f'''(x)|/3)^{1/3}}{|f'(x)|} \propto u^{2/3} . $$
#
# Below we test both analytical optima on $f(x) = \sin x$ at $x_0 = 1$
# [with $f = \sin 1, f' = \cos 1, |f''| = \sin 1, |f'''| = \cos 1$].

# %%
u64 = 0.5 * float(np.finfo(float).eps)
x0 = 1.0
f0, fp0, fpp0, fppp0 = float(np.sin(x0)), float(np.cos(x0)), float(np.sin(x0)), float(np.cos(x0))

h_opt_fwd = 2.0 * np.sqrt(u64 * f0 / fpp0)
e_bound_fwd = 2.0 * np.sqrt(u64 * f0 * fpp0) / fp0

h_opt_cen = (3.0 * u64 * f0 / fppp0) ** (1.0 / 3.0)
e_bound_cen = 1.5 * ((u64 * f0) ** (2.0 / 3.0)) * ((fppp0 / 3.0) ** (1.0 / 3.0)) / fp0

h_grid = np.logspace(-13.0, -2.0, 221)
ef_num = np.abs((np.sin(x0 + h_grid) - np.sin(x0)) / h_grid - fp0) / fp0
ec_num = np.abs((np.sin(x0 + h_grid) - np.sin(x0 - h_grid)) / (2.0 * h_grid) - fp0) / fp0

print(f"Forward : theoretical h_opt = {h_opt_fwd:.2e} (bound {e_bound_fwd:.2e}); empirical best h = {h_grid[np.argmin(ef_num)]:.2e} (min {ef_num.min():.2e})")
print(f"Central : theoretical h_opt = {h_opt_cen:.2e} (bound {e_bound_cen:.2e}); empirical best h = {h_grid[np.argmin(ec_num)]:.2e} (min {ec_num.min():.2e})")

assert 0.15 < (h_grid[np.argmin(ef_num)] / h_opt_fwd) < 6.0
assert 0.05 < (h_grid[np.argmin(ec_num)] / h_opt_cen) < 5.0
assert ef_num.min() <= 1.1 * e_bound_fwd and ec_num.min() <= 1.1 * e_bound_cen

# %% [markdown]
# ## Exercise 4 — Fifth-order convergence of Richardson-extrapolated RK4
#
# Classical 4-stage RK4 is non-symmetric, so its global error expansion contains
# all integer powers above $4$: $\theta_h = \theta_{\mathrm{exact}} + C_4 h^4 + C_5 h^5 + O(h^6)$.
# Applying `ep.richardson(theta_h, theta_2h, p=4)` cancels $C_4 h^4$ identically
# and leaves
#
# $$ \theta_h^{\mathrm{Rich}} = \theta_h + \frac{\theta_h - \theta_{2h}}{15} = \theta_{\mathrm{exact}} - \frac{16}{15} C_5 h^5 + O(h^6) , $$
#
# raising the convergence order from $4$ to $5$ and estimating the residual error
# of $\theta_h^{\mathrm{Rich}}$ itself via a second `p = 5` Richardson stage.

# %%
def rhs_p(st):
    return np.array([st[1], -np.sin(st[0])])


def rk4_step(st, h):
    k1 = rhs_p(st)
    k2 = rhs_p(st + 0.5 * h * k1)
    k3 = rhs_p(st + 0.5 * h * k2)
    k4 = rhs_p(st + h * k3)
    return st + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def verlet_step(st, h):
    vh = st[1] - 0.5 * h * np.sin(st[0])
    th = st[0] + h * vh
    return np.array([th, vh - 0.5 * h * np.sin(th)])


def euler_step(st, h):
    return st + h * rhs_p(st)


def solve_end(step_fn, h, t_end=10.0):
    st = np.array([np.radians(120.0), 0.0])
    for _ in range(round(t_end / h)):
        st = step_fn(st, h)
    return float(st[0])


theta_exact = solve_end(rk4_step, 2.5e-5)
steps_rk = 0.4 / (2.0 ** np.arange(8))
th_rk = np.array([solve_end(rk4_step, h) for h in steps_rk])
th_rich = np.array([ep.richardson(th_rk[i], th_rk[i - 1], 4)[0] for i in range(1, steps_rk.size)])
h_rich = steps_rk[1:]

print("   h (s)     RK4 true err   Rich(p=4) true err   gain factor   Rich observed order")
orders_rich = []
for k in range(2, th_rich.size):
    p_r = ep.observed_order(th_rich[k], th_rich[k - 1], th_rich[k - 2])
    orders_rich.append(p_r)
    e_raw = abs(th_rk[k + 1] - theta_exact)
    e_rc = abs(th_rich[k] - theta_exact)
    print(f"  {h_rich[k]:.5f}      {e_raw:.2e}           {e_rc:.2e}         {e_raw / e_rc:6.1f}x            {p_r:.2f}")

# Estimate residual error of Rich(h=0.025) using p=5 Richardson against Rich(h=0.05)
idx_025 = int(np.where(np.isclose(h_rich, 0.025))[0][0])
_, err_est_rich025 = ep.richardson(th_rich[idx_025], th_rich[idx_025 - 1], 5)
true_err_rich025 = abs(th_rich[idx_025] - theta_exact)
print(f"\nAt h = 0.025 s: Rich(p=4) true error = {true_err_rich025:.2e} rad, secondary p=5 error estimate = {err_est_rich025:.2e} rad")

assert abs(orders_rich[-2] - 5.0) < 0.05, "Richardson-extrapolated RK4 must exhibit 5th-order convergence"
assert abs(err_est_rich025 - true_err_rich025) / true_err_rich025 < 0.05

# %% [markdown]
# ## Exercise 5 — Step-halving scaling of long-time energy error
#
# Halving $h$ reveals three distinct dynamical scaling laws:
# - **Symplectic velocity Verlet (with $h$ halved from $0.10$ to $0.05\text{ s}$ over $1000\text{ s}$ span):** Preserves a shadow Hamiltonian $H_h = E + h^2 H_2 + O(h^4)$, so the maximum energy oscillation amplitude scales as $h^2$ — dropping by a factor of $2^2 = 4.00$, matching its formal order $p = 2$.
# - **Classical RK4 (with $h$ halved from $0.10$ to $0.05\text{ s}$ over $1000\text{ s}$ span):** Although state accuracy is $p = 4$, for a conservative mechanical Hamiltonian the $O(h^5)$ local truncation vector is orthogonal to $\nabla E$ at leading order, making the dissipative per-step energy loss $O(h^6)$ and the $N = T / h$ cumulative drift $O(T h^5)$ — dropping by $2^5 = 32$ (one order *faster* than $2^4 = 16$ scaling).
# - **Forward Euler:** At coarse steps $h = 0.10 \to 0.05\text{ s}$ over $1000\text{ s}$, numerical heating pushes the pendulum past the separatrix $E = +1\text{ J}$ into unbounded rotation, breaking asymptotic scaling; in the asymptotic small-step regime (with $h$ halved from $10^{-4}$ to $5\times 10^{-5}\text{ s}$ over $10\text{ s}$ span), its secular energy drift drops by $2^1 = 2.00$, matching $p = 1$.

# %%
def energy_p(st):
    return float(0.5 * st[1] ** 2 - np.cos(st[0]))


def late_energy_max(step_fn, h, t_tot):
    st = np.array([np.radians(120.0), 0.0])
    e0 = energy_p(st)
    n_tot = round(t_tot / h)
    mx = 0.0
    for k in range(n_tot):
        st = step_fn(st, h)
        if k >= int(0.9 * n_tot):
            mx = max(mx, abs(energy_p(st) - e0))
    return mx


e_ver_010 = late_energy_max(verlet_step, 0.10, 1000.0)
e_ver_005 = late_energy_max(verlet_step, 0.05, 1000.0)
e_rk4_010 = late_energy_max(rk4_step, 0.10, 1000.0)
e_rk4_005 = late_energy_max(rk4_step, 0.05, 1000.0)
e_eul_fine1 = late_energy_max(euler_step, 1e-4, 10.0)
e_eul_fine2 = late_energy_max(euler_step, 5e-5, 10.0)

r_ver = e_ver_010 / e_ver_005
r_rk4 = e_rk4_010 / e_rk4_005
r_eul = e_eul_fine1 / e_eul_fine2

print(f"Verlet (T=1000 s, h: 0.10 -> 0.05 s): max |dE| {e_ver_010:.3e} -> {e_ver_005:.3e} J,  ratio = {r_ver:.3f} (2^2 = 4)")
print(f"RK4    (T=1000 s, h: 0.10 -> 0.05 s): max |dE| {e_rk4_010:.3e} -> {e_rk4_005:.3e} J,  ratio = {r_rk4:.2f} (2^5 = 32)")
print(f"Euler  (T=10 s,   h: 1e-4 -> 5e-5 s): max |dE| {e_eul_fine1:.3e} -> {e_eul_fine2:.3e} J,  ratio = {r_eul:.3f} (2^1 = 2)")

assert np.isclose(r_ver, 4.0, rtol=0.02)
assert np.isclose(r_rk4, 32.0, rtol=0.03)
assert np.isclose(r_eul, 2.0, rtol=0.01)

# %%
c_blue = ep.COLORS["cobalt"]
c_red = ep.COLORS["crimson"]
c_coral = ep.COLORS["coral"]

fig, axes = ep.figure(1, 2)

ax = axes[0]
for (k_name, arr_v), col, mk in zip(err32.items(), (c_red, c_blue, c_coral), ("o", "s", "^")):
    ax.loglog(offsets32, arr_v, mk + "-", ms=3.5, color=col, label=k_name)
ax.loglog(offsets32, u32 * offsets32**2, ":", color="#222222", lw=1.1, label=r"$u_{32}\,(\bar{x}/s)^2$")
ax.axvline(u32 ** (-0.5), color="#666666", ls="--", lw=0.9)
ax.set_xlabel(r"offset-to-spread ratio $\bar{x} / s$ (-)")
ax.set_ylabel("float32 relative variance error (-)")
ax.set_ylim(1e-8, 1e5)
ax.legend(loc="upper left")
ep.panel_label(ax, "(a)", x=0.88, y=0.14)

ax = axes[1]
ax.loglog(steps_rk, np.abs(th_rk - theta_exact), "s-", ms=4.0, color=c_blue, label="RK4 ($p = 4$)")
ax.loglog(h_rich, np.abs(th_rich - theta_exact), "o-", ms=4.0, color=c_red, label="Richardson-RK4 ($p = 5$)")
ep.slope_triangle(ax, 1.5e-2, 3.0e-9, 4.0, width_decades=0.45, label=r"$h^4$", above=True)
ep.slope_triangle(ax, 1.5e-2, 4.0e-11, 5.0, width_decades=0.45, label=r"$h^5$", above=False)
ax.set_xlabel("time step $h$ (s)")
ax.set_ylabel(r"angle error $|\theta(10) - \theta_{\mathrm{exact}}(10)|$ (rad)")
ax.legend(loc="lower right")
ep.panel_label(ax, "(b)", x=0.05, y=0.94)
plt.show()

# %% [markdown]
# ### How to Read the Figure
#
# - **Panel (a) — Exercise 1 (`float32` variance cancellation):** In IEEE 754 single precision, one-pass variance grows along $u_{32}(\bar{x}/s)^2$ (dotted) and hits $100\,\%$ breakdown at $\bar{x}/s = 2^{12} = 4096$ (vertical dashed line), whereas two-pass and Welford accumulators maintain $< 10^{-3}$ relative error past $\bar{x}/s = 10^4$.
# - **Panel (b) — Exercise 4 (Order elevation via Richardson extrapolation):** Eliminating RK4's leading $O(h^4)$ error term produces a clean $O(h^5)$ asymptotic trajectory (crimson circles), gaining more than two orders of magnitude in accuracy at $h = 0.00625\text{ s}$ with zero extra fine-grid work.
#
# * * *
#
# [← Chapter 18 Solutions](18_solutions.ipynb) &nbsp;·&nbsp; [Chapter 20 Solutions →](20_solutions.ipynb)
