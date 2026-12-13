# %% [markdown]
# # Chapter 2 — Worked Solutions: Measuring instruments
#
# [← Back to Chapter 2](../notebooks/part1_measurement/02_measuring_instruments.ipynb)
#
# Complete analytical derivations, executable verification code and diagnostic
# figures for all five exercises in Chapter 2.

# %%
if (_ip := sys.modules.get("IPython")) is not None and (_sh := _ip.get_ipython()) is not None:
    _sh.run_line_magic("matplotlib", "inline")
    ep.use_style()

rng = np.random.default_rng(1002)

# %% [markdown]
# ## Exercise 2.1 — Identical digital balance weighings
#
# **Problem.** A balance reads to $\delta = 0.1\ \text{g}$. Ten weighings of a
# coin all return $7.3\ \text{g}$. State the mass with its uncertainty and
# explain why $s / \sqrt{10}$ is not the answer.
#
# **Derivation.** Ten identical readings give sample standard deviation $s = 0$,
# so the Type A formula $s / \sqrt{10} = 0$ would falsely claim zero
# uncertainty. Identical readings indicate only that random repeatability noise
# $\sigma$ is much smaller than the quantization step $\delta = 0.1\ \text{g}$,
# leaving dithering inactive (Section 2.2). Every reading shares the same
# deterministic rounding error $7.3 - m_{\text{true}} \in [-0.05, +0.05]\ \text{g}$,
# giving the rectangular Type B resolution uncertainty
#
# $$ u_{\text{res}} = \frac{\delta}{\sqrt{12}} = \frac{0.1}{\sqrt{12}}\ \text{g} \approx 0.0289\ \text{g} . $$
#
# Reported to two significant figures in $u$, $m = 7.30 \pm 0.029\ \text{g}$
# (plus any separate balance calibration tolerance specified by the
# manufacturer).

# %%
readings_coin = np.full(10, 7.3)
mean_c, s_c, sem_c = ep.mean_sem(readings_coin)
delta_bal = 0.1
u_res_bal = float(delta_bal / np.sqrt(12.0))

print(f"naive Type A s / sqrt(10) : {sem_c:.4f} g  (s = {s_c:.4f} g)")
print(f"Type B resolution u_res   : {u_res_bal:.4f} g")
print("reported coin mass        :", ep.format_result(mean_c, u_res_bal, "g"))

assert s_c == 0.0 and sem_c == 0.0
assert abs(u_res_bal - 0.1 / np.sqrt(12.0)) < 1e-15

# %% [markdown]
# ## Exercise 2.2 — Analytical proof of steady first-order ramp lag
#
# **Problem.** Solve $\tau\,\mathrm{d}T_m / \mathrm{d}t + T_m = T_0 + \dot{T}\,t$
# with $T_m(0) = T_0$, show that $T_m(t) - T(t) \to -\dot{T}\tau$ once
# transients decay, and verify numerically.
#
# **Derivation.** Multiplying $\mathrm{d}T_m / \mathrm{d}t + T_m / \tau = (T_0 + \dot{T}\,t) / \tau$
# by the integrating factor $e^{t/\tau}$ and integrating from $0$ to $t$ gives
#
# $$ e^{t/\tau} T_m(t) - T_0 = \frac{T_0}{\tau}\int_0^t e^{s/\tau}\,\mathrm{d}s + \frac{\dot{T}}{\tau}\int_0^t s\,e^{s/\tau}\,\mathrm{d}s . $$
#
# Using $\int_0^t s\,e^{s/\tau}\,\mathrm{d}s = \tau\,[t\,e^{t/\tau} - \tau(e^{t/\tau} - 1)]$
# and dividing by $e^{t/\tau}$ yields
#
# $$ T_m(t) = T_0 + \dot{T}\,t - \dot{T}\tau\bigl(1 - e^{-t/\tau}\bigr) = T(t) - \dot{T}\tau\bigl(1 - e^{-t/\tau}\bigr) . $$
#
# As $t / \tau \to \infty$, $e^{-t/\tau} \to 0$, so the dynamic error approaches
# the constant systematic lag $T_m(t) - T(t) \to -\dot{T}\tau$.

# %%
tau_22, rate_22, T0_22 = 6.0, 0.05, 295.0  # s, K/s, K
dt_22 = 0.02
t_22 = np.arange(0.0, 90.0, dt_22)
T_bath_22 = T0_22 + rate_22 * t_22
T_exact_22 = T_bath_22 - rate_22 * tau_22 * (1.0 - np.exp(-t_22 / tau_22))

# Exact piecewise-linear discrete update check
T_num_22 = np.empty_like(t_22)
T_num_22[0] = T0_22
dec_22 = np.exp(-dt_22 / tau_22)
for i in range(1, t_22.size):
    T_num_22[i] = (
        T_bath_22[i]
        - rate_22 * tau_22
        + (T_num_22[i - 1] - (T_bath_22[i - 1] - rate_22 * tau_22)) * dec_22
    )

max_ode_err = float(np.max(np.abs(T_num_22 - T_exact_22)))
asymptotic_lag = float(T_num_22[-1] - T_bath_22[-1])
print(f"max discrepancy vs closed-form ODE solution : {max_ode_err:.3e} K")
print(f"lag at t = 15 tau                           : {asymptotic_lag:+.6f} K  (exact -rate*tau = {-rate_22 * tau_22:+.6f} K)")

assert max_ode_err < 1e-12
assert abs(asymptotic_lag - (-rate_22 * tau_22)) < 1e-6

# %% [markdown]
# ## Exercise 2.3 — Thermocouple response to a 2 Hz fluctuating gas stream
#
# **Problem.** A thermocouple with $\tau = 0.5\ \text{s}$ measures a gas
# temperature oscillating at $f = 2.0\ \text{Hz}$ with amplitude $A = 5.0\ \text{K}$.
# Find the indicated amplitude and phase lag, and verify by time-domain
# integration.
#
# **Derivation.** With angular frequency $\omega = 2\pi f = 4\pi\ \text{rad s}^{-1}$,
# the dimensionless product is $\omega\tau = 2\pi \approx 6.2832$. Substituting
# the steady periodic ansatz $T_m(t) = T_0 + A_m \sin(\omega t - \phi)$ into
# $\tau\,\dot{T}_m + T_m = T_0 + A\sin(\omega t)$ gives
#
# $$ A_m = \frac{A}{\sqrt{1 + (\omega\tau)^2}} = \frac{5.0}{\sqrt{1 + 4\pi^2}}\ \text{K} \approx 0.7859\ \text{K}, \qquad \phi = \arctan(\omega\tau) \approx 1.4130\ \text{rad}, $$
#
# corresponding to a time delay $\Delta t_\phi = \phi / \omega \approx 0.1124\ \text{s}$.
# Over $84\ \%$ of the fluctuation amplitude is attenuated by thermal inertia.

# %%
tau_tc = 0.5
freq_tc = 2.0
omega_tc = 2.0 * np.pi * freq_tc
A_true = 5.0

A_ind = float(A_true / np.sqrt(1.0 + (omega_tc * tau_tc) ** 2))
phi_rad = float(np.arctan(omega_tc * tau_tc))
time_lag_s = float(phi_rad / omega_tc)

# Time-domain fourth-order Runge-Kutta verification over 12 s (last 2 s steady periodic)
dt_tc = 1e-3
t_tc = np.arange(0.0, 12.0, dt_tc)
T_gas = A_true * np.sin(omega_tc * t_tc)
T_tc = np.zeros_like(t_tc)
for i in range(1, t_tc.size):
    t0 = t_tc[i - 1]
    y0 = T_tc[i - 1]
    k1 = (A_true * np.sin(omega_tc * t0) - y0) / tau_tc
    k2 = (A_true * np.sin(omega_tc * (t0 + 0.5 * dt_tc)) - (y0 + 0.5 * dt_tc * k1)) / tau_tc
    k3 = (A_true * np.sin(omega_tc * (t0 + 0.5 * dt_tc)) - (y0 + 0.5 * dt_tc * k2)) / tau_tc
    k4 = (A_true * np.sin(omega_tc * (t0 + dt_tc)) - (y0 + dt_tc * k3)) / tau_tc
    T_tc[i] = y0 + (dt_tc / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

steady_mask = t_tc >= 10.0
A_sim = float(0.5 * (T_tc[steady_mask].max() - T_tc[steady_mask].min()))

print(f"analytical indicated amplitude : {A_ind:.4f} K   (simulated {A_sim:.4f} K)")
print(f"phase lag                      : {np.degrees(phi_rad):.2f} deg  (time delay {time_lag_s:.4f} s)")

assert abs(A_sim - A_ind) < 5e-4
assert A_ind / A_true < 0.16

# %% [markdown]
# ## Exercise 2.4 — Full-scale accuracy specification on a pressure gauge
#
# **Problem.** A pressure gauge is specified as $\pm 0.25\ \%$ of full scale on
# a $0$ to $10\ \text{bar}$ range. Compare the relative standard uncertainties
# at $p_1 = 1.0\ \text{bar}$ and $p_2 = 9.0\ \text{bar}$.
#
# **Derivation.** The symmetric tolerance limit is constant across the range:
# $a = 0.0025 \times 10\ \text{bar} = 0.025\ \text{bar}$. Assuming a rectangular
# Type B distribution gives the fixed absolute standard uncertainty
#
# $$ u_p = \frac{0.025}{\sqrt{3}}\ \text{bar} \approx 0.01443\ \text{bar} . $$
#
# Consequently, $u_p / p_1 = 1.44\ \%$ at $1.0\ \text{bar}$ versus
# $u_p / p_2 = 0.160\ \%$ at $9.0\ \text{bar}$ — nine times worse in relative
# precision near the bottom of the scale.

# %%
p_fs = 10.0
u_p_abs = float(0.0025 * p_fs / np.sqrt(3.0))
rel_1bar = u_p_abs / 1.0
rel_9bar = u_p_abs / 9.0

print(f"constant absolute standard uncertainty : {u_p_abs:.5f} bar")
print(f"relative uncertainty at 1.0 bar        : {rel_1bar:.3%}")
print(f"relative uncertainty at 9.0 bar        : {rel_9bar:.3%}  (ratio = {rel_1bar / rel_9bar:.1f}x)")

assert abs(rel_1bar / rel_9bar - 9.0) < 1e-12

# %% [markdown]
# ## Exercise 2.5 — Optimal smoothing window for dynamic lag correction
#
# **Problem.** Sweep the odd regression window $w$ in Section 2.4, plot steady
# ramp scatter and peak ramp-onset error (within $40\ \text{s}$ after ramp onset at $t = 60\ \text{s}$ mark)
# against $w\,\Delta t$, and locate the minimax window that minimises the larger
# of the two errors.
#
# **Analysis.** On the steady ramp, differentiated noise contributes random
# scatter $\sigma_{\text{steady}}(w) = \sigma_{\text{noise}}\sqrt{1 + 12\tau^2 / [\Delta t^2 w(w^2 - 1)]}$,
# which falls steeply as $w^{-3/2}$ before plateauing at $\sigma_{\text{noise}} = 0.01\ \text{K}$.
# Across the slope discontinuity at $t_0 = 60\ \text{s}$, convolving the exact
# corner response $T_m(t)$ with a window of half-width $M\Delta t \approx \frac{1}{2}w\Delta t$
# introduces a deterministic transient bias that grows roughly linearly with
# window width once $w\Delta t \gtrsim \tau$. The minimax optimum lies near the
# crossover of the falling noise curve and rising corner-bias curve.

# %%
tau_25 = 8.0
dt_25 = 0.1
t_25 = np.arange(0.0, 600.0, dt_25)
rate_25 = 1.0 / 60.0
T_true_25 = 20.0 + rate_25 * np.clip(t_25 - 60.0, 0.0, None)

T_m_25 = np.empty_like(t_25)
T_m_25[0] = 20.0
dec_25 = np.exp(-dt_25 / tau_25)
for i in range(1, t_25.size):
    sl = (T_true_25[i] - T_true_25[i - 1]) / dt_25
    T_m_25[i] = T_true_25[i] - sl * tau_25 + (T_m_25[i - 1] - (T_true_25[i - 1] - sl * tau_25)) * dec_25

noise_25 = 0.01
T_read_25 = T_m_25 + rng.normal(0.0, noise_25, t_25.size)

w_grid = np.arange(5, 253, 4)
sel_steady = (t_25 > 200.0) & (t_25 < 550.0)
sel_corner = (t_25 > 55.0) & (t_25 < 100.0)

scatter_arr = np.empty(w_grid.size)
corner_arr = np.empty(w_grid.size)
corner_bias_arr = np.empty(w_grid.size)
for idx_w, w_val in enumerate(w_grid):
    k_idx = np.arange(w_val, dtype=float) - 0.5 * (w_val - 1)
    kern = k_idx / (np.sum(k_idx**2) * dt_25)
    Tc = T_read_25 + tau_25 * np.convolve(T_read_25, kern[::-1], mode="same")
    Tc_clean = T_m_25 + tau_25 * np.convolve(T_m_25, kern[::-1], mode="same")
    err_c = Tc - T_true_25
    scatter_arr[idx_w] = float(err_c[sel_steady].std(ddof=1))
    corner_arr[idx_w] = float(np.max(np.abs(err_c[sel_corner])))
    corner_bias_arr[idx_w] = float(np.max(np.abs((Tc_clean - T_true_25)[sel_corner])))

worst_both = np.maximum(scatter_arr, corner_arr)
best_idx = int(np.argmin(worst_both))
w_opt = int(w_grid[best_idx])
win_sec = w_grid * dt_25

print(
    f"minimax window : w = {w_opt} samples ({w_opt * dt_25:.1f} s), "
    f"steady scatter = {scatter_arr[best_idx]:.4f} K, "
    f"peak noisy corner error = {corner_arr[best_idx]:.4f} K "
    f"(noiseless corner bias = {corner_bias_arr[best_idx]:.4f} K)"
)

assert 6.0 <= w_opt * dt_25 <= 13.0
assert worst_both[best_idx] < 0.045
assert scatter_arr[0] > 4.0 * scatter_arr[-1]

fig, axes = ep.figure(1, 2)

# (a) Exercise 2.3: Steady-state sinusoidal attenuation and phase delay
ax = axes[0]
t_plot = t_tc[(t_tc >= 10.0) & (t_tc <= 11.5)] - 10.0
mask_plot = (t_tc >= 10.0) & (t_tc <= 11.5)
ax.plot(t_plot, T_gas[mask_plot], "--", color=ep.COLORS["cerulean"], lw=1.2, label="true gas fluctuation")
ax.plot(t_plot, T_tc[mask_plot], "-", color=ep.COLORS["crimson"], lw=1.6, label="thermocouple reading")
ax.set_xlabel("elapsed steady-state time (s)")
ax.set_ylabel("temperature fluctuation (K)")
ax.set_xlim(0.0, 1.5)
ax.set_ylim(-6.2, 7.6)
ax.legend(loc="upper right")
ep.panel_label(ax, "(a)")

# (b) Exercise 2.5: Minimax window trade-off curve
ax = axes[1]
ax.plot(win_sec, scatter_arr, "-", color=ep.COLORS["cobalt"], lw=1.5, label="steady-ramp scatter")
ax.plot(win_sec, corner_arr, "-", color=ep.COLORS["crimson"], lw=1.5, label="peak noisy onset error")
ax.plot(win_sec, corner_bias_arr, "--", color=ep.COLORS["cerulean"], lw=1.3, label="noiseless onset bias")
ax.plot(win_sec[best_idx], worst_both[best_idx], "o", color="#222222", ms=6.0, label=f"minimax ({w_opt * dt_25:.1f} s)")
ax.axvline(w_opt * dt_25, color="#555555", ls=":", lw=1.0)
ax.set_xlabel("regression window duration $w\\Delta t$ (s)")
ax.set_ylabel("temperature error (K)")
ax.set_xlim(0.0, 25.5)
ax.set_ylim(0.0, 0.24)
ax.legend(loc="upper right")
ep.panel_label(ax, "(b)", x=0.14, y=0.95)
plt.show()

# %% [markdown]
# ### How to Read the Figure
#
# * **Panel `(a)` (Exercise 2.3 sinusoidal filtering):** At $f = 2\ \text{Hz}$
#   $(\omega\tau = 2\pi)$, the thermocouple output (solid crimson, with amplitude
#   $0.79\ \text{K}$ peak) is both strongly damped and delayed by $0.112\ \text{s}$
#   relative to the $\pm 5.0\ \text{K}$ gas oscillation (dashed cerulean).
# * **Panel `(b)` (Exercise 2.5 bias–variance trade-off):** Steady-ramp
#   differentiation noise (cobalt) drops rapidly with window width while
#   deterministic ramp-onset smearing (dashed cerulean) grows linearly; the
#   peak noisy onset error over the $45\ \text{s}$ onset window (crimson) is
#   U-shaped and achieves its minimax optimum near $w\Delta t \approx 9.7\ \text{s}$
#   (black circle).
#
# ***
#
# **Previous Solutions:** [Chapter 1 — Worked Solutions](01_solutions.ipynb) &nbsp;·&nbsp; **Next Solutions:** [Chapter 3 — Worked Solutions](03_solutions.ipynb)
