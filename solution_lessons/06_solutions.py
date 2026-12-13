# %% [markdown]
# # Chapter 6 — Worked Solutions: Counting statistics
#
# [← Back to Chapter 6](../notebooks/part2_probability_statistics/06_counting_statistics.ipynb)
#
# Complete analytical derivations, executable verification code and diagnostic
# figures for all five exercises in Chapter 6.

# %%
from scipy import optimize, special, stats

if (_ip := sys.modules.get("IPython")) is not None and (_sh := _ip.get_ipython()) is not None:
    _sh.run_line_magic("matplotlib", "inline")
    ep.use_style()

# %% [markdown]
# ## Exercise 6.1 — Geiger–Müller net rate and optimal division of extra time
#
# **Problem.** A counter records $G_0 = 412$ counts in $t_{g,0} = 5\ \text{min}$
# with a sample and $B_0 = 125$ counts in $t_{b,0} = 5\ \text{min}$ without it.
# Find the net source rate and its uncertainty, and determine how an additional
# $\Delta T = 10\ \text{min}$ should be divided to improve precision most.
#
# **Derivation.**
#
# 1. From the initial $5 + 5\ \text{min}$ data:
#    $R_g = 412 / 5 = 82.40\ \text{min}^{-1}$,
#    $R_b = 125 / 5 = 25.00\ \text{min}^{-1}$, and
#
#    $$ R_s = R_g - R_b = 57.40\ \text{min}^{-1} = 0.9567\ \text{s}^{-1}, \qquad u_{R_s} = \sqrt{\frac{412}{5^2} + \frac{125}{5^2}} = \frac{\sqrt{537}}{5} = 4.6347\ \text{min}^{-1} = 0.07724\ \text{s}^{-1} . $$
#
# 2. Combining the existing runs with additional durations $\Delta t_g \ge 0$
#    and $\Delta t_b = 10 - \Delta t_g \ge 0$ gives *total* counting times
#    $t_g = 5 + \Delta t_g$ and $t_b = 5 + \Delta t_b$ summing to
#    $T_{\text{tot}} = 20\ \text{min}$. Minimising
#    $R_g / t_g + R_b / t_b$ sets the *total* durations in the ratio
#    $t_g / t_b = \sqrt{R_g / R_b} = \sqrt{82.4 / 25.0} = 1.8155$, so
#    $t_g = 12.896\ \text{min}$ and $t_b = 7.104\ \text{min}$. Subtracting the
#    $5\ \text{min}$ already acquired on each channel allocates
#    **$\Delta t_g = 7.90\ \text{min}$** to the sample and
#    **$\Delta t_b = 2.10\ \text{min}$** to background, lowering expected
#    $u_{R_s}$ to $3.15\ \text{min}^{-1}$. (For a standalone fresh $10\ \text{min}$
#    experiment ignoring prior counts, the split is $6.45\ \text{min}$ gross and
#    $3.55\ \text{min}$ background.)

# %%
G0, tg0 = 412, 5.0
B0, tb0 = 125, 5.0

Rg_est = G0 / tg0
Rb_est = B0 / tb0
Rs_min = Rg_est - Rb_est
u_Rs_min = float(np.sqrt(G0 / tg0**2 + B0 / tb0**2))

T_final = tg0 + tb0 + 10.0
ratio_opt = float(np.sqrt(Rg_est / Rb_est))
tg_tot_opt = T_final * ratio_opt / (1.0 + ratio_opt)
tb_tot_opt = T_final - tg_tot_opt
dt_g_extra = tg_tot_opt - tg0
dt_b_extra = tb_tot_opt - tb0
u_Rs_after = float(np.sqrt(Rg_est / tg_tot_opt + Rb_est / tb_tot_opt))

print("initial net rate (per min) :", ep.format_result(Rs_min, u_Rs_min, "/min"))
print("initial net rate (per s)   :", ep.format_result(Rs_min / 60.0, u_Rs_min / 60.0, "/s"))
print(f"optimal split of next 10 min (pooled 20 min total): {dt_g_extra:.2f} min gross, {dt_b_extra:.2f} min background")
print(f"expected pooled uncertainty : {u_Rs_after:.3f} /min  (vs equal 5+5 extra split: {np.sqrt(Rg_est / 10.0 + Rb_est / 10.0):.3f} /min)")

assert abs(Rs_min - 57.4) < 1e-12
assert abs(u_Rs_min - np.sqrt(537.0) / 5.0) < 1e-12
assert dt_g_extra > 0.0 and dt_b_extra > 0.0
assert abs((dt_g_extra + dt_b_extra) - 10.0) < 1e-12
assert u_Rs_after < np.sqrt(Rg_est / 10.0 + Rb_est / 10.0)

# %% [markdown]
# ## Exercise 6.2 — Constrained minimisation of net-rate variance
#
# **Problem.** Prove that minimising $V(t_g) = R_g / t_g + R_b / t_b$ subject to
# $t_g + t_b = T$ yields $t_g / t_b = \sqrt{R_g / R_b}$ and
# $u_{R_s,\min} = (\sqrt{R_g} + \sqrt{R_b}) / \sqrt{T}$.
#
# **Derivation.** By the Cauchy–Schwarz inequality (or by differentiating
# $V(t_g) = R_g / t_g + R_b / (T - t_g)$ directly),
#
# $$ T\,V = (t_g + t_b)\left(\frac{R_g}{t_g} + \frac{R_b}{t_b}\right)
#    = \left(\sqrt{R_g} + \sqrt{R_b}\right)^2 + \left(\sqrt{\frac{R_g t_b}{t_g}} - \sqrt{\frac{R_b t_g}{t_b}}\right)^2 \ge \left(\sqrt{R_g} + \sqrt{R_b}\right)^2 , $$
#
# with equality if and only if $\sqrt{R_g t_b / t_g} = \sqrt{R_b t_g / t_b}$,
# that is, $t_g / t_b = \sqrt{R_g / R_b}$, where $u_{R_s,\min} = \sqrt{V_{\min}} = (\sqrt{R_g} + \sqrt{R_b}) / \sqrt{T}$.

# %%
Rg_test, Rb_test, T_test = 18.0, 4.5, 1200.0
res_opt = optimize.minimize_scalar(
    lambda fg: Rg_test / (fg * T_test) + Rb_test / ((1.0 - fg) * T_test),
    bounds=(1e-4, 1.0 - 1e-4),
    method="bounded",
    options={"xatol": 1e-11},
)
fg_num = float(res_opt.x)
fg_exact = float(np.sqrt(Rg_test) / (np.sqrt(Rg_test) + np.sqrt(Rb_test)))
u_min_num = float(np.sqrt(res_opt.fun))
u_min_exact = float((np.sqrt(Rg_test) + np.sqrt(Rb_test)) / np.sqrt(T_test))

print(f"optimal t_g / T : numerical {fg_num:.6f},  analytical {fg_exact:.6f}")
print(f"minimum u(R_s)  : numerical {u_min_num:.6f} /s,  analytical {u_min_exact:.6f} /s")

assert abs(fg_num - fg_exact) < 1e-6
assert abs(u_min_num - u_min_exact) < 1e-10

# %% [markdown]
# ## Exercise 6.3 — Total counts and duration for a 1 % rate measurement
#
# **Problem.** How many counts are needed for a $1.0\ \%$ relative uncertainty
# on a pure Poisson rate, and how long does that take at $R_s = 3.0\ \text{s}^{-1}$?
# How does the required time change if a precisely known background
# $R_b = 1.0\ \text{s}^{-1}$ is also present?
#
# **Derivation.**
#
# 1. With zero background, $u_R / R = 1 / \sqrt{N} = 0.01 \implies N = 10\,000$
#    counts. At $R_s = 3.0\ \text{s}^{-1}$, the required counting duration is
#    $t_0 = N / R_s = 10\,000 / 3.0 = 3333.3\ \text{s}$ $(55.56\ \text{min})$.
# 2. With a known background $R_b = 1.0\ \text{s}^{-1}$ $(u_{R_b} = 0)$, the
#    gross rate is $R_g = R_s + R_b = 4.0\ \text{s}^{-1}$, so
#    $u_{R_s} = \sqrt{R_g / t}$ and setting $u_{R_s} / R_s = 0.01$ requires
#    $t_{\text{bg}} = R_g / (0.01\,R_s)^2 = 4.0 / 0.03^2 = 4444.4\ \text{s}$
#    (or $74.07\ \text{min}$, a factor $R_g / R_s = 4 / 3$ longer, collecting
#    $17\,778$ gross counts).

# %%
rel_target = 0.01
Rs_63 = 3.0
Rb_63 = 1.0

N_req = int(round(1.0 / rel_target**2))
t_pure = N_req / Rs_63
t_with_known_bg = (Rs_63 + Rb_63) / (rel_target * Rs_63) ** 2

print(f"pure source: N = {N_req} counts,  t = {t_pure:.1f} s ({t_pure / 60.0:.2f} min)")
print(f"with known 1 /s background: t = {t_with_known_bg:.1f} s ({t_with_known_bg / 60.0:.2f} min)")

assert N_req == 10_000
assert abs(t_pure - 10_000.0 / 3.0) < 1e-10
assert abs(t_with_known_bg / t_pure - 4.0 / 3.0) < 1e-12

# %% [markdown]
# ## Exercise 6.4 — Coverage audit of the shifted interval $N \pm \sqrt{N + 1}$
#
# **Problem.** Compute the exact coverage of $N \pm \sqrt{N + 1}$ across
# $\mu \in [0.2, 30]$ and compare it against $N \pm \sqrt{N}$ and the exact
# Garwood interval (`ep.poisson_interval`).
#
# **Analysis.** Adding $1$ inside the radical prevents zero-width collapse at
# $N = 0$ (giving $[0, 1]$ on $\mu \ge 0$ instead of $[0, 0]$ width) and widens every
# interval slightly toward the skewed upper Poisson tail. Across $\mu \in [0.2, 30]$,
# minimum coverage improves markedly from $0.16$ (under $N \pm \sqrt{N}$ intervals) to
# $0.60$ (under $N \pm \sqrt{N + 1}$, dipping to $0.62$ at discrete sawtooth steps
# such as $\mu = 5 + \sqrt{6} \approx 7.45$ counts), and for $\mu \ge 3$ its average
# coverage is $0.696$. Nonetheless,
# only the Garwood interval guarantees coverage $\ge 0.6827$ for *every* $\mu > 0$.

# %%
mu_64 = np.linspace(0.2, 30.0, 300)
kk_64 = np.arange(0, 120)
lo_gar, hi_gar = ep.poisson_interval(kk_64, cl=0.6827)

cov_plain_64 = np.empty_like(mu_64)
cov_shift_64 = np.empty_like(mu_64)
cov_gar_64 = np.empty_like(mu_64)
for idx_m, m_val in enumerate(mu_64):
    pk = stats.poisson.pmf(kk_64, m_val)
    cov_plain_64[idx_m] = float(pk[np.abs(kk_64 - m_val) <= np.sqrt(kk_64)].sum())
    cov_shift_64[idx_m] = float(pk[np.abs(kk_64 - m_val) <= np.sqrt(kk_64 + 1.0)].sum())
    cov_gar_64[idx_m] = float(pk[(lo_gar <= m_val) & (m_val <= hi_gar)].sum())

print(f"min coverage on mu in [0.2, 30]: N +/- sqrt(N)   = {cov_plain_64.min():.3f}")
print(f"min coverage on mu in [0.2, 30]: N +/- sqrt(N+1) = {cov_shift_64.min():.3f}  (for mu >= 3: {cov_shift_64[mu_64 >= 3.0].min():.3f})")
print(f"min coverage on mu in [0.2, 30]: Garwood exact   = {cov_gar_64.min():.4f}")

assert cov_shift_64.min() > 0.59 > cov_plain_64.min()
assert cov_shift_64[mu_64 >= 3.0].min() > 0.61
assert cov_shift_64[mu_64 >= 3.0].mean() > 0.6827
assert cov_gar_64.min() >= 0.6827 - 1e-9

# %% [markdown]
# ## Exercise 6.5 — Paralysable counter saturation and dual-rate ambiguity
#
# **Problem.** For a paralysable counter obeying $m(n) = n\,e^{-n\tau}$, find
# its maximum recorded rate and explain why any measured $m < m_{\max}$ admits
# two physical true rates.
#
# **Derivation.** An event is recorded only if the preceding inter-arrival gap
# exceeds $\tau$, which for a Poisson stream occurs with probability $e^{-n\tau}$;
# hence $m(n) = n\,e^{-n\tau}$. Differentiating with respect to $n$,
#
# $$ \frac{\mathrm{d}m}{\mathrm{d}n} = (1 - n\tau)\,e^{-n\tau} = 0 \implies n^{\ast} = \frac{1}{\tau}, \qquad m_{\max} = m(n^{\ast}) = \frac{1}{e\,\tau} \approx \frac{0.36788}{\tau} . $$
#
# Because $m(n)$ rises monotonically from $0$ to $m_{\max}$ on $(0, 1/\tau)$
# and falls monotonically back toward $0$ on $(1/\tau, \infty)$ as overlapping
# arrivals lock the detector continuously dead, every observed rate
# $0 < m < m_{\max}$ intersects $n\,e^{-n\tau}$ twice: once on the normal
# unsaturated branch $n_{\text{low}} < 1/\tau$ and once on the choked branch
# $n_{\text{high}} > 1/\tau$ (given analytically via the two real branches
# $W_0$ and $W_{-1}$ of Lambert's $W$ function via $n = -W(-m\tau) / \tau$ directly). In
# practice, moving the source slightly closer distinguishes the branches: on
# $n_{\text{low}}$, $m$ increases; on $n_{\text{high}}$, $m$ *decreases*.

# %%
tau_par = 2.0e-6  # 2.0 microseconds
n_star = 1.0 / tau_par
m_max = float(1.0 / (np.e * tau_par))


def solve_paralysable_branches(m_obs: float, tau_val: float) -> tuple[float, float]:
    """Return (n_low, n_high) solving n * exp(-n * tau_val) = m_obs for 0 < m_obs < 1/(e*tau_val)."""
    ns = 1.0 / tau_val
    f_root = lambda n_val: n_val * np.exp(-n_val * tau_val) - m_obs
    n_lo = float(optimize.brentq(f_root, 0.0, ns))
    # Find upper bracket past 1/tau where n * exp(-n*tau) < m_obs
    n_up = 2.0 * ns
    while f_root(n_up) > 0.0:
        n_up *= 2.0
    n_hi = float(optimize.brentq(f_root, ns, n_up))
    return n_lo, n_hi


m_test = 0.75 * m_max
n_lo, n_hi = solve_paralysable_branches(m_test, tau_par)
n_lo_w = float((-special.lambertw(-m_test * tau_par, k=0) / tau_par).real)
n_hi_w = float((-special.lambertw(-m_test * tau_par, k=-1) / tau_par).real)

print(f"saturation peak : n* = {n_star:.0f} /s,  m_max = {m_max:.1f} /s")
print(f"for recorded m = {m_test:.1f} /s: n_low = {n_lo:.1f} /s,  n_high = {n_hi:.1f} /s")

assert n_lo < n_star < n_hi
assert abs(n_lo - n_lo_w) / n_lo_w < 1e-10
assert abs(n_hi - n_hi_w) / n_hi_w < 1e-10
assert abs(n_lo * np.exp(-n_lo * tau_par) - m_test) < 1e-8
assert abs(n_hi * np.exp(-n_hi * tau_par) - m_test) < 1e-8

fig, axes = ep.figure(1, 2)

# (a) Exercise 6.4: Coverage comparison across mu in [0.2, 30]
ax = axes[0]
ax.plot(mu_64, cov_plain_64, color=ep.COLORS["crimson"], lw=1.1, label=r"$N \pm \sqrt{N}$")
ax.plot(mu_64, cov_shift_64, color=ep.COLORS["cerulean"], lw=1.3, label=r"$N \pm \sqrt{N + 1}$")
ax.plot(mu_64, cov_gar_64, color=ep.COLORS["cobalt"], lw=1.4, label="exact (Garwood)")
ax.axhline(0.6827, color="#222222", ls=":", lw=1.0)
ax.set_xlabel(r"true mean count $\mu$ (-)")
ax.set_ylabel("coverage probability (-)")
ax.set_xlim(0.0, 30.0)
ax.set_ylim(0.28, 1.04)
ax.legend(loc="lower right")
ep.panel_label(ax, "(a)", x=0.96, y=0.95, ha="right")

# (b) Exercise 6.5: Non-paralysable vs paralysable dead-time response and dual roots
ax = axes[1]
x_ntau = np.linspace(0.0, 4.0, 400)
ax.plot(x_ntau, x_ntau / (1.0 + x_ntau), "--", color=ep.COLORS["cerulean"], lw=1.4, label="non-paralysable")
ax.plot(x_ntau, x_ntau * np.exp(-x_ntau), "-", color=ep.COLORS["cobalt"], lw=1.7, label="paralysable")
ax.axhline(m_test * tau_par, color=ep.COLORS["crimson"], ls=":", lw=1.1, label=r"measured $m\tau$")
ax.plot(
    [n_lo * tau_par, n_hi * tau_par],
    [m_test * tau_par, m_test * tau_par],
    "o",
    color=ep.COLORS["crimson"],
    ms=5.5,
)
ax.plot(1.0, 1.0 / np.e, "s", color="#222222", ms=5.0, label=r"peak $m_{\max}\tau = e^{-1}$")
ax.set_xlabel(r"dimensionless true rate $n\tau$ (-)")
ax.set_ylabel(r"dimensionless recorded rate $m\tau$ (-)")
ax.set_xlim(0.0, 4.0)
ax.set_ylim(0.0, 1.04)
ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.88))
ep.panel_label(ax, "(b)")
plt.show()

# %% [markdown]
# ### How to Read the Figure
#
# * **Panel `(a)` (Exercise 6.4 small-count coverage):** Replacing $N \pm \sqrt{N}$
#   (crimson) by $N \pm \sqrt{N + 1}$ (cerulean) lifts small $\mu$ coverage from
#   $< 0.35$ into $[0.60, 0.90]$ and averages $0.696$ for $\mu \ge 3$,
#   while Garwood's exact interval (cobalt) guarantees coverage $\ge 0.6827$
#   for every $\mu$.
# * **Panel `(b)` (Exercise 6.5 dead-time models):** Unlike a non-paralysable
#   counter whose recorded rate approaches $1/\tau$ monotonically (dashed
#   cerulean), a paralysable counter peaks at $m_{\max}\tau = e^{-1} \approx 0.368$
#   at $n^{\ast}\tau = 1$ (black square) and then declines, creating two
#   intersections (crimson circles) for every sub-peak measurement $m < m_{\max}$.
#
# ***
#
# **Previous Solutions:** [Chapter 5 — Worked Solutions](05_solutions.ipynb) &nbsp;·&nbsp; **Next Chapter:** [7. Estimators and maximum likelihood](../notebooks/part2_probability_statistics/07_estimators_and_maximum_likelihood.ipynb)
