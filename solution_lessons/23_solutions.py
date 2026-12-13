# %% [markdown]
# # Chapter 23 — Worked Solutions: Molecular simulation — pressure and diffusion in a Lennard-Jones liquid
#
# [← Back to Chapter 23](../notebooks/part5_examples/23_md_lennard_jones.ipynb)
#
# These worked solutions load the package-bundled Lennard-Jones NVE trajectory
# via `ep.load_lj_md()` and solve Exercises 1–5 self-containedly in pure NumPy
# and `errprop` without external scripts or relative file paths.
# %%
md = ep.load_lj_md()
par = md["params"]
time = md["time"]
U = md["U_per_N"]
E = md["E_per_N"]
T = md["T"]
P = md["P"]
lag = md["lag_time"]
msd = md["msd_blocks"]
dt = float(par["dt"])
N_part = int(par["N"])
rho = float(par["density"])
L_box = float(par["box_length"])

u_P_full = float(ep.block_means(P, 500).std(ddof=1) / np.sqrt(P.size // 500))
sel_28 = (lag >= 2.0) & (lag <= 8.0)
D_blocks = np.array([np.polyfit(lag[sel_28], msd[sel_28, b], 1)[0] / 6.0 for b in range(msd.shape[1])])
D_pbc, _, u_D_pbc = ep.mean_sem(D_blocks)

# %% [markdown]
# ## Exercise 1: Five-Subrun Replica Consistency Test
#
# ### Mathematical Strategy
#
# Dividing the 40 000-step $(200\,\tau)$ trajectory into $K = 5$ consecutive
# sub-runs of $M_{\mathrm{sub}} = 8000$ steps [$40\,\tau \approx 700\,\tau_{\mathrm{int},P}$
# each] produces five virtually independent replicas. Within each replica,
# $n_b = 20$ blocks of $b = 400$ steps $(2.0\,\tau)$ yield a mean pressure
# $\bar{P}_k$ and internal block uncertainty $u_k$. Consistency requires
# $\chi^2_\nu$ across the five replicas to be of order unity and the inter-replica
# standard error $s_{\bar{P}} / \sqrt{5}$ to agree with $u_{\mathrm{full}}(P)$.
# %%
n_rep_sub = 5
sub_len = P.size // n_rep_sub
b_sub = 400

P_means, P_uncs = [], []
for k in range(n_rep_sub):
    seg = P[k * sub_len : (k + 1) * sub_len]
    bm = ep.block_means(seg, b_sub)
    P_means.append(float(seg.mean()))
    P_uncs.append(float(bm.std(ddof=1) / np.sqrt(bm.size)))

P_means = np.array(P_means)
P_uncs = np.array(P_uncs)
P_wm, u_P_wm, chi2_red_rep = ep.weighted_mean(P_means, P_uncs)
_, _, sem_across_reps = ep.mean_sem(P_means)

for k, (pm, pu) in enumerate(zip(P_means, P_uncs), start=1):
    print(f"Sub-run {k}: P = {pm:.5f} +/- {pu:.5f} eps/sigma^3")
print(f"\nInter-replica SEM (5 means) : {sem_across_reps:.5f} eps/sigma^3")
print(f"Weighted mean uncertainty   : {u_P_wm:.5f} eps/sigma^3")
print(f"Full-run block uncertainty  : {u_P_full:.5f} eps/sigma^3")
print(f"Reduced chi-square (dof=4)  : {chi2_red_rep:.3f}")

assert chi2_red_rep < 2.37
assert np.isclose(u_P_wm, u_P_full, rtol=0.20)
assert abs(P_means.mean() - P.mean()) < 1e-12

# %% [markdown]
# ## Exercise 2: Velocity-Verlet Time-Step Convergence — $\Delta t$ Refinement
#
# ### Mathematical Strategy
#
# Velocity-Verlet is a symmetric second-order symplectic integrator whose
# conserved shadow Hamiltonian differs from the true Hamiltonian $E = U + K$ by
# $\mathcal{O}(\Delta t^2)$ whenever the pair force is continuously
# differentiable at the cutoff $[u_{\mathrm{sf}}(r) = u_{\mathrm{LJ}}(r) - u_{\mathrm{LJ}}(r_{\mathrm{c}}) - (r - r_{\mathrm{c}}) u_{\mathrm{LJ}}'(r_{\mathrm{c}})]$.
# Integrating an identical initial liquid state $(\mathbf{r}_0, \mathbf{v}_0)$
# $(N = 32,\; \rho = 0.8)$ over $t_{\mathrm{end}} = 0.40\,\tau$ (within the
# deterministic Lyapunov horizon) at step sizes
# $\Delta t \in \{0.010, 0.005, 0.0025\}\,\tau$ verifies the observed order
# $p \approx 2$ of the energy ripple $\sigma(E/N)$ via `ep.observed_order` and
# measures the deterministic time-step shift in $\langle P\rangle$.
# %%
def mini_lj_setup(n_cells=2, rho_val=0.8, seed=2302):
    rng_md = np.random.default_rng(seed)
    n_p = 4 * n_cells**3
    L_c = (n_p / rho_val) ** (1.0 / 3.0)
    a_lat = L_c / n_cells
    basis = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]])
    cells = np.array([[i, j, k] for i in range(n_cells) for j in range(n_cells) for k in range(n_cells)])
    r0 = ((cells[:, None, :] + basis[None, :, :]).reshape(-1, 3)) * a_lat
    iu, ju = np.triu_indices(n_p, k=1)
    rc = 0.48 * L_c
    rc2 = rc**2
    u_rc = 4.0 * (rc**-12 - rc**-6)
    f_rc = 24.0 * (2.0 * rc**-13 - rc**-7)

    def forces_fn(r_pos):
        d = r_pos[iu] - r_pos[ju]
        d -= L_c * np.round(d / L_c)
        r2 = np.einsum("ij,ij->i", d, d)
        m = r2 < rc2
        dm, r2m = d[m], r2[m]
        rm = np.sqrt(r2m)
        inv2 = 1.0 / r2m
        inv6 = inv2**3
        f_mag = 24.0 * inv6 * (2.0 * inv6 - 1.0) / rm - f_rc
        fr = f_mag / rm
        fvec = fr[:, None] * dm
        F = np.zeros((n_p, 3))
        ium, jum = iu[m], ju[m]
        for dim in range(3):
            F[:, dim] = (np.bincount(ium, weights=fvec[:, dim], minlength=n_p)
                         - np.bincount(jum, weights=fvec[:, dim], minlength=n_p))
        U_tot = float(np.sum(4.0 * inv6 * (inv6 - 1.0) - u_rc + (rm - rc) * f_rc))
        W_tot = float(np.sum(f_mag * rm))
        return F, U_tot, W_tot

    v0 = rng_md.normal(size=(n_p, 3))
    v0 -= v0.mean(axis=0)
    v0 *= np.sqrt(1.0 / (np.sum(v0**2) / (3 * n_p - 3)))
    F0, _, _ = forces_fn(r0)
    dt_eq = 0.005
    for step_i in range(200):
        v0 = v0 + 0.5 * dt_eq * F0
        r0 = r0 + dt_eq * v0
        F0, _, _ = forces_fn(r0)
        v0 = v0 + 0.5 * dt_eq * F0
        if step_i % 25 == 0:
            v0 *= np.sqrt(1.0 / (np.sum(v0**2) / (3 * n_p - 3)))
    return r0, v0, forces_fn, n_p, L_c**3, rho_val


def run_verlet(r_init, v_init, forces_fn, n_p, vol, rho_val, dt_step, t_total=0.40):
    r_c, v_c = r_init.copy(), v_init.copy()
    F_c, _, _ = forces_fn(r_c)
    n_steps = int(round(t_total / dt_step))
    E_tr = np.empty(n_steps)
    P_tr = np.empty(n_steps)
    U_tr = np.empty(n_steps)
    for s in range(n_steps):
        v_c = v_c + 0.5 * dt_step * F_c
        r_c = r_c + dt_step * v_c
        F_c, U_val, W_val = forces_fn(r_c)
        v_c = v_c + 0.5 * dt_step * F_c
        K_val = 0.5 * float(np.sum(v_c**2))
        T_val = 2.0 * K_val / (3 * n_p - 3)
        E_tr[s] = (U_val + K_val) / n_p
        U_tr[s] = U_val / n_p
        P_tr[s] = rho_val * T_val + W_val / (3.0 * vol)
    return E_tr, U_tr, P_tr


r0_eq, v0_eq, f_lj, n32, V32, rho32 = mini_lj_setup()
dts = [0.0025, 0.0050, 0.0100]  # fine, medium, coarse
verlet_runs = {h: run_verlet(r0_eq, v0_eq, f_lj, n32, V32, rho32, h) for h in dts}

e_stds = [float(verlet_runs[h][0].std(ddof=1)) for h in dts]
p_order = ep.observed_order(e_stds[0], e_stds[1], e_stds[2], ratio=2.0)
dP_dt = abs(float(verlet_runs[0.0050][2].mean() - verlet_runs[0.0025][2].mean()))
dU_dt = abs(float(verlet_runs[0.0050][1].mean() - verlet_runs[0.0025][1].mean()))

for h, es in zip(dts, e_stds):
    print(f"dt = {h:.4f} tau: std(E/N) = {es:.3e} eps, <U/N> = {verlet_runs[h][1].mean():.5f}, <P> = {verlet_runs[h][2].mean():.5f}")
print(f"Observed convergence order of std(E/N): p = {p_order:.3f} (theoretical 2.000)")
print(f"|P(0.005) - P(0.0025)| = {dP_dt:.5f} vs. statistical u(P) = {u_P_full:.5f} eps/sigma^3")

assert 1.85 < p_order < 2.15
assert dP_dt < 1.2 * u_P_full
assert dU_dt < 1e-3

# %% [markdown]
# ## Exercise 3: Yeh–Hummer Hydrodynamic Finite-Size Correction to Self-Diffusion
#
# ### Mathematical Strategy
#
# By Yeh and Hummer (2004), a cubic periodic box of side $L = (N / \rho)^{1/3}$
# depresses the self-diffusion coefficient by
#
# $$ \Delta D_{\mathrm{YH}}(L) = \frac{\xi\,k_{\mathrm{B}} T}{6\pi\eta L} , \qquad \xi = 2.837297 , $$
#
# so $D_\infty = D_{\mathrm{PBC}}(L_{256}) + \Delta D_{\mathrm{YH}}(L_{256})$
# and $D_{\mathrm{PBC}}(L_{500}) = D_\infty - \Delta D_{\mathrm{YH}}(L_{500})$.
# Propagating $D_{\mathrm{PBC}}(L_{256})$, $T$, and $\eta = 2.05 \pm 0.15\ \varepsilon\tau/\sigma^3$
# with `ep.propagate` yields $u(D_\infty)$.
# %%
xi_yh = 2.837297
T_mean = float(T.mean())
u_T_mean = float(ep.block_means(T, 500).std(ddof=1) / np.sqrt(T.size // 500))
eta_lj, u_eta_lj = 2.05, 0.15
L_500 = float((500.0 / rho) ** (1.0 / 3.0))


def D_inf_model(D_obs, T_val, eta_val):
    return D_obs + xi_yh * T_val / (6.0 * np.pi * eta_val * L_box)


D_inf, u_D_inf = ep.propagate(D_inf_model, [D_pbc, T_mean, eta_lj], [u_D_pbc, u_T_mean, u_eta_lj])
dD_256 = D_inf - D_pbc
D_500 = float(D_inf - xi_yh * T_mean / (6.0 * np.pi * eta_lj * L_500))
shift_256_to_500 = D_500 - D_pbc

print(f"D_PBC (N = 256, L = {L_box:.3f}) : {D_pbc:.4f} +/- {u_D_pbc:.4f} sigma^2/tau")
print(f"D_PBC (N = 500, L = {L_500:.3f}) : {D_500:.4f} sigma^2/tau  (increase +{shift_256_to_500 / D_pbc:.1%})")
print(f"D_inf (N -> inf)              : {D_inf:.4f} +/- {u_D_inf:.4f} sigma^2/tau  (Yeh-Hummer + {dD_256 / D_pbc:.1%})")

assert dD_256 > 5.0 * u_D_pbc
assert D_pbc < D_500 < D_inf

# %% [markdown]
# The Yeh–Hummer finite-size shift [$+16.5\,\%$ from $N = 256$ to $N \to \infty$,
# and $+3.3\,\%$ between $N = 256$ and $N = 500$] is nearly ten times larger
# than the $1.7\,\%$ statistical block uncertainty $u(D_{\mathrm{PBC}})$.
#
# ## Exercise 4: Microcanonical Heat Capacity via Lebowitz–Percus–Verlet and Block Jackknife
#
# ### Mathematical Strategy
#
# In an NVE system with $f = 3N - 3$ translational degrees of freedom, total
# kinetic energy is $K = N(E/N - U/N) = \frac{1}{2} f T$. The Lebowitz–Percus–Verlet
# (1967) relation links microcanonical kinetic variance to the reduced per-particle
# isochoric heat capacity $c_V = C_V / (N k_{\mathrm{B}})$:
#
# $$ \frac{\langle K^2\rangle - \langle K\rangle^2}{\langle K\rangle^2} = \frac{2}{f}\left(1 - \frac{f}{2 N c_V}\right) \qquad\Longrightarrow\qquad c_V = \frac{f / (2 N)}{1 - \dfrac{f}{2}\,\dfrac{\langle K^2\rangle - \langle K\rangle^2}{\langle K\rangle^2}} . $$
#
# Notice that $c_V$ is a strongly *nonlinear* convex function of the second
# moment $\mathrm{Var}(K)$: because $1 - \frac{f}{2}\frac{\mathrm{Var}(K)}{\langle K\rangle^2} \approx 1 - 0.56 = 0.44$
# sits in the denominator, underestimating $\mathrm{Var}(K)$ inside short
# correlated blocks biases per-block $c_V$ downward. Passing an $(80 \times 2)$
# array of block first and second moments $[\bar{K}_j,\; \overline{K^2}_j]$ to
# `ep.jackknife` evaluates the full-run variance across $n_b - 1 = 79$ blocks at
# a time, eliminating short-block variance loss.
# %%
K_tot = N_part * (E - U)
f_dof = 3 * N_part - 3
assert np.allclose(K_tot, 0.5 * f_dof * T, rtol=2e-4)

n_blk_cv = 80
b_cv = K_tot.size // n_blk_cv
K_reshaped = K_tot[: n_blk_cv * b_cv].reshape(n_blk_cv, b_cv)
block_moments = np.column_stack([K_reshaped.mean(axis=1), (K_reshaped**2).mean(axis=1)])


def lpv_cv_from_moments(mom_2d):
    k1 = float(mom_2d[:, 0].mean())
    k2 = float(mom_2d[:, 1].mean())
    var_k = k2 - k1**2
    return (f_dof / (2.0 * N_part)) / (1.0 - 0.5 * f_dof * var_k / (k1**2))


cv_est, u_cv_jk = ep.jackknife(block_moments, lpv_cv_from_moments)

# Compare against naive per-block evaluation on short blocks of 50 steps
K_short = K_tot.reshape(-1, 50)
cv_short_blocks = np.array([
    (f_dof / (2.0 * N_part)) / (1.0 - 0.5 * f_dof * row.var(ddof=1) / (row.mean() ** 2))
    for row in K_short
])

print(f"Isochoric heat capacity c_V = C_V / (N k_B): {cv_est:.3f} +/- {float(u_cv_jk):.3f}  (ideal gas: 1.500)")
print(f"Short-block (50 steps) per-block mean c_V  : {cv_short_blocks.mean():.3f}  (severe downward correlation bias)")

assert 2.3 < cv_est < 3.1
assert float(u_cv_jk) < 0.20
assert cv_short_blocks.mean() < cv_est - 0.4

# %% [markdown]
# At $(\rho, T) = (0.80, 0.984)$, the dense Lennard-Jones liquid has
# $c_V \approx 2.66 \pm 0.08$ (well above the ideal-gas value $3/2$ due to
# configurational heat capacity), while evaluating $c_V$ inside short 50-step
# blocks biases $c_V$ down toward $1.9$ because intra-block correlation
# suppresses $\mathrm{Var}(K)$.
#
# ## Exercise 5: Split-Half Detection of Incomplete Equilibration
#
# ### Mathematical Strategy
#
# Superimposing an exponential relaxation transient
# $\Delta T_{\mathrm{trans}}(t) = \Delta T_0 \exp(-t / \tau_{\mathrm{eq}})$
# $(\Delta T_0 = +0.045,\; \tau_{\mathrm{eq}} = 18\,\tau)$ onto the stationary
# NVE series $T(t)$ models starting production prematurely. After discarding
# $t_{\mathrm{discard}}$, we split the remaining trajectory into two equal
# halves and compute $|z(t_{\mathrm{discard}})| = |\bar{T}_1 - \bar{T}_2| / \sqrt{u_{\mathrm{blk},1}^2 + u_{\mathrm{blk},2}^2}$.
# %%
T_bad = T + 0.045 * np.exp(-time / 18.0)
discards = np.arange(0.0, 85.0, 5.0)
z_block_curve, z_naive_curve = [], []

for td in discards:
    rem = T_bad[time >= td]
    h_rem = rem.size // 2
    s1, s2 = rem[:h_rem], rem[h_rem : 2 * h_rem]
    u1 = ep.block_means(s1, 500).std(ddof=1) / np.sqrt(h_rem // 500)
    u2 = ep.block_means(s2, 500).std(ddof=1) / np.sqrt(h_rem // 500)
    z_block_curve.append(float(abs(s1.mean() - s2.mean()) / np.hypot(u1, u2)))
    z_naive_curve.append(float(abs(s1.mean() - s2.mean()) / np.hypot(ep.mean_sem(s1)[2], ep.mean_sem(s2)[2])))

z_block_curve = np.array(z_block_curve)
z_naive_curve = np.array(z_naive_curve)
safe_td = float(discards[int(np.argmax(z_block_curve < 1.5))])

print(f"No discard (t_discard = 0 tau) : block |z| = {z_block_curve[0]:.2f}, naive |z| = {z_naive_curve[0]:.2f}")
print(f"Minimum discard for block |z| < 1.5: t_discard = {safe_td:.0f} tau (~{safe_td / 18.0:.1f} tau_eq)")

assert z_block_curve[0] > 4.0
assert z_block_curve[-1] < 1.2
assert 30.0 <= safe_td <= 60.0

# %%
fig, axes = ep.figure(1, 2)

ax = axes[0]
ax.loglog(dts, e_stds, "o-", color=ep.COLORS["cobalt"], label=r"measured $\sigma(E/N)$")
ep.slope_triangle(ax, x0=0.0038, y0=4.5e-5, slope=2.0, width_decades=0.32, label="slope 2")
ax.set_xlim(0.0018, 0.014)
ax.set_ylim(1e-5, 2e-3)
ax.set_xticks([0.0025, 0.005, 0.010])
ax.set_xticklabels(["0.0025", "0.005", "0.010"])
ax.xaxis.set_minor_formatter(plt.NullFormatter())
ax.set_xlabel(r"time step $\Delta t$ ($\tau$)")
ax.set_ylabel(r"energy ripple $\sigma(E/N)$ ($\varepsilon$)")
ax.legend(loc="upper left", fontsize=8.5)
ep.panel_label(ax, "(a)", x=0.88, y=0.14)

ax = axes[1]
ax.plot(discards, z_block_curve, "o-", color=ep.COLORS["cobalt"], label="block-averaged $|z|$")
ax.plot(discards, z_naive_curve, "s--", color=ep.COLORS["crimson"], label="naive uncorrelated $|z|$")
ax.axhline(1.5, color="0.4", ls=":", lw=1.0, label="$|z| = 1.5$ threshold")
ax.set_xlim(0, 80)
ax.set_ylim(0, 32)
ax.set_xlabel(r"discarded equilibration time $t_{\mathrm{discard}}$ ($\tau$)")
ax.set_ylabel("split-half $|z|$-statistic (-)")
ax.legend(loc="upper right", fontsize=8.0)
ep.panel_label(ax, "(b)", x=0.05, y=0.94)
plt.show()

# %% [markdown]
# * **Panel (a)** confirms Exercise 2: halving the velocity-Verlet step size
#   reduces the microcanonical energy oscillation $\sigma(E/N)$ by a factor of
#   four $(\mathcal{O}(\Delta t^2))$.
# * **Panel (b)** illustrates Exercise 5: the block-averaged split-half
#   $|z|$ statistic cleanly detects the unrelaxed thermal transient at
#   $t_{\mathrm{discard}} = 0$ $(|z| > 7)$ and settles below $1.5$ once roughly
#   $2.5\,\tau_{\mathrm{eq}}$ $(45\,\tau)$ has been discarded, whereas naive
#   error bars continue to issue false alarms $(|z| > 2.5)$ even after full
#   equilibration.
#
# * * *
#
# [← Chapter 22 Solutions](22_solutions.ipynb) &nbsp;·&nbsp; [Chapter 24 Solutions →](24_solutions.ipynb)
