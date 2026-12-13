# %% [markdown]
# # 2. Measuring instruments
#
# **Track:** core &nbsp;·&nbsp; **Prerequisites:** Chapter 1
#
# **Reading:** Taylor, ch. 1.5 · Fornasini, ch. 3 and 4.2, Appendices D.1 and
# E.7 · JCGM 100:2008 (GUM), annex F.2.2 · Bentley, *Principles of Measurement
# Systems* · Doebelin, *Measurement Systems: Application and Design*
#
# Chapter 1 treated an instrument as a black box that produces a reading and a
# standard uncertainty. This chapter looks inside the instrument chain. The
# static and dynamic physics of a sensor determine which uncertainty terms
# appear in a budget, whether they act randomly or systematically across
# repetitions, and when signal averaging can — or cannot — improve upon finite
# digital resolution.
#
# ## Learning Objectives
#
# By the end of this chapter, you will be able to:
#
# * **Conceptual:** Map static instrument characteristics (resolution,
#   hysteresis, nonlinearity, range-dependent accuracy limits) and first-order
#   thermal/electrical relaxation dynamics onto Type A and Type B uncertainty
#   terms.
# * **Algorithmic:** Integrate a first-order sensor ODE exactly on a discrete
#   time grid, diagnose zero-order-hold discretization bias, and implement a
#   local linear-regression derivative filter to correct dynamic ramp lag.
# * **Verification:** Verify analytical dithering limits (comparing $\delta / \sqrt{12}$
#   against $\sigma / \sqrt{N}$ across noise regimes), voltmeter range scaling, and steady ramp lag
#   $(-\dot{T}\tau)$ against time-domain synthetic experiments.

# %%
if (_ip := sys.modules.get("IPython")) is not None and (_sh := _ip.get_ipython()) is not None:
    _sh.run_line_magic("matplotlib", "inline")
    ep.use_style()

rng = np.random.default_rng(102)

# %% [markdown]
# ## Physical Principles of Instrument Response
#
# A measuring instrument forms a physical signal chain: a **sensor** couples
# to the measurand (a thermocouple exchanging heat with a fluid, a strain
# gauge deforming with a beam), a **conditioning** stage amplifies and filters
# the analogue signal, and a **quantizer or display** rounds the output to
# discrete steps $\delta$.
#
# ### Notation and Units
#
# | Symbol | Meaning | Units |
# |---|---|---|
# | $x, r$ | True physical input $x$ and uncalibrated instrument reading $r$ | unit of $x$ |
# | $\delta$ | Digital display or quantizer step size (resolution) | unit of $x$ |
# | $\sigma$ | Standard deviation of additive pre-quantization input noise | unit of $x$ |
# | $a, b$ | Linear calibration offset $a$ and sensitivity (gain) $b$ in $r = a + b\,x$ | unit of $r$, (-) |
# | $T(t), T_m(t)$ | True bath temperature and sensor-indicated temperature | K |
# | $\tau$ | First-order sensor relaxation time constant | s |
# | $\dot{T}$ | Constant heating or cooling ramp rate $\mathrm{d}T / \mathrm{d}t$ | K s$^{-1}$ |
# | $\omega$ | Angular frequency of a sinusoidal input fluctuation | rad s$^{-1}$ |
# | $\Delta t, w$ | Sampling interval $\Delta t$ and odd sliding-window length $w$ | s, (-) |
#
# ### 2.1 Static characteristics
#
# For steady or slowly varying inputs $(\tau\,\lvert\mathrm{d}x/\mathrm{d}t\rvert \ll \delta)$,
# an instrument is characterised by six static properties (Fornasini, ch. 3.3):
#
# * **Range:** the interval of measurand values over which the instrument
#   operates within specification.
# * **Sensitivity:** the slope $\mathrm{d}r / \mathrm{d}x$ of the calibration
#   curve.
# * **Linearity:** the maximum departure of the calibration curve from a
#   straight line.
# * **Hysteresis:** the difference between readings obtained when approaching
#   the same input from below versus from above.
# * **Resolution:** the smallest input increment that produces a perceptible
#   output step; for a digital display, one increment $\delta$ of the least
#   significant digit (GUM, annex F.2.2).
# * **Repeatability:** the random scatter of successive readings for the same
#   steady input under identical operating conditions.
#
# Repeatability enters the uncertainty budget as a Type A contribution;
# resolution, nonlinearity, hysteresis and manufacturer tolerance limits enter
# as Type B contributions (Section 1.3).
#
# ### 2.2 Resolution, quantization and dithering
#
# A digital instrument rounds its analogue input to the nearest step $\delta$.
# If the analogue signal is noiseless $(\sigma = 0)$, every repetition produces
# the exact same rounded reading: the sample standard deviation is $s = 0$,
# averaging $N$ readings changes nothing, and the quantization error remains a
# fixed *systematic* offset bounded by $\pm \delta / 2$ with Type B standard
# uncertainty $\delta / \sqrt{12}$.
#
# When additive zero-mean Gaussian noise of width $\sigma$ precedes the
# quantizer, successive readings round up and down probabilistically across
# adjacent steps. Averaging $N$ readings then interpolates within a step — a
# mechanism known as **dithering** in analogue-to-digital conversion. Below we
# sweep a true input $x \in [0, 1]$ across one unit step $(\delta = 1)$ at four
# noise levels $\sigma \in \{0.0, 0.1, 0.3, 0.5\}$ and compute the error of the
# mean of $N = 1000$ readings.

# %%
x_true = np.linspace(0.0, 1.0, 201)
n_read = 1000
avg_error = {}
rms_by_sigma = {}
for sigma in (0.0, 0.1, 0.3, 0.5):
    readings = np.round(x_true[:, None] + rng.normal(0.0, sigma, (x_true.size, n_read)))
    avg_error[sigma] = readings.mean(axis=1) - x_true
    # Exclude duplicate endpoint x = 1.0 when computing the periodic unit-cell RMS
    rms = float(np.sqrt(np.mean(avg_error[sigma][:-1] ** 2)))
    rms_by_sigma[sigma] = rms
    print(
        f"noise sigma = {sigma:.1f} step: rms error of 1000-reading mean = {rms:.4f} step"
        f"   (unquantized sigma/sqrt(N) = {sigma / np.sqrt(n_read):.4f})"
    )

u_quant = float(1.0 / np.sqrt(12.0))
print(f" noiseless quantization limit 1/sqrt(12) = {u_quant:.4f} step")
assert abs(rms_by_sigma[0.0] - u_quant) < 2e-3
assert abs(rms_by_sigma[0.5] - 0.5 / np.sqrt(n_read)) < 4e-3

# %% [markdown]
# At $\sigma = 0$ the error profile is an exact sawtooth of root-mean-square
# amplitude $1 / \sqrt{12} \approx 0.2887$ steps regardless of $N$. At
# $\sigma = 0.1$ steps the sawtooth is smoothed only near the half-step
# threshold $x = 0.5$ and quantization bias still dominates. Once
# $\sigma \gtrsim 0.5\,\delta$, the quantization error averages out almost
# completely and the root-mean-square error approaches the continuum limit
# $\sigma / \sqrt{N}$. Practically: averaging beats the display resolution
# only when raw readings visibly fluctuate across two or more digits; when all
# readings are identical, always retain $u_{\text{res}} = \delta / \sqrt{12}$
# and never report $s / \sqrt{N} = 0$.
#
# ### 2.3 Calibration and accuracy specifications
#
# **Calibration** compares an instrument against traceable standards to fit a
# response relation, most commonly linear: $r = a + b\,x$ with offset $a$ and
# gain $b \approx 1$, inverted during use as $x = (r - a) / b$. Two properties
# distinguish calibration uncertainty from random reading noise:
#
# * The propagated uncertainty of $(r - a) / b$ varies across the operating
#   span: it is smallest near the centroid of the calibration standards and
#   grows toward the ends and under extrapolation (Chapter 11).
# * Because the same estimated $(a, b)$ are applied to every subsequent
#   measurement, residual calibration error is **shared across all readings**.
#   It does not diminish with $1 / \sqrt{N}$, though it partially or wholly
#   cancels in differences and ratios taken with the same calibrated
#   instrument (Chapter 16).
#
# **Manufacturer accuracy specifications.** Instrument datasheets quote worst-case
# tolerance bounds such as "$\pm(0.05\ \%\text{ of reading} + 2\text{ digits})$"
# or "$\pm 0.25\ \%\text{ of full scale}$". Treating the symmetric limit
# $\pm a(V)$ as a rectangular Type B bound gives $u(V) = a(V) / \sqrt{3}$.
# Notice how the two terms scale: a percentage of *reading* contributes a
# constant relative uncertainty, whereas a fixed digit count or percentage of
# *full scale* acts like an additive floor whose relative penalty diverges at
# the bottom of a range. Below we compare a four-and-a-half-digit voltmeter
# $(\pm(0.05\ \%\text{ of reading} + 2\text{ digits}))$ operated on its $2\ \text{V}$
# range $(\delta = 0.1\ \text{mV})$ versus its $20\ \text{V}$ range
# $(\delta = 1\ \text{mV})$.

# %%
def u_voltmeter(V: float | np.ndarray, digits_step: float) -> float | np.ndarray:
    """Rectangular Type B standard uncertainty for +/-(0.05% of reading + 2 digits)."""
    limit = 0.0005 * np.asarray(V, dtype=float) + 2.0 * digits_step
    return limit / np.sqrt(3.0)


print("  reading    range 2 V (step 0.1 mV)    range 20 V (step 1 mV)")
for V_val in (0.05, 0.20, 1.00, 1.90):
    u2 = float(u_voltmeter(V_val, 1e-4))
    u20 = float(u_voltmeter(V_val, 1e-3))
    print(f"  {V_val:5.2f} V        {u2 / V_val:7.3%}                    {u20 / V_val:7.3%}")

assert float(u_voltmeter(0.05, 1e-3)) / float(u_voltmeter(0.05, 1e-4)) > 8.5

# %% [markdown]
# At $0.05\ \text{V}$ the fixed two-digit term dominates and selecting the
# $2\ \text{V}$ range reduces the relative uncertainty nearly ninefold. Always
# select the most sensitive instrument range that accommodates the signal
# without overload.
#
# ### 2.4 First-order dynamic response
#
# When a temperature probe of heat capacity $C$ and convective conductance $hA$
# is immersed in a bath at temperature $T(t)$, energy conservation yields a
# **first-order linear relaxation law** with time constant $\tau = C / (hA)$
# (Fornasini, Appendix D.1):
#
# $$ \tau\,\frac{\mathrm{d}T_m}{\mathrm{d}t} + T_m(t) = T(t) . $$
#
# Three canonical forcing regimes govern dynamic measurement error:
#
# * **Step input** (where $T(t) = T_0 + \Delta T$ for $t \ge 0$, starting from $T_m(0) = T_0$ once immersed):
#   $T_m(t) = T_0 + \Delta T\,(1 - e^{-t/\tau})$. The dynamic error drops
#   below $1\ \%$ of $\Delta T$ only after $t \ge \tau \ln 100 \approx 4.61\,\tau$.
# * **Linear ramp** (where $T(t) = T_0 + \dot{T}\,t$ for $t \ge 0$, starting from $T_m(0) = T_0$ at onset):
#   $T_m(t) = T(t) - \dot{T}\tau\,(1 - e^{-t/\tau})$. Once $t \gg \tau$, the
#   probe trails the bath by a steady systematic lag
#   $T_m(t) - T(t) \to -\dot{T}\tau$. For $\tau = 8\ \text{s}$ and
#   $\dot{T} = 1\ \text{K min}^{-1}$, the lag is $-0.133\ \text{K}$.
# * **Sinusoidal fluctuation** $(T(t) = T_0 + A\sin(\omega t))$: in steady
#   periodic state,
#
# $$ T_m(t) = T_0 + \frac{A}{\sqrt{1 + (\omega\tau)^2}}\,\sin\bigl(\omega t - \arctan(\omega\tau)\bigr) , $$
#
#   attenuating rapid fluctuations by $1 / \sqrt{1 + (\omega\tau)^2}$ and
#   delaying phase by $\arctan(\omega\tau)$.

# %% [markdown]
# ## Inside the Algorithm
#
# ### Time-stepping a first-order sensor and inverting dynamic lag
#
# To simulate and invert the sensor ODE on a uniform grid $t_k = k\,\Delta t$,
# two numerical subtleties arise:
#
# 1. **Exact exponential update vs piecewise-constant input bias:** Integrating
#    $\tau\,\dot{T}_m + T_m = T(t)$ across $[t_{k-1}, t_k]$ with the integrating
#    factor $e^{t/\tau}$ gives
#
#    $$ T_m(t_k) = e^{-\Delta t/\tau}\,T_m(t_{k-1}) + \frac{1}{\tau}\int_{t_{k-1}}^{t_k} e^{-(t_k - s)/\tau}\,T(s)\,\mathrm{d}s . $$
#
#    If $T(s)$ is approximated as piecewise constant at its right-endpoint
#    value $T(t_k)$ over each step (a zero-order hold), the update simplifies to
#    $T_m(t_k) = T(t_k) + [T_m(t_{k-1}) - T(t_k)]\,e^{-\Delta t/\tau}$. On a
#    steady ramp $T(s) = T(t_k) - \dot{T}\,(t_k - s)$, however, evaluating the
#    integral exactly yields an asymptotic offset
#    $-\dot{T}\tau$, whereas the right-endpoint zero-order hold converges to
#
#    $$ T_m^{\text{ZOH}}(t_k) - T(t_k) \longrightarrow -\frac{\dot{T}\,\Delta t\,e^{-\Delta t/\tau}}{1 - e^{-\Delta t/\tau}} = -\dot{T}\tau + \tfrac{1}{2}\dot{T}\,\Delta t + \mathcal{O}(\Delta t^2) . $$
#
#    Using the exact piecewise-linear (first-order-hold) update eliminates this
#    $+\frac{1}{2}\dot{T}\,\Delta t$ discretization shift to machine precision.
#
# 2. **Savitzky–Golay linear-slope filter for lag inversion:** Rearranging the
#    ODE gives the exact inverse $T(t) = T_m(t) + \tau\,\mathrm{d}T_m/\mathrm{d}t$.
#    Differentiating noisy readings $T_{\text{read}} = T_m + \varepsilon$ by a
#    two-point difference amplifies noise variance by $2\tau^2 / \Delta t^2$.
#    Instead, fitting an unweighted straight line over an odd centred window of
#    $w = 2M + 1$ samples $(j = -M, \dots, +M)$ estimates the local slope via
#    a linear convolution kernel
#
#    $$ \widehat{\dot{T}}_m(t_k) = \sum_{j=-M}^{M} h_j\,T_{\text{read}}(t_{k+j}), \qquad h_j = \frac{j}{\Delta t \sum_{m=-M}^{M} m^2} , $$
#
#    whose propagated noise standard deviation scales as
#
#    $$ \sigma_{\text{corr}} = \sigma_{\text{noise}}\,\sqrt{\frac{1}{1} + \frac{\tau^2}{\Delta t^2 \sum_{m=-M}^{M} m^2}} = \sigma_{\text{noise}}\,\sqrt{1 + \frac{12\,\tau^2}{\Delta t^2\,w(w^2 - 1)}} . $$
#
# > **Numerical Watch-Outs:**
# > * **Zero-order-hold ramp shift $(+\frac{1}{2}\dot{T}\Delta t)$:** Even an
# >   unconditionally stable exponential integrator incurs a first-order
# >   $\mathcal{O}(\Delta t)$ bias if the forcing $T(t)$ is held constant at
# >   $T(t_k)$ across $[t_{k-1}, t_k]$. Compare the right-endpoint step update
# >   against the exact piecewise-linear ramp integral whenever verifying steady
# >   lag to high precision.
# > * **Differentiation noise vs corner smearing:** Shrinking the window $w$
# >   inflates random scatter as $\tau / (w^{3/2}\Delta t)$, whereas widening
# >   $w$ smears sudden slope changes (such as ramp onset) over $\pm M\Delta t$
# >   and omits $M$ boundary samples at each end of the record.
# > * **Causality in real-time control:** A centred convolution kernel uses
# >   future samples $t_{k+1}, \dots, t_{k+M}$ and is strictly for offline
# >   post-processing; real-time displays require causal one-sided filters that
# >   re-introduce a smaller group delay.

# %%
tau = 8.0          # s
dt = 0.1           # s
t = np.arange(0.0, 600.0, dt)
rate = 1.0 / 60.0  # K/s (1 K/min), starting at t = 60 s
T_true = 20.0 + rate * np.clip(t - 60.0, 0.0, None)

# Exact piecewise-linear (first-order hold) update vs piecewise-constant (right-endpoint ZOH) update
T_m = np.empty_like(t)
T_m_zoh = np.empty_like(t)
T_m[0] = T_m_zoh[0] = 20.0
decay = np.exp(-dt / tau)
for i in range(1, t.size):
    slope_i = (T_true[i] - T_true[i - 1]) / dt
    T_m[i] = (
        T_true[i]
        - slope_i * tau
        + (T_m[i - 1] - (T_true[i - 1] - slope_i * tau)) * decay
    )
    T_m_zoh[i] = T_true[i] + (T_m_zoh[i - 1] - T_true[i]) * decay

sel = (t > 200.0) & (t < 550.0)
zoh_shift = float((T_m_zoh[sel] - T_m[sel]).mean())
assert abs((T_m[sel] - T_true[sel]).mean() - (-rate * tau)) < 1e-10
assert abs(zoh_shift - 0.5 * rate * dt) < 2e-6

noise = 0.01  # K, reading noise
T_read = T_m + rng.normal(0.0, noise, t.size)


def corrected(T_series: np.ndarray, w: int) -> np.ndarray:
    """Invert first-order lag using a centred w-point linear-regression derivative."""
    k = np.arange(w, dtype=float) - 0.5 * (w - 1)
    kernel = k / (np.sum(k**2) * dt)
    return T_series + tau * np.convolve(T_series, kernel[::-1], mode="same")


start = (t > 55.0) & (t < 100.0)
err_raw = T_read - T_true
print(
    f"steady ramp, raw reading:       mean error {err_raw[sel].mean():+.4f} K "
    f"(exact -rate*tau = {-rate * tau:+.4f} K), scatter {err_raw[sel].std(ddof=1):.4f} K"
)
print(
    f"piecewise-constant ZOH shift:   {zoh_shift:+.6f} K "
    f"(analytical +0.5*rate*dt = {0.5 * rate * dt:+.6f} K)"
)

T_corr = {}
for w in (11, 101):
    T_corr[w] = corrected(T_read, w)
    e = T_corr[w] - T_true
    sigma_pred = noise * np.sqrt(1.0 + 12.0 * tau**2 / (dt**2 * w * (w**2 - 1.0)))
    print(
        f"corrected, window {round(w * dt):2d} s:       mean error {e[sel].mean():+.4f} K, "
        f"scatter {e[sel].std(ddof=1):.4f} K (theory {sigma_pred:.4f} K), "
        f"peak corner error {np.max(np.abs(e[start])):.3f} K"
    )
    assert abs(e[sel].mean()) < 3e-3
    assert abs(e[sel].std(ddof=1) - sigma_pred) / sigma_pred < 0.06

# %% [markdown]
# Both deconvolution windows eliminate the $-0.1333\ \text{K}$ systematic ramp
# lag on the steady ramp, and their measured noise standard deviations match
# the closed-form amplification formula
# $\sigma_{\text{noise}}\sqrt{1 + 12\tau^2 / [\Delta t^2 w(w^2 - 1)]}$ within
# statistical sampling fluctuations: the $1\ \text{s}$ window $(w = 11)$
# amplifies reading noise more than sevenfold to $0.075\ \text{K}$, whereas the
# $10\ \text{s}$ window $(w = 101)$ keeps random scatter near $0.010\ \text{K}$
# at the modest cost of a transient corner error of $\approx 0.03\ \text{K}$
# immediately after ramp onset at $t = 60\ \text{s}$.

# %%
fig, axes = ep.figure(2, 2, height=6.8)

# (a) Quantization sawtooth and dithering across one resolution step
ax = axes[0, 0]
pal4 = ep.palette(4)
for (sigma, col) in zip((0.0, 0.1, 0.3, 0.5), pal4):
    ax.plot(x_true, avg_error[sigma], color=col, lw=1.3, label=f"noise {sigma:.1f} step")
ax.axhline(0.0, color="#666666", lw=0.7, ls=":")
ax.set_xlabel("true value (steps of resolution)")
ax.set_ylabel("mean error (steps of resolution)")
ax.set_xlim(0.0, 1.0)
ax.set_ylim(-0.82, 0.72)
ax.legend(loc="lower left", ncol=2, columnspacing=0.9)
ep.panel_label(ax, "(a)")

# (b) Voltmeter relative uncertainty across two ranges
ax = axes[0, 1]
VV = np.linspace(0.02, 2.0, 300)
ax.semilogy(VV, 100.0 * u_voltmeter(VV, 1e-4) / VV, color=ep.COLORS["cobalt"], label="2 V range (0.1 mV step)")
ax.semilogy(VV, 100.0 * u_voltmeter(VV, 1e-3) / VV, color=ep.COLORS["crimson"], label="20 V range (1 mV step)")
ax.set_xlabel("reading (V)")
ax.set_ylabel("relative standard uncertainty (%)")
ax.set_xlim(0.0, 2.0)
ax.set_ylim(0.025, 3.5)
ax.legend(loc="upper right")
ep.panel_label(ax, "(b)", x=0.04, y=0.14)

# (c) Dimensionless step and ramp response of a first-order sensor
ax = axes[1, 0]
ts = np.linspace(0.0, 6.0, 300)
ax.plot(ts, 1.0 - np.exp(-ts), color=ep.COLORS["cobalt"], label="step response")
ax.plot(ts, ts, color="#222222", ls=":", lw=1.1, label="true ramp")
ax.plot(ts, ts - 1.0 + np.exp(-ts), color=ep.COLORS["crimson"], label="ramp response")
x_lag = 4.0
y_ramp_lag = x_lag - 1.0 + np.exp(-x_lag)
ax.annotate(
    "",
    xy=(x_lag, y_ramp_lag),
    xytext=(x_lag, x_lag),
    arrowprops={"arrowstyle": "<->", "lw": 0.9, "color": "#222222"},
)
ax.annotate(
    r"steady lag $\dot{T}\tau$",
    xy=(x_lag, 0.5 * (x_lag + y_ramp_lag)),
    xytext=(4.45, 1.85),
    ha="center",
    va="center",
    fontsize=9,
    arrowprops={"arrowstyle": "->", "lw": 0.8, "color": "#444444"},
)
ax.set_xlabel(r"dimensionless time $t/\tau$ (-)")
ax.set_ylabel(r"response ($\Delta T$ or $\dot{T}\tau$ units)")
ax.set_xlim(0.0, 6.0)
ax.set_ylim(0.0, 6.2)
ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.88))
ep.panel_label(ax, "(c)")

# (d) Lag-corrected vs raw thermometer readings during a heating ramp
ax = axes[1, 1]
ax.plot(
    t[60:-60],
    (T_corr[11] - T_true)[60:-60],
    color=ep.COLORS["sky"],
    lw=0.6,
    label="corrected, 1 s window",
)
ax.plot(t, T_read - T_true, color=ep.COLORS["crimson"], lw=0.7, label="raw reading")
ax.plot(
    t[60:-60],
    (T_corr[101] - T_true)[60:-60],
    color=ep.COLORS["cobalt"],
    lw=1.0,
    label="corrected, 10 s window",
)
ax.axhline(-rate * tau, color="#222222", ls=":", lw=1.0)
ax.axvline(60.0, color="#777777", lw=0.7, ls="--")
ax.set_xlabel("time (s)")
ax.set_ylabel("reading minus true temperature (K)")
ax.set_xlim(0.0, 300.0)
ax.set_ylim(-0.42, 0.52)
ax.legend(loc="upper right")
ep.panel_label(ax, "(d)")
plt.show()

# %% [markdown]
# ### How to Read Figure 2.1
#
# * **Panel `(a)` (synthetic Monte Carlo dithering sweep):** Empirical mean
#   error $\bar{r} - x$ over $N = 1000$ quantized readings as the true input
#   traverses one digital step. At $\sigma = 0$ (indigo sawtooth) averaging
#   yields zero improvement over a single reading; as pre-quantization noise
#   increases to $\sigma = 0.5$ steps (carmine curve), quantization bias
#   vanishes.
# * **Panel `(b)` (analytical Type B datasheet model):** Relative standard
#   uncertainty $u(V)/V$ of a $\pm(0.05\ \% + 2\text{ digits})$ voltmeter on
#   its $2\ \text{V}$ (cobalt) and $20\ \text{V}$ (crimson) ranges, showing why
#   fixed-digit uncertainty penalises low-fraction-of-range measurements.
# * **Panel `(c)` (exact analytical ODE solutions):** Dimensionless step
#   response $1 - e^{-t/\tau}$ (cobalt) approaching unity and dimensionless
#   ramp response $t/\tau - 1 + e^{-t/\tau}$ (crimson) trailing the true ramp
#   $t/\tau$ (dotted black) by the asymptotic vertical offset $\dot{T}\tau$.
# * **Panel `(d)` (time-domain synthetic deconvolution test):** Temperature
#   error $T_{\text{est}}(t) - T(t)$ across a ramp starting at $t = 60\ \text{s}$
#   (vertical dashed line). The raw probe (crimson) settles onto the
#   $-\dot{T}\tau = -0.133\ \text{K}$ bias floor (dotted line); the $1\ \text{s}$
#   regression correction (sky blue) is unbiased but amplifies differentiation
#   noise, whereas the $10\ \text{s}$ regression correction (cobalt) suppresses
#   both steady lag and high-frequency noise.
#
# ## Summary and Self-Check Questions
#
# * **Static budget mapping:** Resolution, hysteresis, nonlinearity and
#   accuracy limits enter as Type B uncertainties; repeatability enters as Type
#   A.
# * **Dithering threshold:** Averaging improves upon digital resolution
#   $\delta$ only when pre-quantization noise satisfies
#   $\sigma \gtrsim 0.5\,\delta$; when readings do not flicker, quote
#   $u_{\text{res}} = \delta / \sqrt{12}$.
# * **Calibration correlation and range selection:** Calibration residuals are
#   shared systematic offsets across all subsequent readings; always select the
#   most sensitive non-overloading instrument range.
# * **First-order sensor dynamics:** A sensor with relaxation time $\tau$
#   requires $4.6\,\tau$ to settle within $1\ \%$ of a step, trails a linear
#   ramp by $-\dot{T}\tau$, and attenuates sinusoidal fluctuations at angular
#   frequency $\omega$ by $1 / \sqrt{1 + (\omega\tau)^2}$.
#
# > **Self-Check Question 1:** Twenty repeated measurements of a steady DC
# > voltage on a three-and-a-half-digit multimeter all read $5.12\ \text{V}$. A
# > lab report quotes $s = 0$ and claims $u = 0.00\ \text{V}$. What are two
# > distinct metrological omissions in that claim?
# >
# > *Answer:* First, identical digital readings mean only that random noise is
# > smaller than the quantization step $\delta = 0.01\ \text{V}$, so the Type B
# > resolution uncertainty $\delta / \sqrt{12} \approx 0.0029\ \text{V}$ must be
# > retained. Second, the multimeter's gain and offset accuracy specification
# > (calibration tolerance divided by $\sqrt{3}$ under a rectangular model) contributes a larger Type B
# > systematic uncertainty that is identical across all twenty readings.
#
# > **Self-Check Question 2:** You halve the heating rate $\dot{T}$ of a
# > differential scanning calorimeter while using the same temperature sensor
# > (with fixed $\tau$ throughout). How does the systematic temperature lag change, and does
# > taking readings twice as frequently $(\Delta t \to \Delta t / 2)$ reduce
# > the physical lag?
# >
# > *Answer:* Halving $\dot{T}$ halves the steady physical lag $-\dot{T}\tau$.
# > Sampling twice as fast does not alter the sensor's thermal time constant
# > $\tau$ and therefore leaves the raw physical lag $-\dot{T}\tau$ unchanged
# > (though denser sampling reduces noise in a smoothed derivative correction).
#
# > **Self-Check Question 3:** Why did the piecewise-constant zero-order-hold
# > update $T_m(t_k) = T(t_k) + [T_m(t_{k-1}) - T(t_k)]e^{-\Delta t/\tau}$
# > yield a steady error of $-\dot{T}\tau + \tfrac{1}{2}\dot{T}\Delta t$ instead
# > of $-\dot{T}\tau$?
# >
# > *Answer:* Holding $T(s)$ constant at its end-of-step value $T(t_k)$ over
# > $[t_{k-1}, t_k]$ overestimates the average bath temperature during each
# > step by $+\frac{1}{2}\dot{T}\Delta t$, shifting the simulated sensor
# > trajectory upward by that exact midpoint error.
#
# ## References
#
# * J. P. Bentley, *Principles of Measurement Systems*, 4th ed. (Pearson,
#   2005).
# * E. O. Doebelin, *Measurement Systems: Application and Design*, 5th ed.
#   (McGraw-Hill, 2004).
#
# ## Exercises
#
# [Worked Solutions →](../../solutions/02_solutions.ipynb)
#
# 1. A digital balance reads to $0.1\ \text{g}$. Ten weighings of a coin all
#    give $7.3\ \text{g}$. State the mass with its standard uncertainty, and
#    explain quantitatively why $s / \sqrt{10}$ does not apply.
# 2. Solve $\tau\,\mathrm{d}T_m / \mathrm{d}t + T_m = T_0 + \dot{T}\,t$ with
#    initial condition $T_m(0) = T_0$, show analytically that
#    $T_m(t) - T(t) \to -\dot{T}\tau$ as $t / \tau \to \infty$, and verify the
#    decay rate against numerical integration.
# 3. A thermocouple with time constant $\tau = 0.5\ \text{s}$ measures a gas
#    stream whose temperature oscillates sinusoidally at $f = 2\ \text{Hz}$
#    with true amplitude $A = 5.0\ \text{K}$. Compute the indicated oscillation
#    amplitude and phase lag in seconds, and verify by simulating the ODE.
# 4. A pressure transducer is specified as $\pm 0.25\ \%$ of full scale on a
#    $0$ to $10\ \text{bar}$ range. Compute and compare the relative standard
#    uncertainties (assuming a rectangular Type B distribution) at readings of
#    $1.0\ \text{bar}$ and $9.0\ \text{bar}$.
# 5. In the lag-correction simulation of Section 2.4, sweep the odd smoothing
#    window length $w$ from $3$ to $251$ samples. Plot both the steady-ramp
#    random scatter and the peak transient error within $40\ \text{s}$ of ramp
#    onset against window duration $w\,\Delta t$, and identify the window that
#    minimises the larger (minimax) of the two errors.

# %% [markdown]
# ***
#
# **Previous:** [1. Measurements, errors and how to report a result](01_measurement_and_uncertainty.ipynb) &nbsp;·&nbsp; **Next:** [3. Propagation of uncertainty](03_propagation_of_uncertainty.ipynb)
