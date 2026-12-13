"""Statistics of repeated and correlated data.

Standard error of the mean, inverse-variance weighted mean, autocorrelation
analysis, Flyvbjerg-Petersen block averaging, bootstrap and jackknife.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "autocorrelation",
    "block_means",
    "block_sem",
    "blocking_curve",
    "bootstrap",
    "integrated_autocorrelation_time",
    "jackknife",
    "mean_sem",
    "sem_correlated",
    "weighted_mean",
]


def _as_1d_series(x, min_len: int = 2, name: str = "x") -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 1 or arr.size < min_len:
        raise ValueError(f"{name} must be a 1-D sequence of length at least {min_len}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite numbers")
    return arr


def mean_sem(x) -> tuple[float, float, float]:
    """Mean, sample standard deviation and standard error of the mean.

    The standard error ``s / sqrt(N)`` is valid for independent readings.
    """
    arr = _as_1d_series(x, min_len=2, name="x")
    s = float(arr.std(ddof=1))
    return float(arr.mean()), s, float(s / np.sqrt(arr.size))


def weighted_mean(x, u) -> tuple[float, float, float]:
    """Inverse-variance weighted mean of independent results.

    Returns
    -------
    mean : float
    u_mean : float
        ``1 / sqrt(sum(1 / u_i**2))``.
    chi2_red : float
        Reduced chi-square of the results about their weighted mean. A value
        far above one indicates scatter exceeding the quoted uncertainties.
    """
    x_arr = _as_1d_series(x, min_len=1, name="x")
    u_arr = np.asarray(u, dtype=float)
    if u_arr.shape != x_arr.shape:
        raise ValueError(f"u must be a 1-D sequence with shape {x_arr.shape}, got {u_arr.shape}")
    if not np.all(np.isfinite(u_arr)) or np.any(u_arr <= 0.0):
        raise ValueError("uncertainties u must be finite and strictly positive")
    w = 1.0 / (u_arr**2)
    w_sum = float(np.sum(w))
    mean = float(np.sum(w * x_arr) / w_sum)
    u_mean = float(1.0 / np.sqrt(w_sum))
    chi2_red = float(np.sum(w * (x_arr - mean) ** 2) / (x_arr.size - 1)) if x_arr.size > 1 else float("nan")
    return mean, u_mean, chi2_red


def autocorrelation(x, max_lag: int | None = None) -> np.ndarray:
    """Normalised autocorrelation function ``rho(t)`` of a 1-D time series.

    Uses the FFT and the standard positive semi-definite estimator dividing
    every lag by ``N``. ``rho[0] == 1``.
    """
    arr = _as_1d_series(x, min_len=2, name="x")
    n = arr.size
    if max_lag is not None:
        if not isinstance(max_lag, (int, np.integer)) or isinstance(max_lag, bool) or max_lag < 0:
            raise ValueError("max_lag must be a non-negative integer")
        max_lag = min(int(max_lag), n - 1)
    dx = arr - arr.mean()
    var0 = float(np.dot(dx, dx) / n)
    if not (var0 > 0.0):
        raise ValueError("autocorrelation is undefined for a constant series (zero variance)")
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    fx = np.fft.rfft(dx, nfft)
    acov = np.fft.irfft(fx * np.conj(fx), nfft)[:n] / n
    rho = acov / acov[0]
    rho[0] = 1.0
    if max_lag is not None:
        rho = rho[: max_lag + 1]
    return rho


def integrated_autocorrelation_time(x, c: float = 5.0) -> tuple[float, int]:
    """Integrated autocorrelation time ``tau = 1/2 + sum_{t>=1} rho(t)``.

    The sum is truncated at the smallest window ``M`` satisfying
    ``M >= c * tau(M)`` (Sokal's automatic windowing rule), keeping noisy
    long-lag estimates out of ``tau``.

    With this convention ``Var(mean) = 2 * tau * s**2 / N`` and independent
    white noise has ``tau = 1/2``.

    Returns
    -------
    tau : float
        In units of the sampling interval.
    window : int
    """
    if not np.isfinite(c) or c <= 0.0:
        raise ValueError("window factor c must be positive and finite")
    rho = autocorrelation(x)
    tau = 0.5 + np.cumsum(rho[1:])
    M = np.arange(1, tau.size + 1)
    ok = M >= c * tau
    i = int(np.argmax(ok)) if ok.any() else tau.size - 1
    return float(max(float(tau[i]), 0.5)), int(M[i])


def sem_correlated(x, c: float = 5.0) -> float:
    """Standard error of the mean of a correlated series from ``tau``."""
    arr = _as_1d_series(x, min_len=2, name="x")
    tau, _ = integrated_autocorrelation_time(arr, c=c)
    return float(arr.std(ddof=1) * np.sqrt(2.0 * tau / arr.size))


def block_means(x, block_size: int) -> np.ndarray:
    """Means of consecutive non-overlapping blocks (the remainder is dropped)."""
    if not isinstance(block_size, (int, np.integer)) or isinstance(block_size, bool) or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    arr = _as_1d_series(x, min_len=1, name="x")
    b = int(block_size)
    nb = arr.size // b
    if nb < 1:
        raise ValueError("block_size is longer than the series")
    return arr[: nb * b].reshape(nb, b).mean(axis=1)


def block_sem(x, n_blocks: int = 20) -> float:
    """Standard error of the mean from ``n_blocks`` equal non-overlapping blocks.

    Reliable only when each block is much longer than the correlation time.
    """
    if not isinstance(n_blocks, (int, np.integer)) or isinstance(n_blocks, bool) or n_blocks < 2:
        raise ValueError("n_blocks must be an integer >= 2")
    arr = _as_1d_series(x, min_len=int(n_blocks), name="x")
    nb = int(n_blocks)
    b = arr.size // nb
    m = arr[: nb * b].reshape(nb, b).mean(axis=1)
    return float(m.std(ddof=1) / np.sqrt(nb))


def blocking_curve(x, min_blocks: int = 16) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Blocking analysis after Flyvbjerg and Petersen (1989).

    The series is divided into blocks of size 1, 2, 4, ... and the standard
    error of the mean is estimated at every block size until fewer than
    ``min_blocks`` blocks remain.

    Returns
    -------
    block_size : ndarray of int
    sem : ndarray of float
    sem_err : ndarray of float
        Statistical uncertainty of ``sem``, ``sem / sqrt(2 (n_b - 1))``.
    """
    if not isinstance(min_blocks, (int, np.integer)) or isinstance(min_blocks, bool) or min_blocks < 2:
        raise ValueError("min_blocks must be an integer >= 2")
    arr = _as_1d_series(x, min_len=int(min_blocks), name="x")
    sizes, sems, errs = [], [], []
    b = 1
    while arr.size // b >= min_blocks:
        m = block_means(arr, b)
        sem = float(m.std(ddof=1) / np.sqrt(m.size))
        sizes.append(b)
        sems.append(sem)
        errs.append(float(sem / np.sqrt(2.0 * (m.size - 1))))
        b *= 2
    return np.asarray(sizes, dtype=int), np.asarray(sems, dtype=float), np.asarray(errs, dtype=float)


def bootstrap(data, stat, n_boot: int = 2000, rng=None):
    """Nonparametric bootstrap standard error of ``stat(data)`` over independent rows."""
    if not isinstance(n_boot, (int, np.integer)) or isinstance(n_boot, bool) or n_boot < 2:
        raise ValueError("n_boot must be an integer >= 2")
    arr = np.asarray(data)
    if arr.ndim < 1 or arr.shape[0] < 2:
        raise ValueError("data must have at least two rows along axis 0")
    rng = np.random.default_rng(rng)
    n = arr.shape[0]
    est = stat(arr)
    reps = np.array([stat(arr[rng.integers(0, n, n)]) for _ in range(int(n_boot))])
    return est, reps.std(axis=0, ddof=1), reps


def jackknife(data, stat):
    """Leave-one-out jackknife standard error of ``stat(data)`` over independent rows."""
    arr = np.asarray(data)
    if arr.ndim < 1 or arr.shape[0] < 2:
        raise ValueError("data must have at least two rows along axis 0")
    n = arr.shape[0]
    est = stat(arr)
    idx = np.arange(n)
    theta = np.array([stat(arr[idx != i]) for i in range(n)])
    se = np.sqrt((n - 1) / n * np.sum((theta - theta.mean(axis=0)) ** 2, axis=0))
    return est, se
