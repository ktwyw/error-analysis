"""Counting intervals, robust estimators, nonlinear fitting and numerical verification tools."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats

__all__ = [
    "NonlinearFit",
    "huber_location",
    "mad",
    "nonlinear_fit",
    "observed_order",
    "poisson_interval",
    "richardson",
]


# ------------------------------------------------------------------ counting
def poisson_interval(n, cl: float = 0.6827):
    """Exact (Garwood 1936) central confidence interval for a Poisson mean.

    Given observed integer count(s) ``n >= 0``, returns ``(lower, upper)``
    covering the true mean with probability at least ``cl``.
    """
    if not np.isfinite(cl) or not (0.0 < cl < 1.0):
        raise ValueError("confidence level cl must lie strictly between 0 and 1")
    is_scalar = np.ndim(n) == 0
    n_arr = np.asarray(n, dtype=float)
    if not np.all(np.isfinite(n_arr)) or np.any(n_arr < 0.0) or np.any(n_arr != np.floor(n_arr)):
        raise ValueError("Poisson count n must be a non-negative integer (or array of non-negative integers)")

    a = 1.0 - float(cl)
    lower = np.zeros_like(n_arr, dtype=float)
    pos = n_arr > 0.0
    if np.any(pos):
        lower[pos] = 0.5 * stats.chi2.ppf(a / 2.0, 2.0 * n_arr[pos])
    upper = np.asarray(0.5 * stats.chi2.ppf(1.0 - a / 2.0, 2.0 * (n_arr + 1.0)), dtype=float)
    if is_scalar:
        return float(lower), float(upper)
    return lower, upper


# ------------------------------------------------------------------ robust statistics
def mad(x, scale: str | float | None = "normal") -> float:
    """Median absolute deviation, scaled by 1.4826 to estimate sigma for normal data."""
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("x must be a non-empty 1-D sequence of finite numbers")
    m = float(np.median(np.abs(arr - np.median(arr))))
    if scale == "normal":
        factor = 1.482602218505602
    elif scale in (None, "raw"):
        factor = 1.0
    elif (
        isinstance(scale, (int, float, np.number))
        and not isinstance(scale, bool)
        and np.isfinite(scale)
        and scale > 0
    ):
        factor = float(scale)
    else:
        raise ValueError("scale must be 'normal', 'raw', None, or a positive finite number")
    return float(m * factor)


def huber_location(x, c: float = 1.345, tol: float = 1e-10, max_iter: int = 200) -> float:
    """Huber M-estimate of location with MAD scale by iteratively reweighted least squares."""
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("x must be a non-empty 1-D sequence of finite numbers")
    if not np.isfinite(c) or c <= 0.0:
        raise ValueError("tuning constant c must be positive and finite")
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("tol must be positive and finite")
    if not isinstance(max_iter, (int, np.integer)) or isinstance(max_iter, bool) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer")

    s = mad(arr, scale="normal")
    if s == 0.0:
        return float(np.median(arr))
    mu = float(np.median(arr))
    for _ in range(int(max_iter)):
        r = (arr - mu) / s
        w = np.minimum(1.0, float(c) / np.maximum(np.abs(r), 1e-300))
        mu_new = float(np.sum(w * arr) / np.sum(w))
        if abs(mu_new - mu) < tol * s:
            mu = mu_new
            break
        mu = mu_new
    return float(mu)


# ------------------------------------------------------------------ nonlinear least squares
@dataclass
class NonlinearFit:
    """Result of :func:`nonlinear_fit`."""

    params: np.ndarray
    cov: np.ndarray
    chi2: float
    dof: int
    residuals: np.ndarray  # (y - model) / sigma
    success: bool
    nfev: int

    @property
    def errors(self) -> np.ndarray:
        return np.sqrt(np.maximum(np.diag(self.cov), 0.0))

    @property
    def chi2_red(self) -> float:
        return self.chi2 / self.dof if self.dof > 0 else float("nan")

    @property
    def p_value(self) -> float:
        return float(stats.chi2.sf(self.chi2, self.dof)) if self.dof > 0 else float("nan")

    @property
    def correlation(self) -> np.ndarray:
        e = self.errors
        denom = np.outer(e, e)
        with np.errstate(divide="ignore", invalid="ignore"):
            corr = np.where(denom > 0.0, self.cov / denom, np.nan)
        for i in range(e.size):
            if e[i] > 0.0:
                corr[i, i] = 1.0
        return corr


def nonlinear_fit(model, x, y, sigma, p0, scale_cov: bool = False, **kwargs) -> NonlinearFit:
    """Weighted nonlinear least squares with SVD-stabilised covariance at the minimum.

    Uses Levenberg-Marquardt (``method="lm"``) by default, switching
    automatically to Trust Region Reflective (``method="trf"``) when ``bounds``
    are supplied.
    """
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    p0_arr = np.asarray(p0, dtype=float)
    if x_arr.ndim != 1 or y_arr.ndim != 1 or x_arr.shape != y_arr.shape:
        raise ValueError("x and y must be 1-D sequences of the same length")
    if p0_arr.ndim != 1 or p0_arr.size < 1:
        raise ValueError("p0 must be a non-empty 1-D sequence of starting values")
    if not (np.all(np.isfinite(x_arr)) and np.all(np.isfinite(y_arr)) and np.all(np.isfinite(p0_arr))):
        raise ValueError("x, y, and p0 must contain only finite numbers")
    if y_arr.size < p0_arr.size:
        raise ValueError(f"require at least as many data points ({y_arr.size}) as parameters ({p0_arr.size})")
    if scale_cov and y_arr.size <= p0_arr.size:
        raise ValueError("scale_cov=True requires N > len(p0) so dof > 0")

    sig_arr = np.broadcast_to(np.asarray(sigma, dtype=float), y_arr.shape)
    if not np.all(np.isfinite(sig_arr)) or np.any(sig_arr <= 0.0):
        raise ValueError("sigma must contain finite strictly positive uncertainties")

    def res(p):
        return (y_arr - model(x_arr, *p)) / sig_arr

    default_method = "trf" if "bounds" in kwargs else "lm"
    kw = {"method": default_method, "x_scale": "jac"}
    kw.update(kwargs)
    sol = optimize.least_squares(res, p0_arr, **kw)
    J = sol.jac  # d(res)/dp = -(1/sigma) d(model)/dp
    _, s, Vt = np.linalg.svd(J, full_matrices=False)
    tol = max(J.shape) * np.finfo(float).eps * (float(s[0]) if s.size else 0.0)
    if s.size < sol.x.size or np.any(s <= tol):
        raise np.linalg.LinAlgError("Jacobian at the nonlinear least-squares solution is rank-deficient")

    cov = (Vt.T / (s**2)) @ Vt
    cov = 0.5 * (cov + cov.T)
    r = res(sol.x)
    chi2 = float(r @ r)
    dof = int(y_arr.size - sol.x.size)
    if scale_cov:
        cov = cov * (chi2 / dof)
    return NonlinearFit(
        params=sol.x,
        cov=cov,
        chi2=chi2,
        dof=dof,
        residuals=r,
        success=bool(sol.success),
        nfev=int(sol.nfev),
    )


# ------------------------------------------------------------------ numerics
def observed_order(f1: float, f2: float, f3: float, ratio: float = 2.0) -> float:
    """Observed order of convergence from monotone three-grid refinement (Roache 1998).

    ``f1, f2, f3`` are computed with step sizes ``h, ratio*h, ratio**2 * h``
    (fine, medium, coarse) with ``ratio > 1``. Raises ``ValueError`` if grid
    differences vanish or reverse sign (oscillatory / non-asymptotic regime).
    """
    vals = np.asarray([f1, f2, f3], dtype=float)
    if vals.shape != (3,) or not np.all(np.isfinite(vals)):
        raise ValueError("f1, f2, and f3 must be finite scalars")
    if not np.isfinite(ratio) or ratio <= 1.0:
        raise ValueError("refinement ratio must be finite and strictly greater than 1")
    d21 = float(vals[1] - vals[0])
    d32 = float(vals[2] - vals[1])
    if d21 == 0.0 or d32 == 0.0:
        raise ValueError("consecutive grid differences are zero; observed order is undefined")
    if d32 * d21 <= 0.0:
        raise ValueError("non-monotone grid differences (sign reversal); asymptotic order is undefined")
    return float(np.log(d32 / d21) / np.log(float(ratio)))


def richardson(f_fine, f_coarse, p: float, ratio: float = 2.0):
    """Richardson extrapolation and error estimate for ``f_fine`` at order ``p``."""
    if not np.isfinite(p) or p <= 0.0:
        raise ValueError("convergence order p must be positive and finite")
    if not np.isfinite(ratio) or ratio <= 1.0:
        raise ValueError("refinement ratio must be finite and strictly greater than 1")
    is_scalar = np.ndim(f_fine) == 0 and np.ndim(f_coarse) == 0
    ff = np.asarray(f_fine, dtype=float)
    fc = np.asarray(f_coarse, dtype=float)
    if ff.shape != fc.shape or not (np.all(np.isfinite(ff)) and np.all(np.isfinite(fc))):
        raise ValueError("f_fine and f_coarse must have matching shapes and finite values")
    delta = (ff - fc) / (float(ratio) ** float(p) - 1.0)
    extrap = ff + delta
    err = np.abs(delta)
    if is_scalar:
        return float(extrap), float(err)
    return extrap, err
