"""Propagation of uncertainty: first-order (linear) formula and Monte Carlo.

Conventions
-----------
A model is an ordinary Python function ``f(x1, x2, ...)`` of its input
quantities. Inputs are given as a 1-D sequence of best estimates ``x`` together
with either standard uncertainties ``u`` (independent inputs) or a symmetric
positive semi-definite covariance matrix ``cov``.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "budget",
    "format_budget",
    "jacobian",
    "monte_carlo",
    "propagate",
    "summarize",
]


def _as_1d_finite(values, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D sequence, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite numbers")
    return arr


def _covariance(u, cov, n: int) -> np.ndarray:
    """Return a validated symmetric positive semi-definite n-by-n covariance matrix."""
    if u is not None and cov is not None:
        raise ValueError("give either u or cov, not both")
    if cov is not None:
        C = np.asarray(cov, dtype=float)
        if C.shape != (n, n):
            raise ValueError(f"cov must have shape ({n}, {n}), got {C.shape}")
        if not np.all(np.isfinite(C)):
            raise ValueError("cov must contain only finite numbers")
        scale = max(1.0, float(np.max(np.abs(C))))
        if not np.allclose(C, C.T, rtol=1e-10, atol=1e-12 * scale):
            raise ValueError("cov must be symmetric")
        C = 0.5 * (C + C.T)
        min_eig = float(np.linalg.eigvalsh(C).min())
        if min_eig < -1e-12 * scale:
            raise ValueError("cov must be positive semi-definite")
        return C
    if u is None:
        raise ValueError("give either the standard uncertainties u or cov")
    u_arr = np.asarray(u, dtype=float)
    if u_arr.shape != (n,):
        raise ValueError(f"u must have shape ({n},), got {u_arr.shape}")
    if not np.all(np.isfinite(u_arr)) or np.any(u_arr < 0.0):
        raise ValueError("standard uncertainties u must be finite and non-negative")
    return np.diag(u_arr**2)


def jacobian(f, x, u=None, rel_step: float = 1e-5) -> np.ndarray:
    """Sensitivity coefficients df/dx_i by scale-aware central differences.

    Parameters
    ----------
    f : callable
        Model ``f(x1, x2, ...)`` returning a scalar or a 1-D array.
    x : sequence of float
        Point at which the derivatives are evaluated.
    u : sequence of float, optional
        Characteristic input scales (typically standard uncertainties), used
        so that inputs at or near zero still receive a physically scaled step.
    rel_step : float
        Relative finite-difference step size (must be positive).

    Returns
    -------
    J : ndarray, shape (n_outputs, n_inputs)
    """
    x_arr = _as_1d_finite(x, "x")
    if not np.isfinite(rel_step) or rel_step <= 0.0:
        raise ValueError("rel_step must be positive and finite")
    n = x_arr.size
    u_arr = None
    if u is not None:
        u_arr = np.asarray(u, dtype=float)
        if u_arr.shape != (n,):
            raise ValueError(f"u must have shape ({n},), got {u_arr.shape}")
        if not np.all(np.isfinite(u_arr)) or np.any(u_arr < 0.0):
            raise ValueError("u must contain finite non-negative numbers")

    y0_raw = np.asarray(f(*x_arr), dtype=float)
    if y0_raw.ndim > 1 or not np.all(np.isfinite(y0_raw)):
        raise ValueError("f(*x) must return a finite scalar or 1-D array")
    y0 = np.atleast_1d(y0_raw)
    J = np.empty((y0.size, n), dtype=float)
    sqrt_eps = float(np.sqrt(np.finfo(float).eps))

    for i in range(n):
        u_i = float(u_arr[i]) if u_arr is not None else 0.0
        scale = max(abs(float(x_arr[i])), u_i)
        if scale == 0.0:
            scale = 1.0
        eps_floor = sqrt_eps * max(abs(float(x_arr[i])), 1e-300)
        h = max(float(rel_step) * scale, eps_floor)
        xp, xm = x_arr.copy(), x_arr.copy()
        xp[i] += h
        xm[i] -= h
        dx = xp[i] - xm[i]
        yp = np.atleast_1d(np.asarray(f(*xp), dtype=float))
        ym = np.atleast_1d(np.asarray(f(*xm), dtype=float))
        J[:, i] = (yp - ym) / dx
    return J


def propagate(f, x, u=None, cov=None):
    """First-order GUM propagation of uncertainty, ``C_y = J C_x J^T``.

    Returns
    -------
    y, u_y : float, float
        For a scalar model: the output estimate and its standard uncertainty.
    y, C_y : ndarray, ndarray
        For a vector model: the output estimates and their covariance matrix.
    """
    x_arr = _as_1d_finite(x, "x")
    C = _covariance(u, cov, x_arr.size)
    u_scale = np.sqrt(np.maximum(np.diag(C), 0.0))
    y = np.asarray(f(*x_arr), dtype=float)
    J = jacobian(f, x_arr, u=u_scale)
    Cy = J @ C @ J.T
    Cy = 0.5 * (Cy + Cy.T)
    if y.ndim == 0:
        return float(y), float(np.sqrt(max(0.0, float(Cy[0, 0]))))
    return y, Cy


def budget(f, x, u, names=None):
    """Uncertainty budget for a scalar model with independent inputs.

    Each row lists the input, its standard uncertainty ``u_i``, the
    sensitivity coefficient ``c_i = df/dx_i``, the contribution ``|c_i| u_i``
    to the output uncertainty, and the fraction of the output variance that
    the input is responsible for.

    Returns
    -------
    rows : list of dict
    y : float
    u_y : float
    """
    x_arr = _as_1d_finite(x, "x")
    C = _covariance(u, None, x_arr.size)
    u_arr = np.sqrt(np.diag(C))
    if names is None:
        names = [f"x{i + 1}" for i in range(x_arr.size)]
    elif len(names) != x_arr.size:
        raise ValueError(f"names must have length {x_arr.size}, got {len(names)}")

    y_raw = np.asarray(f(*x_arr), dtype=float)
    if y_raw.ndim != 0 or not np.isfinite(y_raw):
        raise ValueError("budget requires a scalar model returning a finite float")
    y = float(y_raw)
    c = jacobian(f, x_arr, u=u_arr)[0]
    contrib = np.abs(c) * u_arr
    var = float(np.sum(contrib**2))
    rows = []
    for i in range(x_arr.size):
        rows.append(
            {
                "name": str(names[i]),
                "value": float(x_arr[i]),
                "u": float(u_arr[i]),
                "sensitivity": float(c[i]),
                "contribution": float(contrib[i]),
                "variance_fraction": float(contrib[i] ** 2 / var) if var > 0.0 else 0.0,
            }
        )
    return rows, y, float(np.sqrt(var))


def format_budget(rows, y=None, u_y=None) -> str:
    """Plain-text table of an uncertainty budget returned by :func:`budget`."""
    head = f"{'input':<10}{'value':>13}{'u':>12}{'rel. u':>10}{'|c| u':>13}{'share':>9}"
    lines = [head, "-" * len(head)]
    for r in rows:
        rel_str = f"{abs(r['u'] / r['value']):>10.2%}" if r["value"] != 0.0 else f"{'n/a':>10}"
        lines.append(
            f"{r['name']:<10}{r['value']:>13.5g}{r['u']:>12.2g}{rel_str}"
            f"{r['contribution']:>13.3g}{r['variance_fraction']:>9.1%}"
        )
    if y is not None and u_y is not None:
        lines.append("-" * len(head))
        out_rel = f"{abs(u_y / y):>10.2%}" if y != 0.0 else f"{'n/a':>10}"
        lines.append(f"{'output':<10}{y:>13.5g}{u_y:>12.2g}{out_rel}")
    return "\n".join(lines)


def monte_carlo(
    f,
    x,
    u=None,
    cov=None,
    n: int = 200_000,
    dist=None,
    rng=None,
    vectorized: bool = True,
) -> np.ndarray:
    """Propagate input distributions through a model by Monte Carlo sampling (JCGM 101).

    Parameters
    ----------
    f : callable
        Model ``f(x1, x2, ...)``. With ``vectorized=True`` it must accept
        NumPy arrays of samples for every argument.
    x, u, cov
        Best estimates and either independent standard uncertainties or a
        covariance matrix (which implies a joint normal distribution).
    n : int
        Number of Monte Carlo trials (at least 1).
    dist : sequence of {"normal", "uniform", "triangular"}, optional
        Distribution of each independent input, scaled to have mean ``x_i``
        and standard deviation ``u_i`` (half-width ``u_i * sqrt(3)`` for
        uniform and ``u_i * sqrt(6)`` for symmetric triangular).
    rng : numpy.random.Generator or int, optional

    Returns
    -------
    samples : ndarray
        ``n`` samples of the output (shape ``(n,)`` for a scalar model).
    """
    if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 1:
        raise ValueError("n must be a positive integer")
    rng = np.random.default_rng(rng)
    x_arr = _as_1d_finite(x, "x")
    m = x_arr.size
    C = _covariance(u, cov, m)

    if cov is not None:
        if dist is not None:
            raise ValueError("dist cannot be combined with cov")
        X = rng.multivariate_normal(x_arr, C, size=int(n))
    else:
        u_arr = np.sqrt(np.diag(C))
        if dist is None:
            dist = ["normal"] * m
        elif isinstance(dist, (str, bytes)) or len(dist) != m:
            raise ValueError(f"dist must be a sequence of length {m}")
        X = np.empty((int(n), m), dtype=float)
        for i, d in enumerate(dist):
            if d == "normal":
                X[:, i] = rng.normal(x_arr[i], u_arr[i], size=int(n))
            elif d == "uniform":
                a = u_arr[i] * np.sqrt(3.0)
                X[:, i] = rng.uniform(x_arr[i] - a, x_arr[i] + a, size=int(n))
            elif d == "triangular":
                if u_arr[i] == 0.0:
                    X[:, i] = x_arr[i]
                else:
                    a = u_arr[i] * np.sqrt(6.0)
                    X[:, i] = rng.triangular(x_arr[i] - a, x_arr[i], x_arr[i] + a, size=int(n))
            else:
                raise ValueError(f"unknown distribution {d!r}")
    if vectorized:
        return np.asarray(f(*X.T), dtype=float)
    return np.array([f(*row) for row in X], dtype=float)


def summarize(samples, level: float = 0.6827) -> dict[str, float]:
    """Mean, standard deviation, median and a central coverage interval."""
    if not np.isfinite(level) or not (0.0 < level < 1.0):
        raise ValueError("level must lie strictly between 0 and 1")
    s = np.asarray(samples, dtype=float)
    if s.ndim != 1 or s.size < 2:
        raise ValueError("samples must be a 1-D sequence with at least two values")
    if not np.all(np.isfinite(s)):
        raise ValueError("samples must contain only finite numbers")
    lo, hi = np.quantile(s, [(1.0 - level) / 2.0, (1.0 + level) / 2.0])
    return {
        "mean": float(s.mean()),
        "std": float(s.std(ddof=1)),
        "median": float(np.median(s)),
        "low": float(lo),
        "high": float(hi),
        "level": float(level),
    }
