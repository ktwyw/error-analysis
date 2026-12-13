"""Sensitivity analysis: local (derivative-based) and global (variance-based Sobol indices)."""

from __future__ import annotations

import numpy as np

from .propagation import jacobian

__all__ = ["elasticities", "ishigami", "ishigami_exact", "sobol_indices"]


def elasticities(f, x, u=None) -> np.ndarray:
    """Normalised (logarithmic) sensitivity coefficients ``(df/dx_i) * x_i / f``."""
    x_arr = np.asarray(x, dtype=float)
    if x_arr.ndim != 1 or x_arr.size == 0 or not np.all(np.isfinite(x_arr)):
        raise ValueError("x must be a non-empty 1-D sequence of finite numbers")
    y_raw = np.asarray(f(*x_arr), dtype=float)
    if y_raw.ndim != 0 or not np.isfinite(y_raw):
        raise ValueError("elasticities require a scalar model returning a finite float")
    y = float(y_raw)
    if y == 0.0:
        raise ValueError("elasticities are undefined when f(*x) == 0")
    c = jacobian(f, x_arr, u=u)[0]
    return c * x_arr / y


def sobol_indices(f, sample, n: int = 2**14, rng=None, n_boot: int = 200) -> dict:
    """First-order and total Sobol sensitivity indices by pick-freeze Monte Carlo.

    Uses the mean-centred Saltelli (2010) estimator for ``S_i`` and the Jansen
    (1999) estimator for ``ST_i``, requiring ``n * (k + 2)`` model evaluations
    and satisfying exact affine invariance ``f -> c0 + c1 * f`` (``c1 != 0``).
    """
    if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 2:
        raise ValueError("base sample size n must be an integer >= 2")
    if not isinstance(n_boot, (int, np.integer)) or isinstance(n_boot, bool) or (n_boot != 0 and n_boot < 2):
        raise ValueError("n_boot must be 0 or an integer >= 2")

    rng = np.random.default_rng(rng)
    n_int = int(n)
    A = np.asarray(sample(n_int, rng), dtype=float)
    B = np.asarray(sample(n_int, rng), dtype=float)
    if A.ndim != 2 or B.shape != A.shape or A.shape[0] != n_int or A.shape[1] < 1:
        raise ValueError(f"sample(n, rng) must return an array of shape ({n_int}, k) with k >= 1")
    if not (np.all(np.isfinite(A)) and np.all(np.isfinite(B))):
        raise ValueError("input sample matrices contain non-finite numbers")

    k = A.shape[1]
    fA = np.asarray(f(*A.T), dtype=float)
    fB = np.asarray(f(*B.T), dtype=float)
    if fA.shape != (n_int,) or fB.shape != (n_int,):
        raise ValueError(f"vectorised model f(*A.T) must return shape ({n_int},)")
    fAB = np.empty((k, n_int), dtype=float)
    for i in range(k):
        ABi = A.copy()
        ABi[:, i] = B[:, i]
        fAB[i] = np.asarray(f(*ABi.T), dtype=float)
    if not (np.all(np.isfinite(fA)) and np.all(np.isfinite(fB)) and np.all(np.isfinite(fAB))):
        raise ValueError("model evaluations contain non-finite numbers")

    def estimate(idx):
        a, b, ab = fA[idx], fB[idx], fAB[:, idx]
        pooled = np.concatenate([a, b])
        var = float(np.var(pooled, ddof=1))
        if not (var > 0.0):
            raise ValueError("output variance is zero; Sobol indices are undefined")
        mu = float(np.mean(pooled))
        S = np.mean((b - mu) * (ab - a), axis=1) / var
        ST = 0.5 * np.mean((a - ab) ** 2, axis=1) / var
        return S, ST, var

    S, ST, var = estimate(np.arange(n_int))
    out: dict[str, object] = {"S": S, "ST": ST, "var": float(var), "n_evals": n_int * (k + 2)}
    if n_boot:
        reps = [estimate(rng.integers(0, n_int, n_int)) for _ in range(int(n_boot))]
        out["S_se"] = np.std([r[0] for r in reps], axis=0, ddof=1)
        out["ST_se"] = np.std([r[1] for r in reps], axis=0, ddof=1)
    return out


def ishigami(x1, x2, x3, a: float = 7.0, b: float = 0.1):
    """Ishigami-Homma (1990) benchmark function on ``[-pi, pi]^3``."""
    return np.sin(x1) + a * np.sin(x2) ** 2 + b * (x3**4) * np.sin(x1)


def ishigami_exact(a: float = 7.0, b: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Exact analytical first-order and total Sobol indices of the Ishigami function."""
    pi = np.pi
    V1 = 0.5 * (1.0 + b * (pi**4) / 5.0) ** 2
    V2 = (a**2) / 8.0
    V13 = (b**2) * (pi**8) * (1.0 / 18.0 - 1.0 / 50.0)
    V = V1 + V2 + V13
    S = np.array([V1, V2, 0.0], dtype=float) / V
    ST = np.array([V1 + V13, V2, V13], dtype=float) / V
    return S, ST
