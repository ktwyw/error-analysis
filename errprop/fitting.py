"""Linear least-squares fitting with SVD-stabilised parameter covariance.

Solves weighted and unweighted linear least squares directly on the whitened
design matrix ``W^(1/2) A`` by thin singular-value decomposition so that the
condition number is never squared by forming ``A^T W A``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["LineFit", "general_linear_fit", "linear_fit"]


def general_linear_fit(A, y, sigma=None):
    """Weighted linear least squares for ``y = A @ beta`` via thin SVD.

    Parameters
    ----------
    A : ndarray, shape (N, p)
        Design matrix; column ``j`` is the j-th basis function evaluated at
        the ``N`` data points.
    y : ndarray, shape (N,)
        Observed responses.
    sigma : ndarray or float, optional
        Standard uncertainties of ``y``. If omitted, all points receive equal
        weight and ``cov`` is scaled by the residual variance ``RSS / (N - p)``.

    Returns
    -------
    beta : ndarray, shape (p,)
    cov : ndarray, shape (p, p)
    chi2 : float
        ``sum(((y - A @ beta) / sigma)**2)``, or the residual sum of squares
        when ``sigma`` is omitted.
    dof : int
    """
    A_arr = np.asarray(A, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if A_arr.ndim != 2:
        raise ValueError(f"A must be a 2-D matrix, got shape {A_arr.shape}")
    N, p = A_arr.shape
    if p < 1 or N < p:
        raise ValueError(f"require N >= p >= 1, got N={N}, p={p}")
    if y_arr.shape != (N,):
        raise ValueError(f"y must have shape ({N},), got {y_arr.shape}")
    if not (np.all(np.isfinite(A_arr)) and np.all(np.isfinite(y_arr))):
        raise ValueError("A and y must contain only finite numbers")

    dof = N - p
    if sigma is None:
        if dof <= 0:
            raise ValueError("unweighted fit requires N > p so residual variance has dof > 0")
        s_inv = np.ones(N, dtype=float)
    else:
        sig_arr = np.broadcast_to(np.asarray(sigma, dtype=float), (N,))
        if not np.all(np.isfinite(sig_arr)) or np.any(sig_arr <= 0.0):
            raise ValueError("sigma must contain finite strictly positive uncertainties")
        s_inv = 1.0 / sig_arr

    Aw = s_inv[:, None] * A_arr
    yw = s_inv * y_arr
    U, s, Vt = np.linalg.svd(Aw, full_matrices=False)
    tol = max(N, p) * np.finfo(float).eps * (float(s[0]) if s.size else 0.0)
    if s.size < p or np.any(s <= tol):
        raise np.linalg.LinAlgError("design matrix is numerically rank-deficient")

    beta = Vt.T @ ((U.T @ yw) / s)
    cov = (Vt.T / (s**2)) @ Vt
    cov = 0.5 * (cov + cov.T)
    r = y_arr - A_arr @ beta
    chi2 = float(np.sum((s_inv * r) ** 2))
    if sigma is None:
        cov = cov * (chi2 / dof)
    return beta, cov, chi2, dof


@dataclass
class LineFit:
    """Result of a straight-line fit ``y = intercept + slope * x``."""

    intercept: float
    slope: float
    cov: np.ndarray  # order: [intercept, slope]
    chi2: float
    dof: int
    weighted: bool
    x: np.ndarray
    y: np.ndarray

    @property
    def u_intercept(self) -> float:
        return float(np.sqrt(max(0.0, float(self.cov[0, 0]))))

    @property
    def u_slope(self) -> float:
        return float(np.sqrt(max(0.0, float(self.cov[1, 1]))))

    @property
    def correlation(self) -> float:
        """Correlation coefficient between intercept and slope."""
        denom = float(self.cov[0, 0]) * float(self.cov[1, 1])
        if denom <= 0.0:
            return float("nan")
        rho = float(self.cov[0, 1] / np.sqrt(denom))
        return float(np.clip(rho, -1.0, 1.0))

    @property
    def chi2_red(self) -> float:
        """Reduced chi-square (defined for weighted fits with ``dof > 0``)."""
        return self.chi2 / self.dof if (self.weighted and self.dof > 0) else float("nan")

    @property
    def residual_std(self) -> float:
        """Scatter of the points about the line, ``sqrt(RSS / (N - 2))``."""
        if self.dof <= 0:
            return float("nan")
        r = self.residuals
        return float(np.sqrt(np.sum(r**2) / self.dof))

    @property
    def residuals(self) -> np.ndarray:
        return self.y - (self.intercept + self.slope * self.x)

    def predict(self, x0):
        """Fitted value and its standard uncertainty at ``x0`` (including covariance)."""
        x0_arr = np.asarray(x0, dtype=float)
        y0 = self.intercept + self.slope * x0_arr
        var = self.cov[0, 0] + 2.0 * x0_arr * self.cov[0, 1] + (x0_arr**2) * self.cov[1, 1]
        return y0, np.sqrt(np.maximum(var, 0.0))

    def __str__(self) -> str:
        s = (
            f"intercept = {self.intercept:.6g} +/- {self.u_intercept:.2g}\n"
            f"slope     = {self.slope:.6g} +/- {self.u_slope:.2g}\n"
            f"correlation(intercept, slope) = {self.correlation:+.3f}\n"
        )
        if self.weighted:
            if self.dof > 0:
                s += f"chi2 / dof = {self.chi2:.2f} / {self.dof} = {self.chi2_red:.2f}"
            else:
                s += f"chi2 = {self.chi2:.2f}  (dof = {self.dof})"
        else:
            s += f"residual standard deviation = {self.residual_std:.3g}  (dof = {self.dof})"
        return s


def linear_fit(x, y, sigma=None, scale_cov: bool = False) -> LineFit:
    """Straight-line least-squares fit ``y = a + b x``."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if x_arr.ndim != 1 or y_arr.ndim != 1 or x_arr.shape != y_arr.shape:
        raise ValueError("x and y must be 1-D sequences of the same length")
    if x_arr.size < 2:
        raise ValueError("linear_fit requires at least two data points")
    if (sigma is None or scale_cov) and x_arr.size <= 2:
        raise ValueError("estimating or scaling covariance from residuals requires at least three points")

    sig_arr = None
    if sigma is not None:
        sig_arr = np.broadcast_to(np.asarray(sigma, dtype=float), y_arr.shape)
    A = np.column_stack([np.ones_like(x_arr), x_arr])
    beta, cov, chi2, dof = general_linear_fit(A, y_arr, sig_arr)
    if sig_arr is not None and scale_cov:
        cov = cov * (chi2 / dof)
    return LineFit(
        intercept=float(beta[0]),
        slope=float(beta[1]),
        cov=cov,
        chi2=chi2,
        dof=dof,
        weighted=sig_arr is not None,
        x=x_arr,
        y=y_arr,
    )
