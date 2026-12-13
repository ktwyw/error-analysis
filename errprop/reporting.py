"""Rounding and GUM/CODATA formatting of a measurement result with its uncertainty."""

from __future__ import annotations

import math

import numpy as np

__all__ = ["format_concise", "format_result", "round_to_uncertainty"]


def round_to_uncertainty(value: float, u: float, sig: int = 2) -> tuple[float, float, int]:
    """Round ``u`` to ``sig`` significant figures and ``value`` to the matching place.

    Returns
    -------
    value_rounded, u_rounded : float
    decimals : int
        Number of decimal places kept (negative means tens, hundreds, ...).
    """
    v_f = float(value)
    u_f = float(u)
    if not math.isfinite(v_f):
        raise ValueError("value must be finite")
    if not (u_f > 0.0) or not math.isfinite(u_f):
        raise ValueError("the uncertainty must be positive and finite")
    if not isinstance(sig, (int, np.integer)) or isinstance(sig, bool) or sig < 1:
        raise ValueError("sig must be a positive integer")

    sig_i = int(sig)
    exponent = math.floor(math.log10(u_f))
    decimals = sig_i - 1 - exponent
    u_r = round(u_f, decimals)
    if math.floor(math.log10(u_r)) != exponent:  # e.g. 0.0996 -> 0.10
        exponent += 1
        decimals = sig_i - 1 - exponent
        u_r = round(u_f, decimals)
    v_r = round(v_f, decimals)
    if v_r == 0.0:
        v_r = 0.0
    return float(v_r), float(u_r), int(decimals)


def format_result(value: float, u: float, unit: str = "", sig: int = 2, sci: bool | None = None) -> str:
    """Format ``value ± u`` with consistent GUM rounding.

    >>> format_result(9.81234, 0.0234, "m/s^2")
    '9.812 ± 0.023 m/s^2'
    >>> format_result(1.3456e-4, 2.1e-6, "1/s")
    '(1.346 ± 0.021) × 10^-4 1/s'
    """
    v, ur, dec = round_to_uncertainty(value, u, sig)
    lead = max(abs(v), ur)
    e = math.floor(math.log10(lead))
    use_sci = (e < -3 or e >= 5) if sci is None else bool(sci)
    if use_sci:
        d = max(dec + e, 0)
        scale = 10.0**e
        vs = v / scale
        if round(vs, d) == 0.0:
            vs = 0.0
        s = f"({vs:.{d}f} ± {ur / scale:.{d}f}) × 10^{e}"
    else:
        d = max(dec, 0)
        vs = 0.0 if round(v, d) == 0.0 else v
        s = f"{vs:.{d}f} ± {ur:.{d}f}"
    return f"{s} {unit}".rstrip()


def format_concise(value: float, u: float, unit: str = "", sig: int = 2, sci: bool | None = None) -> str:
    """Concise parenthetical notation, e.g. ``9.812(23) m/s^2`` or ``1.346(21) × 10^-4 1/s``."""
    v, ur, dec = round_to_uncertainty(value, u, sig)
    lead = max(abs(v), ur)
    e = math.floor(math.log10(lead))
    use_sci = (e < -3 or e >= 5) if sci is None else bool(sci)
    if use_sci:
        dec_s = dec + e
        if dec_s <= 0:
            return format_result(value, u, unit=unit, sig=sig, sci=True)
        scale = 10.0**e
        vs = v / scale
        if round(vs, dec_s) == 0.0:
            vs = 0.0
        digits = round((ur / scale) * (10**dec_s))
        return f"{vs:.{dec_s}f}({digits:d}) × 10^{e} {unit}".rstrip()
    if dec <= 0:
        return format_result(value, u, unit=unit, sig=sig, sci=False)
    vs = 0.0 if round(v, dec) == 0.0 else v
    digits = round(ur * (10**dec))
    return f"{vs:.{dec}f}({digits:d}) {unit}".rstrip()
