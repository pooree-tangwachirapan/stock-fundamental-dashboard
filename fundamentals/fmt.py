"""Formatting shared by the Streamlit UI and the exported report.

Missing data always renders as an em dash. Never as 0, "N/A", or nan - a zero
in a ratio column reads as a real measurement and quietly misleads.
"""

from __future__ import annotations

import math

DASH = "—"

_UNITS = ((1e12, "ล้านล้าน"), (1e9, "พันล้าน"), (1e6, "ล้าน"), (1e3, "พัน"))


def _bad(v) -> bool:
    if v is None:
        return True
    try:
        return math.isnan(float(v)) or math.isinf(float(v))
    except (TypeError, ValueError):
        return True


def num(v, digits: int = 0) -> str:
    if _bad(v):
        return DASH
    return f"{float(v):,.{digits}f}"


def big(v, currency: str = "") -> str:
    """4,627,668,402,176 -> '4.63 ล้านล้าน USD'."""
    if _bad(v):
        return DASH
    value = float(v)
    sign = "-" if value < 0 else ""
    value = abs(value)
    for scale, label in _UNITS:
        if value >= scale:
            return f"{sign}{value / scale:,.2f} {label} {currency}".strip()
    return f"{sign}{value:,.0f} {currency}".strip()


def money(v, currency: str = "", digits: int = 2) -> str:
    if _bad(v):
        return DASH
    return f"{float(v):,.{digits}f} {currency}".strip()


def pct(v, digits: int = 1) -> str:
    if _bad(v):
        return DASH
    return f"{float(v) * 100:,.{digits}f}%"


def ratio(v, digits: int = 2, suffix: str = "x") -> str:
    if _bad(v):
        return DASH
    return f"{float(v):,.{digits}f}{suffix}"


def signed_pct(v, digits: int = 1) -> str:
    if _bad(v):
        return DASH
    return f"{'+' if float(v) >= 0 else ''}{float(v) * 100:,.{digits}f}%"


def tone(v, good_above=None, bad_below=None) -> str:
    """Map a value to a CSS class name: good / warn / bad / muted."""
    if _bad(v):
        return "muted"
    value = float(v)
    if good_above is not None and value >= good_above:
        return "good"
    if bad_below is not None and value <= bad_below:
        return "bad"
    return "warn"
