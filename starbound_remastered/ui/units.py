"""Real units for the HUD: speeds in m/s, km/s or fractions of light speed, accelerations in g."""

from __future__ import annotations

C = 299_792_458.0
G0 = 9.80665


def speed_parts(v: float) -> tuple[str, str]:
    """(number, unit) for a speed in m/s."""
    v = abs(v)
    if v >= 0.001 * C:
        return f"{v / C:0.3f}", "c"
    if v >= 10_000:
        return f"{v / 1000:,.0f}", "km/s"
    if v >= 1000:
        return f"{v / 1000:0.2f}", "km/s"
    return f"{v:0.0f}", "m/s"


def speed(v: float) -> str:
    number, unit = speed_parts(v)
    return f"{number} {unit}"


def sci(x: float) -> str:
    """A flux in scientific notation: 4.1e17 -> '4.1×10¹⁷'."""
    if x <= 0:
        return "0"
    if 0.01 <= x < 10_000:
        return f"{x:,.2f}" if x < 100 else f"{x:,.0f}"
    exp = int(f"{x:e}".split("e")[1])
    mant = x / 10 ** exp
    sup = str(exp).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{mant:0.1f}×10{sup}"


def accel(a: float) -> str:
    """An acceleration in m/s² as g."""
    g = abs(a) / G0
    return f"{g:0.2f} g" if g < 10 else f"{g:0.0f} g"
