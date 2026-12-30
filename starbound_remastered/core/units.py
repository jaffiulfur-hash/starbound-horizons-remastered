"""Physical units and constants (SI), shared by the simulation and the interface.

Internally everything is SI: metres, seconds, kilograms, kelvin. Larger units exist only for input and
display. Values follow the IAU 2012/2015 resolutions and CODATA 2018 (see docs/scientific-accuracy.md).
"""

from __future__ import annotations

import math

# Lengths (m) ----------------------------------------------------------------------------------------------
METRE = 1.0
KILOMETRE = 1_000.0
AU = 149_597_870_700.0               # IAU 2012 B2, exact
LIGHT_YEAR = 9_460_730_472_580_800.0  # Julian year x c, exact
PARSEC = AU * 648_000.0 / math.pi     # IAU 2015 B2, exact by definition

# Time (s) -------------------------------------------------------------------------------------------------
SECOND = 1.0
MINUTE = 60.0
HOUR = 3_600.0
DAY = 86_400.0
JULIAN_YEAR = 365.25 * DAY

# Physics ----------------------------------------------------------------------------------------------------
C = 299_792_458.0                    # speed of light, m/s (exact)
G = 6.674_30e-11                     # Newtonian constant of gravitation, m^3 kg^-1 s^-2 (CODATA 2018)
G0 = 9.806_65                        # standard gravity, m/s^2 (exact)
SIGMA_SB = 5.670_374_419e-8          # Stefan-Boltzmann, W m^-2 K^-4 (exact)
H_PLANCK = 6.626_070_15e-34          # J s (exact)
K_BOLTZMANN = 1.380_649e-23          # J/K (exact)

# Sun (IAU 2015 B3 nominal values) ------------------------------------------------------------------------
GM_SUN = 1.327_124_4e20              # m^3/s^2
SOLAR_RADIUS = 6.957e8               # m
SOLAR_LUMINOSITY = 3.828e26          # W
SOLAR_TEFF = 5772.0                  # K
SOLAR_MASS = GM_SUN / G              # kg (about 1.989e30)
SOLAR_CONSTANT = SOLAR_LUMINOSITY / (4 * math.pi * AU * AU)  # W/m^2 at 1 AU (about 1361)
SUN_ABSOLUTE_MAGNITUDE_V = 4.83

DISTANCE_UNITS: dict[str, float] = {"m": METRE, "km": KILOMETRE, "AU": AU, "ly": LIGHT_YEAR, "pc": PARSEC}


def to_metres(value: float, unit: str) -> float:
    """``value`` in ``unit`` (m, km, AU, ly or pc) as metres."""
    try:
        return value * DISTANCE_UNITS[unit]
    except KeyError:
        raise ValueError(f"unknown distance unit {unit!r}") from None


def from_metres(metres: float, unit: str) -> float:
    try:
        return metres / DISTANCE_UNITS[unit]
    except KeyError:
        raise ValueError(f"unknown distance unit {unit!r}") from None


def distance_parts(metres: float) -> tuple[str, str]:
    """(number, unit) for a distance, in the unit a navigator would use: m below 10 km, km below 0.1 AU,
    AU below 0.1 ly, light-years below 1 kpc, then kiloparsecs."""
    d = abs(metres)
    if d < 10 * KILOMETRE:
        return f"{d:,.0f}", "m"
    if d < 0.1 * AU:
        return (f"{d / KILOMETRE:,.0f}" if d >= 100 * KILOMETRE else f"{d / KILOMETRE:,.1f}"), "km"
    if d < 0.1 * LIGHT_YEAR:
        au = d / AU
        return (f"{au:,.2f}" if au < 100 else f"{au:,.0f}"), "AU"
    if d < 1000 * PARSEC:
        ly = d / LIGHT_YEAR
        return (f"{ly:,.2f}" if ly < 10 else f"{ly:,.1f}" if ly < 1000 else f"{ly:,.0f}"), "ly"
    return f"{d / PARSEC / 1000:,.1f}", "kpc"


def distance(metres: float) -> str:
    number, unit = distance_parts(metres)
    return f"{number} {unit}"


def light_time(metres: float) -> float:
    """Seconds light takes to cross ``metres``."""
    return abs(metres) / C
EARTH_MASS = 5.972_2e24               # kg (IAU 2015 nominal GM over G)
