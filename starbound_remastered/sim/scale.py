"""The real-scale model (Lunar Frontier, Phase 1b): how the procedural universe maps onto real sizes.

The generators still draw the same random numbers in the same order as the compressed game did (so ids,
names, profiles and the story's references are unchanged); this module turns those draws into real
quantities:

* **Sectors** are ``SECTOR_SIZE`` (about 10 light-years) on a side. Positions inside a sector scale
  linearly from the old 6,144-unit sector, so the galaxy keeps its layout at true interstellar distances.
* **Stars** get real radii and masses for their class (``STAR_RADIUS_RSUN``, ``STAR_MASS_MSUN``).
* **Orbits** keep the old layout in astronomical units: an old orbit of ``r`` units around a star is
  ``r / LEGACY_AU`` AU (the compressed game always drew 300 units per AU). Periods follow Kepler's third
  law from the star's real mass, so planets move as slowly as real ones do.
* **Planets and moons** get real radii for their size class; moons orbit at tens of planet radii;
  stations sit in low orbit (``STATION_ALTITUDE``).
* **Local things** (ships, asteroids, stations' hulls, wrecks, beacons) were already in metres and keep
  their sizes.

Balance tables (mission rewards, which targets count as "near") were tuned on the compressed map;
:func:`legacy_units` converts a real distance back to that map's units so they keep their meaning.
"""

from __future__ import annotations

import math

from starbound_remastered.core.units import AU, EARTH_MASS, G, G0, GM_SUN, SOLAR_RADIUS
from starbound_remastered.sim.frames import CELL

# The compressed game's geometry (what the generators' draws are measured in).
LEGACY_SECTOR = 6144.0      # units per sector edge
LEGACY_AU = 300.0           # units per AU inside a star system
LEGACY_SYSTEM_LIMIT = 1000.0  # nothing orbited further out than this

#: Sector edge: just under 10 light-years (9.997), a whole number of floating-origin cells so a sector's
#: corner is exact in galactic cells (local stellar density gives a few systems per sector, as before).
SECTOR_CELLS = 86016
SECTOR_SIZE = SECTOR_CELLS * CELL
SECTOR_SCALE = SECTOR_SIZE / LEGACY_SECTOR  # metres per old sector unit
ORBIT_SCALE = AU / LEGACY_AU                # metres per old orbit unit

#: Star radius ranges per class, in solar radii (main sequence for M to A; giants as the classes are labelled).
STAR_RADIUS_RSUN: dict[str, tuple[float, float]] = {
    "M": (0.12, 0.6), "K": (0.7, 0.96), "G": (0.9, 1.15), "F": (1.15, 1.6), "A": (1.6, 2.5),
    "B": (4.0, 10.0), "O": (15.0, 30.0), "D": (0.008, 0.02),
}
#: Star masses per class, in solar masses (typical values).
STAR_MASS_MSUN: dict[str, float] = {"M": 0.3, "K": 0.75, "G": 1.0, "F": 1.3, "A": 2.0, "B": 6.0, "O": 25.0,
                                    "D": 0.6}

#: Planet radius ranges by size class, metres.
PLANET_RADIUS_M: dict[str, tuple[float, float]] = {
    "small": (2.0e6, 4.5e6), "medium": (4.5e6, 7.5e6), "large": (8.0e6, 1.6e7), "giant": (2.4e7, 7.2e7),
}
MOON_RADIUS_M = (2.5e5, 2.7e6)
MOON_MAX_SHARE = 0.27  # a moon is at most this share of its planet's radius (the Moon is 0.27 Earths)
#: A moon's orbit: this many planet radii, plus this many per old unit it sat beyond the planet's surface.
MOON_ORBIT_BASE = 3.0
MOON_ORBIT_PER_UNIT = 8.0
#: Stations orbit their planet this high above the surface (metres), the band picked by the station's seed,
#: and never higher than ``STATION_MAX_ALTITUDE_SHARE`` of the planet's radius (clear of the inner moon).
STATION_ALTITUDE = (4.0e5, 2.0e6)
STATION_MAX_ALTITUDE_SHARE = 0.6
STATION_RADIUS = 60.0       # metres: a station's hull
#: Belt rocks gather in fields (clusters) this wide that share an orbit, rather than spreading over a whole
#: ring (real belts are almost empty: a rock every few hundred thousand kilometres).
BELT_FIELD_RADIUS = 4000.0
BELT_ROCKS_PER_FIELD = 40

#: Point-of-interest sizes by kind, metres: (min, max), mapped linearly from the old draw.
POI_RADIUS_M: dict[str, tuple[float, float]] = {
    "asteroid_field": (900.0, 1800.0), "derelict": (8.0, 12.0), "anomaly": (120.0, 240.0),
    "nebula_pocket": (2.0e9, 4.0e9), "comet": (2.5e3, 8.0e3), "rogue_planet": (3.0e6, 7.5e6), "signal": (6.0, 6.0),
}
#: Rocks in an interstellar asteroid field keep at least this far apart (metres, plus their radii).
FIELD_ROCK_GAP = 60.0


def lerp_range(value: float, lo: float, hi: float, out: tuple[float, float]) -> float:
    """``value`` in [lo, hi] mapped linearly onto ``out``."""
    if hi <= lo:
        return out[0]
    f = min(1.0, max(0.0, (value - lo) / (hi - lo)))
    return out[0] + (out[1] - out[0]) * f


def star_radius(star_class: str, legacy_radius: float, legacy_range: tuple[int, int]) -> float:
    """A star's real radius (m) from the old generator's radius draw."""
    rsun = lerp_range(legacy_radius, legacy_range[0], legacy_range[1], STAR_RADIUS_RSUN.get(star_class, (0.9, 1.1)))
    return rsun * SOLAR_RADIUS


def star_gm(star_class: str) -> float:
    return GM_SUN * STAR_MASS_MSUN.get(star_class, 1.0)


def orbit_radius(legacy_orbit: float) -> float:
    """A planet's (or star-orbiting station's, or belt's) orbital radius in metres."""
    return legacy_orbit * ORBIT_SCALE


def kepler_period(radius: float, gm: float) -> float:
    """Seconds for a circular orbit of ``radius`` m around a body of gravitational parameter ``gm``."""
    return 2 * math.pi * math.sqrt(radius ** 3 / gm)


def planet_radius(size_class: str, legacy_radius: float, legacy_range: tuple[int, int]) -> float:
    return lerp_range(legacy_radius, legacy_range[0], legacy_range[1], PLANET_RADIUS_M.get(size_class, (4.5e6, 7.5e6)))


def moon_radius(legacy_radius: float, planet_radius_m: float) -> float:
    return min(lerp_range(legacy_radius, 3, 7, MOON_RADIUS_M), MOON_MAX_SHARE * planet_radius_m)


def station_altitude(band: float, planet_radius_m: float) -> float:
    """A planet-orbiting station's height above the surface for its seed's ``band`` (0..1)."""
    lo, hi = STATION_ALTITUDE
    hi = min(hi, max(lo, STATION_MAX_ALTITUDE_SHARE * planet_radius_m))
    return lo + band * (hi - lo)


def moon_orbit(planet_radius_m: float, legacy_planet_radius: float, legacy_moon_orbit: float) -> float:
    beyond = max(0.0, legacy_moon_orbit - legacy_planet_radius)
    return planet_radius_m * (MOON_ORBIT_BASE + MOON_ORBIT_PER_UNIT * beyond / max(1.0, legacy_planet_radius))


def body_gm(surface_gravity_g: float, radius: float) -> float:
    """Gravitational parameter of a world from its surface gravity (in g) and radius (m)."""
    return max(0.0, surface_gravity_g) * G0 * radius * radius


def body_mass(surface_gravity_g: float, radius: float) -> float:
    """A world's mass in kg, from the same two numbers that give its pull: ``g R² / G``."""
    return body_gm(surface_gravity_g, radius) / G


def mass_label(kg: float) -> str:
    """A world's mass in Earth masses, for panels: "0.82 Earth masses", "318 Earth masses", "0.0123 Earth masses"."""
    earths = kg / EARTH_MASS
    if earths >= 100:
        text = f"{earths:,.0f}"
    elif earths >= 10:
        text = f"{earths:.1f}"
    elif earths >= 0.1:
        text = f"{earths:.2f}"
    else:
        text = f"{earths:.2g}"
    return f"{text} Earth mass" + ("" if text == "1.00" else "es")


def poi_radius(kind: str, legacy_radius: float, legacy_range: tuple[int, int]) -> float:
    return lerp_range(legacy_radius, legacy_range[0], legacy_range[1], POI_RADIUS_M.get(kind, (10.0, 10.0)))


def sector_offset(legacy_offset: float) -> float:
    """A position inside a sector (or a distance between systems) from the old sector's units."""
    return legacy_offset * SECTOR_SCALE


def legacy_units(distance: float) -> float:
    """A real distance (m) on the compressed map's scale, for balance tables tuned there: inside a system's
    old extent it scales by the AU, beyond it by the sector. Monotonic and continuous."""
    d = abs(distance)
    inner = LEGACY_SYSTEM_LIMIT * ORBIT_SCALE
    if d <= inner:
        return d / ORBIT_SCALE
    return LEGACY_SYSTEM_LIMIT + (d - inner) / SECTOR_SCALE


def from_legacy_units(units: float) -> float:
    """The inverse of :func:`legacy_units`."""
    u = abs(units)
    if u <= LEGACY_SYSTEM_LIMIT:
        return u * ORBIT_SCALE
    return LEGACY_SYSTEM_LIMIT * ORBIT_SCALE + (u - LEGACY_SYSTEM_LIMIT) * SECTOR_SCALE
