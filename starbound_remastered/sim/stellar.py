"""Stellar physics for the look of stars and the particles they send out.

Every star gets the Sun's surface detail (``gfx.starfx``): granulation,
limb darkening, sunspots with umbra and penumbra, faculae, the chromosphere, prominences, flares and the
corona. How much of each depends on the class (``ACTIVITY``), as it does in real stars:

* **M, K, G, F** have convective envelopes: granulation, magnetic activity (spots, faculae, flares,
  prominences) and a hot corona. M dwarfs are the most active (flare stars, big starspots).
* **A** stars are radiative: almost no granulation, no spots, a weak corona.
* **B, O** stars drive fast, dense winds with their light (1500-2500 km/s); no spots, no corona to speak
  of, little limb darkening.
* **D** (white dwarfs) burn nothing: no neutrinos, no wind, no spots.

Particles (``fluxes``): the solar wind (protons, electrons, alpha particles and heavier ions) streams out
along the Parker spiral; flares release solar energetic particles (SEPs: protons, electrons, heavy
ions) along the magnetic field line rooted at the flare; photons and neutrinos stream out of the star.
Fluxes at the ship are scaled from their measured values at Earth by the light the ship receives
(``insolation``: 1 = the solar constant, with ``planets.AU_PX`` metres to the astronomical unit).

Flares come from a deterministic schedule per star (``flares``): every client sees the same flares.
Time here is game time in seconds (``world.elapsed``).
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import Any

from starbound_remastered.sim.universe.planets import AU_PX, STAR_LUMINOSITY

# Measured at Earth (1 AU), quiet Sun.
SOLAR_CONSTANT = 1361.0          # W/m²
PHOTON_FLUX_1AU = 4.0e17         # photons /cm²/s (visible and near-IR, mean ~ 2.2 eV)
NEUTRINO_FLUX_1AU = 6.5e10       # neutrinos /cm²/s (pp chain, mostly < 0.42 MeV)
WIND_DENSITY_1AU = 5.0           # protons /cm³ (electrons match them; alphas ~4%)
SEP_QUIET = 0.1                  # pfu (protons > 10 MeV /cm²/s/sr) with no event
SEP_PEAK = {"C": 1.0, "M": 80.0, "X": 3000.0}   # pfu at 1 AU, well connected

# Presentation scale (the world is compressed): how fast things move on screen.
# Stellar activity runs on a compressed clock (a star turns in minutes, a flare lasts seconds) so that it can
# be watched; the particles keep pace with that clock, crossing an astronomical unit in seconds. The values
# the scanner reports (fluxes, the wind's km/s) are the real ones.
WIND_SPEED_VIS = 0.1 * AU_PX     # m/s per 400 km/s of real wind
SEP_SPEED_VIS = 1.4 * AU_PX      # m/s: the SEP front
LIGHT_SPEED_VIS = 8.67 * AU_PX   # m/s: photon and neutrino streaks
# The drawn particles live in a space of the old map's units (an astronomical unit is 300 of them), so they
# keep the look they had there: streaks a few units long, reaching six astronomical units out.
VIS_UNIT = AU_PX / 300.0         # m per drawn heliosphere unit
HELIO_REACH = 1800.0             # drawn units past the star's surface where drawn particles fade out
HELIO_REACH_M = HELIO_REACH * VIS_UNIT


@dataclass(frozen=True)
class Activity:
    granulation: float        # contrast of the granules (0: none)
    granule_scale: float      # cells around the star (higher: finer)
    spots: int                # sunspot slots
    spot_size: float          # largest umbra radius, in star radii
    faculae: float            # brightness of faculae and the network near the limb
    flare_rate: float         # flares per minute
    corona: float             # corona and streamer brightness
    prominences: int          # prominence slots on the limb
    limb: tuple[float, float, float]    # linear limb darkening at 610, 550, 465 nm
    limb2: float              # quadratic term
    wind_kms: float           # slow (equatorial) wind speed, km/s
    fast_wind_kms: float      # fast (polar) wind, km/s
    wind_density: float       # density relative to the Sun's at the same insolation
    neutrinos: float          # neutrino output per unit of light, relative to the Sun
    rotation: float           # rad/s (game time) at the equator
    differential: float       # how much slower the poles turn (the Sun: ~0.25)


ACTIVITY: dict[str, Activity] = {
    "M": Activity(0.34, 46.0, 9, 0.13, 0.5, 1.6, 1.3, 3, (0.62, 0.72, 0.82), 0.12, 350.0, 500.0, 0.6, 1.0,
                  0.05, 0.05),
    "K": Activity(0.30, 38.0, 8, 0.10, 0.8, 0.8, 1.1, 3, (0.58, 0.68, 0.80), 0.12, 380.0, 650.0, 0.9, 1.0,
                  0.035, 0.15),
    "G": Activity(0.26, 32.0, 7, 0.08, 1.0, 0.5, 1.0, 3, (0.52, 0.60, 0.74), 0.12, 400.0, 750.0, 1.0, 1.0,
                  0.03, 0.25),
    "F": Activity(0.30, 26.0, 4, 0.05, 0.9, 0.3, 0.7, 2, (0.45, 0.52, 0.64), 0.10, 450.0, 800.0, 1.2, 1.0,
                  0.04, 0.25),
    "A": Activity(0.04, 22.0, 0, 0.0, 0.2, 0.0, 0.15, 0, (0.38, 0.44, 0.52), 0.06, 600.0, 900.0, 0.3, 1.1,
                  0.08, 0.05),
    "B": Activity(0.0, 20.0, 0, 0.0, 0.0, 0.0, 0.08, 0, (0.30, 0.34, 0.38), 0.04, 1500.0, 2000.0, 30.0, 1.3,
                  0.10, 0.0),
    "O": Activity(0.0, 18.0, 0, 0.0, 0.0, 0.0, 0.05, 0, (0.24, 0.27, 0.30), 0.03, 2200.0, 2600.0, 120.0, 1.5,
                  0.08, 0.0),
    # Evolved stars: a red giant's convection cells are a few hundredths of its radius, a red supergiant's a
    # handful across the whole disc (Schwarzschild 1975; Betelgeuse's surface in interferometry); no spots.
    "giant": Activity(0.32, 12.0, 0, 0.0, 0.3, 0.0, 0.3, 0, (0.66, 0.76, 0.86), 0.10, 40.0, 60.0, 50.0, 0.8,
                      0.01, 0.0),
    "supergiant": Activity(0.45, 3.5, 0, 0.0, 0.0, 0.0, 0.15, 0, (0.72, 0.82, 0.90), 0.06, 15.0, 30.0, 200.0, 0.8,
                           0.002, 0.0),
    "D": Activity(0.0, 18.0, 0, 0.0, 0.0, 0.0, 0.0, 0, (0.28, 0.32, 0.36), 0.03, 0.0, 0.0, 0.0, 0.0,
                  0.12, 0.0),
}


def activity(star: Any) -> Activity:
    return ACTIVITY.get(star.star_class, ACTIVITY["G"])


# Colour --------------------------------------------------------------------------------------------------------
def planck(lam_nm: float, temp: float) -> float:
    lam = lam_nm * 1e-9
    x = 1.4387769e-2 / (lam * max(temp, 100.0))
    return 1.0 / (lam ** 5 * (math.exp(min(x, 700.0)) - 1.0))


def blackbody_rgb(temp: float) -> tuple[float, float, float]:
    """Linear rgb of a blackbody at ``temp`` kelvin, white-balanced so that the Sun (5772 K) is a faintly
    warm white, as it looks from space; the brightest channel is 1."""
    sun = [planck(lam, 5772.0) for lam in (610.0, 550.0, 465.0)]
    raw = [planck(lam, temp) / s for lam, s in zip((610.0, 550.0, 465.0), sun)]
    warm = (1.0, 0.96, 0.9)  # the Sun's own tint
    rgb = [r * w for r, w in zip(raw, warm)]
    top = max(rgb)
    return (rgb[0] / top, rgb[1] / top, rgb[2] / top)


# Flares ---------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Flare:
    start: float      # game seconds
    duration: float   # seconds of the light curve's decay
    lat: float        # radians, on the star
    lon: float        # radians, in the star's rotating frame at the start
    kind: str         # C, M or X
    strength: float   # 0..1 within the class

    def light(self, t: float) -> float:
        """The flare's light curve, 0..1: a fast rise (about a tenth of the duration) and a slow decay."""
        age = t - self.start
        if age < 0 or age > self.duration * 4:
            return 0.0
        rise = self.duration * 0.1
        if age < rise:
            return (age / rise) ** 2
        return math.exp(-(age - rise) / self.duration)

    @property
    def peak(self) -> float:
        return SEP_PEAK[self.kind] * (0.3 + 0.7 * self.strength)


FLARE_BUCKET = 30.0  # seconds: the schedule is decided per bucket


def _hash(*values: int) -> float:
    """A float in [0, 1) from integers (stable across runs and platforms)."""
    h = 0x9E3779B97F4A7C15
    for v in values:
        h ^= (v + 0x632BE59BD9B4E019 + (h << 6) + (h >> 2)) & 0xFFFFFFFFFFFFFFFF
        h = (h * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        h ^= h >> 31
    return (h & 0xFFFFFFFFFFFF) / float(1 << 48)


def flares(star: Any, seed: int, t0: float, t1: float) -> list[Flare]:
    """Flares that start between game times ``t0`` and ``t1`` (or are still shining in that span)."""
    act = activity(star)
    if act.flare_rate <= 0:
        return []
    chance = min(0.95, act.flare_rate * FLARE_BUCKET / 60.0)
    out = []
    first = int(math.floor((t0 - 240.0) / FLARE_BUCKET))
    last = int(math.floor(t1 / FLARE_BUCKET))
    for b in range(first, last + 1):
        f = _bucket_flare(seed, b, chance)
        if f is None or f.start > t1 or f.start + f.duration * 4 < t0:
            continue
        out.append(f)
    return out


@functools.lru_cache(maxsize=8192)
def _bucket_flare(seed: int, b: int, chance: float) -> Flare | None:
    """The flare (if any) that bucket ``b`` of a star's schedule holds. Cached: every star in view asks for
    the last few minutes of buckets every frame."""
    if _hash(seed, b, 1) >= chance:
        return None
    start = (b + _hash(seed, b, 2)) * FLARE_BUCKET
    roll = _hash(seed, b, 3)
    kind = "X" if roll < 0.06 else "M" if roll < 0.32 else "C"
    duration = {"C": 8.0, "M": 16.0, "X": 30.0}[kind] * (0.7 + 0.6 * _hash(seed, b, 4))
    hemi = 1.0 if _hash(seed, b, 5) < 0.5 else -1.0
    lat = hemi * math.radians(8.0 + 24.0 * _hash(seed, b, 6))
    lon = _hash(seed, b, 7) * 2 * math.pi
    return Flare(start, duration, lat, lon, kind, _hash(seed, b, 8))


def brightest_flare(star: Any, seed: int, t: float) -> tuple[Flare | None, float]:
    """The flare shining most at ``t`` and its light (0..1)."""
    best, light = None, 0.0
    for f in flares(star, seed, t, t):
        lv = f.light(t) * (0.3 + 0.7 * f.strength) * {"C": 0.4, "M": 0.7, "X": 1.0}[f.kind]
        if lv > light:
            best, light = f, lv
    return best, light


def latest_flare(star: Any, seed: int, t: float) -> Flare | None:
    """The most recent flare to have gone off (its particles may still be streaming out), within the last
    few minutes."""
    started = [f for f in flares(star, seed, t - 200.0, t) if f.start <= t]
    return max(started, key=lambda f: f.start) if started else None


# Fluxes at a point ----------------------------------------------------------------------------------------------
def insolation(star: Any, distance: float) -> float:
    """Light received at ``distance`` m from the star's centre, in solar constants."""
    au = max(distance, star.radius) / AU_PX
    return STAR_LUMINOSITY.get(star.star_class, 1.0) / (au * au)


def wind_speed_kms(star: Any, latitude: float = 0.0) -> float:
    act = activity(star)
    fast = min(1.0, abs(latitude) / math.radians(35.0))
    return act.wind_kms + (act.fast_wind_kms - act.wind_kms) * fast * fast


@dataclass(frozen=True)
class Fluxes:
    """Particle and light fluxes at a point, in the units instruments use."""

    light_w: float          # W/m²
    photons: float          # /cm²/s
    neutrinos: float        # /cm²/s
    wind_kms: float         # km/s
    wind_density: float     # protons /cm³ (and as many electrons)
    wind_protons: float     # /cm²/s
    wind_electrons: float   # /cm²/s
    wind_ions: float        # alphas and heavier, /cm²/s
    sep_protons: float      # pfu (> 10 MeV)
    sep_electrons: float    # electrons > 2 MeV, /cm²/s/sr
    sep_ions: float         # heavy ions, /cm²/s/sr
    flare: str              # "X2.4" etc. while a flare shines, else ""


def flare_longitude(star: Any, flare: Flare, t: float) -> float:
    """Where the flare site is at time ``t``, as a longitude around the star in the world (radians, from
    +x towards +y in the ecliptic). ``flare.lon`` is fixed in the star's rotating frame (as the shader
    draws it); since it went off the site lags the equator by the differential rotation at its latitude. ``star`` may be a star or a class code."""
    act = ACTIVITY.get(star, ACTIVITY["G"]) if isinstance(star, str) else activity(star)
    lag = act.differential * math.sin(flare.lat) ** 2 * max(0.0, t - flare.start)
    return flare.lon + act.rotation * (t - lag)


def connection(star: Any, seed: int, flare: Flare, angle: float, distance: float, t: float) -> float:
    """How well a point at ``angle`` (radians, around the star in the ecliptic) and ``distance`` is
    connected to the flare along the Parker spiral (1: on the field line, falling off over ~35°)."""
    act = activity(star)
    v = max(1.0, WIND_SPEED_VIS * wind_speed_kms(star) / 400.0)
    footpoint = flare_longitude(star, flare, t)
    # The field line through the point is rooted where the star's surface was when that plasma left.
    rooted = angle + act.rotation * max(0.0, distance - star.radius) / v
    diff = (rooted - footpoint + math.pi) % (2 * math.pi) - math.pi
    return math.exp(-(diff / math.radians(35.0)) ** 2)


def reading(world: Any) -> tuple[Any, Fluxes] | None:
    """What the particle scanner reads at the ship: the nearest star system and its fluxes."""
    pos = world.ship.pos
    systems = world.nearby_systems()
    if not systems:
        return None
    system = min(systems, key=lambda s: s.pos.distance_squared_to(pos))
    return system, fluxes(system.star, system.seed, system.pos, pos, world.elapsed)


def fluxes(star: Any, seed: int, centre: Any, pos: Any, t: float) -> Fluxes:
    """What the particle scanner reads at ``pos`` from a star at ``centre``."""
    act = activity(star)
    dx, dy = pos.x - centre.x, pos.y - centre.y
    distance = max(math.hypot(dx, dy), star.radius)
    s = insolation(star, distance)
    wind = wind_speed_kms(star)
    au = distance / AU_PX
    density = WIND_DENSITY_1AU * act.wind_density / max(au * au, 1e-6) * (400.0 / max(wind, 1.0)) \
        if wind > 0 else 0.0
    proton_flux = density * wind * 1e5  # /cm³ × cm/s
    flare, light = brightest_flare(star, seed, t)
    sep = SEP_QUIET * min(1.0, act.flare_rate) / max(au * au, 0.05)
    label = ""
    if flare is not None:
        label = f"{flare.kind}{1 + 8.9 * flare.strength:0.1f}"
        # The SEP front reaches the point after travelling out along the field line.
        arrive = flare.start + (distance - star.radius) / SEP_SPEED_VIS
        age = t - arrive
        if age > 0:
            profile = min(1.0, age / 6.0) * math.exp(-age / (flare.duration * 3.0))
            angle = math.atan2(dy, dx)
            sep += flare.peak * profile * connection(star, seed, flare, angle, distance, t) / max(au * au, 0.05)
    return Fluxes(
        light_w=SOLAR_CONSTANT * s * (1.0 + 0.02 * light),
        photons=PHOTON_FLUX_1AU * s,
        neutrinos=NEUTRINO_FLUX_1AU * s * act.neutrinos,
        wind_kms=wind,
        wind_density=density,
        wind_protons=proton_flux,
        wind_electrons=proton_flux * 1.08,  # one per proton, plus two per alpha
        wind_ions=proton_flux * 0.045,
        sep_protons=sep,
        sep_electrons=sep * 12.0,
        sep_ions=sep * 0.012,
        flare=label,
    )
