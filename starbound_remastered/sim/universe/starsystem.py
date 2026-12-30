"""Star system contents (SH-005): planets, moons, asteroid belts and space stations.

Contents come from ``StarSystem.seed`` on first access and are cached on the
system object, so they are freed along with their sector.

Orbits are circular and on rails: a body's position is a pure function of
time (``Orbit.offset_at``), with Kepler periods from the real masses. Bodies need no per-step integration.

Real scale (Lunar Frontier): the layout is generated in the compressed game's units, with the same draws
as ever, and then converted (``_to_real``): real radii, orbits in AU, moons at tens of planet radii,
stations in low orbit and belt rocks gathered into fields (``sim.scale``). This makes rendering
interpolation trivial, keeps collisions exact (velocities are analytic
derivatives) and makes persistence cheap (only the clock needs saving).
"""

from __future__ import annotations

import math
import zlib
from collections.abc import Iterator
from dataclasses import dataclass, field

from pygame.math import Vector2

from starbound_remastered.core.rng import hash_ints, rng_for
from starbound_remastered.sim import scale
from starbound_remastered.sim.universe import names
from starbound_remastered.sim.universe.objects import StarSystem
from starbound_remastered.sim.universe.planets import PlanetProfile, generate_profile

TAU = 2 * math.pi

#: Nothing in a system orbits further out than this (systems are >= 2200 px apart).
SYSTEM_ORBIT_LIMIT = 1000.0
#: Gap between the star's surface and the innermost orbit's sphere of influence.
INNER_CLEARANCE = 110.0
#: Period scale: an orbit of radius r around a 1-mass star takes K * r**1.5 seconds.
PLANET_PERIOD_K = 0.046
MOON_PERIOD_K = 0.16

#: Relative stellar mass per class used by the compressed layout's periods (only their signs survive the
#: conversion: real periods come from ``scale.STAR_MASS_MSUN``).
STAR_MASS = {"M": 0.5, "K": 0.8, "G": 1.0, "F": 1.3, "A": 1.8, "B": 3.0, "O": 5.0, "D": 0.7}
#: (min, max) planet count per class.
PLANET_COUNT = {"M": (0, 4), "K": (1, 6), "G": (2, 7), "F": (1, 6), "A": (0, 5), "B": (0, 4), "O": (0, 3),
                "D": (0, 2)}

SIZE_CLASSES: dict[str, tuple[int, int, int]] = {
    # size class: (min radius, max radius, max moons)
    "small": (7, 11, 1),
    "medium": (12, 17, 2),
    "large": (18, 25, 3),
    "giant": (26, 36, 4),
}

STATION_KINDS: tuple[str, ...] = ("trade_hub", "refinery", "research", "outpost", "shipyard")
STATION_LABELS = {
    "trade_hub": "Trade hub",
    "refinery": "Refinery",
    "research": "Research station",
    "outpost": "Frontier outpost",
    "shipyard": "Shipyard",
    "mining_depot": "Vanecroft mining depot",
}
STATION_RADIUS = 9.0  # the compressed layout's station size (spacing); real hulls are scale.STATION_RADIUS
BELT_ROCK_RADII: tuple[int, ...] = (4, 5, 6, 7, 9, 12)
#: Every planet reserves a ring outside its moons where a station may orbit.
STATION_SLOT = 2 * STATION_RADIUS + 8

_ROMAN = ("I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X")
_SALT = 0x5A57


@dataclass(frozen=True)
class Orbit:
    radius: float
    period: float  # seconds per revolution; negative = clockwise on screen
    phase: float  # angle at t = 0

    def angle_at(self, t: float) -> float:
        return self.phase + TAU * t / self.period

    def offset_at(self, t: float) -> Vector2:
        a = self.angle_at(t)
        return Vector2(math.cos(a) * self.radius, math.sin(a) * self.radius)

    def velocity_at(self, t: float) -> Vector2:
        a = self.angle_at(t)
        w = TAU / self.period
        return Vector2(-math.sin(a) * self.radius * w, math.cos(a) * self.radius * w)

    @property
    def speed(self) -> float:
        return abs(TAU * self.radius / self.period)


@dataclass(eq=False)
class Body:
    """Something on an orbit around the star (``parent is None``) or around another body."""

    id: str
    name: str
    radius: float
    orbit: Orbit
    seed: int
    parent: "Body | None" = None

    def position(self, star_pos: Vector2, t: float) -> Vector2:
        base = star_pos if self.parent is None else self.parent.position(star_pos, t)
        return base + self.orbit.offset_at(t)

    def velocity(self, t: float) -> Vector2:
        base = Vector2() if self.parent is None else self.parent.velocity(t)
        return base + self.orbit.velocity_at(t)


#: Orbits closer than this to their star are tidally locked: one face to the star, like Mercury nearly is.
TIDAL_LOCK_ORBIT = 0.08 * 1.495978707e11


def rotation_period(body: Body) -> float:
    """Seconds per turn on its axis (sidereal day; negative: retrograde), like the Solar System's worlds.

    Moons are tidally locked (a day as long as their month, as the Moon's), and so are planets very close
    to their star. Gas giants spin fast (9 to 17 hours, Jupiter about 10); other planets mostly take 16 to
    40 hours (Earth 23.9, Mars 24.6), and about one in twelve turns slowly backwards like Venus (100 to 250
    days). Deterministic from the body's seed."""
    if isinstance(body, Moon) or body.parent is not None:
        return body.orbit.period
    if abs(body.orbit.radius) < TIDAL_LOCK_ORBIT:
        return body.orbit.period
    h = (body.seed * 2654435761) & 0xFFFFFFFF
    u = (h % 10007) / 10007.0
    profile = getattr(body, "profile", None)
    if profile is not None and profile.planet_type == "gaseous":
        return (9.0 + 8.0 * u) * 3600.0
    if (h >> 16) % 12 == 0:
        return -(100.0 + 150.0 * u) * 86400.0
    return (16.0 + 24.0 * u) * 3600.0


def rotation_angle(body: Body, t: float) -> float:
    """The body's turn about its axis at simulation time ``t``, in radians (0..2pi)."""
    period = rotation_period(body)
    return 0.0 if period == 0 else (TAU * ((t / period) % 1.0) + (body.seed % 628) / 100.0) % TAU


@dataclass(eq=False)
class Moon(Body):
    profile: PlanetProfile | None = None


@dataclass(eq=False)
class Planet(Body):
    index: int = 0
    size_class: str = "medium"
    moons: list[Moon] = field(default_factory=list)
    profile: PlanetProfile | None = None
    gm: float = 0.0  # gravitational parameter, m^3/s^2 (from the profile's surface gravity)

    @property
    def moon_extent(self) -> float:
        outer = self.radius
        for moon in self.moons:
            outer = max(outer, moon.orbit.radius + moon.radius)
        return outer + 6

    @property
    def station_orbit_radius(self) -> float:
        return self.moon_extent + STATION_RADIUS + 4

    @property
    def influence(self) -> float:
        """Radius of the region its moons and (possible) station occupy; nothing else orbits inside it."""
        return self.moon_extent + STATION_SLOT


@dataclass(eq=False)
class Station(Body):
    kind: str = "outpost"

    @property
    def label(self) -> str:
        return STATION_LABELS.get(self.kind, self.kind)


@dataclass(eq=False)
class BeltRock(Body):
    rotation0: float = 0.0
    spin: float = 0.0

    def rotation_at(self, t: float) -> float:
        return (self.rotation0 + self.spin * t) % TAU


@dataclass(eq=False)
class BeltField(Body):
    """A field of a belt (the miner update): the centre its rocks gather round, on the field's orbit. A place to
    pick on the map and warp to; ``radius`` is the field's reach (``scale.BELT_FIELD_RADIUS``)."""

    belt_id: str = ""
    index: int = 0


@dataclass(eq=False)
class AsteroidBelt:
    id: str
    name: str
    inner: float
    outer: float
    rocks: list[BeltRock] = field(default_factory=list)
    fields: list[BeltField] = field(default_factory=list)


@dataclass(eq=False)
class SystemContents:
    system_id: str
    planets: list[Planet] = field(default_factory=list)
    belts: list[AsteroidBelt] = field(default_factory=list)
    stations: list[Station] = field(default_factory=list)

    def moons(self) -> Iterator[Moon]:
        for planet in self.planets:
            yield from planet.moons

    @property
    def civil_stations(self) -> list[Station]:
        """The stations that aren't the mining company's depots: the ones the story, side quests, missions and
        the home port are chosen from (depots came later, and only trade with miners)."""
        return [s for s in self.stations if s.kind != "mining_depot"]

    @property
    def depots(self) -> list[Station]:
        return [s for s in self.stations if s.kind == "mining_depot"]

    def fields(self) -> Iterator[BeltField]:
        for belt in self.belts:
            yield from belt.fields

    def solid_bodies(self) -> Iterator[Body]:
        """Planets, moons and stations (belt rocks are listed separately)."""
        yield from self.planets
        yield from self.moons()
        yield from self.stations

    def outpost_worlds(self) -> frozenset[str]:
        """The ids of the worlds with outposts on the ground: every planet with a surface that has a station
        in orbit. Their lights show on the night side (the stations' crews and the people they serve are the
        only settled population in the game)."""
        return frozenset(st.parent.id for st in self.stations
                         if st.parent is not None and getattr(st.parent, "profile", None) is not None
                         and st.parent.profile.planet_type != "gaseous")

    def body_count(self) -> int:
        return len(self.planets) + sum(len(p.moons) for p in self.planets) + len(self.stations) + \
            sum(len(b.rocks) for b in self.belts)

    @property
    def extent(self) -> float:
        """Outermost radius occupied by anything in the system."""
        extent = 0.0
        for planet in self.planets:
            extent = max(extent, planet.orbit.radius + planet.influence)
        for belt in self.belts:
            extent = max(extent, belt.outer + 20)
        for station in self.stations:
            if station.parent is None:
                extent = max(extent, station.orbit.radius + station.radius)
        return extent


# --- Generation ------------------------------------------------------------------------


def _period(k: float, radius: float, mass: float, rng) -> float:  # type: ignore[no-untyped-def]
    period = k * radius ** 1.5 / math.sqrt(mass)
    return period * rng.choice((1, 1, 1, -1))  # mostly prograde (counter-clockwise on screen)


def contents_of(system: StarSystem) -> SystemContents:
    """Return (generating and caching on first use) the contents of ``system``."""
    cached = getattr(system, "_contents", None)
    if cached is None:
        cached = generate_contents(system)
        system._contents = cached  # type: ignore[attr-defined]
    return cached


def generate_contents(system: StarSystem) -> SystemContents:
    contents = _generate_legacy(system)
    _to_real(contents, system)
    _add_depots(contents)
    return contents


#: A depot rides its field's orbit this far ahead of the field's centre (clear of its rocks).
DEPOT_LEAD = 1.8 * scale.BELT_FIELD_RADIUS


def _add_depots(contents: SystemContents) -> None:
    """The Vanecroft Mining Company's depot in every belt: on its first field's orbit, a little ahead of the
    rocks. Placed after everything else, from the belt's id, so no other draw changes (old saves see the same
    systems, plus the depot)."""
    from starbound_remastered.content.company import depot_name

    for belt in contents.belts:
        if not belt.fields:
            continue
        f = belt.fields[0]
        key = zlib.crc32(f"{belt.id}:depot".encode())
        a = f.orbit.radius
        orbit = Orbit(a, f.orbit.period, f.orbit.phase + math.copysign(DEPOT_LEAD / a, f.orbit.period))
        contents.stations.append(Station(id=f"{belt.id}:depot", name=depot_name(belt.name, key),
                                         radius=scale.STATION_RADIUS, orbit=orbit, seed=key, kind="mining_depot"))


def _generate_legacy(system: StarSystem) -> SystemContents:
    """The layout in the compressed game's units (unchanged since that game: same draws, same results).
    The star's radius used for spacing is the class's old size, derived from its real one."""
    rng = rng_for(system.seed, _SALT)
    star = _LegacyStar(system.star.star_class, _legacy_star_radius(system.star))
    mass = STAR_MASS.get(star.star_class, 1.0)
    contents = SystemContents(system.id)
    direction = rng.choice((1, -1))  # planets in a system share a spin direction

    # 1. Decide planets (size, moons, whether a station orbits them) before placing orbits,
    #    because each planet's sphere of influence determines the spacing.
    lo, hi = PLANET_COUNT.get(star.star_class, (0, 4))
    wanted = rng.randint(lo, hi)
    station_total = rng.choices((0, 1, 2), weights=(0.3, 0.5, 0.2))[0]
    if star.star_class in ("O", "B", "D"):
        station_total = min(station_total, 1)

    orbit_r = star.radius + INNER_CLEARANCE
    for index in range(wanted):
        # Further out → bigger planets are more likely (simplified frost line).
        outward = min(1.0, (orbit_r - star.radius) / SYSTEM_ORBIT_LIMIT)
        size = rng.choices(list(SIZE_CLASSES),
                           weights=(1.6 - outward, 1.3, 0.5 + outward, 0.2 + 1.6 * outward))[0]
        rmin, rmax, max_moons = SIZE_CLASSES[size]
        radius = float(rng.randint(rmin, rmax))
        planet_name = f"{system.name} {_ROMAN[index] if index < len(_ROMAN) else index + 1}"
        planet = Planet(id=f"{system.id}:p{index}", name=planet_name, radius=radius,
                        orbit=Orbit(1.0, 1.0, 0.0), seed=rng.getrandbits(63), index=index, size_class=size)
        moon_r = radius + rng.uniform(10, 16)
        for m in range(rng.randint(0, max_moons)):
            moon_radius = float(rng.randint(3, 7 if size in ("large", "giant") else 5))
            moon_r += moon_radius
            planet.moons.append(Moon(
                id=f"{planet.id}:m{m}", name=f"{planet_name}{'abcd'[m]}", radius=moon_radius,
                orbit=Orbit(moon_r, _period(MOON_PERIOD_K, moon_r, 1.0, rng), rng.uniform(0, TAU)),
                seed=rng.getrandbits(63), parent=planet))
            moon_r += moon_radius + rng.uniform(8, 14)

        # Place the orbit: geometric spacing, and never overlapping a neighbour's influence.
        influence = planet.influence
        if index == 0:
            orbit_r = star.radius + INNER_CLEARANCE + influence
        else:
            prev = contents.planets[-1]
            orbit_r = max(prev.orbit.radius * rng.uniform(1.3, 1.6),
                          prev.orbit.radius + prev.influence + influence + rng.uniform(40, 90))
        if orbit_r + influence > SYSTEM_ORBIT_LIMIT:
            break
        planet.orbit = Orbit(orbit_r, direction * abs(_period(PLANET_PERIOD_K, orbit_r, mass, rng)),
                             rng.uniform(0, TAU))
        # SH-006: the world's character follows from its star, orbit and size.
        planet.profile = generate_profile(planet.seed, radius, size, star.star_class, orbit_r)
        for moon in planet.moons:
            moon.profile = generate_profile(moon.seed, moon.radius, "small", star.star_class, orbit_r,
                                            parent_size_class=size)
        contents.planets.append(planet)

    # 2. Free gaps between occupied rings: candidates for belts and star-orbiting stations.
    gaps = _free_gaps(star.radius + INNER_CLEARANCE * 0.6, contents.planets)

    if rng.random() < 0.5:
        wide = [g for g in gaps if g[1] - g[0] >= 90]
        if wide:
            g0, g1 = rng.choice(wide)
            width = min(g1 - g0 - 30, rng.uniform(60, 150))
            centre = rng.uniform(g0 + 15 + width / 2, g1 - 15 - width / 2)
            belt = AsteroidBelt(id=f"{system.id}:b0", name=f"{system.name} Belt",
                                inner=centre - width / 2, outer=centre + width / 2)
            _fill_belt(belt, rng, mass, direction)
            contents.belts.append(belt)
            gaps = [g for g in gaps if (g0, g1) != g] + [(g0, belt.inner - 5), (belt.outer + 5, g1)]

    # 3. Stations: around a planet (outside its moons) or on their own orbit round the star.
    for s in range(station_total):
        kind = rng.choice(STATION_KINDS)
        name = f"{names.word(rng, 2, 2)} {rng.choice(('Station', 'Dock', 'Hub', 'Outpost', 'Port'))}"
        candidates = [p for p in contents.planets if not any(st.parent is p for st in contents.stations)]
        if candidates and rng.random() < 0.6:
            host = rng.choice(candidates)
            r = host.station_orbit_radius
            orbit = Orbit(r, _period(MOON_PERIOD_K, r, 1.0, rng), rng.uniform(0, TAU))
            contents.stations.append(Station(id=f"{system.id}:st{s}", name=name, radius=STATION_RADIUS,
                                             orbit=orbit, seed=rng.getrandbits(63), parent=host, kind=kind))
            continue
        roomy = [g for g in gaps if g[1] - g[0] >= 2 * STATION_RADIUS + 30]
        if not roomy:
            continue
        g0, g1 = rng.choice(roomy)
        r = (g0 + g1) / 2
        contents.stations.append(Station(
            id=f"{system.id}:st{s}", name=name, radius=STATION_RADIUS,
            orbit=Orbit(r, direction * abs(_period(PLANET_PERIOD_K, r, mass, rng)), rng.uniform(0, TAU)),
            seed=rng.getrandbits(63), kind=kind))
        gaps = [g for g in gaps if (g0, g1) != g] + [(g0, r - STATION_RADIUS - 15), (r + STATION_RADIUS + 15, g1)]
    return contents


@dataclass(frozen=True)
class _LegacyStar:
    star_class: str
    radius: float


def _legacy_star_radius(star) -> float:  # type: ignore[no-untyped-def]
    """The compressed generator's radius for a star (inverts ``scale.star_radius``, rounding to its integer draw)."""
    from starbound_remastered.sim.universe.objects import STAR_CLASS_BY_CODE

    info = STAR_CLASS_BY_CODE[star.star_class]
    lo, hi = info.radius_range
    rlo, rhi = scale.STAR_RADIUS_RSUN.get(star.star_class, (0.9, 1.1))
    rsun = star.radius / scale.SOLAR_RADIUS
    f = 0.0 if rhi <= rlo else (rsun - rlo) / (rhi - rlo)
    return float(round(lo + min(1.0, max(0.0, f)) * (hi - lo)))


def _real_period(legacy_period: float, radius: float, gm: float) -> float:
    """A Kepler period for ``radius`` around ``gm``, turning the way the compressed layout's orbit turned."""
    return math.copysign(scale.kepler_period(radius, gm), legacy_period)


def _to_real(contents: SystemContents, system: StarSystem) -> None:
    """Convert a compressed layout to real sizes, distances and periods, in place."""
    star_class = system.star.star_class
    gm_star = scale.star_gm(star_class)
    for planet in contents.planets:
        legacy_r = planet.radius
        rmin, rmax, _ = SIZE_CLASSES[planet.size_class]
        planet.radius = scale.planet_radius(planet.size_class, legacy_r, (rmin, rmax))
        a = scale.orbit_radius(planet.orbit.radius)
        planet.orbit = Orbit(a, _real_period(planet.orbit.period, a, gm_star), planet.orbit.phase)
        gm_planet = scale.body_gm(planet.profile.gravity if planet.profile is not None else 1.0, planet.radius)
        for moon in planet.moons:
            legacy_moon_r = moon.radius
            moon.radius = scale.moon_radius(legacy_moon_r, planet.radius)
            am = scale.moon_orbit(planet.radius, legacy_r, moon.orbit.radius)
            moon.orbit = Orbit(am, _real_period(moon.orbit.period, am, gm_planet), moon.orbit.phase)
        planet.gm = gm_planet
    for station in contents.stations:
        station.radius = scale.STATION_RADIUS
        host = station.parent
        if host is not None:
            band = (hash_ints(station.seed, 0xA17) & 0xFFFF) / 65535.0
            altitude = scale.station_altitude(band, host.radius)
            r = host.radius + altitude
            station.orbit = Orbit(r, _real_period(station.orbit.period, r, getattr(host, "gm", gm_star)),
                                  station.orbit.phase)
        else:
            a = scale.orbit_radius(station.orbit.radius)
            station.orbit = Orbit(a, _real_period(station.orbit.period, a, gm_star), station.orbit.phase)
    for belt in contents.belts:
        _belt_to_real(belt, gm_star)


def _belt_to_real(belt: AsteroidBelt, gm_star: float) -> None:
    """A belt's rocks gather into fields (clusters ``BELT_FIELD_RADIUS`` across) on orbits through the belt.
    Each rock keeps its own draws: its old radial place and phase become its offset inside its field. The
    rocks of a field share its period, so a field holds together for any length of game time."""
    legacy_inner, legacy_outer = belt.inner, belt.outer
    belt.inner, belt.outer = scale.orbit_radius(legacy_inner), scale.orbit_radius(legacy_outer)
    rocks = belt.rocks
    if not rocks:
        return
    fields = max(1, math.ceil(len(rocks) / scale.BELT_ROCKS_PER_FIELD))
    half = max(1.0, (legacy_outer - legacy_inner) / 2)
    mid = (legacy_inner + legacy_outer) / 2
    centres = []
    for k in range(fields):
        h = hash_ints(zlib.crc32(belt.id.encode()), k)
        frac = ((h >> 8) & 0xFFFF) / 65535.0
        a = belt.inner + (belt.outer - belt.inner) * (0.2 + 0.6 * frac)
        phase = ((h >> 24) & 0xFFFF) / 65535.0 * TAU
        centres.append((a, phase))
    belt.fields = [BeltField(id=f"{belt.id}:f{k}", name=f"{belt.name.removesuffix(' Belt')} Field {_ROMAN[k % len(_ROMAN)]}",
                             radius=scale.BELT_FIELD_RADIUS,
                             orbit=Orbit(a, _real_period(rocks[k % len(rocks)].orbit.period, a, gm_star), phase),
                             seed=hash_ints(zlib.crc32(belt.id.encode()), k, 0xF1E), belt_id=belt.id, index=k)
                   for k, (a, phase) in enumerate(centres)]
    for i, rock in enumerate(rocks):
        a, phase = centres[i % fields]
        radial = (rock.orbit.radius - mid) / half * scale.BELT_FIELD_RADIUS
        along = (rock.orbit.phase / TAU - 0.5) * 2.0 * scale.BELT_FIELD_RADIUS
        r = a + radial
        period = _real_period(rock.orbit.period, a, gm_star)
        rock.orbit = Orbit(r, period, phase + along / a)


def _free_gaps(inner: float, planets: list[Planet]) -> list[tuple[float, float]]:
    """Radial ranges ``(start, end)`` not used by any planet's sphere of influence."""
    gaps: list[tuple[float, float]] = []
    edge = inner
    for planet in planets:
        start = planet.orbit.radius - planet.influence - 30
        if start > edge:
            gaps.append((edge, start))
        edge = planet.orbit.radius + planet.influence + 30
    if SYSTEM_ORBIT_LIMIT - 10 > edge:
        gaps.append((edge, SYSTEM_ORBIT_LIMIT - 10))
    return gaps


def _fill_belt(belt: AsteroidBelt, rng, mass: float, direction: int) -> None:  # type: ignore[no-untyped-def]
    mid = (belt.inner + belt.outer) / 2
    count = min(220, int(TAU * mid * (belt.outer - belt.inner) / 1800))
    for i in range(count):
        radius = float(rng.choice(BELT_ROCK_RADII + (5,)))  # 5 px rocks are twice as common
        r = rng.uniform(belt.inner + radius, belt.outer - radius)
        belt.rocks.append(BeltRock(
            id=f"{belt.id}:r{i}", name="", radius=radius,
            orbit=Orbit(r, direction * PLANET_PERIOD_K * r ** 1.5 / math.sqrt(mass), rng.uniform(0, TAU)),
            seed=rng.getrandbits(32), rotation0=rng.uniform(0, TAU), spin=rng.uniform(-0.8, 0.8)))
