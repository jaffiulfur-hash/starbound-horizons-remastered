"""Deterministic sector generation.

``generate_sector`` is a pure function of ``(universe seed, galaxy, x, y)``.

Real scale (Lunar Frontier): placement still runs in the compressed game's units (``LEGACY_*``), so every
random draw and every rejection happens exactly as before and ids, names and layouts are unchanged; the
results are then converted to metres (``sim.scale``). Positions are absolute galaxy coordinates in metres,
quantised at the float64 resolution of their size (about a kilometre at the rim); the simulation works
in local coordinates around a floating origin (``SpaceWorld.origin``).
Generating sectors in any order, or regenerating one after it was unloaded,
always gives identical contents. This is what lets the game keep only nearby
sectors in memory.
"""

from __future__ import annotations

import math
import random

from pygame.math import Vector2

from starbound_remastered.core.rng import rng_for
from starbound_remastered.sim import scale
from starbound_remastered.sim.universe import names
from starbound_remastered.sim.universe.galaxy import Galaxy, Universe
from starbound_remastered.sim.universe.objects import (
    STAR_CLASSES,
    Asteroid,
    PointOfInterest,
    Sector,
    SectorCoord,
    Star,
    StarSystem,
)

SECTOR_SIZE = scale.SECTOR_SIZE  # metres per sector edge (10 light-years)
# Placement rules, in the compressed game's units (see the module docstring).
LEGACY_SECTOR = scale.LEGACY_SECTOR
SYSTEM_MARGIN = 1100  # systems keep this far from sector edges (so cross-sector gaps >= SPACING)...
SYSTEM_SPACING = 2200  # ...and this far from each other, so every system has room for orbits
SYSTEM_CLEARANCE = 1100  # points of interest stay at least this far from a system's star
MAX_SYSTEMS_PER_SECTOR = 3
MAX_POIS_PER_SECTOR = 4
POI_MARGIN = 350

_SECTOR_SALT = 0x5EC7


def sector_of(x: float, y: float, galaxy: int = 0) -> SectorCoord:
    return SectorCoord(galaxy, math.floor(x / SECTOR_SIZE), math.floor(y / SECTOR_SIZE))


def sector_origin(coord: SectorCoord) -> Vector2:
    return Vector2(coord.x * SECTOR_SIZE, coord.y * SECTOR_SIZE)


def _weighted_star_class(rng: random.Random, density: float) -> str:
    # Dense regions (galactic cores and arms) favour young, hot, massive stars slightly.
    weights = [c.weight * (1.0 + density * (1.5 if c.code in "OBA" else 0.0)) for c in STAR_CLASSES]
    return rng.choices([c.code for c in STAR_CLASSES], weights=weights)[0]


def _count(rng: random.Random, expected: float, maximum: int) -> int:
    """Integer count with the given expectation (floor plus a Bernoulli remainder)."""
    base = int(expected)
    return min(maximum, base + (1 if rng.random() < expected - base else 0))


def _poi_kind(rng: random.Random, density: float) -> str:
    # Fields and gas pockets favour populated regions; anomalies, rogues and signals the deep void.
    weights = {
        "asteroid_field": 3.0 + 2.0 * density,
        "nebula_pocket": 1.0 + 2.0 * density,
        "derelict": 1.2,
        "comet": 1.0,
        "anomaly": 0.6 + 1.2 * (1.0 - density),
        "rogue_planet": 0.5 + 1.0 * (1.0 - density),
        "signal": 0.5 + 0.8 * (1.0 - density),
    }
    kinds = list(weights)
    return rng.choices(kinds, weights=[weights[k] for k in kinds])[0]


_POI_RADIUS: dict[str, tuple[int, int]] = {
    "asteroid_field": (160, 320),
    "derelict": (8, 12),
    "anomaly": (24, 48),
    "nebula_pocket": (120, 240),
    "comet": (5, 8),
    "rogue_planet": (26, 52),
    "signal": (6, 6),
}


def generate_sector(galaxy: Galaxy, sx: int, sy: int) -> Sector:
    coord = SectorCoord(galaxy.index, sx, sy)
    rng = rng_for(galaxy.universe_seed, _SECTOR_SALT, galaxy.index, sx, sy)
    density = galaxy.density(sx, sy)
    origin = sector_origin(coord)
    sector = Sector(coord=coord, density=density)

    def place(offset: Vector2) -> Vector2:
        """A position in the old sector's units -> metres in the galaxy."""
        return Vector2(origin.x + scale.sector_offset(offset.x), origin.y + scale.sector_offset(offset.y))

    # --- Star systems ---------------------------------------------------------
    n_systems = _count(rng, density * 2.4, MAX_SYSTEMS_PER_SECTOR)
    span = LEGACY_SECTOR - 2 * SYSTEM_MARGIN
    placed: list[Vector2] = []  # system offsets, old units
    for index in range(n_systems):
        for _attempt in range(12):
            offset = Vector2(SYSTEM_MARGIN + rng.random() * span, SYSTEM_MARGIN + rng.random() * span)
            if all(offset.distance_to(o) >= SYSTEM_SPACING for o in placed):
                break
        else:
            continue
        code = _weighted_star_class(rng, density)
        info = next(c for c in STAR_CLASSES if c.code == code)
        legacy_radius = float(rng.randint(*info.radius_range))
        star = Star(code, scale.star_radius(code, legacy_radius, info.radius_range),
                    rng.randint(*info.temperature_range))
        placed.append(offset)
        sector.systems.append(StarSystem(
            id=f"g{galaxy.index}:{sx}:{sy}:s{index}",
            name=names.system_name(rng),
            pos=place(offset),
            star=star,
            seed=rng.getrandbits(63),
        ))

    # --- Points of interest ---------------------------------------------------
    n_pois = _count(rng, 0.6 + density * 1.6, MAX_POIS_PER_SECTOR)
    poi_spots: list[tuple[Vector2, float]] = []  # (offset, radius) in old units
    for index in range(n_pois):
        kind = _poi_kind(rng, density)
        legacy_radius = float(rng.randint(*_POI_RADIUS[kind]))
        margin = POI_MARGIN + legacy_radius
        for _attempt in range(16):
            offset = Vector2(margin + rng.random() * (LEGACY_SECTOR - 2 * margin),
                             margin + rng.random() * (LEGACY_SECTOR - 2 * margin))
            clear_of_systems = all(offset.distance_to(o) >= SYSTEM_CLEARANCE + legacy_radius for o in placed)
            clear_of_pois = all(offset.distance_to(o) >= r + legacy_radius + 200 for o, r in poi_spots)
            if clear_of_systems and clear_of_pois:
                break
        else:
            continue
        poi_spots.append((offset, legacy_radius))
        poi = PointOfInterest(
            id=f"g{galaxy.index}:{sx}:{sy}:p{index}",
            kind=kind,
            name=names.poi_name(rng, kind),
            pos=place(offset),
            radius=scale.poi_radius(kind, legacy_radius, _POI_RADIUS[kind]),
            seed=rng.getrandbits(63),
        )
        sector.pois.append(poi)
        if kind == "asteroid_field":
            sector.asteroids.extend(_generate_field(poi, legacy_radius))
    return sector


def _generate_field(poi: PointOfInterest, legacy_radius: float) -> list[Asteroid]:
    """Rocks scattered through a field, denser towards its centre. Laid out in the old units (the same
    draws as ever), then spread to the field's real size; the rocks keep their sizes (metres)."""
    rng = rng_for(poi.seed, 0xF1E1D)
    rocks: list[Asteroid] = []
    offsets: list[Vector2] = []
    spread = poi.radius / legacy_radius
    target = int(legacy_radius / 9)
    for _ in range(target * 4):
        if len(rocks) >= target:
            break
        r = legacy_radius * (rng.random() ** 0.7)
        theta = rng.uniform(0, 2 * math.pi)
        offset = Vector2(math.cos(theta) * r, math.sin(theta) * r)
        radius = float(rng.choice((5, 5, 7, 7, 9, 12, 15, 19)))
        if any(offset.distance_to(o) < radius + rock.radius + 10 for o, rock in zip(offsets, rocks)):
            continue
        offsets.append(offset)
        rel = offset * spread
        rocks.append(Asteroid(pos=poi.pos + rel, radius=radius, seed=rng.getrandbits(32),
                              rotation0=rng.uniform(0, 2 * math.pi), spin=rng.uniform(-0.6, 0.6), parent=poi.id,
                              id=f"{poi.id}:a{len(rocks)}", rel=rel))
    return rocks


def find_home_system(universe: Universe, galaxy_index: int = 0, max_rings: int = 24) -> StarSystem | None:
    """Pick a deterministic starting system: a calm G/K/F star with a space station.

    Searches outward ring by ring from a seed-dependent sector part-way along the arms.
    Falls back to any G/K/F star, then to any star.
    """
    from starbound_remastered.sim.universe.starsystem import contents_of

    galaxy = universe.galaxy(galaxy_index)
    rng = rng_for(universe.seed, 0x403E, galaxy_index)
    angle = rng.uniform(0, 2 * math.pi)
    distance = galaxy.radius * 0.45
    start = SectorCoord(galaxy_index, round(math.cos(angle) * distance), round(math.sin(angle) * distance))
    calm: StarSystem | None = None
    fallback: StarSystem | None = None
    for ring in range(max_rings + 1):
        for coord in _ring(start, ring):
            for system in generate_sector(galaxy, coord.x, coord.y).systems:
                if system.star.star_class in ("G", "K", "F"):
                    if contents_of(system).civil_stations:
                        return system
                    calm = calm or system
                fallback = fallback or system
    return calm or fallback


def _ring(center: SectorCoord, radius: int) -> list[SectorCoord]:
    if radius == 0:
        return [center]
    return [c for c in center.neighbours(radius) if center.distance(c) == radius]
