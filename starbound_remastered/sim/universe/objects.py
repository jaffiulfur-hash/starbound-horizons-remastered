"""Data types for generated space objects. These hold simulation data only, with no rendering.

Colours are palette *names* (strings) so the simulation never depends on the
renderer; the renderer resolves them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from pygame.math import Vector2


@dataclass(frozen=True)
class SectorCoord:
    galaxy: int
    x: int
    y: int

    def neighbours(self, radius: int) -> list["SectorCoord"]:
        """All coordinates within a Chebyshev ``radius``, nearest first."""
        coords = [SectorCoord(self.galaxy, self.x + dx, self.y + dy)
                  for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1)]
        coords.sort(key=lambda c: (max(abs(c.x - self.x), abs(c.y - self.y)), abs(c.x - self.x) + abs(c.y - self.y)))
        return coords

    def distance(self, other: "SectorCoord") -> int:
        """Chebyshev distance in sectors (``inf``-like large value across galaxies)."""
        if other.galaxy != self.galaxy:
            return 1 << 30
        return max(abs(other.x - self.x), abs(other.y - self.y))

    def label(self) -> str:
        return f"{self.x:+d}:{self.y:+d}"


@dataclass(frozen=True)
class StarClass:
    code: str
    label: str
    color: str  # palette name
    glow: str  # palette name
    radius_range: tuple[int, int]
    temperature_range: tuple[int, int]  # kelvin
    weight: float  # relative frequency


#: Simplified stellar classes, from most to least common.
STAR_CLASSES: tuple[StarClass, ...] = (
    StarClass("M", "Red dwarf", "red", "crimson", (20, 30), (2400, 3700), 0.38),
    StarClass("K", "Orange dwarf", "orange", "amber", (28, 38), (3700, 5200), 0.22),
    StarClass("G", "Yellow dwarf", "gold", "amber", (34, 44), (5200, 6000), 0.15),
    StarClass("F", "Yellow-white star", "pale_yellow", "gold", (38, 50), (6000, 7500), 0.10),
    StarClass("A", "White star", "white", "silver", (44, 58), (7500, 10000), 0.06),
    StarClass("B", "Blue-white giant", "ice", "cyan", (54, 70), (10000, 30000), 0.03),
    StarClass("O", "Blue supergiant", "sky", "sky", (68, 88), (30000, 50000), 0.01),
    StarClass("D", "White dwarf", "silver", "slate", (10, 14), (8000, 40000), 0.05),
)
STAR_CLASS_BY_CODE = {c.code: c for c in STAR_CLASSES}


@dataclass(frozen=True)
class Star:
    star_class: str  # code into STAR_CLASSES
    radius: float
    temperature: int

    @property
    def info(self) -> StarClass:
        return STAR_CLASS_BY_CODE[self.star_class]


@dataclass
class StarSystem:
    """A star system's identity and location.

    The planets, moons and stations inside it come from ``seed`` (SH-005).
    """

    id: str
    name: str
    pos: Vector2
    star: Star
    seed: int
    #: Absolute (galaxy-scale) position, set when ``pos`` has been made local to a world's floating origin.
    gpos: Vector2 | None = field(default=None, compare=False, repr=False)

    @property
    def galactic(self) -> Vector2:
        """Where the system is in the galaxy (absolute metres), local copy or not."""
        return self.gpos if self.gpos is not None else self.pos


POI_KINDS: tuple[str, ...] = (
    "asteroid_field", "derelict", "anomaly", "nebula_pocket", "comet", "rogue_planet", "signal",
)
POI_LABELS: dict[str, str] = {
    "asteroid_field": "Asteroid field",
    "derelict": "Derelict wreck",
    "anomaly": "Spatial anomaly",
    "nebula_pocket": "Gas pocket",
    "comet": "Comet",
    "rogue_planet": "Rogue planet",
    "signal": "Unknown signal",
}
#: Kinds whose body is solid for collision purposes (radius = the solid body).
SOLID_POI_KINDS = frozenset({"rogue_planet", "derelict", "comet"})


@dataclass
class PointOfInterest:
    id: str
    kind: str
    name: str
    pos: Vector2
    radius: float  # visual/interaction radius
    seed: int
    gpos: Vector2 | None = field(default=None, compare=False, repr=False)  # as StarSystem.gpos

    @property
    def galactic(self) -> Vector2:
        return self.gpos if self.gpos is not None else self.pos

    @property
    def solid(self) -> bool:
        return self.kind in SOLID_POI_KINDS

    @property
    def label(self) -> str:
        return POI_LABELS.get(self.kind, self.kind)


@dataclass
class Asteroid:
    """A static, spinning rock. Its rotation is a pure function of time, so it needs no per-step update."""

    pos: Vector2
    radius: float
    seed: int
    rotation0: float = 0.0
    spin: float = 0.0  # rad/s
    parent: str = ""  # id of the asteroid field it belongs to
    id: str = ""  # stable id, used to remember mining (SH-008)
    #: Offset from its field's centre (metres): positions are rebuilt from it, exactly, around any origin.
    rel: Vector2 = field(default_factory=Vector2)

    def rotation_at(self, time: float) -> float:
        return (self.rotation0 + self.spin * time) % (2 * math.pi)


@dataclass
class Sector:
    coord: SectorCoord
    density: float
    systems: list[StarSystem] = field(default_factory=list)
    pois: list[PointOfInterest] = field(default_factory=list)
    asteroids: list[Asteroid] = field(default_factory=list)

    def obstacles(self, skip: set[str] | frozenset[str] = frozenset()) -> list[tuple[Vector2, float]]:
        """Every solid circle in the sector as ``(centre, radius)``; asteroids whose id is in ``skip``
        (mined away) are left out."""
        solids = [(s.pos, s.star.radius) for s in self.systems]
        solids += [(p.pos, p.radius) for p in self.pois if p.solid]
        solids += [(a.pos, a.radius) for a in self.asteroids if a.id not in skip]
        return solids

    def object_count(self) -> int:
        return len(self.systems) + len(self.pois) + len(self.asteroids)
