"""Asteroid mining (SH-008): compositions, the mining laser, extraction and break-up.

* **Composition:** every asteroid has a class (carbonaceous, silicate, metallic,
  icy, radioactive or crystalline) chosen from its seed and surroundings. Icy
  rocks form beyond the frost line, and metal and crystal are rarer. An
  asteroid's ore yield grows with its area.
* **Mining laser:** a beam from the ship's nose along its heading. It hits the
  first asteroid in range (a ray cast against circles), extracts ore at a fixed
  rate, and builds heat. If it overheats it locks out until it has cooled.
* **Extraction:** whole units go straight to the cargo hold. Which resource each
  unit is comes from the composition, picked deterministically by the count
  extracted so far. With a full hold the beam keeps cutting but the ore is lost,
  and the player is warned.
* **Depletion:** an emptied asteroid breaks apart. Rocks of radius 9 px or more
  crumble into 2–3 drifting fragments that hold a little leftover ore, and
  smaller rocks shatter into dust. Fragments can be mined in turn and then
  shatter.

State that outlives sector streaming (what has been mined, which asteroids are
gone, the live fragments) is kept in :class:`MiningState`, keyed by the
asteroids' stable ids.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache

from pygame.math import Vector2

from starbound_remastered.content.asteroids import ASTEROID_CLASSES, AsteroidClassDef
from starbound_remastered.core.rng import hash_ints, rng_for, unit_float

YIELD_PER_AREA = 0.12  # ore units per px² of radius² (a 19 px rock holds ~45 units, most of a 60 t hold)
FROST_LINE_K = 170.0  # colder than this, icy asteroids dominate
BREAK_RADIUS = 9.0  # depleted rocks this big crumble into fragments
FRAGMENT_RADII = (5.0, 7.0)
FRAGMENT_SHARE = 0.2  # fraction of the parent's yield left in its fragments
FRAGMENT_DRAG = 0.25  # per second; fragments drift to a stop in the dust cloud
FRAGMENT_DESPAWN_DISTANCE = 2400.0  # fragments this far from the ship are forgotten
MAX_FRAGMENTS = 48


@dataclass(frozen=True)
class Composition:
    asteroid_class: str
    resources: tuple[tuple[str, float], ...]
    total: int  # ore units when untouched

    @property
    def definition(self) -> AsteroidClassDef:
        return ASTEROID_CLASSES[self.asteroid_class]

    def resource_at(self, seed: int, index: int) -> str:
        """The resource of the ``index``-th extracted unit (deterministic)."""
        roll = unit_float(seed, 0x0E, index) * sum(w for _, w in self.resources)
        for resource_id, weight in self.resources:
            roll -= weight
            if roll <= 0:
                return resource_id
        return self.resources[-1][0]

    def main_resources(self, count: int = 3) -> list[str]:
        return [r for r, _ in sorted(self.resources, key=lambda rw: -rw[1])[:count]]


def base_yield(radius: float) -> int:
    return max(3, round(radius * radius * YIELD_PER_AREA))


@lru_cache(maxsize=4096)
def composition_for(seed: int, radius: float, temperature: float | None) -> Composition:
    """Composition of an asteroid. ``temperature`` is the local equilibrium temperature in kelvin,
    or ``None`` in interstellar space."""
    rng = rng_for(seed, 0xA57E)
    cold = temperature is None or temperature < FROST_LINE_K
    hot = temperature is not None and temperature > 320.0
    weights = {
        "carbonaceous": 4.0,
        "silicate": 4.0 if not cold else 2.0,
        "metallic": 2.0 if not cold else 1.0,
        "icy": 0.0 if hot else (6.0 if cold else 0.8),
        "radioactive": 0.6,
        "crystalline": 0.5 if not hot else 1.0,
    }
    kinds = list(weights)
    kind = rng.choices(kinds, weights=[weights[k] for k in kinds])[0]
    definition = ASTEROID_CLASSES[kind]
    total = max(3, round(base_yield(radius) * definition.richness * rng.uniform(0.8, 1.2)))
    return Composition(kind, definition.resources, total)


# --- Targets and fragments -----------------------------------------------------------------------


@dataclass
class Fragment:
    """A piece of a broken asteroid, drifting free. Owned by :class:`MiningState`."""

    id: str
    pos: Vector2
    vel: Vector2
    radius: float
    seed: int
    composition: Composition
    rotation0: float = 0.0
    spin: float = 0.0
    base_vel: Vector2 = field(default_factory=Vector2)  # the parent's velocity; drag acts relative to it

    def rotation_at(self, time: float) -> float:
        return (self.rotation0 + self.spin * time) % (2 * math.pi)


@dataclass(frozen=True)
class MiningTarget:
    """An asteroid under (or in line of) the beam."""

    id: str
    kind: str  # "field" | "belt" | "fragment"
    pos: Vector2
    vel: Vector2
    radius: float
    seed: int
    composition: Composition
    distance: float  # along the beam to the hit point


def ray_circle(origin: Vector2, direction: Vector2, centre: Vector2, radius: float) -> float | None:
    """Distance along a unit ``direction`` to the first intersection with a circle, or ``None``.
    An origin inside the circle hits at 0."""
    to_centre = centre - origin
    proj = to_centre.dot(direction)
    closest_sq = to_centre.length_squared() - proj * proj
    r_sq = radius * radius
    if closest_sq > r_sq:
        return None
    half = math.sqrt(r_sq - closest_sq)
    if to_centre.length_squared() <= r_sq:
        return 0.0
    t = proj - half
    return t if t >= 0 else None


# --- Events ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class OreExtracted:
    resource: str
    stored: bool  # False when the hold was full
    position: Vector2


@dataclass(frozen=True)
class AsteroidDepleted:
    id: str
    position: Vector2
    radius: float
    fragments: int


@dataclass(frozen=True)
class LaserOverheated:
    pass


@dataclass(frozen=True)
class CargoFull:
    resource: str


MiningEvent = OreExtracted | AsteroidDepleted | LaserOverheated | CargoFull


# --- Laser ---------------------------------------------------------------------------------------------


@dataclass
class MiningLaser:
    """Ship-mounted mining laser. Equipment upgrades (SH-012) will swap these numbers."""

    range: float = 120.0  # px from the ship's nose
    rate: float = 3.0  # ore units per second
    heat_rate: float = 14.0  # heat per second while cutting (100 = overheated)
    idle_heat_rate: float = 4.0  # heat per second while firing at nothing
    cool_rate: float = 22.0  # heat lost per second while not firing
    resume_heat: float = 35.0  # an overheated laser unlocks below this
    heat: float = 0.0
    overheated: bool = False
    firing: bool = False
    progress: float = 0.0  # fraction of the next unit
    installed: bool = True  # False when the mining slot is empty

    def configure(self, definition, cooling_bonus: float = 0.0, rate_mult: float = 1.0,  # type: ignore[no-untyped-def]
                  heat_mult: float = 1.0) -> None:
        """Take the numbers from an installed laser item (``None`` = no laser fitted) and the focusing
        upgrade (SH-013). Heat is kept."""
        self.installed = definition is not None
        if definition is None:
            self.firing = False
            self.progress = 0.0
            return
        self.range = definition.stat("laser_range")
        self.rate = definition.stat("laser_rate") * rate_mult
        self.heat_rate = definition.stat("laser_heat") * heat_mult
        self.cool_rate = definition.stat("laser_cooling") * (1.0 + cooling_bonus)

    def __post_init__(self) -> None:
        for name in ("range", "rate", "heat_rate", "cool_rate"):
            if getattr(self, name) <= 0:
                raise ValueError(f"MiningLaser.{name} must be positive")


@dataclass
class MiningState:
    """Everything mining has changed in the universe."""

    mined: dict[str, int] = field(default_factory=dict)  # asteroid id -> units extracted
    destroyed: set[str] = field(default_factory=set)
    fragments: list[Fragment] = field(default_factory=list)
    fragments_made: int = 0
    cut: int = 0  # units cut by the ship's own laser, ever (``mined`` forgets a rock once it is gone)
    damage: dict[str, float] = field(default_factory=dict)  # asteroid id -> weapon damage taken (SH-013)

    def remaining(self, target_id: str, composition: Composition) -> int:
        return max(0, composition.total - self.mined.get(target_id, 0))

    def is_destroyed(self, target_id: str) -> bool:
        return target_id in self.destroyed

    def break_apart(self, target: MiningTarget) -> int:
        """Remove a depleted asteroid; big ones leave fragments. Returns the number of fragments."""
        self.destroyed.add(target.id)
        self.mined.pop(target.id, None)
        self.damage.pop(target.id, None)
        self.fragments = [f for f in self.fragments if f.id != target.id]
        if target.kind == "fragment" or target.radius < BREAK_RADIUS:
            return 0
        rng = rng_for(target.seed, 0xB4EA)
        count = 2 if target.radius < 15 else 3
        leftover = max(count, round(target.composition.total * FRAGMENT_SHARE))
        start = rng.uniform(0, 2 * math.pi)
        for i in range(count):
            if len(self.fragments) >= MAX_FRAGMENTS:
                self.fragments.pop(0)  # oldest first
            angle = start + i * 2 * math.pi / count + rng.uniform(-0.3, 0.3)
            out = Vector2(math.cos(angle), math.sin(angle))
            radius = FRAGMENT_RADII[1] if target.radius >= 12 and i == 0 else FRAGMENT_RADII[0]
            seed = hash_ints(target.seed, 0xF7A6, i) & 0xFFFFFFFF
            composition = Composition(target.composition.asteroid_class, target.composition.resources,
                                      max(1, leftover // count))
            self.fragments.append(Fragment(
                id=f"{target.id}:f{i}", pos=target.pos + out * target.radius * 0.5,
                vel=target.vel + out * rng.uniform(12.0, 26.0), radius=radius, seed=seed,
                composition=composition, rotation0=rng.uniform(0, 2 * math.pi), spin=rng.uniform(-1.5, 1.5),
                base_vel=Vector2(target.vel)))
            self.fragments_made += 1
        return count

    def step_fragments(self, dt: float, focus: Vector2) -> None:
        damping = math.exp(-FRAGMENT_DRAG * dt)
        for f in self.fragments:
            f.pos += f.vel * dt
            f.vel = f.base_vel + (f.vel - f.base_vel) * damping
        self.fragments = [f for f in self.fragments
                          if f.pos.distance_squared_to(focus) < FRAGMENT_DESPAWN_DISTANCE ** 2]
