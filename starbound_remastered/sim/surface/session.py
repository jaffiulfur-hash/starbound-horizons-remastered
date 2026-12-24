"""Surface exploration simulation (SH-007): the explorer, hazards, samples and discoveries.

Contains no rendering. The scene feeds in controls, reads the state and reacts
to the returned events.

Hazards:

* **Ambient** hazards from the world profile (heat, cold, radiation, corrosive or
  toxic air, pressure) drain *suit integrity* at a rate scaled by their
  severity. Standing near the landed ship recharges it.
* **Local** hazards: lava tiles burn; vents erupt on fixed, deterministic cycles.
* **Events:** storms (wind pushes the explorer and drain rises) and tremors
  (a jolt that can hurt explorers standing next to rock) on cycles driven by
  the profile's storm and seismic severities.

At 0 suit integrity the explorer is recalled to the ship and loses the
samples being carried.

Walking and running follow the physics of legged locomotion (one world unit is
``METRES_PER_UNIT`` metres; the explorer is about 1.8 m tall, legs ``LEG_LENGTH`` long):

* **Gait by Froude number** (Fr = v² / g·L, the ratio that decides how a legged animal moves on any
  world): walking below Fr 0.5, running above it; under ``LOPE_GRAVITY`` running becomes the lunar lope,
  a train of low ballistic hops (the scene launches them: ``SurfaceSession.lope_hop``).
* **Speed by gravity:** in low gravity a stride can only push as hard as gravity holds the foot down, so
  top speed falls as √g (running caps at Fr ``RUN_FROUDE``, a sprint at ``SPRINT_FROUDE``: about 2 m/s
  on the Moon, as the Apollo crews found); in high gravity the legs carry more weight and speed falls as
  1/√g.
* **Traction:** acceleration and braking are limited by the legs (``LEG_ACCEL``) and by friction:
  μ·g, where μ comes from the ground (ice is slippery, low gravity gives little grip). In the air there is
  none but the suit's small thrusters (``AIR_GRIP``): momentum carries the explorer.
* **Slopes** slow the climb (each 10% grade costs about a quarter of the pace) and steep descents.
* **Stamina:** sprinting tires the explorer (faster on heavy worlds); it comes back walking or standing.
* **Load:** what is carried slows the explorer a little.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from pygame.math import Vector2

from starbound_remastered.core.rng import unit_float
from starbound_remastered.sim.surface.generator import SampleNode, Structure, SurfaceMap
from starbound_remastered.sim.surface.tiles import TILE_INFO, TILE_SIZE, Tile
from starbound_remastered.sim.universe.planets import PlanetProfile

SUIT_MAX = 100.0
SUIT_LOW = 35.0
SUIT_CRITICAL = 15.0
METRES_PER_UNIT = 0.3  # the explorer is 6 units (1.8 m) tall
G0 = 9.80665
LEG_LENGTH = 0.9  # m
WALK_SPEED = 1.5  # m/s, a suited walk at 1 g
RUN_SPEED = 3.8   # m/s, a suited run
SPRINT_SPEED = 6.5
RUN_FROUDE = 3.0  # running can't push past this Froude number (traction under the stance foot)
SPRINT_FROUDE = 5.0
WALK_FROUDE = 0.5  # walk-run transition
LOPE_GRAVITY = 0.45  # g: below this, running is a lope of low hops
LEG_ACCEL = 3.6  # m/s²: what suited legs can add or take away per second on good footing
AIR_GRIP = 0.06  # share of the usual traction the suit's thrusters give in the air
STAMINA_SPRINT = 1.0 / 14.0  # stamina spent per second of sprinting at 1 g
STAMINA_RECOVER = 1.0 / 18.0  # regained per second when not sprinting (twice that standing)
STAMINA_RESUME = 0.3  # a spent explorer may sprint again from here
SAMPLE_KG = 0.6
BODY_KG = 125.0  # explorer and suit
BASE_SPEED = RUN_SPEED / METRES_PER_UNIT  # units/s: the run on flat ground at 1 g
EXPLORER_HALF = 3.0  # half-size of the explorer's collision box, px
SHIP_RANGE = 22.0  # px from the pad centre: recharge zone and boarding range
INTERACT_RANGE = 12.0  # px from a structure's footprint
PICKUP_RANGE = 6.0  # px from a sample node's centre
RECHARGE_RATE = 25.0  # suit points per second near the ship
AMBIENT_RATES = {  # suit points per second at severity 1.0
    "extreme_heat": 2.0, "extreme_cold": 1.6, "radiation": 1.4, "corrosive_atmosphere": 2.2,
    "toxic_atmosphere": 0.4, "crushing_pressure": 1.5,
}
VENT_RADIUS = 14.0
VENT_DAMAGE = 22.0
VENT_ACTIVE_SECONDS = 1.2
STORM_DRAIN = 0.8
QUAKE_SECONDS = 1.5
QUAKE_DAMAGE = 6.0


@dataclass
class SurfaceControls:
    up: bool = False
    down: bool = False
    left: bool = False
    right: bool = False
    #: Optional: a walking direction on the map (length up to 1), e.g. the keys turned by the camera's
    #: heading. When given it replaces the four map-aligned keys.
    move: Vector2 | None = None
    speed: float = 1.0  # walking speed multiplier (sprinting)
    grip: float = 1.0  # how quickly the walking speed is reached (reduced in the air)
    sprint: bool = False  # sprinting (the speed multiplier is then ignored: the gait decides)
    grade: float = 0.0  # the ground's rise along the walking direction (rise over run)

    def direction(self) -> Vector2:
        if self.move is not None:
            d = Vector2(self.move)
            return d.normalize() if d.length_squared() > 1.0 else d
        d = Vector2((1 if self.right else 0) - (1 if self.left else 0), (1 if self.down else 0) - (1 if self.up else 0))
        return d.normalize() if d.length_squared() else d


# --- Events ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SampleCollected:
    node: SampleNode


@dataclass(frozen=True)
class StructureDiscovered:
    structure: Structure


@dataclass(frozen=True)
class SuitWarning:
    level: str  # "low" | "critical"


@dataclass(frozen=True)
class Incapacitated:
    lost: dict[str, int]


@dataclass(frozen=True)
class Tremor:
    damaged: bool


@dataclass(frozen=True)
class StormChanged:
    active: bool


@dataclass(frozen=True)
class TakeoffRequested:
    pass


@dataclass(frozen=True)
class Message:
    text: str


SurfaceEvent = (SampleCollected | StructureDiscovered | SuitWarning | Incapacitated | Tremor | StormChanged
                | TakeoffRequested | Message)


# --- Explorer ----------------------------------------------------------------------------------


@dataclass
class Explorer:
    pos: Vector2
    vel: Vector2 = field(default_factory=Vector2)
    prev_pos: Vector2 = field(default_factory=Vector2)
    facing: Vector2 = field(default_factory=lambda: Vector2(0, 1))
    suit: float = SUIT_MAX
    carried: dict[str, int] = field(default_factory=dict)
    stamina: float = 1.0
    winded: bool = False  # spent: no sprinting until the stamina is back to STAMINA_RESUME
    gait: str = "stand"  # stand | walk | run | lope | sprint | slide | air

    def __post_init__(self) -> None:
        self.prev_pos = Vector2(self.pos)

    @property
    def speed_ms(self) -> float:
        return self.vel.length() * METRES_PER_UNIT

    @property
    def moving(self) -> bool:
        return self.vel.length_squared() > 4.0


def gravity_factor(gravity: float) -> float:
    """Running speed on a world relative to 1 g: traction-limited (√g, by the Froude cap) in low gravity,
    weight-limited (1/√g) in high gravity."""
    return gait_speed(gravity, False) / RUN_SPEED


def gait_speed(gravity: float, sprint: bool) -> float:
    """The speed (m/s) a suited explorer runs or sprints at on flat, firm ground."""
    g = max(gravity, 0.05)
    base = SPRINT_SPEED if sprint else RUN_SPEED
    cap = math.sqrt((SPRINT_FROUDE if sprint else RUN_FROUDE) * g * G0 * LEG_LENGTH)
    if g > 1.0:
        base /= math.sqrt(g)
    return min(base, cap)


def walk_speed(gravity: float) -> float:
    """A comfortable walk (m/s): just under the walk-run transition, and never faster than WALK_SPEED."""
    return min(WALK_SPEED, 0.9 * math.sqrt(WALK_FROUDE * max(gravity, 0.05) * G0 * LEG_LENGTH))


def froude(speed: float, gravity: float) -> float:
    return speed * speed / (max(gravity, 0.05) * G0 * LEG_LENGTH)


def friction_coefficient(tile_friction: float) -> float:
    """The ground's friction coefficient μ from a tile's friction rating (10: firm rock, ~0.7; ice: ~0.08)."""
    return max(0.05, min(0.9, tile_friction * 0.07))


def slope_factor(grade: float) -> float:
    """Pace on a slope relative to the flat: climbing costs a lot, a gentle descent helps a little, a steep
    one has to be taken carefully."""
    if grade > 0:
        return 1.0 / (1.0 + 2.6 * grade)
    down = -grade
    if down < 0.12:
        return 1.0 + 0.8 * down
    return max(0.45, 1.096 - 1.6 * (down - 0.12))


class SurfaceSession:
    def __init__(self, surface: SurfaceMap, profile: PlanetProfile, seed: int,
                 collected: set[str] | None = None, discovered: set[str] | None = None) -> None:
        self.map = surface
        self.profile = profile
        self.seed = seed & 0xFFFFFFFF
        # Shared with the caller (the world's record for this region), so progress persists.
        self.collected: set[str] = collected if collected is not None else set()
        self.discovered: set[str] = discovered if discovered is not None else set()
        px, py = surface.pad_px()
        self.spawn = Vector2(px, py + SHIP_RANGE - 6)
        self.explorer = Explorer(pos=Vector2(self.spawn))
        self.time = 0.0
        self.storm_active = False
        self.wind = Vector2()
        self.quake_active = False
        self._quake_index = -1
        self._warned = ""

    # Queries -----------------------------------------------------------------
    @property
    def ship_pos(self) -> Vector2:
        return Vector2(self.map.pad_px())

    def near_ship(self) -> bool:
        return self.explorer.pos.distance_to(self.ship_pos) <= SHIP_RANGE

    def nearby_structure(self) -> Structure | None:
        """Closest structure whose footprint is within reach."""
        pos = self.explorer.pos
        for s in self.map.structures:
            rect_x, rect_y = s.x * TILE_SIZE, s.y * TILE_SIZE
            dx = max(rect_x - pos.x, 0.0, pos.x - (rect_x + s.w * TILE_SIZE))
            dy = max(rect_y - pos.y, 0.0, pos.y - (rect_y + s.h * TILE_SIZE))
            if math.hypot(dx, dy) <= INTERACT_RANGE:
                return s
        return None

    def remaining_nodes(self) -> list[SampleNode]:
        return [n for n in self.map.nodes if n.id not in self.collected]

    def tile_under(self) -> Tile:
        return self.map.tile(int(self.explorer.pos.x // TILE_SIZE), int(self.explorer.pos.y // TILE_SIZE))

    def ambient_drain(self) -> float:
        """Suit drain per second from the world's ambient hazards (before local hazards)."""
        drain = sum(AMBIENT_RATES.get(h.kind, 0.0) * h.severity for h in self.profile.hazards)
        if self.storm_active:
            drain += STORM_DRAIN * self.profile.hazard("storms")
        return drain

    def vent_active(self, index: int) -> bool:
        """Vents erupt on a deterministic cycle; heavy volcanism makes eruptions more frequent."""
        period = (5.0 + 6.0 * unit_float(self.seed, 0x7E47, index)) * (1.0 - 0.4 * self.profile.hazard("volcanic_activity"))
        phase = unit_float(self.seed, 0x9A5E, index) * period
        return ((self.time + phase) % period) < VENT_ACTIVE_SECONDS

    # Simulation ----------------------------------------------------------------
    def step(self, controls: SurfaceControls, dt: float) -> list[SurfaceEvent]:
        self.time += dt
        events: list[SurfaceEvent] = []
        self._update_weather(events)
        self._move(controls, dt)
        self._collect(events)
        self._apply_hazards(dt, events)
        return events

    def interact(self) -> SurfaceEvent | None:
        """The interact key: board the ship, or survey a structure in reach."""
        if self.near_ship():
            return TakeoffRequested()
        structure = self.nearby_structure()
        if structure is None:
            return None
        if structure.id in self.discovered:
            return Message(f"{structure.definition.name.upper()} ALREADY SURVEYED")
        self.discovered.add(structure.id)
        return StructureDiscovered(structure)

    def _move(self, controls: SurfaceControls, dt: float) -> None:
        ex = self.explorer
        ex.prev_pos.update(ex.pos)
        tile = TILE_INFO[self.tile_under()]
        g = max(self.profile.gravity, 0.05)
        direction = controls.direction()
        amount = direction.length()
        if amount > 1e-6:
            ex.facing = direction / amount
        # Stamina: sprinting spends it (faster on heavy worlds), anything else brings it back.
        sprint = controls.sprint and amount > 0 and not ex.winded and controls.grip >= 1.0
        if sprint:
            ex.stamina = max(0.0, ex.stamina - STAMINA_SPRINT * max(1.0, g) * dt)
            if ex.stamina <= 0.0:
                ex.winded = True
        else:
            ex.stamina = min(1.0, ex.stamina + STAMINA_RECOVER * (2.0 if amount == 0 else 1.0) * dt)
            if ex.winded and ex.stamina >= STAMINA_RESUME:
                ex.winded = False
        # The pace the legs aim for: a walk for a light touch on the stick, else a run (or sprint), shaped by
        # gravity, the ground, the slope and the load.
        if amount < 0.55:
            pace = walk_speed(g) * min(1.0, amount / 0.55)
        else:
            pace = gait_speed(g, sprint)
        load = sum(ex.carried.values()) * SAMPLE_KG
        pace *= tile.speed * slope_factor(controls.grade) * BODY_KG / (BODY_KG + load)
        if not controls.sprint and controls.speed != 1.0:
            pace *= controls.speed  # an explicit multiplier from the caller (tests, cutscenes)
        target = direction / max(amount, 1e-6) * (pace / METRES_PER_UNIT) if amount > 1e-6 else Vector2()
        # Traction: the legs' own limit and friction (μ·g); in the air only the suit's thrusters.
        mu = friction_coefficient(tile.friction)
        accel = min(LEG_ACCEL * (1.0 if target.length_squared() else 1.3), mu * g * G0) * controls.grip
        dv = target - ex.vel
        step = accel / METRES_PER_UNIT * dt
        if dv.length() > step:
            dv.scale_to_length(step)
        ex.vel += dv
        speed = ex.speed_ms
        if controls.grip < 1.0:
            ex.gait = "air"
        elif speed < 0.15:
            ex.gait = "stand"
        elif target.length_squared() and dv.length() >= step * 0.999 and mu * g * G0 < LEG_ACCEL and \
                (ex.vel.normalize().dot(target.normalize()) < 0.7 if ex.vel.length_squared() > 0 else False):
            ex.gait = "slide"
        elif froude(speed, g) < WALK_FROUDE:
            ex.gait = "walk"
        elif g < LOPE_GRAVITY:
            ex.gait = "lope"
        else:
            ex.gait = "sprint" if sprint else "run"
        motion = (ex.vel + self.wind) * dt
        # Separate axes so the explorer slides along walls instead of sticking.
        for axis in (0, 1):
            delta = motion[axis]
            if delta == 0:
                continue
            new = Vector2(ex.pos)
            new[axis] += delta
            if self._blocked(new):
                ex.vel[axis] = 0.0
            else:
                ex.pos.update(new)

    def lope_hop(self) -> float:
        """The take-off speed (units/s) of the next low hop in a lunar lope: about 0.6 s off the ground per
        stride at 1/6 g, longer and lower in relation as gravity falls (0 when not loping)."""
        ex = self.explorer
        if ex.gait != "lope":
            return 0.0
        g = max(self.profile.gravity, 0.05) * G0 / METRES_PER_UNIT
        airtime = 0.35 + 0.12 * min(1.0, froude(ex.speed_ms, self.profile.gravity) / 3.0)
        return g * airtime / 2.0

    def _blocked(self, pos: Vector2) -> bool:
        h = EXPLORER_HALF
        for cx, cy in ((pos.x - h, pos.y - h), (pos.x + h, pos.y - h), (pos.x - h, pos.y + h), (pos.x + h, pos.y + h)):
            tx, ty = int(cx // TILE_SIZE), int(cy // TILE_SIZE)
            if not TILE_INFO[self.map.tile(tx, ty)].passable or self.map.structure_at(tx, ty) is not None:
                return True
        return False

    def _collect(self, events: list[SurfaceEvent]) -> None:
        pos = self.explorer.pos
        for node in self.map.nodes:
            if node.id in self.collected:
                continue
            cx, cy = node.centre_px()
            if abs(cx - pos.x) <= PICKUP_RANGE and abs(cy - pos.y) <= PICKUP_RANGE:
                self.collected.add(node.id)
                carried = self.explorer.carried
                carried[node.resource] = carried.get(node.resource, 0) + node.amount
                events.append(SampleCollected(node))

    def _apply_hazards(self, dt: float, events: list[SurfaceEvent]) -> None:
        ex = self.explorer
        if self.near_ship():
            ex.suit = min(SUIT_MAX, ex.suit + RECHARGE_RATE * dt)
            self._warned = ""
            return
        damage = self.ambient_drain() + TILE_INFO[self.tile_under()].damage
        for index, (vx, vy) in enumerate(self.map.vents):
            cx, cy = (vx + 0.5) * TILE_SIZE, (vy + 0.5) * TILE_SIZE
            if abs(cx - ex.pos.x) < VENT_RADIUS and abs(cy - ex.pos.y) < VENT_RADIUS and self.vent_active(index) \
                    and math.hypot(cx - ex.pos.x, cy - ex.pos.y) < VENT_RADIUS:
                damage += VENT_DAMAGE
        ex.suit = max(0.0, ex.suit - damage * dt)
        if ex.suit <= 0.0:
            lost = dict(ex.carried)
            ex.carried.clear()
            ex.suit = SUIT_MAX * 0.5
            ex.pos.update(self.spawn)
            ex.prev_pos.update(self.spawn)
            ex.vel.update(0, 0)
            self._warned = ""
            events.append(Incapacitated(lost))
        elif ex.suit < SUIT_CRITICAL and self._warned != "critical":
            self._warned = "critical"
            events.append(SuitWarning("critical"))
        elif SUIT_CRITICAL <= ex.suit < SUIT_LOW and self._warned == "":
            self._warned = "low"
            events.append(SuitWarning("low"))

    def _update_weather(self, events: list[SurfaceEvent]) -> None:
        storms = self.profile.hazard("storms")
        if storms > 0:
            calm, stormy = 34.0 - 16.0 * storms, 8.0 + 8.0 * storms
            cycle = calm + stormy
            index = int(self.time // cycle)
            active = (self.time % cycle) >= calm
            if active != self.storm_active:
                self.storm_active = active
                events.append(StormChanged(active))
            if active:
                angle = unit_float(self.seed, 0x5704, index) * 2 * math.pi
                self.wind = Vector2(math.cos(angle), math.sin(angle)) * 30.0 * storms
            else:
                self.wind = Vector2()
        seismic = self.profile.hazard("seismic")
        if seismic > 0:
            interval = 42.0 - 20.0 * seismic
            index = int(self.time // interval)
            self.quake_active = (self.time % interval) >= interval - QUAKE_SECONDS
            if self.quake_active and index != self._quake_index:
                self._quake_index = index
                damaged = self._next_to_rock() and not self.near_ship()
                if damaged:
                    self.explorer.suit = max(1.0, self.explorer.suit - QUAKE_DAMAGE * seismic)
                events.append(Tremor(damaged))

    def _next_to_rock(self) -> bool:
        tx, ty = int(self.explorer.pos.x // TILE_SIZE), int(self.explorer.pos.y // TILE_SIZE)
        return any(self.map.tile(tx + dx, ty + dy) == Tile.ROCK for dx in (-1, 0, 1) for dy in (-1, 0, 1))
