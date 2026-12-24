"""Navigation (SH-017): charted space, the route, travel planning and the jump drive.

* **Sensor range:** long-range sensors chart every sector within
  ``SENSOR_SECTORS`` × the sensor upgrade's ``scan_range`` of the ship. A
  charted sector's star systems show on the galaxy map with names, and stay
  charted.
* **Route:** up to ``MAX_WAYPOINTS`` waypoints. A waypoint can be a star
  system, a world or station in one, a point of interest, or any point on
  the map. The first waypoint is removed when you arrive.
* **Travel planning** (:func:`plan_route`) splits each leg:
  * Legs shorter than ``CRUISE_LIMIT`` are flown (cruise).
  * Longer legs become jumps of at most ``JUMP_RANGE`` sectors.
  * Each jump costs ``JUMP_FUEL_BASE + JUMP_FUEL_PER_SECTOR × sectors``.
  * Jumps aim to stop ``standoff`` px short of a waypoint, outside its gravity well.
* **Jump drive:**
  * Refusals: no jump leg on the route (it works inside a star system's gravity well, at any speed
    and with hostiles about, too: the easier rules of 1.9.0), or not enough fuel in the main tank.
    The reserve tank can't power a jump.
  * Charging takes ``JUMP_CHARGE`` seconds and is cancelled if any of those
    conditions arises.
  * Each sector jumped passes ``JUMP_SECONDS_PER_SECTOR`` of game time, so
    orbits, markets and board periods move on.

The galaxy map needs systems far from the ship. :class:`Navigation` keeps
its own bounded cache of generated sectors for that (``SECTOR_CACHE``
entries), apart from the flight streamer. Sector generation is
deterministic, so both caches always agree.
"""

from __future__ import annotations

import math

from starbound_remastered.core.units import AU
from collections import OrderedDict
from dataclasses import asdict, dataclass, field

from pygame.math import Vector2

from starbound_remastered.sim.universe.galaxy import Galaxy
from starbound_remastered.sim.universe.generator import SECTOR_SIZE, generate_sector
from starbound_remastered.sim.universe.objects import Sector, StarSystem
from starbound_remastered.sim.universe.starsystem import contents_of

SENSOR_SECTORS = 2.5  # charting radius in sectors, times the sensor upgrade's scan_range
MAX_WAYPOINTS = 8
CRUISE_LIMIT = 1.5 * SECTOR_SIZE  # m: shorter legs are flown (cruise and warp drives), longer ones jumped
JUMP_RANGE = 5.0  # sectors per jump
JUMP_FUEL_BASE = 2.5  # fuel halved in 1.9.0 (the easier rules)
JUMP_FUEL_PER_SECTOR = 2.0
JUMP_CHARGE = 3.0  # seconds
JUMP_SECONDS_PER_SECTOR = 20.0  # game time spent in transit
#: The story jump (``SpaceWorld.start_story_jump``): one jump, any distance, straight to the current story or
#: side-quest objective. It exists to spare the player the campaign's long rides between sites, so it charges
#: once, costs a single jump's base fee, and works from anywhere a ship may jump in the galaxy.
STORY_JUMP_CHARGE = 6.0  # seconds
STORY_JUMP_FUEL = 2.5  # halved in 1.9.0
STORY_JUMP_PARK = 1.5e6  # m above a world's surface: inside its arrival range, above planetfall's 300 km
STORY_JUMP_GAP = 2.0e6  # m from a point of interest's edge
STANDOFF_MARGIN = AU  # m outside a system's orbits where jumps end (then the warp drive takes over)
POI_STANDOFF = 2.0e7  # m: jumps end this far from a point of interest
ARRIVAL_RANGE = 5.0e6  # m from a world's surface, a station or a map point
SECTOR_CACHE = 600


def flight_seconds(distance: float, max_speed: float) -> float:
    """Rough time to cover ``distance`` without jumping: flown at cruise speed when short, by the warp drive
    in a system, by the cruise drive between stars."""
    from starbound_remastered.sim import cruise, warp

    if distance <= warp.WARP_MIN:
        return distance / max(max_speed, 1.0)
    if distance <= warp.WARP_MAX:
        return warp.SPOOL_SECONDS + warp.warp_seconds(distance)
    return cruise.SPOOL_SECONDS + cruise.cruise_seconds(distance)


def sector_coords_of(x: float, y: float) -> tuple[int, int]:
    return math.floor(x / SECTOR_SIZE), math.floor(y / SECTOR_SIZE)


def jump_fuel(sectors: float) -> float:
    return JUMP_FUEL_BASE + JUMP_FUEL_PER_SECTOR * sectors


@dataclass(frozen=True)
class SystemSummary:
    """What the map shows of a charted star system."""

    id: str
    name: str
    x: float
    y: float
    star_class: str


@dataclass
class Waypoint:
    id: str  # a system, world, station or point-of-interest id, or "point:<x>:<y>"
    name: str
    kind: str  # system | world | station | poi | point | field (a belt's asteroid field)
    x: float  # where jumps aim: the system's star, the point of interest or the map point
    y: float
    standoff: float = 0.0  # jumps stop this far short of (x, y)
    system_id: str = ""  # for worlds and stations: the system they're in

    @property
    def pos(self) -> Vector2:
        return Vector2(self.x, self.y)


@dataclass(frozen=True)
class Leg:
    kind: str  # "cruise" | "jump"
    start: Vector2
    end: Vector2
    sectors: float  # distance in sectors
    fuel: float
    seconds: float  # flight time, or charge plus transit time for a jump
    waypoint: str  # the name of the waypoint this leg heads for


@dataclass(frozen=True)
class RoutePlan:
    legs: tuple[Leg, ...]

    @property
    def jumps(self) -> int:
        return sum(1 for leg in self.legs if leg.kind == "jump")

    @property
    def fuel(self) -> float:
        return sum(leg.fuel for leg in self.legs)

    @property
    def seconds(self) -> float:
        return sum(leg.seconds for leg in self.legs)

    @property
    def sectors(self) -> float:
        return sum(leg.sectors for leg in self.legs)

    def fuel_stops_needed(self, fuel: float, capacity: float) -> bool:
        """Whether the route needs more fuel than the tank holds now (refuel on the way)."""
        return self.fuel > fuel or self.fuel > capacity


def plan_route(start: Vector2, waypoints: list[Waypoint], max_speed: float, thrust: float,
               fuel_use: float = 1.0) -> RoutePlan:
    """Split the trip into cruise legs and jumps. Fuel for a cruise leg is the burn to reach top speed and
    to stop again (coasting is free)."""
    from starbound_remastered.sim.survival import FUEL_BRAKE, FUEL_THRUST

    legs: list[Leg] = []
    here = Vector2(start)
    burn = max_speed / max(thrust, 1.0)  # seconds of thrust to reach top speed
    for waypoint in waypoints:
        target = waypoint.pos
        offset = target - here
        distance = offset.length()
        if distance <= CRUISE_LIMIT:
            cruise_fuel = burn * (FUEL_THRUST + FUEL_BRAKE) * fuel_use if distance > 1 else 0.0
            legs.append(Leg("cruise", Vector2(here), Vector2(target), distance / SECTOR_SIZE, cruise_fuel,
                            flight_seconds(distance, max_speed) + burn, waypoint.name))
            here = target
            continue
        # Jump to the standoff point, then cruise the last bit in.
        end = target - offset.normalize() * min(waypoint.standoff, distance - 1)
        jump_distance = here.distance_to(end) / SECTOR_SIZE
        hops = max(1, math.ceil(jump_distance / JUMP_RANGE - 1e-9))
        step = (end - here) / hops
        for _ in range(hops):
            sectors = step.length() / SECTOR_SIZE
            legs.append(Leg("jump", Vector2(here), here + step, sectors, jump_fuel(sectors),
                            JUMP_CHARGE + sectors * JUMP_SECONDS_PER_SECTOR, waypoint.name))
            here = here + step
        if waypoint.standoff > 0:
            last = target.distance_to(here)
            legs.append(Leg("cruise", Vector2(here), Vector2(target), last / SECTOR_SIZE,
                            burn * (FUEL_THRUST + FUEL_BRAKE) * fuel_use, flight_seconds(last, max_speed) + burn,
                            waypoint.name))
        here = target
    return RoutePlan(tuple(legs))


@dataclass
class Navigation:
    galaxy: Galaxy
    charted: set[tuple[int, int]] = field(default_factory=set)
    route: list[Waypoint] = field(default_factory=list)
    _sectors: OrderedDict = field(default_factory=OrderedDict, repr=False)
    _known: dict[tuple[int, int], tuple[SystemSummary, ...]] = field(default_factory=dict, repr=False)

    # Sectors and systems ------------------------------------------------------------------------
    def sector(self, sx: int, sy: int) -> Sector:
        key = (sx, sy)
        sector = self._sectors.get(key)
        if sector is None:
            sector = generate_sector(self.galaxy, sx, sy)
            self._sectors[key] = sector
            while len(self._sectors) > SECTOR_CACHE:
                self._sectors.popitem(last=False)
        else:
            self._sectors.move_to_end(key)
        return sector

    def sensor_radius(self, scan_range: float) -> float:
        return SENSOR_SECTORS * scan_range

    def chart_around(self, x: float, y: float, scan_range: float) -> list[tuple[int, int]]:
        """Chart every sector within sensor range; returns the newly charted ones."""
        radius = self.sensor_radius(scan_range)
        cx, cy = x / SECTOR_SIZE, y / SECTOR_SIZE
        reach = math.ceil(radius)
        bx, by = math.floor(cx), math.floor(cy)
        new = []
        for sy in range(by - reach, by + reach + 1):
            for sx in range(bx - reach, bx + reach + 1):
                if (sx, sy) in self.charted:
                    continue
                # Charted if the nearest point of the sector is in range.
                nx, ny = min(max(cx, sx), sx + 1), min(max(cy, sy), sy + 1)
                if math.hypot(nx - cx, ny - cy) <= radius:
                    self.charted.add((sx, sy))
                    self.known_systems(sx, sy)
                    new.append((sx, sy))
        return new

    def known_systems(self, sx: int, sy: int) -> tuple[SystemSummary, ...]:
        """Summaries of a charted sector's systems (empty if it isn't charted)."""
        key = (sx, sy)
        if key not in self.charted:
            return ()
        known = self._known.get(key)
        if known is None:
            known = tuple(SystemSummary(s.id, s.name, s.pos.x, s.pos.y, s.star.star_class)
                          for s in self.sector(sx, sy).systems)
            self._known[key] = known
        return known

    def charted_systems(self, sx0: int, sy0: int, sx1: int, sy1: int) -> list[SystemSummary]:
        """Systems in charted sectors of the inclusive rectangle."""
        area = (sx1 - sx0 + 1) * (sy1 - sy0 + 1)
        if area <= len(self.charted):
            keys = [(sx, sy) for sy in range(sy0, sy1 + 1) for sx in range(sx0, sx1 + 1)]
        else:
            keys = [(sx, sy) for sx, sy in self.charted if sx0 <= sx <= sx1 and sy0 <= sy <= sy1]
        return [summary for sx, sy in keys for summary in self.known_systems(sx, sy)]

    def find_system(self, system_id: str) -> StarSystem | None:
        """A system by id ("g<galaxy>:<sx>:<sy>:s<i>"), generated if needed."""
        try:
            galaxy, sx, sy, _ = system_id.split(":")
            if int(galaxy[1:]) != self.galaxy.index:
                return None
            sector = self.sector(int(sx), int(sy))
        except ValueError:
            return None
        return next((s for s in sector.systems if s.id == system_id), None)

    # Waypoints ------------------------------------------------------------------------------------
    def system_waypoint(self, system: StarSystem) -> Waypoint:
        extent = contents_of(system).extent + system.star.radius
        at = system.galactic
        return Waypoint(system.id, system.name, "system", at.x, at.y, extent + STANDOFF_MARGIN, system.id)

    def body_waypoint(self, system: StarSystem, body_id: str, name: str, kind: str) -> Waypoint:
        base = self.system_waypoint(system)
        return Waypoint(body_id, name, kind, base.x, base.y, base.standoff, system.id)

    @staticmethod
    def point_waypoint(x: float, y: float, name: str = "") -> Waypoint:
        sx, sy = sector_coords_of(x, y)
        return Waypoint(f"point:{x:.0f}:{y:.0f}", name or f"POINT {sx:+d}:{sy:+d}", "point", x, y)

    def add_waypoint(self, waypoint: Waypoint) -> None:
        if any(w.id == waypoint.id for w in self.route):
            raise ValueError("already on the route")
        if len(self.route) >= MAX_WAYPOINTS:
            raise ValueError(f"the route holds at most {MAX_WAYPOINTS} waypoints")
        self.route.append(waypoint)

    def set_destination(self, waypoint: Waypoint) -> None:
        self.route = [waypoint]

    def remove_last(self) -> Waypoint | None:
        return self.route.pop() if self.route else None

    def clear(self) -> None:
        self.route = []

    # Saving (SH-019) ------------------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {"charted": sorted(self.charted), "route": [asdict(w) for w in self.route]}

    @classmethod
    def from_dict(cls, galaxy: Galaxy, data: dict) -> "Navigation":
        return cls(galaxy, {(int(x), int(y)) for x, y in data.get("charted", [])},
                   [Waypoint(**raw) for raw in data.get("route", [])])


# Events ------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class JumpStarted:
    leg: Leg


@dataclass(frozen=True)
class JumpCancelled:
    reason: str


@dataclass(frozen=True)
class JumpCompleted:
    leg: Leg


@dataclass(frozen=True)
class WaypointReached:
    waypoint: Waypoint
    last: bool  # the route is now empty


NavEvent = JumpStarted | JumpCancelled | JumpCompleted | WaypointReached
