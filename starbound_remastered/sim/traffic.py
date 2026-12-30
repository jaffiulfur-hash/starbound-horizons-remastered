"""Traffic at stations (FE-012): freighters, shuttles, survey ships and ore haulers that call at every station.

Nothing here is stored. Each station has a few **berths** (parking spots round it); each berth runs a
timetable of **calls**, and a call is a pure function of the universe seed, the station, the berth and the
call's number: which ship, where from, where to, what it carries, and when. Where a ship is at any moment
follows from the clock alone, so traffic is the same after a save and a load, and costs nothing while the
player is elsewhere.

A call: the ship drops out of cruise ``APPROACH_RANGE`` away, brakes in along a straight line to its berth,
(tail first, on its main drive), waits while it loads and unloads, turns, and burns away until it engages cruise. Berths lie on a ring round
the station, each with its own sector of sky to arrive and leave through, so ships never cross each other or
the station.

Freighters and haulers **move goods**: when one finishes its approach it delivers its cargo to the station's
market, and when it leaves it takes its load out of it. Only markets that already exist (stations the
player has visited) are touched, and only while the player is there to see it: the economy's own drift
stands for all the trade nobody watches.

Firing on one costs standing with whoever owns the space, and the ship leaves at once. That flight is the
one thing kept in memory (not in saves): after a load the ship is back on its timetable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from pygame.math import Vector2

from starbound_remastered.content.resources import RESOURCE_LIST
from starbound_remastered.content.stations import STATION_KINDS
from starbound_remastered.core.rng import hash_ints, rng_for, string_seed

TAU = math.tau
APPROACH_RANGE = 5000.0   # m from its berth: where a ship drops out of cruise, and where it engages it again
APPROACH_TIME = 45.0      # s from there to a stop at the berth
DEPART_TIME = 40.0        # s from the berth to cruise
TURN_TIME = 14.0          # s, at the end of its stay, to turn its nose the way it will leave
BERTH_RING = 270.0        # m from the station's centre to its first berth (clear of the docking range)
BERTH_STEP = 55.0         # m further out for each berth after it
PERIOD = (300.0, 560.0)   # s between the starts of a berth's calls
STAY_SHARE = (0.35, 0.6)  # of the period, spent at the berth
CALL_CHANCE = 0.8         # a call that happens (otherwise the berth is empty for that period)
SECTOR = math.radians(50)  # arrivals and departures keep within this of straight out from the berth
NEAR = 9000.0             # m: stations nearer the player than this have their traffic flown
FLASH = 0.6               # s of light as a ship drops out of, or engages, cruise
SHOT_REPUTATION = 6.0     # standing lost for firing on a ship (once per call)


@dataclass(frozen=True)
class TrafficClass:
    id: str
    name: str
    radius: float  # m
    cargo: tuple[int, int]  # units carried each way (0, 0: none)


CLASSES: dict[str, TrafficClass] = {c.id: c for c in (
    TrafficClass("freighter", "Freighter", 15.0, (6, 18)),
    TrafficClass("shuttle", "Shuttle", 7.0, (0, 0)),
    TrafficClass("surveyor", "Survey ship", 9.0, (0, 0)),
    TrafficClass("hauler", "Ore hauler", 13.0, (8, 20)),
)}
#: Which ships call at which kind of station, as (class, weight).
MIX: dict[str, tuple[tuple[str, float], ...]] = {
    "trade_hub": (("freighter", 5), ("shuttle", 3), ("surveyor", 1)),
    "refinery": (("freighter", 4), ("hauler", 3), ("shuttle", 1)),
    "research": (("surveyor", 4), ("shuttle", 3), ("freighter", 1)),
    "outpost": (("shuttle", 3), ("freighter", 2), ("surveyor", 2)),
    "shipyard": (("freighter", 4), ("shuttle", 3), ("hauler", 1)),
    "mining_depot": (("hauler", 1),),
}
BERTHS: dict[str, int] = {"trade_hub": 3, "refinery": 2, "research": 2, "outpost": 2, "shipyard": 3,
                          "mining_depot": 1}

_FIRST = ("Amber", "Quiet", "Long", "Iron", "Pale", "Second", "Northern", "Slow", "Bright", "Old", "Winter",
          "Silver", "Distant", "Patient", "Lucky", "Grey", "Open", "Steady", "Far", "Honest")
_SECOND = ("Heron", "Lantern", "Margin", "Tide", "Ledger", "Harvest", "Meridian", "Sparrow", "Anvil", "Promise",
           "Courier", "Orchard", "Compass", "Kettle", "Parallel", "Windfall", "Tally", "Juniper", "Furrow", "Wake")


@dataclass(frozen=True)
class Call:
    """One ship's visit to a berth. Times are game seconds."""

    station_id: str
    berth: int
    number: int
    cls: TrafficClass
    name: str
    start: float      # drops out of cruise
    parked: float     # stops at the berth
    leave: float      # starts its burn away
    gone: float       # engages cruise
    spot: Vector2     # the berth, from the station's centre
    dir_in: Vector2   # unit vector from the berth towards where it arrives from
    dir_out: Vector2  # unit vector it leaves along
    origin: str       # where it came from, for the display ("" if unknown)
    destination: str
    cargo_in: str = ""   # the resource it delivers ("": none)
    cargo_out: str = ""  # the resource it takes away
    units_in: int = 0
    units_out: int = 0

    @property
    def key(self) -> tuple[str, int, int]:
        return (self.station_id, self.berth, self.number)


@dataclass
class TrafficShip:
    """Where a ship is this step, in the world's local metres."""

    call: Call
    pos: Vector2
    prev_pos: Vector2
    vel: Vector2
    angle: float
    prev_angle: float
    phase: str  # "arriving" | "berthed" | "leaving"
    thrusting: bool
    flash: float  # 0..1: the light of dropping out of, or engaging, cruise
    since_hit: float = 99.0

    @property
    def status(self) -> str:
        c = self.call
        if self.phase == "arriving":
            return f"arriving from {c.origin}" if c.origin else "arriving"
        if self.phase == "leaving":
            return f"bound for {c.destination}" if c.destination else "departing"
        if c.cargo_in:
            return f"unloading {_resource_name(c.cargo_in)}"
        if c.cargo_out:
            return f"loading {_resource_name(c.cargo_out)}"
        return "berthed"


@dataclass(frozen=True)
class GoodsDelivered:
    ship: str
    station_id: str
    resource: str
    units: int


@dataclass(frozen=True)
class GoodsLoaded:
    ship: str
    station_id: str
    resource: str
    units: int


@dataclass(frozen=True)
class CivilianShot:
    """The player fired on a ship of the traffic."""

    ship: str
    class_name: str
    pos: Vector2
    civ_id: str  # whose space it was in ("": nobody's)
    changes: dict[str, float] = field(default_factory=dict)  # standing, by civilisation


TrafficEvent = GoodsDelivered | GoodsLoaded | CivilianShot


def _resource_name(resource_id: str) -> str:
    from starbound_remastered.content.resources import resource

    return resource(resource_id).name.lower()


def berths(station) -> int:  # type: ignore[no-untyped-def]
    return BERTHS.get(station.kind, 2)


def _timetable(seed: int, station, berth: int) -> tuple[float, float]:  # type: ignore[no-untyped-def]
    """A berth's period and the offset of its timetable (so berths and stations are out of step)."""
    rng = rng_for(seed, station.seed, berth, 0x7A11)
    period = rng.uniform(*PERIOD)
    return period, rng.uniform(0.0, period)


def berth_spot(station, berth: int) -> Vector2:  # type: ignore[no-untyped-def]
    count = berths(station)
    angle = (station.seed % 3600) / 3600.0 * TAU + berth * TAU / count
    radius = BERTH_RING + BERTH_STEP * berth
    return Vector2(math.cos(angle), math.sin(angle)) * radius


def call(seed: int, station, berth: int, number: int, others: tuple[str, ...] = ()) -> Call | None:  # type: ignore[no-untyped-def]
    """The ``number``-th call at ``berth`` of ``station``, or ``None`` when the berth stays empty that time.

    ``others`` are the names of the other places in the system a ship may come from or go to; a ship may
    also come from, or leave for, outside the system."""
    if not 0 <= berth < berths(station):
        return None
    period, offset = _timetable(seed, station, berth)
    rng = rng_for(seed, station.seed, berth, number, 0xCA11)
    if rng.random() >= CALL_CHANCE:
        return None
    mix = MIX.get(station.kind, MIX["outpost"])
    cls = CLASSES[rng.choices([m[0] for m in mix], weights=[m[1] for m in mix])[0]]
    name = f"{rng.choice(_FIRST)} {rng.choice(_SECOND)}"
    start = number * period - offset
    parked = start + APPROACH_TIME
    stay = max(TURN_TIME + 6.0, period * rng.uniform(*STAY_SHARE))
    leave = min(parked + stay, start + period - DEPART_TIME - 1.0)
    spot = berth_spot(station, berth)
    out = math.atan2(spot.y, spot.x)
    a_in, a_out = out + rng.uniform(-SECTOR, SECTOR), out + rng.uniform(-SECTOR, SECTOR)
    places = tuple(others) + ("",) * max(1, len(others))  # as often from outside the system as from inside
    origin, destination = rng.choice(places), rng.choice(places)
    cargo_in = cargo_out = ""
    units_in = units_out = 0
    if cls.cargo[1] > 0:
        kind = STATION_KINDS.get(station.kind)
        goods = [r.id for r in RESOURCE_LIST if kind is not None and r.category in kind.stocked]
        if goods:
            if cls.id == "hauler" and station.kind == "mining_depot":  # ore only leaves a depot
                cargo_out, units_out = rng.choice(goods), rng.randint(*cls.cargo)
            else:
                cargo_in, units_in = rng.choice(goods), rng.randint(*cls.cargo)
                if rng.random() < 0.6:
                    cargo_out, units_out = rng.choice([g for g in goods if g != cargo_in] or goods), rng.randint(
                        *cls.cargo)
    return Call(station.id, berth, number, cls, name, start, parked, leave, leave + DEPART_TIME, spot,
                Vector2(math.cos(a_in), math.sin(a_in)), Vector2(math.cos(a_out), math.sin(a_out)),
                origin, destination, cargo_in, cargo_out, units_in, units_out)


def calls_at(seed: int, station, t: float, others: tuple[str, ...] = ()) -> list[Call]:  # type: ignore[no-untyped-def]
    """The calls in progress at ``station`` at time ``t`` (at most one per berth)."""
    found = []
    for berth in range(berths(station)):
        period, offset = _timetable(seed, station, berth)
        c = call(seed, station, berth, math.floor((t + offset) / period), others)
        if c is not None and c.start <= t < c.gone:
            found.append(c)
    return found


def _ease(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def _turn(a: float, b: float, u: float) -> float:
    return a + ((b - a + math.pi) % TAU - math.pi) * u


def place(c: Call, t: float, fled: float | None = None) -> tuple[Vector2, Vector2, float, str]:
    """Where the ship of call ``c`` is at ``t``: offset from the station's centre, velocity relative to the
    station, heading (radians) and phase. ``fled``: when it broke off and ran, if it did.

    It brakes in along a cubic (fast far out, still at the berth) and burns out along the same curve."""
    leave = c.leave if fled is None else min(c.leave, max(fled, c.parked))
    face_in = math.atan2(c.dir_in.y, c.dir_in.x)  # tail first: it brakes with its main drive
    face_out = math.atan2(c.dir_out.y, c.dir_out.x)
    if t < c.parked and (fled is None or t < fled):
        u = max(0.0, (t - c.start) / APPROACH_TIME)
        left = APPROACH_RANGE * (1.0 - u) ** 3
        speed = 3.0 * APPROACH_RANGE * (1.0 - u) ** 2 / APPROACH_TIME
        return c.spot + c.dir_in * left, c.dir_in * -speed, face_in, "arriving"
    if fled is not None and fled < c.parked:  # shot on the way in: it turns away from where it had reached
        u0 = (fled - c.start) / APPROACH_TIME
        base = c.spot + c.dir_in * (APPROACH_RANGE * (1.0 - u0) ** 3)
        u = (t - fled) / DEPART_TIME
        return base + c.dir_out * (APPROACH_RANGE * u ** 3), c.dir_out * (
            3.0 * APPROACH_RANGE * u * u / DEPART_TIME), _turn(face_in, face_out, _ease(u * 6.0)), "leaving"
    if t < leave:
        turn = TURN_TIME if fled is None else 0.0
        return Vector2(c.spot), Vector2(), _turn(face_in, face_out, _ease(1.0 - (leave - t) / turn)
                                                 if turn else 1.0), "berthed"
    u = (t - leave) / DEPART_TIME
    heading = face_out if fled is None else _turn(face_in, face_out, _ease(u * 6.0))
    return (c.spot + c.dir_out * (APPROACH_RANGE * u ** 3), c.dir_out * (3.0 * APPROACH_RANGE * u * u / DEPART_TIME),
            heading, "leaving")


def gone_at(c: Call, fled: float | None) -> float:
    return c.gone if fled is None else min(c.gone, max(fled, c.start) + DEPART_TIME)


class Traffic:
    """The ships near the player, flown each step from the clock."""

    def __init__(self, seed: int) -> None:
        self.seed = seed & 0xFFFFFFFF
        self.ships: list[TrafficShip] = []
        self._last: float | None = None
        self._fled: dict[tuple[str, int, int], float] = {}  # calls the player fired on: when
        self._hit: dict[tuple[str, int, int], float] = {}  # when each was last hit (for the flash)

    def _stations(self, world):  # type: ignore[no-untyped-def]
        """(system, station, the names of the other places in its system) for the stations near the player."""
        ship = world.ship.pos
        for system in world.nearby_systems():
            contents = world.system_contents(system)
            if not contents.stations or ship.distance_to(system.pos) > contents.extent + NEAR:
                continue
            for station in contents.stations:
                if ship.distance_to(station.position(system.pos, world.elapsed)) <= NEAR:
                    yield system, station, tuple(s.name for s in contents.stations if s is not station)

    def step(self, world, dt: float) -> list[TrafficEvent]:  # type: ignore[no-untyped-def]
        now = world.elapsed
        before = self._last if self._last is not None and 0.0 <= now - self._last <= 5.0 else now
        self._last = now
        events: list[TrafficEvent] = []
        ships: list[TrafficShip] = []
        for system, station, others in self._stations(world):
            centre = station.position(system.pos, now)
            base_vel = station.velocity(now)
            for c in calls_at(self.seed, station, now, others):
                fled = self._fled.get(c.key)
                if now >= gone_at(c, fled):
                    continue
                offset, vel, angle, phase = place(c, now, fled)
                # Where it was a step ago, from the clock too (in today's coordinates: the origin may have moved).
                then = max(c.start, now - dt)
                offset0, _, angle0, _ = place(c, then, fled)
                prev = station.position(system.pos, then) + offset0
                age, left = now - c.start, gone_at(c, fled) - now
                flash = max(0.0, 1.0 - age / FLASH, 1.0 - left / FLASH)
                pos = centre + offset
                ships.append(TrafficShip(c, pos, prev, base_vel + vel, angle, angle0, phase,
                                         phase != "berthed", flash, now - self._hit.get(c.key, -99.0)))
                if fled is None:
                    events += self._trade(world, system, station, c, before, now)
        self.ships = ships
        live = {s.call.key for s in ships}
        self._fled = {k: v for k, v in self._fled.items() if k in live}
        self._hit = {k: v for k, v in self._hit.items() if k in live}
        return events

    def _trade(self, world, system, station, c: Call, before: float, now: float) -> list[TrafficEvent]:  # type: ignore[no-untyped-def]
        """Goods change hands as the clock passes the moment a ship berths, and the moment it leaves."""
        market = world.economy.markets.get(station.id)
        if market is None:  # nobody has been here: its market does not exist yet, and this must not make it
            return []
        events: list[TrafficEvent] = []
        if c.cargo_in in market.entries and before < c.parked <= now:
            world.economy.change_stock(market, c.cargo_in, c.units_in, now)
            events.append(GoodsDelivered(c.name, station.id, c.cargo_in, c.units_in))
        if c.cargo_out in market.entries and before < c.leave <= now:
            units = min(c.units_out, int(world.economy.stock(market, c.cargo_out, now)))
            if units > 0:
                world.economy.change_stock(market, c.cargo_out, -units, now)
                events.append(GoodsLoaded(c.name, station.id, c.cargo_out, units))
        return events

    # The player's guns --------------------------------------------------------------------------------
    def hit_on_ray(self, origin: Vector2, direction: Vector2, length: float,
                   radius: float) -> tuple[TrafficShip, float] | None:
        """The first ship a bolt's path meets, and how far along."""
        best: tuple[TrafficShip, float] | None = None
        for ship in self.ships:
            to = ship.pos - origin
            along = to.dot(direction)
            if along < 0 or along > length + ship.call.cls.radius:
                continue
            reach = ship.call.cls.radius + radius
            if (to - direction * along).length_squared() <= reach * reach and (best is None or along < best[1]):
                best = (ship, max(0.0, along - ship.call.cls.radius))
        return best

    def shot(self, world, ship: TrafficShip, pos: Vector2) -> CivilianShot:  # type: ignore[no-untyped-def]
        """A player bolt struck ``ship``: its shield takes it, it runs, and the first hit costs standing."""
        key = ship.call.key
        self._hit[key] = world.elapsed
        ship.since_hit = 0.0
        changes: dict[str, float] = {}
        civ_id = ""
        if key not in self._fled:
            self._fled[key] = world.elapsed
            g = world.galactic(ship.pos)
            owner = world.civs.owner_at(g.x, g.y)
            if owner is not None:
                civ_id = owner.id
                changes = world.diplomacy.change(world.civs, owner.id, -SHOT_REPUTATION)
        return CivilianShot(ship.call.name, ship.call.cls.name, Vector2(pos), civ_id, changes)


def livery(c: Call) -> int:
    """A stable number per ship for its paint (the same ship name always wears the same colours)."""
    return hash_ints(string_seed(c.name), 0x11FE) & 0xFFFF
