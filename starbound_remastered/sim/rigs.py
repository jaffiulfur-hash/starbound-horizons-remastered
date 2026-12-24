"""Mining rigs (the miner update, SHR-022): automated miners the player buys from a Vanecroft depot, anchors to an
asteroid in a belt field and comes back to collect from.

A rig cuts ``RIG_RATE`` units an hour of game time from its rock, into a hopper of ``RIG_CAPACITY`` units. It stops
when the hopper is full and starts again when it is emptied. The rock's ore is the same ore the laser would cut:
units come off it in the same order (``Composition.resource_at``) and count against the same
``MiningState.mined``, so a rock shared by the laser and a rig is never mined twice. A rock cut out is gone, as one
the laser finishes; the rig waits on its anchor with whatever is in its hopper, and packs itself up for the hold
when collected.

Production is worked out when it is looked at (collecting, the HUD, a depot's rig list, and every few seconds of
flight: :meth:`RigLog.update`), from the game time, so rigs work on while the ship is light-years away, in Sol, or
docked. The Vanecroft Mining Company takes ``RIG_ROYALTY`` of every collection, in ore.

**The scheduler (1.9.1).** Each rig has a ``schedule``: ``sell`` (the default) has the company's hauler call
every ``HAUL_INTERVAL`` of game time, take the hopper less the royalty and sell it to the field's depot at the
depot's price (its market takes the ore into stock), paying the pilot; ore the depot doesn't buy stays for
pickup. ``hold`` keeps the ore in the hopper. Either way a rig whose rock is spent is moved by the company's tug to
the next free rock of its field (:func:`next_rock`), so a rig mines on for as long as its field has rock.

Rigs anchor in the galaxy's belt fields (``place == "galaxy"``) or in the six-axis asteroid fields of Sol and
ε Eridani (``place`` is that system's id). Everything a rig needs is stored on it (its rock's seed, make-up and
size), so it works without its sector or field being loaded.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

from starbound_remastered.content.company import (
    HAUL_INTERVAL,
    RIG_CAPACITY,
    RIG_DEPTH,
    RIG_ITEM,
    RIG_MAX,
    RIG_MIN_ROCK,
    RIG_RATE,
    RIG_ROYALTY,
    RIG_SCHEDULES,
)
from starbound_remastered.sim.mining import Composition, MiningState


class RigError(Exception):
    """A refused rig action; ``str(error)`` is a short message for the player."""


@dataclass
class Rig:
    id: str
    place: str  # "galaxy", or the six-axis system's id ("sol", "epsilon-eridani")
    field_id: str
    field_name: str
    rock_id: str
    rock_seed: int
    rock_radius: float
    resources: tuple[tuple[str, float], ...]  # the rock's make-up (``Composition.resources``)
    total: int  # the ore a rig can dig from the rock when untouched (``RIG_DEPTH`` × the laser's yield)
    asteroid_class: str
    anchored: float  # game time it was anchored
    updated: float  # game time production has been worked out to
    system_id: str = ""  # galaxy: the star system's id
    gx: float = 0.0  # galaxy: the star system's galactic position (for the map and the depot's rig list)
    gy: float = 0.0
    hopper: dict[str, int] = field(default_factory=dict)
    cut: int = 0  # units cut since anchoring
    schedule: str = "sell"  # ``RIG_SCHEDULES``: auto-sell to the depot, or hold for pickup
    hauled: float = -1.0  # game time of the hauler's last call (-1: not yet set; taken as ``anchored``)
    earned: int = 0  # credits the hauler has paid for this rig's ore
    moves: int = 0  # rocks the tug has moved it on to
    worked_out: bool = False  # the tug found no free rock left in the field: the rig waits to be packed up

    @property
    def composition(self) -> Composition:
        return Composition(self.asteroid_class, tuple(self.resources), self.total)

    @property
    def held(self) -> int:
        return sum(self.hopper.values())

    def remaining(self, mining: MiningState) -> int:
        return self.composition.total - mining.mined.get(self.rock_id, 0) if self.rock_id not in mining.destroyed \
            else 0

    def spent(self, mining: MiningState) -> bool:
        return self.remaining(mining) <= 0

    def status(self, mining: MiningState) -> str:
        if self.spent(mining):
            return "FIELD WORKED OUT" if self.worked_out else "MOVING ROCK"
        if self.held >= RIG_CAPACITY:
            return "HOPPER FULL"
        return "AUTO-SELLING" if self.schedule == "sell" else "CUTTING"

    def to_dict(self) -> dict:
        data = asdict(self)
        data["resources"] = [list(r) for r in self.resources]
        return data

    @classmethod
    def from_dict(cls, data: dict) -> Rig:
        data = dict(data)
        data["resources"] = tuple((str(r), float(w)) for r, w in data["resources"])
        data["hopper"] = {str(k): int(v) for k, v in data.get("hopper", {}).items() if int(v) > 0}
        if data.get("schedule") not in RIG_SCHEDULES:
            data["schedule"] = "sell"  # rigs from 1.8.x-1.9.0 saves join the scheduler
        known = cls.__dataclass_fields__
        return cls(**{k: v for k, v in data.items() if k in known})


def produce(rig: Rig, mining: MiningState, now: float) -> int:
    """Bring ``rig`` up to ``now``: cut what it has had time to cut, into its hopper. Returns the units cut."""
    if now <= rig.updated:
        return 0
    due = int((now - rig.updated) * RIG_RATE / 3600.0)
    room = max(0, RIG_CAPACITY - rig.held)
    left = rig.remaining(mining)
    units = min(due, room, left)
    comp = rig.composition
    done = mining.mined.get(rig.rock_id, 0)
    for k in range(units):
        rid = comp.resource_at(rig.rock_seed, done + k)
        rig.hopper[rid] = rig.hopper.get(rid, 0) + 1
    if units:
        mining.mined[rig.rock_id] = done + units
        rig.cut += units
    if units < due:  # stopped (full or spent): idle time doesn't bank up
        rig.updated = now
    else:
        rig.updated += units * 3600.0 / RIG_RATE
    if units and units == left:
        mining.destroyed.add(rig.rock_id)  # cut out, like a rock the laser finishes
    return units


def royalty(hopper: dict[str, int]) -> dict[str, int]:
    """The company's share of a collection, in ore: ``RIG_ROYALTY`` of the units (rounded to the nearest), shared
    across the resources by largest remainder."""
    total = sum(hopper.values())
    owed = math.floor(total * RIG_ROYALTY + 0.5)
    if owed <= 0:
        return {}
    shares = {r: n * owed / total for r, n in hopper.items()}
    cut = {r: math.floor(s) for r, s in shares.items()}
    for r in sorted(shares, key=lambda k: (-(shares[k] - cut[k]), k))[:owed - sum(cut.values())]:
        cut[r] += 1
    return {r: n for r, n in cut.items() if n > 0}


@dataclass(frozen=True)
class Collection:
    taken: dict[str, int]  # into the hold
    royalty: dict[str, int]  # to the company
    left: int  # still in the hopper (the hold was full)
    packed: bool  # the rig was packed up into the hold (its rock is spent)


@dataclass(frozen=True)
class RigsSold:
    """The hauler sold rig ore at the depots: ``units`` (after the royalty) for ``credits``."""

    units: int
    credits: int


@dataclass(frozen=True)
class RigMoved:
    """A rig's rock was spent and the tug moved it on (``field_name``), or found none free (``stopped``)."""

    field_name: str
    stopped: bool = False


def next_rock(world: Any, rig: Rig, claimed: set[str]) -> tuple[str, int, float, Composition] | None:
    """The next free rock of the rig's field for the tug: ``(rock id, seed, radius, make-up)``, nearest the spent
    rock, or ``None`` when the field has none left. Works without the field's sector being loaded."""
    if rig.place == "galaxy":
        return _next_galaxy_rock(world, rig, claimed)
    return _next_six_axis_rock(world, rig, claimed)


def _usable(world: Any, rock_id: str, claimed: set[str], comp: Composition) -> bool:
    return rock_id not in claimed and rock_id not in world.mining.destroyed and \
        comp.total * RIG_DEPTH - world.mining.mined.get(rock_id, 0) > 0


def _next_galaxy_rock(world: Any, rig: Rig, claimed: set[str]):  # type: ignore[no-untyped-def]
    from starbound_remastered.sim.universe.starsystem import contents_of

    system = world.nav.find_system(rig.system_id)
    if system is None:
        return None
    for belt in contents_of(system).belts:
        f = next((f for f in belt.fields if f.id == rig.field_id), None)
        if f is None:
            continue
        _, _, number = rig.rock_id.rpartition(":r")
        here = int(number) if number.isdigit() else 0
        order = sorted(range(len(belt.rocks)), key=lambda i: (abs(i - here), i))
        for i in order:
            rock = belt.rocks[i]
            if i % len(belt.fields) != f.index or rock.radius < RIG_MIN_ROCK:
                continue
            comp = world.rig_composition(system, belt, rock)
            if _usable(world, rock.id, claimed, comp):
                return rock.id, int(rock.seed), float(rock.radius), comp
    return None


def _next_six_axis_rock(world: Any, rig: Rig, claimed: set[str]):  # type: ignore[no-untyped-def]
    import numpy as np

    from starbound_remastered.sim.sol import belts

    rocks = belts.field_rocks(rig.field_id)
    index = belts.rock_index(rig.field_id)
    here = rocks.offsets[index[rig.rock_id]] if rig.rock_id in index else np.zeros(3)
    order = np.argsort(np.linalg.norm(rocks.offsets - here, axis=1))
    for i in order:
        i = int(i)
        if rocks.radii[i] < RIG_MIN_ROCK:
            continue
        comp = belts.composition(rocks, i)
        if _usable(world, rocks.ids[i], claimed, comp):
            return rocks.ids[i], int(rocks.seeds[i]), float(rocks.radii[i]), comp
    return None


def depot_visit(world: Any, rig: Rig):  # type: ignore[no-untyped-def]
    """The trade with the depot of the rig's field (``sim.station.StationVisit``), or ``None`` if it can't be
    found (a galaxy system the navigation can't generate)."""
    from starbound_remastered.sim.station import StationVisit, six_axis_depot

    if rig.place != "galaxy":
        system, station = six_axis_depot(rig.place, rig.field_id)
        visit = StationVisit(world, system, station)
        visit.owner = None  # no civilisation's space: the company's own prices
        return visit
    from starbound_remastered.sim.universe.starsystem import contents_of

    system = world.nav.find_system(rig.system_id)
    if system is None:
        return None
    for belt in contents_of(system).belts:
        if any(f.id == rig.field_id for f in belt.fields):
            depot = next((d for d in contents_of(system).depots if d.id == f"{belt.id}:depot"), None)
            return StationVisit(world, system, depot) if depot is not None else None
    return None


def haul(world: Any, rig: Rig) -> tuple[int, int]:
    """The hauler's call: the hopper, less the royalty, sold to the depot. Returns ``(units sold, credits)``; ore
    the depot doesn't buy stays in the hopper."""
    if not rig.hopper:
        return 0, 0
    visit = depot_visit(world, rig)
    if visit is None:
        return 0, 0
    sellable = {r: n for r, n in rig.hopper.items() if visit.trades(r)}
    if not sellable:
        return 0, 0
    cut = royalty(sellable)
    units = credits = 0
    for r, n in sellable.items():
        sold = n - cut.get(r, 0)
        if sold > 0:
            credits += visit.quote_sell(r, sold)
            if r in visit.market.entries:
                world.economy.change_stock(visit.market, r, sold, world.elapsed)
            units += sold
        del rig.hopper[r]
    world.credits += credits
    rig.earned += credits
    return units, credits


MAX_HAULS = 24 * 400  # hauls worked out in one call at most (a long jump in time skips the rest)


@dataclass
class RigLog:
    rigs: list[Rig] = field(default_factory=list)
    serial: int = 0

    events: list = field(default_factory=list, repr=False)  # RigsSold / RigMoved for the flight scenes

    def update(self, world: Any) -> None:
        """Run every rig's scheduler up to the game time: cut, call the hauler, move spent rigs on."""
        now = world.elapsed
        sold_units = sold_credits = 0
        for rig in list(self.rigs):
            if rig.hauled < 0:
                rig.hauled = rig.anchored
            if rig.schedule == "sell" and now - rig.hauled > MAX_HAULS * HAUL_INTERVAL:
                rig.hauled = now - MAX_HAULS * HAUL_INTERVAL
                rig.updated = max(rig.updated, rig.hauled)
            while True:
                due = rig.hauled + HAUL_INTERVAL if rig.schedule == "sell" else math.inf
                until = min(now, due)
                produce(rig, world.mining, until)
                if rig.spent(world.mining) and not rig.worked_out:
                    self._move_on(world, rig)
                if rig.schedule != "sell" or until < due:
                    break
                units, credits = haul(world, rig)
                sold_units, sold_credits = sold_units + units, sold_credits + credits
                rig.hauled = due
        if sold_credits:
            self.events.append(RigsSold(sold_units, sold_credits))

    def _move_on(self, world: Any, rig: Rig) -> None:
        """The tug: re-anchor a rig whose rock is spent on the next free rock of its field."""
        claimed = {r.rock_id for r in self.rigs}
        found = next_rock(world, rig, claimed)
        if found is None:
            rig.worked_out = True
            self.events.append(RigMoved(rig.field_name, stopped=True))
            return
        rock_id, seed, radius, comp = found
        rig.rock_id, rig.rock_seed, rig.rock_radius = rock_id, seed, radius
        rig.resources, rig.asteroid_class = tuple(comp.resources), comp.asteroid_class
        rig.total = int(comp.total) * RIG_DEPTH
        rig.moves += 1
        self.events.append(RigMoved(rig.field_name))

    def take_events(self) -> list:
        out, self.events = self.events, []
        return out

    def set_schedule(self, world: Any, rig: Rig, schedule: str) -> None:
        if schedule not in RIG_SCHEDULES:
            raise RigError(f"UNKNOWN SCHEDULE {schedule!r}")
        self.update(world)
        rig.schedule = schedule
        rig.hauled = world.elapsed  # the hauler's next call is an interval from now

    def find(self, rig_id: str) -> Rig | None:
        return next((r for r in self.rigs if r.id == rig_id), None)

    def at(self, place: str, field_id: str) -> list[Rig]:
        return [r for r in self.rigs if r.place == place and r.field_id == field_id]

    def can_anchor(self, world: Any, rock_id: str) -> str:
        """Why a rig can't be anchored to ``rock_id`` now (``""``: it can)."""
        if world.ship.cargo.units(RIG_ITEM) <= 0:
            return "NO MINING RIG IN THE HOLD - BUY ONE AT A VANECROFT DEPOT"
        if len(self.rigs) >= RIG_MAX:
            return f"THE COMPANY'S CLAIM LIMIT IS {RIG_MAX} RIGS - COLLECT ONE FIRST"
        if any(r.rock_id == rock_id for r in self.rigs):
            return "A RIG IS ALREADY ANCHORED TO THAT ROCK"
        if rock_id in world.mining.destroyed:
            return "THAT ROCK IS MINED OUT"
        return ""

    def anchor(self, world: Any, *, place: str, field_id: str, field_name: str, rock_id: str, rock_seed: int,
               rock_radius: float, composition: Composition, system_id: str = "", gx: float = 0.0,
               gy: float = 0.0) -> Rig:
        """Take a packed rig from the hold and anchor it to a rock."""
        reason = self.can_anchor(world, rock_id)
        if reason:
            raise RigError(reason)
        if composition.total * RIG_DEPTH - world.mining.mined.get(rock_id, 0) <= 0:
            raise RigError("THAT ROCK IS MINED OUT")
        world.ship.cargo.remove(RIG_ITEM, 1)
        self.serial += 1
        rig = Rig(f"rig:{self.serial}", place, field_id, field_name, rock_id, int(rock_seed), float(rock_radius),
                  tuple(composition.resources), int(composition.total) * RIG_DEPTH, composition.asteroid_class,
                  world.elapsed, world.elapsed, system_id, gx, gy)
        self.rigs.append(rig)
        return rig

    def collect(self, world: Any, rig: Rig) -> Collection:
        """Empty the rig's hopper into the hold, less the company's royalty. A rig whose field is worked out (the tug
        found no free rock) and whose hopper empties is packed up into the hold for another field."""
        self.update(world)
        cut = royalty(rig.hopper)
        for r, n in cut.items():
            rig.hopper[r] -= n
        cargo = world.ship.cargo
        taken: dict[str, int] = {}
        for r in sorted(rig.hopper, key=lambda k: -rig.hopper[k]):
            n = rig.hopper[r]
            fit = 0
            while fit < n and cargo.can_fit(r, fit + 1):
                fit += 1
            if fit:
                cargo.add(r, fit)
                taken[r] = fit
                rig.hopper[r] -= fit
        rig.hopper = {r: n for r, n in rig.hopper.items() if n > 0}
        packed = False
        if rig.worked_out and rig.spent(world.mining) and not rig.hopper and cargo.can_fit(RIG_ITEM, 1):
            cargo.add(RIG_ITEM, 1)
            self.rigs.remove(rig)
            packed = True
        return Collection(taken, cut, rig.held if not packed else 0, packed)

    def pack(self, world: Any, rig: Rig) -> Collection:
        """Collect, then take the rig up into the hold wherever it is (to move it to a better rock)."""
        result = self.collect(world, rig)
        if result.packed:
            return result
        if rig.hopper:
            raise RigError("NO ROOM IN THE HOLD FOR THE REST OF THE ORE")
        if not world.ship.cargo.can_fit(RIG_ITEM, 1):
            raise RigError("NO ROOM IN THE HOLD FOR THE RIG")
        world.ship.cargo.add(RIG_ITEM, 1)
        self.rigs.remove(rig)
        return Collection(result.taken, result.royalty, 0, True)

    def to_dict(self) -> dict:
        return {"serial": self.serial, "rigs": [r.to_dict() for r in self.rigs]}

    @classmethod
    def from_dict(cls, data: Any) -> RigLog:
        if not isinstance(data, dict):
            return cls()  # older saves: no rigs
        return cls([Rig.from_dict(r) for r in data.get("rigs", [])], int(data.get("serial", 0)))
