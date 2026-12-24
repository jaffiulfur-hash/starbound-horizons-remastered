"""On foot on a galaxy world: the expedition's rules around the six-axis walker (``sim.sol.eva``).

The walker's suit has the same integrity the old surface game had (``sim.surface.session``): drained by the
world's ambient hazards (heat, cold, radiation, corrosive and toxic air, pressure), more in a storm, a lot
in lava and in an erupting vent, a knock in a tremor beside rock; recharged by the ship. At zero the suit's
emergency recall brings the explorer back aboard, and what they carried is lost.

What the explorer finds is the planet's own (``sim.planet.surface``): resource deposits (walked over, they
are picked up), structures (surveyed in reach: the interact key) and the geology underfoot (the sample
key). Deposits taken and structures surveyed are remembered by the world (``World.region_changes`` under
``"<world id>:planet"``), so the same spot is empty when the player comes back.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from starbound_remastered.sim.surface.session import (
    AMBIENT_RATES, QUAKE_DAMAGE, QUAKE_SECONDS, RECHARGE_RATE, STORM_DRAIN, SUIT_CRITICAL, SUIT_LOW, SUIT_MAX,
    VENT_ACTIVE_SECONDS, VENT_DAMAGE)

Vec3 = tuple[float, float, float]

PICKUP_RANGE = 1.8  # m from a deposit's centre
SURVEY_RANGE = 14.0  # m from a structure's centre
STRUCTURE_SIZE = 9.0  # m: a structure's footprint radius (the walker is kept out of it)
VENT_RANGE = 4.0  # m: an erupting vent's reach
SHIP_RECHARGE = 22.0  # m from the ship: the suit recharges
LAVA_GLOW = 0.35  # the ground's glow above which it is molten
LAVA_DAMAGE = 30.0  # suit points per second (the old surface's lava tile)
SCANNER_RANGE = 25_000.0  # m: the structure scanner's reach
WADE_SLOW = 0.5  # the walker's speed share at the wading limit
LOOK = 60.0  # m around the walker the features are looked up
LOOK_REFRESH = 8.0  # m walked before they are looked up again


@dataclass
class ExpeditionEvent:
    text: str
    kind: str = "info"  # info, good, warning, danger


@dataclass
class DepositTaken(ExpeditionEvent):
    resource: str = ""
    amount: int = 0


@dataclass
class StructureSurveyed(ExpeditionEvent):
    site_id: str = ""
    structure: str = ""
    finding: str = ""


@dataclass
class SuitBreach(ExpeditionEvent):
    """The suit's integrity ran out: the recall brings the explorer back; the carried finds are lost."""


@dataclass
class TremorFelt(ExpeditionEvent):
    damaged: bool = False


def _len(a: Vec3) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _unit(a: Vec3) -> Vec3:
    n = _len(a)
    return (a[0] / n, a[1] / n, a[2] / n) if n > 0 else (0.0, 0.0, 1.0)


def _dist(a: Vec3, b: Vec3) -> float:
    return _len((a[0] - b[0], a[1] - b[1], a[2] - b[2]))


@dataclass
class Expedition:
    """The rules on foot on one galaxy world. ``collected``/``discovered`` are the world's sets for it."""

    body: str
    profile: object  # sim.universe.planets.PlanetProfile
    seed: int
    collected: set = field(default_factory=set)
    discovered: set = field(default_factory=set)
    suit: float = SUIT_MAX
    carried: dict = field(default_factory=dict)  # resource -> amount, picked up from deposits
    time: float = 0.0
    storm_active: bool = False
    quake_active: bool = False
    # Not saved:
    _quake_index: int = -1
    _warned: str = ""
    _near: tuple = ((), (), (), None)  # deposits, sites, vents and where they were looked up
    surveyed_now: list = field(default_factory=list)  # (site, definition) surveyed since the world last looked

    @property
    def surface(self):  # type: ignore[no-untyped-def]
        from starbound_remastered.sim.sol import terrain

        return terrain.surface_for(self.body)

    def hazard(self, kind: str) -> float:
        return float(self.profile.hazard(kind))  # type: ignore[attr-defined]

    def ambient_drain(self) -> float:
        drain = sum(AMBIENT_RATES.get(h.kind, 0.0) * h.severity for h in self.profile.hazards)  # type: ignore[attr-defined]
        if self.storm_active:
            drain += STORM_DRAIN * self.hazard("storms")
        return drain

    # Features near the walker ----------------------------------------------------------------------------------
    def nearby(self, pos: Vec3):  # type: ignore[no-untyped-def]
        """(deposits not yet taken, structures, vents) within ``LOOK`` m."""
        deps, sites, vents, at = self._near
        if at is None or _dist(at, pos) > LOOK_REFRESH:
            s = self.surface
            d = _unit(pos)
            deps = tuple(s.deposits_near(d, LOOK))
            sites = tuple(s.structures_near(d, LOOK + STRUCTURE_SIZE))
            vents = tuple(s.vents_near(d, LOOK))
            self._near = (deps, sites, vents, pos)
        r = _len(pos)
        return ([x for x in deps if x.id not in self.collected], list(sites), list(vents), r)

    def vent_active(self, vent) -> bool:  # type: ignore[no-untyped-def]
        period = vent.period * (1.0 - 0.4 * self.hazard("volcanic_activity"))
        return ((self.time + vent.phase * period) % period) < VENT_ACTIVE_SECONDS

    def site_in_reach(self, pos: Vec3):  # type: ignore[no-untyped-def]
        _, sites, _, r = self.nearby(pos)
        best, best_d = None, SURVEY_RANGE
        for site in sites:
            d = _dist(pos, tuple(c * r for c in site.direction))  # type: ignore[arg-type]
            if d < best_d:
                best, best_d = site, d
        return best

    def scan(self, pos: Vec3) -> tuple[object, float, Vec3] | None:
        """The structure scanner: the nearest unsurveyed structure within ``SCANNER_RANGE`` (site, distance in
        metres, its direction from the planet's centre), or ``None``."""
        s = self.surface
        r = _len(pos)
        best = None
        for site in s.structures_near(_unit(pos), SCANNER_RANGE):
            if site.id in self.discovered:
                continue
            d = r * math.acos(max(-1.0, min(1.0, sum(a * b for a, b in zip(_unit(pos), site.direction)))))
            if best is None or d < best[1]:
                best = (site, d, site.direction)
        return best

    # Stepping --------------------------------------------------------------------------------------------------
    def step(self, pos: Vec3, grounded: bool, near_ship: bool, dt: float, ground_glow: float) -> list[ExpeditionEvent]:
        self.time += dt
        events: list[ExpeditionEvent] = []
        self._weather(events, pos, near_ship)
        deps, _, vents, r = self.nearby(pos)
        if grounded:
            for dep in deps:
                if _dist(pos, tuple(c * r for c in dep.direction)) <= PICKUP_RANGE:  # type: ignore[arg-type]
                    self.collected.add(dep.id)
                    self.carried[dep.resource] = self.carried.get(dep.resource, 0) + dep.amount
                    events.append(DepositTaken(f"COLLECTED {dep.amount} {dep.resource.upper().replace('_', ' ')}",
                                               "good", dep.resource, dep.amount))
        if near_ship:
            self.suit = min(SUIT_MAX, self.suit + RECHARGE_RATE * dt)
            self._warned = ""
            return events
        damage = self.ambient_drain()
        if grounded and ground_glow > LAVA_GLOW:
            damage += LAVA_DAMAGE
        for vent in vents:
            if self.vent_active(vent) and _dist(pos, tuple(c * r for c in vent.direction)) < VENT_RANGE:  # type: ignore[arg-type]
                damage += VENT_DAMAGE
        self.suit = max(0.0, self.suit - damage * dt)
        if self.suit <= 0.0:
            lost = sum(self.carried.values())
            self.carried.clear()
            self.suit = SUIT_MAX * 0.5
            self._warned = ""
            events.append(SuitBreach("SUIT INTEGRITY LOST - THE EMERGENCY RECALL GOT YOU BACK TO THE SHIP"
                                     + (f" ({lost} FIND{'S' if lost != 1 else ''} LOST)" if lost else ""), "danger"))
        elif self.suit < SUIT_CRITICAL and self._warned != "critical":
            self._warned = "critical"
            events.append(ExpeditionEvent("SUIT INTEGRITY CRITICAL - GET BACK TO THE SHIP", "danger"))
        elif SUIT_CRITICAL <= self.suit < SUIT_LOW and self._warned == "":
            self._warned = "low"
            events.append(ExpeditionEvent("SUIT INTEGRITY LOW", "warning"))
        return events

    def _weather(self, events: list[ExpeditionEvent], pos: Vec3, near_ship: bool) -> None:
        storms = self.hazard("storms")
        if storms > 0:
            calm, stormy = 34.0 - 16.0 * storms, 8.0 + 8.0 * storms
            cycle = calm + stormy
            active = (self.time % cycle) >= calm
            if active != self.storm_active:
                self.storm_active = active
                events.append(ExpeditionEvent("STORM RISING - SUIT DRAIN UP" if active else "THE STORM PASSES",
                                              "warning" if active else "info"))
        seismic = self.hazard("seismic")
        if seismic > 0:
            interval = 42.0 - 20.0 * seismic
            index = int(self.time // interval)
            self.quake_active = (self.time % interval) >= interval - QUAKE_SECONDS
            if self.quake_active and index != self._quake_index:
                self._quake_index = index
                s = self.surface
                damaged = not near_ship and bool(s.rocks_near(_unit(pos), 6.0, 0.4))
                if damaged:
                    self.suit = max(1.0, self.suit - QUAKE_DAMAGE * seismic)
                events.append(TremorFelt("TREMOR - DEBRIS HIT THE SUIT" if damaged else "TREMOR",
                                         "warning" if damaged else "info", damaged))

    def survey(self, pos: Vec3) -> ExpeditionEvent | None:
        """The interact key near a structure: survey it (once). ``None`` when nothing is in reach."""
        from starbound_remastered.content.structures import STRUCTURES

        site = self.site_in_reach(pos)
        if site is None:
            return None
        definition = STRUCTURES[site.kind]
        if site.id in self.discovered:
            return ExpeditionEvent(f"{definition.name.upper()} ALREADY SURVEYED")
        self.discovered.add(site.id)
        self.surveyed_now.append((site, definition))
        return StructureSurveyed(f"SURVEYED {definition.name.upper()}: {site.finding.upper()}", "good", site.id,
                                 site.kind, site.finding)

    # Saving ----------------------------------------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {"suit": self.suit, "carried": dict(self.carried), "time": self.time}

    def restore(self, data: dict) -> None:
        suit = float(data.get("suit", SUIT_MAX))
        self.suit = max(1.0, min(SUIT_MAX, suit)) if math.isfinite(suit) else SUIT_MAX
        self.carried = {str(k): int(v) for k, v in dict(data.get("carried", {})).items() if int(v) > 0}
        t = float(data.get("time", 0.0))
        self.time = t if math.isfinite(t) and t >= 0 else 0.0
