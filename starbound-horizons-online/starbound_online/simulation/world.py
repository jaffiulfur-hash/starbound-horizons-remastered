"""The fixed-step simulation every mode is built on.

It reads no clock, draws nothing and touches no network: the same seed, roster and inputs always give the same match.
``dump``/``load`` carry the whole changing state; everything else comes back from the seed.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

import msgpack

from ..content import DASH, REPAIR, SHOCKWAVE
from .ships import (ABILITY, ACTIVE, AIM_STEPS, BRAKE, DASH_COST, DOWNED, DT, ENEMY_STATS, EXTRACTED, FIRE, GONE, IDLE, TAU, TICK_RATE,
                    Input, Ship, build_stats, dash, move, steer, wrap)

MASK = (1 << 64) - 1
MAX_BULLETS = 160
ENEMY_TEAM = 9
TALLIES = ("rescues", "scans", "tows", "damage", "kills", "deaths", "repair", "restarts", "escort", "deliveries", "assists",
           "steals", "alloy", "circuits", "isotope", "bonus")


@dataclass(frozen=True)
class PilotSpec:
    """One seat in a match, fixed when the match is made."""

    slot: int
    team: int
    callsign: str
    hull: str
    modules: dict[str, str]
    skills: tuple[str, ...] = ()
    paint: str = "dusk"

    def to_wire(self) -> dict:
        return {"slot": self.slot, "team": self.team, "callsign": self.callsign, "hull": self.hull,
                "modules": dict(self.modules), "skills": list(self.skills), "paint": self.paint}

    @classmethod
    def from_wire(cls, data: dict) -> PilotSpec:
        return cls(int(data["slot"]), int(data["team"]), str(data["callsign"]), data["hull"], dict(data["modules"]),
                   tuple(data.get("skills", ())), data.get("paint", "dusk"))


class Rng:
    """splitmix64: small enough to checkpoint, the same on every platform."""

    def __init__(self, state: int) -> None:
        self.state = state & MASK

    def next(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        return z ^ (z >> 31)

    def random(self) -> float:
        return (self.next() >> 11) / (1 << 53)

    def range(self, lo: float, hi: float) -> float:
        return lo + (hi - lo) * self.random()


@dataclass
class Rock:
    """Debris on a circle round (cx, cy). Where it is depends on the tick alone, so nobody has to send it."""

    cx: float
    cy: float
    orbit: float
    phase: float
    rate: float  # radians a second
    radius: float

    def at(self, tick: int) -> tuple[float, float, float, float, float]:
        a = self.phase + self.rate * tick * DT
        c, s = math.cos(a), math.sin(a)
        v = self.orbit * self.rate
        return self.cx + c * self.orbit, self.cy + s * self.orbit, self.radius, -s * v, c * v


@dataclass
class Result:
    """How a match ended. ``winner`` is a team, or -1 (a draw, or a mode without teams)."""

    outcome: str
    winner: int
    ticks: int
    score: list[int]
    pilots: dict[int, dict]

    def to_wire(self) -> dict:
        return {"outcome": self.outcome, "winner": self.winner, "ticks": self.ticks, "score": list(self.score),
                "pilots": {str(k): v for k, v in self.pilots.items()}}


@dataclass
class World:
    seed: int
    roster: list[PilotSpec]
    preset: str = ""
    tick: int = 0
    ships: dict[int, Ship] = field(default_factory=dict)
    bullets: list[list] = field(default_factory=list)  # [id, owner, team, x, y, vx, vy, ttl, damage]
    events: list[tuple] = field(default_factory=list)  # this tick's; for the HUD and the record
    result: Result | None = None
    bounds = (2600.0, 1700.0)
    mode = ""

    def __post_init__(self) -> None:
        self.specs = {p.slot: p for p in self.roster}
        self.stats = {p.slot: build_stats(p.hull, p.modules, p.skills) for p in self.roster}
        self.rng = Rng(self.seed * 2 + 1)
        self.next_id = 1000
        self.tally = {p.slot: dict.fromkeys(TALLIES, 0.0) for p in self.roster}
        self.rocks: list[Rock] = []
        self._rock_tick, self._rock_now = -1, []
        self.build(Rng(self.seed * 2))
        for spec in self.roster:
            ship = Ship(spec.slot, spec.team, spec.hull, self.stats[spec.slot])
            self.place(ship)
            self.ships[spec.slot] = ship

    # --- for the modes to fill in ---
    def build(self, rng: Rng) -> None: ...

    def place(self, ship: Ship) -> None: ...

    def rules(self, pressed: dict[int, int], held: dict[int, int]) -> None: ...

    def on_destroyed(self, ship: Ship, by: int) -> None: ...

    def dump_mode(self) -> dict:
        return {}

    def load_mode(self, data: dict) -> None: ...

    # --- helpers ---
    def new_id(self) -> int:
        self.next_id += 1
        return self.next_id

    def rocks_at(self, tick: int) -> list[tuple[float, float, float, float, float]]:
        if tick != self._rock_tick:
            self._rock_tick, self._rock_now = tick, [rock.at(tick) for rock in self.rocks]
        return self._rock_now

    def emit(self, *event) -> None:
        self.events.append(event)

    def count(self, slot: int, name: str, amount: float = 1.0) -> None:
        if slot in self.tally:
            self.tally[slot][name] += amount

    @property
    def seconds(self) -> float:
        return self.tick * DT

    def pilots(self) -> list[Ship]:
        return [self.ships[p.slot] for p in self.roster]

    def leave(self, slot: int) -> None:
        """A pilot is gone for good: their ship no longer counts."""
        ship = self.ships.get(slot)
        if ship is not None and not ship.gone_player:
            ship.gone_player = True
            self.emit("left", slot)
            if ship.state in (ACTIVE, DOWNED):
                self.drop(ship)
                ship.state = GONE

    def drop(self, ship: Ship) -> None:
        ship.carry = 0

    # --- the tick ---
    def step(self, inputs: dict[int, Input]) -> None:
        if self.result is not None:
            return
        self.tick += 1
        self.events = []
        rocks = self.rocks_at(self.tick)
        pressed: dict[int, int] = {}
        held: dict[int, int] = {}
        frozen = self.frozen()
        for ship in list(self.ships.values()):
            if ship.state in (GONE, EXTRACTED):
                continue
            if ship.id < 100:
                buttons, aim_steps = inputs.get(ship.id, IDLE)
                if frozen:
                    buttons = 0
                aim = aim_steps * TAU / AIM_STEPS
                dx, dy = steer(buttons)
            else:
                buttons, dx, dy, aim = self.think(ship)
            pressed[ship.id], held[ship.id] = buttons & ~ship.buttons, buttons
            ship.buttons = buttons
            impact = move(ship, dx, dy, bool(buttons & BRAKE), aim, self.bounds, rocks)
            if impact > 170 and ship.id < 100:
                self.hurt(ship, (impact - 170) * 0.07, -1)
            if ship.state == ACTIVE:
                self.systems(ship, buttons, pressed[ship.id], dx, dy)
        self.fly_bullets(rocks)
        self.rules(pressed, held)

    def frozen(self) -> bool:
        return False

    def think(self, ship: Ship) -> tuple[int, float, float, float]:
        return 0, 0.0, 0.0, ship.angle

    def can_fire(self, ship: Ship) -> bool:
        return True

    def systems(self, ship: Ship, buttons: int, pressed: int, dx: float, dy: float) -> None:
        s = ship.stats
        ship.guard = max(0, ship.guard - 1)
        ship.gun_wait = max(0, ship.gun_wait - 1)
        ship.tool_wait = max(0, ship.tool_wait - 1)
        ship.heat = max(0.0, ship.heat - s.cooling * DT)
        if ship.hot and ship.heat <= 35:
            ship.hot = False
        if ship.shield_wait > 0:
            ship.shield_wait -= 1
        elif ship.shield < s.shield:
            ship.shield = min(s.shield, ship.shield + s.regen * DT)
        if buttons & FIRE and not ship.gun_wait and not ship.hot and self.can_fire(ship):
            self.shoot(ship)
        ship.beam = -1
        using = False
        if s.utility == REPAIR and buttons & ABILITY and ship.charge > 0 and not ship.tool_wait:
            using = self.repair(ship)
        elif s.utility == DASH and pressed & ABILITY and ship.charge >= DASH_COST and not (ship.carry and self.mode == "heist"):
            dash(ship, dx, dy)
            self.emit("dash", ship.id)
        elif s.utility == SHOCKWAVE and pressed & ABILITY and ship.charge >= 100:
            ship.charge = 0
            self.shockwave(ship)
        if using:
            ship.charge = max(0.0, ship.charge - 22 * DT)
            if ship.charge <= 0:
                ship.tool_wait = 45
        else:
            ship.charge = min(100.0, ship.charge + 13 * DT)

    def shoot(self, ship: Ship) -> None:
        s = ship.stats
        ship.gun_wait = s.cooldown
        ship.guard = 0
        if ship.id < 100:
            ship.heat += s.heat
            if ship.heat >= 100:
                ship.heat, ship.hot = 100.0, True
                self.emit("overheat", ship.id)
        for i in range(s.pellets):
            if len(self.bullets) >= MAX_BULLETS:
                break
            a = ship.angle + (self.rng.range(-s.spread, s.spread) if s.pellets == 1
                              else (i / (s.pellets - 1) - 0.5) * 2 * s.spread)
            c, n = math.cos(a), math.sin(a)
            self.bullets.append([self.new_id(), ship.id, ship.team, ship.x + c * (s.radius + 6), ship.y + n * (s.radius + 6),
                                 c * s.shot_speed + ship.vx * 0.5, n * s.shot_speed + ship.vy * 0.5, s.ttl, s.damage])

    def repair(self, ship: Ship) -> bool:
        best, best_d = None, 330.0
        for other in self.ships.values():
            if other is ship or other.team != ship.team or other.id >= 100 or other.state not in (ACTIVE, DOWNED):
                continue
            if other.state == ACTIVE and other.hull >= other.stats.hull:
                continue
            d = math.hypot(other.x - ship.x, other.y - ship.y)
            if d < best_d:
                best, best_d = other, d
        rate = 15.0 * ship.stats.repair
        if best is None:
            if ship.hull >= ship.stats.hull:
                return False
            ship.hull = min(ship.stats.hull, ship.hull + rate * 0.4 * DT)
            ship.beam = ship.id
            return True
        ship.beam = best.id
        if best.state == DOWNED:
            self.add_restart(best, ship, 34 * ship.stats.repair * DT)
        else:
            before = best.hull
            best.hull = min(best.stats.hull, best.hull + rate * DT)
            self.count(ship.id, "repair", best.hull - before)
        return True

    def add_restart(self, ship: Ship, by: Ship, amount: float) -> None:
        ship.restart += amount
        if ship.restart >= 100:
            ship.state, ship.restart, ship.timer = ACTIVE, 0.0, 0
            ship.hull, ship.shield, ship.guard = ship.stats.hull * 0.5, 0.0, 45
            self.count(by.id, "restarts")
            self.emit("restarted", ship.id, by.id)

    def shockwave(self, ship: Ship) -> None:
        self.emit("shockwave", ship.id)
        for other in list(self.ships.values()):
            if other.team == ship.team or other.state != ACTIVE:
                continue
            ox, oy = other.x - ship.x, other.y - ship.y
            d = math.hypot(ox, oy)
            if 0 < d < 300:
                push = 520 * (1 - d / 300) + 120
                other.vx += ox / d * push
                other.vy += oy / d * push
                self.hurt(other, 10, ship.id)
        self.bullets = [b for b in self.bullets if b[2] == ship.team or math.hypot(b[3] - ship.x, b[4] - ship.y) > 300]

    def fly_bullets(self, rocks: list) -> None:
        if not self.bullets:
            return
        targets = [s for s in self.ships.values() if s.state == ACTIVE]
        kept = []
        for b in self.bullets:
            x0, y0 = b[3], b[4]
            sx, sy = b[5] * DT, b[6] * DT
            b[3], b[4], b[7] = x0 + sx, y0 + sy, b[7] - 1
            if b[7] <= 0:
                continue
            length = sx * sx + sy * sy
            hit = None
            for ship in targets:
                if ship.team == b[2] or ship.state != ACTIVE:
                    continue
                # nearest point on this tick's path, so fast shots can't pass through
                t = max(0.0, min(1.0, ((ship.x - x0) * sx + (ship.y - y0) * sy) / length))
                ox, oy = x0 + sx * t - ship.x, y0 + sy * t - ship.y
                if ox * ox + oy * oy < (ship.stats.radius + 4) ** 2:
                    hit = ship
                    break
            if hit is not None:
                self.hurt(hit, b[8], b[1])
                continue
            x, y = b[3], b[4]
            for rx, ry, rr, _, _ in rocks:
                if -rr < x - rx < rr and (x - rx) ** 2 + (y - ry) ** 2 < rr * rr:
                    break
            else:
                kept.append(b)
        self.bullets = kept

    def hurt(self, ship: Ship, amount: float, by: int) -> None:
        if ship.guard or ship.state != ACTIVE or amount <= 0:
            return
        if by >= 0 and ship.id != by:
            ship.last_hit_by, ship.last_hit_at = by, self.tick
            self.count(by, "damage", min(amount, ship.shield + ship.hull))
        ship.shield_wait = ship.stats.delay
        soaked = min(ship.shield, amount)
        ship.shield -= soaked
        ship.hull -= amount - soaked
        self.emit("hit", ship.id, by, round(amount))
        if ship.hull <= 0:
            ship.hull = 0.0
            if by < 0 and self.tick - ship.last_hit_at < 5 * TICK_RATE:
                by = ship.last_hit_by  # finished off by a rock or the storm just after someone hit it
            self.count(ship.id, "deaths")
            self.count(by, "kills")
            self.emit("destroyed", ship.id, by)
            self.on_destroyed(ship, by)

    def chase(self, ship: Ship, target: Ship, standoff: float) -> tuple[int, float, float, float]:
        """Fly at a target, hold off at ``standoff``, lead the shot and fire when lined up."""
        ox, oy = target.x - ship.x, target.y - ship.y
        d = math.hypot(ox, oy) or 1.0
        lead = d / max(1.0, ship.stats.shot_speed)
        aim = math.atan2(oy + target.vy * lead * 0.7, ox + target.vx * lead * 0.7)
        side = 1 if ship.id % 2 else -1
        push = 1.0 if d > standoff else -0.6
        dx, dy = ox / d * push - oy / d * 0.45 * side, oy / d * push + ox / d * 0.45 * side
        size = math.hypot(dx, dy)
        lined_up = abs(wrap(aim - ship.angle)) < 0.16
        return (FIRE if d < 560 and lined_up else 0), dx / size, dy / size, aim

    # --- saving ---
    def dump(self) -> dict:
        return {"seed": self.seed, "tick": self.tick, "rng": self.rng.state, "next_id": self.next_id,
                "ships": [s.dump() for s in self.ships.values()], "bullets": [list(b) for b in self.bullets],
                "tally": {str(k): list(v.values()) for k, v in self.tally.items()}, "mode": self.dump_mode()}

    def load(self, data: dict) -> None:
        if data["seed"] != self.seed:
            raise ValueError("a checkpoint from another match")
        self.tick, self.next_id = data["tick"], data["next_id"]
        self.rng.state = data["rng"]
        self.ships = {row[0]: Ship.load(row, self.stats.get(row[0]) or ENEMY_STATS[row[2]]) for row in data["ships"]}
        self.bullets = [list(b) for b in data["bullets"]]
        self.tally = {int(k): dict(zip(TALLIES, v, strict=True)) for k, v in data["tally"].items()}
        self.events, self.result = [], None
        self.load_mode(data["mode"])

    def pack(self) -> bytes:
        return msgpack.packb(self.dump())

    def digest(self) -> str:
        return hashlib.sha256(self.pack()).hexdigest()[:32]
