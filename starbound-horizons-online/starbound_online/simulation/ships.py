"""Ships and how they move. ``move`` is the part clients predict, so it depends on nothing but the ship, the input and rocks."""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..content import HULLS, MODULES, SKILLS

TICK_RATE = 30
DT = 1.0 / TICK_RATE

UP, DOWN, LEFT, RIGHT, BRAKE, FIRE, ABILITY, INTERACT, SCAN = (1 << i for i in range(9))
ALLOWED_BUTTONS = (1 << 9) - 1
AIM_STEPS = 65536
TAU = math.tau
Input = tuple[int, int]  # buttons, aim (0..65535 for a full turn)
IDLE: Input = (0, 0)

ACTIVE, DOWNED, GONE, EXTRACTED = 0, 1, 2, 3  # GONE: destroyed for good, or waiting to respawn


@dataclass(frozen=True)
class Stats:
    hull: float
    shield: float
    regen: float
    delay: int
    accel: float
    top: float
    turn: float
    radius: float
    tow: float
    damage: float
    shot_speed: float
    cooldown: int
    heat: float
    spread: float
    pellets: int
    ttl: int
    utility: int
    cooling: float = 34.0
    repair: float = 1.0
    scan: float = 1.0
    storm: float = 1.0
    salvage: float = 1.0


def build_stats(hull: str, modules: dict[str, str], skills: tuple[str, ...] = ()) -> Stats:
    h = HULLS[hull]
    gun, shield, engine, tool = (MODULES[modules[s]].values for s in ("weapon", "shield", "engine", "utility"))
    bonus: dict[str, float] = {}
    for key in skills:
        for name, value in SKILLS[key].values.items():
            bonus[name] = bonus.get(name, 0.0) + value
    tow = engine["tow"]
    return Stats(
        hull=h.hull, shield=shield["shield"], regen=shield["regen"], delay=int(shield["delay"]),
        accel=h.accel * engine["accel"], top=h.top * engine["top"], turn=h.turn, radius=h.radius,
        tow=min(0.9, tow + (1 - tow) * bonus.get("tow", 0.0)), damage=gun["damage"], shot_speed=gun["speed"],
        cooldown=int(gun["cooldown"]), heat=gun["heat"], spread=gun["spread"], pellets=int(gun["pellets"]),
        ttl=int(gun["ttl"]), utility=int(tool["kind"]), cooling=34.0 * (1 + bonus.get("cooling", 0.0)),
        repair=1 + bonus.get("repair", 0.0), scan=1 + bonus.get("scan", 0.0), storm=1 - bonus.get("storm", 0.0),
        salvage=1 + bonus.get("salvage", 0.0))


ENEMY_KINDS = ("raider", "hunter")
ENEMY_STATS = {
    "raider": Stats(34, 0, 0, 0, 330, 290, 3.6, 14, 1, 6, 620, 26, 0, 0.05, 1, 36, 0),
    "hunter": Stats(70, 30, 6, 120, 360, 330, 4.0, 19, 1, 9, 700, 20, 0, 0.04, 1, 38, 0),
}


class Ship:
    """One ship's changing state. ``FIELDS`` is exactly what a checkpoint stores."""

    FIELDS = ("id", "team", "kind", "state", "x", "y", "vx", "vy", "angle", "hull", "shield", "heat", "hot", "charge",
              "gun_wait", "shield_wait", "tool_wait", "timer", "guard", "carry", "buttons", "restart", "hold", "gone_player",
              "beam", "last_hit_by", "last_hit_at", "spares")
    __slots__ = (*FIELDS, "stats")

    def __init__(self, id: int, team: int, kind: str, stats: Stats) -> None:
        self.id, self.team, self.kind, self.stats = id, team, kind, stats
        self.state = ACTIVE
        self.x = self.y = self.vx = self.vy = self.angle = 0.0
        self.hull, self.shield = stats.hull, stats.shield
        self.heat, self.hot, self.charge = 0.0, False, 100.0
        self.gun_wait = self.shield_wait = self.tool_wait = self.timer = self.guard = 0
        self.carry = 0  # id of the pod or core in tow (0: none)
        self.buttons = 0  # last tick's, to tell a press from a hold
        self.restart = self.hold = 0.0  # progress being restarted, and towards extracting
        self.gone_player = False  # the pilot left for good
        self.beam = -1  # id of the ship being repaired
        self.last_hit_by, self.last_hit_at = -1, -999
        self.spares = 0  # emergency restarts left

    def dump(self) -> list:
        return [getattr(self, name) for name in self.FIELDS]

    @classmethod
    def load(cls, row: list, stats: Stats) -> Ship:
        ship = cls.__new__(cls)
        ship.stats = stats
        for name, value in zip(cls.FIELDS, row, strict=True):
            setattr(ship, name, value)
        return ship


DASH_COST, DASH_SPEED = 50.0, 430.0


def dash(ship: Ship, dx: float, dy: float) -> None:
    """The dash thruster's kick, the way the pilot is steering (or facing). Clients predict it too."""
    ship.charge -= DASH_COST
    if not (dx or dy):
        dx, dy = math.cos(ship.angle), math.sin(ship.angle)
    ship.vx += dx * DASH_SPEED
    ship.vy += dy * DASH_SPEED


def wrap(angle: float) -> float:
    return (angle + math.pi) % TAU - math.pi


def steer(buttons: int) -> tuple[float, float]:
    """The unit vector the direction keys ask for (screen axes: y down)."""
    x = float(bool(buttons & RIGHT)) - float(bool(buttons & LEFT))
    y = float(bool(buttons & DOWN)) - float(bool(buttons & UP))
    if x and y:
        return x * 0.7071067811865476, y * 0.7071067811865476
    return x, y


def move(ship: Ship, dx: float, dy: float, brake: bool, aim: float, bounds: tuple[float, float],
         rocks: list[tuple[float, float, float, float, float]]) -> float:
    """Advance one ship by a tick. Returns the speed of any impact with a rock."""
    s = ship.stats
    if ship.state == ACTIVE:
        turn = wrap(aim - ship.angle)
        most = s.turn * DT
        ship.angle = wrap(ship.angle + (most if turn > most else -most if turn < -most else turn))
        accel = s.accel * (s.tow if ship.carry else 1.0)
        ship.vx += dx * accel * DT
        ship.vy += dy * accel * DT
        speed = math.hypot(ship.vx, ship.vy)
        top = s.top * (0.5 + 0.5 * s.tow) if ship.carry else s.top
        if brake and speed > 0:
            keep = max(0.0, speed - accel * 1.5 * DT) / speed
            ship.vx *= keep
            ship.vy *= keep
        elif speed > top:  # past top speed (a dash, a knock): it bleeds off rather than stopping dead
            keep = (top + (speed - top) * 0.93) / speed
            ship.vx *= keep
            ship.vy *= keep
    ship.vx *= 0.9925  # a little drag: ships drift for a good while
    ship.vy *= 0.9925
    ship.x += ship.vx * DT
    ship.y += ship.vy * DT
    w, h = bounds
    if abs(ship.x) > w:
        ship.x = math.copysign(w, ship.x)
        ship.vx *= -0.4
    if abs(ship.y) > h:
        ship.y = math.copysign(h, ship.y)
        ship.vy *= -0.4
    impact = 0.0
    for rx, ry, rr, rvx, rvy in rocks:
        reach = rr + s.radius
        ox, oy = ship.x - rx, ship.y - ry
        if -reach < ox < reach and -reach < oy < reach:
            gap = ox * ox + oy * oy
            if gap < reach * reach:
                gap = math.sqrt(gap) or 1e-6
                nx, ny = ox / gap, oy / gap
                ship.x, ship.y = rx + nx * reach, ry + ny * reach
                into = (ship.vx - rvx) * nx + (ship.vy - rvy) * ny
                if into < 0:
                    ship.vx -= 1.45 * into * nx
                    ship.vy -= 1.45 * into * ny
                    impact = max(impact, -into)
    return impact
