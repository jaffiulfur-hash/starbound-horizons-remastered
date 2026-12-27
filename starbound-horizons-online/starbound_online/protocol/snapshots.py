"""Snapshots: what one pilot may see of a match, packed to fit a single datagram."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field

import msgpack

from ..content import HULLS
from ..simulation.blackout import BlackoutWorld
from ..simulation.heist import HeistWorld
from ..simulation.ships import DT, ENEMY_KINDS, TAU, TICK_RATE, Ship
from ..simulation.world import World
from .wire import MAX_TRANSIENT, ProtocolError

SHIP = struct.Struct("<HBBhhhhHBBBBBBH")
SHOT = struct.Struct("<HBhhhh")
OWN = struct.Struct("<6fHB")
KINDS = (*HULLS, *ENEMY_KINDS)
PHASES = ("calm", "warning", "storm")
HOT, GUARD, CARRY, LEFT = 4, 8, 16, 32  # beside the state, in the flags byte
NOBODY = 65535
ROOM = MAX_TRANSIENT - 40  # for the frame around it


@dataclass
class ShipView:
    id: int
    kind: str
    state: int
    x: float
    y: float
    vx: float
    vy: float
    angle: float
    hull: float  # 0..1, as are the next three
    shield: float
    heat: float
    charge: float
    seconds: int  # until lost, or until back
    progress: float  # being restarted, or extracting
    beam: int
    hot: bool = False
    guard: bool = False
    carry: bool = False
    left: bool = False


@dataclass
class Snapshot:
    tick: int
    margin: int  # how many ticks early this pilot's newest input reached the host
    ships: dict[int, ShipView]
    shots: list[tuple[int, int, float, float, float, float]]  # id, team, x, y, vx, vy
    own: tuple | None  # x, y, vx, vy, angle, charge, buttons, state
    mode: dict = field(default_factory=dict)


def clamp(value: float, lo: int, hi: int) -> int:
    return int(max(lo, min(hi, round(value))))


def visible(world: World, team: int, ship: Ship) -> bool:
    return not isinstance(world, HeistWorld) or world.sees(team, ship)


def pack_ship(s: Ship) -> bytes:
    flags = s.state | HOT * s.hot | GUARD * bool(s.guard) | CARRY * bool(s.carry) | LEFT * s.gone_player
    progress = s.restart / 100 if s.state == 1 else s.hold / 3 if s.id < 100 else 0
    return SHIP.pack(s.id, KINDS.index(s.kind), flags, clamp(s.x * 10, -32767, 32767), clamp(s.y * 10, -32767, 32767),
                     clamp(s.vx * 10, -32767, 32767), clamp(s.vy * 10, -32767, 32767), int(s.angle % TAU / TAU * 65535),
                     clamp(math.ceil(s.hull / s.stats.hull * 255), 0, 255),
                     clamp(s.shield / s.stats.shield * 255, 0, 255) if s.stats.shield else 0, clamp(s.heat * 2.55, 0, 255),
                     clamp(s.charge * 2.55, 0, 255), clamp(s.timer / TICK_RATE + 0.49, 0, 255), clamp(progress * 255, 0, 255),
                     s.beam if s.beam >= 0 else NOBODY)


def mode_state(world: World, slot: int) -> list:
    if isinstance(world, HeistWorld):
        team = world.specs[slot].team
        carrier = world.ships.get(world.carrier)
        seen = carrier is None or world.sees(team, carrier)
        x, y = (round(world.core[0]), round(world.core[1])) if seen else (0, 0)
        # -2: someone has it, and your sensors don't have them
        return [world.score[0], world.score[1], world.tick, x, y, world.carrier if seen else -2, world.revealed()]
    assert isinstance(world, BlackoutWorld)
    phase, left = world.storm()
    return [world.wave, PHASES.index(phase), left, list(world.banked),
            [[w.id, round(w.x), round(w.y), round(w.scan * 100), int(w.pod) if w.scan >= 1 else -1] for w in world.wrecks],
            [[p.id, round(p.x), round(p.y), p.carrier] for p in world.pods if not p.banked]]


def encode_snapshot(world: World, slot: int, margin: int) -> bytes:
    me = world.ships[slot]
    ships = b"".join(pack_ship(s) for s in world.ships.values() if visible(world, me.team, s))
    own = OWN.pack(me.x, me.y, me.vx, me.vy, me.angle, me.charge, me.buttons, me.state)
    head = [world.tick, max(-99, min(99, margin)), own, mode_state(world, slot), ships]
    size = len(msgpack.packb(head)) + 6
    shots = []
    for b in world.bullets:
        d = (b[3] - me.x) ** 2 + (b[4] - me.y) ** 2
        if d < 1500 * 1500:
            shots.append((d, b))
    shots.sort(key=lambda item: item[0])  # when they don't all fit, the nearest matter most
    fit = max(0, (ROOM - size) // SHOT.size)
    blob = b"".join(SHOT.pack(b[0] % NOBODY, b[2], *(clamp(v * 10, -32767, 32767) for v in b[3:7])) for _, b in shots[:fit])
    return msgpack.packb([*head, blob])


def decode_snapshot(data: bytes) -> Snapshot:
    try:
        tick, margin, own, mode, ships, shots = msgpack.unpackb(data)
        views = {}
        for row in SHIP.iter_unpack(ships):
            flags = row[2]
            views[row[0]] = ShipView(
                row[0], KINDS[row[1]], flags & 3, row[3] / 10, row[4] / 10, row[5] / 10, row[6] / 10, row[7] / 65535 * TAU,
                row[8] / 255, row[9] / 255, row[10] / 255, row[11] / 255, row[12], row[13] / 255,
                -1 if row[14] == NOBODY else row[14], bool(flags & HOT), bool(flags & GUARD), bool(flags & CARRY),
                bool(flags & LEFT))
        return Snapshot(int(tick), int(margin), views,
                        [(r[0], r[1], r[2] / 10, r[3] / 10, r[4] / 10, r[5] / 10) for r in SHOT.iter_unpack(shots)],
                        OWN.unpack(own), read_mode(mode))
    except (ValueError, TypeError, IndexError, struct.error, msgpack.UnpackException) as error:
        raise ProtocolError("bad snapshot") from error


def read_mode(row: list) -> dict:
    if len(row) == 7:
        return {"score": row[:2], "tick": row[2], "core": (row[3], row[4]), "carrier": row[5], "revealed": row[6]}
    wave, phase, left, banked, wrecks, pods = row
    return {"wave": wave, "phase": PHASES[phase], "left": left * DT, "banked": banked,
            "wrecks": [tuple(w) for w in wrecks], "pods": [tuple(p) for p in pods]}


def events_for(world: World, slot: int) -> list[list]:
    """This tick's events, without the ones that would give away a ship this pilot's team can't see."""
    out = []
    for event in world.events:
        if event[0] in ("hit", "dash", "shockwave", "overheat", "respawn"):
            ship = world.ships.get(event[1])
            if ship is None or not visible(world, world.specs[slot].team, ship):
                continue
        out.append(list(event))
    return out
