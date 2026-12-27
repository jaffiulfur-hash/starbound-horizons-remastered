"""Taking part in a match: predicting your own ship, correcting it from snapshots, and smoothing everyone else's.

One thread may feed it (inputs, messages) while another draws ``view``: a lock covers the few lines they share.
"""

from __future__ import annotations

import math
import threading
from collections import deque
from dataclasses import dataclass, field

import msgpack

from ..content import DASH
from ..protocol import snapshots, wire
from ..protocol.snapshots import ShipView, Snapshot
from ..simulation.presets import make_world
from ..simulation.ships import (ABILITY, ACTIVE, AIM_STEPS, BRAKE, DASH_COST, DT, IDLE, TAU, TICK_RATE, Input, Ship, dash, move,
                                steer, wrap)
from ..simulation.world import PilotSpec

BUFFER = 40
DELAY = 4.0  # ticks behind the newest snapshot that others are drawn: room to interpolate, and for one lost packet
TARGET_MARGIN = 3.0  # ticks early inputs should reach the host
RESEND = 5  # inputs repeated in each message


@dataclass
class View:
    """Everything a frame needs. Positions are ready to draw."""

    tick: float
    ships: list[ShipView] = field(default_factory=list)
    me: ShipView | None = None
    shots: list[tuple[int, int, float, float, float]] = field(default_factory=list)  # id, team, x, y, angle
    mode: dict = field(default_factory=dict)
    age: float = 0.0  # seconds since the newest snapshot


class MatchClient:
    def __init__(self, config: dict, slot: int, generation: int = 1) -> None:
        self.config, self.slot, self.generation = config, slot, generation
        self.roster = {p["slot"]: PilotSpec.from_wire(p) for p in config["roster"]}
        self.world = make_world(config["preset"], config["seed"], list(self.roster.values()))  # for its rocks, stats and map
        self.ship: Ship = self.world.ships[slot]
        self.lock = threading.Lock()
        self.tick = 0
        self.pending: dict[int, Input] = {}
        self.sent: deque[tuple[int, Input]] = deque(maxlen=10 * TICK_RATE)  # kept for a new host after a migration
        self.snaps: deque[Snapshot] = deque(maxlen=BUFFER)
        self.snap_at = 0.0  # when the newest arrived, on the caller's clock
        self.latest = 0
        self.clock = 0.0  # when ``tick`` was stepped
        self.pace = 1.0
        self.margin = TARGET_MARGIN
        self.offset = [0.0, 0.0]  # a correction still being smoothed away
        self.before = (self.ship.x, self.ship.y, self.ship.angle)
        self.stale = self.lost = 0
        self.largest_correction = 0.0
        self.settle = 0  # the tick from which the lead may be changed at a stroke again
        self.events: deque[tuple[int, list]] = deque(maxlen=400)

    # --- the net side ---
    def step(self, buttons: int, aim: int, now: float) -> bytes | None:
        """One local tick: predict it, and return the message to send (None before the first snapshot)."""
        if not self.snaps:
            return None
        with self.lock:
            self.tick += 1
            item = (buttons, aim % AIM_STEPS)
            self.pending[self.tick] = item
            self.sent.append((self.tick, item))
            self.before = (self.ship.x, self.ship.y, self.ship.angle)
            self._predict(self.tick, item)
            self.clock = now
            self.offset[0] *= 0.84
            self.offset[1] *= 0.84
        # Speed up or slow down a touch so inputs reach the host just ahead of when it needs them.
        self.pace = 1.0 + max(-0.06, min(0.06, (TARGET_MARGIN - self.margin) * 0.012))
        first = max(1, self.tick - RESEND + 1)
        return wire.encode_inputs(self.generation, first, [self.pending.get(t, IDLE) for t in range(first, self.tick + 1)])

    @property
    def interval(self) -> float:
        """Seconds until the next local tick."""
        return DT / self.pace

    def _predict(self, tick: int, item: Input) -> None:
        ship, (buttons, aim) = self.ship, item
        if self.world.mode == "heist" and tick <= 90:
            buttons = 0
        dx, dy = steer(buttons)
        move(ship, dx, dy, bool(buttons & BRAKE), aim * TAU / AIM_STEPS, self.world.bounds, self.world.rocks_at(tick))
        if (ship.state == ACTIVE and ship.stats.utility == DASH and buttons & ~ship.buttons & ABILITY
                and ship.charge >= DASH_COST and not (ship.carry and self.world.mode == "heist")):
            dash(ship, dx, dy)
        ship.buttons = buttons

    def on_snapshot(self, message: list, now: float) -> None:
        if message[1] != self.generation or len(message) != 3 or not isinstance(message[2], bytes):
            self.stale += 1
            return
        snap = snapshots.decode_snapshot(message[2])
        if snap.tick <= self.latest:
            self.stale += 1
            return
        with self.lock:
            if self.latest:
                self.lost += max(0, (snap.tick - self.latest) // 2 - 1)
            first = not self.snaps
            self.latest, self.snap_at = snap.tick, now
            self.snaps.append(snap)
            self.margin += (snap.margin - self.margin) * 0.12
            behind = self.tick - snap.tick
            if first or behind < -2 or behind > 60:  # starting, or a long way out: jump to a sensible lead
                self.tick = snap.tick + 4
                self.margin = TARGET_MARGIN
                self.pending = {t: i for t, i in self.pending.items() if t <= self.tick}
                self.settle = snap.tick + 25
            elif snap.margin < 0 and snap.tick >= self.settle and self.tick > 30:
                skip = min(30, round(TARGET_MARGIN) - snap.margin)  # inputs come too late: get further ahead at once
                self.tick += skip
                self.margin = TARGET_MARGIN
                self.settle = snap.tick + skip + 45
            self._reconcile(snap, first)

    def _reconcile(self, snap: Snapshot, first: bool) -> None:
        ship, own, seen = self.ship, snap.own, snap.ships.get(self.slot)
        assert own is not None
        old = (ship.x, ship.y)
        ship.x, ship.y, ship.vx, ship.vy, ship.angle, ship.charge, ship.buttons, ship.state = own
        ship.carry = int(seen.carry) if seen else 0
        self.pending = {t: i for t, i in self.pending.items() if t > snap.tick}
        for tick in range(snap.tick + 1, self.tick + 1):
            self._predict(tick, self.pending.get(tick, IDLE))
        ex, ey = old[0] - ship.x, old[1] - ship.y
        size = math.hypot(ex, ey)
        if first or size > 400:  # a respawn, or the start: be there at once
            self.offset = [0.0, 0.0]
            self.before = (ship.x, ship.y, ship.angle)
        else:
            self.largest_correction = max(self.largest_correction, size)
            self.offset[0] += ex
            self.offset[1] += ey
            self.before = (self.before[0] - ex, self.before[1] - ey, self.before[2])

    def on_events(self, message: list) -> None:
        if message[1] != self.generation or len(message) != 4 or not isinstance(message[3], list):
            self.stale += 1
            return
        with self.lock:
            for event in message[3]:
                if isinstance(event, list) and event and isinstance(event[0], str):
                    self.events.append((message[2], event))

    def take_events(self) -> list[list]:
        with self.lock:
            out = [event for _, event in self.events]
            self.events.clear()
        return out

    def new_generation(self, generation: int) -> None:
        """Another host takes over: what the old one sent no longer counts, and time may run a little backwards."""
        with self.lock:
            self.generation = generation
            self.latest = 0
            self.snaps.clear()
            self.pending.clear()
            self.margin = TARGET_MARGIN

    # --- the drawing side ---
    def view(self, now: float) -> View:
        with self.lock:
            snaps = list(self.snaps)
            if not snaps:
                return View(0.0)
            newest = snaps[-1]
            age = max(0.0, now - self.snap_at)
            at = newest.tick + min(age, 0.25) * TICK_RATE - DELAY
            alpha = max(0.0, min(1.0, (now - self.clock) / DT))
            ship, before = self.ship, self.before
            mine = (before[0] + (ship.x - before[0]) * alpha + self.offset[0], before[1] + (ship.y - before[1]) * alpha + self.offset[1],
                    before[2] + wrap(ship.angle - before[2]) * alpha, ship.vx, ship.vy)
        a = b = newest
        for i in range(len(snaps) - 1, 0, -1):
            if snaps[i - 1].tick <= at:
                a, b = snaps[i - 1], snaps[i]
                break
        else:
            a = b = snaps[0]
        span = max(1, b.tick - a.tick)
        t = max(0.0, min(1.6, (at - a.tick) / span)) if a is not b else 0.0
        out = View(at, mode=newest.mode, age=age)
        for id, last in newest.ships.items():
            if id == self.slot:
                me = ShipView(**{**last.__dict__, "x": mine[0], "y": mine[1], "angle": mine[2], "vx": mine[3], "vy": mine[4]})
                out.me = me
                out.ships.append(me)
                continue
            p, q = a.ships.get(id), b.ships.get(id)
            if p is None or q is None or math.hypot(p.x - q.x, p.y - q.y) > 300:
                out.ships.append(q or last)
                continue
            out.ships.append(ShipView(**{**last.__dict__, "x": p.x + (q.x - p.x) * t, "y": p.y + (q.y - p.y) * t,
                                         "angle": p.angle + wrap(q.angle - p.angle) * t}))
        ahead = (at + DELAY - newest.tick) * DT
        out.shots = [(i, team, x + vx * ahead, y + vy * ahead, math.atan2(vy, vx)) for i, team, x, y, vx, vy in newest.shots]
        return out


def read_checkpoint(message: list) -> tuple[int, dict]:
    """``(tick, state)`` from a CHECKPOINT message."""
    if len(message) != 4 or type(message[2]) is not int or not isinstance(message[3], bytes):
        raise wire.ProtocolError("bad checkpoint")
    try:
        state = msgpack.unpackb(message[3], strict_map_key=False)
    except Exception as error:
        raise wire.ProtocolError("bad checkpoint") from error
    if not isinstance(state, dict) or state.get("tick") != message[2]:
        raise wire.ProtocolError("bad checkpoint")
    return message[2], state
