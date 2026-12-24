"""The explorer's vertical axis: planet gravity, jumping, falling and landing (no rendering).

The surface rules (``session.py``) move the explorer on the plane and stay authoritative for
collisions, hazards and pickups. This layer adds height on top: the body stands on the ground under
its plane position, can jump, and falls under the world's own gravity when it leaves the ground (a
jump, or a slope steeper than it can walk down).

Gravity is the planet profile's ``gravity`` (in g) times :data:`G_UNITS`. A jump always leaves the
ground at the same speed (the legs push as hard everywhere), so the apex height scales as ``1/g`` and
the time in the air as ``1/g``: a 0.17 g moon gives six times the height of a 1 g world and long,
floaty arcs; a 2 g world gives short hops and hard landings.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

G_UNITS = 34.0  # downward acceleration at 1 g, world units/s² (the explorer is about 6 units tall)
JUMP_HEIGHT_1G = 3.0  # apex of a standing jump at 1 g, world units
JUMP_SPEED = math.sqrt(2.0 * G_UNITS * JUMP_HEIGHT_1G)  # take-off speed, the same on every world
WINDUP_SECONDS = 0.11  # the crouch before the legs push off
MIN_GRAVITY = 0.05  # g; keeps airless rocks from launching the explorer into orbit
SNAP_MIN = 0.45  # a grounded body follows the ground down by at least this much per step
SNAP_PER_SPEED = 1.6  # ... or this many times its horizontal travel in the step
MAX_FALL_SPEED = 90.0  # units/s: suit stabilisers (and air, where there is any) cap the fall


@dataclass(frozen=True)
class Jumped:
    speed: float


@dataclass(frozen=True)
class Landed:
    impact: float  # downward speed at touchdown, units/s
    gravity: float  # in g
    airtime: float  # seconds off the ground

    @property
    def severity(self) -> float:
        """0..1: how hard the landing felt (scaled by gravity; a moon landing is always soft)."""
        return max(0.0, min(1.0, (self.impact / JUMP_SPEED) * 0.55 * math.sqrt(self.gravity)))


@dataclass(frozen=True)
class LeftGround:
    pass


BodyEvent = Jumped | Landed | LeftGround


@dataclass
class Body:
    """Height and vertical speed of the explorer. ``h`` is absolute world height."""

    gravity_g: float
    h: float = 0.0
    vh: float = 0.0
    grounded: bool = True
    windup: float = -1.0  # >= 0 while crouching before a jump (seconds into it)
    airtime: float = 0.0
    ground_time: float = 0.0  # seconds on the ground since the last landing
    prev_h: float = 0.0
    _last_xy: tuple[float, float] | None = field(default=None, repr=False)

    @property
    def gravity(self) -> float:
        """Downward acceleration in world units/s²."""
        return max(MIN_GRAVITY, self.gravity_g) * G_UNITS

    @property
    def jump_apex(self) -> float:
        return JUMP_SPEED * JUMP_SPEED / (2.0 * self.gravity)

    @property
    def jump_airtime(self) -> float:
        return 2.0 * JUMP_SPEED / self.gravity

    @property
    def winding_up(self) -> bool:
        return self.windup >= 0.0

    def place(self, x: float, y: float, ground: float) -> None:
        """Stand on the ground at a point (spawn, recovery after incapacitation)."""
        self.h = self.prev_h = ground
        self.vh = 0.0
        self.grounded = True
        self.windup = -1.0
        self.airtime = 0.0
        self._last_xy = (x, y)

    def request_jump(self) -> bool:
        """Start the crouch before a jump; only from the ground, and not twice."""
        if not self.grounded or self.winding_up:
            return False
        self.windup = 0.0
        return True

    def hop(self, speed: float) -> bool:
        """Leave the ground at once at ``speed`` (units/s upwards): a stride of the lunar lope, no crouch."""
        if not self.grounded or self.winding_up or speed <= 0:
            return False
        self.grounded = False
        self.vh = speed
        self.airtime = 0.0
        self.ground_time = 0.0
        return True

    def step(self, x: float, y: float, height_at: Callable[[float, float], float], dt: float) -> list[BodyEvent]:
        events: list[BodyEvent] = []
        self.prev_h = self.h
        ground = height_at(x, y)
        travel = 0.0
        if self._last_xy is not None:
            travel = math.hypot(x - self._last_xy[0], y - self._last_xy[1])
            if travel > 40.0:  # teleported (recovered to the ship): stand where we are now
                self.place(x, y, ground)
                return events
        self._last_xy = (x, y)
        if self.grounded:
            if self.winding_up:
                self.windup += dt
                if self.windup >= WINDUP_SECONDS:
                    self.windup = -1.0
                    self.grounded = False
                    self.vh = JUMP_SPEED
                    self.airtime = 0.0
                    self.h = ground
                    events.append(Jumped(JUMP_SPEED))
                    return events
            self.ground_time += dt
            snap = max(SNAP_MIN, travel * SNAP_PER_SPEED)
            if ground >= self.h - snap:
                self.h = ground  # walk up and down the slope
                self.vh = 0.0
                return events
            # The ground dropped away faster than a step can follow: fall.
            self.grounded = False
            self.windup = -1.0
            self.vh = 0.0
            self.airtime = 0.0
            events.append(LeftGround())
        # Airborne.
        self.airtime += dt
        self.vh = max(-MAX_FALL_SPEED, self.vh - self.gravity * dt)
        self.h += self.vh * dt
        if self.h <= ground:
            impact = max(0.0, -self.vh)
            self.h = ground
            self.vh = 0.0
            self.grounded = True
            self.ground_time = 0.0
            events.append(Landed(impact, max(MIN_GRAVITY, self.gravity_g), self.airtime))
        return events

    def interpolated(self, alpha: float) -> float:
        return self.prev_h + (self.h - self.prev_h) * alpha
