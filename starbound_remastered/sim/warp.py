"""Warp drive: faster-than-light travel inside a star system (worlds, stations, stars, sites, asteroids).

The jump drive (``sim.navigation``) covers sectors along a route and the cruise drive (``sim.cruise``) the
open space between stars; the warp drive covers a system's real distances, from ``WARP_MIN`` (20 km: closer
is flown) to ``WARP_MAX`` (500 AU).

* **Travel is logarithmic:** the bubble doubles its distance from the start, then halves its distance to
  the destination, so a hop to a moon 400,000 km away and one across a system of 30 AU both take seconds
  (``warp_seconds``) and the approach slows down visibly at the end.
* **Moving destinations:** a world or station moves while the ship is in warp (a planet ~30 km/s, a station
  in low orbit ~7.7 km/s), so the drive steers for where it is (``anchor``) and the ship drops out matching
  its velocity (``EXIT_SPEED`` towards it, relative to its frame).

* **Entering warp:** the drive turns the ship onto the destination itself (the easier rules, 1.9.0: there is no
  lining up first, and hostiles nearby no longer disrupt the bubble).
* **Refusals:** too close (``WARP_MIN``) or too far (``WARP_MAX``: use the jump drive), the jump drive charging,
  a disabled ship, not enough power (``WARP_ENERGY``) or fuel (``warp_fuel``).
* **In warp** the ship leaves normal space: it takes no collisions and can't fire or mine. It drops out
  ``exit_gap`` from the destination's surface, clear of anything solid.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

from pygame.math import Vector2

from starbound_remastered.core.units import AU

from starbound_remastered.sim.navigation import CRUISE_LIMIT

WARP_MIN = 2.0e4           # m: shorter trips are flown
WARP_MAX = 500.0 * AU      # m: longer trips are for the cruise and jump drives
WARP_ENERGY = 12.5         # power drawn to form the bubble (halved in 1.9.0)
WARP_FUEL_BASE = 0.25  # (fuel halved in 1.9.0)
WARP_FUEL_PER_DECADE = 0.3  # fuel per factor of ten in distance beyond WARP_MIN
EXIT_GAP = 3000.0          # m from the destination's surface where warp ends
EXIT_SPEED = 0.06          # share of top speed kept towards the destination when dropping out (in its frame)
SPOOL_SECONDS = 0.9        # the bubble forming (ship still in normal space, held on course)
LOG_KNEE = 1000.0          # m: the log curve's scale near the ends (smaller: a sharper start and stop)


def warp_seconds(distance: float) -> float:
    """How long a warp of ``distance`` m takes (bubble forming not included): logarithmic in distance."""
    decades = math.log10(max(distance, WARP_MIN) / WARP_MIN)
    return max(1.6, min(12.0, 1.6 + 1.25 * decades))


def warp_fuel(distance: float) -> float:
    return WARP_FUEL_BASE + WARP_FUEL_PER_DECADE * math.log10(max(distance, WARP_MIN) / WARP_MIN)


def _steepness(length: float) -> float:
    """How sharply the path's speed peaks: the distance left near either end shrinks as exp(-2q·u)."""
    return max(1.0, 0.5 * math.log(max(length, LOG_KNEE) / LOG_KNEE))


def path_share(s: float, length: float) -> float:
    """Distance along a warp path of ``length`` at eased progress ``s`` (0..1). A tanh curve: the distance
    from the start grows exponentially at first and the distance to the end shrinks exponentially at the
    last (log-distance travel), with the fastest, smooth middle in between."""
    s = max(0.0, min(1.0, s))
    q = _steepness(length)
    return length * (math.tanh(q * (2 * s - 1)) / math.tanh(q) + 1.0) / 2


def _ease(t: float) -> float:
    """Quintic smootherstep: 0 -> 1 with zero speed and acceleration at both ends."""
    t = max(0.0, min(1.0, t))
    return t * t * t * (t * (t * 6 - 15) + 10)


def _ease_speed(t: float) -> float:
    """d/dt of :func:`_ease`."""
    t = max(0.0, min(1.0, t))
    return 30 * t * t * (t - 1) * (t - 1)


@dataclass(frozen=True)
class WarpStarted:
    name: str
    distance: float


@dataclass(frozen=True)
class WarpEngaged:
    """The bubble has formed: the ship leaves normal space."""

    name: str


@dataclass(frozen=True)
class WarpCompleted:
    name: str


@dataclass(frozen=True)
class WarpCancelled:
    reason: str


WarpEvent = WarpStarted | WarpEngaged | WarpCompleted | WarpCancelled


@dataclass
class WarpDrive:
    phase: str = ""              # "" (idle), "spool", "warp"
    name: str = ""
    start: Vector2 = field(default_factory=Vector2)
    end: Vector2 = field(default_factory=Vector2)
    timer: float = 0.0
    duration: float = 0.0
    speed: float = 0.0           # current m/s relative to the start (for the HUD and the effects)
    #: Where the destination is now and how it moves: ``world -> (position, velocity)``; ``None`` for a fixed
    #: point. The drive keeps ``end`` at the same offset from it.
    anchor: Callable | None = field(default=None, repr=False)
    exit_offset: Vector2 = field(default_factory=Vector2)
    end_vel: Vector2 = field(default_factory=Vector2)  # the destination's velocity (the frame to drop into)

    @property
    def active(self) -> bool:
        return self.phase != ""

    @property
    def in_warp(self) -> bool:
        return self.phase == "warp"

    @property
    def progress(self) -> float:
        if self.phase == "warp" and self.duration > 0:
            return min(1.0, self.timer / self.duration)
        return 0.0

    @property
    def spool(self) -> float:
        """0..1 while the bubble forms, 1 in warp."""
        if self.phase == "spool":
            return min(1.0, self.timer / SPOOL_SECONDS)
        return 1.0 if self.phase == "warp" else 0.0

    @property
    def remaining(self) -> float:
        if not self.active:
            return 0.0
        length = (self.end - self.start).length()
        return length - path_share(_ease(self.progress), length)

    @property
    def peak_speed(self) -> float:
        """The fastest the bubble moves on this trip (at its middle), m/s."""
        d = (self.end - self.start).length()
        if self.duration <= 0:
            return 0.0
        q = _steepness(d)
        return d * q / math.tanh(q) * _ease_speed(0.5) / self.duration


def refusal(world, destination: Vector2) -> str:  # type: ignore[no-untyped-def]
    """Why the ship can't warp to ``destination`` now (``""`` if it can), alignment aside."""
    ship = world.ship
    distance = ship.pos.distance_to(destination)
    if world.systems.lost:
        return "SHIP DISABLED"
    if world.warp.active:
        return "ALREADY IN WARP"
    if world.cruise.active:
        return "DROP OUT OF CRUISE FIRST"
    if world.jump_charge is not None:
        return "JUMP DRIVE CHARGING"
    if distance < WARP_MIN:
        return "TOO CLOSE TO WARP"
    if distance > WARP_MAX:
        return "TOO FAR TO WARP - USE THE CRUISE OR JUMP DRIVE"
    if world.systems.energy.value < WARP_ENERGY:
        return "NOT ENOUGH POWER TO WARP"
    if world.systems.fuel.value < warp_fuel(distance):
        return "NOT ENOUGH FUEL TO WARP"
    return ""


def start(world, destination: Vector2, name: str = "", anchor: Callable | None = None) -> str:  # type: ignore[no-untyped-def]
    """Begin warping to ``destination``. ``anchor`` (``world -> (position, velocity)``) makes the drive follow a
    moving destination: the ship drops out at ``destination``'s offset from it, in its frame. Returns a
    refusal reason, or ``""`` when the drive spools up."""
    reason = refusal(world, destination)
    if reason:
        return reason
    to = Vector2(destination) - world.ship.pos
    if to.length_squared() > 1e-6:  # the drive brings the nose round onto the destination itself
        world.ship.angle = math.atan2(to.y, to.x)
    drive = world.warp
    drive.phase = "spool"
    drive.name = name
    drive.start = Vector2(world.ship.pos)
    drive.end = Vector2(destination)
    drive.anchor = anchor
    drive.end_vel = Vector2()
    if anchor is not None:
        centre, velocity = anchor(world)
        drive.exit_offset = Vector2(destination) - centre
        drive.end_vel = Vector2(velocity)
    drive.timer = 0.0
    drive.speed = world.ship.speed
    distance = drive.start.distance_to(drive.end)
    world.systems.energy.add(-WARP_ENERGY)
    world.systems.fuel.value = max(0.0, world.systems.fuel.value - warp_fuel(distance))
    world.warp_events.append(WarpStarted(name, distance))
    return ""


def cancel(world, reason: str) -> None:  # type: ignore[no-untyped-def]
    drive = world.warp
    if drive.phase == "spool":  # still in normal space: just drop the bubble
        drive.phase = ""
        drive.speed = 0.0
        drive.anchor = None
        world.warp_events.append(WarpCancelled(reason))


def _follow(world, drive: WarpDrive) -> None:  # type: ignore[no-untyped-def]
    """Keep the destination on its moving anchor."""
    if drive.anchor is None:
        return
    centre, velocity = drive.anchor(world)
    drive.end = centre + drive.exit_offset
    drive.end_vel = Vector2(velocity)


def arrival(world) -> tuple[Vector2, Vector2]:  # type: ignore[no-untyped-def]
    """Where the warp in progress drops out and the velocity it leaves the ship with (a save made in warp
    keeps the ship there, as if it had arrived: ``sim.snapshot``)."""
    drive = world.warp
    _follow(world, drive)
    path = drive.end - drive.start
    direction = path.normalize() if path.length_squared() > 1e-12 else world.ship.heading
    return Vector2(drive.end), drive.end_vel + direction * (EXIT_SPEED * world.ship.spec.max_speed)


def step(world, dt: float) -> bool:  # type: ignore[no-untyped-def]
    """Advance the drive one step. Returns ``True`` when it moved the ship (the normal flight step is skipped)."""
    drive = world.warp
    ship = world.ship
    if not drive.active:
        return False
    if drive.phase == "spool":
        drive.timer += dt
        if world.systems.lost:
            cancel(world, "SHIP DISABLED")
            return False
        if drive.timer < SPOOL_SECONDS:
            return False  # still flying normally (the autopilot holds the course)
        _follow(world, drive)
        direction = drive.end - ship.pos
        distance = direction.length()
        drive.start = Vector2(ship.pos)
        drive.phase = "warp"
        drive.timer = 0.0
        drive.duration = warp_seconds(distance)
        world.combat.clear()
        world.mining_target = None
        world.warp_events.append(WarpEngaged(drive.name))
    # In warp.
    ship.prev_pos.update(ship.pos)
    ship.prev_angle = ship.angle
    drive.timer += dt
    _follow(world, drive)
    path = drive.end - drive.start
    length = path.length()
    direction = path / length if length > 1e-6 else ship.heading
    t = drive.timer / drive.duration if drive.duration > 0 else 1.0
    exit_speed = EXIT_SPEED * ship.spec.max_speed
    if t >= 1.0:
        end, end_vel = arrival(world)
        ship.pos.update(end)
        ship.prev_pos.update(end)
        ship.vel.update(end_vel)
        drive.phase = ""
        drive.speed = 0.0
        drive.anchor = None
        world.warp_events.append(WarpCompleted(drive.name))
        return True
    s = _ease(t)
    ship.pos.update(drive.start + direction * path_share(s, length))
    ds = 1e-4
    rate = (path_share(min(1.0, s + ds), length) - path_share(max(0.0, s - ds), length)) / (
        min(1.0, s + ds) - max(0.0, s - ds))
    drive.speed = max(exit_speed, rate * _ease_speed(t) / drive.duration)
    ship.vel.update(direction * drive.speed)
    ship.angle = math.atan2(direction.y, direction.x)
    ship.thrusting = True
    ship.reversing = ship.braking = False
    return True


def exit_point(world, centre: Vector2, radius: float, gap: float = EXIT_GAP) -> Vector2:  # type: ignore[no-untyped-def]
    """Where to drop out near something at ``centre``: ``gap`` from its surface on the ship's side, nudged
    clear of anything solid there."""
    from starbound_remastered.sim.autopilot import obstacles_near

    ship = world.ship
    out = ship.pos - centre
    out = out.normalize() if out.length_squared() > 1e-6 else Vector2(1, 0)
    point = centre + out * (radius + ship.spec.radius + gap)
    for _ in range(6):
        clash = None
        for c, r in obstacles_near(world, point, 40.0):
            if c.distance_to(centre) < 0.5 and abs(r - radius) < 0.5:
                continue
            if c.distance_to(point) < r + ship.spec.radius + 12:
                clash = (c, r)
                break
        if clash is None:
            break
        c, r = clash
        away = point - c
        away = away.normalize() if away.length_squared() > 1e-6 else out
        point = c + away * (r + ship.spec.radius + 16)
    return point
