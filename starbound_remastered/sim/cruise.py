"""Cruise drive: faster-than-light travel in open space, between star systems.

Stars are light-years apart (real scale), so the cruise drive folds the space ahead of the ship: for each
unit of ``beta`` (the bubble's "speed" as a fraction of c) the ship covers ``FOLD_C`` metres per second, a
sector (ten light-years) in a couple of seconds at full throttle. Inside the bubble the ship itself moves
at ``beta`` × c relative to the folded space, which is what the pilot sees and reads: ``beta`` on the HUD,
starlight blue-shifted ahead and red-shifted behind (Doppler) and the stars crowding towards the direction
of travel (aberration), from special relativity at that ``beta``.

* **Gravity wells slow the fold:** near a star system the fold speed is held to ``APPROACH_RATE`` times the
  distance to its mass lock, so the ship decelerates smoothly (exponentially) and stops at the edge of the
  system instead of overshooting it by light-years.

* **Engaging:** anywhere, inside a star system too (the easier rules, 1.9.0): the system the ship engages in
  (``CruiseDrive.leaving``) holds neither the fold nor the drive until the ship is clear of it, so the drive
  carries the ship straight out. Hostiles nearby don't stop it. It refuses only with the warp or jump drive
  busy, a disabled ship or the tanks nearly dry.
* **Speed:** the drive raises rapidity (``atanh beta``) at ``RAPIDITY_RATE`` per second towards the
  throttle; the main-drive key raises the throttle, reverse lowers it (``BETA_MAX`` at most).
* **Steering:** the bubble points where the nose points; the ship turns with its RCS as ever.
* **Dropping out:** the cruise key, the brake, another system's mass lock ahead (the drive looks
  ``drop_distance`` ahead) or a dry tank: the bubble collapses over ``DROP_SECONDS`` and the ship is back in normal space
  with the velocity it had when it engaged. Inside the bubble nothing collides and nothing is fired.
* **Fuel:** ``CRUISE_FUEL_BASE`` + ``CRUISE_FUEL_PER_BETA`` × beta per second.

Jumps between sectors (``sim.navigation``) are unchanged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from pygame.math import Vector2

from starbound_remastered.sim.ship import ShipControls
from starbound_remastered.sim.universe.starsystem import contents_of

from starbound_remastered.core.units import AU, C
from starbound_remastered.sim.scale import SECTOR_SCALE

FOLD_C = 4000.0 * SECTOR_SCALE  # metres per second at beta = 1 (6.2e16: a sector in 1.5 s)
APPROACH_RATE = 0.6  # per second: the fold speed near a mass lock, as a share of the distance to it
BETA_MAX = 0.92
BETA_START = 0.25  # the throttle set when the drive engages
RAPIDITY_RATE = 0.16  # per second: 0 to 0.9 c in about 9 s
THROTTLE_RATE = 0.25  # beta per second while the throttle keys are held
SPOOL_SECONDS = 1.2
DROP_SECONDS = 1.5
MASS_LOCK = 0.5 * AU  # m outside a system's outermost orbit
MIN_FUEL = 2.0
CRUISE_FUEL_BASE = 0.025  # fuel halved in 1.9.0
CRUISE_FUEL_PER_BETA = 0.15


@dataclass(frozen=True)
class CruiseEngaged:
    pass


@dataclass(frozen=True)
class CruiseDropped:
    reason: str  # "" when the pilot dropped out


@dataclass
class CruiseDrive:
    state: str = "off"  # off | spool | cruise | drop
    beta: float = 0.0
    throttle: float = BETA_START
    timer: float = 0.0
    reason: str = ""
    entry_vel: Vector2 = field(default_factory=Vector2)  # velocity relative to the departure frame
    drop_from: float = 0.0
    distance: float = 0.0  # metres covered this cruise (for the log)
    fold: float = 0.0  # m/s the ship is covering now (beta × FOLD_C, held down near mass locks)
    leaving: str = ""  # the system the drive engaged in: it locks nothing until the ship is clear of it

    @property
    def active(self) -> bool:
        return self.state != "off"

    @property
    def folded(self) -> bool:
        """The ship is inside the bubble (not just spooling)."""
        return self.state in ("cruise", "drop")

    @property
    def gamma(self) -> float:
        return 1.0 / math.sqrt(max(1e-9, 1.0 - self.beta * self.beta))

    @property
    def speed(self) -> float:
        """Effective speed, m/s."""
        return self.beta * C


def drop_distance(speed: float) -> float:
    """Metres covered while the bubble collapses from fold speed ``speed`` (linear fall over DROP_SECONDS)."""
    return speed * DROP_SECONDS * 0.5


def cruise_seconds(distance: float) -> float:
    """Rough time to cruise ``distance`` m at full throttle, the slow approach included."""
    top = BETA_MAX * FOLD_C
    return distance / top + math.log(max(2.0, top / (APPROACH_RATE * MASS_LOCK))) / APPROACH_RATE + 9.0


def _reach(system: Any) -> float:
    """How far from a system's star its mass lock reaches."""
    return contents_of(system).extent + system.star.radius + MASS_LOCK


def mass_lock(world: Any, pos: Vector2, margin: float = 0.0, ignore: str = "") -> str:
    """What locks the drive at ``pos`` (empty when clear); the system ``ignore`` doesn't."""
    for system in world.nearby_systems():
        if system.id == ignore:
            continue
        reach = _reach(system) + margin
        if pos.distance_squared_to(system.pos) < reach * reach:
            return f"MASS LOCK: {system.name.upper()}"
    return ""


def locking_system(world: Any, pos: Vector2) -> str:
    """The id of the system whose mass lock ``pos`` is inside, or ``""``."""
    for system in world.nearby_systems():
        reach = _reach(system)
        if pos.distance_squared_to(system.pos) < reach * reach:
            return system.id
    return ""


def mass_lock_of(world: Any, system_id: str, pos: Vector2) -> bool:
    """Whether ``pos`` is inside the mass lock of the loaded system ``system_id``."""
    for system in world.nearby_systems():
        if system.id == system_id:
            reach = _reach(system)
            return pos.distance_squared_to(system.pos) < reach * reach
    return False


def lock_distance(world: Any, pos: Vector2, ignore: str = "") -> float:
    """How far ``pos`` is from the nearest mass lock (0 inside one)."""
    best = math.inf
    for system in world.nearby_systems():
        if system.id == ignore:
            continue
        reach = _reach(system)
        best = min(best, max(0.0, pos.distance_to(system.pos) - reach))
    return best


def refusal(world: Any) -> str:
    if world.systems.lost:
        return "SHIP DISABLED"
    if world.warp.active:
        return "WARP DRIVE BUSY"
    if world.jump_charge is not None:
        return "JUMP DRIVE CHARGING"
    if world.systems.fuel.value < MIN_FUEL:
        return "NOT ENOUGH FUEL"
    return ""


def engage(world: Any) -> str:
    """Start the drive; returns why not, or ""."""
    drive = world.cruise
    if drive.active:
        return ""
    reason = refusal(world)
    if reason:
        return reason
    drive.state, drive.timer, drive.beta, drive.reason = "spool", 0.0, 0.0, ""
    drive.throttle = BETA_START
    drive.leaving = locking_system(world, world.ship.pos)
    world.refresh_frame()
    drive.entry_vel = Vector2(world.ship.rel_vel)  # relative to the departure frame
    drive.distance = 0.0
    return ""


def drop(world: Any, reason: str = "") -> None:
    drive = world.cruise
    if drive.state == "spool":
        drive.state = "off"
        world.cruise_events.append(CruiseDropped(reason))
        return
    if drive.state == "cruise":
        drive.state, drive.timer, drive.drop_from, drive.reason = "drop", 0.0, drive.beta, reason


def step(world: Any, controls: ShipControls, dt: float) -> bool:
    """Advance the drive; True when it moved the ship this step (no normal flight, no collisions)."""
    drive = world.cruise
    if not drive.active:
        return False
    ship = world.ship
    if drive.state == "spool":
        drive.timer += dt
        if refusal(world):
            drop(world, refusal(world))
            return False
        if drive.timer >= SPOOL_SECONDS:
            drive.state = "cruise"
            world.cruise_events.append(CruiseEngaged())
        return False  # still in normal space while the bubble forms
    ship.prev_pos.update(ship.pos)
    ship.prev_angle = ship.angle
    ship.turn(controls, dt)
    if drive.state == "cruise":
        if controls.thrust:
            drive.throttle = min(BETA_MAX, drive.throttle + THROTTLE_RATE * dt)
        elif controls.reverse:
            drive.throttle = max(0.02, drive.throttle - THROTTLE_RATE * dt)
        w = math.atanh(min(drive.beta, 0.999))
        target = math.atanh(drive.throttle)
        w = min(target, w + RAPIDITY_RATE * dt) if w < target else max(target, w - RAPIDITY_RATE * 2 * dt)
        drive.beta = math.tanh(w)
        if drive.leaving and not mass_lock_of(world, drive.leaving, ship.pos):
            drive.leaving = ""  # clear of the system it left: from here on it locks like any other
        drive.fold = min(drive.beta * FOLD_C, APPROACH_RATE * lock_distance(world, ship.pos, drive.leaving) + 1.0e6)
        ahead = ship.pos + ship.heading * (drop_distance(drive.fold) + drive.fold * 0.25)
        if controls.brake:
            drop(world, "")
        elif world.systems.fuel.value <= 0:
            drop(world, "OUT OF FUEL")
        else:
            lock = mass_lock(world, ahead, ignore=drive.leaving) or mass_lock(world, ship.pos, ignore=drive.leaving)
            if lock:
                drop(world, lock)
    if drive.state == "drop":
        drive.timer += dt
        share = max(0.0, 1.0 - drive.timer / DROP_SECONDS)
        drive.beta = drive.drop_from * share
        drive.fold = min(drive.fold, drive.beta * FOLD_C,
                         APPROACH_RATE * lock_distance(world, ship.pos, drive.leaving) + 1.0e6)
    ship.pos += ship.heading * (drive.fold * dt)
    drive.distance += drive.fold * dt
    world.systems.fuel.add(-(CRUISE_FUEL_BASE + CRUISE_FUEL_PER_BETA * drive.beta) * world.systems.fuel_use * dt)
    ship.effort = 0.0
    ship.thrusting = ship.reversing = ship.braking = False
    if drive.state == "drop" and drive.timer >= DROP_SECONDS:
        drive.state, drive.beta, drive.fold, drive.leaving = "off", 0.0, 0.0, ""
        # Drop out with the speed the ship had relative to where it left, now relative to where it arrives:
        # restoring the old absolute velocity left it tens of km/s adrift of the destination's planet or
        # station (real-scale orbital speeds differ that much), streaking as if still in cruise.
        world.refresh_frame()
        ship.vel.update(drive.entry_vel + ship.frame_vel)
        world.cruise_events.append(CruiseDropped(drive.reason))
    return True
