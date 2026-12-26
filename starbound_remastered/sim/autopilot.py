"""Ship orders for mouse flight: approach, orbit, keep at range, fly in a direction, stop, mine, dock,
land and attack.

The autopilot never moves the ship itself. Each fixed step it turns the current order into the same
:class:`ShipControls` the keys produce (turn left or right, thrust, brake, mining laser, cannon), so the
flight rules, fuel and power use, collisions and saves are exactly those of manual flight. The ship
flies "nose first": it turns towards the change of velocity it needs, thrusts when it is lined up,
and brakes when it has to lose speed.

Targets are referred to by kind and id (:class:`TargetRef`) and looked up again every step
(:func:`resolve`), because belt rocks and worlds move along their orbits and fragments drift.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from pygame.math import Vector2

from starbound_remastered.sim.landing import LANDING_ALTITUDE, check_landing
from starbound_remastered.sim.mining import CargoFull
from starbound_remastered.sim.ship import Ship, ShipControls
from starbound_remastered.sim.station import DOCK_RANGE
from starbound_remastered.sim.universe.starsystem import contents_of

#: Order kinds, in the order the context menu lists them.
ORDER_KINDS = ("warp", "mine", "approach", "orbit", "keep_range", "dock", "land", "attack", "align", "stop")
ORDER_LABELS = {
    "mine": "Mine", "approach": "Approach", "orbit": "Orbit", "keep_range": "Keep at range", "dock": "Dock",
    "land": "Land", "attack": "Attack", "align": "Fly here", "stop": "Stop ship", "warp": "Warp to",
    "invite": "Invite to fleet",  # multiplayer only: not a flight order, the menu sends it to the server
}
APPROACH_GAP = 22.0       # an approach stops this far from the target's surface
ORBIT_DISTANCE = 45.0     # default orbit and keep-at-range distances, from the target's surface
KEEP_DISTANCE = 90.0
ATTACK_DISTANCE = 110.0
ATTACK_FIRE_RANGE = 300.0
ATTACK_FIRE_ANGLE = 0.09  # radians: fire when the nose is this close to the lead point
BRAKE_MARGIN = 0.7        # plan stops with this share of the brake's deceleration
DV_DEADBAND = 3.0         # px/s of velocity error the autopilot lets go
AIM_ANGLE = 0.32          # thrust only when the nose is within this of the wanted direction (radians)
MINE_HEAT_HIGH = 88.0     # the autopilot lets the laser cool from here ...
MINE_HEAT_RESUME = 30.0   # ... down to here, so it never overheats and locks
MINE_DRIFT = 16.0         # relative speed above which mining pauses to hold position
FRAGMENT_FOLLOW = 160.0   # after a rock breaks, mine the nearest fragment within this of it
STOPPED_SPEED = 0.8
SETTLE_RATE = 0.8          # 1/s: close to its distance the ship eases in at this share of the gap a second
HOLD_SPEED = 0.3           # m/s: on station, the autopilot brakes off any drift above this
AVOID_MARGIN = 10.0       # extra clearance kept from obstacles
AVOID_LOOKAHEAD = 70.0    # px ahead of the ship checked for obstacles, plus 1.4 s of travel
BLOCKED_SECONDS = 0.6     # mining: another rock in the beam's way this long -> circle round for a clear line


@dataclass(frozen=True)
class TargetRef:
    """Something an order is about: ``kind`` is rock, body (planet, moon, station), enemy, poi or field (a belt's
    asteroid field: its centre, at the field's reach)."""

    kind: str
    id: str
    name: str = ""
    station: bool = False
    landable: bool = False


@dataclass(frozen=True)
class Track:
    """Where a target is this step."""

    pos: Vector2
    vel: Vector2
    radius: float


@dataclass
class Order:
    kind: str
    target: TargetRef | None = None
    direction: Vector2 | None = None
    distance: float = 0.0  # orbit and keep-at-range: from the target's surface
    point: Vector2 | None = None  # warp to a point in space (no target)
    name: str = ""                # warp to a point: what to call it

    @property
    def label(self) -> str:
        name = self.target.name if self.target is not None else self.name
        return f"{ORDER_LABELS.get(self.kind, self.kind)} {name}".strip()


@dataclass(frozen=True)
class OrderEvent:
    """Something the flight scene should tell the pilot or act on.

    ``kind`` is ``done`` (the order finished or was refused; ``text`` says why), ``dock`` or ``land``
    (in position: the scene should dock or land now)."""

    kind: str
    text: str = ""
    good: bool = True


# Lookup ------------------------------------------------------------------------------------------------------
def resolve(world, ref: TargetRef, at: float | None = None) -> Track | None:  # type: ignore[no-untyped-def]
    """Where ``ref`` is now, or ``None`` when it is gone (mined out, destroyed, out of the loaded area).
    ``at``: the simulation time for orbiting things (the interface passes the interpolated render time)."""
    t = world.elapsed if at is None else at
    if ref.kind == "rock":
        if ref.id in world.mining.destroyed:
            return None
        for fragment in world.mining.fragments:
            if fragment.id == ref.id:
                return Track(Vector2(fragment.pos), Vector2(fragment.vel), fragment.radius)
        found = world.belt_rock(ref.id)
        if found is not None:
            system, _, _, rock = found
            return Track(rock.position(system.pos, t), rock.velocity(t), rock.radius)
        for sector in world.nearby_sectors():
            for rock in sector.asteroids:
                if rock.id == ref.id:
                    return Track(Vector2(rock.pos), Vector2(), rock.radius)
        return None
    if ref.kind == "body":
        for system in world.nearby_systems():
            for body in contents_of(system).solid_bodies():
                if body.id == ref.id:
                    return Track(body.position(system.pos, t), body.velocity(t), body.radius)
        return None
    if ref.kind == "enemy":
        for enemy in world.combat.enemies:
            if enemy.id == ref.id:
                return Track(Vector2(enemy.pos), Vector2(enemy.vel), enemy.cls.radius)
        return None
    if ref.kind == "star":
        for system in world.nearby_systems():
            if system.id == ref.id:
                return Track(Vector2(system.pos), Vector2(), system.star.radius)
        return None
    if ref.kind == "field":
        found = world.find_field(ref.id)
        if found is None:
            return None
        system, f = found
        return Track(f.position(system.pos, t), f.velocity(t), f.radius)
    if ref.kind == "poi":
        for poi in world.nearby_pois():
            if poi.id == ref.id:
                return Track(Vector2(poi.pos), Vector2(), min(poi.radius, 60.0))
        return None
    if ref.kind == "pilot":
        # Other players' ships in multiplayer: the network session keeps ``world.pilots`` (id -> Track).
        track = getattr(world, "pilots", {}).get(ref.id)
        return Track(Vector2(track.pos), Vector2(track.vel), track.radius) if track is not None else None
    return None


def _anchor(ref: TargetRef, last: Track):  # type: ignore[no-untyped-def]
    """A warp anchor following ``ref`` (``world -> (position, velocity)``); keeps its last place if it is lost."""
    memory = [last]

    def where(world):  # type: ignore[no-untyped-def]
        track = resolve(world, ref)
        if track is not None:
            memory[0] = track
        return memory[0].pos, memory[0].vel
    return where


def orders_for(ref: TargetRef | None, world=None, point: Vector2 | None = None) -> list[str]:  # type: ignore[no-untyped-def]
    """The orders the context menu offers for a target (``None``: empty space, at ``point`` if known).
    *Warp to* comes first when the target is within warp range."""
    from starbound_remastered.sim.warp import WARP_MAX, WARP_MIN

    def warpable(pos: Vector2 | None, radius: float = 0.0) -> bool:
        if world is None or pos is None:
            return False
        d = world.ship.pos.distance_to(pos) - radius
        return WARP_MIN <= d <= WARP_MAX

    if ref is None:
        return (["warp"] if warpable(point) else []) + ["align", "stop"]
    track = resolve(world, ref) if world is not None else None
    warp = ["warp"] if track is not None and warpable(track.pos, track.radius) else []
    if ref.kind == "star":
        return warp + ["keep_range"]  # never "approach" a star: its heat would cook the hull
    return warp + _orders_near(ref)


def _orders_near(ref: TargetRef) -> list[str]:
    if ref.kind == "rock":
        return ["mine", "approach", "orbit", "keep_range"]
    if ref.kind == "enemy":
        return ["attack", "approach", "orbit", "keep_range"]
    if ref.kind == "pilot":
        return ["approach", "orbit", "keep_range", "invite"]
    if ref.kind == "body":
        first = ["dock"] if ref.station else ["land"] if ref.landable else []
        return first + ["approach", "orbit", "keep_range"]
    return ["approach", "orbit", "keep_range"]


def default_distance(kind: str) -> float:
    return {"orbit": ORBIT_DISTANCE, "keep_range": KEEP_DISTANCE, "attack": ATTACK_DISTANCE}.get(kind, 0.0)


# Steering ----------------------------------------------------------------------------------------------------
def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def stopping_speed(gap: float, decel: float) -> float:
    """The fastest closing speed from which the ship can still stop within ``gap``."""
    return math.sqrt(2.0 * decel * max(0.0, gap))


def steer(ship: Ship, v_des: Vector2, dt: float, face: Vector2 | None = None) -> ShipControls:
    """Controls that move the ship's velocity towards ``v_des``.

    Turns the nose towards the needed change of velocity and thrusts once lined up; brakes when the
    velocity has to shrink (the brake works whatever the heading). With nothing to correct, the
    nose turns towards ``face`` if given. Speeds are judged in the ship's local frame (a planet's or a
    station's orbital motion is not "speed" to lose)."""
    spec = ship.spec
    frame = ship.frame_vel
    vel = ship.vel - frame
    v_des = v_des - frame
    dv = v_des - vel
    speed = vel.length()
    brake = False
    want: Vector2 | None = None
    if dv.length() > DV_DEADBAND:
        want = dv
        # Losing speed: the needed change points against the motion.
        if speed > DV_DEADBAND and dv.dot(vel) < -0.5 * dv.length() * speed and v_des.length() < speed:
            brake = True
            if face is not None:
                want = face
            elif speed - v_des.length() > FLIP_SPEED:
                want = -vel  # a lot to lose: tail-first, so the brake burns the main drive
            else:
                want = v_des if v_des.length() > DV_DEADBAND else None
    else:
        # On station (not under way): stop the last drift, which nothing else damps along the nose.
        brake = v_des.length() <= DV_DEADBAND and speed > HOLD_SPEED
        if face is not None:
            want = face
    rotate_left = rotate_right = thrust = False
    if want is not None and want.length_squared() > 1e-9:
        err = _wrap(math.atan2(want.y, want.x) - ship.angle)
        turn = turn_towards(ship, err, dt)
        rotate_right, rotate_left = turn > 0, turn < 0  # the rules turn clockwise on screen for positive angles
        if not brake and dv.length() > DV_DEADBAND and abs(_wrap(math.atan2(dv.y, dv.x) - ship.angle)) < AIM_ANGLE:
            thrust = True
    return ShipControls(thrust=thrust, rotate_left=rotate_left, rotate_right=rotate_right, brake=brake)


FLIP_SPEED = 30.0  # m/s: faster than this, a stop turns tail-first to burn the main drive


def full_stop(ship: Ship, dt: float) -> ShipControls:
    """Kill the ship's velocity: the brake burns every thruster against it, and from speed the ship also
    turns tail-first so that burn is the main drive rather than the weaker reverse thrusters."""
    speed = ship.rel_speed
    if speed <= FLIP_SPEED:
        return ShipControls(brake=True)
    retro = -ship.rel_vel
    turn = turn_towards(ship, _wrap(math.atan2(retro.y, retro.x) - ship.angle), dt)
    return ShipControls(brake=True, rotate_right=turn > 0, rotate_left=turn < 0)


def turn_towards(ship: Ship, err: float, dt: float) -> int:
    """Which way to push the stick (+1 clockwise, -1, or 0) to swing the nose through ``err`` radians and
    stop there. The ship has angular momentum: ease off while the RCS thrusters can still stop the spin in
    the angle left (a pilot letting go early), and with flight assist off, counter-steer to stop it."""
    alpha = ship.spec.turn_accel * ship.mass_ratio
    spin = ship.spin
    if abs(err) < 1e-3 and abs(spin) < alpha * dt:
        return 0
    want = math.copysign(min(ship.spec.turn_rate, math.sqrt(2.0 * alpha * abs(err)) * 0.85), err)
    if ship.assist:
        # Assist flies ±turn_rate while held and stops the spin when let go.
        stopping = spin * spin / (2.0 * alpha)
        if err * spin > 0 and abs(err) <= stopping + abs(spin) * dt:
            return 0
        return 1 if err > 0 and abs(err) > alpha * dt * dt else -1 if err < 0 and abs(err) > alpha * dt * dt else 0
    diff = want - spin
    if abs(diff) < alpha * dt * 0.5:
        return 0
    return 1 if diff > 0 else -1


def planned_decel(ship: Ship) -> float:
    """The deceleration to plan stops with: a full hold makes the ship heavier and its brakes weaker."""
    return ship.spec.brake_decel * min(1.0, ship.mass_ratio) * BRAKE_MARGIN


def range_velocity(ship: Ship, track: Track, distance: float, cruise: float) -> Vector2:
    """Velocity that brings the ship to ``distance`` from the target's surface and holds it there."""
    offset = track.pos - ship.pos
    d = offset.length()
    if d < 1e-6:
        return Vector2(track.vel)
    direction = offset / d
    gap = d - track.radius - ship.spec.radius - distance
    decel = planned_decel(ship)
    if gap >= 0:
        # The stopping curve is infinitely steep at the end: following it to zero, the ship hunted to and fro.
        closing = min(cruise, stopping_speed(gap, decel), gap * SETTLE_RATE)
    else:
        closing = -min(cruise * 0.5, -gap * SETTLE_RATE)
    return track.vel + direction * closing


def orbit_velocity(ship: Ship, track: Track, distance: float, sign: float, cruise: float) -> Vector2:
    offset = ship.pos - track.pos
    d = offset.length() or 1e-6
    radial = offset / d
    tangent = Vector2(-radial.y, radial.x) * sign
    radius = track.radius + ship.spec.radius + distance
    # The thrust has to supply the centripetal pull, with room to spare for corrections.
    orbit_speed = min(cruise * 0.6, math.sqrt(0.35 * ship.spec.thrust * min(1.0, ship.mass_ratio) * radius))
    error = d - radius
    decel = planned_decel(ship)
    inward = math.copysign(min(cruise, stopping_speed(abs(error), decel)), error)
    tangential = orbit_speed * max(0.0, 1.0 - abs(error) / (radius * 2.0))
    v = tangent * tangential - radial * inward
    if v.length() > cruise:
        v.scale_to_length(cruise)
    return track.vel + v


# Obstacles ---------------------------------------------------------------------------------------------------
def obstacles_near(world, pos: Vector2, reach: float) -> list[tuple[Vector2, float]]:  # type: ignore[no-untyped-def]
    """Solid circles within ``reach`` of ``pos``: stars, solid points of interest, field rocks, fragments,
    worlds, stations and belt rocks."""
    found: list[tuple[Vector2, float]] = []
    destroyed = world.mining.destroyed
    t = world.elapsed
    for sector in world.nearby_sectors():
        for centre, radius in sector.obstacles(skip=destroyed):
            if abs(centre.x - pos.x) <= reach + radius and abs(centre.y - pos.y) <= reach + radius:
                found.append((centre, radius))
        for system in sector.systems:
            contents = contents_of(system)
            distance = pos.distance_to(system.pos)
            if distance > contents.extent + reach:
                continue
            for body in contents.solid_bodies():
                if body.parent is None and abs(body.orbit.radius - distance) > body.radius + reach:
                    continue
                centre = body.position(system.pos, t)
                if centre.distance_to(pos) <= reach + body.radius:
                    found.append((centre, body.radius))
            for belt in contents.belts:
                if belt.inner - reach <= distance <= belt.outer + reach:
                    for rock in belt.rocks:
                        if abs(rock.orbit.radius - distance) <= rock.radius + reach and rock.id not in destroyed:
                            centre = rock.position(system.pos, t)
                            if centre.distance_to(pos) <= reach + rock.radius:
                                found.append((centre, rock.radius))
    for fragment in world.mining.fragments:
        if fragment.id not in destroyed and fragment.pos.distance_to(pos) <= reach + fragment.radius:
            found.append((Vector2(fragment.pos), fragment.radius))
    return found


def _free_distance(origin: Vector2, direction: Vector2, circles: list[tuple[Vector2, float]], limit: float) -> float:
    """How far the ship can go along ``direction`` before touching one of the (inflated) circles."""
    best = limit
    for centre, radius in circles:
        rel = centre - origin
        along = rel.dot(direction)
        if along < -radius:
            continue
        d2 = rel.length_squared()
        if d2 <= radius * radius:
            if along > 0:  # inside its clearance and heading further in
                return 0.0
            continue
        lateral2 = d2 - along * along
        if lateral2 >= radius * radius or along <= 0:
            continue
        hit = along - math.sqrt(radius * radius - lateral2)
        if hit < best:
            best = hit
    return max(0.0, best)


def avoid(world, ship: Ship, v_des: Vector2, target: Track | None = None) -> Vector2:  # type: ignore[no-untyped-def]
    """``v_des`` turned onto the nearest heading with a clear path (the target itself is not an obstacle).

    Fans out from the wanted heading in 15° steps either side and takes the first that is clear for the
    look-ahead distance (or up to the target); if none is, the one with the most room, more slowly."""
    base = target.vel if target is not None else Vector2(ship.frame_vel)
    rel_des = v_des - base
    speed = rel_des.length()
    if speed < 5.0:
        return v_des
    direction = rel_des / speed
    lookahead = AVOID_LOOKAHEAD + max(speed, ship.rel_speed) * 1.4
    pad = ship.spec.radius + AVOID_MARGIN
    circles = []
    for centre, radius in obstacles_near(world, ship.pos, lookahead + 40.0):
        if target is not None and centre.distance_to(target.pos) < 0.5 and abs(radius - target.radius) < 0.5:
            continue
        circles.append((centre, radius + pad))
    if not circles:
        return v_des
    need = lookahead
    if target is not None:
        need = min(need, max(0.0, ship.pos.distance_to(target.pos) - target.radius))
    if _free_distance(ship.pos, direction, circles, need) >= need:
        return v_des
    best = None
    for k in range(1, 13):
        for sign in (1, -1):
            cand = direction.rotate_rad(sign * k * math.radians(15))
            free = _free_distance(ship.pos, cand, circles, need)
            if free >= need:
                return base + cand * speed
            if best is None or free > best[0]:
                best = (free, cand)
    free, cand = best  # type: ignore[misc]
    slow = min(speed, max(15.0, stopping_speed(free, planned_decel(ship))))
    return base + cand * slow


# The autopilot -------------------------------------------------------------------------------------------------
@dataclass
class Autopilot:
    order: Order | None = None
    status: str = ""          # one line for the HUD
    phase: str = ""           # mine: "approach", "align", "cutting", "cooling", "power"
    _orbit_sign: float = 1.0
    _last_pos: Vector2 | None = None
    _cooling: bool = False
    _blocked: float = 0.0
    _warp_dest: Vector2 | None = None
    _warp_started: bool = False
    events: list[OrderEvent] = field(default_factory=list)

    @property
    def active(self) -> bool:
        return self.order is not None

    def shift(self, shift: Vector2) -> None:
        """The world's floating origin moved by ``shift``: move the points this autopilot keeps."""
        if self.order is not None and self.order.point is not None:
            self.order.point = self.order.point - shift
        if self._warp_dest is not None:
            self._warp_dest = self._warp_dest - shift
        if self._last_pos is not None:
            self._last_pos = self._last_pos - shift

    def command(self, order: Order, world=None) -> None:  # type: ignore[no-untyped-def]
        if order.kind in ("orbit", "keep_range", "attack") and order.distance <= 0:
            order.distance = default_distance(order.kind)
        if order.target is not None and order.target.kind == "star" and order.kind == "keep_range":
            from starbound_remastered.sim.survival import star_standoff

            system = next((s for s in world.nearby_systems() if s.id == order.target.id), None) \
                if world is not None else None
            order.distance = max(order.distance, star_standoff(system.star) if system is not None else 1.0e10)
        if order.direction is not None and order.direction.length_squared() > 0:
            order.direction = order.direction.normalize()
        self.order = order
        self.phase = ""
        self._cooling = False
        self._blocked = 0.0
        self._warp_dest = None
        self._warp_started = False
        self._last_pos = None
        self.status = order.label.upper()
        if world is not None and order.kind == "orbit" and order.target is not None:
            track = resolve(world, order.target)
            if track is not None:
                offset = world.ship.pos - track.pos
                cross = offset.x * (world.ship.vel.y - track.vel.y) - offset.y * (world.ship.vel.x - track.vel.x)
                self._orbit_sign = 1.0 if cross >= 0 else -1.0

    def cancel(self, text: str = "") -> None:
        if self.order is not None and text:
            self.events.append(OrderEvent("done", text, good=False))
        self.order = None
        self.status = ""
        self.phase = ""

    def _finish(self, text: str, good: bool = True) -> None:
        self.events.append(OrderEvent("done", text, good))
        self.order = None
        self.status = ""
        self.phase = ""

    def take_events(self) -> list[OrderEvent]:
        out, self.events = self.events, []
        return out

    def step(self, world, dt: float) -> ShipControls:  # type: ignore[no-untyped-def]
        """Controls for this fixed step (all off when there is no order)."""
        order = self.order
        if order is None:
            return ShipControls()
        ship = world.ship
        cruise = ship.spec.max_speed
        kind = order.kind
        if kind == "stop":
            if ship.rel_speed <= STOPPED_SPEED:
                self._finish("SHIP STOPPED")
                return ShipControls()
            self.status = f"STOPPING · {ship.rel_speed:.0f} m/s"
            return full_stop(ship, dt)
        if kind == "align":
            direction = order.direction or ship.heading
            self.status = "FLYING IN DIRECTION"
            return steer(ship, avoid(world, ship, ship.frame_vel + direction * cruise), dt)
        if kind == "warp":
            return self._warp(world, dt)
        if order.target is None:
            self._finish("NO TARGET", good=False)
            return ShipControls()
        track = resolve(world, order.target)
        if kind == "mine":
            return self._mine(world, track, dt)
        if track is None:
            self._finish(f"{order.target.name.upper() or 'TARGET'} LOST", good=False)
            return ShipControls()
        self._last_pos = Vector2(track.pos)
        name = order.target.name.upper()
        surface = ship.pos.distance_to(track.pos) - track.radius - ship.spec.radius
        if kind == "approach":
            self.status = f"APPROACHING {name} · {max(0.0, surface):.0f} m"
            return steer(ship, avoid(world, ship, range_velocity(ship, track, APPROACH_GAP, cruise), track), dt,
                         face=track.pos - ship.pos)
        if kind == "keep_range":
            self.status = f"KEEPING {order.distance:.0f} m FROM {name}"
            return steer(ship, avoid(world, ship, range_velocity(ship, track, order.distance, cruise), track), dt,
                         face=track.pos - ship.pos)
        if kind == "orbit":
            self.status = f"ORBITING {name} AT {order.distance:.0f} m"
            return steer(ship, avoid(world, ship, orbit_velocity(ship, track, order.distance, self._orbit_sign, cruise),
                                     track), dt)
        if kind == "dock":
            return self._dock(world, track, name, surface, dt)
        if kind == "land":
            return self._land(world, track, name, surface, dt)
        if kind == "attack":
            return self._attack(world, track, name, surface, dt)
        self._finish("UNKNOWN ORDER", good=False)
        return ShipControls()

    # Warp ------------------------------------------------------------------------------------------------------
    def _warp(self, world, dt: float) -> ShipControls:  # type: ignore[no-untyped-def]
        from starbound_remastered.sim import warp
        from starbound_remastered.sim.survival import star_standoff

        order = self.order
        assert order is not None
        ship = world.ship
        drive = world.warp
        plain = (order.target.name if order.target is not None else order.name) or "destination"
        name = plain.upper()
        if self._warp_started:
            if drive.active:
                if drive.phase == "spool":
                    self.status = f"WARP DRIVE SPOOLING · {drive.spool * 100:.0f}%"
                    to = drive.end - ship.pos
                    return steer(ship, ship.frame_vel + to.normalize() * ship.spec.max_speed, dt) \
                        if to.length_squared() else ShipControls()
                self.status = f"WARPING TO {name} · {drive.remaining:,.0f} m"
                return ShipControls()
            if order.target is not None and order.target.station:
                # A station: the autopilot carries on and docks (the easier rules, 1.9.0), so a course to a
                # depot or a port ends alongside, not 3 km out with the last stretch to fly by hand.
                self.events.append(OrderEvent("done", f"WARP COMPLETE - DOCKING AT {name}", True))
                self.command(Order("dock", order.target), world)
                return ShipControls()
            self._finish(f"WARP COMPLETE - ARRIVED AT {name}")
            return ShipControls()
        # Where to drop out: beside the target where it is now; the drive follows it as it moves (anchor).
        anchor = None
        if order.target is not None:
            track = resolve(world, order.target)
            if track is None:
                self._finish(f"{name} LOST", good=False)
                return ShipControls()
            gap = warp.EXIT_GAP
            if order.target.kind == "star":
                system = next((s for s in world.nearby_systems() if s.id == order.target.id), None)
                gap = star_standoff(system.star) if system is not None else 1.0e10
            self._warp_dest = warp.exit_point(world, track.pos, track.radius, gap)
            anchor = _anchor(order.target, track)
        elif order.point is not None:
            if self._warp_dest is None:
                self._warp_dest = warp.exit_point(world, Vector2(order.point), 0.0, 0.0)
        else:
            self._finish("NO DESTINATION", good=False)
            return ShipControls()
        dest = self._warp_dest
        reason = warp.refusal(world, dest)
        if reason:
            self._finish(reason, good=False)
            return ShipControls()
        # The drive turns the ship onto the destination itself (no lining up first, 1.9.0).
        refused = warp.start(world, dest, plain, anchor)
        if refused:
            self._finish(refused, good=False)
            return ShipControls()
        self._warp_started = True
        self.status = "WARP DRIVE SPOOLING"
        to = dest - ship.pos
        return steer(ship, ship.frame_vel + to.normalize() * ship.spec.max_speed, dt)

    # Orders with an end ---------------------------------------------------------------------------------------
    def _dock(self, world, track: Track, name: str, surface: float, dt: float) -> ShipControls:  # type: ignore[no-untyped-def]
        ship = world.ship
        check = world.check_docking()
        if check.station_id == self.order.target.id:  # type: ignore[union-attr]
            if check.allowed:
                self.events.append(OrderEvent("dock", name))
                self.order = None
                self.status = ""
                return full_stop(ship, dt)
            if check.reason and not check.reason.startswith("TOO FAST"):
                self._finish(check.reason, good=False)
                return ShipControls()
        self.status = f"DOCKING AT {name} · {max(0.0, surface):.0f} m"
        return steer(ship, avoid(world, ship, range_velocity(ship, track, DOCK_RANGE * 0.4, ship.spec.max_speed),
                                 track), dt, face=track.pos - ship.pos)

    def _land(self, world, track: Track, name: str, surface: float, dt: float) -> ShipControls:  # type: ignore[no-untyped-def]
        ship = world.ship
        check = check_landing(world)
        if check.target_id == self.order.target.id:  # type: ignore[union-attr]
            if check.allowed:
                self.events.append(OrderEvent("land", name))
                self.order = None
                self.status = ""
                return full_stop(ship, dt)
            if check.reason and not check.reason.startswith("TOO FAST"):
                self._finish(check.reason, good=False)
                return ShipControls()
        self.status = f"LANDING ON {name} · {max(0.0, surface):.0f} m"
        return steer(ship, avoid(world, ship, range_velocity(ship, track, LANDING_ALTITUDE * 0.4,
                                                             ship.spec.max_speed), track), dt,
                     face=track.pos - ship.pos)

    def _attack(self, world, track: Track, name: str, surface: float, dt: float) -> ShipControls:  # type: ignore[no-untyped-def]
        ship = world.ship
        cannon = world.cannon
        if not cannon.installed:
            self._finish("NO WEAPON FITTED - BUY A PULSE CANNON AT A STATION", good=False)
            return ShipControls()
        # Lead the target by the bolt's flight time.
        offset = track.pos - ship.pos
        flight = offset.length() / max(1.0, cannon.speed)
        aim = offset + (track.vel - ship.vel) * flight
        hold = range_velocity(ship, track, self.order.distance, ship.spec.max_speed)  # type: ignore[union-attr]
        controls = steer(ship, avoid(world, ship, hold, track), dt, face=aim)
        relative = (ship.vel - track.vel).length()
        if relative < 40.0 and not controls.thrust:
            # Settled: point the guns, whatever the station-keeping would like.
            controls = steer(ship, ship.vel, dt, face=aim)
        err = abs(_wrap(math.atan2(aim.y, aim.x) - ship.angle))
        fire = err < ATTACK_FIRE_ANGLE and surface < ATTACK_FIRE_RANGE
        self.status = f"ATTACKING {name} · {max(0.0, surface):.0f} m"
        return ShipControls(thrust=controls.thrust, rotate_left=controls.rotate_left,
                            rotate_right=controls.rotate_right, brake=controls.brake, fire=fire)

    def _mine(self, world, track: Track | None, dt: float) -> ShipControls:  # type: ignore[no-untyped-def]
        order = self.order
        assert order is not None and order.target is not None
        ship = world.ship
        laser = world.laser
        if not laser.installed:
            self._finish("NO MINING LASER FITTED", good=False)
            return ShipControls()
        if any(isinstance(e, CargoFull) for e in world.mining_events) or ship.cargo.free_mass <= 1e-6:
            self._finish("CARGO HOLD FULL - MINING STOPPED", good=False)
            return full_stop(ship, dt)
        if track is None:
            # Mined out: carry on with the biggest piece it broke into, if any is close.
            near = self._last_pos or ship.pos
            pieces = [f for f in world.mining.fragments
                      if f.id not in world.mining.destroyed and f.pos.distance_to(near) < FRAGMENT_FOLLOW]
            if not pieces:
                self._finish(f"{order.target.name.upper() or 'ASTEROID'} MINED OUT")
                return ShipControls()
            piece = min(pieces, key=lambda f: f.pos.distance_to(ship.pos) - f.radius * 2)
            order.target = TargetRef("rock", piece.id, order.target.name)
            track = Track(Vector2(piece.pos), Vector2(piece.vel), piece.radius)
        self._last_pos = Vector2(track.pos)
        offset = track.pos - ship.pos
        d = offset.length()
        gap = d - track.radius - ship.spec.radius  # nose to rock surface, roughly
        stand = laser.range * 0.45
        relative = (ship.vel - track.vel).length()
        remaining = world.mining.remaining(order.target.id, world.mining_target.composition) \
            if world.mining_target is not None and world.mining_target.id == order.target.id else None
        ore = f" · ORE {remaining}" if remaining is not None else ""
        name = order.target.name.upper() or "ASTEROID"
        # Heat: rest the laser before it locks up.
        if laser.heat >= MINE_HEAT_HIGH:
            self._cooling = True
        elif laser.heat <= MINE_HEAT_RESUME:
            self._cooling = False
        if gap > laser.range * 0.85 or relative > MINE_DRIFT * 2.5:
            self.phase = "approach"
            self.status = f"MOVING TO MINE {name} · {max(0.0, gap):.0f} m"
            return steer(ship, avoid(world, ship, range_velocity(ship, track, stand, ship.spec.max_speed), track), dt,
                         face=offset)
        hold = range_velocity(ship, track, stand, ship.spec.max_speed)
        if relative > MINE_DRIFT or gap < 4.0:
            controls = steer(ship, hold, dt, face=offset)  # hold station first, then cut
        elif (track.vel - ship.frame_vel).length() < 2.0 and ship.rel_speed > 1.5:
            controls = steer(ship, ship.vel, dt, face=offset)
            controls = ShipControls(rotate_left=controls.rotate_left, rotate_right=controls.rotate_right, brake=True)
        else:
            controls = steer(ship, ship.vel, dt, face=offset)
        on_target = world.mining_target is not None and world.mining_target.id == order.target.id
        aligned = abs(_wrap(math.atan2(offset.y, offset.x) - ship.angle)) < 0.12
        if not on_target and aligned and world.mining_target is not None:
            self._blocked += dt  # another rock is in the beam's way
        elif on_target:
            self._blocked = 0.0
        if self._blocked > BLOCKED_SECONDS:
            self.phase = "reposition"
            self.status = f"FINDING A CLEAR LINE TO {name}"
            v = orbit_velocity(ship, track, stand, self._orbit_sign, ship.spec.max_speed * 0.5)
            if self._blocked > BLOCKED_SECONDS + 2.5:
                self._blocked = 0.0  # look again
            return steer(ship, avoid(world, ship, v, track), dt, face=offset)
        if not on_target:
            self.phase = "align"
            self.status = f"LINING UP ON {name}"
            return controls
        if self._cooling:
            self.phase = "cooling"
            self.status = f"LASER COOLING · {laser.heat:.0f}%{ore}"
            return controls
        if not world.systems.can_fire_laser:
            self.phase = "power"
            self.status = f"WAITING FOR POWER{ore}"
            return controls
        self.phase = "cutting"
        self.status = f"MINING {name}{ore}"
        return ShipControls(thrust=controls.thrust, rotate_left=controls.rotate_left,
                            rotate_right=controls.rotate_right, brake=controls.brake, mine=True)
