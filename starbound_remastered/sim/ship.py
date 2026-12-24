"""Spacecraft flight model: Newtonian, with a flight-assist computer.

Units: one world unit is a metre (``METRES_PER_UNIT``), time is in seconds, mass in tonnes.

* **Translation:** forces, not velocities. The main drive pushes along the nose, the reverse thrusters
  against it, and the RCS thrusters sideways. Acceleration is force over mass: the hull's dry mass, the
  fuel in the tanks and the cargo in the hold (``mass``). There is no drag and no speed limit in space.
* **Rotation:** the RCS thrusters spin the ship up and down (angular acceleration ``turn_accel``); spin
  carries on until something stops it.
* **Gravity:** stars, planets and moons pull on the ship (``gravity``, from :mod:`sim.world`).
* **Frame of reference:** near a station, planet or moon the flight computer works relative to that body
  (``frame_vel``, ``frame_accel``, set by the world), as real proximity operations do: "stopped" means
  matching the station's orbit, not standing still while the station sweeps past.
* **Flight assist** (``assist``, on by default, toggled by the pilot): the computer fires the RCS
  thrusters to turn at the rate the stick asks for and to hold the heading when it's let go, damps
  sideways drift relative to the frame, and holds the ship in the frame against gravity as far as the RCS
  thrusters can. Off, every turn and every drift is the pilot's own.
* **Orbit keeping** (flight assist near a planet or moon, ``frame_gm`` > 0): the computer keeps the ship's
  orbit instead of stopping it. It damps only the drift towards or away from the body and holds only
  against the part of gravity the ship's speed round the body doesn't already balance (none at all at
  orbital speed: the orbit is circularised where the ship is and left alone). Slower than
  ``ORBIT_KEEP_FROM`` round the body it holds the ship still as near a station (hovering, landing), blending
  over to orbit keeping by ``ORBIT_KEEP_FULL``. Stopping dead beside a planet at real scale meant fighting
  its whole gravity with the RCS thrusters, and bled the orbital speed away.
* **Brake:** the flight computer burns every thruster against the velocity relative to the frame: the
  reverse thrusters (or the main drive, flying backwards) along the nose and the RCS thrusters across it.
* ``effort`` is the share of the main drive's output used this step, for fuel.

``spec.max_speed`` is no longer a limit: it is the speed the autopilot cruises at and the HUD's scale.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

from pygame.math import Vector2

from starbound_remastered.sim.cargo import Cargo
from starbound_remastered.sim.equipment import Loadout, scaled
from starbound_remastered.sim.upgrades import UpgradeEffects


METRES_PER_UNIT = 1.0
G0 = 9.80665  # m/s²: one g
DRY_MASS = 42.0  # t: the hull, engines and fittings
FUEL_MASS = 0.12  # t per unit of fuel
#: Flight assist near a planet or moon: below this speed round it, hold the ship still (hovering, landing);
#: from ``ORBIT_KEEP_FULL`` up, keep its orbit; blended between.
ORBIT_KEEP_FROM = 50.0  # m/s
ORBIT_KEEP_FULL = 300.0  # m/s
NOMINAL_MASS = DRY_MASS + 100 * FUEL_MASS  # the mass the spec's accelerations are quoted at (full tanks, empty hold)


@dataclass(frozen=True)
class ShipSpec:
    thrust: float = 6.0 * G0  # main drive acceleration at nominal mass, m/s²
    reverse_thrust: float = 2.5 * G0  # reverse thrusters, m/s²
    turn_rate: float = math.radians(150.0)  # the turn rate flight assist allows, rad/s
    max_speed: float = 230.0  # autopilot cruise speed and HUD scale, m/s (not a limit)
    brake_decel: float = 2.5 * G0  # the computer's worst-case stopping deceleration (planning), m/s²
    radius: float = 6.0  # collision radius, m
    cargo_capacity: float = 60.0  # tonnes
    restitution: float = 0.45  # bounciness on impact
    rcs_accel: float = 1.2 * G0  # RCS thrusters, sideways, m/s²
    turn_accel: float = 9.0  # RCS angular acceleration, rad/s²

    def __post_init__(self) -> None:
        for name in ("thrust", "reverse_thrust", "turn_rate", "max_speed", "brake_decel", "radius", "cargo_capacity",
                     "rcs_accel", "turn_accel"):
            if getattr(self, name) <= 0:
                raise ValueError(f"ShipSpec.{name} must be positive")
        if not 0.0 <= self.restitution <= 1.0:
            raise ValueError("ShipSpec.restitution must be in [0, 1]")


@dataclass
class ShipControls:
    """Pilot input for one simulation step."""

    thrust: bool = False
    reverse: bool = False
    rotate_left: bool = False
    rotate_right: bool = False
    brake: bool = False
    mine: bool = False  # fire the mining laser
    fire: bool = False  # fire the pulse cannon (SH-013)
    evade: bool = False  # evasive sideways burst (SH-015)


@dataclass
class Ship:
    spec: ShipSpec = field(default_factory=ShipSpec)
    pos: Vector2 = field(default_factory=Vector2)
    vel: Vector2 = field(default_factory=Vector2)
    angle: float = -math.pi / 2  # radians, 0 = +x; starts pointing "up" the screen
    prev_pos: Vector2 = field(default_factory=Vector2)
    prev_angle: float = -math.pi / 2
    spin: float = 0.0  # angular velocity, rad/s (+ clockwise on screen, like the angle)
    assist: bool = True  # flight assist
    #: Set by the world each step: what pulls on the ship (m/s²) and what it carries besides the hull (t).
    gravity: Vector2 = field(default_factory=Vector2)
    frame_vel: Vector2 = field(default_factory=Vector2)  # the local frame's velocity (m/s)
    frame_accel: Vector2 = field(default_factory=Vector2)  # and its acceleration (m/s²)
    frame_name: str = ""  # the body the frame belongs to ("" in open space)
    frame_id: str = ""
    #: For a planet or moon frame: its centre (local metres) and gravitational parameter (m³/s²), for orbit
    #: keeping; ``frame_gm`` is 0 for stations and open space.
    frame_center: Vector2 = field(default_factory=Vector2)
    frame_gm: float = 0.0
    #: A change of frame is blended over ``world.FRAME_BLEND`` seconds: the old frame's velocity less the new
    #: one's, still to fade, and the seconds left. Not saved (a load starts in its frame).
    frame_offset: Vector2 = field(default_factory=Vector2)
    frame_blend: float = 0.0
    orbit_keeping: bool = False  # read-only: flight assist is keeping an orbit this step (HUD)
    load_mass: float = 100 * FUEL_MASS
    # Read-only state for rendering/HUD:
    thrusting: bool = False
    reversing: bool = False
    braking: bool = False
    effort: float = 0.0  # share of the main drive's output used this step (fuel)
    accel: Vector2 = field(default_factory=Vector2)  # the ship's acceleration this step, gravity included
    rcs: tuple[float, float, float] = (0.0, 0.0, 0.0)  # RCS firing this step: sideways, forward/back, turn (-1..1)
    cargo: Cargo = field(default=None)  # type: ignore[assignment]  # built from the spec
    loadout: Loadout = field(default_factory=Loadout)
    #: The hull's own numbers; ``spec`` is this with equipment applied (see :meth:`refit`).
    base_spec: ShipSpec = field(default=None)  # type: ignore[assignment]
    #: Permanent upgrades (SH-013), applied on top of the equipment.
    upgrade_effects: UpgradeEffects = field(default_factory=UpgradeEffects)

    def __post_init__(self) -> None:
        if self.base_spec is None:
            self.base_spec = self.spec
        self.spec = self._effective_spec()
        if self.cargo is None:
            self.cargo = Cargo(capacity=self.spec.cargo_capacity)
        self.pos = Vector2(self.pos)
        self.vel = Vector2(self.vel)
        self.prev_pos = Vector2(self.pos)
        self.prev_angle = self.angle

    def _effective_spec(self) -> ShipSpec:
        u = self.upgrade_effects
        spec = scaled(self.base_spec, self.loadout.stats(), self.base_spec.cargo_capacity + u.cargo_capacity)
        return replace(spec, thrust=spec.thrust * u.thrust, reverse_thrust=spec.reverse_thrust * u.thrust,
                       max_speed=spec.max_speed * u.max_speed)

    def refit(self) -> None:
        """Recompute the effective spec from the base spec, the installed equipment and the upgrades."""
        self.spec = self._effective_spec()
        self.cargo.capacity = self.spec.cargo_capacity

    @property
    def heading(self) -> Vector2:
        return Vector2(math.cos(self.angle), math.sin(self.angle))

    @property
    def speed(self) -> float:
        return self.vel.length()

    @property
    def rel_vel(self) -> Vector2:
        """Velocity relative to the local frame (a nearby station or world; open space: absolute)."""
        return self.vel - self.frame_vel

    @property
    def rel_speed(self) -> float:
        return self.rel_vel.length()

    @property
    def mass(self) -> float:
        """Tonnes: hull, fuel and cargo."""
        return DRY_MASS + self.load_mass + self.cargo.mass

    @property
    def mass_ratio(self) -> float:
        """Nominal mass over the current mass: how much of the quoted acceleration the drives give now."""
        return NOMINAL_MASS / max(self.mass, 1.0)

    @property
    def heading_degrees(self) -> float:
        """Compass heading: 0° = up/north, increasing clockwise."""
        return (math.degrees(self.angle) + 90.0) % 360.0

    def step(self, controls: ShipControls, dt: float) -> None:
        """Advance flight physics by ``dt`` seconds (semi-implicit Euler)."""
        self.prev_pos.update(self.pos)
        self.prev_angle = self.angle
        spec = self.spec
        k = self.mass_ratio  # the same thrusters push a heavier ship less

        torque, alpha = self.turn(controls, dt)

        # Translation, in the ship's frame: forward (along the nose) and side (to its right).
        fwd = self.heading
        side = Vector2(-fwd.y, fwd.x)
        self.thrusting = controls.thrust and not controls.reverse
        self.reversing = controls.reverse and not controls.thrust
        a_fwd = spec.thrust * k if self.thrusting else -spec.reverse_thrust * k if self.reversing else 0.0
        a_side = 0.0
        rel = self.vel - self.frame_vel
        v_fwd, v_side = rel.dot(fwd), rel.dot(side)
        rcs_side = spec.rcs_accel * k
        self.braking = controls.brake and rel.length_squared() > 1e-12
        g = self.gravity
        hold = g - self.frame_accel  # what pulls the ship out of the frame
        damp = rel  # the velocity flight assist works to null
        self.orbit_keeping = False
        if self.assist and self.frame_gm > 0.0:
            radial = self.pos - self.frame_center
            r = radial.length()
            if r > 1.0:
                up = radial / r
                around = Vector2(-up.y, up.x)
                v_up, v_around = rel.dot(up), rel.dot(around)
                share = min(1.0, max(0.0, (abs(v_around) - ORBIT_KEEP_FROM) / (ORBIT_KEEP_FULL - ORBIT_KEEP_FROM)))
                if share > 0.0:
                    self.orbit_keeping = share >= 1.0
                    # The speed round the body supplies v²/r of the pull: hold only against the rest, and let
                    # the speed round the body be (the share of it kept grows with the speed).
                    hold = hold + up * (v_around * v_around / r * share)
                    damp = up * v_up + around * (v_around * (1.0 - share))
        h_fwd, h_side = hold.dot(fwd), hold.dot(side)
        d_fwd, d_side = damp.dot(fwd), damp.dot(side)

        def clamp(x: float, lo: float, hi: float) -> float:
            return max(lo, min(hi, x))

        if self.braking:
            # Every thruster against the relative velocity (and the pull), without overshooting zero.
            a_fwd = clamp(-v_fwd / dt - h_fwd, -spec.reverse_thrust * k, spec.thrust * k)
            a_side = clamp(-v_side / dt - h_side, -rcs_side, rcs_side)
        else:
            if self.assist:
                # Drift damping and holding against the pull with the RCS thrusters; the main drive and
                # reverse thrusters stay the pilot's. (Near a planet: ``damp`` and ``hold`` keep the orbit.)
                a_side = clamp(-d_side / dt - h_side, -rcs_side, rcs_side)
                if not self.thrusting and not self.reversing:
                    a_fwd = clamp(-h_fwd - (d_fwd / dt if self.frame_gm > 0.0 and self.orbit_keeping else 0.0),
                                  -rcs_side, rcs_side)
        accel = fwd * a_fwd + side * a_side
        self.vel += (accel + g) * dt
        self.accel = accel + g
        self.pos += self.vel * dt
        # Fuel: the main drive at full output is 1; reverse and RCS thrusters use theirs in proportion.
        self.effort = (abs(a_fwd) + abs(a_side) * 0.6) / max(spec.thrust * k, 1e-6) + abs(torque) / max(alpha, 1e-6) * 0.04
        self.rcs = (max(-1.0, min(1.0, a_side / max(rcs_side, 1e-6))),
                    0.0 if self.thrusting else max(-1.0, min(1.0, a_fwd / max(rcs_side, 1e-6))),
                    max(-1.0, min(1.0, torque / max(alpha, 1e-6))))

    def turn(self, controls: ShipControls, dt: float) -> tuple[float, float]:
        """Rotation: the RCS thrusters change the spin; flight assist flies the rate the stick asks for.
        Returns the angular acceleration used and the most available (rad/s²)."""
        spec = self.spec
        alpha = spec.turn_accel * self.mass_ratio
        turn = (1 if controls.rotate_right else 0) - (1 if controls.rotate_left else 0)
        if self.assist:
            want = turn * spec.turn_rate
            torque = max(-alpha, min(alpha, (want - self.spin) / dt))
        else:
            torque = turn * alpha
        self.spin += torque * dt
        self.angle = (self.angle + self.spin * dt) % (2 * math.pi)
        # Keep prev_angle on the same branch so interpolation never spins the long way round.
        if self.angle - self.prev_angle > math.pi:
            self.prev_angle += 2 * math.pi
        elif self.prev_angle - self.angle > math.pi:
            self.prev_angle -= 2 * math.pi
        return torque, alpha

    def interpolated(self, alpha: float) -> tuple[Vector2, float]:
        """Render position and angle between the previous and current step."""
        pos = self.prev_pos.lerp(self.pos, max(0.0, min(1.0, alpha)))
        angle = self.prev_angle + (self.angle - self.prev_angle) * alpha
        return pos, angle
