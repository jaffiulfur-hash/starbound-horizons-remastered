"""Six-degree-of-freedom flight for the Solar System: a rigid body under thrust, torque and gravity.

**State.** Position and velocity in metres and m/s (heliocentric, ecliptic J2000: float64 resolves 30 µm
at 1 AU and 1 mm at Neptune, far finer than any step the ship takes), orientation as a unit quaternion
(body to ecliptic) and the angular velocity in the body frame.

**Body frame.** x forward (out of the nose), y left, z up (the "FLU" convention). ``axes()`` returns the
three as ecliptic vectors.

**Translation.** The main engine pushes along +x, the reverse thrusters along -x, the RCS thrusters along
all three axes. Acceleration is force over the ship's current mass (``Ship.mass``: hull, fuel, cargo;
the spec's numbers are quoted at nominal mass). Nothing else acts in vacuum: no drag, no speed limit.
Gravity and, inside an atmosphere, drag are added by the session.

**Rotation.** Euler's equations for a rigid body with a diagonal inertia tensor ``INERTIA_SHAPE``
(roll axis lightest): ``I dω/dt = τ - ω × (I ω)``. With no torque the angular momentum ``R I ω`` is
conserved and an asymmetric spin precesses, as it should.

**Integration.** Fixed steps (the game's 1/60 s, or the session's substeps under time warp): rotation by
the exact quaternion exponential of each step's spin, translation with the kick-drift-kick leapfrog, which
is symplectic: an orbit's energy stays bounded instead of drifting.

**Flight computer** (``assist``):

* *Assisted flight* (on): the stick asks for a turn rate (``MAX_RATES``) and the RCS thrusters fly it; let
  go and the computer holds the attitude, or points the ship along the selected ``hold`` direction
  (prograde, retrograde, normal, antinormal, radial in/out, target, anti-target) with a time-optimal
  bang-bang law that does not overshoot. Braking turns the ship retrograde (relative to the reference) and
  burns the main engine once aligned, and the RCS thrusters at once.
* *Newtonian flight* (off): the stick fires the RCS thrusters directly; spin keeps on until the pilot
  stops it. Braking stays available as an explicit command.

Neither mode damps translation behind the pilot's back: in orbit that would be wrong.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

Vec3 = tuple[float, float, float]
Quat = tuple[float, float, float, float]  # w, x, y, z

#: Moments of inertia per unit mass (m²): a hull ~30 m long, ~14 m across.
INERTIA_SHAPE: Vec3 = (36.0, 80.0, 90.0)  # roll (x), pitch (y), yaw (z)
#: Highest turn rates the assisted computer flies (rad/s): roll, pitch, yaw.
MAX_RATES: Vec3 = (math.radians(90.0), math.radians(45.0), math.radians(40.0))
#: Angular acceleration of the RCS at nominal mass, as a multiple of the planar game's yaw ``turn_accel``.
TORQUE_SHARE: Vec3 = (0.55, 0.35, 0.3)
HOLD_MODES: tuple[str, ...] = ("stability", "hover", "prograde", "retrograde", "normal", "antinormal", "radial-out",
                               "radial-in", "target", "anti-target")
FUEL_RCS = 0.6  # fuel per unit of RCS effort, relative to the main engine
FUEL_TORQUE = 0.04


# Quaternions and vectors -----------------------------------------------------------------------------------
def qmul(a: Quat, b: Quat) -> Quat:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw)


def qnorm(q: Quat) -> Quat:
    n = math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    if n == 0:
        return (1.0, 0.0, 0.0, 0.0)
    return (q[0] / n, q[1] / n, q[2] / n, q[3] / n)


def qconj(q: Quat) -> Quat:
    return (q[0], -q[1], -q[2], -q[3])


def qrotate(q: Quat, v: Vec3) -> Vec3:
    """``v`` (body frame) in the frame ``q`` maps to (ecliptic)."""
    w, x, y, z = q
    # v + 2w (u × v) + 2 u × (u × v), u = (x, y, z)
    cx, cy, cz = y * v[2] - z * v[1], z * v[0] - x * v[2], x * v[1] - y * v[0]
    ccx, ccy, ccz = y * cz - z * cy, z * cx - x * cz, x * cy - y * cx
    return (v[0] + 2 * (w * cx + ccx), v[1] + 2 * (w * cy + ccy), v[2] + 2 * (w * cz + ccz))


def qinv_rotate(q: Quat, v: Vec3) -> Vec3:
    return qrotate(qconj(q), v)


def qexp(omega: Vec3, dt: float) -> Quat:
    """The rotation by body rate ``omega`` over ``dt`` (exact for a constant rate)."""
    wx, wy, wz = omega
    n = math.sqrt(wx * wx + wy * wy + wz * wz)
    angle = n * dt
    if angle < 1e-12:
        return (1.0, wx * dt / 2, wy * dt / 2, wz * dt / 2)
    s = math.sin(angle / 2) / n
    return (math.cos(angle / 2), wx * s, wy * s, wz * s)


def from_axes(forward: Vec3, up: Vec3) -> Quat:
    """The orientation whose nose points along ``forward`` with its top towards ``up`` (made orthogonal)."""
    f = _unit(forward)
    u = _sub(up, _scale(f, _dot(up, f)))
    if _dot(u, u) < 1e-12:
        u = _sub((0.0, 0.0, 1.0), _scale(f, f[2])) if abs(f[2]) < 0.9 else _sub((1.0, 0.0, 0.0), _scale(f, f[0]))
    u = _unit(u)
    left = _cross(u, f)
    # Rotation matrix columns: f, left, u -> quaternion (Shepperd).
    m00, m01, m02 = f[0], left[0], u[0]
    m10, m11, m12 = f[1], left[1], u[1]
    m20, m21, m22 = f[2], left[2], u[2]
    tr = m00 + m11 + m22
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = (0.25 * s, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s)
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2
        q = ((m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s)
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2
        q = ((m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s)
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2
        q = ((m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s)
    return qnorm(q)


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _scale(a: Vec3, k: float) -> Vec3:
    return (a[0] * k, a[1] * k, a[2] * k)


def _length(a: Vec3) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _unit(a: Vec3) -> Vec3:
    n = _length(a)
    return (1.0, 0.0, 0.0) if n == 0 else (a[0] / n, a[1] / n, a[2] / n)


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


# Controls and the ship ----------------------------------------------------------------------------------
@dataclass
class Controls6:
    """The pilot's input for one step: each axis -1..1."""

    throttle: float = 0.0  # + main engine, - reverse thrusters
    roll: float = 0.0  # + right wing down (clockwise seen from behind)
    pitch: float = 0.0  # + nose up
    yaw: float = 0.0  # + nose right
    strafe: Vec3 = (0.0, 0.0, 0.0)  # RCS translation: forward, left, up
    brake: bool = False
    mine: bool = False  # the mining laser (not flying: it doesn't count as manual control)

    @property
    def any(self) -> bool:
        return bool(self.throttle or self.roll or self.pitch or self.yaw or any(self.strafe) or self.brake)


@dataclass(frozen=True)
class Performance:
    """What the drives give at the ship's current mass (from the planar ship's spec)."""

    main: float  # m/s²
    reverse: float
    rcs: float
    alpha: Vec3  # rad/s² about roll, pitch, yaw
    mass: float  # t


@dataclass
class Ship6:
    pos: Vec3 = (0.0, 0.0, 0.0)
    vel: Vec3 = (0.0, 0.0, 0.0)
    q: Quat = (1.0, 0.0, 0.0, 0.0)
    omega: Vec3 = (0.0, 0.0, 0.0)  # body-frame angular velocity, rad/s
    assist: bool = True
    hold: str = "stability"
    # Last step, for rendering, sound, fuel and the HUD:
    prev_pos: Vec3 = (0.0, 0.0, 0.0)
    prev_q: Quat = (1.0, 0.0, 0.0, 0.0)
    thrust_accel: Vec3 = (0.0, 0.0, 0.0)  # engine and RCS acceleration (body frame), m/s²
    accel: Vec3 = (0.0, 0.0, 0.0)  # total acceleration (ecliptic), gravity included
    main_level: float = 0.0  # share of the main engine's output used (+) or the reverse thrusters' (-)
    rcs_levels: Vec3 = (0.0, 0.0, 0.0)
    torque_levels: Vec3 = (0.0, 0.0, 0.0)
    effort: float = 0.0  # fuel use this step, in main-engine-seconds per second
    braking: bool = False
    holding: str = ""  # what the computer is pointing at this step ("" when the stick flies)
    extra: dict = field(default_factory=dict)

    def axes(self) -> tuple[Vec3, Vec3, Vec3]:
        """Forward, left and up as ecliptic unit vectors."""
        return qrotate(self.q, (1.0, 0.0, 0.0)), qrotate(self.q, (0.0, 1.0, 0.0)), qrotate(self.q, (0.0, 0.0, 1.0))

    @property
    def forward(self) -> Vec3:
        return qrotate(self.q, (1.0, 0.0, 0.0))

    def angular_momentum(self, mass: float) -> Vec3:
        """Angular momentum in the ecliptic frame (t m²/s)."""
        lb = tuple(mass * INERTIA_SHAPE[i] * self.omega[i] for i in range(3))
        return qrotate(self.q, lb)  # type: ignore[arg-type]

    def rotational_energy(self, mass: float) -> float:
        return 0.5 * mass * sum(INERTIA_SHAPE[i] * self.omega[i] ** 2 for i in range(3))

    # Rotation ------------------------------------------------------------------------------------------
    def _rotate(self, controls: Controls6, perf: Performance, dt: float, aim: Vec3 | None,
                up_aim: Vec3 | None = None, ext_alpha: Vec3 = (0.0, 0.0, 0.0), relax: bool = False) -> None:
        stick = (controls.roll, -controls.pitch, controls.yaw)  # body axes: +y left, so nose-up is -y
        # (the yaw axis is +z up: a positive rate turns the nose left, so the stick's "right" is -z)
        stick = (stick[0], stick[1], -stick[2])
        alpha = perf.alpha
        if self.assist and not relax:
            want = [stick[i] * MAX_RATES[i] for i in range(3)]
            self.holding = ""
            if aim is not None and not any(stick[1:]):
                self.holding = "aim"
                f = (1.0, 0.0, 0.0)
                d = _unit(qinv_rotate(self.q, aim))
                axis = _cross(f, d)
                s = _length(axis)
                angle = math.atan2(s, _dot(f, d))
                if s < 1e-9:
                    axis = (0.0, 0.0, 1.0) if angle > 1.0 else (0.0, 0.0, 0.0)
                else:
                    axis = (axis[0] / s, axis[1] / s, axis[2] / s)
                for i in (1, 2):
                    # Time-optimal: the fastest rate that can still be stopped at the target.
                    a = alpha[i] * 0.8
                    rate = min(MAX_RATES[i], math.sqrt(2.0 * a * angle))
                    if angle < math.radians(0.05):
                        rate = angle / max(dt, 1e-6) * 0.5
                    want[i] = axis[i] * rate
            if up_aim is not None and not stick[0]:
                # Roll the ship's up towards ``up_aim`` (seen along the nose), the same time-optimal way.
                self.holding = self.holding or "level"
                u = qinv_rotate(self.q, up_aim)
                angle = -math.atan2(u[1], u[2])  # + roll turns the up axis towards -y (right wing down)
                a = alpha[0] * 0.8
                rate = min(MAX_RATES[0], math.sqrt(2.0 * a * abs(angle)))
                if abs(angle) < math.radians(0.05):
                    rate = abs(angle) / max(dt, 1e-6) * 0.5
                want[0] = math.copysign(rate, angle)
            torque = [_clamp((want[i] - self.omega[i]) / dt, -alpha[i], alpha[i]) for i in range(3)]
        else:
            self.holding = ""
            torque = [stick[i] * alpha[i] for i in range(3)]
        self.torque_levels = tuple(torque[i] / alpha[i] if alpha[i] else 0.0 for i in range(3))  # type: ignore[assignment]
        # Torque kicks either side of the free (Euler) rotation: second order, and the free part conserves
        # angular momentum exactly and energy without drift.
        half = 0.5 * dt
        kick = [torque[i] + ext_alpha[i] for i in range(3)]  # the thrusters' and outside torques (contact)
        self.omega = tuple(self.omega[i] + kick[i] * half for i in range(3))  # type: ignore[assignment]
        self._free_rotation(dt)
        self.omega = tuple(self.omega[i] + kick[i] * half for i in range(3))  # type: ignore[assignment]

    def _free_rotation(self, dt: float) -> None:
        """Torque-free rigid-body motion for ``dt`` (Euler's equations with I = INERTIA_SHAPE) by the
        symmetric splitting of the kinetic energy into its three axes (McLachlan 1993; Reich 1994): each part
        turns the body-frame angular momentum, and the body, about one principal axis, exactly. Angular
        momentum is kept to rounding and the energy error stays bounded, so a tumbling hull tumbles forever
        rather than speeding up or settling."""
        moments = INERTIA_SHAPE
        lb = [moments[i] * self.omega[i] for i in range(3)]
        q = self.q
        for axis, h in ((0, 0.5 * dt), (1, 0.5 * dt), (2, dt), (1, 0.5 * dt), (0, 0.5 * dt)):
            angle = lb[axis] / moments[axis] * h
            if angle == 0.0:
                continue
            j, k = (axis + 1) % 3, (axis + 2) % 3
            c, s = math.cos(angle), math.sin(angle)
            lb[j], lb[k] = c * lb[j] + s * lb[k], -s * lb[j] + c * lb[k]  # L turns by -angle in the body frame
            e = [0.0, 0.0, 0.0]
            e[axis] = angle / h
            q = qmul(q, qexp((e[0], e[1], e[2]), h))
        self.q = qnorm(q)
        self.omega = (lb[0] / moments[0], lb[1] / moments[1], lb[2] / moments[2])

    # Translation ---------------------------------------------------------------------------------------
    def _thrust(self, controls: Controls6, perf: Performance, rel_vel: Vec3, dt: float) -> Vec3:
        """Engine and RCS acceleration (ecliptic) for this step."""
        throttle = _clamp(controls.throttle, -1.0, 1.0)
        strafe = [_clamp(s, -1.0, 1.0) for s in controls.strafe]
        main = perf.main * throttle if throttle > 0 else perf.reverse * throttle
        rcs = [strafe[0] * perf.rcs, strafe[1] * perf.rcs, strafe[2] * perf.rcs]
        self.braking = controls.brake and _dot(rel_vel, rel_vel) > 1e-8
        if self.braking:
            # Every thruster against the velocity relative to the reference, without overshooting zero:
            # along the nose the main engine (when the nose points retrograde) or the reverse thrusters
            # take what they can and the RCS the rest; across it the RCS alone.
            v_body = qinv_rotate(self.q, rel_vel)
            want = (-v_body[0] / dt, -v_body[1] / dt, -v_body[2] / dt)
            if throttle == 0:
                main = min(perf.main, want[0]) if want[0] > 0 else max(-perf.reverse, want[0])
            rcs[0] = _clamp(want[0] - main, -perf.rcs, perf.rcs) if not strafe[0] else rcs[0]
            for i in (1, 2):
                if not strafe[i]:
                    rcs[i] = _clamp(want[i], -perf.rcs, perf.rcs)
        self.main_level = main / perf.main if main > 0 else (main / perf.reverse if perf.reverse else 0.0)
        self.rcs_levels = tuple(r / perf.rcs if perf.rcs else 0.0 for r in rcs)  # type: ignore[assignment]
        body = (main + rcs[0], rcs[1], rcs[2])
        self.thrust_accel = body
        return qrotate(self.q, body)

    def step(self, controls: Controls6, perf: Performance, accel_at, dt: float,  # type: ignore[no-untyped-def]
             rel_vel: Vec3 = (0.0, 0.0, 0.0), aim: Vec3 | None = None, up_aim: Vec3 | None = None,
             ext_alpha: Vec3 = (0.0, 0.0, 0.0), relax: bool = False) -> None:
        """Advance ``dt`` seconds. ``accel_at(pos, vel)`` gives the external acceleration (gravity, drag,
        ground contact) at a position; ``rel_vel`` is the velocity relative to the reference (for braking);
        ``aim`` is the direction (ecliptic) the computer holds the nose along, or ``None``; ``up_aim`` the
        direction it rolls the ship's up towards; ``ext_alpha`` an outside angular acceleration (body
        frame, rad/s²: the ground's push on the landing gear); ``relax`` lets the computer stop holding the
        attitude (a ship settling onto its landing gear)."""
        self.prev_pos = self.pos
        self.prev_q = self.q
        brake_aim = None
        if controls.brake and self.assist and _dot(rel_vel, rel_vel) > 1e-6:
            brake_aim = _scale(_unit(rel_vel), -1.0)
        self._rotate(controls, perf, dt, brake_aim or aim, None if brake_aim else up_aim, ext_alpha, relax)
        a_thrust = self._thrust(controls, perf, rel_vel, dt)
        a0 = accel_at(self.pos, self.vel)
        v_half = _add(self.vel, _scale(_add(a_thrust, a0), dt / 2))
        self.pos = _add(self.pos, _scale(v_half, dt))
        a1 = accel_at(self.pos, v_half)
        self.vel = _add(v_half, _scale(_add(a_thrust, a1), dt / 2))
        self.accel = _add(a_thrust, a1)
        main = abs(self.main_level) * (perf.main if self.main_level > 0 else perf.reverse) / max(perf.main, 1e-9)
        self.effort = (main + FUEL_RCS * sum(abs(x) for x in self.rcs_levels) / 3.0 * perf.rcs / max(perf.main, 1e-9)
                       + FUEL_TORQUE * sum(abs(x) for x in self.torque_levels) / 3.0)

    def coast(self, accel_at, dt: float) -> None:  # type: ignore[no-untyped-def]
        """Advance with no controls and no computer at all (time warp on rails, a wreck): leapfrog only, the
        spin carried on unchanged."""
        self.prev_pos = self.pos
        self.prev_q = self.q
        a0 = accel_at(self.pos, self.vel)
        v_half = _add(self.vel, _scale(a0, dt / 2))
        self.pos = _add(self.pos, _scale(v_half, dt))
        a1 = accel_at(self.pos, v_half)
        self.vel = _add(v_half, _scale(a1, dt / 2))
        self.accel = a1
        if any(self.omega):
            self.q = qnorm(qmul(self.q, qexp(self.omega, dt)))
        self.main_level, self.rcs_levels, self.torque_levels, self.effort = 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0
        self.thrust_accel = (0.0, 0.0, 0.0)
        self.braking = False

    def interpolated(self, alpha: float) -> tuple[Vec3, Quat]:
        """Render position and orientation between the previous and current step."""
        a = max(0.0, min(1.0, alpha))
        p = tuple(self.prev_pos[i] + (self.pos[i] - self.prev_pos[i]) * a for i in range(3))
        return p, slerp(self.prev_q, self.q, a)  # type: ignore[return-value]


def slerp(a: Quat, b: Quat, t: float) -> Quat:
    d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
    if d < 0:
        b, d = (-b[0], -b[1], -b[2], -b[3]), -d
    if d > 0.9995:
        return qnorm(tuple(a[i] + (b[i] - a[i]) * t for i in range(4)))  # type: ignore[arg-type]
    th = math.acos(d)
    s = math.sin(th)
    ka, kb = math.sin((1 - t) * th) / s, math.sin(t * th) / s
    return tuple(a[i] * ka + b[i] * kb for i in range(4))  # type: ignore[return-value]


def hold_direction(mode: str, rel_pos: Vec3, rel_vel: Vec3, target_rel: Vec3 | None) -> Vec3 | None:
    """The direction (ecliptic) a hold mode points along, from the ship's position and velocity relative to
    its reference body (and the target's position relative to the ship), or ``None`` for "stability" or
    when undefined."""
    if mode in ("stability", "hover"):  # hover: the session levels the ship (``sim.sol.landing.level_aim``)
        return None
    if mode in ("prograde", "retrograde"):
        if _dot(rel_vel, rel_vel) < 1e-6:
            return None
        v = _unit(rel_vel)
        return v if mode == "prograde" else _scale(v, -1.0)
    if mode in ("normal", "antinormal"):
        h = _cross(rel_pos, rel_vel)
        if _dot(h, h) < 1e-6:
            return None
        n = _unit(h)
        return n if mode == "normal" else _scale(n, -1.0)
    if mode in ("radial-out", "radial-in"):
        if _dot(rel_pos, rel_pos) < 1e-6:
            return None
        r = _unit(rel_pos)
        return r if mode == "radial-out" else _scale(r, -1.0)
    if mode in ("target", "anti-target"):
        if target_rel is None or _dot(target_rel, target_rel) < 1e-6:
            return None
        d = _unit(target_rel)
        return d if mode == "target" else _scale(d, -1.0)
    raise ValueError(f"unknown hold mode {mode!r}")
