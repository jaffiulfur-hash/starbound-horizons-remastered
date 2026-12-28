"""Landing on solid bodies: the ground, the landing gear and hull contact, radar altitude and the warnings.

**Ground.** A body with terrain (``sim.sol.terrain.surface_for``: the Moon, and the galaxy's worlds while the
ship is in their system) stands on it, sampled from local patches at the detail the renderer's finest chunks
use; on a world with seas the ship floats on the water (the ground is never below the sea's surface). Every
other solid body's ground is its IAU ellipsoid.

**Contact.** The ship touches the ground at points: four landing-gear pads when the gear is down, and points on the hull (nose, belly, engines, wingtips, spine) always. Each pad is a spring
and damper along the ground's normal (stiff enough to compress a few centimetres on the Moon and half a
metre on Earth, damped near critically) with Coulomb friction across it; a strut compressed past its
stroke bottoms out on a much stiffer stop. Hull points are stiff and scrape. The forces and their torques
about the centre of mass act on the 6DOF ship every step, so a ship landed on a slope settles on its
pads, slides when the slope beats friction, and tips over when its centre of mass passes the pads.

**Damage.** A pad meeting the ground faster than ``SAFE_TOUCHDOWN`` (the struts' rating) damages the hull
with the excess speed; the hull itself meeting the ground faster than ``HULL_SAFE`` does too, and
scraping wears it.

**Rest.** Once three pads or more are down and the ship has been still for ``REST_TIME`` with no input, it is held
in the body's rotating frame (``SolSession.landed``), which stays exact through time warp.

**Instruments.** Radar altitude (from the lowest pad, or the belly with the gear up, to the ground below
along the local vertical), the slope of the ground under the ship, vertical speed and time to impact, and
the warnings a lander's computer gives (``warnings``) with altitude callouts on the way down.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from starbound_remastered.sim.sol import ephemeris, terrain
from starbound_remastered.sim.sol.bodies import Body
from starbound_remastered.sim.sol.ephemeris import Vec3
from starbound_remastered.sim.sol.flight import INERTIA_SHAPE, Quat, qinv_rotate, qrotate
from starbound_remastered.sim.sol.system import surface_radius

SAFE_TOUCHDOWN = 4.0  # m/s the struts take
HULL_SAFE = 1.0  # m/s the hull takes
TOUCHDOWN_DAMAGE = 2.5  # hull per m/s over the rating
SCRAPE_DAMAGE = 0.6  # hull per second of scraping, per m/s of sliding
GEAR_TIME = 3.5  # s to deploy or stow
REST_TIME = 1.0  # s still before the ship is held
REST_SPEED = 0.12  # m/s
REST_SPIN = 0.02  # rad/s
TIP_ANGLE = math.radians(65.0)  # tilt past which the ship has tipped over

# Struts (per leg): stiffness N/m, damping N s/m, stroke m, the bump stop's stiffness, friction.
LEG_K = 4.0e5
LEG_C = 2.6e5  # overdamped: landing struts absorb the touchdown rather than spring it back
LEG_STROKE = 0.6
STOP_K = 4.0e6
HULL_K = 2.0e6
HULL_C = 3.0e5
FRICTION = 0.7
HULL_FRICTION = 0.45
# Friction sticks: each contact holds an anchor on the ground through a stiff tangential spring, and slips
# (the anchor follows) when that spring would pull harder than friction allows.
STICK_K = 1.0e6  # N/m
STICK_C = 1.0e5  # N s/m

# Ship geometry in the body frame (FLU: x forward, y left, z up; the mesh's +Z starboard is -y).
#: (name, attachment, pad when deployed): four legs splayed outwards, the pads 3.6 m below the centre of
#: mass and at least 3.7 m to either side of it, so the ship stands on slopes up to about 45 degrees.
GEAR = (("front-l", (4.5, 1.6, -1.8), (4.8, 3.2, -3.6)),
        ("front-r", (4.5, -1.6, -1.8), (4.8, -3.2, -3.6)),
        ("rear-l", (-4.5, 3.6, -2.1), (-4.8, 4.6, -3.6)),
        ("rear-r", (-4.5, -3.6, -2.1), (-4.8, -4.6, -3.6)))
HULL = (("nose", (10.1, 0.0, -0.5)), ("chin", (5.0, 0.0, -1.9)), ("belly", (-4.0, 0.0, -2.3)),
        ("engine-l", (-9.9, 3.6, -1.0)), ("engine-r", (-9.9, -3.6, -1.0)), ("wing-l", (-7.5, 10.2, -1.0)),
        ("wing-r", (-7.5, -10.2, -1.0)), ("spine", (0.0, 0.0, 4.5)), ("fin", (-8.0, 0.0, 4.5)))
PAD_DEPTH = 3.6  # m, centre of mass to the pads
BELLY_DEPTH = 2.3


def _add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _scale(a: Vec3, k: float) -> Vec3:
    return (a[0] * k, a[1] * k, a[2] * k)


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _len(a: Vec3) -> float:
    return math.sqrt(_dot(a, a))


def _unit(a: Vec3) -> Vec3:
    n = _len(a)
    return (0.0, 0.0, 1.0) if n == 0 else (a[0] / n, a[1] / n, a[2] / n)


def has_terrain(b: Body) -> bool:
    return terrain.surface_for(b.id) is not None


def highest(b: Body) -> float:
    """Metres above the body's radius that no ground reaches."""
    s = terrain.surface_for(b.id)
    return 0.0 if s is None else float(s.highest)


def _floats(s) -> bool:  # type: ignore[no-untyped-def]
    return bool(getattr(s, "has_sea", False))


# Ground --------------------------------------------------------------------------------------------------
class Ground:
    """The ground of every solid body: terrain patches where it has terrain, the ellipsoid elsewhere."""

    def __init__(self) -> None:
        self._caches: dict[str, terrain.HeightCache] = {}

    @property
    def cache(self) -> terrain.HeightCache:
        """The Moon's patches (the walker shares them)."""
        return self.cache_for("moon")

    def cache_for(self, body_id: str) -> terrain.HeightCache:
        c = self._caches.get(body_id)
        s = terrain.surface_for(body_id)
        if c is None or (s is not None and c.surface is not s):
            # On foot by a parked rover, eight patches are in use (the ship, the radar's three details, the walker,
            # the rover, two cameras). With fewer kept, each frame rebuilt them all: 40 ms.
            c = terrain.HeightCache(size=12, surface=s)
            self._caches[body_id] = c
        return c

    def height(self, body_id: str, d, detail: float, user: str = "ship", n: int = terrain.PATCH_N) -> float:  # type: ignore[no-untyped-def]
        """The ground's height above the surface's radius under body-fixed ``d`` (the sea's surface where it is
        higher)."""
        c = self.cache_for(body_id)
        h = c.height(d, detail, user, n)
        return max(h, 0.0) if _floats(c.surface) else h

    def radius(self, b: Body, axes, rel: Vec3, detail: float, user: str = "ship", n: int = terrain.PATCH_N) -> float:  # type: ignore[no-untyped-def]
        """Distance from the centre to the ground under ``rel`` (ecliptic, from the centre)."""
        s = terrain.surface_for(b.id)
        if s is not None:
            d = ephemeris.to_body(axes, rel)
            return s.radius + self.height(b.id, d, detail, user, n)
        return surface_radius(b, axes, rel)

    def normal(self, b: Body, axes, rel: Vec3, detail: float, user: str = "ship", n: int = terrain.PATCH_N) -> Vec3:  # type: ignore[no-untyped-def]
        """The ground's unit normal (ecliptic) under ``rel``."""
        s = terrain.surface_for(b.id)
        if s is not None:
            d = ephemeris.to_body(axes, rel)
            c = self.cache_for(b.id)
            if _floats(s) and c.height(d, detail, user, n) < 0.0:
                return _unit(rel)  # the sea's surface
            nb = c.normal(d, detail, user, n)
            return _unit(ephemeris.from_body(axes, (float(nb[0]), float(nb[1]), float(nb[2]))))
        if b.polar_radius == b.radius:
            return _unit(rel)
        # The ellipsoid's normal: the gradient of x²/a² + y²/a² + z²/c² in the body frame.
        d = ephemeris.to_body(axes, rel)
        a2, c2 = b.radius ** 2, b.polar_radius ** 2
        return _unit(ephemeris.from_body(axes, (d[0] / a2, d[1] / a2, d[2] / c2)))


SHIP_PATCH = 49  # samples across the ship's patch: 31 m at the finest detail, the whole hull


class LocalGround:
    """The ground around one place, for many queries in a step: one terrain patch anchored there, or the
    ellipsoid."""

    def __init__(self, ground: Ground, b: Body, axes, centre_rel: Vec3, detail: float, user: str,  # type: ignore[no-untyped-def]
                 n: int = terrain.PATCH_N) -> None:
        self.b = b
        self.axes = axes
        self.patch = None
        self.floats = False
        if has_terrain(b):
            cache = ground.cache_for(b.id)
            self.floats = _floats(cache.surface)
            self.patch = cache.patch(ephemeris.to_body(axes, centre_rel), detail, user, n)

    def _height(self, rel: Vec3) -> float:
        assert self.patch is not None
        d = np.asarray(ephemeris.to_body(self.axes, rel))
        h = self.patch.height(d / np.linalg.norm(d))
        return max(h, 0.0) if self.floats else h

    def radius(self, rel: Vec3) -> float:
        if self.patch is None:
            return surface_radius(self.b, self.axes, rel)
        return self.patch.radius + self._height(rel)

    def normal(self, rel: Vec3) -> Vec3:
        if self.patch is None:
            if self.b.polar_radius == self.b.radius:
                return _unit(rel)
            d = ephemeris.to_body(self.axes, rel)
            a2, c2 = self.b.radius ** 2, self.b.polar_radius ** 2
            return _unit(ephemeris.from_body(self.axes, (d[0] / a2, d[1] / a2, d[2] / c2)))
        if self.floats and self._height(rel) <= 0.0:
            return _unit(rel)
        d = np.asarray(ephemeris.to_body(self.axes, rel))
        nb = terrain.patch_normal(self.patch, d / np.linalg.norm(d))
        return _unit(ephemeris.from_body(self.axes, (float(nb[0]), float(nb[1]), float(nb[2]))))


# Contact --------------------------------------------------------------------------------------------------
@dataclass
class ContactResult:
    force: Vec3 = (0.0, 0.0, 0.0)  # N, ecliptic
    torque_body: Vec3 = (0.0, 0.0, 0.0)  # N m, body frame
    pads: tuple[bool, ...] = (False, False, False, False)
    compression: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0)
    hull: list[str] = field(default_factory=list)
    impacts: list[tuple[str, float]] = field(default_factory=list)  # (what, normal speed) on first contact
    scrape: float = 0.0  # m/s of hull sliding


def pad_offsets(gear_level: float) -> list[tuple[str, Vec3]]:
    """Where the pads are (body frame) at a deployment level 0..1 (stowed: up at their attachments)."""
    k = max(0.0, min(1.0, gear_level))
    return [(name, (a[0] + (p[0] - a[0]) * k, a[1] + (p[1] - a[1]) * k, a[2] + (p[2] - a[2]) * k))
            for name, a, p in GEAR]


def contacts(ground: Ground, b: Body, axes, centre: Vec3, surf_vel_at, pos: Vec3, vel: Vec3, q: Quat,  # type: ignore[no-untyped-def]
             omega: Vec3, mass_t: float, gear_level: float, touching: dict[str, Vec3]) -> ContactResult:
    """The ground's push on the ship at its current state. ``surf_vel_at(rel)`` is the ground's velocity at
    a point (ecliptic); ``touching`` maps the points in contact to their friction anchors (body-fixed),
    and is updated (a point not in it last step is a new impact)."""
    out = ContactResult()
    mass = mass_t * 1000.0
    force = [0.0, 0.0, 0.0]
    torque = [0.0, 0.0, 0.0]
    pads = []
    comp = []
    deployed = gear_level > 0.98
    points: list[tuple[str, Vec3, str]] = []
    if gear_level > 0.5:
        for name, off in pad_offsets(gear_level):
            points.append((name, off, "pad"))
    points += [(name, off, "hull") for name, off in HULL]
    now: dict[str, Vec3] = {}
    rel_centre = _sub(pos, centre)
    s = terrain.surface_for(b.id)
    local = LocalGround(ground, b, axes, rel_centre, terrain.FINEST if s is None else s.finest, "ship", SHIP_PATCH)
    for name, off, kind in points:
        arm = qrotate(q, off)  # ecliptic, from the centre of mass
        p_rel = _add(rel_centre, arm)
        r = _len(p_rel)
        ground_r = local.radius(p_rel)
        depth = ground_r - r
        if kind == "pad":
            depth_pad = depth
            if depth_pad <= 0.0:
                pads.append(False)
                comp.append(0.0)
                continue
        elif depth <= 0.0:
            continue
        n = local.normal(p_rel)
        # The point's velocity relative to the ground there.
        v_point = _add(vel, qrotate(q, _cross(omega, off)))
        v_rel = _sub(v_point, surf_vel_at(p_rel))
        vn = _dot(v_rel, n)
        vt = _sub(v_rel, _scale(n, vn))
        key = f"{kind}:{name}"
        if key not in touching and vn < 0.0:
            out.impacts.append((key, -vn))
        if kind == "pad":
            k_eff = LEG_K if deployed else LEG_K * 0.3
            f_n = k_eff * depth - LEG_C * vn
            if depth > LEG_STROKE:
                f_n += STOP_K * (depth - LEG_STROKE)
            mu = FRICTION
            pads.append(True)
            comp.append(min(depth, LEG_STROKE))
        else:
            f_n = HULL_K * depth - HULL_C * vn
            mu = HULL_FRICTION
            out.hull.append(name)
            out.scrape = max(out.scrape, _len(vt))
        f_n = max(0.0, f_n)
        # Static friction: a spring to the anchor (body-fixed), slipping past mu × the normal force.
        p_body = ephemeris.to_body(axes, p_rel)
        anchor_b = touching.get(key, p_body)
        offset = ephemeris.from_body(axes, _sub(p_body, anchor_b))
        offset = _sub(offset, _scale(n, _dot(offset, n)))
        ft = _add(_scale(offset, -STICK_K), _scale(vt, -STICK_C))
        limit = mu * f_n
        ft_len = _len(ft)
        if ft_len > limit:
            ft = _scale(ft, limit / ft_len) if ft_len > 0 else ft
            # Slipping: the anchor moves to where the spring pulls just at the limit.
            off_len = _len(offset)
            if off_len > 1e-12:
                keep = min(1.0, limit / STICK_K / off_len)
                anchor_b = _sub(p_body, ephemeris.to_body(axes, _scale(offset, keep)))
            else:
                anchor_b = p_body
        now[key] = anchor_b
        f = _add(_scale(n, f_n), ft)
        for i in range(3):
            force[i] += f[i]
        tq = _cross(arm, f)
        for i in range(3):
            torque[i] += tq[i]
    touching.clear()
    touching.update(now)
    out.force = (force[0], force[1], force[2])
    out.torque_body = qinv_rotate(q, (torque[0], torque[1], torque[2]))
    if gear_level > 0.5:
        out.pads = tuple(pads)
        out.compression = tuple(comp)
    return out


def angular_accel(torque_body: Vec3, mass_t: float) -> Vec3:
    """Body-frame angular acceleration from a body-frame torque (inertia = mass × INERTIA_SHAPE)."""
    m = mass_t * 1000.0
    return (torque_body[0] / (m * INERTIA_SHAPE[0]), torque_body[1] / (m * INERTIA_SHAPE[1]),
            torque_body[2] / (m * INERTIA_SHAPE[2]))


# Instruments ------------------------------------------------------------------------------------------------
@dataclass
class Instruments:
    body: str = ""
    radar: float | None = None  # m from the lowest pad (or the belly) to the ground below
    slope: float = 0.0  # degrees, of the ground below
    vertical: float = 0.0  # m/s relative to the surface (+ up)
    horizontal: float = 0.0
    time_to_impact: float | None = None
    tilt: float = 0.0  # degrees between the ship's up and the local vertical
    warnings: tuple[str, ...] = ()


TERRAIN_HIGHEST = 11_000.0  # m: no lunar ground is higher than this above the mean radius
RADAR_RANGE = 5000.0  # m: the radar altimeter reads below this
CALLOUTS = (2000.0, 1000.0, 500.0, 200.0, 100.0, 50.0, 30.0, 20.0, 10.0)
MAX_SLOPE = 15.0  # degrees the gear is rated for


def warnings(inst: Instruments, gear_down: bool, landed: bool) -> tuple[str, ...]:
    """What the landing computer warns of, most urgent first."""
    if inst.radar is None or landed:
        return ()
    out = []
    v = inst.vertical
    if inst.time_to_impact is not None and inst.time_to_impact < 6.0 and v < -SAFE_TOUCHDOWN * 1.5:
        out.append("PULL UP")
    if inst.radar < 3.0 * max(10.0, -v * 8.0) and v < -max(SAFE_TOUCHDOWN, inst.radar / 25.0):
        out.append("SINK RATE")
    if not gear_down and inst.radar < 300.0 and v < -0.5:
        out.append("GEAR UP")
    if inst.radar < 60.0 and inst.slope > MAX_SLOPE:
        out.append(f"SLOPE {inst.slope:.0f}°")
    if inst.radar < 100.0 and inst.horizontal > 6.0:
        out.append("DRIFT")
    if inst.tilt > 30.0 and inst.radar < 100.0:
        out.append("BANK ANGLE")
    return tuple(out)


def instruments(ground: Ground, b: Body, axes, centre: Vec3, pos: Vec3, vel_rel: Vec3, q: Quat,  # type: ignore[no-untyped-def]
                gear_level: float, landed: bool) -> Instruments:
    """The radar altimeter and what follows from it (``vel_rel``: relative to the ground below)."""
    rel = _sub(pos, centre)
    r = _len(rel)
    up = _unit(rel)
    rough = r - surface_radius(b, axes, rel) - highest(b)
    inst = Instruments(body=b.id)
    vertical = _dot(vel_rel, up)
    inst.vertical = vertical
    inst.horizontal = _len(_sub(vel_rel, _scale(up, vertical)))
    ship_up = qrotate(q, (0.0, 0.0, 1.0))
    inst.tilt = math.degrees(math.acos(max(-1.0, min(1.0, _dot(ship_up, up)))))
    if rough > RADAR_RANGE * 1.2 and not landed:
        return inst
    s = terrain.surface_for(b.id)
    detail = terrain.detail_for(max(rough, 0.0), terrain.FINEST if s is None else s.finest)
    ground_r = ground.radius(b, axes, rel, detail, "radar")
    depth = PAD_DEPTH if gear_level > 0.5 else BELLY_DEPTH
    radar = r - ground_r - depth * max(0.0, _dot(ship_up, up))
    if radar > RADAR_RANGE and not landed:
        return inst
    inst.radar = max(0.0, radar)
    n = ground.normal(b, axes, rel, max(detail, 2.0), "radar")
    inst.slope = math.degrees(math.acos(max(-1.0, min(1.0, _dot(n, up)))))
    if vertical < -0.05:
        inst.time_to_impact = inst.radar / -vertical
    inst.warnings = warnings(inst, gear_level > 0.98, landed)
    return inst


def callout(before: float | None, after: float | None) -> float | None:
    """The altitude callout crossed on the way down between two radar readings, if any."""
    if before is None or after is None or after >= before:
        return None
    for c in CALLOUTS:
        if after <= c < before:
            return c
    return None


def tilt_of(q: Quat, up: Vec3) -> float:
    return math.acos(max(-1.0, min(1.0, _dot(qrotate(q, (0.0, 0.0, 1.0)), up))))


# Hover assist --------------------------------------------------------------------------------------------------
HOVER_RATE = 4.0  # m/s of climb or descent the vertical keys ask for
HOVER_GAIN = 1.6  # 1/s: how fast velocity errors are corrected


def hover_strafe(q: Quat, up: Vec3, vel_rel: Vec3, gravity: float, rcs: float, vertical_cmd: float,
                 lateral_cmd: tuple[float, float], forward_cmd: float) -> Vec3:
    """RCS translation commands (forward, left, up; -1..1) that hold a vertical speed of ``vertical_cmd``
    × ``HOVER_RATE`` against gravity and stop drifting sideways and forwards unless commanded."""
    if rcs <= 0:
        return (0.0, 0.0, 0.0)
    vertical = _dot(vel_rel, up)
    want_up = vertical_cmd * HOVER_RATE
    a_up = gravity + (want_up - vertical) * HOVER_GAIN
    horiz = _sub(vel_rel, _scale(up, vertical))
    fwd = qrotate(q, (1.0, 0.0, 0.0))
    left = qrotate(q, (0.0, 1.0, 0.0))
    a_world = _add(_scale(up, a_up), _scale(horiz, -HOVER_GAIN))
    cmd = [_dot(a_world, fwd) / rcs, _dot(a_world, left) / rcs, _dot(a_world, qrotate(q, (0.0, 0.0, 1.0))) / rcs]
    if forward_cmd:
        cmd[0] = forward_cmd
    if lateral_cmd[0]:
        cmd[1] = lateral_cmd[0]
    return (max(-1.0, min(1.0, cmd[0])), max(-1.0, min(1.0, cmd[1])), max(-1.0, min(1.0, cmd[2])))


def level_aim(q: Quat, up: Vec3) -> tuple[Vec3, Vec3]:
    """For the hover hold: the nose along the horizon (keeping its heading) and the ship's up along the
    local vertical."""
    f = qrotate(q, (1.0, 0.0, 0.0))
    h = _sub(f, _scale(up, _dot(f, up)))
    if _dot(h, h) < 1e-8:
        h = _sub(qrotate(q, (0.0, 0.0, -1.0)), _scale(up, _dot(qrotate(q, (0.0, 0.0, -1.0)), up)))
    return _unit(h), up


def body_to_mesh(p: Vec3) -> Vec3:
    """Body frame (FLU) to the ship mesh's frame (nose +X, up +Y, starboard +Z)."""
    return (p[0], p[2], -p[1])
