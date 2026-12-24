"""The surface explorer as an articulated human: skeleton, suit meshes and a procedural motion system.

**Skeleton.** A hierarchy of rigid parts (pelvis, abdomen, chest with backpack, neck, helmet, upper
arms, forearms, hands, thighs, shins, boots), each a small mesh whose origin is its joint. Lengths
follow human proportions for a figure :data:`HEIGHT` units tall (scaled up by the scene). Pose space:
+X forward, +Y up, +Z to the right, origin on the ground under the pelvis.

**Motion** (:class:`HumanAnimator`). Advanced on the fixed step from what the body actually did
(its plane velocity, facing, whether it is on the ground, its vertical speed), never from the keys, so
it cannot disagree with the rules:

* gait: a stride phase that advances by the distance travelled divided by the cycle length, so a
  planted foot stays put on the ground (no skating). Walk and run differ in cycle length, the share of
  the cycle each foot is on the ground (duty), knee lift, pelvis bob (vaulting over a straight leg when
  walking, compressing into it when running), arm swing and elbow bend; they blend by speed. Low
  gravity stretches the cycle into long, bounding strides.
* idle: breathing, a slow weight shift from foot to foot, and looking around.
* turning: the body turns towards its direction of travel on a spring; the chest and head lead it.
* lean: into acceleration, into turns, uphill, and a little forward when running.
* jump: a crouch before take-off, a tuck on the way up, legs reaching down on the way down, arms out
  for balance, and a landing compression scaled by how hard the landing was.
* feet: two-bone IK puts each foot on the terrain under it (the pelvis lowers to reach the lower foot
  on slopes); the boots tilt with the slope, roll off the toes and land heel first.

**Cinematic layer** (:attr:`HumanAnimator.cine`), set by cutscenes and blended in on springs, on top of
the motion above: ``hold`` (a held crouch, the anticipation before a jump), ``look`` (a slow head and
torso sweep across the horizon), ``reach`` (the right hand raised to shade the visor), ``point`` (the
left arm stretched towards the horizon), ``awe`` (chest up, a deep breath, a slight lean back).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

from starbound_remastered.gfx import mathx
from starbound_remastered.gfx.meshes import (
    DARK_METAL,
    GLASS,
    GLOW,
    PAINT,
    MeshData,
    box,
    cylinder,
    icosphere,
    loft,
    torus,
)
from starbound_remastered.ui.theme import linear

HEIGHT = 4.0  # top of the helmet in pose units
PELVIS = 2.12  # pelvis joint height standing straight
HIP = (0.0, -0.05, 0.24)  # hip joints from the pelvis (z mirrored per side)
THIGH = 0.96
SHIN = 0.95
ANKLE = 0.16  # ankle above the sole
SPINE = 0.15  # pelvis -> abdomen joint
ABDOMEN = 0.55  # abdomen -> chest joint
CHEST = 0.55  # chest -> neck
NECK = 0.18
SHOULDER = (-0.02, 0.42, 0.5)  # from the chest joint
UPPER_ARM = 0.74
FOREARM = 0.6
FOOT_SPREAD = 0.26  # half the distance between the feet

FABRIC = (0.0, 0.62, 0.0)
SOFT_METAL = (0.55, 0.42, 0.0)
VISOR = (0.7, 0.07, 0.0)

PARTS = ("pelvis", "abdomen", "chest", "neck", "head", "upper_arm_l", "forearm_l", "hand_l", "upper_arm_r",
         "forearm_r", "hand_r", "thigh_l", "shin_l", "foot_l", "thigh_r", "shin_r", "foot_r")
SIDES = ((-1, "l"), (1, "r"))


# Meshes ------------------------------------------------------------------------------------------------
def _down(mesh: MeshData) -> MeshData:
    """A mesh built along +X turned to hang down -Y from its joint."""
    return mesh.moved(pitch=-math.pi / 2)


def _up(mesh: MeshData) -> MeshData:
    return mesh.moved(pitch=math.pi / 2)


def _colors():  # type: ignore[no-untyped-def]
    return {
        "suit": linear((226, 230, 236)),
        "seam": linear((170, 178, 190)),
        "accent": linear((246, 150, 40)),
        "dark": linear((52, 58, 70)),
        "visor": linear((205, 150, 70)),
        "glow": linear((255, 175, 70)),
        "pack": linear((84, 94, 110)),
    }


def build_part(name: str) -> MeshData:
    """The suit mesh for one skeleton part, in that part's joint space."""
    c = _colors()
    side = -1.0 if name.endswith("_l") else 1.0
    base = name[:-2] if name.endswith(("_l", "_r")) else name
    m = MeshData()
    if base == "pelvis":
        m.merge(_up(loft([(-0.2, 0, 0.22, 0.3, 0), (-0.05, 0, 0.27, 0.37, 0), (0.12, 0, 0.26, 0.36, 0),
                          (0.22, 0, 0.22, 0.32, 0)], 16, c["suit"], FABRIC, squareness=0.3)))
        m.merge(_up(loft([(0.05, 0, 0.28, 0.38, 0), (0.15, 0, 0.28, 0.38, 0)], 16, c["dark"], DARK_METAL,
                         squareness=0.3)))  # belt
        m.merge(box(0.06, 0.12, 0.16, c["accent"], PAINT).moved(dx=0.28, dy=0.1))  # buckle
    elif base == "abdomen":
        m.merge(_up(loft([(-0.04, 0, 0.21, 0.3, 0), (0.25, 0, 0.22, 0.31, 0), (0.58, 0, 0.25, 0.36, 0)], 14,
                         c["seam"], FABRIC, squareness=0.25)))
    elif base == "chest":
        m.merge(_up(loft([(-0.04, 0.02, 0.25, 0.37, 0), (0.22, 0.03, 0.3, 0.45, 0), (0.45, 0.02, 0.29, 0.47, 0),
                          (0.6, 0.0, 0.2, 0.3, 0)], 18, c["suit"], FABRIC, squareness=0.35)))
        m.merge(box(0.08, 0.26, 0.5, c["accent"], PAINT).moved(dx=0.29, dy=0.32))  # chest plate
        m.merge(box(0.05, 0.05, 0.12, c["glow"], GLOW).moved(dx=0.33, dy=0.3, dz=0.14))  # status light
        # Life-support pack on the back, with an amber strip.
        m.merge(box(0.4, 0.82, 0.66, c["pack"], DARK_METAL).moved(dx=-0.47, dy=0.26))
        m.merge(box(0.12, 0.7, 0.2, c["seam"], SOFT_METAL).moved(dx=-0.7, dy=0.28, dz=0.22))
        m.merge(box(0.12, 0.7, 0.2, c["seam"], SOFT_METAL).moved(dx=-0.7, dy=0.28, dz=-0.22))
        m.merge(box(0.04, 0.5, 0.06, c["glow"], GLOW).moved(dx=-0.69, dy=0.28))
        m.merge(cylinder(0.05, 0.5, 8, c["dark"], DARK_METAL).moved(dx=-0.45, dy=0.72, dz=0.25, roll=0.0,
                                                                     pitch=0.6))  # antenna stub
        m.merge(torus(0.24, 0.06, 18, 8, c["dark"], DARK_METAL).moved(dy=0.6))  # neck ring
    elif base == "neck":
        m.merge(_up(cylinder(0.16, NECK + 0.05, 12, c["dark"], DARK_METAL, r2=0.15)))
    elif base == "head":
        m.merge(icosphere(2, c["suit"], PAINT).moved(dy=0.22, sx=0.36, sy=0.37, sz=0.36))
        m.merge(icosphere(2, c["visor"], VISOR).moved(dx=0.13, dy=0.24, sx=0.27, sy=0.23, sz=0.3))
        m.merge(box(0.3, 0.06, 0.06, c["accent"], PAINT).moved(dx=-0.02, dy=0.56))  # crest stripe
        for s in (-1, 1):
            m.merge(cylinder(0.08, 0.06, 10, c["dark"], DARK_METAL).moved(dy=0.22, dz=0.35 * s, yaw=math.pi / 2 * s))
            m.merge(box(0.08, 0.06, 0.06, c["glow"], GLOW).moved(dx=0.2, dy=0.42, dz=0.22 * s))  # lamps
    elif base == "upper_arm":
        m.merge(icosphere(1, c["suit"], FABRIC).moved(sx=0.2, sy=0.19, sz=0.2))
        m.merge(icosphere(1, c["accent"], PAINT).moved(dy=0.04, dz=0.05 * side, sx=0.2, sy=0.12, sz=0.17))
        m.merge(_down(cylinder(0.14, UPPER_ARM, 12, c["suit"], FABRIC, r2=0.12)))
        m.merge(icosphere(1, c["seam"], FABRIC).moved(dy=-UPPER_ARM, sx=0.12, sy=0.12, sz=0.12))
    elif base == "forearm":
        m.merge(_down(cylinder(0.12, FOREARM, 12, c["suit"], FABRIC, r2=0.1)))
        m.merge(_down(cylinder(0.125, 0.14, 12, c["accent"], PAINT)).moved(dy=-FOREARM + 0.16))  # cuff
        m.merge(box(0.1, 0.14, 0.05, c["dark"], DARK_METAL).moved(dx=0.0, dy=-0.3, dz=0.11 * -side))  # wrist pad
    elif base == "hand":
        m.merge(icosphere(1, c["dark"], DARK_METAL).moved(dy=-0.1, sx=0.1, sy=0.13, sz=0.07))
        m.merge(box(0.08, 0.14, 0.06, c["dark"], DARK_METAL).moved(dx=0.04, dy=-0.2))
        m.merge(box(0.05, 0.1, 0.04, c["dark"], DARK_METAL).moved(dx=0.08, dy=-0.08, dz=0.07 * -side))  # thumb
    elif base == "thigh":
        m.merge(_down(cylinder(0.19, THIGH, 12, c["suit"], FABRIC, r2=0.14)))
        m.merge(icosphere(1, c["suit"], FABRIC).moved(sx=0.19, sy=0.19, sz=0.19))
        m.merge(box(0.06, 0.2, 0.1, c["dark"], DARK_METAL).moved(dy=-0.4, dz=0.18 * side))  # pocket
    elif base == "shin":
        m.merge(icosphere(1, c["accent"], PAINT).moved(dx=0.1, sx=0.09, sy=0.12, sz=0.13))  # knee pad
        m.merge(_down(cylinder(0.14, SHIN, 12, c["suit"], FABRIC, r2=0.13)))
        m.merge(_down(cylinder(0.15, 0.34, 12, c["dark"], DARK_METAL, r2=0.14)).moved(dy=-SHIN + 0.34))  # boot top
    elif base == "foot":
        m.merge(box(0.58, 0.16, 0.24, c["dark"], DARK_METAL).moved(dx=0.12, dy=-ANKLE + 0.09))
        m.merge(box(0.6, 0.05, 0.26, c["accent"], PAINT).moved(dx=0.12, dy=-ANKLE + 0.025))  # sole
        m.merge(icosphere(1, c["dark"], DARK_METAL).moved(dx=0.4, dy=-ANKLE + 0.09, sx=0.12, sy=0.08, sz=0.12))
    else:
        raise KeyError(name)
    return m


# Matrix helpers ----------------------------------------------------------------------------------------------
def _pos(m: mathx.Mat4) -> tuple[float, float, float]:
    return (m[12], m[13], m[14])


def _chain(*ms: mathx.Mat4) -> mathx.Mat4:
    out = ms[0]
    for m in ms[1:]:
        out = mathx.mul(out, m)
    return out


def _T(x: float, y: float, z: float) -> mathx.Mat4:
    return mathx.translate(x, y, z)


def _local(m: mathx.Mat4, p: tuple[float, float, float]) -> tuple[float, float, float]:
    """A point into the space of a rigid transform (rotation + translation)."""
    d = (p[0] - m[12], p[1] - m[13], p[2] - m[14])
    return (m[0] * d[0] + m[1] * d[1] + m[2] * d[2], m[4] * d[0] + m[5] * d[1] + m[6] * d[2],
            m[8] * d[0] + m[9] * d[1] + m[10] * d[2])


def solve_leg(d: tuple[float, float, float], upper: float = THIGH,
              lower: float = SHIN) -> tuple[float, float, float]:
    """Two-bone IK: from a hip to a target ``d`` (hip space) -> (roll about X, pitch about Z, knee angle).

    The thigh's rotation is ``rotate_x(roll) @ rotate_z(pitch)``; the shin's is ``rotate_z(knee)``
    (negative: the knee bends forward). Out-of-reach targets are reached towards as far as possible."""
    dx, dy, dz = d
    lyz = math.hypot(dy, dz)
    roll = math.atan2(-dz, -dy) if lyz > 1e-6 else 0.0
    reach = math.hypot(dx, lyz)
    reach = max(abs(upper - lower) + 1e-3, min(upper + lower - 1e-4, reach))
    phi = math.atan2(dx, lyz)
    alpha = math.acos(max(-1.0, min(1.0, (upper * upper + reach * reach - lower * lower) / (2 * upper * reach))))
    beta = math.acos(max(-1.0, min(1.0, (upper * upper + lower * lower - reach * reach) / (2 * upper * lower))))
    return roll, phi + alpha, -(math.pi - beta)


def _smooth(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _approach(value: float, target: float, rate: float, dt: float) -> float:
    return value + (target - value) * (1.0 - math.exp(-rate * dt))


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


# Motion -----------------------------------------------------------------------------------------------------
@dataclass
class PoseResult:
    parts: list[tuple[str, mathx.Mat4]]  # part name -> model matrix in the frame given to pose()
    head: tuple[float, float, float]  # helmet centre
    lamp: tuple[float, float, float]  # a point just ahead of the visor
    feet: tuple[tuple[float, float, float], tuple[float, float, float]]  # soles (left, right)


PARAMS = ("phase", "yaw", "move", "run", "lean_f", "lean_s", "air", "rise", "crouch", "lead", "head_yaw", "t",
          "duty", "cycle", "flail", "hold", "look", "reach", "point", "awe")
CINE = ("hold", "look", "reach", "point", "awe")


class HumanAnimator:
    """Procedural motion for :func:`build_part`'s skeleton. ``scale`` is world units per pose unit."""

    def __init__(self, scale: float = 1.5, yaw: float = 0.0) -> None:
        self.scale = scale
        self.gravity = 1.0
        self.cur = {k: 0.0 for k in PARAMS}
        self.cur["yaw"] = yaw
        self.cur["cycle"] = 2.0
        self.cur["duty"] = 0.6
        self.prev = dict(self.cur)
        self.speed = 0.0
        self._vel = (0.0, 0.0)
        self.land_c = 0.0
        self.grade = 0.0
        self.footfalls: list[int] = []  # sides (-1 left, 1 right) whose heel struck this step
        #: Cutscene targets (0..1 each; ``look`` is -1..1, the side to sweep the gaze to). See the module doc.
        self.cine = {k: 0.0 for k in CINE}
        #: Which hand shades the visor in the cutscene (+1 or -1, the side's sign); the other hand points.
        #: The arrival camera sets it to the side it films from, so the gesture isn't hidden by the backpack.
        self.gesture_side = 1

    def reset_cine(self) -> None:
        for k in CINE:
            self.cine[k] = 0.0

    # Fixed step -------------------------------------------------------------------------------------------
    def landed(self, severity: float) -> None:
        self.land_c = max(self.land_c, 0.3 + 0.7 * max(0.0, min(1.0, severity)))

    def update(self, dt: float, vel: tuple[float, float], facing: tuple[float, float], grounded: bool, vh: float,
               windup: float = 0.0, gravity: float = 1.0, grade: float = 0.0) -> list[int]:
        """Advance one step. ``vel``/``facing`` are plane vectors (world units), ``vh`` vertical speed,
        ``windup`` 0..1 through the crouch before a jump, ``grade`` the ground's rise along the heading.
        Returns the sides whose heel struck the ground this step."""
        self.prev = dict(self.cur)
        c = self.cur
        self.gravity = g = max(0.05, gravity)
        s = self.scale
        speed = math.hypot(*vel)
        ax = (vel[0] - self._vel[0]) / dt if dt > 0 else 0.0
        ay = (vel[1] - self._vel[1]) / dt if dt > 0 else 0.0
        self._vel = vel
        self.speed = speed
        sb = speed / s  # pose units per second
        c["t"] += dt
        # Facing: along the travel when moving, else the last facing.
        if speed > 1.5:
            want = mathx.heading_to_yaw(math.atan2(vel[1], vel[0]))
        elif facing[0] or facing[1]:
            want = mathx.heading_to_yaw(math.atan2(facing[1], facing[0]))
        else:
            want = c["yaw"]
        diff = _wrap(want - c["yaw"])
        turn = diff * (1.0 - math.exp(-(10.0 if grounded else 3.0) * dt))
        c["yaw"] += turn
        yaw_rate = turn / dt if dt > 0 else 0.0
        c["lead"] = _approach(c["lead"], max(-0.55, min(0.55, diff * 0.6)), 12.0, dt)
        # Gait shape by Froude number (v² / g·L: walking below 0.5, running above), the way legged animals
        # choose their gait on any world; light worlds bound in long, slow strides. The explorer is
        # 1.8 m tall (0.3 m per world unit), legs 0.9 m.
        bound = min(1.8, g ** -0.35) if g < 1.0 else 1.0
        fr = (speed * 0.3) ** 2 / (g * 9.80665 * 0.9)
        run = _smooth((fr - 0.35) / 0.6)
        moving = 1.0 if sb > 0.6 and grounded else 0.0
        c["move"] = _approach(c["move"], moving, 7.0 if moving else 5.0, dt)
        c["run"] = _approach(c["run"], run, 4.0, dt)
        # Stride (two steps) in pose units (0.45 m): ~1.5 m walking at 1.4 m/s, ~2.8 m running at 4 m/s.
        cycle = max(1.4, min(11.5, 2.0 + sb * 0.42)) * bound
        c["cycle"] = _approach(c["cycle"], cycle, 6.0, dt)
        duty = _lerp(0.62, 0.34, c["run"]) / (1.0 + 0.6 * (bound - 1.0))
        c["duty"] = min(duty, 2.5 / max(c["cycle"], 1e-3))
        # Stride phase: distance over cycle length, so planted feet do not slide.
        self.footfalls = []
        if grounded and sb > 0.05:
            before = c["phase"]
            c["phase"] += sb * dt / max(c["cycle"], 1e-3)
            for side, offset in ((-1, 0.0), (1, 0.5)):
                if math.floor(before + offset) != math.floor(c["phase"] + offset) and c["move"] > 0.3:
                    self.footfalls.append(side)
        # Lean: into acceleration along the heading, into turns, uphill, and forward when running.
        hx, hy = math.cos(-c["yaw"]), math.sin(-c["yaw"])
        accel_f = (ax * hx + ay * hy) / s
        self.grade = _approach(self.grade, grade if grounded else 0.0, 6.0, dt)
        lean_f = max(-0.22, min(0.3, accel_f * 0.004)) + 0.16 * c["run"] * c["move"] + self.grade * 0.35
        c["lean_f"] = _approach(c["lean_f"], lean_f, 8.0, dt)
        lean_s = max(-0.3, min(0.3, -yaw_rate * sb * 0.012)) if grounded else 0.0
        c["lean_s"] = _approach(c["lean_s"], lean_s, 6.0, dt)
        # Air and crouch.
        c["air"] = _approach(c["air"], 0.0 if grounded else 1.0, 14.0 if grounded else 7.0, dt)
        c["rise"] = _approach(c["rise"], _smooth(0.5 + vh / 18.0), 6.0, dt)
        self.land_c *= math.exp(-6.5 * dt)
        crouch = max(self.land_c, 0.75 * _smooth(windup / 0.8)) if grounded else 0.0
        c["crouch"] = _approach(c["crouch"], crouch, 30.0 if crouch > c["crouch"] else 9.0, dt)
        c["flail"] = _approach(c["flail"], 1.0 if (not grounded and g < 0.6) else 0.0, 3.0, dt)
        # Cinematic layer: slow, weighty springs.
        for k in CINE:
            rate = 7.0 if k == "hold" else 2.2 if k == "look" else 3.2
            c[k] = _approach(c[k], self.cine[k], rate, dt)
        c["crouch"] = max(c["crouch"], 0.8 * c["hold"])
        # Idle look-around (fades out when moving, and when a cutscene directs the gaze).
        t = c["t"]
        free = 1.0 - min(1.0, abs(c["look"]) * 3.0 + c["reach"] + c["point"])
        look = 0.65 * math.sin(t * 0.41) * _smooth(math.sin(t * 0.17) * 2.0) * (1.0 - c["move"]) * free
        c["head_yaw"] = _approach(c["head_yaw"], look + c["lead"] * 0.8 + c["look"] * 0.95, 5.0, dt)
        return self.footfalls

    # Pose -----------------------------------------------------------------------------------------------
    def params(self, alpha: float) -> dict[str, float]:
        a = max(0.0, min(1.0, alpha))
        return {k: self.prev[k] + (self.cur[k] - self.prev[k]) * a for k in PARAMS}

    def _gait(self, p: dict[str, float], offset: float) -> tuple[float, float, float, float]:
        """One leg's ground-phase foot: (x along the heading, lift, normalised fore-aft -1..1, heel lift 0..1)."""
        t = (p["phase"] + offset) % 1.0
        duty = max(0.05, min(0.95, p["duty"]))
        half = duty * p["cycle"] / 2.0
        if t < duty:  # stance: planted, sliding back under the body at exactly the travel speed
            u = t / duty
            x = half * (1.0 - 2.0 * u)
            heel = _smooth((u - 0.62) / 0.38)
            return x, 0.0, x / max(half, 1e-6), heel
        u = (t - duty) / (1.0 - duty)
        shaped = _lerp(_smooth(u), _smooth(u) ** 1.5, p["run"])
        x = -half + 2.0 * half * shaped
        lift = math.sin(math.pi * min(1.0, u * (1.0 + 0.25 * p["run"]))) * (0.22 + 0.75 * p["run"])
        lift = max(0.0, lift) * min(1.0, p["cycle"] / 3.0)
        return x, lift, x / max(half, 1e-6), 0.0

    def pose(self, alpha: float, origin: tuple[float, float, float], world_xy: tuple[float, float],
             body_h: float, height_at: Callable[[float, float], float] | None = None,
             frame_offset: tuple[float, float] = (0.0, 0.0)) -> PoseResult:
        """Model matrices for every part.

        ``origin`` is where the body stands in the output frame (e.g. camera-relative), ``world_xy`` and
        ``body_h`` its plane position and height in the world (for the terrain under each foot)."""
        p = self.params(alpha)
        s = self.scale
        yaw = p["yaw"]
        move, run, air, crouch = p["move"], p["run"], p["air"], p["crouch"]
        heading = (math.cos(-yaw), math.sin(-yaw))
        right = (-heading[1], heading[0])
        t = p["t"]

        def ground(fx: float, fz: float) -> float:
            """Terrain under a pose-space point, in pose units relative to the body."""
            if height_at is None:
                return 0.0
            wx = world_xy[0] + (heading[0] * fx + right[0] * fz) * s
            wy = world_xy[1] + (heading[1] * fx + right[1] * fz) * s
            return (height_at(wx, wy) - body_h) / s

        idle = 1.0 - move
        # Pelvis: bob, weight shift, crouch, lowering to the lower foot.
        duty = p["duty"]
        bob_phase = math.cos(4 * math.pi * (p["phase"] - duty / 2))
        bob = move * (0.05 * bob_phase * (1 - run) - 0.1 * bob_phase * run - 0.1 * run)
        breath = math.sin(t * 1.7)
        shift = idle * 0.06 * math.sin(t * 0.55)
        feet = {}
        for side, tag in SIDES:
            offset = 0.0 if side < 0 else 0.5
            gx, lift, norm, heel = self._gait(p, offset)
            idle_x = 0.06 * side
            fx = _lerp(idle_x, gx, move)
            fz = FOOT_SPREAD * side - shift * 0.3
            g_here = ground(fx, fz) * (1.0 - air)
            feet[side] = [fx, g_here + ANKLE + lift * move + heel * 0.12 * move, fz, norm * move, heel * move,
                          lift * move]
        lowest = min(feet[-1][1], feet[1][1]) - ANKLE
        drop = max(0.0, -lowest) * (1.0 - air)
        rise_above = max(0.0, min(feet[-1][1], feet[1][1]) - ANKLE - 0.6) * (1.0 - air)  # both feet up a step
        pelvis_y = PELVIS - 0.03 + bob - crouch * 0.62 - drop + rise_above - 0.08 * air * (1 - p["rise"]) + breath * 0.008
        pelvis_x = -0.12 * crouch + 0.05 * p["lean_f"]
        hip_roll = move * (1 - run) * 0.06 * math.sin(2 * math.pi * p["phase"]) + shift * 0.8
        twist = move * (0.12 + 0.08 * run) * math.sin(2 * math.pi * p["phase"] + math.pi / 2)
        awe = p["awe"]
        lean_f = p["lean_f"] + crouch * 0.38 - 0.12 * awe
        breath = breath * (1.0 + 2.5 * awe)
        pelvis = _chain(_T(pelvis_x, pelvis_y, shift), mathx.rotate_y(twist), mathx.rotate_x(p["lean_s"] * 0.5 + hip_roll),
                        mathx.rotate_z(-lean_f * 0.45))
        abdomen = _chain(pelvis, _T(0.0, SPINE, 0.0), mathx.rotate_y(-twist * 0.6),
                         mathx.rotate_z(-lean_f * 0.35 - breath * 0.012), mathx.rotate_x(p["lean_s"] * 0.3 - hip_roll * 0.7))
        chest = _chain(abdomen, _T(0.0, ABDOMEN, 0.0),
                       mathx.rotate_y(-twist * 0.7 + p["lead"] * 0.5 + p["look"] * 0.35),
                       mathx.rotate_z(-lean_f * 0.25 - breath * 0.02 + 0.1 * air * (1 - p["rise"]) + 0.1 * awe))
        neck = _chain(chest, _T(0.0, CHEST, 0.0), mathx.rotate_y(p["head_yaw"] * 0.35 - p["lead"] * 0.1),
                      mathx.rotate_z(lean_f * 0.45))
        head = _chain(neck, _T(0.0, NECK, 0.0), mathx.rotate_y(p["head_yaw"] * 0.65),
                      mathx.rotate_z(lean_f * 0.3 + 0.04 * math.sin(t * 0.3) * idle + 0.16 * awe - 0.12 * p["reach"]))
        out: list[tuple[str, mathx.Mat4]] = [("pelvis", pelvis), ("abdomen", abdomen), ("chest", chest), ("neck", neck),
                                             ("head", head)]
        # Legs: ground targets blended with the airborne tuck, then two-bone IK.
        rise = p["rise"]
        soles = {}
        for side, tag in SIDES:
            fx, fy, fz, norm, heel, lift = feet[side]
            lead_leg = side < 0
            tuck_x = (0.42 if lead_leg else -0.2) * rise + (0.18 if lead_leg else 0.02) * (1 - rise)
            tuck_y = (0.85 if lead_leg else 0.45) * rise + (0.12 if lead_leg else 0.05) * (1 - rise)
            air_target = (pelvis_x + tuck_x, pelvis_y + HIP[1] - THIGH - SHIN + tuck_y, fz)
            target = (_lerp(fx, air_target[0], air), _lerp(fy, air_target[1], air), fz)
            hip_m = _chain(pelvis, _T(HIP[0], HIP[1], HIP[2] * side))
            roll, pitch, knee = solve_leg(_local(hip_m, target))
            thigh = _chain(hip_m, mathx.rotate_x(roll), mathx.rotate_z(pitch))
            shin = _chain(thigh, _T(0.0, -THIGH, 0.0), mathx.rotate_z(knee))
            ankle = _chain(shin, _T(0.0, -SHIN, 0.0))
            # The boot: flat on the slope, rolling off the toes, landing heel first, pointing in the air.
            ga, gb = ground(fx + 0.35, fz), ground(fx - 0.35, fz)
            slope = math.atan2(ga - gb, 0.7) * (1.0 - air)
            strike = 0.25 * _smooth(norm) if lift > 0.02 else 0.0  # toes up as the swinging foot comes through
            foot_pitch = slope - heel * 0.65 + strike * move - air * (0.35 * rise + 0.05)
            foot = mathx.mul(_T(*_pos(ankle)), mathx.rotate_z(foot_pitch))
            out += [(f"thigh_{tag}", thigh), (f"shin_{tag}", shin), (f"foot_{tag}", foot)]
            soles[side] = _pos(mathx.mul(foot, _T(0.12, -ANKLE, 0.0)))
        # Arms: counter-swing to the opposite leg, bent for running, out for balance in the air.
        for side, tag in SIDES:
            other = feet[-side][3]
            swing = (0.42 + 0.5 * run) * other * move
            swing -= crouch * 0.5  # thrown back in the crouch before a jump
            flail = p["flail"] * 0.35 * math.sin(t * 2.2 + side)
            swing = _lerp(swing, 0.35 * rise - 0.1 + flail, air)
            abduct = 0.12 + 0.04 * breath * idle + air * (0.55 + 0.35 * rise) + crouch * 0.1
            elbow = 0.22 + 1.15 * run * move + 0.25 * crouch + air * 0.4 + max(0.0, swing) * 0.3
            # Cutscene gestures: one hand shades the visor, the other arm points at the horizon.
            if side == self.gesture_side and p["reach"] > 0.001:
                k = _smooth(p["reach"])
                swing, abduct, elbow = _lerp(swing, 2.0, k), _lerp(abduct, 0.55, k), _lerp(elbow, 2.05, k)
            if side == -self.gesture_side and p["point"] > 0.001:
                k = _smooth(p["point"])
                swing, abduct, elbow = _lerp(swing, 1.45, k), _lerp(abduct, 0.35, k), _lerp(elbow, 0.08, k)
            shoulder = _chain(chest, _T(SHOULDER[0], SHOULDER[1], SHOULDER[2] * side), mathx.rotate_x(-side * abduct),
                              mathx.rotate_z(swing), mathx.rotate_y(-side * 0.15 * run * move))
            forearm = _chain(shoulder, _T(0.0, -UPPER_ARM, 0.0), mathx.rotate_z(elbow))
            hand = _chain(forearm, _T(0.0, -FOREARM, 0.0), mathx.rotate_z(0.1 + 0.15 * run))
            out += [(f"upper_arm_{tag}", shoulder), (f"forearm_{tag}", forearm), (f"hand_{tag}", hand)]
        root = mathx.mul(_T(*origin), mathx.mul(mathx.rotate_y(yaw), mathx.scale(s)))
        parts = [(name, mathx.mul(root, m)) for name, m in out]
        head_c = mathx.transform(root, _pos(mathx.mul(head, _T(0.0, 0.22, 0.0))))[:3]
        lamp = mathx.transform(root, _pos(mathx.mul(head, _T(0.5, 0.3, 0.0))))[:3]
        feet_w = tuple(mathx.transform(root, soles[side])[:3] for side in (-1, 1))
        return PoseResult(parts, head_c, lamp, feet_w)  # type: ignore[arg-type]


def rest_pose() -> PoseResult:
    """Standing still on flat ground (tests and previews)."""
    return HumanAnimator(scale=1.0).pose(1.0, (0.0, 0.0, 0.0), (0.0, 0.0), 0.0)
