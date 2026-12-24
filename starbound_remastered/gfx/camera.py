"""The hovering chase camera: behind and above the ship, looking along its heading.

The game's rules live on a plane (original x, y -> world X, Z; +Y is up). The camera hovers
``distance`` behind and ``height`` above the focus, turns with the heading on a spring (so a turn
swings the view smoothly instead of snapping), pulls back a little with speed, and can shake.

Rendering is camera-relative: :meth:`frame` returns matrices in a space whose origin is the focus,
so far-away coordinates never reach the GPU as large floats.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from starbound_remastered.core.rng import unit_float
from starbound_remastered.gfx import mathx

NEAR = 0.5
FAR = 60000.0            # the far plane with a standard depth buffer (no reversed-Z)
SCALED_START = 0.35      # with a finite far plane, bodies beyond this share of it are drawn in scaled space

_far = FAR


def configure_depth(reversed_z: bool) -> None:
    """Pick the far plane for the context's depth mode: none (the infinite projection) under reversed-Z,
    whose ``near / distance`` float depth stays precise from the cockpit out to the stars; otherwise the
    standard buffer's finite plane, with far bodies drawn in scaled space (:meth:`FrameView.place`)."""
    global _far
    _far = math.inf if reversed_z else FAR


def depth_far() -> float:
    return _far


@dataclass(frozen=True)
class FrameView:
    origin: tuple[float, float]       # world (plane) position the matrices are relative to
    eye: tuple[float, float, float]   # camera position, relative to origin
    view: mathx.Mat4
    proj: mathx.Mat4
    view_proj: mathx.Mat4
    right: tuple[float, float, float]
    up: tuple[float, float, float]
    forward: tuple[float, float, float]
    size: tuple[int, int]             # viewport in pixels
    fov: float
    near: float = NEAR
    far: float = FAR

    def rel(self, x: float, y: float, h: float = 0.0) -> tuple[float, float, float]:
        """A world plane point (and height) in this frame's camera-relative space."""
        return (x - self.origin[0], h, y - self.origin[1])

    def place(self, p: tuple[float, float, float], radius: float) -> tuple[tuple[float, float, float], float]:
        """Where to draw a body of ``radius`` at camera-relative ``p``: as it is when the far plane is
        infinite (reversed-Z), else, past ``SCALED_START`` of the far plane, pulled in along the line of sight
        and shrunk by the same factor (scaled space): the same size on screen, in the same depth order."""
        if math.isinf(self.far):
            return p, radius
        e = self.eye
        d = math.sqrt((p[0] - e[0]) ** 2 + (p[1] - e[1]) ** 2 + (p[2] - e[2]) ** 2)
        start = self.far * SCALED_START
        if d <= start:
            return p, radius
        span = self.far * 0.9 - start
        k = (start + span * (1.0 - start / d)) / d
        if radius * k > start * 0.9:  # still nothing may reach out past the near objects
            k = start * 0.9 / radius
        return (e[0] + (p[0] - e[0]) * k, e[1] + (p[1] - e[1]) * k, e[2] + (p[2] - e[2]) * k), radius * k

    def project(self, p: tuple[float, float, float]) -> tuple[float, float, float] | None:
        """Camera-relative point -> (screen x, screen y, depth 0..1) in pixels, or ``None`` behind the camera."""
        cx, cy, cz, cw = mathx.transform(self.view_proj, p)
        if cw <= 1e-4:
            return None
        nx, ny, nz = cx / cw, cy / cw, cz / cw
        w, h = self.size
        return ((nx * 0.5 + 0.5) * w, (0.5 - ny * 0.5) * h, nz * 0.5 + 0.5)

    def project_world(self, x: float, y: float, h: float = 0.0) -> tuple[float, float, float] | None:
        return self.project(self.rel(x, y, h))

    def screen_direction(self, x: float, y: float, h: float = 0.0) -> tuple[float, float, bool]:
        """Direction from the screen centre towards a world point (unit vector) and whether it is on screen.

        Taken from the point's offsets along the camera's right and up axes, which give the same direction as
        the projection for points in front and change smoothly as a point passes beside or behind the camera
        (dividing by the depth there flips the sign and made edge arrows jump from side to side). Points
        behind lean towards the bottom edge, more the further behind they are."""
        p = self.rel(x, y, h)
        cx, cy, _, cw = mathx.transform(self.view_proj, p)
        on = cw > 1e-4 and -1.0 <= cx / cw <= 1.0 and -1.0 <= cy / cw <= 1.0
        f, r, u = self.forward, self.right, self.up
        e = self.eye
        p = (p[0] - e[0], p[1] - e[1], p[2] - e[2])  # from the eye
        n = math.sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]) or 1.0
        along = (p[0] * f[0] + p[1] * f[1] + p[2] * f[2]) / n
        dx = (p[0] * r[0] + p[1] * r[1] + p[2] * r[2]) / n
        dy = -(p[0] * u[0] + p[1] * u[1] + p[2] * u[2]) / n + max(0.0, -along) * 0.5
        length = math.hypot(dx, dy)
        if length < 1e-9:
            return 0.0, 1.0, on
        return dx / length, dy / length, on

    def ray(self, sx: float, sy: float) -> tuple[float, float, float]:
        """The unit direction (camera-relative space) through screen pixel ``sx``, ``sy``."""
        w, h = self.size
        th = math.tan(self.fov / 2)
        nx = (sx / max(1, w)) * 2.0 - 1.0
        ny = 1.0 - (sy / max(1, h)) * 2.0
        aspect = w / max(1, h)
        f, r, u = self.forward, self.right, self.up
        d = tuple(f[i] + r[i] * nx * th * aspect + u[i] * ny * th for i in range(3))
        return mathx.normalize(d)  # type: ignore[arg-type]

    def screen_to_plane(self, sx: float, sy: float, h: float = 0.0) -> tuple[float, float] | None:
        """The world plane point under a screen pixel (at height ``h``), or ``None`` if the ray misses it."""
        d = self.ray(sx, sy)
        e = self.eye
        if abs(d[1]) < 1e-6:
            return None
        t = (h - e[1]) / d[1]
        if t <= 0:
            return None
        return (e[0] + d[0] * t + self.origin[0], e[2] + d[2] * t + self.origin[1])

    def distance_to(self, p: tuple[float, float, float]) -> float:
        e = self.eye
        return math.sqrt((p[0] - e[0]) ** 2 + (p[1] - e[1]) ** 2 + (p[2] - e[2]) ** 2)

    def pixels_per_unit(self, p: tuple[float, float, float]) -> float:
        """Approximate on-screen pixels per world unit at a camera-relative point."""
        d = max(self.distance_to(p), self.near)
        return self.size[1] / (2.0 * math.tan(self.fov / 2) * d)

    def in_view(self, p: tuple[float, float, float], radius: float) -> bool:
        """Sphere against the view frustum (cheap test: behind-plane and screen bounds with margin)."""
        e, f = self.eye, self.forward
        rel = (p[0] - e[0], p[1] - e[1], p[2] - e[2])
        depth = rel[0] * f[0] + rel[1] * f[1] + rel[2] * f[2]
        if depth < -radius or depth - radius > self.far:
            return False
        if depth <= radius:
            return True
        aspect = self.size[0] / max(1, self.size[1])
        th = math.tan(self.fov / 2)
        r = self.right
        u = self.up
        x = rel[0] * r[0] + rel[1] * r[1] + rel[2] * r[2]
        y = rel[0] * u[0] + rel[1] * u[1] + rel[2] * u[2]
        slack = radius * 1.5
        return abs(x) <= depth * th * aspect + slack and abs(y) <= depth * th + slack


@dataclass
class HoverCamera:
    distance: float = 46.0
    height: float = 17.0
    look_ahead: float = 26.0
    look_height: float = 2.0
    fov_degrees: float = 62.0
    yaw_stiffness: float = 4.5      # how fast the camera swings round behind a turning ship (1/s)
    follow_stiffness: float = 12.0  # position spring (1/s)
    speed_pullback: float = 0.06    # extra distance per unit of speed
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0                # heading the camera looks along (original angle convention)
    prev_x: float = 0.0
    prev_y: float = 0.0
    prev_yaw: float = 0.0
    speed: float = 0.0
    prev_speed: float = 0.0
    shake: float = 0.0
    shake_enabled: bool = True
    time: float = 0.0
    zoom: float = 1.0               # mouse wheel / settings: scales distance and height
    #: Orbit mode (mouse flight): the camera keeps its own heading and pitch, turned by dragging, instead of
    #: swinging round behind the ship.
    orbit: bool = False
    orbit_yaw: float = 0.0
    orbit_pitch: float = 0.36
    target_yaw: float = 0.0
    target_pitch: float = 0.36
    prev_orbit_yaw: float = 0.0
    prev_orbit_pitch: float = 0.36
    _size: tuple[int, int] = field(default=(1600, 900), repr=False)

    ORBIT_PITCH_MIN = -1.2
    ORBIT_PITCH_MAX = 1.45
    ZOOM_RANGE = (0.6, 1.8)
    MAX_LAG = 30.0  # metres the camera may trail the ship (the spring alone trails speed / stiffness)
    ORBIT_ZOOM_RANGE = (0.35, 9.0)

    def set_orbit(self, on: bool) -> None:
        """Switch between the chase view and the free orbit; the orbit starts from the chase heading."""
        if on == self.orbit:
            return
        self.orbit = on
        if on:
            self.orbit_yaw = self.prev_orbit_yaw = self.target_yaw = self.yaw
            self.orbit_pitch = self.prev_orbit_pitch = self.target_pitch = 0.36
        self.zoom = max(self.zoom_range[0], min(self.zoom_range[1], self.zoom))

    @property
    def zoom_range(self) -> tuple[float, float]:
        return self.ORBIT_ZOOM_RANGE if self.orbit else self.ZOOM_RANGE

    def zoom_by(self, factor: float) -> None:
        lo, hi = self.zoom_range
        self.zoom = max(lo, min(hi, self.zoom * factor))

    def drag(self, dx: float, dy: float) -> None:
        """Turn the orbit by a mouse drag of ``dx``, ``dy`` pixels."""
        self.target_yaw += dx * 0.006
        self.target_pitch = max(self.ORBIT_PITCH_MIN, min(self.ORBIT_PITCH_MAX, self.target_pitch + dy * 0.005))

    def shift(self, dx: float, dy: float) -> None:
        """The world's floating origin moved by (dx, dy): follow it without any visible motion."""
        self.x -= dx
        self.y -= dy
        self.prev_x -= dx
        self.prev_y -= dy

    def snap_to(self, x: float, y: float, heading: float | None = None) -> None:
        self.x = self.prev_x = x
        self.y = self.prev_y = y
        if heading is not None:
            self.yaw = self.prev_yaw = heading

    def follow(self, x: float, y: float, heading: float, speed: float, dt: float, rigid: bool = False,
               carry: tuple[float, float] = (0.0, 0.0)) -> None:
        """Advance one fixed step towards a target position and heading (``rigid``: lock onto it, for warp).
        ``carry`` is how far the target's frame of reference moved this step (a station's orbit carries the
        ship at kilometres a second): the camera moves with it exactly and springs only on the rest."""
        self.prev_x, self.prev_y, self.prev_yaw, self.prev_speed = self.x, self.y, self.yaw, self.speed
        self.x += carry[0]
        self.y += carry[1]
        k = 1.0 if rigid else 1.0 - math.exp(-self.follow_stiffness * dt)
        self.x += (x - self.x) * k
        self.y += (y - self.y) * k
        # The spring trails the ship by about speed / stiffness: a few metres at flying speeds (it shows the
        # speed), but hundreds of metres at real-scale speeds relative to the frame (on leaving a station's
        # frame for a planet's, the ship is suddenly moving at kilometres a second): keep it close.
        lag = math.hypot(x - self.x, y - self.y)
        if lag > self.MAX_LAG:
            pull = 1.0 - self.MAX_LAG / lag
            self.x += (x - self.x) * pull
            self.y += (y - self.y) * pull
        diff = (heading - self.yaw + math.pi) % (2 * math.pi) - math.pi
        self.yaw += diff * (1.0 - math.exp(-self.yaw_stiffness * dt))
        self.speed += (speed - self.speed) * (1.0 - math.exp(-3.0 * dt))
        self.prev_orbit_yaw, self.prev_orbit_pitch = self.orbit_yaw, self.orbit_pitch
        k_orbit = 1.0 - math.exp(-14.0 * dt)
        self.orbit_yaw += (self.target_yaw - self.orbit_yaw) * k_orbit
        self.orbit_pitch += (self.target_pitch - self.orbit_pitch) * k_orbit
        if not self.orbit:
            self.target_yaw = self.orbit_yaw = self.prev_orbit_yaw = self.yaw
        self.shake = max(0.0, self.shake - dt * 9.0)
        self.time += dt

    def add_shake(self, amount: float) -> None:
        if self.shake_enabled:
            self.shake = min(8.0, self.shake + amount)

    def set_viewport(self, size: tuple[int, int]) -> None:
        self._size = (max(1, size[0]), max(1, size[1]))

    def view_center(self, alpha: float = 1.0) -> tuple[float, float]:
        return (self.prev_x + (self.x - self.prev_x) * alpha, self.prev_y + (self.y - self.prev_y) * alpha)

    def interpolated_yaw(self, alpha: float) -> float:
        diff = (self.yaw - self.prev_yaw + math.pi) % (2 * math.pi) - math.pi
        return self.prev_yaw + diff * alpha

    def frame(self, alpha: float = 1.0, size: tuple[int, int] | None = None) -> FrameView:
        size = size or self._size
        ox, oy = self.view_center(alpha)
        yaw = self.interpolated_yaw(alpha)
        speed = self.prev_speed + (self.speed - self.prev_speed) * alpha
        if self.orbit:
            oyaw = self.prev_orbit_yaw + (self.orbit_yaw - self.prev_orbit_yaw) * alpha
            pitch = self.prev_orbit_pitch + (self.orbit_pitch - self.prev_orbit_pitch) * alpha
            dist = math.hypot(self.distance, self.height) * self.zoom
            fx, fz = math.cos(oyaw), math.sin(oyaw)
            cp = math.cos(pitch)
            eye = [-fx * dist * cp, math.sin(pitch) * dist + self.look_height, -fz * dist * cp]
            target = [0.0, self.look_height, 0.0]
        else:
            fx, fz = math.cos(yaw), math.sin(yaw)
            dist = (self.distance + speed * self.speed_pullback) * self.zoom
            eye = [-fx * dist, self.height * self.zoom + speed * self.speed_pullback * 0.3, -fz * dist]
            target = [fx * self.look_ahead, self.look_height, fz * self.look_ahead]
        if self.shake > 0:
            s = self.shake * 0.35
            t = self.time * 37.0
            jitter = (unit_float(int(t), 1) - 0.5, unit_float(int(t), 2) - 0.5, unit_float(int(t), 3) - 0.5)
            for i in range(3):
                eye[i] += jitter[i] * s
                target[i] += jitter[i] * s * 0.5
        fov = math.radians(self.fov_degrees)
        view = mathx.look_at(tuple(eye), tuple(target), (0.0, 1.0, 0.0))
        far = depth_far()
        proj = mathx.perspective(fov, size[0] / max(1, size[1]), NEAR, far)
        right = (view[0], view[4], view[8])
        up = (view[1], view[5], view[9])
        forward = (-view[2], -view[6], -view[10])
        return FrameView((ox, oy), tuple(eye), view, proj, mathx.mul(proj, view), right, up, forward,  # type: ignore[arg-type]
                         size, fov, NEAR, far)


def orbit_view(target: tuple[float, float, float], yaw: float, pitch: float, distance: float, fov_degrees: float,
               size: tuple[int, int], origin: tuple[float, float] = (0.0, 0.0), near: float = NEAR,
               far: float = FAR) -> FrameView:
    """A free camera orbiting a point (menus, the hangar, the star map)."""
    eye = (target[0] + math.cos(yaw) * math.cos(pitch) * distance, target[1] + math.sin(pitch) * distance,
           target[2] + math.sin(yaw) * math.cos(pitch) * distance)
    return look_view(eye, target, fov_degrees, size, origin, near, far)


def look_view(eye: tuple[float, float, float], target: tuple[float, float, float], fov_degrees: float,
              size: tuple[int, int], origin: tuple[float, float] = (0.0, 0.0), near: float = NEAR,
              far: float = FAR) -> FrameView:
    fov = math.radians(fov_degrees)
    view = mathx.look_at(eye, target, (0.0, 1.0, 0.0))
    proj = mathx.perspective(fov, size[0] / max(1, size[1]), near, far)
    return FrameView(origin, eye, view, proj, mathx.mul(proj, view), (view[0], view[4], view[8]),
                     (view[1], view[5], view[9]), (-view[2], -view[6], -view[10]), size, fov, near, far)
