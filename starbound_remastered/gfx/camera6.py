"""The cameras of six-degree-of-freedom flight (Sol): chase, cockpit and a free orbit about the ship.

Rendering stays camera-relative: the frame's origin is the ship's interpolated position, and every other
thing is placed relative to it in float64 before it reaches the GPU as float32 (``gfx.solar``). Render
space is ``sim.astro``'s: the ecliptic turned so +Y is ecliptic north (``x, z, -y``).

* **Chase:** behind and above the ship in its own frame, following its orientation through a critically
  damped spring (a slerp each frame), so turns swing the view instead of snapping it, and rolls roll the
  horizon. Right-drag looks around; letting go recentres.
* **Cockpit:** at the canopy, looking down the nose; the hull is not drawn.
* **Orbit:** free about the ship in the ecliptic frame (right-drag turns, the wheel zooms), for looking at
  the ship and what is around it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from starbound_remastered.core.rng import unit_float
from starbound_remastered.gfx import mathx
from starbound_remastered.gfx.camera import NEAR, FrameView, depth_far
from starbound_remastered.sim import astro
from starbound_remastered.sim.sol.flight import Quat, qrotate, slerp

MODES: tuple[str, ...] = ("chase", "cockpit", "orbit")
MODE_NAMES = {"chase": "CHASE CAMERA", "cockpit": "COCKPIT VIEW", "orbit": "ORBIT CAMERA"}
CANOPY = (9.5, 0.0, 2.4)  # metres from the ship's centre in its frame (forward, left, up)


def render(v) -> tuple[float, float, float]:  # type: ignore[no-untyped-def]
    """An ecliptic vector in render space."""
    return astro.ecliptic_to_render(v)


@dataclass
class ChaseCamera6:
    mode: str = "chase"
    distance: float = 42.0
    height: float = 9.0
    zoom: float = 1.0
    fov_degrees: float = 70.0
    stiffness: float = 7.0  # 1/s
    look_yaw: float = 0.0  # free look offsets (chase), radians
    look_pitch: float = 0.0
    orbit_yaw: float = 0.6
    orbit_pitch: float = 0.3
    shake: float = 0.0
    shake_enabled: bool = True
    time: float = 0.0
    _q: Quat | None = None
    _prev_q: Quat | None = None
    _size: tuple[int, int] = (1280, 720)

    def cycle(self) -> str:
        self.mode = MODES[(MODES.index(self.mode) + 1) % len(MODES)]
        self.look_yaw = self.look_pitch = 0.0
        return self.mode

    def snap_to(self, *_args: object) -> None:
        """Drop the spring's lag (after a jump, a load or a tow)."""
        self._q = self._prev_q = None

    def set_viewport(self, size: tuple[int, int]) -> None:
        self._size = size

    def zoom_by(self, factor: float) -> None:
        self.zoom = max(0.35, min(40.0, self.zoom * factor))

    def drag(self, dx: float, dy: float) -> None:
        if self.mode == "orbit":
            self.orbit_yaw += dx * 0.006
            self.orbit_pitch = max(-1.5, min(1.5, self.orbit_pitch + dy * 0.006))
        else:
            self.look_yaw = max(-2.8, min(2.8, self.look_yaw - dx * 0.005))
            self.look_pitch = max(-1.3, min(1.3, self.look_pitch - dy * 0.005))

    def add_shake(self, amount: float) -> None:
        self.shake = min(6.0, self.shake + amount)

    def follow(self, q: Quat, dt: float, dragging: bool) -> None:
        """Advance the spring towards the ship's orientation ``q`` (one fixed step)."""
        self.time += dt
        self._prev_q = self._q if self._q is not None else q
        if self._q is None:
            self._q = q
        else:
            self._q = slerp(self._q, q, 1.0 - math.exp(-self.stiffness * dt))
        if not dragging and self.mode != "orbit":
            k = 1.0 - math.exp(-3.0 * dt)
            self.look_yaw -= self.look_yaw * k
            self.look_pitch -= self.look_pitch * k
        self.shake = max(0.0, self.shake - dt * 4.0)

    def frame(self, ship_q: Quat, alpha: float = 1.0, size: tuple[int, int] | None = None) -> FrameView:
        """The view for this frame, relative to the ship (at the origin)."""
        size = size or self._size
        if self.mode == "cockpit":
            q = ship_q
        else:
            a = self._prev_q if self._prev_q is not None else ship_q
            b = self._q if self._q is not None else ship_q
            q = slerp(a, b, max(0.0, min(1.0, alpha)))
        fwd = qrotate(q, (1.0, 0.0, 0.0))
        left = qrotate(q, (0.0, 1.0, 0.0))
        up = qrotate(q, (0.0, 0.0, 1.0))
        if self.mode == "cockpit":
            sf, sl, su = qrotate(ship_q, (1.0, 0.0, 0.0)), qrotate(ship_q, (0.0, 1.0, 0.0)), qrotate(ship_q, (0.0, 0.0, 1.0))
            eye_e = tuple(sf[i] * CANOPY[0] + sl[i] * CANOPY[1] + su[i] * CANOPY[2] for i in range(3))
            look = _turn(sf, su, left, self.look_yaw, self.look_pitch)
            target_e = tuple(eye_e[i] + look[i] * 100.0 for i in range(3))
            up_e = su
        elif self.mode == "orbit":
            d = self.distance * 1.4 * self.zoom
            cy, sy = math.cos(self.orbit_yaw), math.sin(self.orbit_yaw)
            cp, sp = math.cos(self.orbit_pitch), math.sin(self.orbit_pitch)
            eye_e = (cy * cp * d, sy * cp * d, sp * d)
            target_e = (0.0, 0.0, 0.0)
            up_e = (0.0, 0.0, 1.0)
        else:
            look = _turn(fwd, up, left, self.look_yaw, self.look_pitch)
            d = self.distance * self.zoom
            eye_e = tuple(-look[i] * d + up[i] * self.height * self.zoom for i in range(3))
            target_e = tuple(look[i] * 18.0 + up[i] * 2.0 for i in range(3))
            up_e = up
        eye = list(render(eye_e))
        target = list(render(target_e))
        up_r = render(up_e)
        if self.shake > 0 and self.shake_enabled:
            s = self.shake * 0.3
            t = self.time * 37.0
            for i in range(3):
                j = unit_float(int(t), i + 1) - 0.5
                eye[i] += j * s
                target[i] += j * s * 0.5
        fov = math.radians(self.fov_degrees)
        view = mathx.look_at(tuple(eye), tuple(target), up_r)  # type: ignore[arg-type]
        far = depth_far()
        proj = mathx.perspective(fov, size[0] / max(1, size[1]), NEAR, far)
        return FrameView((0.0, 0.0), tuple(eye), view, proj, mathx.mul(proj, view),  # type: ignore[arg-type]
                         (view[0], view[4], view[8]), (view[1], view[5], view[9]), (-view[2], -view[6], -view[10]),
                         size, fov, NEAR, far)


def _turn(fwd, up, left, yaw: float, pitch: float):  # type: ignore[no-untyped-def]
    """``fwd`` turned by a free-look yaw (towards the left) and pitch (upwards)."""
    if not yaw and not pitch:
        return fwd
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    return tuple((fwd[i] * cy + left[i] * sy) * cp + up[i] * sp for i in range(3))
