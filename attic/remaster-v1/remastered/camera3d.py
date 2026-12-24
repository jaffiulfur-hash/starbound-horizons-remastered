"""The remaster's camera: the original 2D camera's tracking, drawn through a 3D perspective.

:class:`Camera3D` subclasses the original :class:`~starbound_horizons.render.camera.Camera`, so it
keeps the same follow behaviour (stiffness, velocity lookahead, impact shake) and the same API.
The flight scene's HUD code (labels, target brackets, off-screen pointers) calls
``world_to_screen`` and ``is_visible``; here those project through the 3D camera into the
640x360 HUD, so the original HUD drawing lines up with the 3D scene.

The camera is purely visual: nothing in ``starbound_horizons.sim`` reads it, so moving or turning
it can never change the gameplay (``tests_remastered/test_simulation.py`` checks this).

Modes
* ``overhead`` (default): north stays up, as in the original, with the view tilted back
  ``OVERHEAD_PITCH`` from vertical so the scene has depth. Framing matches the original: about
  640x360 world units across the HUD area at the ship.
* ``chase``: the camera swings behind the ship (the nose points up the screen) with a smoothed
  yaw, and tilts further back. ``recenter`` snaps it behind the ship.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from starbound_horizons.render.camera import Camera

from remastered import mathx

CAMERA_MODES = ("overhead", "chase")
OVERHEAD_PITCH = math.radians(24.0)  # from straight down
CHASE_PITCH = math.radians(48.0)
DEFAULT_FOV = math.radians(50.0)  # vertical field of view
#: Chase yaw convergence per second (higher = tighter). Lag, not a rule: it never touches the sim.
CHASE_STIFFNESS = 3.2
NEAR = 4.0
FAR = 30000.0
HUD_SIZE = (640, 360)


@dataclass
class FrameView:
    """Everything a frame needs: the camera-relative origin and the matrices."""

    origin: tuple[float, float]  # world (x, y) of the focus point; rendering is relative to it
    eye: mathx.Vec3  # camera position relative to ``origin``
    view: mathx.Mat4
    proj: mathx.Mat4
    view_proj: mathx.Mat4
    yaw: float
    right: mathx.Vec3  # camera right/up in world space (for billboards)
    up: mathx.Vec3


@dataclass
class Camera3D(Camera):
    mode: str = "overhead"
    fov: float = DEFAULT_FOV
    yaw: float = 0.0
    prev_yaw: float = 0.0
    #: The window in pixels and where the 640x360 HUD sits in it (x, y, w, h).
    window_size: tuple[int, int] = HUD_SIZE
    hud_rect: tuple[int, int, int, int] = (0, 0, HUD_SIZE[0], HUD_SIZE[1])
    #: Fixed tilt from vertical (radians) instead of the mode's; tests use 0 to compare with the 2D camera.
    pitch_override: float | None = None
    _frame: FrameView | None = field(default=None, repr=False)
    _frame_key: tuple | None = field(default=None, repr=False)

    # Following -------------------------------------------------------------------------------------
    def target_yaw(self, heading: float) -> float:
        """Yaw that puts a ship heading (original radians) at the top of the screen."""
        return heading + math.pi / 2 if self.mode == "chase" else 0.0

    def follow_heading(self, heading: float, dt: float) -> None:
        """Advance the yaw one simulation step (fixed dt, so the lag is the same at any frame rate)."""
        self.prev_yaw = self.yaw
        goal = self.target_yaw(heading)
        delta = (goal - self.yaw + math.pi) % (2 * math.pi) - math.pi
        self.yaw += delta * (1.0 - math.exp(-CHASE_STIFFNESS * dt))
        self._normalise()

    def recenter(self, heading: float) -> None:
        self.yaw = self.prev_yaw = self.target_yaw(heading)
        self._normalise()

    def set_mode(self, mode: str, heading: float) -> None:
        if mode not in CAMERA_MODES:
            raise ValueError(f"unknown camera mode {mode!r}")
        self.mode = mode
        self.recenter(heading)

    def _normalise(self) -> None:
        wrapped = self.yaw % (2 * math.pi)
        self.prev_yaw += wrapped - self.yaw
        self.yaw = wrapped

    def interpolated_yaw(self, alpha: float) -> float:
        delta = (self.yaw - self.prev_yaw + math.pi) % (2 * math.pi) - math.pi
        return self.yaw - delta * (1.0 - alpha)

    # Viewport ----------------------------------------------------------------------------------------
    def set_viewport(self, window_size: tuple[int, int], hud_rect: tuple[int, int, int, int]) -> None:
        if window_size != self.window_size or hud_rect != self.hud_rect:
            self.window_size = (max(1, window_size[0]), max(1, window_size[1]))
            self.hud_rect = (hud_rect[0], hud_rect[1], max(1, hud_rect[2]), max(1, hud_rect[3]))
            self._frame_key = None

    @property
    def pitch(self) -> float:
        if self.pitch_override is not None:
            return self.pitch_override
        return CHASE_PITCH if self.mode == "chase" else OVERHEAD_PITCH

    @property
    def distance(self) -> float:
        """Eye distance from the focus so the HUD area spans ``height`` world units at the focus."""
        win_h = self.window_size[1]
        hud_h = self.hud_rect[3]
        visible = self.height * win_h / hud_h
        return (visible / 2.0) / math.tan(self.fov / 2.0)

    def frame(self, alpha: float = 1.0) -> FrameView:
        """The matrices for this frame (cached per alpha/position, so HUD projection is cheap)."""
        cx, cy = self.view_center(alpha)
        yaw = self.interpolated_yaw(alpha)
        key = (cx, cy, yaw, self.mode, self.fov, self.window_size, self.hud_rect, self.pitch_override)
        if self._frame is not None and key == self._frame_key:
            return self._frame
        d = self.distance
        p = self.pitch
        up_dir = (math.sin(yaw), 0.0, -math.cos(yaw))  # screen-up direction on the plane
        eye = (-up_dir[0] * d * math.sin(p), d * math.cos(p), -up_dir[2] * d * math.sin(p))
        view = mathx.look_at(eye, (0.0, 0.0, 0.0), up_dir if p < 1e-6 else (0.0, 1.0, 0.0))
        aspect = self.window_size[0] / self.window_size[1]
        proj = mathx.perspective(self.fov, aspect, NEAR, FAR)
        right = (view[0], view[4], view[8])
        cam_up = (view[1], view[5], view[9])
        self._frame = FrameView((cx, cy), eye, view, proj, mathx.mul(proj, view), yaw, right, cam_up)
        self._frame_key = key
        return self._frame

    # Projection into the HUD (the original Camera API) ------------------------------------------------
    def project(self, wx: float, wy: float, alpha: float = 1.0, height: float = 0.0) -> tuple[float, float, float]:
        """HUD coordinates (640x360 space) and view depth of a world point; depth <= 0 is behind."""
        f = self.frame(alpha)
        x, y, z, w = mathx.transform(f.view_proj, (wx - f.origin[0], height, wy - f.origin[1]))
        if w <= 1e-6:
            # Behind the eye: put it far off-screen in the right direction, so callers treat it as hidden.
            sx, sy = self.screen_direction(wx - f.origin[0], wy - f.origin[1], alpha)
            hw, hh = HUD_SIZE[0] / 2, HUD_SIZE[1] / 2
            return hw + sx * 1e5, hh + sy * 1e5, w
        win_w, win_h = self.window_size
        px = (x / w * 0.5 + 0.5) * win_w
        py = (0.5 - y / w * 0.5) * win_h
        hx, hy, hw_, hh_ = self.hud_rect
        return (px - hx) * HUD_SIZE[0] / hw_, (py - hy) * HUD_SIZE[1] / hh_, w

    def hud_pixels_per_unit(self, depth: float) -> float:
        """How many HUD pixels one world unit covers at a view depth."""
        focal_window = (self.window_size[1] / 2.0) / math.tan(self.fov / 2.0)
        return focal_window / max(depth, 1e-6) * HUD_SIZE[1] / self.hud_rect[3]

    def world_to_screen(self, wx: float, wy: float, alpha: float = 1.0) -> tuple[int, int]:
        sx, sy, _ = self.project(wx, wy, alpha)
        return round(sx), round(sy)

    def is_visible(self, wx: float, wy: float, radius: float, alpha: float = 1.0) -> bool:
        sx, sy, depth = self.project(wx, wy, alpha)
        if depth <= 0:
            return False
        r = radius * self.hud_pixels_per_unit(depth)
        return -r <= sx <= HUD_SIZE[0] + r and -r <= sy <= HUD_SIZE[1] + r

    def screen_direction(self, dx: float, dy: float, alpha: float = 1.0) -> tuple[float, float]:
        """A world offset on the plane as a unit direction on the screen (x right, y down)."""
        yaw = self.interpolated_yaw(alpha)
        right = (math.cos(yaw), math.sin(yaw))
        down = (-math.sin(yaw), math.cos(yaw))
        sx, sy = dx * right[0] + dy * right[1], dx * down[0] + dy * down[1]
        length = math.hypot(sx, sy)
        return (sx / length, sy / length) if length > 0 else (0.0, 0.0)

    def screen_to_world(self, sx: float, sy: float, alpha: float = 1.0) -> tuple[float, float]:
        """Cast a HUD pixel onto the y = 0 plane."""
        f = self.frame(alpha)
        hx, hy, hw, hh = self.hud_rect
        win_w, win_h = self.window_size
        px, py = hx + sx * hw / HUD_SIZE[0], hy + sy * hh / HUD_SIZE[1]
        nx, ny = px / win_w * 2 - 1, 1 - py / win_h * 2
        t = math.tan(self.fov / 2)
        aspect = win_w / win_h
        # Ray direction in view space, then to world with the inverse rotation (transpose).
        vx, vy, vz = nx * t * aspect, ny * t, -1.0
        v = f.view
        dx = v[0] * vx + v[1] * vy + v[2] * vz
        dy = v[4] * vx + v[5] * vy + v[6] * vz
        dz = v[8] * vx + v[9] * vy + v[10] * vz
        if abs(dy) < 1e-9:
            return f.origin
        k = -f.eye[1] / dy
        return f.origin[0] + f.eye[0] + dx * k, f.origin[1] + f.eye[2] + dz * k
