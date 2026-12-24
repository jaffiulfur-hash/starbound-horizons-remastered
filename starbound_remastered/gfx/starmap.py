"""The 3D star map behind the navigation screen (SH-017): the galaxy as a glowing cloud, the map camera.

Map space: one unit is one sector. The rules' plane (x, y) maps to (X, Z) with +Y up, as in flight,
so a sector position ``(sx, sy)`` sits at ``(sx, 0, sy)``.

:class:`GalaxyCloud` samples the galaxy's star density on a coarse grid, tinted by civilisation
territory, and draws it as soft additive glows with a little vertical scatter, so the disc has depth
when the map is tilted. Sampling costs about 12 µs a sector and civilisation ownership more, so the
cloud is built a few rows at a time within a time budget (like the original chart image) and cached.

:class:`MapCamera` is the orbit camera the player turns and zooms; it eases towards its targets.
"""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Any

from starbound_remastered.core.rng import unit_float
from starbound_remastered.gfx import mathx
from starbound_remastered.gfx.camera import FrameView, orbit_view
from starbound_remastered.ui.theme import PALETTE, lerp_color, linear

STEP = 2  # sectors between cloud samples
FAINT = (40, 46, 96)
BRIGHT = (226, 214, 255)
TINT = 0.45  # how strongly territory colours show
CACHE_SIZE = 2
_CACHE: OrderedDict[tuple[int, int], "GalaxyCloud"] = OrderedDict()


@dataclass
class CloudPuff:
    x: float
    h: float
    z: float
    size: float
    color: tuple[float, float, float]
    density: float


class GalaxyCloud:
    """The galaxy's density field as a list of glow puffs, built incrementally."""

    def __init__(self, galaxy: Any, civs: Any, step: int = STEP) -> None:
        self.galaxy = galaxy
        self.civs = civs
        self.step_size = step
        self.reach = math.ceil(galaxy.radius * 1.25)  # sectors from the centre to the edge of the chart
        self.rows = 2 * (self.reach // step) + 1
        self.next_row = 0
        self.puffs: list[CloudPuff] = []

    @property
    def size(self) -> int:
        """The chart's width in sectors."""
        return 2 * self.reach + 1

    @property
    def done(self) -> bool:
        return self.next_row >= self.rows

    @property
    def progress(self) -> float:
        return min(1.0, self.next_row / max(1, self.rows))

    def step(self, budget_ms: float) -> int:
        """Sample rows until the budget is spent; returns the rows built."""
        if self.done:
            return 0
        deadline = time.perf_counter() + budget_ms / 1000.0
        built = 0
        galaxy, civs, s = self.galaxy, self.civs, self.step_size
        half = self.reach // s
        seed = galaxy.seed & 0xFFFFFFF
        while not self.done:
            sy = (self.next_row - half) * s
            for col in range(-half, half + 1):
                sx = col * s
                density = galaxy.density(sx, sy)
                if density <= 0.02:
                    continue
                t = density ** 0.7
                color = lerp_color(FAINT, BRIGHT, t)
                owner = civs.owner_of_sector(sx, sy)
                if owner is not None:
                    color = lerp_color(color, PALETTE[owner.color], TINT)
                jx = (unit_float(seed, sx, sy, 1) - 0.5) * s
                jz = (unit_float(seed, sx, sy, 2) - 0.5) * s
                r = math.hypot(sx, sy) / max(1, galaxy.radius)
                thickness = 1.0 + 5.0 * math.exp(-(r / 0.25) ** 2)  # a bulge at the core
                h = (unit_float(seed, sx, sy, 3) - 0.5) * 2.0 * thickness
                self.puffs.append(CloudPuff(sx + 0.5 + jx, h, sy + 0.5 + jz, s * (1.1 + 0.5 * t),
                                            linear(color), t))
            self.next_row += 1
            built += 1
            if time.perf_counter() >= deadline:
                break
        return built

    def draw(self, r: Any, view: FrameView, focus: tuple[float, float], radius: float, gain: float) -> int:
        """Glow puffs within ``radius`` sectors of ``focus`` (map x, z), drawn on the GPU from a cached
        buffer (the renderer rebuilds it only while the cloud is still growing). Returns the puff count."""
        if gain <= 0.0 or not self.puffs:
            return 0
        r.glow_cloud(("galaxy-cloud", id(self)), self.puffs, focus, radius, gain)
        return len(self.puffs)


def galaxy_cloud(galaxy: Any, civs: Any) -> GalaxyCloud:
    """The (possibly still building) cloud of ``galaxy``, from the cache if possible."""
    key = (galaxy.universe_seed, galaxy.index)
    cloud = _CACHE.get(key)
    if cloud is None:
        cloud = GalaxyCloud(galaxy, civs)
        _CACHE[key] = cloud
        while len(_CACHE) > CACHE_SIZE:
            _CACHE.popitem(last=False)
    else:
        _CACHE.move_to_end(key)
    return cloud


@dataclass
class MapCamera:
    """An orbit camera over the map plane. Targets are set by input; :meth:`step` eases towards them."""

    yaw: float = math.pi / 2  # looking towards -Z: screen up is the rules' -y, as on the original map
    pitch: float = math.radians(58)
    distance: float = 40.0
    target: tuple[float, float, float] = (0.0, 0.0, 0.0)
    yaw_goal: float = math.pi / 2
    pitch_goal: float = math.radians(58)
    distance_goal: float = 40.0
    target_goal: tuple[float, float, float] = (0.0, 0.0, 0.0)
    fov_degrees: float = 50.0
    min_pitch: float = math.radians(12)
    max_pitch: float = math.radians(89)

    def snap(self) -> None:
        self.yaw, self.pitch, self.distance, self.target = (self.yaw_goal, self.pitch_goal, self.distance_goal,
                                                            self.target_goal)

    def rotate(self, d_yaw: float, d_pitch: float = 0.0) -> None:
        self.yaw_goal += d_yaw
        self.pitch_goal = max(self.min_pitch, min(self.max_pitch, self.pitch_goal + d_pitch))

    def step(self, dt: float, stiffness: float = 9.0) -> None:
        k = 1.0 - math.exp(-stiffness * dt)
        self.yaw += (self.yaw_goal - self.yaw) * k
        self.pitch += (self.pitch_goal - self.pitch) * k
        # Zoom in log space so big jumps feel even.
        ld = math.log(max(self.distance, 1e-3))
        self.distance = math.exp(ld + (math.log(max(self.distance_goal, 1e-3)) - ld) * k)
        self.target = tuple(a + (b - a) * k for a, b in zip(self.target, self.target_goal))  # type: ignore[assignment]

    def planar_axes(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """(screen-right, screen-up) as unit directions on the map plane (x, z)."""
        fx, fz = -math.cos(self.yaw), -math.sin(self.yaw)  # from the eye towards the target, flattened
        return (-fz, fx), (fx, fz)

    def view(self, size: tuple[int, int], shift: float = 0.0) -> FrameView:
        """The camera's view; ``shift`` moves the image sideways (in NDC, -1..1) to centre it beside a panel."""
        d = self.distance
        view = orbit_view(self.target, self.yaw, self.pitch, d, self.fov_degrees, size,
                          near=max(0.01, d * 0.02), far=d * 30.0 + 600.0)
        if shift:
            proj = mathx.mul(mathx.translate(shift, 0.0, 0.0), view.proj)
            view = replace(view, proj=proj, view_proj=mathx.mul(proj, view.view))
        return view


def ray_to_plane(view: FrameView, x: float, y: float, height: float = 0.0,
                 shift: float = 0.0) -> tuple[float, float] | None:
    """The map-plane point (x, z) under a screen pixel, or ``None`` if the ray misses the plane.

    ``shift`` is the view's sideways image shift (see :meth:`MapCamera.view`)."""
    w, h = view.size
    nx, ny = (x / max(1, w)) * 2.0 - 1.0 - shift, 1.0 - (y / max(1, h)) * 2.0
    t = math.tan(view.fov / 2)
    aspect = w / max(1, h)
    f, r, u = view.forward, view.right, view.up
    d = tuple(f[i] + r[i] * nx * t * aspect + u[i] * ny * t for i in range(3))
    if abs(d[1]) < 1e-6:
        return None
    k = (height - view.eye[1]) / d[1]
    if k <= 0:
        return None
    return view.eye[0] + d[0] * k, view.eye[2] + d[2] * k


def world_size(view: FrameView, p: tuple[float, float, float], pixels: float) -> float:
    """The world size that covers ``pixels`` on screen at ``p``."""
    return pixels / max(1e-6, view.pixels_per_unit(p))


def flat_ring(r: Any, view: FrameView, centre: tuple[float, float, float], radius: float, pixels: float,
              color: tuple[float, float, float], alpha: float) -> None:
    """A ring lying on the map plane, ``pixels`` thick on screen."""
    hw = max(radius * 0.004, world_size(view, centre, pixels) * 0.5)
    r.ring(mathx.translate(*centre), radius, hw, color, alpha)


def segment(r: Any, view: FrameView, a: tuple[float, float, float], b: tuple[float, float, float], pixels: float,
            color: tuple[float, float, float], intensity: float = 1.0) -> None:
    """A glowing line about ``pixels`` wide on screen (measured at its midpoint)."""
    mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2)
    r.beam(a, b, world_size(view, mid, pixels), color, intensity)
