"""The pilot on foot in Sol (``sim.sol.eva``): the articulated suit of ``gfx.humanoid``, posed on the
ground of the body they walk on, and the cameras that follow them.

The motion system works in the surface explorer's units (0.3 m each; the figure is six units tall) on a
plane with +Y up. Here that plane is the local tangent frame where the astronaut stands (X east, Y up,
Z south, right-handed), so the animator's terrain query reads the real ground under each boot.
"""

from __future__ import annotations

import math

import numpy as np

from starbound_remastered.gfx import humanoid, mathx
from starbound_remastered.gfx.camera import FrameView, depth_far
from starbound_remastered.sim.sol.eva import EYE, ROVER_DECK, Eva

UNIT = 0.3  # m per explorer unit
SCALE = 1.5  # explorer units per pose unit (6 units, 1.8 m, tall)


def tangent_frame(up: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """East, up and south at a body-fixed up direction (east is arbitrary at the poles)."""
    helper = np.array([0.0, 0.0, 1.0]) if abs(up[2]) < 0.999 else np.array([1.0, 0.0, 0.0])
    east = np.cross(helper, up)
    east /= np.linalg.norm(east)
    south = np.cross(east, up)
    return east, up, south


class AstronautView:
    def __init__(self) -> None:
        self.animator = humanoid.HumanAnimator(SCALE)
        self.footfalls: list[int] = []

    def step(self, eva: Eva, dt: float) -> list[int]:
        """Advance the motion system one fixed step from what the walker did. Returns the heels that
        struck the ground."""
        p = np.asarray(eva.pos, dtype=np.float64)
        up = p / np.linalg.norm(p)
        east, up, south = tangent_frame(up)
        v = np.asarray(eva.vel, dtype=np.float64) * (0.0 if eva.driving else 1.0)  # stood on the rover's deck
        h = np.asarray(eva.heading, dtype=np.float64)
        vel = (float(v @ east) / UNIT, float(v @ south) / UNIT)
        if not eva.grounded:
            vel = (vel[0], vel[1])
        facing = (float(h @ east), float(h @ south))
        vh = float(v @ up) / UNIT
        ground = eva.surface()
        n = np.asarray(ground.normal(eva.pos), dtype=np.float64)
        grade = 0.0 if eva.driving else -float(n @ h) / max(float(n @ up), 0.2)
        self.footfalls = self.animator.update(dt, vel, facing, eva.grounded, vh, 0.0, eva.gravity / 9.80665, grade)
        return self.footfalls

    def landed(self, impact: float) -> None:
        self.animator.landed(min(1.0, impact / 2.5))

    def pose(self, eva: Eva, alpha: float, frame_body: np.ndarray, rot: np.ndarray) -> tuple[list, tuple, tuple]:
        """The parts' model matrices in render space (from the frame origin, at ``frame_body`` in the body's
        frame), the helmet's centre and the lamp's position."""
        pos, _ = eva.interpolated(alpha)
        p = np.asarray(pos, dtype=np.float64)
        r0 = float(np.linalg.norm(p))
        up = p / r0
        if eva.driving:
            p = p + up * ROVER_DECK
        east, up, south = tangent_frame(up)
        ground = eva.surface()

        def height_at(wx: float, wy: float) -> float:
            if eva.driving:
                return 0.0
            q = p + east * (wx * UNIT) + south * (wy * UNIT)
            return (ground.radius((float(q[0]), float(q[1]), float(q[2]))) - r0) / UNIT

        result = self.animator.pose(alpha, (0.0, 0.0, 0.0), (0.0, 0.0), 0.0, height_at)
        origin = rot @ (p - frame_body)
        basis = np.stack([rot @ east, rot @ up, rot @ south], axis=1) * UNIT  # columns
        root = (basis[0, 0], basis[1, 0], basis[2, 0], 0.0,
                basis[0, 1], basis[1, 1], basis[2, 1], 0.0,
                basis[0, 2], basis[1, 2], basis[2, 2], 0.0,
                float(origin[0]), float(origin[1]), float(origin[2]), 1.0)
        parts = [(name, mathx.mul(root, m)) for name, m in result.parts]
        head = mathx.transform(root, result.head)[:3]
        lamp = mathx.transform(root, result.lamp)[:3]
        return parts, head, lamp


class EvaCamera:
    """Behind the astronaut (third person), or through the visor. Right-drag turns the view; the wheel
    sets the distance."""

    def __init__(self) -> None:
        self.helmet = False
        self.yaw = 0.0
        self.pitch = -0.25
        self.distance = 4.5
        self.fov_degrees = 70.0
        self._smooth_heading: np.ndarray | None = None

    def drag(self, dx: float, dy: float) -> None:
        self.yaw -= dx * 0.005
        self.pitch = max(-1.3, min(1.2, self.pitch - dy * 0.004))

    def zoom_by(self, k: float) -> None:
        self.distance = max(1.8, min(40.0, self.distance * k))

    def frame(self, eva: Eva, alpha: float, frame_body: np.ndarray, rot: np.ndarray, size: tuple[int, int],
              dt: float = 1 / 60) -> FrameView:
        from starbound_remastered.gfx.camera import NEAR

        pos, heading = eva.interpolated(alpha)
        p = np.asarray(pos, dtype=np.float64)
        up = p / np.linalg.norm(p)
        h = np.asarray(heading, dtype=np.float64)
        if self._smooth_heading is None or self.helmet:
            self._smooth_heading = h
        else:
            k = 1.0 - math.exp(-5.0 * dt)
            s = self._smooth_heading + (h - self._smooth_heading) * k
            s -= up * float(s @ up)
            self._smooth_heading = s / max(np.linalg.norm(s), 1e-9)
        f = self._smooth_heading
        left = np.cross(up, f)
        lift, back = (ROVER_DECK, 1.7) if eva.driving else (0.0, 1.0)
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        look = f * cy + left * sy
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        if self.helmet:
            eye_b = p + up * (EYE + lift) + f * 0.12
            direction = look * cp + up * sp
            target_b = eye_b + direction
        else:
            target_b = p + up * (1.3 + lift)
            direction = look * cp + up * sp
            eye_b = target_b - direction * self.distance * back
            ground = eva.surface()
            r_ground = ground.radius((float(eye_b[0]), float(eye_b[1]), float(eye_b[2])), "eva_camera")
            r_eye = float(np.linalg.norm(eye_b))
            if r_eye < r_ground + 0.4:
                eye_b = eye_b / r_eye * (r_ground + 0.4)
        eye = rot @ (eye_b - frame_body)
        target = rot @ (target_b - frame_body)
        up_r = rot @ up
        eye_t = (float(eye[0]), float(eye[1]), float(eye[2]))
        target_t = (float(target[0]), float(target[1]), float(target[2]))
        up_t = (float(up_r[0]), float(up_r[1]), float(up_r[2]))
        view = mathx.look_at(eye_t, target_t, up_t)
        w, hgt = size
        fov = math.radians(self.fov_degrees)
        far = depth_far()
        proj = mathx.perspective(fov, w / max(1, hgt), NEAR * 0.1 if self.helmet else NEAR, far)
        fwd = mathx.normalize((target_t[0] - eye_t[0], target_t[1] - eye_t[1], target_t[2] - eye_t[2]))
        right = mathx.normalize(mathx.cross(fwd, up_t))
        upv = mathx.cross(right, fwd)
        return FrameView((0.0, 0.0), eye_t, view, proj, mathx.mul(proj, view), right, upv, fwd, size, fov,
                         NEAR * 0.1 if self.helmet else NEAR, far)


__all__ = ["AstronautView", "EvaCamera", "tangent_frame", "UNIT"]
