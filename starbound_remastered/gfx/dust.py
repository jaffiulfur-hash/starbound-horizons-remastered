"""Regolith thrown up in vacuum: the ship's exhaust sweeping the ground, boots, hops and touchdowns.

With no air there is nothing to hold dust up or slow it down, so every grain flies a clean parabola and
falls back: no clouds, no billowing, no drifting haze. An engine close to the ground blasts a thin sheet of
grains outward at a few degrees above the surface (the Apollo landings' "dust sheet") at tens to a few
hundred metres a second; a boot kicks a little spray out ahead that arcs down within a second.

Particles live in the body-fixed frame of the body they were raised from (``numpy`` arrays, float64,
relative to an anchor near where they started, so the numbers stay small), and are drawn as short streaks
along their motion with ``Renderer.beams``.
"""

from __future__ import annotations

import math

import numpy as np

MAX_PARTICLES = 6000
#: The "Volumetric effects" setting (``DisplayConfig.effects``): the share of grains raised, and the cap.
BUDGET = {"low": (0.35, 2000), "medium": (0.65, 4000), "high": (1.0, MAX_PARTICLES), "ultra": (1.5, 9000)}
PLUME_RANGE = 45.0  # m: the exhaust reaches the ground from this high
PLUME_RATE = 2600.0  # grains a second at full thrust on the ground
STREAK = 0.03  # s of motion each streak shows


class Dust:
    def __init__(self, seed: int = 7) -> None:
        self.rng = np.random.default_rng(seed)
        self.body = ""
        self.anchor = np.zeros(3)  # body-fixed, m
        self.up = np.array([0.0, 0.0, 1.0])
        self.p = np.zeros((0, 3))  # from the anchor
        self.v = np.zeros((0, 3))
        self.age = np.zeros(0)
        self.life = np.zeros(0)
        self.size = np.zeros(0)
        self._carry = 0.0
        self.share, self.cap = BUDGET["high"]

    def set_level(self, level: str) -> None:
        """Follow the effects setting; grains already in the air beyond a lower cap are dropped, oldest first."""
        self.share, self.cap = BUDGET.get(level, BUDGET["high"])
        if len(self.age) > self.cap:
            self._keep(self.cap)

    def _keep(self, n: int) -> None:
        self.p, self.v, self.age = self.p[-n:], self.v[-n:], self.age[-n:]
        self.life, self.size = self.life[-n:], self.size[-n:]

    def __len__(self) -> int:
        return len(self.age)

    def clear(self) -> None:
        self.p, self.v = np.zeros((0, 3)), np.zeros((0, 3))
        self.age, self.life, self.size = np.zeros(0), np.zeros(0), np.zeros(0)

    def _rebase(self, body: str, point: np.ndarray) -> None:
        """Move the anchor (keeping the particles where they are) when it is far from new emission."""
        if body != self.body:
            self.clear()
            self.body = body
            self.anchor = point.copy()
        elif np.linalg.norm(point - self.anchor) > 500.0:
            shift = self.anchor - point
            self.p = self.p + shift
            self.anchor = point.copy()
        self.up = self.anchor / np.linalg.norm(self.anchor)

    def _add(self, p: np.ndarray, v: np.ndarray, life: np.ndarray, size: np.ndarray) -> None:
        self.p = np.concatenate([self.p, p])
        self.v = np.concatenate([self.v, v])
        self.age = np.concatenate([self.age, np.zeros(len(p))])
        self.life = np.concatenate([self.life, life])
        self.size = np.concatenate([self.size, size])
        if len(self.age) > self.cap:
            self._keep(self.cap)

    def _spray(self, body: str, at: np.ndarray, count: int, speed: tuple[float, float], elev_deg: tuple[float, float],
               spread_from: np.ndarray | None, size: float, gravity: float, around: float = 0.0) -> None:
        """``count`` grains from ``at`` (body-fixed, on the ground) outward, at speeds and elevations drawn
        from the ranges; ``spread_from`` biases the azimuth to one direction (a boot's), else all round."""
        count = int(count * self.share + self.rng.random())  # the effects setting's share, rounded fairly
        if count <= 0:
            return
        self._rebase(body, at)
        up = at / np.linalg.norm(at)
        helper = np.array([0.0, 0.0, 1.0]) if abs(up[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        east = np.cross(helper, up)
        east /= np.linalg.norm(east)
        north = np.cross(up, east)
        rng = self.rng
        if spread_from is None:
            az = rng.uniform(0.0, 2.0 * math.pi, count)
        else:
            base = math.atan2(float(spread_from @ north), float(spread_from @ east))
            az = base + rng.normal(0.0, 0.6, count)
        el = np.radians(rng.uniform(elev_deg[0], elev_deg[1], count))
        sp = rng.uniform(speed[0], speed[1], count) * rng.uniform(0.5, 1.0, count) ** 0.5
        horiz = np.cos(el) * sp
        v = (np.cos(az)[:, None] * east + np.sin(az)[:, None] * north) * horiz[:, None] + up * (np.sin(el) * sp)[:, None]
        start = at - self.anchor + (np.cos(az)[:, None] * east + np.sin(az)[:, None] * north) * \
            (around * np.sqrt(rng.uniform(0.0, 1.0, count)))[:, None]
        # Time of flight back to the launch height: 2 v sin(el) / g (and a little more for rough ground).
        life = 2.0 * sp * np.sin(el) / max(gravity, 1e-3) + 0.05
        self._add(start + up * 0.02, v, np.minimum(life, 12.0), np.full(count, size) * rng.uniform(0.6, 1.4, count))

    # Sources -----------------------------------------------------------------------------------------------
    def plume(self, body: str, ground: np.ndarray, height: float, thrust: float, dt: float, gravity: float) -> None:
        """The exhaust hitting the ground at ``ground`` (body-fixed) from ``height`` m, ``thrust`` 0..1."""
        if thrust <= 0.02 or height > PLUME_RANGE:
            return
        k = thrust * (1.0 - height / PLUME_RANGE) ** 1.5
        self._carry += PLUME_RATE * k * dt
        count = int(self._carry)
        self._carry -= count
        fast = 40.0 + 160.0 * k
        self._spray(body, ground, count, (fast * 0.3, fast), (0.5, 5.0), None, 0.05, gravity, around=2.0 + height * 0.4)

    def step_kick(self, body: str, foot: np.ndarray, heading: np.ndarray, speed: float, gravity: float) -> None:
        self._spray(body, foot, int(10 + 12 * min(1.0, speed / 2.0)), (0.4, 1.0 + speed * 0.6), (15.0, 55.0), heading,
                    0.012, gravity, around=0.08)

    def landing(self, body: str, at: np.ndarray, impact: float, gravity: float, ship: bool = False) -> None:
        if ship:
            self._spray(body, at, int(80 + 60 * min(4.0, impact)), (1.0, 3.0 + impact * 2.0), (10.0, 45.0), None,
                        0.04, gravity, around=4.0)
        else:
            self._spray(body, at, int(30 + 30 * min(2.0, impact)), (0.3, 0.8 + impact), (20.0, 60.0), None, 0.012,
                        gravity, around=0.2)

    # Motion ------------------------------------------------------------------------------------------------
    def step(self, dt: float, gravity: float) -> None:
        if not len(self.age):
            return
        self.v = self.v - self.up * (gravity * dt)
        self.p = self.p + self.v * dt
        self.age = self.age + dt
        keep = self.age < self.life
        if not keep.all():
            self.p, self.v, self.age, self.life, self.size = (self.p[keep], self.v[keep], self.age[keep],
                                                              self.life[keep], self.size[keep])

    def streaks(self, frame_body: np.ndarray, rot: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(a, b, width, intensity) for ``Renderer.beams``: render positions from the frame origin, whose
        body-fixed position is ``frame_body``; ``rot`` turns body vectors to render."""
        if not len(self.age):
            z = np.zeros((0, 3))
            return z, z, np.zeros(0), np.zeros(0)
        base = self.anchor - frame_body
        a = (self.p + base) @ rot.T
        b = (self.p - self.v * STREAK + base) @ rot.T
        fade = np.clip((self.life - self.age) / 0.2, 0.0, 1.0) * np.clip(self.age / 0.05, 0.2, 1.0)
        return a, b, self.size, fade


__all__ = ["BUDGET", "Dust", "MAX_PARTICLES"]
