"""Warp drive effects around the player's ship: the bubble forming, the streaking star tunnel and the exit.

Presentation only: reads ``world.warp`` (``sim.warp``) and the flight scene's eased ``warp_level``.
Everything is additive glows and beams in camera-relative space, so it stays cheap.
"""

from __future__ import annotations

import math
from typing import Any

from starbound_remastered.core.rng import unit_float
from starbound_remastered.gfx import mathx, meshes
from starbound_remastered.gfx.camera import FrameView
from starbound_remastered.ui.theme import linear

STREAKS = {"low": 40, "medium": 80, "high": 130, "ultra": 180}
TUNNEL_RADIUS = (14.0, 70.0)   # streaks start this far from the flight line
TUNNEL_LENGTH = 520.0          # and fill this much of it, centred a little ahead of the ship
BUBBLE = linear((150, 205, 255))
CORE = linear((235, 245, 255))
HOT = linear((120, 160, 255))


def draw(r: Any, scene: Any, view: FrameView, alpha: float, quality: str = "high") -> None:
    world = scene.world
    drive = world.warp
    level = getattr(scene, "warp_level", 0.0)
    if level < 0.01 and not drive.active:
        return
    ship = world.ship
    pos, angle = ship.interpolated(alpha)
    p = view.rel(pos.x, pos.y)
    fx, fz = math.cos(angle), math.sin(angle)
    if drive.active and (drive.end - drive.start).length_squared() > 1e-6:
        d = drive.end - pos
        if d.length_squared() > 1e-6:
            d = d.normalize()
            fx, fz = d.x, d.y
    side = (-fz, 0.0, fx)
    up = (0.0, 1.0, 0.0)
    time = scene.time
    model = mathx.model(*p, yaw=mathx.heading_to_yaw(angle))
    nose = mathx.transform(model, (10.0, 0.0, 0.0))[:3]

    # Bubble forming: a ring of light gathering ahead of the nose, a brightening sheath.
    spool = drive.spool if drive.phase == "spool" else 0.0
    if spool > 0:
        k = spool * spool
        ahead = (nose[0] + fx * (14 + 26 * (1 - spool)), nose[1], nose[2] + fz * (14 + 26 * (1 - spool)))
        r.shockwave(ahead, 5.0 + 7.0 * spool, BUBBLE, 0.25 + 0.9 * k)
        r.glow(nose, 2.0 + 4.0 * k, BUBBLE, 0.8 + 1.8 * k)
        for i in range(12):
            a = i / 18 * 2 * math.pi + time * 3.0
            rad = 22.0 * (1.0 - ((time * 1.6 + i * 0.37) % 1.0))
            q = (p[0] + (side[0] * math.cos(a)) * rad + fx * 4.0, p[1] + math.sin(a) * rad * 0.8,
                 p[2] + (side[2] * math.cos(a)) * rad + fz * 4.0)
            r.glow(q, 0.55, BUBBLE, 1.4 * k)

    if level < 0.02:
        return
    # The tunnel: light streaks parallel to the flight line, rushing past. Speed sets their length.
    speed = drive.speed if drive.in_warp else ship.rel_speed  # not the orbital speed round the star
    stretch = max(4.0, min(160.0, speed * 0.05)) * level
    count = int(STREAKS.get(quality, 120) * min(1.0, level * 1.3))
    span = TUNNEL_LENGTH
    flow = time * max(300.0, speed) * 0.35
    for i in range(count):
        a = unit_float(i, 0x3A1) * 2 * math.pi
        rad = TUNNEL_RADIUS[0] + (TUNNEL_RADIUS[1] - TUNNEL_RADIUS[0]) * unit_float(i, 0x3A2) ** 0.7
        off = (unit_float(i, 0x3A3) * span - flow * (0.6 + 0.8 * unit_float(i, 0x3A4))) % span - span * 0.35
        ca, sa = math.cos(a), math.sin(a)
        cx = p[0] + side[0] * ca * rad + up[0] * sa * rad
        cy = p[1] + sa * rad * 0.75
        cz = p[2] + side[2] * ca * rad
        head = (cx + fx * off, cy, cz + fz * off)
        tail = (head[0] - fx * stretch, head[1], head[2] - fz * stretch)
        warm = unit_float(i, 0x3A5)
        color = CORE if warm < 0.55 else BUBBLE if warm < 0.85 else linear((255, 205, 160))
        fade = 1.0 - min(1.0, abs(off) / (span * 0.6))
        r.beam(tail, head, 0.35 + 0.25 * unit_float(i, 0x3A6), color, (1.2 + 1.8 * level) * fade, taper=True)
    # Bow shock and a sheath along the hull.
    if drive.in_warp or level > 0.3:
        bow = (nose[0] + fx * 3.0, nose[1], nose[2] + fz * 3.0)
        pulse = 0.85 + 0.15 * math.sin(time * 31.0)
        r.glow(bow, 7.0 * level * pulse, CORE, 2.2 * level)
        r.glow(bow, 18.0 * level, HOT, 0.7 * level)
        for k in range(1, 6):
            q = (p[0] - fx * k * 3.5, p[1], p[2] - fz * k * 3.5)
            r.glow(q, 9.0 - k * 0.8, BUBBLE, 0.35 * level)
        for nx, ny, nz in meshes.NOZZLES:
            base = mathx.transform(model, (nx, ny, nz))[:3]
            tail = (base[0] - fx * 40.0 * level, base[1], base[2] - fz * 40.0 * level)
            r.beam(base, tail, 2.4, HOT, 1.6 * level, taper=True)
