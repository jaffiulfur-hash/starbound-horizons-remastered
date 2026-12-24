"""Other players' ships in multiplayer (shared galaxy).

Each one is the player's own remastered hull, lightly tinted: green for fleet mates, amber for everyone
else. Engines, the mining beam, warp and spool effects come from the flags in the ship's state. Name tags
with the distance are drawn on the UI layer. Pilots who are landed or docked are not drawn.
"""

from __future__ import annotations

import math
from typing import Any

from starbound_remastered.gfx import mathx, meshes
from starbound_remastered.ui.theme import UI, linear

FLEET_TINT = (0.9, 1.0, 0.92)
OTHER_TINT = (1.0, 0.95, 0.86)
TAG_RANGE = 6000.0  # px: name tags further than this are hidden


def _visible(pilot) -> bool:  # type: ignore[no-untyped-def]
    return pilot.shown and not (pilot.has("landed") or pilot.has("docked") or pilot.has("lost"))


def draw(r: Any, scene: Any, view: Any, alpha: float) -> None:
    net = getattr(scene.app, "net", None)
    if net is None or not getattr(scene, "multiplayer", False):
        return
    time = scene.time
    for pilot in net.pilots.values():
        if not _visible(pilot):
            continue
        p = view.rel(pilot.x, pilot.y)
        angle = pilot.angle
        model = mathx.model(*p, yaw=mathx.heading_to_yaw(angle), roll=pilot.bank)
        glow = linear((120, 240, 150)) if pilot.fleet else linear((255, 190, 110))
        thrust = 1.0 if pilot.has("thrust") or pilot.has("warp") else 0.0
        r.model(r.model_mesh("ship", meshes.player_ship), model, tint=FLEET_TINT if pilot.fleet else OTHER_TINT,
                emissive=glow, emissive_gain=0.35 + 1.8 * thrust, wear=0.18)
        core = linear((170, 230, 255))
        flick = 0.85 + 0.15 * math.sin(time * 53.0 + pilot.id)
        nozzles = [(n, 1.0) for n in meshes.NOZZLES] + [(meshes.CORE_NOZZLE, 0.7)]
        for (nx, ny, nz), size in nozzles:
            base = mathx.transform(model, (nx, ny, nz))[:3]
            r.glow(base, 1.6 * size, core, 0.5 + 2.0 * thrust)
            if thrust:
                length = 15.0 * flick * size
                tip = mathx.transform(model, (nx - length, ny, nz))[:3]
                r.beam(base, tip, 2.6 * size, linear((70, 120, 255)), 1.2, taper=True)
        # Navigation lights blink with their own phase, so a formation doesn't flash in lockstep.
        if (time + pilot.id * 0.37) % 1.2 < 0.85:
            for name, (q, colour) in meshes.NAV_LIGHTS.items():
                if not name.startswith("fin"):
                    r.glow(mathx.transform(model, q)[:3], 0.9, linear(colour), 3.0)
        beam = pilot.beam
        if pilot.has("mining") and beam is not None:
            start = mathx.transform(model, meshes.MINING_EMITTER)[:3]
            end = view.rel(beam[0], beam[1])
            pulse = 0.8 + 0.2 * math.sin(time * 31.0 + pilot.id)
            r.beam(start, end, 2.2, linear("teal"), 1.6 * pulse)
            r.beam(start, end, 0.7, linear("white"), 3.0 * pulse)
            r.glow(end, 3.0, linear("orange"), 2.5 * pulse)
        if pilot.has("spool"):
            r.shockwave(p, 12.0 + 4.0 * math.sin(time * 6.0), linear("sky"), 1.2)
        if pilot.has("warp"):
            speed = math.hypot(pilot.vx, pilot.vy)
            if speed > 1.0:
                ux, uz = pilot.vx / speed, pilot.vy / speed
                tail = (p[0] - ux * min(400.0, speed * 0.15), p[1], p[2] - uz * min(400.0, speed * 0.15))
                r.beam(p, tail, 9.0, linear("sky"), 1.4, taper=True)
                r.beam(p, tail, 2.5, linear("white"), 3.0, taper=True)
                r.glow(p, 14.0, linear("ice"), 1.5)


def labels(c: Any, scene: Any, view: Any, net: Any) -> None:
    """Name tags over the other pilots' ships (and an edge arrow for fleet mates off screen)."""
    ship = scene.world.ship.pos
    for pilot in net.pilots.values():
        if not pilot.shown:
            continue
        d = math.hypot(pilot.x - ship.x, pilot.y - ship.y)
        colour = UI["good"] if pilot.fleet else UI["accent"]
        s = view.project_world(pilot.x, pilot.y)
        on_screen = s is not None and 0 <= s[0] <= c.width and 0 <= s[1] <= c.height
        if on_screen and d <= TAG_RANGE:
            # Just above the hull at any zoom: the ship's size on screen, plus a small gap.
            lift = 11.0 * view.pixels_per_unit(view.rel(pilot.x, pilot.y)) * c.height / view.size[1]
            s = (s[0] * c.width / view.size[0], s[1] * c.height / view.size[1] - lift - c.px(10), s[2])
            status = ("landed" if pilot.has("landed") else "docked" if pilot.has("docked")
                      else "warp" if pilot.has("warp") else "mining" if pilot.has("mining") else "")
            c.text(pilot.name, (s[0], s[1] - c.px(34)), 15, colour, "medium", align="center", shadow=True)
            detail = f"{d:,.0f} m" + (f" · {status}" if status else "")
            c.text(detail, (s[0], s[1] - c.px(16)), 12, UI["text_dim"], "condensed", align="center", shadow=True)
        elif pilot.fleet:
            # Fleet mates off screen: a chevron on the edge pointing their way.
            dx, dy, _ = view.screen_direction(pilot.x, pilot.y)
            cx, cy = c.width / 2, c.height / 2
            k = min((c.width / 2 - c.px(60)) / max(abs(dx), 1e-6), (c.height / 2 - c.px(60)) / max(abs(dy), 1e-6))
            ex, ey = cx + dx * k, cy + dy * k
            c.chevron((ex, ey), (dx, dy), c.px(10), colour)
            c.text(f"{pilot.name} · {d:,.0f} m", (ex - dx * c.px(34), ey - dy * c.px(34)), 12, colour, "condensed",
                   align="center", valign="middle")
