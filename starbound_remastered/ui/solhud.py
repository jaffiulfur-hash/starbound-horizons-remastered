"""The HUD of flight in Sol (``scenes.solflight``).

* bottom left: speed relative to the body whose sphere of influence the ship is in, the drive state,
  altitude, vertical and horizontal speed over the surface below, then the five ship systems
* bottom right: the orbit about that body (apoapsis, periapsis, period, inclination, orbital and escape
  speed) and the target (distance, closing speed, time to arrival, light time)
* top left: where and when (UTC, from the ephemeris clock), the time warp, sunlight and eclipses
* top centre: flight assist, the hold mode, the camera
* centre: notices, the warp drive and the jump drive, the controls
* in the scene: every body's marker and name (arrows at the edge for the target when it is off screen),
  brackets on the target, the prograde and retrograde markers
"""

from __future__ import annotations

import math
from typing import Any

import pygame

from starbound_remastered.core.units import distance as fmt_distance
from starbound_remastered.content.company import AMBER
from starbound_remastered.gfx.camera import FrameView
from starbound_remastered.core.units import AU, LIGHT_YEAR
from starbound_remastered.sim import mining_sites
from starbound_remastered.sim.sol import systems as star_systems
from starbound_remastered.sim.sol.bodies import BY_ID, Body
from starbound_remastered.sim.sol.session import JUMP_CHARGE, PHYSICS_WARP, SPOOL_SECONDS, VOYAGE_CHARGE
from starbound_remastered.ui import units
from starbound_remastered.ui.canvas import Canvas
from starbound_remastered.ui.hud import key_for
from starbound_remastered.ui.theme import PALETTE, UI, Color

BODY_COLOURS = {"sun": PALETTE["pale_yellow"], "mercury": (200, 190, 180), "venus": (240, 225, 190),
                "earth": (130, 190, 255), "moon": (210, 210, 205), "mars": (235, 140, 95),
                "jupiter": (235, 205, 160), "saturn": (240, 215, 150), "uranus": (170, 230, 235),
                "neptune": (120, 160, 255), "pluto": (225, 200, 175)}


def body_colour(b: Body) -> Color:
    """A body's marker colour: its own, a star's by its temperature, a black hole's violet."""
    own = BODY_COLOURS.get(b.id)
    if own is not None:
        return own
    if b.kind == "black hole":
        return PALETTE["violet"]
    if b.stellar and b.temperature > 0:
        from starbound_remastered.sim import stellar

        rgb = stellar.blackbody_rgb(b.temperature)
        top = max(rgb) or 1.0
        return tuple(int(60 + 195 * (ch / top) ** 0.45) for ch in rgb)  # type: ignore[return-value]
    return UI["text"]


def landing_safe() -> float:
    from starbound_remastered.sim.sol.landing import SAFE_TOUCHDOWN

    return SAFE_TOUCHDOWN


def _r(v) -> tuple[float, float, float]:  # type: ignore[no-untyped-def]
    return (v[0], v[2], -v[1])


def units_light(solar_constants: float) -> str:
    """Starlight in solar constants, readable from 10⁵ near a star to 10⁻⁹ between the stars."""
    if solar_constants >= 0.01:
        return f"{solar_constants:,.2f}"
    return f"{solar_constants:.2e}"


def duration(seconds: float) -> str:
    """A time span for the navigator: 42 s, 7 min 30 s, 3 h 12 min, 12.4 d, 2.3 y."""
    s = abs(seconds)
    if s < 60:
        return f"{s:.0f} s"
    if s < 3600:
        return f"{int(s // 60)} min {int(s % 60):02d} s"
    if s < 86400 * 2:
        return f"{int(s // 3600)} h {int(s % 3600 // 60):02d} min"
    if s < 86400 * 365.25 * 2:
        return f"{s / 86400:,.1f} d"
    return f"{s / (86400 * 365.25):,.1f} y"


def length(metres: float) -> str:
    """Altitudes and orbit sizes: metres below 10 km, then km."""
    if abs(metres) < 10_000:
        return f"{metres:,.0f} m"
    return f"{metres / 1000:,.0f} km" if abs(metres) < 1e9 else fmt_distance(metres)


class SolHud:
    def __init__(self, scene: Any) -> None:
        self._scan: Any = None  # the structure scanner's last reading, refreshed each second
        self._scan_at = -1e9
        self.scene = scene
        self.marker_positions: dict[str, tuple[float, float]] = {}
        self._blocks: list[pygame.Rect] = []

    def draw(self, c: Canvas, view: FrameView, alpha: float, top: bool = True) -> None:
        scene = self.scene
        session = scene.world.sol
        if session is None:
            return
        self._blocks = []
        if not top:
            self.marker_positions = {}
            return  # a menu or the map is open over the flight
        if session.eva is not None:
            self._eva_markers(c, view, session, alpha)
            self._eva(c, session)
            self._frontier(c, view, session, alpha)
            self._where(c, session)
            self._centre(c, session)
            return
        self._markers(c, view, session, alpha)
        self._flight(c, session)
        self._orbit(c, session)
        self._where(c, session)
        self._modes(c, session)
        self._landing(c, session)
        self._frontier(c, view, session, alpha)
        self._centre(c, session)

    # Scene markers ----------------------------------------------------------------------------------------------
    def _screen(self, view: FrameView, d: tuple[float, float, float]) -> tuple[float, float, bool]:
        """A direction (render space) on screen: (x, y, in front); behind the camera the point is mirrored to
        give an edge direction."""
        x = d[0] * view.right[0] + d[1] * view.right[1] + d[2] * view.right[2]
        y = d[0] * view.up[0] + d[1] * view.up[1] + d[2] * view.up[2]
        z = d[0] * view.forward[0] + d[1] * view.forward[1] + d[2] * view.forward[2]
        w, h = view.size
        tan = math.tan(view.fov / 2)
        if z > 1e-6:
            return (w / 2 + x / z / tan * h / 2, h / 2 - y / z / tan * h / 2, True)
        n = math.hypot(x, y) or 1.0
        return (w / 2 + x / n * w * 4, h / 2 - y / n * h * 4, False)

    def _markers(self, c: Canvas, view: FrameView, session: Any, alpha: float) -> None:
        t, ship_pos, _, places = session.render_state(alpha)
        eye = view.eye
        self.marker_positions = {}
        w, h = c.width, c.height
        margin = c.px(60)
        target = session.target
        # The nearest asteroid field and its Vanecroft depot (the easier rules, 1.9.0): its label in amber on
        # screen, an arrow at the edge off it, so the belt is easy to find at real scale (3 targets it, V warps).
        site = next(iter(mining_sites.sol_sites(session)), None) if session.eva is None else None
        site_id = site.body_id if site is not None else ""
        for body_id in places:
            b = BY_ID[body_id]
            p = places[b.id][0]
            rel = _r((p[0] - ship_pos[0], p[1] - ship_pos[1], p[2] - ship_pos[2]))
            d = (rel[0] - eye[0], rel[1] - eye[1], rel[2] - eye[2])
            dist = math.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2)
            if dist <= 0:
                continue
            sx, sy, front = self._screen(view, d)
            on = front and 0 <= sx <= w and 0 <= sy <= h
            colour = AMBER if b.id == site_id else body_colour(b)
            altitude = dist - b.radius
            if on:
                self.marker_positions[b.id] = (sx, sy)
                rpx = math.asin(min(1.0, b.radius / dist)) / math.tan(view.fov / 2) * h / 2
                if b.id == target:
                    rad = max(c.px(14), rpx * 1.1)
                    c.brackets(pygame.Rect(round(sx - rad), round(sy - rad), round(rad * 2), round(rad * 2)),
                               UI["accent"], 10, 2)
                if rpx < c.px(40) and altitude > 0:
                    if b.id != target:
                        c.diamond((sx, sy), c.px(7 if b.id == site_id else 5), colour, width=max(1, c.px(1)))
                    name = f"MINE: {b.name.upper()}" if b.id == site_id else b.name.upper()
                    sub = f"VANECROFT DEPOT · {fmt_distance(altitude)}" if b.id == site_id else fmt_distance(altitude)
                    c.text(name, (sx, sy + max(rpx, c.px(8)) + c.px(6)), 13, colour, "medium",
                           align="center", shadow=True)
                    c.text(sub, (sx, sy + max(rpx, c.px(8)) + c.px(22)), 11, UI["text_dim"],
                           "condensed", align="center", shadow=True)
            elif b.id == target:
                self._edge_arrow(c, sx, sy, f"{b.name.upper()} · {fmt_distance(altitude)}", UI["accent"])
        # The nearest asteroid field off screen: an arrow at the edge (on screen, its label is amber, above).
        if site_id and site_id != target and site_id not in self.marker_positions and site_id in places:
            p = places[site_id][0]
            rel = _r((p[0] - ship_pos[0], p[1] - ship_pos[1], p[2] - ship_pos[2]))
            d = (rel[0] - eye[0], rel[1] - eye[1], rel[2] - eye[2])
            sx, sy, _ = self._screen(view, d)
            self._edge_arrow(c, sx, sy, f"MINE: {BY_ID[site_id].name.upper()} + VANECROFT DEPOT · "
                                        f"{fmt_distance(math.sqrt(sum(x * x for x in d)))}", AMBER)
        self._rig_rock_marker(c, view, session, ship_pos, eye)
        # Prograde and retrograde (relative to the reference body).
        ref = session.reference
        vel = session.ship.vel
        rv = places[ref][1]
        v = _r((vel[0] - rv[0], vel[1] - rv[1], vel[2] - rv[2]))
        speed = math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)
        if speed > 0.5 and session.landed is None:
            for sign, colour, retro in ((1.0, PALETTE["lime"], False), (-1.0, PALETTE["gold"], True)):
                sx, sy, front = self._screen(view, (v[0] * sign, v[1] * sign, v[2] * sign))
                if front and 0 <= sx <= w and 0 <= sy <= h:
                    r = c.px(9)
                    c.circle((sx, sy), r, colour, width=max(1, c.px(2)))
                    if retro:
                        c.line((sx - r * 0.7, sy - r * 0.7), (sx + r * 0.7, sy + r * 0.7), colour, 2)
                        c.line((sx - r * 0.7, sy + r * 0.7), (sx + r * 0.7, sy - r * 0.7), colour, 2)
                    else:
                        c.circle((sx, sy), max(1, c.px(2)), colour)
                        for ax, ay in ((0, -1), (-1, 0), (1, 0)):
                            c.line((sx + ax * r, sy + ay * r), (sx + ax * r * 1.7, sy + ay * r * 1.7), colour, 2)

    def _rig_rock_marker(self, c: Canvas, view: FrameView, session: Any, ship_pos, eye) -> None:  # type: ignore[no-untyped-def]
        """A rig in the hold (1.9.1): mark the field's nearest free rock that can take it, until the anchor prompt
        shows."""
        import numpy as np

        from starbound_remastered.content.company import RIG_ITEM, RIG_MIN_ROCK, RIG_REACH

        world = self.scene.world
        fs = session.rock_field
        if fs is None or session.eva is not None or world.ship.cargo.units(RIG_ITEM) <= 0 or not len(fs.index):
            return
        claimed = {r.rock_id for r in world.rigs.rigs}
        gaps = np.linalg.norm(fs.centres - np.asarray(ship_pos), axis=1) - fs.radii
        usable = np.array([fs.radii[k] >= RIG_MIN_ROCK and fs.rocks.ids[int(i)] not in claimed
                           for k, i in enumerate(fs.index)], dtype=bool)
        if not usable.any():
            return
        gaps[~usable] = np.inf
        k = int(np.argmin(gaps))
        if gaps[k] <= RIG_REACH:
            return
        p = fs.centres[k]
        rel = _r((p[0] - ship_pos[0], p[1] - ship_pos[1], p[2] - ship_pos[2]))
        d = (rel[0] - eye[0], rel[1] - eye[1], rel[2] - eye[2])
        sx, sy, front = self._screen(view, d)
        label = f"RIG: ANCHOR HERE · {fmt_distance(float(gaps[k]))}"
        margin = c.px(60)
        if front and margin <= sx <= c.width - margin and margin <= sy <= c.height - margin:
            c.diamond((sx, sy), c.px(7), PALETTE["gold"], width=max(1, c.px(2)))
            c.text(label, (sx, sy + c.px(12)), 13, PALETTE["gold"], "medium", align="center", shadow=True)
        else:
            self._edge_arrow(c, sx, sy, label, PALETTE["gold"])

    def _edge_arrow(self, c: Canvas, sx: float, sy: float, label: str, colour: Color) -> None:
        """An arrow at the screen's edge towards a point off screen (``sx, sy``: where it projects), labelled."""
        w, h = c.width, c.height
        margin = c.px(60)
        cx, cy = w / 2, h / 2
        dx, dy = sx - cx, sy - cy
        n = math.hypot(dx, dy) or 1.0
        dx, dy = dx / n, dy / n
        reach = min((w / 2 - margin) / max(abs(dx), 1e-6), (h / 2 - margin) / max(abs(dy), 1e-6))
        px, py = cx + dx * reach, cy + dy * reach
        c.chevron((px, py), (dx, dy), c.px(12), colour)
        tw = c.text_size(label, 13, "medium")[0]
        lx = max(c.px(8), min(w - tw - c.px(8), px - tw / 2 - dx * (tw / 2 + c.px(26))))
        ly = max(c.px(8), min(h - c.px(24), py - dy * c.px(30) - c.px(9)))
        c.text(label, (lx, ly), 13, colour, "medium", shadow=True)

    # Panels -----------------------------------------------------------------------------------------------------
    def _flight(self, c: Canvas, session: Any) -> None:
        world = self.scene.world
        systems = world.systems
        ship = session.ship
        m = c.px(28)
        w, h = c.px(430), c.px(300)
        rect = pygame.Rect(m, c.height - m - h, w, h)
        c.panel(rect, alpha=170)
        self._blocks.append(rect)
        x, y = rect.x + c.px(24), rect.y + c.px(18)
        trip = session.trip
        voyage = session.voyage
        if voyage is not None and voyage.phase == "travel":
            number, unit = f"{voyage.speed / 299_792_458.0:,.0f}", "× LIGHT"
        elif trip is not None and trip.phase == "travel":
            number, unit = units.speed_parts(trip.speed)
        else:
            rel_v = session.relative(session.reference)[1]
            number, unit = units.speed_parts(math.sqrt(sum(a * a for a in rel_v)))
            if unit == "m/s" and float(number.replace(",", "")) < 100:
                number = f"{math.sqrt(sum(a * a for a in rel_v)):0.1f}"
        c.text(number, (x, y), 52, UI["text_bright"], "display")
        sw = c.text_size(number, 52, "display")[0]
        c.text(unit, (x + sw + c.px(8), y + c.px(30)), 16, UI["text_dim"], "medium")
        c.text(f"REL {BY_ID[session.reference].name.upper()}", (x + sw + c.px(8), y + c.px(10)), 11,
               UI["text_dim"], "condensed")
        if session.landed is not None:
            state = "LANDED"
        elif trip is not None:
            state = {"align": "ALIGNING", "spool": "SPOOLING", "travel": "WARP"}[trip.phase]
        elif session.voyage is not None:
            state = "INTERSTELLAR" if session.voyage.phase == "travel" else "DRIVE CHARGE"
        elif session.jump_charge is not None:
            state = "JUMP CHARGE"
        elif ship.braking:
            state = "BRAKING"
        elif abs(ship.main_level) > 0.02:
            state = "BURN" if ship.main_level > 0 else "REVERSE"
        elif any(abs(r) > 0.02 for r in ship.rcs_levels):
            state = "RCS"
        else:
            state = "COAST"
        c.text(state, (rect.right - c.px(24), y + c.px(6)), 18, UI["accent"] if state != "COAST" else UI["text_dim"],
               "display", align="right")
        accel = math.sqrt(sum(a * a for a in ship.thrust_accel))
        c.text(f"THRUST {units.accel(accel)}", (rect.right - c.px(24), y + c.px(32)), 13, UI["text_dim"],
               "condensed", align="right")
        # Surface.
        yy = y + c.px(70)
        body = BY_ID[session.surface_body]
        _, vertical, horizontal = session.surface_speed()
        alt_label = "ALTITUDE" if body.solid else "ALT (1 BAR)" if not body.stellar else \
            "ALT (EVENT HORIZON)" if body.kind == "black hole" else "ALT (PHOTOSPHERE)"
        c.text(f"{alt_label} {body.name.upper()}", (x, yy), 12, UI["text_dim"], "condensed")
        c.text(length(session.altitude), (x, yy + c.px(14)), 22, UI["text_bright"], "display")
        c.text(f"V {vertical:+,.1f} m/s", (x + c.px(190), yy + c.px(2)), 14,
               UI["danger"] if vertical < -10 and session.altitude < 5000 else UI["text"], "medium")
        c.text(f"H {horizontal:,.1f} m/s", (x + c.px(190), yy + c.px(20)), 14, UI["text"], "medium")
        # Systems.
        alerts = dict(systems.alerts())
        blink = int(self.scene.time * 4) % 2 == 0
        rows = (("fuel", "FUEL", systems.fuel, UI["highlight"]), ("energy", "POWER", systems.energy, PALETTE["lime"]),
                ("hull", "HULL", systems.hull, UI["good"]), ("shield", "SHIELD", systems.shield, UI["shield"]),
                ("oxygen", "O₂", systems.oxygen, PALETTE["ice"]))
        ry = yy + c.px(56)
        for i, (key, label, gauge, color) in enumerate(rows):
            row_y = ry + i * c.px(26)
            level = alerts.get(key, "")
            alarm = level in ("critical", "empty") or (level == "low" and blink)
            bar_color = UI["danger"] if level in ("critical", "empty") else UI["warning"] if level else color
            c.text(label, (x, row_y), 16, UI["danger"] if alarm and blink else UI["text"], "medium")
            c.bar(pygame.Rect(x + c.px(76), row_y + c.px(6), w - c.px(170), c.px(9)), gauge.fraction, bar_color)
            c.text(f"{gauge.value:3.0f}", (rect.right - c.px(24), row_y), 16, UI["text_dim"], "medium", align="right")
        status = ""
        if session.heat_flux > 0 and session.density > 0 and session.heat_flux > 1.0e5:
            status = f"ENTRY HEATING {session.heat_flux / 1000:,.0f} kW/m²"
        elif systems.recycler_down and not systems.oxygen.empty:
            status = "AIR RECYCLER OFF: NO POWER · CABIN ON TANK"
        elif session.scooping:
            status = "SCOOPING FUEL"
        elif session.tidal > 5.0:
            status = f"TIDES {session.tidal:,.0f} M/S² ALONG THE HULL"
        elif systems.repairing:
            status = f"REPAIRING {systems.repair_timer:.1f}s"
        if status:
            c.text(status, (rect.centerx, rect.y - c.px(26)), 18, UI["accent"], "display", align="center", shadow=True)

    def _orbit(self, c: Canvas, session: Any) -> None:
        m = c.px(28)
        w, h = c.px(360), c.px(300)
        rect = pygame.Rect(c.width - m - w, c.height - m - h, w, h)
        c.panel(rect, alpha=170)
        self._blocks.append(rect)
        x, y = rect.x + c.px(22), rect.y + c.px(16)
        right = rect.right - c.px(22)
        ref = BY_ID[session.reference]
        c.text(f"ORBIT · {ref.name.upper()}", (x, y), 14, UI["accent"], "bold")
        rel, vel = session.relative(ref.id)
        r = math.sqrt(sum(a * a for a in rel))
        v = math.sqrt(sum(a * a for a in vel))
        rows: list[tuple[str, str]] = []
        if session.landed is not None:
            rows.append(("ON THE SURFACE", ""))
        else:
            o = session.orbit()
            if o["e"] < 1.0 and o["a"] > 0:
                rows.append(("APOAPSIS", length(o["apoapsis"] - ref.radius)))
                rows.append(("PERIAPSIS", length(o["periapsis"] - ref.radius)))
                rows.append(("PERIOD", duration(o["period"])))
            else:
                rows.append(("ESCAPE", "HYPERBOLIC" if o["e"] > 1.0 else "PARABOLIC"))
                rows.append(("PERIAPSIS", length(o["periapsis"] - ref.radius)))
            rows.append(("INCLINATION", f"{math.degrees(o['inclination']):.1f}°"))
            rows.append(("ECCENTRICITY", f"{o['e']:.4f}"))
        v_circ = math.sqrt(ref.gm / max(r, 1.0))
        rows.append(("V ORBIT / ESCAPE", f"{units.speed(v_circ)} / {units.speed(v_circ * math.sqrt(2.0))}"))
        rows.append(("SPEED", units.speed(v)))
        for i, (label, value) in enumerate(rows):
            yy = y + c.px(24) + i * c.px(19)
            c.text(label, (x, yy), 13, UI["text_dim"], "condensed")
            c.text(value, (right, yy), 13, UI["text"], "medium", align="right")
        # Target.
        ty = y + c.px(24) + len(rows) * c.px(19) + c.px(10)
        target = session.target
        if target:
            b = BY_ID[target]
            trel, tvel = session.relative(target)
            d = math.sqrt(sum(a * a for a in trel))
            closing = -sum(trel[i] * tvel[i] for i in range(3)) / max(d, 1.0)
            c.text(f"TARGET · {b.name.upper()}", (x, ty), 14, UI["accent"], "bold")
            trows = [("DISTANCE", fmt_distance(max(0.0, d - b.radius))),
                     ("CLOSING", f"{units.speed(abs(closing))}{' (OPENING)' if closing < 0 else ''}")]
            if closing > 1.0:
                trows.append(("TIME TO ARRIVE", duration((d - b.radius) / closing)))
            trows.append(("LIGHT TIME", duration(session.light_time(target))))
            for i, (label, value) in enumerate(trows):
                yy = ty + c.px(22) + i * c.px(19)
                c.text(label, (x, yy), 13, UI["text_dim"], "condensed")
                c.text(value, (right, yy), 13, UI["text"], "medium", align="right")

    # Landing ------------------------------------------------------------------------------------------------------
    def _landing(self, c: Canvas, session: Any) -> None:
        """The landing panel near a solid surface: radar altitude, sink and drift, the ground's slope, the
        ship's tilt, the gear and the warnings."""
        inst = session.instruments
        if inst is None or inst.radar is None or session.trip is not None:
            return
        m = c.px(28)
        w, h = c.px(250), c.px(214)
        rect = pygame.Rect(c.width - m - w, c.height // 2 - h // 2 - c.px(40), w, h)
        c.panel(rect, alpha=160)
        self._blocks.append(rect)
        x, y = rect.x + c.px(18), rect.y + c.px(14)
        right = rect.right - c.px(18)
        c.text(f"LANDING · {BY_ID[inst.body].name.upper()}", (x, y), 13, UI["accent"], "bold")
        if session.autoland:
            from starbound_remastered.sim.planet.autoland import PHASE_NAMES

            c.text(f"AUTOLAND · {PHASE_NAMES.get(session.autoland, session.autoland.upper())}",
                   (rect.centerx, rect.y - c.px(22)), 14, UI["good"], "display", align="center", shadow=True)
        radar = inst.radar
        c.text("RADAR", (x, y + c.px(24)), 11, UI["text_dim"], "condensed")
        c.text(f"{radar:,.1f} m" if radar < 100 else f"{radar:,.0f} m", (x, y + c.px(36)), 26, UI["text_bright"],
               "display")
        sink_bad = inst.vertical < -landing_safe() and radar < 200
        c.text(f"V {inst.vertical:+.1f} m/s", (right, y + c.px(30)), 14, UI["danger"] if sink_bad else UI["text"],
               "medium", align="right")
        c.text(f"H {inst.horizontal:.1f} m/s", (right, y + c.px(48)), 14,
               UI["warning"] if inst.horizontal > 2.0 and radar < 100 else UI["text"], "medium", align="right")
        rows = [("SLOPE", f"{inst.slope:.0f}°", UI["warning"] if inst.slope > 15 else UI["text"]),
                ("TILT", f"{inst.tilt:.0f}°", UI["warning"] if inst.tilt > 20 else UI["text"])]
        if inst.time_to_impact is not None:
            rows.append(("CONTACT IN", f"{inst.time_to_impact:.1f} s", UI["text"]))
        level = session.gear_level
        gear = ("DOWN" if level >= 1.0 else "UP" if level <= 0.0 else
                f"{'DEPLOYING' if session.gear_down else 'STOWING'} {level * 100:.0f}%")
        rows.append(("GEAR", gear, UI["good"] if level >= 1.0 else UI["warning"]))
        for i, (label, value, colour) in enumerate(rows):
            yy = y + c.px(76) + i * c.px(19)
            c.text(label, (x, yy), 12, UI["text_dim"], "condensed")
            c.text(value, (right, yy), 13, colour, "medium", align="right")
        blink = int(self.scene.time * 3) % 2 == 0
        for i, warning in enumerate(inst.warnings[:3]):
            c.text(warning, (rect.centerx, rect.bottom + c.px(10) + i * c.px(22)), 17,
                   UI["danger"] if blink else UI["warning"], "display", align="center", shadow=True)
        cap = c.key_cap(key_for(self.scene.app, "landing_gear"), (x, rect.bottom - c.px(26)), 11)
        c.text("GEAR", (cap.right + c.px(5), rect.bottom - c.px(24)), 11, UI["text_dim"], "condensed")
        if session.landed is not None:
            cap = c.key_cap(key_for(self.scene.app, "eva"), (x + c.px(90), rect.bottom - c.px(26)), 11)
            c.text("GO OUTSIDE", (cap.right + c.px(5), rect.bottom - c.px(24)), 11, UI["text_dim"], "condensed")
        else:
            cap = c.key_cap(key_for(self.scene.app, "autoland"), (x + c.px(90), rect.bottom - c.px(26)), 11)
            c.text("AUTOLAND OFF" if session.autoland else "AUTOLAND", (cap.right + c.px(5), rect.bottom - c.px(24)),
                   11, UI["text_dim"], "condensed")

    # On foot --------------------------------------------------------------------------------------------------------
    def _eva_markers(self, c: Canvas, view: FrameView, session: Any, alpha: float) -> None:
        """The ship's marker (its hatch) with the distance to it."""
        self.marker_positions = {}
        eye = view.eye
        d = (-eye[0], -eye[1], -eye[2])
        x, y, front = self._screen(view, d)
        ship = session.ship_on_ground()
        dist = session.eva.distance_to(ship[0]) if ship else math.sqrt(sum(a * a for a in d))  # from the walker
        w, h = view.size
        if front and 0 <= x <= w and 0 <= y <= h:
            c.circle((x, y), c.px(7), UI["accent"], width=max(1, c.px(2)))
            c.text(f"SHIP · {dist:,.0f} m", (x, y - c.px(26)), 13, UI["accent"], "medium", align="center", shadow=True)
        else:
            ex = max(c.px(30), min(w - c.px(30), x))
            ey = max(c.px(30), min(h - c.px(30), y))
            c.circle((ex, ey), c.px(5), UI["accent"])
            c.text(f"SHIP {dist:,.0f} m", (ex, ey - c.px(22)), 12, UI["accent"], "medium", align="center", shadow=True)

    def _eva(self, c: Canvas, session: Any) -> None:
        from starbound_remastered.sim.sol.eva import place_name

        eva = session.eva
        m = c.px(28)
        w, h = c.px(380), c.px(220)
        rect = pygame.Rect(m, c.height - m - h, w, h)
        c.panel(rect, alpha=170)
        self._blocks.append(rect)
        x, y = rect.x + c.px(22), rect.y + c.px(16)
        right = rect.right - c.px(22)
        c.text("ROVER · FEEDING YOUR SUIT" if eva.driving else "EXTRAVEHICULAR", (x, y), 14, UI["accent"], "bold")
        c.text(f"{eva.speed:.1f} m/s", (right, y), 14, UI["text"], "medium", align="right")
        blink = int(self.scene.time * 4) % 2 == 0
        rows = (("O₂", eva.o2 / eva.o2_max, eva.o2, PALETTE["ice"]), ("BATTERY", eva.power / eva.power_max, eva.power,
                                                                 PALETTE["lime"]))
        for i, (label, share, seconds, colour) in enumerate(rows):
            yy = y + c.px(30) + i * c.px(26)
            bad = share <= 0.25
            c.text(label, (x, yy), 15, UI["danger"] if bad and blink else UI["text"], "medium")
            c.bar(pygame.Rect(x + c.px(90), yy + c.px(6), w - c.px(240), c.px(9)), share,
                  UI["danger"] if share <= 0.1 else UI["warning"] if bad else colour)
            c.text(f"{int(seconds // 60)}:{int(seconds % 60):02d}", (right, yy), 14, UI["text_dim"], "medium",
                   align="right")
        yy = y + c.px(88)
        c.text("LAMP ON" if eva.lamp else "LAMP OFF", (x, yy), 13, UI["highlight"] if eva.lamp else UI["text_dim"], "bold")
        c.text(f"SAMPLES {len(eva.samples)}", (right, yy), 13, UI["text"], "medium", align="right")
        ship = session.ship_on_ground()
        if ship is not None:
            to = tuple(ship[0][i] - eva.pos[i] for i in range(3))
            up = eva.up
            along = sum(to[i] * up[i] for i in range(3))
            flat = tuple(to[i] - up[i] * along for i in range(3))
            dist = math.sqrt(sum(a * a for a in flat))
            c.text(f"SHIP {dist:,.0f} m · BEARING {self._bearing(eva, flat):03.0f}°", (x, yy + c.px(22)), 13,
                   UI["text"], "medium")
        c.text(f"HEADING {self._bearing(eva, eva.heading):03.0f}°", (right, yy + c.px(22)), 13, UI["text_dim"],
               "medium", align="right")
        c.text(place_name(eva.body_def, eva.pos), (x, yy + c.px(46)), 12, UI["text_dim"], "condensed")
        app = self.scene.app
        near = ship is not None and eva.near_hatch(*ship)
        exp = eva.expedition
        site = exp.site_in_reach(eva.pos) if exp is not None and not near else None
        if exp is not None:
            self._expedition(c, rect, exp, eva, blink)
        kind, prompt = self.scene.world.frontier.prompt(session) if not near else ("", "")
        hints = [("thrust", "DRIVE" if eva.driving else "WALK"), ("rotate_left", "TURN"),
                 ("sprint", "FAST" if eva.driving else "LOPE"),
                 *(() if eva.driving else (("leap", "JUMP"),)),
                 ("interact", "BOARD" if near else "STEP OFF" if kind == "leave" else "USE" if kind
                  else "SURVEY" if site is not None else "SAMPLE"),
                 ("flashlight", "LAMP"), ("camera_view", "VIEW")]
        hx = rect.x + c.px(4)
        hy = rect.bottom - c.px(44)
        for action, label in hints:
            if hx + c.px(74) > rect.right:  # a second row
                hx, hy = rect.x + c.px(4), hy + c.px(21)
            cap = c.key_cap(key_for(app, action), (hx + c.px(16), hy), 11)
            t = c.text(label, (cap.right + c.px(4), hy + c.px(2)), 11, UI["text_dim"], "condensed")
            hx = t.right - c.px(8)
        self._frontier_prompt(c, kind, prompt)
        if near:
            c.text("AT THE LADDER - BOARD THE SHIP", (c.width // 2, c.height // 2 + c.px(120)), 16, UI["good"],
                   "display", align="center", shadow=True)

    # The Lunar Frontier -------------------------------------------------------------------------------------------
    def _frontier_prompt(self, c: Canvas, kind: str, prompt: str) -> None:
        """What the interact key does here, or how far the work under way is."""
        work = self.scene.world.frontier.work
        mid, y = c.width // 2, c.height // 2 + c.px(120)
        if work is not None:
            c.text("WORKING", (mid, y), 16, PALETTE["gold"], "display", align="center", shadow=True)
            c.bar(pygame.Rect(mid - c.px(120), y + c.px(24), c.px(240), c.px(6)), 1.0 - work.left / work.total,
                  PALETTE["gold"])
        elif kind and prompt and kind != "leave":
            w = c.text_size(prompt, 16, "display")[0]
            cap = c.key_cap(key_for(self.scene.app, "interact"), (mid - w // 2 - c.px(14), y + c.px(1)), 13)
            c.text(prompt, (cap.right + c.px(8), y), 16, PALETTE["gold"], "display", shadow=True)

    def _frontier(self, c: Canvas, view: FrameView, session: Any, alpha: float) -> None:
        """The mission tracker at the top right, and the marker of where its step is."""
        frontier = self.scene.world.frontier
        step = frontier.current_step
        if session.system != "sol" or session.galaxy or not frontier.active:
            return
        app = self.scene.app
        m, w = c.px(28), c.px(380)
        mission = frontier.current
        if mission is None:
            text = "PORT SELENE IS YOURS - CONTRACTS ON THE FRONTIER SCREEN"
            cap = c.key_cap(key_for(app, "frontier"), (c.width - m - c.px(10), m), 12)
            c.text(text, (cap.x - c.px(10), m), 13, UI["text_dim"], "condensed", align="right", shadow=True)
            return
        gold = PALETTE["gold"]
        lines = c.wrap(step.text, w - c.px(44), 17)
        h = c.px(78) + len(lines) * c.px(22)
        rect = pygame.Rect(c.width - m - w, m, w, h)
        c.panel(rect, alpha=165, accent=gold)
        self._blocks.append(rect)
        x, y, right = rect.x + c.px(20), rect.y + c.px(12), rect.right - c.px(20)
        kind = "CONTRACT" if frontier.contract else f"MISSION {frontier.mission + 1}"
        c.text(f"{kind} · {mission.name.upper()}", (x, y), 13, gold, "bold", max_width=w - c.px(80))
        c.key_cap(key_for(app, "frontier"), (right - c.px(8), y), 11)
        for i, line in enumerate(lines):
            c.text(line, (x, y + c.px(22) + i * c.px(22)), 17, UI["text_bright"], "medium")
        yy = y + c.px(26) + len(lines) * c.px(22)
        c.text(frontier.hint(session), (x, yy), 12, UI["accent"], "condensed")
        point = self._frontier_marker(c, view, session, alpha, step)
        need = step.amount
        status = point
        if need and step.kind in ("sample", "drive", "orbit"):
            unit = {"sample": "", "drive": " M", "orbit": " S"}[step.kind]
            status = f"{int(frontier.progress)} / {need:g}{unit}"
        c.text(status, (right, yy), 13, UI["text"], "medium", align="right")

    def _frontier_marker(self, c: Canvas, view: FrameView, session: Any, alpha: float, step: Any) -> str:
        """Mark the step's place on the Moon; returns the distance to it."""
        from starbound_remastered.content.frontier import SITES
        from starbound_remastered.sim.sol import ephemeris
        from starbound_remastered.sim.sol import frontier as F

        site, spot = self.scene.world.frontier.goal()
        if not site or session.trip is not None or "moon" not in session.snapshot.bodies:
            return ""
        t, ship_pos, _, places = session.render_state(alpha)
        moon = places["moon"][0]
        axes = ephemeris.orientation(BY_ID["moon"], t)
        rel = tuple(ship_pos[i] - moon[i] for i in range(3))
        here = session.eva.pos if session.eva is not None and session.eva.body == "moon" else \
            ephemeris.to_body(axes, rel)
        centre = tuple(v * BY_ID["moon"].radius for v in F.direction(SITES[site].lat, SITES[site].lon))
        far = math.dist(here, centre)
        if far > 5.0e6:
            return ""
        # Its ground is worked out only from near by; from afar the site's coordinates do.
        near = far < 6.0e3
        if near:
            at = F.spot_point(site, spot) if spot else F.ground_of(site)
            label = F.spot_label(site, spot[7:] if spot.startswith("module:") else spot) if spot else SITES[site].name
        else:
            at, label = centre, SITES[site].name
        dist = math.dist(here, at)
        if near and not spot and dist < 60.0:
            return ""
        up = tuple(v / BY_ID["moon"].radius for v in at)
        head = tuple(at[i] + up[i] * (3.0 if near else 0.0) for i in range(3))
        out = ephemeris.from_body(axes, head)
        p = _r(tuple(out[i] - rel[i] for i in range(3)))
        d = (p[0] - view.eye[0], p[1] - view.eye[1], p[2] - view.eye[2])
        sx, sy, front = self._screen(view, d)
        text = f"{label.upper()} · {length(dist)}"
        gold = PALETTE["gold"]
        edge = c.px(50)
        if front and edge < sx < c.width - edge and edge < sy < c.height - edge:
            c.diamond((sx, sy), c.px(8), gold, width=max(1, c.px(2)))
            c.text(text, (sx, sy - c.px(30)), 13, gold, "medium", align="center", shadow=True)
        else:
            self._edge_arrow(c, sx, sy, text, gold)
        return length(dist)

    def _expedition(self, c: Canvas, below: pygame.Rect, exp: Any, eva: Any, blink: bool) -> None:
        """A world's on-foot panel (``sim.planet.expedition``): the suit's integrity, what the walker carries,
        and the structure scanner's bearing to the nearest unsurveyed structure."""
        from starbound_remastered.content.structures import STRUCTURES
        from starbound_remastered.sim.planet.expedition import SUIT_CRITICAL, SUIT_LOW, SUIT_MAX

        w, h = below.width, c.px(96)
        rect = pygame.Rect(below.x, below.y - h - c.px(10), w, h)
        c.panel(rect, alpha=160)
        self._blocks.append(rect)
        x, y = rect.x + c.px(22), rect.y + c.px(14)
        right = rect.right - c.px(22)
        share = exp.suit / SUIT_MAX
        bad = exp.suit < SUIT_LOW
        c.text("SUIT", (x, y), 15, UI["danger"] if exp.suit < SUIT_CRITICAL and blink else UI["text"], "medium")
        c.bar(pygame.Rect(x + c.px(90), y + c.px(6), w - c.px(240), c.px(9)), share,
              UI["danger"] if exp.suit < SUIT_CRITICAL else UI["warning"] if bad else UI["good"])
        c.text("CHARGING" if eva.near_ship and share < 1.0 else f"{share * 100:.0f}%", (right, y), 14,
               UI["good"] if eva.near_ship and share < 1.0 else UI["text_dim"], "medium", align="right")
        carried = sum(exp.carried.values())
        c.text(f"CARRYING {carried:,} UNITS" if carried else "NOTHING CARRIED", (x, y + c.px(26)), 13,
               UI["text"] if carried else UI["text_dim"], "medium")
        now = self.scene.time
        if now - self._scan_at > 1.0:
            self._scan_at = now
            self._scan = exp.scan(eva.pos)
        if self._scan is None:
            c.text("SCANNER: NO STRUCTURES WITHIN 25 KM", (x, y + c.px(50)), 12, UI["text_dim"], "condensed")
            return
        site, dist, direction = self._scan
        r = math.sqrt(sum(a * a for a in eva.pos)) or 1.0
        to = tuple(direction[i] * r - eva.pos[i] for i in range(3))
        up = eva.up
        along = sum(to[i] * up[i] for i in range(3))
        flat = tuple(to[i] - up[i] * along for i in range(3))
        name = STRUCTURES[site.kind].name.upper()
        c.text(f"SCANNER: {name}", (x, y + c.px(50)), 12, UI["accent"], "condensed")
        c.text(f"{length(dist)} · {self._bearing(eva, flat):03.0f}°", (right, y + c.px(50)), 13, UI["accent"], "medium",
               align="right")

    @staticmethod
    def _bearing(eva: Any, v) -> float:  # type: ignore[no-untyped-def]
        """Degrees clockwise from the body's north of a tangent vector at the walker."""
        up = eva.up
        pole = (0.0, 0.0, 1.0)
        east = (pole[1] * up[2] - pole[2] * up[1], pole[2] * up[0] - pole[0] * up[2], pole[0] * up[1] - pole[1] * up[0])
        n = math.sqrt(sum(a * a for a in east)) or 1.0
        east = tuple(a / n for a in east)
        north = (up[1] * east[2] - up[2] * east[1], up[2] * east[0] - up[0] * east[2], up[0] * east[1] - up[1] * east[0])
        return math.degrees(math.atan2(sum(v[i] * east[i] for i in range(3)), sum(v[i] * north[i] for i in range(3)))) % 360

    def _where(self, c: Canvas, session: Any) -> None:
        m = c.px(28)
        x, y = m, m
        here = session.star_system
        if here.id == "sol":
            title = "SOL · MILKY WAY"
        else:
            title = f"{here.name.upper()} · {star_systems.distance_between('sol', here.id) / LIGHT_YEAR:,.1f} LY FROM SOL"
        c.text(title, (x, y), 18, UI["text_bright"], "display", shadow=True)
        c.text(session.date, (x, y + c.px(26)), 14, UI["text"], "medium", shadow=True)
        warp = session.warp
        if warp > 1:
            rails = " · ON RAILS" if warp > PHYSICS_WARP else ""
            c.text(f"TIME WARP {warp:,}x{rails}", (x, y + c.px(46)), 14, UI["accent"], "bold", shadow=True)
        night = session.sunlit < 0.98 and session.night_side()
        light = "SUNLIGHT" if session.star == "sun" else "STARLIGHT"
        if not session.star:
            sun = "NO STARLIGHT"
        else:
            sun = (("NIGHT" if session.sunlit < 0.02 else f"SUNSET {session.sunlit * 100:.0f}%") if night else
                   "IN ECLIPSE" if session.sunlit < 0.02 else f"PARTIAL ECLIPSE {session.sunlit * 100:.0f}%"
                   if session.sunlit < 0.98 else f"{light} {units_light(session.insolation)} × EARTH'S")
        c.text(sun, (x, y + c.px(66)), 12, UI["warning"] if session.sunlit < 0.98 else UI["text_dim"], "condensed",
               shadow=True)
        c.text(f"IN {BY_ID[session.reference].name.upper()}'S SPHERE OF INFLUENCE", (x, y + c.px(84)), 12,
               UI["text_dim"], "condensed", shadow=True)
        yy = y + c.px(102)
        here_m = session.from_barycentre()
        r = math.sqrt(sum(a * a for a in here_m))
        if r > 30.0 * AU:
            primary = here.primary.name.upper() if here.id != "sol" else "THE SUN"
            c.text(f"{fmt_distance(r)} FROM {primary}", (x, yy), 12, UI["text_dim"], "condensed", shadow=True)
            yy += c.px(18)
        space = session.space
        if space is not None and (r > 30.0 * AU or space.name != "SOLAR WIND"):
            c.text(f"{space.name} · {space.density:,.3g} /cm³ · {space.temperature:,.0f} K · "
                   f"{space.speed:,.0f} km/s", (x, yy), 12, UI["text_dim"], "condensed", shadow=True)
            yy += c.px(18)
        census = session.census
        if census is not None:
            reach = fmt_distance(census.radius)
            text = f"{census.population} · {census.count:,} BODIES OVER {self._min_size(census.population)} WITHIN {reach}"
            c.text(text, (x, yy), 12, UI["text_dim"], "condensed", shadow=True)
            yy += c.px(18)
            if census.count:
                c.text(f"NEAREST {census.nearest} · {census.nearest_diameter:,.0f} KM · "
                       f"{fmt_distance(census.nearest_distance)}", (x, yy), 12, UI["text_dim"], "condensed",
                       shadow=True)
                yy += c.px(18)
        yy = self._field(c, session, x, yy)
        if session.dilation < 0.999_999:
            c.text(f"CLOCK RATE {session.dilation:.6f} OF A DISTANT ONE (GRAVITATIONAL TIME DILATION)", (x, yy), 12,
                   UI["warning"], "condensed", shadow=True)
            yy += c.px(18)
        sv = getattr(self.scene, "_solview", None)
        if sv is not None and any(BY_ID[k].kind == "neutron star" for k in sv.drawn):
            c.text("PULSAR BEAMS: RADIO AND GAMMA RAYS, INVISIBLE TO THE EYE - SHOWN AS AN OVERLAY", (x, yy), 12,
                   UI["accent"], "condensed", shadow=True)

    @staticmethod
    def _min_size(population: str) -> str:
        from starbound_remastered.sim.sol import belts, outer

        for pop in outer.POPULATIONS:
            if pop.name == population:
                return f"{pop.min_diameter_km:g} KM"
        size = belts.min_size(population)
        return f"{size:g} KM" if size else ""

    def _field(self, c: Canvas, session: Any, x: float, yy: float) -> float:
        """The asteroid field the ship is near: rocks left, the rock under the mining laser and the laser's heat."""
        from starbound_remastered.sim.sol import belts

        fs = session.rock_field
        if fs is None:
            return yy
        world = self.scene.world
        name = BY_ID[fs.field_id].name.upper()
        where = "INSIDE" if fs.distance < belts.FIELD_EXTENT else f"{fmt_distance(max(0.0, fs.distance - belts.FIELD_EXTENT))} FROM"
        c.text(f"{where} {name} · {len(fs.index):,} OF {len(fs.rocks):,} ROCKS LEFT", (x, yy), 12, UI["accent"],
               "condensed", shadow=True)
        yy += c.px(18)
        dock = key_for(self.scene.app, "sol_dock")
        here = session.depot_here
        if here is not None:
            depot, pos, _ = here
            gap = max(0.0, math.dist(session.ship.pos, pos) - belts.DEPOT_RADIUS)
            _, reason = session.dock_status()
            if session.can_dock():
                text, colour = f"[{dock}] DOCK AT {depot.name.upper()} (VANECROFT DEPOT)", (246, 168, 40)
            else:
                text, colour = f"{depot.name.upper()} (VANECROFT DEPOT) · {fmt_distance(gap)}" + (
                    f" · {reason}" if reason else ""), UI["text_dim"]
            c.text(text, (x, yy), 12, colour, "condensed", shadow=True)
            yy += c.px(18)
        kind, _, rig_text = session.rig_interaction(world) if not session.can_dock() else ("", None, "")
        if rig_text:
            c.text(f"[{dock}] {rig_text}" if kind else rig_text, (x, yy), 12, (246, 168, 40) if kind else UI["warning"],
                   "condensed", shadow=True)
            yy += c.px(18)
        laser = world.laser
        if not laser.installed:
            c.text("NO MINING LASER FITTED", (x, yy), 12, UI["text_dim"], "condensed", shadow=True)
            return yy + c.px(18)
        key = key_for(self.scene.app, "sol_mine")
        if session.laser_rock >= 0:
            i = int(fs.index[session.laser_rock])
            comp = belts.composition(fs.rocks, i)
            left = world.mining.remaining(fs.rocks.ids[i], comp)
            kind = comp.asteroid_class.upper()
            c.text(f"{kind} ROCK · {fs.rocks.radii[i] * 2:,.0f} M · {left} OF {comp.total} UNITS", (x, yy), 12,
                   UI["text_bright"], "condensed", shadow=True)
        else:
            c.text(f"MINING LASER [{key}] · REACH {laser.range:,.0f} M · AIM THE NOSE AT A ROCK", (x, yy), 12,
                   UI["text_dim"], "condensed", shadow=True)
        yy += c.px(18)
        if laser.heat > 0.5 or laser.firing:
            colour = UI["danger"] if laser.overheated else UI["warning"] if laser.heat > 70 else UI["text_dim"]
            state = "OVERHEATED - COOLING" if laser.overheated else f"LASER HEAT {laser.heat:.0f}%"
            c.text(state, (x, yy), 12, colour, "condensed", shadow=True)
            yy += c.px(18)
        return yy

    def _modes(self, c: Canvas, session: Any) -> None:
        from starbound_remastered.gfx.camera6 import MODE_NAMES
        from starbound_remastered.scenes.solflight import HOLD_NAMES

        ship = session.ship
        mid = c.width // 2
        y = c.px(24)
        assist = "FLIGHT ASSIST" if ship.assist else "NEWTONIAN (ASSIST OFF)"
        c.text(assist, (mid, y), 15, UI["good"] if ship.assist else UI["warning"], "bold", align="center", shadow=True)
        if ship.assist:
            c.text(f"HOLD {HOLD_NAMES.get(ship.hold, ship.hold.upper())}", (mid, y + c.px(20)), 13, UI["accent"],
                   "medium", align="center", shadow=True)
        c.text(MODE_NAMES[self.scene.camera.mode], (mid, y + c.px(38)), 11, UI["text_dim"], "condensed",
               align="center", shadow=True)

    def _centre(self, c: Canvas, session: Any) -> None:
        scene = self.scene
        mid = c.width // 2
        y = c.height // 2 + c.px(150)
        trip = session.trip
        if trip is not None:
            if trip.phase == "travel":
                share = trip.progress
                name = trip.label or BY_ID[trip.target].name
                label = f"{'HOP' if trip.hop else 'WARP'} TO {name.upper()} · {duration(max(0.0, trip.duration - trip.timer))}"
            elif trip.phase == "spool":
                share = min(1.0, trip.timer / SPOOL_SECONDS)
                label = "WARP DRIVE SPOOLING"
            else:
                share = 0.0
                label = f"ALIGNING ON {BY_ID[trip.target].name.upper()}"
            c.text(label, (mid, y), 16, PALETTE["sky"], "display", align="center", shadow=True)
            c.bar(pygame.Rect(mid - c.px(160), y + c.px(24), c.px(320), c.px(5)), share, PALETTE["sky"])
            y += c.px(44)
        voyage = session.voyage
        if voyage is not None:
            dest = star_systems.SYSTEMS[voyage.destination].name.upper()
            if voyage.phase == "charge":
                share = min(1.0, voyage.timer / VOYAGE_CHARGE)
                label = f"INTERSTELLAR DRIVE CHARGING · {dest}"
            else:
                share = voyage.progress
                left = (1.0 - voyage.progress) * voyage.distance
                label = f"INTERSTELLAR DRIVE · {dest} · {left / LIGHT_YEAR:,.2f} LY TO GO"
            c.text(label, (mid, y), 16, PALETTE["violet"], "display", align="center", shadow=True)
            c.bar(pygame.Rect(mid - c.px(160), y + c.px(24), c.px(320), c.px(5)), share, PALETTE["violet"])
            c.text("FASTER-THAN-LIGHT TRAVEL IS GAMEPLAY, OUTSIDE THE PHYSICS", (mid, y + c.px(34)), 11,
                   UI["text_dim"], "condensed", align="center", shadow=True)
            y += c.px(56)
        if session.jump_charge is not None:
            share = min(1.0, session.jump_charge / JUMP_CHARGE)
            c.text("INTERGALACTIC JUMP CHARGING", (mid, y), 16, UI["highlight"], "display", align="center", shadow=True)
            c.bar(pygame.Rect(mid - c.px(160), y + c.px(24), c.px(320), c.px(5)), share, UI["highlight"])
            y += c.px(44)
        for i, n in enumerate(reversed(scene.notices)):
            fade = min(1.0, n.time_left / 0.6)
            c.text(n.text, (mid, c.height // 2 - c.px(170) - i * c.px(26)), 18 if i == 0 else 15, n.color,
                   "display" if i == 0 else "medium", align="center", shadow=True, alpha=int(255 * fade))
        app = scene.app
        if session.eva is not None:
            return  # the suit's own controls are on its panel
        hint = [("thrust", "BURN"), ("rotate_left", "YAW"), ("pitch_up", "PITCH"), ("roll_left", "ROLL"),
                ("strafe_up", "RCS"), ("hold_mode", "HOLD"), ("warp", "WARP"), ("map", "MAP"),
                ("time_warp_up", "TIME WARP"), ("camera_view", "VIEW")]
        if session.rock_field is not None:
            hint.append(("sol_mine", "LASER"))
            hint.append(("sol_dock", "DOCK / RIG"))
        else:
            hint.append(("mining_site", "MINING SITE"))
        x = mid - c.px(470 + (110 if session.rock_field is not None else 60))
        yy = c.height - c.px(34)
        for action, label in hint:
            cap = c.key_cap(key_for(app, action), (x, yy), 12)
            t = c.text(label, (cap.right + c.px(5), yy + c.px(2)), 12, UI["text_dim"], "condensed")
            x = t.right + c.px(14)
        if session.landed is not None and session.eva is None:
            c.text("LANDED - THRUST UP TO LIFT OFF", (mid, y), 15, UI["good"], "display", align="center", shadow=True)
