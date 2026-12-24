"""The system map: an orrery of the real bodies of the star system the ship is in, for picking a target and
warping to it, and the star chart of the Milky Way's systems the interstellar drive reaches.

The planets' orbits span 0.3 to 100 AU (the dwarf planets beyond Neptune included), so distance from the
system's centre is drawn on a logarithmic scale (each ring is a mean orbit; directions are the true ecliptic
longitudes, ecliptic north up out of the screen). The Moon is drawn beside the Earth in its true direction
from it. The panel lists every body with its distance from the ship and the facts of the selected one.

The star chart (left/right switches) shows the systems by galactic longitude and distance (log scale from
the Sun); picking one and confirming sets it as the interstellar drive's destination.

Keys: up/down pick a body or a system, the warp key warps to a body, confirm sets a system as the
destination, the jump key starts the interstellar drive (with a destination) or the jump home, the map key or
Escape closes. A click picks a body.
"""

from __future__ import annotations

import math
from typing import Any

import pygame

from starbound_remastered.core.scene import Scene
from starbound_remastered.core.units import AU, LIGHT_YEAR, distance as fmt_distance
from starbound_remastered.sim import astro
from starbound_remastered.sim.sol import belts, systems
from starbound_remastered.sim.sol.bodies import BY_ID
from starbound_remastered.ui.canvas import Canvas
from starbound_remastered.ui.hud import key_for
from starbound_remastered.ui.solhud import body_colour, duration
from starbound_remastered.ui.theme import UI, Color

AMBER = (246, 168, 40)  # the miner update: belts, fields and the Vanecroft depots

LOG_INNER = math.log10(0.25)  # AU at the innermost ring (Sol)
LOG_OUTER = math.log10(110.0)
STAR_LOG = (0.0, math.log10(3000.0))  # the star chart: log10 of light years from the Sun, centre to edge
PANEL_WIDTH = 520
MOON_OFFSET = 26  # pixels from the Earth


def map_radius(r_au: float, span: tuple[float, float] = (LOG_INNER, LOG_OUTER)) -> float:
    """0..1 across the map for a distance from the centre in AU (the centre's neighbourhood is drawn at 0)."""
    if r_au <= 0:
        return 0.0
    return max(0.0, min(1.0, (math.log10(r_au) - span[0]) / (span[1] - span[0]))) * 0.94 + 0.06


def system_span(session: Any) -> tuple[float, float]:
    """The log10 AU range the orrery spans for the system the ship is in."""
    if session.system == "sol":
        return (LOG_INNER, LOG_OUTER)
    places = session.places()
    centre = systems.SYSTEMS[session.system].bodies[0]
    c = places[centre][0]
    radii = [math.dist(p[:2], c[:2]) / AU for k, (p, _) in places.items() if k != centre]
    radii = [r for r in radii if r > 0] or [1.0]
    return (math.log10(min(radii)) - 0.4, math.log10(max(max(radii), session.star_system.arrival_au)) + 0.15)


class SolMapScene(Scene):
    overlay = True  # over the paused flight, dimmed

    def __init__(self, app, gameplay) -> None:  # type: ignore[no-untyped-def]
        super().__init__(app)
        self.gameplay = gameplay
        self.world = gameplay.world
        self.time = 0.0
        self.status = ""
        self.status_color: Color = UI["text"]
        session = self.session
        self.ids = list(session.snapshot.bodies)
        self.index = self.ids.index(session.target) if session.target in self.ids else 0
        self._screens: dict[str, tuple[float, float]] = {}
        self.tab = "bodies"  # bodies, stars
        here = session.system
        self.system_ids = sorted((k for k, v in systems.SYSTEMS.items() if v.kind != "galaxy"),
                                 key=lambda k: systems.distance_between(here, k))
        self.system_index = self.system_ids.index(session.destination) if session.destination in self.system_ids \
            else 0

    @property
    def session(self):  # type: ignore[no-untyped-def]
        return self.world.sol

    def say(self, text: str, color: Color) -> None:
        self.status, self.status_color = text, color

    # Input ------------------------------------------------------------------------------------------------
    def handle_event(self, event) -> bool:  # type: ignore[no-untyped-def]
        """B picks the next asteroid field (each has a Vanecroft depot): the map's quick way to a mining site."""
        if event.type == pygame.KEYDOWN and event.key == pygame.K_b and self.tab == "bodies" and self.session:
            fields = [i for i, k in enumerate(self.ids) if BY_ID[k].field]
            if not fields:
                self.say("NO ASTEROID FIELDS IN THIS SYSTEM", UI["warning"])
                return True
            nxt = next((i for i in fields if i > self.index), fields[0])
            self.index = nxt
            self.session.target = self.ids[nxt]
            depot = belts.depot_for(self.ids[nxt])
            self.say(f"{BY_ID[self.ids[nxt]].name.upper()} · {depot.name.upper()} - "
                     f"{key_for(self.app, 'warp')} WARPS THERE", AMBER)
            self.app.audio.play("ui_move")
            return True
        return False

    def handle_action(self, action: str) -> None:
        session = self.session
        if session is None:
            self.app.scenes.pop()
            return
        if action in ("ui_back", "map", "pause"):
            self.app.audio.play("ui_back")
            self.app.scenes.pop()
        elif action in ("ui_left", "ui_right"):
            self.tab = "stars" if self.tab == "bodies" else "bodies"
            self.status = ""
            self.app.audio.play("ui_move")
        elif self.tab == "stars":
            self._stars_action(action)
        elif action in ("ui_up", "ui_down"):
            step = -1 if action == "ui_up" else 1
            self.index = (self.index + step) % len(self.ids)
            session.target = self.ids[self.index]
            self.app.audio.play("ui_move")
        elif action in ("warp", "ui_confirm", "ui_select"):
            session.target = self.ids[self.index]
            reason = session.engage_warp(self.world)
            if reason:
                self.say(reason, UI["warning"])
                self.app.audio.play("ui_error")
            else:
                self.app.audio.play("ui_select")
                self.app.scenes.pop()
        elif action == "jump":
            reason = session.start_voyage(self.world) if session.destination else session.start_jump(self.world)
            if reason:
                self.say(reason, UI["warning"])
                self.app.audio.play("ui_error")
            else:
                self.app.audio.play("ui_select")
                self.app.scenes.pop()

    def _stars_action(self, action: str) -> None:
        session = self.session
        if action in ("ui_up", "ui_down"):
            step = -1 if action == "ui_up" else 1
            self.system_index = (self.system_index + step) % len(self.system_ids)
            self.app.audio.play("ui_move")
        elif action in ("ui_confirm", "ui_select", "warp"):
            pick = self.system_ids[self.system_index]
            if pick == session.system:
                session.destination = ""
                self.say("DESTINATION CLEARED", UI["text"])
            else:
                session.destination = pick
                self.say(f"DESTINATION: {systems.SYSTEMS[pick].name.upper()} - "
                         f"{key_for(self.app, 'jump')} ENGAGES THE INTERSTELLAR DRIVE", UI["good"])
            self.app.audio.play("ui_select")
        elif action == "jump":
            reason = session.start_voyage(self.world) if session.destination else session.start_jump(self.world)
            if reason:
                self.say(reason, UI["warning"])
                self.app.audio.play("ui_error")
            else:
                self.app.audio.play("ui_select")
                self.app.scenes.pop()

    def handle_mouse(self, event) -> bool:  # type: ignore[no-untyped-def]
        if self.tab == "stars":
            return event.type in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP, pygame.MOUSEMOTION, pygame.MOUSEWHEEL)
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            best = None
            for body_id, pos in self._screens.items():
                d = math.dist(event.pos, pos)
                if d < 30 and (best is None or d < best[0]):
                    best = (d, body_id)
            if best is not None and self.session is not None:
                self.index = self.ids.index(best[1])
                self.session.target = best[1]
                self.app.audio.play("ui_move")
            return True
        return event.type in (pygame.MOUSEBUTTONUP, pygame.MOUSEMOTION, pygame.MOUSEWHEEL)

    def update(self, dt: float) -> None:
        self.time += dt

    # Drawing -------------------------------------------------------------------------------------------------
    def render(self, frame: Any, alpha: float) -> None:
        session = self.session
        if session is None:
            return
        c = frame.ui
        c.dim(238, (4, 6, 14))
        if self.tab == "stars":
            self._chart(c, session)
            self._stars_panel(c, session)
        else:
            self._orrery(c, session)
            self._panel(c, session)
        self._hints(c)

    def _orrery(self, c: Canvas, session: Any) -> None:
        places = session.places()
        w = c.width - c.px(PANEL_WIDTH + 60)
        cx, cy = c.px(30) + w / 2, c.height / 2
        radius = min(w, c.height - c.px(160)) * 0.48
        self._screens = {}
        here = session.star_system
        span = system_span(session)
        centre_id = here.bodies[0]
        centre = places[centre_id][0] if here.id != "sol" else (0.0, 0.0, 0.0)
        title = "SOL · MILKY WAY" if here.id == "sol" else f"{here.name.upper()} · MILKY WAY"
        c.text(title, (c.px(40), c.px(30)), 30, UI["title"], "display")
        c.text(f"{session.date} · LOG SCALE FROM {BY_ID[centre_id].name.upper()} · ECLIPTIC NORTH UP · "
               f"{key_for(self.app, 'ui_right')} STAR CHART", (c.px(40), c.px(68)), 14, UI["text_dim"], "condensed")
        for au in (0.01, 0.1, 1.0, 10.0, 100.0):
            if not span[0] <= math.log10(au) <= span[1]:
                continue
            rr = map_radius(au, span) * radius
            c.text(f"{au:g} AU", (cx + rr * 0.7071 + c.px(6), cy + rr * 0.7071), 11, (110, 120, 150), "condensed")

        def at(p) -> tuple[float, float]:  # type: ignore[no-untyped-def]
            r_au = math.hypot(p[0] - centre[0], p[1] - centre[1]) / AU
            k = map_radius(r_au, span) * radius
            ang = math.atan2(p[1] - centre[1], p[0] - centre[0])
            return cx + math.cos(ang) * k, cy - math.sin(ang) * k

        # The system's asteroid belts: amber bands (on a log scale, the main belt is a thick ring).
        for belt in belts.BY_SYSTEM.get(here.id, ()):
            r0, r1 = map_radius(belt.r_min_au, span) * radius, map_radius(belt.r_max_au, span) * radius
            band = pygame.Surface((round(r1) * 2 + 4, round(r1) * 2 + 4), pygame.SRCALPHA)
            pygame.draw.circle(band, (*AMBER, 46), (round(r1) + 2, round(r1) + 2), round(r1), max(1, round(r1 - r0)))
            c.surface.blit(band, (round(cx - r1) - 2, round(cy - r1) - 2))
            c.circle((cx, cy), r0, AMBER, width=1, alpha=200)
            c.circle((cx, cy), r1, AMBER, width=1, alpha=200)
            label = "MAIN BELT" if belt.designation == "MB" else belt.name
            c.text(label, (cx + (r0 + r1) / 2 * 0.7071, cy + (r0 + r1) / 2 * 0.7071 - c.px(7)), 12, AMBER, "bold",
                   align="center", shadow=True)
        for body_id in self.ids:
            b = BY_ID[body_id]
            if b.field:
                continue  # inside the belt's band
            if b.elements is not None:
                a_au = b.elements.a_au
            elif body_id in here.orbits and body_id != centre_id:
                a_au = math.dist(places[body_id][0][:2], centre[:2]) / AU
            else:
                continue
            rr = map_radius(a_au, span) * radius
            c.circle((cx, cy), rr, body_colour(b), width=1, alpha=110)
        target = session.target
        for body_id in self.ids:
            b = BY_ID[body_id]
            p = places[b.id][0]
            if b.id == "moon":
                e = places["earth"][0]
                ex, ey = at(e)
                ang = math.atan2(p[1] - e[1], p[0] - e[0])
                x, y = ex + math.cos(ang) * c.px(MOON_OFFSET), ey - math.sin(ang) * c.px(MOON_OFFSET)
                c.line((ex, ey), (x, y), (90, 90, 100), 1)
            elif b.id == centre_id:
                x, y = cx, cy
            else:
                x, y = at(p)
            self._screens[b.id] = (x, y)
            colour = AMBER if b.field else body_colour(b)
            size = c.px(14 if b.stellar else 7 if b.kind in ("gas giant", "ice giant") else 5)
            if b.field:  # a mining site: a ring with the depot's dot
                c.circle((x, y), size, colour, width=max(1, c.px(2)))
                c.circle((x, y), max(1, size // 2), colour)
            else:
                c.circle((x, y), size, colour)
            if b.id == target:
                c.circle((x, y), size + c.px(7), UI["accent"], width=max(1, c.px(2)))
            c.text(b.name.upper(), (x, y + size + c.px(5)), 12, colour, "medium", align="center", shadow=True)
        # The ship.
        sp = session.ship.pos
        if session.system == "sol" and session.reference in ("moon", "earth"):
            ex, ey = at(places["earth"][0])
            rel = (sp[0] - places["earth"][0][0], sp[1] - places["earth"][0][1])
            d = math.hypot(*rel)
            moon_d = math.dist(places["moon"][0][:2], places["earth"][0][:2])
            k = c.px(MOON_OFFSET) * min(2.0, d / max(moon_d, 1.0))
            ang = math.atan2(rel[1], rel[0])
            x, y = ex + math.cos(ang) * k, ey - math.sin(ang) * k
        else:
            x, y = at(sp)
        s = c.px(8)
        c.polygon([(x, y - s), (x - s * 0.7, y + s * 0.6), (x + s * 0.7, y + s * 0.6)], UI["good"])
        c.text("YOU", (x + s + c.px(4), y - s), 11, UI["good"], "bold")

    def _panel(self, c: Canvas, session: Any) -> None:
        rect = pygame.Rect(c.width - c.px(PANEL_WIDTH + 30), c.px(30), c.px(PANEL_WIDTH), c.height - c.px(130))
        c.panel(rect, alpha=210, glow=True)
        x, right = rect.x + c.px(26), rect.right - c.px(26)
        y = rect.y + c.px(22)
        c.text("BODIES", (x, y), 13, UI["text_dim"], "bold")
        y += c.px(24)
        row = c.px(24) if len(self.ids) <= 12 else c.px(19)
        size = 16 if len(self.ids) <= 12 else 13
        for i, body_id in enumerate(self.ids):
            b = BY_ID[body_id]
            rel, _ = session.relative(b.id)
            d = max(0.0, math.sqrt(sum(a * a for a in rel)) - b.radius)
            selected = i == self.index
            if selected:
                c.fill_rect(pygame.Rect(rect.x + c.px(10), y - c.px(3), rect.width - c.px(20), row),
                            UI["accent"], 40, radius=4)
            colour = body_colour(b)
            c.text(b.name, (x, y), size, colour if selected else UI["text"], "medium")
            c.text(fmt_distance(d), (right, y), size - 1, UI["text_dim"], "condensed", align="right")
            y += row
        y += c.px(14)
        b = BY_ID[self.ids[self.index]]
        c.text(b.name, (x, y), 28, UI["title"], "display")
        y += c.px(40)
        rows: list[tuple[str, str]] = [("Kind", b.kind.title()),
                                       ("Radius", f"{b.radius / 1000:,.0f} km"
                                        + (f" (polar {b.polar_radius / 1000:,.0f})" if b.flattening > 0.001 else ""))]
        if not b.stellar:
            rows.append(("Gravity", f"{b.gravity:.2f} m/s² ({b.gravity / 9.80665:.2f} g)"))
            rows.append(("Escape speed", f"{b.escape_velocity / 1000:.2f} km/s"))
        rows.append(("Day (sidereal)", duration(abs(b.rotation_hours) * 3600) + (" retrograde" if b.rotation_hours < 0 else "")))
        if b.elements is not None:
            rows.append(("Year", duration(b.orbital_period_days * 86400)))
        if b.temperature:
            rows.append(("Temperature", f"{b.temperature:,.0f} K ({b.temperature - 273.15:,.0f} °C)"))
        air = b.atmosphere
        if air is not None and air.surface_bar > 1e-9:
            gases = ", ".join(f"{g} {share:g}%" for g, share in air.composition[:3])
            rows.append(("Atmosphere", f"{air.surface_bar:g} bar · {gases}"))
        if b.field:
            depot = belts.depot_for(b.id)
            mine = sum(1 for r in self.world.rigs.rigs if r.field_id == b.id)
            rows += [("Depot", f"{depot.name} (Vanecroft)"), ("Your rigs here", str(mine))]
        rows += [(label, value) for label, value in b.facts]
        for label, value in rows:
            if y > rect.bottom - c.px(80):
                break
            c.text(label, (x, y), 14, UI["text_dim"], "condensed")
            c.text(value, (right, y), 14, UI["text"], "medium", align="right", max_width=rect.width - c.px(190))
            y += c.px(21)
        if y < rect.bottom - c.px(60):
            lines = c.wrap(b.surface, rect.width - c.px(52), 14)
            for line in lines[:3]:
                c.text(line, (x, y + c.px(6)), 14, UI["text_dim"])
                y += c.px(19)
        if self.status:
            c.text(self.status, (rect.centerx, rect.bottom - c.px(34)), 15, self.status_color, "medium",
                   align="center", max_width=rect.width - c.px(30))

    # The star chart ------------------------------------------------------------------------------------------
    def _chart(self, c: Canvas, session: Any) -> None:
        """The systems by galactic longitude (0 towards the galactic centre, up) and log distance from the Sun."""
        w = c.width - c.px(PANEL_WIDTH + 60)
        cx, cy = c.px(30) + w / 2, c.height / 2 + c.px(20)
        radius = min(w, c.height - c.px(180)) * 0.46
        c.text("STAR CHART · MILKY WAY", (c.px(40), c.px(30)), 30, UI["title"], "display")
        c.text(f"GALACTIC LONGITUDE · LOG DISTANCE FROM THE SUN · {key_for(self.app, 'ui_left')} THIS SYSTEM",
               (c.px(40), c.px(68)), 14, UI["text_dim"], "condensed")
        for ly in (1.0, 10.0, 100.0, 1000.0):
            k = (math.log10(ly) - STAR_LOG[0]) / (STAR_LOG[1] - STAR_LOG[0])
            rr = max(0.0, min(1.0, k)) * radius
            c.circle((cx, cy), rr, (60, 70, 100), width=1, alpha=120)
            c.text(f"{ly:,.0f} LY", (cx + rr * 0.7071 + c.px(6), cy + rr * 0.7071), 11, (110, 120, 150), "condensed")
        c.text("GALACTIC CENTRE ↑", (cx, cy - radius - c.px(24)), 12, (130, 120, 170), "condensed", align="center")
        for i, sid in enumerate(self.system_ids):
            sys = systems.SYSTEMS[sid]
            if sid == "sol":
                x, y = cx, cy
            else:
                gal = astro.equatorial_to_galactic(sys.position_pc)
                lon = math.atan2(gal[1], gal[0])
                ly = max(1.0, sys.dist_pc * 3.26156)
                k = (math.log10(ly) - STAR_LOG[0]) / (STAR_LOG[1] - STAR_LOG[0])
                rr = max(0.04, min(1.0, k)) * radius
                x, y = cx - math.sin(lon) * rr, cy - math.cos(lon) * rr
            first = BY_ID[sys.bodies[0]]
            colour = body_colour(first) if first.kind != "black hole" or len(sys.bodies) < 2 else body_colour(first)
            size = c.px(6)
            c.circle((x, y), size, colour)
            if i == self.system_index:
                c.circle((x, y), size + c.px(7), UI["accent"], width=max(1, c.px(2)))
            if sid == session.system:
                c.text("YOU", (x + size + c.px(4), y - size - c.px(12)), 11, UI["good"], "bold")
            if sid == session.destination:
                c.circle((x, y), size + c.px(12), UI["good"], width=max(1, c.px(1)))
            c.text(sys.name.upper(), (x, y + size + c.px(5)), 11, colour, "medium", align="center", shadow=True)

    def _stars_panel(self, c: Canvas, session: Any) -> None:
        from starbound_remastered.sim.sol.session import voyage_fuel, voyage_seconds

        rect = pygame.Rect(c.width - c.px(PANEL_WIDTH + 30), c.px(30), c.px(PANEL_WIDTH), c.height - c.px(130))
        c.panel(rect, alpha=210, glow=True)
        x, right = rect.x + c.px(26), rect.right - c.px(26)
        y = rect.y + c.px(22)
        c.text("STAR SYSTEMS", (x, y), 13, UI["text_dim"], "bold")
        y += c.px(24)
        for i, sid in enumerate(self.system_ids):
            sys = systems.SYSTEMS[sid]
            d = systems.distance_between(session.system, sid)
            if i == self.system_index:
                c.fill_rect(pygame.Rect(rect.x + c.px(10), y - c.px(3), rect.width - c.px(20), c.px(22)),
                            UI["accent"], 40, radius=4)
            label = sys.name + ("  (HERE)" if sid == session.system else "  (DESTINATION)" if sid == session.destination
                                else "")
            c.text(label, (x, y), 14, UI["text"], "medium")
            c.text("-" if sid == session.system else f"{d / LIGHT_YEAR:,.1f} ly", (right, y), 14, UI["text_dim"],
                   "condensed", align="right")
            y += c.px(22)
        y += c.px(12)
        sys = systems.SYSTEMS[self.system_ids[self.system_index]]
        c.text(sys.name, (x, y), 24, UI["title"], "display", max_width=rect.width - c.px(52))
        y += c.px(34)
        d = systems.distance_between(session.system, sys.id)
        rows = [("Kind", sys.kind.title()), ("From the Sun", f"{sys.dist_pc * 3.26156:,.1f} ly ({sys.dist_pc:,.2f} pc)")]
        if sys.id != session.system:
            rows += [("From here", f"{d / LIGHT_YEAR:,.2f} ly"), ("Drive time", duration(voyage_seconds(d) + 6.0)),
                     ("Drive fuel", f"{voyage_fuel(d):.1f}")]
        rows.append(("Bodies", ", ".join(BY_ID[b].name for b in sys.bodies)))
        for label, value in rows:
            if y > rect.bottom - c.px(110):
                break
            c.text(label, (x, y), 14, UI["text_dim"], "condensed")
            c.text(value, (right, y), 14, UI["text"], "medium", align="right", max_width=rect.width - c.px(180))
            y += c.px(21)
        for line in c.wrap(sys.blurb, rect.width - c.px(52), 14)[:4]:
            if y > rect.bottom - c.px(60):
                break
            c.text(line, (x, y + c.px(6)), 14, UI["text_dim"])
            y += c.px(19)
        c.text("FASTER-THAN-LIGHT TRAVEL IS GAMEPLAY: THE PHYSICS STOPS AT THE DRIVE", (rect.centerx, rect.bottom - c.px(56)),
               11, UI["text_dim"], "condensed", align="center")
        if self.status:
            c.text(self.status, (rect.centerx, rect.bottom - c.px(34)), 15, self.status_color, "medium",
                   align="center", max_width=rect.width - c.px(30))

    def _hints(self, c: Canvas) -> None:
        from starbound_remastered.scenes.common import footer_hint

        app = self.app
        if self.tab == "stars":
            footer_hint(c, [("↑↓", "Pick"), (key_for(app, "ui_confirm"), "Set destination"),
                            (key_for(app, "jump"), "Engage the drive"), ("←→", "This system"),
                            (key_for(app, "map"), "Close")])
            return
        footer_hint(c, [("↑↓", "Pick"), ("Click", "Pick"), ("B", "Next mining site"), (key_for(app, "warp"), "Warp there"),
                        (key_for(app, "jump"), "Interstellar drive" if self.session.destination else "Jump home"),
                        ("←→", "Star chart"), (key_for(app, "map"), "Close")])
