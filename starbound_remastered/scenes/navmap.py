"""The navigation map (SH-017): a rotatable 3D chart of the galaxy at four zoom levels, and star-system maps.

Opened with M in flight; the flight is paused while it is open. The rules are the original's: the
cursor picks a charted star, a discovered point of interest or a point in deep space; Enter makes it
the destination, Space adds it to the route. The chart is new: the galaxy is a glowing 3D cloud with
the charted stars in it, seen through an orbit camera the player turns and zooms.

Keys (fixed, like a menu's):

* Arrows / WASD: move the cursor (galaxy views; relative to the camera), pick a body (system view)
* Z / X (also + / -, Page Up / Page Down, mouse wheel): zoom in / out
* Q / E: turn the view; R / T: tilt it (or drag with the left mouse button)
* Tab: the selected (or current) star system's map, and back
* Enter: make the selection the destination (replaces the route)
* Space: add the selection to the route as a waypoint
* Backspace: remove the last waypoint; C: clear the route
* F: centre on the ship
* M or Esc: close

Mouse: click a star or a body to select it, drag with the right button to pan.
"""

from __future__ import annotations

import math
import zlib
from typing import Any

import pygame
from pygame.math import Vector2

from starbound_remastered.core.scene import Scene
from starbound_remastered.gfx import mathx, meshes
from starbound_remastered.gfx.camera import FrameView
from starbound_remastered.gfx.starmap import (
    MapCamera,
    flat_ring,
    galaxy_cloud,
    ray_to_plane,
    segment,
    world_size,
)
from starbound_remastered.sim.navigation import (
    MAX_WAYPOINTS,
    POI_STANDOFF,
    SECTOR_SIZE,
    SystemSummary,
    Waypoint,
    plan_route,
    sector_coords_of,
)
from starbound_remastered.sim import mining_sites
from starbound_remastered.sim.universe.objects import STAR_CLASS_BY_CODE
from starbound_remastered.sim.universe.starsystem import contents_of, rotation_angle
from starbound_remastered.ui.canvas import Canvas, ease_out
from starbound_remastered.ui.theme import PALETTE, UI, Color, lerp_color, linear

#: The original chart's geometry (at its 640x360 resolution): the rules for picking and cursor speed use it.
VIEW = pygame.Rect(8, 22, 430, 314)
LEVELS: tuple[float | None, ...] = (None, 4.0, 12.0, 40.0)  # px per sector; None: fit the galaxy
LEVEL_NAMES = ("GALAXY", "REGION", "LOCAL", "SECTOR")
CURSOR_SPEED = 160.0  # original screen px per second
PICK_RADIUS = 9  # original screen px
CHART_BUDGET_MS = 6.0
PLANET_COLORS = {"gaseous": "amber", "rocky": "clay", "desert": "gold", "oceanic": "sky", "volcanic": "red",
                 "frozen": "ice"}
ZOOM_IN = (pygame.K_z, pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS, pygame.K_PAGEUP)
ZOOM_OUT = (pygame.K_x, pygame.K_MINUS, pygame.K_KP_MINUS, pygame.K_PAGEDOWN)
#: The miner update: belts, fields and Vanecroft depots in the company's amber.
AMBER = (246, 168, 40)

MAP_KEY_SOUNDS = {pygame.K_RETURN: "ui_select", pygame.K_KP_ENTER: "ui_select", pygame.K_SPACE: "ui_select",
                  pygame.K_BACKSPACE: "ui_back", pygame.K_c: "ui_back", pygame.K_m: "ui_back",
                  pygame.K_ESCAPE: "ui_back"}
ROTATE_KEYS = {pygame.K_q: (1, 0), pygame.K_e: (-1, 0), pygame.K_r: (0, 1), pygame.K_t: (0, -1)}

# Presentation ------------------------------------------------------------------------------------------------
LEVEL_DISTANCE = (None, 100.0, 33.0, 11.0)  # camera distance in sectors (level 0: fit the galaxy)
CLOUD_GAIN = (0.16, 0.11, 0.04, 0.018)
STAR_PIXELS = (4.0, 5.0, 7.0, 9.0)
TURN_STEP = math.pi / 8
TILT_STEP = math.radians(10)
TURN_SPEED = 1.6  # rad/s while a turn key is held
DRAG_TURN = 0.006  # rad per pixel of mouse drag
CLICK_SLOP = 6  # px: a press that moves less is a click
SYSTEM_RADIUS = 60.0  # map units: the system view's extent
SYSTEM_DISTANCE = 165.0
PANEL_WIDTH = 460
ORCHID = PALETTE["orchid"]


def _clock(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds // 60}M {seconds % 60:02d}S" if seconds < 3600 else f"{seconds // 3600}H {seconds // 60 % 60:02d}M"


def _held(key: int) -> bool:
    try:
        return bool(pygame.key.get_pressed()[key])
    except (pygame.error, IndexError):
        return False


def star_seed(nav, summary) -> int:  # type: ignore[no-untyped-def]
    """The seed a charted system's star is drawn from: the system's own, so the map shows the star that flight
    does and the same one every time the game is started (a summary carries no seed, and Python's ``hash`` of
    its id changes with every process)."""
    system = nav.find_system(summary.id)
    return system.seed if system is not None else zlib.crc32(summary.id.encode())


class NavMapScene(Scene):
    overlay = False  # it covers the screen with its own 3D chart; the flight is paused underneath

    def __init__(self, app, gameplay) -> None:  # type: ignore[no-untyped-def]
        super().__init__(app)
        self.gameplay = gameplay
        self.world = gameplay.world
        self.nav = self.world.nav
        self.chart = galaxy_cloud(self.world.galaxy, self.world.civs)
        self.chart.step(30.0)
        ship = self.ship_galactic
        self.cursor = Vector2(ship.x / SECTOR_SIZE, ship.y / SECTOR_SIZE)  # in sectors
        self.level = 2
        self.system = None  # the StarSystem shown in the system view, or None for the galaxy views
        self.body_index = 0
        self.time = 0.0
        self.status = ""
        self.status_color: Color = UI["text"]
        self.camera = MapCamera()
        self.system_zoom = 1.0
        self._sync_camera()
        self.camera.snap()
        self.camera.distance *= 1.6  # a short swoop in as the map opens
        self.view: FrameView | None = None  # the last frame's camera (mouse picking)
        self._body_screens: list[tuple[object, tuple[float, float]]] = []  # system view: where each body was drawn
        self._press: tuple[int, tuple[int, int], bool] | None = None  # (button, where, dragged)
        self._held_turn = 0.0
        self._mining_index = 0
        self._shift = 0.0

    # Geometry ----------------------------------------------------------------------------------------
    @property
    def scale(self) -> float:
        """Original px per sector at this zoom (the rules for picking and cursor speed use it)."""
        level = LEVELS[self.level]
        return level if level is not None else min(VIEW.w, VIEW.h) / self.chart.size

    @property
    def centre(self) -> Vector2:
        """The sector position the camera looks at: the galaxy's centre when it fits, else the cursor."""
        return Vector2(0, 0) if LEVELS[self.level] is None else self.cursor

    def visible_sectors(self) -> tuple[int, int, int, int]:
        """The square of sectors the camera can see (generously: the view turns and tilts)."""
        reach = self.chart.reach
        if LEVELS[self.level] is None:
            return -reach, -reach, reach, reach
        half = min(reach, self.camera.distance * 1.8)
        c = self.centre
        return (math.floor(c.x - half), math.floor(c.y - half), math.floor(c.x + half), math.floor(c.y + half))

    def _sync_camera(self) -> None:
        cam = self.camera
        if self.system is not None:
            cam.target_goal = (0.0, 0.0, 0.0)
            cam.distance_goal = SYSTEM_DISTANCE * self.system_zoom
            return
        c = self.centre
        cam.target_goal = (c.x, 0.0, c.y)
        level = LEVEL_DISTANCE[self.level]
        cam.distance_goal = level if level is not None else self.chart.reach * 2.15

    # Selection ---------------------------------------------------------------------------------------
    def picked_system(self) -> SystemSummary | None:
        """The charted system under the cursor, if any."""
        best, best_d = None, PICK_RADIUS / self.scale
        cx, cy = math.floor(self.cursor.x), math.floor(self.cursor.y)
        reach = max(1, math.ceil(best_d))
        for system in self.nav.charted_systems(cx - reach, cy - reach, cx + reach, cy + reach):
            d = math.hypot(system.x / SECTOR_SIZE - self.cursor.x, system.y / SECTOR_SIZE - self.cursor.y)
            if d <= best_d:
                best, best_d = system, d
        return best

    def picked_poi(self):  # type: ignore[no-untyped-def]
        """A discovered point of interest under the cursor (at the closest zoom only)."""
        if self.level < 3:
            return None
        journal = self.world.journal
        cx, cy = math.floor(self.cursor.x), math.floor(self.cursor.y)
        reach = PICK_RADIUS / self.scale
        for sy in range(cy - 1, cy + 2):
            for sx in range(cx - 1, cx + 2):
                if (sx, sy) not in self.nav.charted:
                    continue
                for poi in self.nav.sector(sx, sy).pois:
                    g = poi.galactic
                    d = math.hypot(g.x / SECTOR_SIZE - self.cursor.x, g.y / SECTOR_SIZE - self.cursor.y)
                    if journal.knows(poi.id) and d <= reach:
                        return poi
        return None

    @property
    def ship_galactic(self) -> Vector2:
        """The ship on the galaxy chart (galactic metres; the flight keeps it in local ones)."""
        return self.world.galactic(self.world.ship.pos)

    def system_bodies(self) -> list[tuple[str, object, str]]:
        """(kind, object, label) for everything in the system view: the star, planets, moons, stations."""
        system = self.system
        contents = contents_of(system)
        bodies: list[tuple[str, object, str]] = [("system", system, system.name.upper())]
        for planet in contents.planets:
            bodies.append(("world", planet, planet.name.upper()))
            bodies += [("world", moon, moon.name.upper()) for moon in planet.moons]
        bodies += [("station", st, st.name.upper()) for st in contents.stations]
        bodies += [("field", f, f.name.upper()) for f in contents.fields()]
        return bodies

    def selection(self) -> tuple[Waypoint, list[tuple[str, Color]]]:
        """The waypoint the cursor (or the system view's pick) stands for, with lines describing it."""
        nav, world = self.nav, self.world
        if self.system is not None:
            kind, body, label = self.system_bodies()[self.body_index]
            if kind == "system":
                info = self.system.star.info
                return nav.system_waypoint(self.system), [(label, UI["title"]), (info.label.upper(), UI["text"])]
            waypoint = nav.body_waypoint(self.system, body.id, body.name, kind)
            if kind == "station" and body.kind == "mining_depot":
                rigs = sum(1 for r in world.rigs.rigs if r.system_id == self.system.id)
                return waypoint, [(label, UI["title"]), ("VANECROFT MINING DEPOT", AMBER),
                                  ("SELLS RIGS · BUYS ORE · ORE CONTRACTS", UI["text_dim"]),
                                  (f"{rigs} OF YOUR RIGS IN THIS BELT" if rigs else "ENTER SETS COURSE, V WARPS THERE",
                                   UI["good"] if rigs else UI["text_dim"])]
            if kind == "station":
                return waypoint, [(label, UI["title"]), (body.label.upper() + " STATION", UI["text"])]
            if kind == "field":
                belt = next(b for b in contents_of(self.system).belts if b.id == body.belt_id)
                left = sum(1 for i, rock in enumerate(belt.rocks) if i % len(belt.fields) == body.index
                           and rock.id not in world.mining.destroyed)
                rigs = sum(1 for r in world.rigs.rigs if r.field_id == body.id)
                return waypoint, [(label, UI["title"]), ("ASTEROID FIELD · MINING SITE", AMBER),
                                  (f"{left} ROCKS · {rigs} OF YOUR RIGS", UI["text"]),
                                  ("ENTER SETS COURSE, V WARPS THERE", UI["text_dim"])]
            profile = body.profile
            lines = [(label, UI["title"])]
            if profile is not None:
                lines.append((f"{profile.type_label.upper()} {'MOON' if body.parent else 'PLANET'}", UI["text"]))
                if world.journal.knows(body.id):
                    lines.append((f"{profile.temperature_c:+d}C  {profile.gravity:.1f}G", UI["text_dim"]))
                else:
                    lines.append(("NOT SCANNED YET", UI["text_dim"]))
            return waypoint, lines
        summary = self.picked_system()
        if summary is not None:
            system = nav.find_system(summary.id)
            if system is not None:
                info = system.star.info
                visited = world.journal.knows(system.id)
                contents = contents_of(system)
                lines = [(summary.name.upper(), UI["title"]), (info.label.upper(), UI["text"]),
                         (f"{len(contents.planets)} PLANETS  {len(contents.civil_stations)} STATIONS", UI["text_dim"])]
                if contents.belts:
                    lines.append((f"ASTEROID BELT · VANECROFT DEPOT · {sum(len(b.fields) for b in contents.belts)} "
                                  "FIELDS", AMBER))
                lines.append(("VISITED" if visited else "NOT VISITED", UI["good"] if visited else UI["text_dim"]))
                return nav.system_waypoint(system), lines
        poi = self.picked_poi()
        if poi is not None:
            return (Waypoint(poi.id, poi.name, "poi", poi.galactic.x, poi.galactic.y, poi.radius + POI_STANDOFF),
                    [(poi.name.upper(), UI["title"]), (poi.label.upper(), UI["text"])])
        x, y = self.cursor.x * SECTOR_SIZE, self.cursor.y * SECTOR_SIZE
        return nav.point_waypoint(x, y), [("DEEP SPACE", UI["title"]), ("A POINT ON THE MAP", UI["text_dim"])]

    # Input -------------------------------------------------------------------------------------------
    def handle_event(self, event: pygame.event.Event) -> bool:
        if event.type != pygame.KEYDOWN:  # typed text (TEXTINPUT) also arrives here, and has no key
            return False
        handled = self._handle_key(event.key)
        if handled:
            self.app.audio.play(MAP_KEY_SOUNDS.get(event.key, "ui_move"))
        return handled

    def _handle_key(self, key: int) -> bool:
        if key in (pygame.K_m, pygame.K_ESCAPE):
            self.app.scenes.pop()
        elif key in ZOOM_IN and self.system is None:
            self.zoom(1)
        elif key in ZOOM_OUT and self.system is None:
            self.zoom(-1)
        elif key in ROTATE_KEYS:
            turn, tilt = ROTATE_KEYS[key]
            self.camera.rotate(turn * TURN_STEP, tilt * TILT_STEP)
            self._held_turn = 0.0
        elif key == pygame.K_TAB:
            self.toggle_system_view()
        elif key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            self.set_destination()
        elif key == pygame.K_SPACE:
            self.add_waypoint()
        elif key == pygame.K_BACKSPACE:
            self.undo_waypoint()
        elif key == pygame.K_c:
            self.clear_route()
        elif key == pygame.K_f:
            self.centre_on_ship()
        elif key == pygame.K_g:
            self.toggle_sol_course()
        elif key == pygame.K_b:
            self.next_mining_site()
        else:
            return False
        return True

    def handle_action(self, action: str) -> None:
        if self.system is None:
            return  # galaxy views move the cursor while keys are held (update)
        count = len(self.system_bodies())
        if action in ("ui_up", "ui_down"):
            self.app.audio.play("ui_move")
        if action == "ui_up":
            self.body_index = (self.body_index - 1) % count
        elif action == "ui_down":
            self.body_index = (self.body_index + 1) % count

    # Mouse ---------------------------------------------------------------------------------------------
    def handle_mouse(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.MOUSEWHEEL:
            if self.system is None:
                before = self.level
                self.zoom(1 if event.y > 0 else -1)
                if self.level != before:
                    self.app.audio.play("ui_move")
            else:
                self.system_zoom = max(0.35, min(2.5, self.system_zoom * (0.85 if event.y > 0 else 1.18)))
            return True
        if event.type == pygame.MOUSEBUTTONDOWN and event.button in (1, 3):
            self._press = (event.button, event.pos, False)
            return True
        if event.type == pygame.MOUSEMOTION and self._press is not None:
            button, start, dragged = self._press
            if not dragged and math.dist(event.pos, start) < CLICK_SLOP:
                return True
            self._press = (button, start, True)
            dx, dy = event.rel
            if button == 1:
                self.camera.rotate(-dx * DRAG_TURN, dy * DRAG_TURN)
            else:
                self.drag_map(dx, dy)
            return True
        if event.type == pygame.MOUSEBUTTONUP and self._press is not None and event.button == self._press[0]:
            button, _, dragged = self._press
            self._press = None
            if not dragged and button == 1 and not self._over_panel(event.pos):
                self.click_map(event.pos)
            return True
        return False

    def _over_panel(self, pos: tuple[int, int]) -> bool:
        canvas = self.app.canvas
        return canvas is not None and self.panel_rect(canvas).collidepoint(pos)

    def click_map(self, pos: tuple[float, float]) -> None:
        """Click a star (or a body in the system view) to select it; deep space moves the cursor there."""
        view = self.view
        if view is None:
            return
        canvas = self.app.canvas
        snap = (canvas.px(26) if canvas is not None else 26)
        if self.system is not None:
            best, best_d = None, float(snap)
            for body, (sx, sy) in self._body_screens:
                d = math.hypot(sx - pos[0], sy - pos[1])
                if d <= best_d:
                    best, best_d = body, d
            if best is None:
                return
            for i, (_, body, _) in enumerate(self.system_bodies()):
                if body is best:
                    self.body_index = i
                    self.app.audio.play("ui_move")
            return
        point = ray_to_plane(view, *pos, shift=self._shift)
        if point is None:
            return
        reach = max(1, math.ceil(world_size(view, (point[0], 0.0, point[1]), snap)))
        best, best_d = None, float(snap)
        cx, cy = math.floor(point[0]), math.floor(point[1])
        for system in self.nav.charted_systems(cx - reach, cy - reach, cx + reach, cy + reach):
            p = view.project((system.x / SECTOR_SIZE, 0.0, system.y / SECTOR_SIZE))
            if p is None:
                continue
            d = math.hypot(p[0] - pos[0], p[1] - pos[1])
            if d <= best_d:
                best, best_d = system, d
        target = Vector2(point) if best is None else Vector2(best.x / SECTOR_SIZE, best.y / SECTOR_SIZE)
        self._move_cursor(target)
        self.app.audio.play("ui_move")

    def drag_map(self, dx: float, dy: float) -> None:
        """Right-drag: zoomed in, the map follows the mouse; the whole-galaxy view is fixed, so the cursor does."""
        if self.system is not None or self.view is None:
            return
        cam = self.camera
        k = 1.0 / max(1e-6, self.view.pixels_per_unit(cam.target))
        (rx, rz), (ux, uz) = cam.planar_axes()
        dy_plane = dy / max(0.3, math.sin(cam.pitch))
        delta = Vector2(rx * dx - ux * dy_plane, rz * dx - uz * dy_plane) * k
        self._move_cursor(self.cursor + delta if LEVELS[self.level] is None else self.cursor - delta)

    def _move_cursor(self, point: Vector2) -> None:
        limit = self.chart.reach
        self.cursor.update(max(-limit, min(limit, point.x)), max(-limit, min(limit, point.y)))

    # Commands ------------------------------------------------------------------------------------------
    def zoom(self, step: int) -> None:
        self.level = max(0, min(len(LEVELS) - 1, self.level + step))

    def set_destination(self) -> None:
        waypoint, _ = self.selection()
        self.world.sol_course = False
        self.nav.set_destination(waypoint)
        self.say(f"DESTINATION: {waypoint.name.upper()}", UI["good"])

    def add_waypoint(self) -> None:
        waypoint, _ = self.selection()
        try:
            self.nav.add_waypoint(waypoint)
            self.world.sol_course = False
            self.say(f"WAYPOINT {len(self.nav.route)}: {waypoint.name.upper()}", UI["good"])
        except ValueError as error:
            self.say(str(error).upper(), UI["warning"])

    def undo_waypoint(self) -> None:
        removed = self.nav.remove_last()
        self.say(f"REMOVED {removed.name.upper()}" if removed else "THE ROUTE IS EMPTY", UI["text"])

    def clear_route(self) -> None:
        self.nav.clear()
        self.say("ROUTE CLEARED", UI["text"])

    def toggle_sol_course(self) -> None:
        """Set (or drop) the course for the intergalactic jump to Sol, in the Milky Way."""
        from starbound_remastered.sim.sol.session import INTERGALACTIC_FUEL
        from starbound_remastered.ui.hud import key_for

        world = self.world
        if not world.sol_allowed:
            self.say("SOL IS SINGLE-PLAYER ONLY", UI["warning"])
            return
        world.sol_course = not world.sol_course
        if world.sol_course:
            self.say(f"COURSE: SOL, MILKY WAY - INTERGALACTIC JUMP ({INTERGALACTIC_FUEL:.0f} FUEL), "
                     f"{key_for(self.app, 'jump')} TO JUMP", UI["good"])
        else:
            self.say("SOL COURSE DROPPED", UI["text"])

    def centre_on_ship(self) -> None:
        ship = self.ship_galactic
        self.cursor.update(ship.x / SECTOR_SIZE, ship.y / SECTOR_SIZE)

    def close(self) -> None:
        self.app.scenes.pop()

    def toggle_system_view(self) -> None:
        if self.system is not None:
            self.system = None
            self._sync_camera()
            return
        summary = self.picked_system()
        system = self.nav.find_system(summary.id) if summary is not None else self.world.current_system()
        if system is None:
            self.say("NO STAR SYSTEM SELECTED", UI["warning"])
            return
        self.system, self.body_index = system, 0
        self.cursor.update(system.galactic.x / SECTOR_SIZE, system.galactic.y / SECTOR_SIZE)
        self.system_zoom = 1.0
        self._sync_camera()
        self.camera.snap()
        self.camera.distance *= 2.2  # fly in to the system

    def mining_sites(self) -> list:
        """Charted star systems with an asteroid belt (and a Vanecroft depot), nearest the ship first."""
        return mining_sites.charted_belt_systems(self.nav, self.ship_galactic)

    def next_mining_site(self) -> None:
        """B: open the next nearest system with a belt, its Vanecroft depot picked (Enter sets the course)."""
        sites = self.mining_sites()
        if not sites:
            self.say("NO CHARTED ASTEROID BELTS NEARBY - EXPLORE TO CHART MORE", UI["warning"])
            return
        if self.system is not None and self.system in sites:
            self._mining_index = (sites.index(self.system) + 1) % len(sites)
        else:
            self._mining_index = 0
        system = sites[self._mining_index]
        self.system = system
        bodies = self.system_bodies()
        self.body_index = next((i for i, (kind, body, _) in enumerate(bodies)
                                if kind == "station" and body.kind == "mining_depot"), 0)
        self.cursor.update(system.galactic.x / SECTOR_SIZE, system.galactic.y / SECTOR_SIZE)
        self.system_zoom = 1.0
        self._sync_camera()
        self.camera.snap()
        self.camera.distance *= 2.2
        d = self.ship_galactic.distance_to(system.galactic) / SECTOR_SIZE
        self.say(f"SITE {self._mining_index + 1}/{len(sites)} · {system.name.upper()} · {d:.1f} SECTORS", AMBER)

    def say(self, text: str, color: Color) -> None:
        self.status, self.status_color = text, color

    def update(self, dt: float) -> None:
        self.time += dt
        if not self.chart.done:
            self.chart.step(CHART_BUDGET_MS)
        self._turn_held(dt)
        self._sync_camera()
        self.camera.step(dt)
        if self.system is not None or self.app.input is None:
            return
        held = self.app.input.held_actions()
        mx = ("ui_right" in held) - ("ui_left" in held)
        my = ("ui_down" in held) - ("ui_up" in held)
        if mx or my:
            (rx, rz), (ux, uz) = self.camera.planar_axes()
            move = Vector2(rx * mx - ux * my, rz * mx - uz * my)
            if move.length_squared():
                self._move_cursor(self.cursor + move.normalize() * CURSOR_SPEED * dt / self.scale)

    def _turn_held(self, dt: float) -> None:
        """Keep turning while a turn key stays held (after the first press's step)."""
        if self.app.window is None or self.app.headless:
            return
        turn = sum(t for key, (t, _) in ROTATE_KEYS.items() if t and _held(key))
        tilt = sum(t for key, (_, t) in ROTATE_KEYS.items() if t and _held(key))
        if not (turn or tilt):
            self._held_turn = 0.0
            return
        self._held_turn += dt
        if self._held_turn > 0.25:
            self.camera.rotate(turn * TURN_SPEED * dt, tilt * TURN_SPEED * 0.5 * dt)

    # Rendering ---------------------------------------------------------------------------------------
    def render(self, frame: Any, alpha: float) -> None:
        c = frame.ui
        self._shift = -c.px(PANEL_WIDTH + 72) / max(1, c.width)  # centre the chart left of the panel
        view = self.camera.view(frame.size, self._shift)
        self.view = view
        r = frame.r
        if self.system is not None:
            positions = self._system_positions()
            if r is not None:
                self._draw_system_3d(r, view, frame.time, positions)
            self._system_labels(c, view, positions)
        else:
            systems = self.nav.charted_systems(*self.visible_sectors())
            picked = self.picked_system()
            if r is not None:
                self._draw_galaxy_3d(r, view, frame.time, systems, picked)
            self._galaxy_labels(c, view, systems, picked)
        self._draw_header(c)
        self._draw_panel(c)
        self._draw_hints(c)

    # 3D: the galaxy -------------------------------------------------------------------------------------
    def _draw_galaxy_3d(self, r: Any, view: FrameView, t: float, systems: list[SystemSummary],
                        picked: SystemSummary | None) -> None:
        world, nav, cam = self.world, self.nav, self.camera
        level = self.level
        r.begin(view, t)
        r.sky(view, world.seed, ("indigo", "violet"), 0.55, 0.7)
        # The galaxy: its density as a cloud, a faint rim and a bright core.
        focus = (cam.target[0], cam.target[2])
        radius = self.chart.reach * 1.5 if level == 0 else min(self.chart.reach * 1.5, cam.distance * 3.2)
        self.chart.draw(r, view, focus, radius, CLOUD_GAIN[level])
        if level <= 1:
            r.glow((0.0, 0.0, 0.0), world.galaxy.radius * 0.22, linear("pale_yellow"), 0.25)
            flat_ring(r, view, (0.0, 0.0, 0.0), float(world.galaxy.radius), 1.5, linear("slate"), 0.12)
        # Sector grid: every sector up close, every fifth at the local zoom.
        if level >= 2:
            sx0, sy0, sx1, sy1 = self.visible_sectors()
            every = 1 if level == 3 else 5
            grid = linear(UI["border"], 0.55)
            for gx in range(sx0 - sx0 % every, sx1 + 2, every):
                segment(r, view, (gx, 0.0, sy0), (gx, 0.0, sy1 + 1), 1.2, grid, 0.5)
            for gy in range(sy0 - sy0 % every, sy1 + 2, every):
                segment(r, view, (sx0, 0.0, gy), (sx1 + 1, 0.0, gy), 1.2, grid, 0.5)
        # Sensor range.
        ship = world.ship
        g = self.ship_galactic
        sp = (g.x / SECTOR_SIZE, 0.0, g.y / SECTOR_SIZE)
        sensor = nav.sensor_radius(world.scan_range_factor)
        if sensor * view.pixels_per_unit(sp) > 6:
            flat_ring(r, view, sp, sensor, 2.0, linear(UI["border"]), 0.35)
        # Charted systems.
        px = STAR_PIXELS[level]
        for system in systems:
            p = (system.x / SECTOR_SIZE, 0.0, system.y / SECTOR_SIZE)
            if not view.in_view(p, 1.0):
                continue
            star = STAR_CLASS_BY_CODE[system.star_class]
            size = world_size(view, p, px)
            r.glow(p, size, linear(lerp_color(PALETTE[star.color], PALETTE["white"], 0.35)), 2.6)
            r.glow(p, size * 3.2, linear(star.glow), 0.35)
        # Systems with an asteroid belt and a Vanecroft depot: an amber ring, at the closer zooms.
        if level >= 2:
            for system in systems:
                p = (system.x / SECTOR_SIZE, 0.0, system.y / SECTOR_SIZE)
                if view.in_view(p, 1.0):
                    found = nav.find_system(system.id)
                    if found is not None and mining_sites.has_belt(found):
                        flat_ring(r, view, p, world_size(view, p, px * 2.4), 1.6, linear(AMBER), 0.7)
        if picked is not None:
            p = (picked.x / SECTOR_SIZE, 0.0, picked.y / SECTOR_SIZE)
            star = STAR_CLASS_BY_CODE[picked.star_class]
            r.star(p, world_size(view, p, 9.0), star.color, star.glow, star_seed(nav, picked))
        # Discovered points of interest, up close.
        if level == 3:
            sx0, sy0, sx1, sy1 = self.visible_sectors()
            for sx, sy in nav.charted:
                if sx0 <= sx <= sx1 and sy0 <= sy <= sy1:
                    for poi in nav.sector(sx, sy).pois:
                        if world.journal.knows(poi.id):
                            p = (poi.galactic.x / SECTOR_SIZE, 0.0, poi.galactic.y / SECTOR_SIZE)
                            r.glow(p, world_size(view, p, 7.0), linear(ORCHID), 2.0)
        # Home.
        if world.home is not None:
            p = (world.home.galactic.x / SECTOR_SIZE, 0.0, world.home.galactic.y / SECTOR_SIZE)
            flat_ring(r, view, p, world_size(view, p, 14.0), 2.0, linear(UI["good"]), 0.9)
        self._draw_route_3d(r, view)
        self._draw_ship_3d(r, view, sp, ship.angle)
        # Cursor.
        p = (self.cursor.x, 0.0, self.cursor.y)
        pulse = 0.5 + 0.5 * math.sin(self.time * 5.0)
        ring = world_size(view, p, 22.0 + 4.0 * pulse)
        flat_ring(r, view, p, ring, 2.5, linear(lerp_color(UI["highlight"], UI["accent"], pulse)), 0.95)
        segment(r, view, p, (p[0], ring * 2.2, p[2]), 1.5, linear(UI["highlight"]), 0.8)
        r.finish()

    def _draw_route_3d(self, r: Any, view: FrameView) -> None:
        ship = self.ship_galactic
        lift = 0.0
        points = [(ship.x / SECTOR_SIZE, lift, ship.y / SECTOR_SIZE)]
        points += [(w.x / SECTOR_SIZE, lift, w.y / SECTOR_SIZE) for w in self.nav.route]
        color = linear(ORCHID)
        for a, b in zip(points, points[1:]):
            segment(r, view, a, b, 5.0, color, 1.1)
            segment(r, view, a, b, 1.5, linear("white"), 0.9)
        for p in points[1:]:
            r.glow(p, world_size(view, p, 10.0), color, 2.0)

    def _draw_ship_3d(self, r: Any, view: FrameView, p: tuple[float, float, float], angle: float) -> None:
        size = world_size(view, p, 34.0) / 18.0
        r.glow(p, size * 12.0, linear("cyan"), 0.6)
        mesh = r.player_ship()
        r.model(mesh, mathx.model(p[0], p[1] + size * 2.0, p[2], yaw=mathx.heading_to_yaw(angle), size=size),
                emissive=linear((110, 210, 255)), emissive_gain=4.0)

    # 3D: a star system ------------------------------------------------------------------------------------
    def _system_scale(self) -> float:
        contents = contents_of(self.system)
        reach = contents.extent + self.system.star.radius
        return SYSTEM_RADIUS / max(reach, 1.0)

    def _display_radius(self, kind: str, body: Any, k: float) -> float:
        if kind == "system":
            return max(2.4, self.system.star.radius * k)
        if kind == "station":
            return 1.1
        if kind == "field":
            return 0.8
        if body.parent is not None:
            return max(0.45, min(1.0, body.radius * k * 3.0))
        return max(1.1, min(2.8, body.radius * k * 3.0))

    def _system_positions(self) -> list[tuple[str, Any, str, tuple[float, float, float], float]]:
        """(kind, body, label, map position, display radius) for every body in the system view.

        Moons and stations around a planet are pushed out so they clear the (enlarged) planet."""
        system, t = self.system, self.world.elapsed
        k = self._system_scale()
        out: list[tuple[str, Any, str, tuple[float, float, float], float]] = []
        placed: dict[int, tuple[tuple[float, float, float], float]] = {}
        children: dict[int, int] = {}
        for kind, body, label in self.system_bodies():
            vis = self._display_radius(kind, body, k)
            if kind == "system":
                p = (0.0, 0.0, 0.0)
            else:
                parent = getattr(body, "parent", None)
                if parent is None or id(parent) not in placed:
                    pos = body.position(system.pos, t)
                    p = ((pos.x - system.pos.x) * k, 0.0, (pos.y - system.pos.y) * k)
                else:
                    (ppos, pvis) = placed[id(parent)]
                    n = children.get(id(parent), 0)
                    children[id(parent)] = n + 1
                    off = body.position(system.pos, t) - parent.position(system.pos, t)
                    length = off.length() * k
                    want = max(length, pvis + vis + 0.8 + n * 0.9)
                    d = off.normalize() if off.length_squared() > 0 else Vector2(1, 0)
                    p = (ppos[0] + d.x * want, 0.0, ppos[2] + d.y * want)
            placed[id(body)] = (p, vis)
            out.append((kind, body, label, p, vis))
        return out

    def _draw_system_3d(self, r: Any, view: FrameView, t: float, positions: list) -> None:
        system, world = self.system, self.world
        contents = contents_of(system)
        k = self._system_scale()
        star = system.star
        r.begin(view, t)
        r.sky(view, world.seed + 7, ("teal_dark", "violet"), 0.7, 0.8)
        star_r = positions[0][4]
        r.star((0.0, 0.0, 0.0), star_r, star.info.color, star.info.glow, system.seed if hasattr(system, "seed") else 0)
        light_col = linear(lerp_color(PALETTE[star.info.color], PALETTE["white"], 0.6), 3.2)
        selected = self.system_bodies()[self.body_index][1]
        origin = mathx.translate(0.0, 0.0, 0.0)
        settled = contents.outpost_worlds()
        for planet in contents.planets:
            mine = planet is selected or any(m is selected for m in planet.moons)
            r.ring(origin, planet.orbit.radius * k, world_size(view, (planet.orbit.radius * k, 0, 0), 2.0) * 0.5,
                   linear(UI["accent"] if mine else UI["border"], 0.7), 0.5 if mine else 0.2)
        for belt in contents.belts:
            mid, half = (belt.inner + belt.outer) / 2 * k, max(0.3, (belt.outer - belt.inner) / 2 * k)
            picked = any(f is selected for f in belt.fields) or any(
                d is selected for d in contents.depots if d.id.startswith(belt.id))
            r.ring(origin, mid, half, linear(AMBER if picked else "umber", 0.8), 0.32 if picked else 0.22)
            r.ring(origin, belt.inner * k, world_size(view, (belt.inner * k, 0, 0), 1.5) * 0.5, linear(AMBER), 0.35)
            r.ring(origin, belt.outer * k, world_size(view, (belt.outer * k, 0, 0), 1.5) * 0.5, linear(AMBER), 0.35)
            for rock in belt.rocks[:500]:
                pos = rock.position(system.pos, world.elapsed)
                q = ((pos.x - system.pos.x) * k, 0.0, (pos.y - system.pos.y) * k)
                r.glow(q, 0.18 + rock.radius * k * 2.0, linear("sand"), 0.8)
        self._body_screens = []
        for kind, body, _, p, vis in positions:
            if kind == "system":
                continue
            d = math.sqrt(p[0] ** 2 + p[2] ** 2) or 1.0
            r.set_light(mathx.normalize((-p[0] / d, 0.45, -p[2] / d)), light_col)
            if kind == "field":
                flat_ring(r, view, p, vis * 1.3, 2.0, linear(AMBER), 0.8)
                r.glow(p, vis * 0.9, linear(AMBER), 0.9)
            elif kind == "station":
                mesh = r.model_mesh(("station", body.kind), lambda kd=body.kind: meshes.station(kd))
                trim = linear(meshes.STATION_TRIMS.get(body.kind, (120, 200, 220)))
                r.model(mesh, mathx.model(*p, yaw=self.time * 0.3 + (body.seed % 100) * 0.06, size=vis), emissive=trim,
                        emissive_gain=2.5, wear=0.2)
                r.glow(p, vis * 1.4, trim, 0.5)
            else:
                profile = body.profile
                if profile is not None:
                    r.planet(profile, body.seed, vis, p, rotation_angle(body, self.world.elapsed),
                             0.25 + (body.seed % 5) * 0.06, lights=body.id in settled)
                else:
                    r.glow(p, vis * 2.0, linear("silver"), 1.5)
            if body is selected:
                pulse = 0.5 + 0.5 * math.sin(self.time * 5.0)
                flat_ring(r, view, p, vis * (1.6 + 0.12 * pulse), 2.5, linear(UI["highlight"]), 0.95)
        if selected is system:
            pulse = 0.5 + 0.5 * math.sin(self.time * 5.0)
            flat_ring(r, view, (0.0, 0.0, 0.0), star_r * (1.5 + 0.08 * pulse), 2.5, linear(UI["highlight"]), 0.95)
        ship = world.ship
        reach = contents.extent + star.radius
        offset = ship.pos - world.local(system.galactic)  # exact, however far out the system lies
        if offset.length() < reach * 1.2:
            p = (offset.x * k, 0.0, offset.y * k)
            r.set_light(mathx.normalize((-0.35, 0.8, -0.45)), (1.3, 1.4, 1.7))
            self._draw_ship_3d(r, view, p, ship.angle)
        r.finish()

    # Labels ------------------------------------------------------------------------------------------------
    def _label(self, c: Canvas, text: str, x: float, y: float, color: Color, placed: list[pygame.Rect],
               force: bool = False, size: float = 15, weight: str = "medium") -> None:
        """A centred label below (x, y), nudged to avoid earlier labels; dropped if there's no room."""
        w, h = c.text_size(text, size, weight)
        base = pygame.Rect(round(x - w / 2), round(y), w, h)
        for dy in (0, h, -2 * h - c.px(8), 2 * h):
            rect = base.move(0, dy)
            if rect.collidelist(placed) == -1:
                break
        else:
            if not force:
                return
            rect = base
        placed.append(rect)
        c.text(text, rect.topleft, size, color, weight, shadow=True)

    def _on_screen(self, c: Canvas, p: tuple[float, float, float] | None) -> bool:
        return p is not None and 0 <= p[0] <= c.width and 0 <= p[1] <= c.height and p[2] < 1.0

    def _galaxy_labels(self, c: Canvas, view: FrameView, systems: list[SystemSummary],
                       picked: SystemSummary | None) -> None:
        world = self.world
        placed: list[pygame.Rect] = [self.panel_rect(c), self._header_rect(c)]
        gap = c.px(12)
        if picked is not None:
            p = view.project((picked.x / SECTOR_SIZE, 0.0, picked.y / SECTOR_SIZE))
            if self._on_screen(c, p):
                self._label(c, picked.name, p[0], p[1] + gap, UI["highlight"], placed, force=True, size=19,
                            weight="display")
        # Civilisations you have met, by name, at their home sector.
        if self.level <= 1:
            for civ in world.civs.civs:
                if civ.id in world.diplomacy.contacted:
                    p = view.project((civ.home[0] + 0.5, 0.0, civ.home[1] + 0.5))
                    if self._on_screen(c, p):
                        self._label(c, civ.species.title(), p[0], p[1], PALETTE[civ.color], placed, size=18,
                                    weight="display")
        # Route stops.
        for i, w in enumerate(self.nav.route, start=1):
            p = view.project((w.x / SECTOR_SIZE, 0.0, w.y / SECTOR_SIZE))
            if self._on_screen(c, p):
                c.text(str(i), (p[0] + c.px(10), p[1] - c.px(26)), 16, ORCHID, "display", shadow=True)
        # The ship and home.
        ship = self.ship_galactic
        p = view.project((ship.x / SECTOR_SIZE, 0.0, ship.y / SECTOR_SIZE))
        if self._on_screen(c, p):
            self._label(c, "You", p[0], p[1] + c.px(16), UI["text_bright"], placed, force=True, size=14)
        if world.home is not None and self.level >= 1:
            p = view.project((world.home.galactic.x / SECTOR_SIZE, 0.0, world.home.galactic.y / SECTOR_SIZE))
            if self._on_screen(c, p):
                self._label(c, "Home", p[0], p[1] + c.px(16), UI["good"], placed, size=14)
        if self.level == 3:
            for system in systems:
                if system is picked:
                    continue
                p = view.project((system.x / SECTOR_SIZE, 0.0, system.y / SECTOR_SIZE))
                if self._on_screen(c, p):
                    self._label(c, system.name, p[0], p[1] + gap, UI["text"], placed, size=14)

    def _system_labels(self, c: Canvas, view: FrameView, positions: list) -> None:
        placed: list[pygame.Rect] = [self.panel_rect(c), self._header_rect(c)]
        selected = self.system_bodies()[self.body_index][1]
        self._body_screens = []
        ordered = sorted(positions, key=lambda b: b[1] is not selected)
        for kind, body, label, p3, vis in ordered:
            p = view.project(p3)
            if p is None:
                continue
            self._body_screens.append((body, (p[0], p[1])))
            if not self._on_screen(c, p):
                continue
            below = view.pixels_per_unit(p3) * vis + c.px(8)
            name = body.name
            if kind == "world" and (body.parent is None or body is selected):
                self._label(c, name, p[0], p[1] + below, UI["highlight"] if body is selected else UI["text"], placed,
                            force=body is selected, size=17 if body is selected else 14)
            elif kind == "station" and body is selected:
                self._label(c, name, p[0], p[1] + below, UI["highlight"], placed, force=True, size=17)
            elif kind == "station" and body.kind == "mining_depot":
                self._label(c, name, p[0], p[1] + below, AMBER, placed, size=14)
            elif kind == "field" and (body is selected or body.index == 0):
                self._label(c, name, p[0], p[1] + below, UI["highlight"] if body is selected else AMBER, placed,
                            force=body is selected, size=17 if body is selected else 13)
            elif kind == "system":
                self._label(c, name, p[0], p[1] + below, UI["highlight"] if body is selected else UI["title"],
                            placed, force=True, size=19, weight="display")

    # Interface -------------------------------------------------------------------------------------------------
    def panel_rect(self, c: Canvas) -> pygame.Rect:
        w = c.px(PANEL_WIDTH)
        top = c.px(36)
        return pygame.Rect(c.width - w - c.px(36), top, w, c.height - top - c.px(96))

    def _header_rect(self, c: Canvas) -> pygame.Rect:
        return pygame.Rect(c.px(28), c.px(24), c.px(760), c.px(150))

    def _draw_header(self, c: Canvas) -> None:
        x, y = c.px(48), c.px(36)
        t = ease_out(self.time / 0.3)
        alpha = int(255 * t)
        c.gradient_h(pygame.Rect(0, 0, c.px(900), c.px(190)), (0, 0, 0), 150, 0)
        c.text("Navigation", (x, y), 40, UI["text_bright"], "display", alpha=alpha)
        sub = self.world.galaxy.name
        if self.system is not None:
            sub = f"{self.system.name} system  ·  {sub}"
        c.text(sub, (x + c.px(2), y + c.px(52)), 19, UI["text_dim"], "medium", alpha=alpha)
        # Zoom levels, the current one lit.
        names = [*LEVEL_NAMES, "SYSTEM"]
        current = 4 if self.system is not None else self.level
        cx = x
        cy = y + c.px(94)
        for i, name in enumerate(names):
            label = name.title()
            tw, th = c.text_size(label, 15, "bold")
            chip = pygame.Rect(cx, cy, tw + c.px(24), th + c.px(10))
            on = i == current
            c.fill_rect(chip, UI["highlight"] if on else UI["panel"], 210 if on else 150, radius=chip.height / 2 /
                        max(c.scale, 1e-3))
            c.text(label, chip.center, 15, UI["background"] if on else UI["text_dim"], "bold", align="center",
                   valign="middle")
            cx = chip.right + c.px(8)
        if not self.chart.done and self.system is None:
            c.text(f"Charting galaxy {100 * self.chart.progress:.0f}%", (cx + c.px(10), cy + c.px(6)), 15,
                   UI["text_dim"])

    def _draw_panel(self, c: Canvas) -> None:
        world = self.world
        rect = self.panel_rect(c)
        c.panel(rect, alpha=200, glow=True)
        x, w = rect.x + c.px(28), rect.width - c.px(56)
        y = rect.y + c.px(24)
        waypoint, lines = self.selection()
        c.text("SELECTION", (x, y), 13, UI["text_dim"], "bold")
        y += c.px(26)
        title, title_color = lines[0]
        if waypoint.name and title == waypoint.name.upper():
            title = waypoint.name  # the proper name, not the original's capitals ("Phanoukoa II")
        else:
            title = title.capitalize()
        c.text(title, (x, y), 28, title_color, "display", max_width=w)
        y += c.px(44)
        for text, color in lines[1:]:
            c.text(text.capitalize(), (x, y), 17, color, max_width=w)
            y += c.px(26)
        sx, sy = sector_coords_of(waypoint.x, waypoint.y)
        owner = world.civs.owner_of_sector(sx, sy)
        c.text(f"Sector {sx:+d}:{sy:+d}", (x, y), 17, UI["text_dim"])
        y += c.px(26)
        if owner is not None:
            name = owner.name.title() if owner.id in world.diplomacy.contacted else "Unknown people"
            c.fill_rect(pygame.Rect(x, y + c.px(5), c.px(10), c.px(10)), PALETTE[owner.color], radius=2)
            c.text(name, (x + c.px(18), y), 17, PALETTE[owner.color], max_width=w - c.px(18))
        else:
            c.text("Unclaimed space", (x, y), 17, UI["text_dim"])
        y += c.px(38)
        # The trip to the selection.
        spec = world.ship.spec
        here = self.ship_galactic
        plan = plan_route(here, [waypoint], spec.max_speed, spec.thrust, world.systems.fuel_use)
        dist = here.distance_to(waypoint.pos) / SECTOR_SIZE
        travel = f"{plan.jumps} jump{'s' if plan.jumps > 1 else ''}" if plan.jumps else "Cruise"
        y = self._stat_rows(c, x, y, w, [("Distance", f"{dist:.1f} sectors", UI["text"]),
                                         ("Travel", travel, UI["text"]),
                                         ("Fuel", f"{plan.fuel:.0f}", UI["text"]),
                                         ("Time", _clock(plan.seconds).lower(), UI["text_dim"])])
        # The route.
        y += c.px(14)
        pygame.draw.line(c.surface, UI["border_dark"], (x, y), (x + w, y), max(1, c.px(1)))
        y += c.px(16)
        route = self.nav.route
        c.text("ROUTE", (x, y), 13, UI["accent"], "bold")
        c.text(f"{len(route)}/{MAX_WAYPOINTS}", (x + w, y), 13, UI["text_dim"], "bold", align="right")
        y += c.px(28)
        if not route:
            c.text("Enter: set destination", (x, y), 16, UI["text_dim"])
            y += c.px(24)
            c.text("Space: add waypoint", (x, y), 16, UI["text_dim"])
            y += c.px(24)
        for i, wp in enumerate(route, start=1):
            c.circle((x + c.px(10), y + c.px(11)), c.px(10), ORCHID)
            c.text(str(i), (x + c.px(10), y + c.px(11)), 12, UI["background"], "bold", align="center",
                   valign="middle")
            c.text(wp.name, (x + c.px(30), y), 17, UI["text"], max_width=w - c.px(30))
            y += c.px(28)
        if route:
            full = world.route_plan()
            fuel = world.systems.fuel
            y += c.px(6)
            y = self._stat_rows(c, x, y, w, [("Jumps", str(full.jumps), UI["text"]),
                                             ("Fuel", f"{full.fuel:.0f} / {fuel.value:.0f}", UI["text"]),
                                             ("Time", _clock(full.seconds).lower(), UI["text_dim"])])
            if full.fuel_stops_needed(fuel.value, fuel.capacity):
                c.text("Refuel on the way", (x, y + c.px(4)), 16, UI["warning"], "bold")
        if self.status:
            box = pygame.Rect(rect.x + c.px(16), rect.bottom - c.px(58), rect.width - c.px(32), c.px(42))
            c.fill_rect(box, self.status_color, 28, radius=8)
            c.text(self.status, (box.x + c.px(14), box.centery), 16, self.status_color, "bold", valign="middle",
                   max_width=box.width - c.px(28))

    @staticmethod
    def _stat_rows(c: Canvas, x: int, y: int, w: int, rows: list[tuple[str, str, Color]]) -> int:
        for key, value, color in rows:
            c.text(key, (x, y), 16, UI["text_dim"])
            c.text(value, (x + w, y), 17, color, "medium", align="right")
            y += c.px(26)
        return y

    def _draw_hints(self, c: Canvas) -> None:
        from starbound_remastered.scenes.common import footer_hint

        if self.system is not None:
            parts = [("↑↓", "Pick"), ("Enter", "Set"), ("Space", "Add"), ("Bksp", "Undo"), ("C", "Clear"),
                     ("B", "Next mining site"), ("Q/E", "Turn"), ("Drag", "Rotate"), ("Tab", "Back"), ("M", "Close")]
        else:
            parts = [("WASD", "Move"), ("Z/X", "Zoom"), ("Q/E", "Turn"), ("R/T", "Tilt"), ("Enter", "Set"),
                     ("Space", "Add"), ("Bksp", "Undo"), ("C", "Clear"), ("Tab", "System"), ("B", "Mining"),
                     ("F", "Ship"), ("G", "Sol"), ("M", "Close")]
        c.gradient_v(pygame.Rect(0, c.height - c.px(110), c.width, c.px(110)), (0, 0, 0), 0, 160)
        footer_hint(c, parts)
