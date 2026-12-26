"""Landing, surface exploration and takeoff, in 3D (port of the original ``scenes/surface.py``, SH-007).

Flow (unchanged from the original): the flight scene pushes :class:`LandingScene`, which plays the
descent while :class:`SurfaceBuilder` generates the landing zone a few milliseconds per step and
the terrain mesh around the pad is built. It then replaces itself with :class:`SurfaceScene`.
Boarding the ship replaces that with :class:`TakeoffScene`, which applies the visit to the space
world (time passed, samples, ship position) and pops back to flight.

Presentation:

* the descent: the ship falls towards the world, through a plasma sheath where there is air, until
  the atmosphere's glow fills the view and cuts to the ground
* the surface: smooth lit terrain (``gfx/terrain.py``) under an atmospheric sky, the suited explorer
  seen from a third-person follow camera (fixed heading, so the walking keys keep their directions),
  the landed ship, structures, crystal deposits, vents, storms and tremors
* the HUD: suit, conditions, biome and samples (top left), world and survey progress (top right),
  messages, the context prompt, the way back to the ship, and discovery cards
* the takeoff: the ship lifts off on its engines and the view hands back to flight
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import pygame
from pygame.math import Vector2

from starbound_remastered.content.biomes import BIOMES, HAZARDS
from starbound_remastered.content.resources import resource
from starbound_remastered.core.input import display_key_name
from starbound_remastered.core.rng import hash_ints, unit_float
from starbound_remastered.core.scene import Scene
from starbound_remastered.gfx import humanoid, mathx, meshes
from starbound_remastered.gfx.camera import FrameView, look_view
from starbound_remastered.gfx.terrain import SkyLook, TerrainModel, fog_tint, painter_for
from starbound_remastered.scenes.arrival import Timeline, smooth
from starbound_remastered.sim.surface.body import Body, Jumped, Landed, LeftGround
from starbound_remastered.sim.surface.generator import SurfaceBuilder, SurfaceMap
from starbound_remastered.sim.surface.session import (
    AIR_GRIP,
    SUIT_CRITICAL,
    SUIT_LOW,
    SUIT_MAX,
    Incapacitated,
    Message,
    SampleCollected,
    StormChanged,
    StructureDiscovered,
    SuitWarning,
    SurfaceControls,
    SurfaceSession,
    TakeoffRequested,
    Tremor,
)
from starbound_remastered.sim.surface.tiles import TILE_SIZE
from starbound_remastered.sim.world import Discovery, WorldReading
from starbound_remastered.ui.canvas import Canvas, ease_out, pulse
from starbound_remastered.ui.theme import PALETTE, UI, Color, lerp_color, linear

DESCENT_SECONDS = 2.2  # minimum length of the landing animation
ASCENT_SECONDS = 1.8
GEN_BUDGET_MS = 5.0  # surface generation per step during the descent
TERRAIN_BUDGET_MS = 4.0  # terrain mesh building per step during the descent
PLAY_BUDGET_MS = 1.5  # terrain mesh building per step while walking (chunks ahead of the view)
TOAST_SECONDS = 3.5
MAX_TOASTS = 4
DISCOVERY_SECONDS = 6.0
OPENING_REACH = 420.0  # terrain built around the pad before touchdown
VIEW_REACH = 760.0  # terrain drawn up to this distance (fog hides the edge)
BUILD_REACH = 820.0  # terrain kept built ahead of the walker
PROP_REACH = 520.0  # structures, deposits and vents drawn up to here
#: The reaches above scaled by the view-distance setting (``DisplayConfig.view_distance``); the fog thickens
#: by the same factor so its edge still hides where the terrain ends.
REACH_SCALE = {"low": 0.7, "medium": 0.85, "high": 1.0, "ultra": 1.3}
ARRIVAL_FLASH = 0.9  # seconds of atmosphere glow fading out after touchdown
CAM_DISTANCE = 34.0  # orbit radius at zoom 1
CAM_PITCH = 0.48  # default look-down angle (radians)
CAM_PITCH_RANGE = (0.06, 1.25)
CAM_ZOOM_RANGE = (0.35, 2.0)
CAM_DRAG = 0.0055  # radians per pixel of mouse drag
CAM_FOV = 55.0
EXPLORER_SCALE = 1.5  # the articulated explorer is 4 pose units tall: 6 world units
SHIP_SCALE = 1.15
SHIP_YAW = 0.55  # the landed ship sits at an angle, nose to the upper right


#: Where the explorer lands after jumping off the hull, in the landed ship's model space (clear of the
#: starboard wing, which is further aft).
JUMP_LANDING = (2.6, 0.0, 10.6)
AWE_STEP = 4.5  # units walked forward while taking in a new world
BOARD_CANOPY = 0.6  # seconds for the canopy to close after boarding
SKIP_ACTIONS = ("leap", "ui_confirm", "pause", "ui_back", "interact")


@dataclass
class Actor:
    """The explorer as the cutscenes move them: plane position, absolute height, and the step before."""

    x: float = 0.0
    y: float = 0.0
    h: float = 0.0
    px: float = 0.0
    py: float = 0.0
    ph: float = 0.0
    on_ground: bool = True  # standing on the terrain (feet follow it), not on the hull

    def move(self, x: float, y: float, h: float) -> None:
        self.px, self.py, self.ph = self.x, self.y, self.h
        self.x, self.y, self.h = x, y, h

    def place(self, x: float, y: float, h: float) -> None:
        self.x = self.px = x
        self.y = self.py = y
        self.h = self.ph = h

    def at(self, alpha: float) -> tuple[float, float, float]:
        return (self.px + (self.x - self.px) * alpha, self.py + (self.y - self.py) * alpha,
                self.ph + (self.h - self.ph) * alpha)


@dataclass
class Toast:
    text: str
    color: Color
    time_left: float = TOAST_SECONDS


def _key(app, action: str) -> str:  # type: ignore[no-untyped-def]
    names = app.input_map.keys_for_action(action) if app.input_map else []
    return display_key_name(names[0]) if names else "?"


def _smooth(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)


def _atmo_glow(profile: Any) -> tuple[float, float, float]:
    """The colour the descent's atmosphere glow washes the view with."""
    look = SkyLook(profile, tuple(b.biome for b in profile.biomes), 0)
    return look.horizon


# =========================================================================================================
# Landing
# =========================================================================================================
class LandingScene(Scene):
    """Descent animation; generates the surface and its terrain in the background."""

    music = "surface"

    def __init__(self, app, flight, reading: WorldReading, region: int) -> None:  # type: ignore[no-untyped-def]
        super().__init__(app)
        self.flight = flight
        self.gameplay = flight  # the original's name for the flight scene
        self.reading = reading
        self.region = region
        self.builder = SurfaceBuilder(reading.profile, reading.seed, reading.id, region)
        self.time = 0.0
        self.next_scene: SurfaceScene | None = None
        self.airless = SkyLook(reading.profile, tuple(b.biome for b in reading.profile.biomes), reading.seed).airless
        self.glow_color = _atmo_glow(reading.profile)
        app.audio.play("land")

    @property
    def progress(self) -> float:
        return min(1.0, self.time / DESCENT_SECONDS)

    def update(self, dt: float) -> None:
        self.time += dt
        if not self.builder.done:
            self.builder.advance(GEN_BUDGET_MS)
            return
        assert self.builder.result is not None
        if self.next_scene is None:
            self.next_scene = SurfaceScene(self.app, self.flight, self.reading, self.region, self.builder.result)
            return
        if self.next_scene.prewarm_chunk():
            return  # a few ms of terrain per step until the opening view is ready
        if self.time >= DESCENT_SECONDS:
            self.next_scene.extra_time = self.time
            self.next_scene.arrival = ARRIVAL_FLASH
            self.app.scenes.replace(self.next_scene)

    # Drawing --------------------------------------------------------------------------------------------
    def render(self, frame, alpha: float) -> None:  # type: ignore[no-untyped-def]
        p = min(1.0, (self.time + alpha / 60.0) / DESCENT_SECONDS)
        if frame.r is not None:
            self._draw_descent(frame.r, frame.window.render_size, p)
        heat = _smooth((p - 0.72) / 0.28)
        if heat > 0:
            if self.airless:
                frame.window.fade = heat * 0.92  # no air to glow: dive into the dark of the landing burn
            else:
                g = self.glow_color
                k = heat * heat * 1.6
                frame.window.flash = (g[0] * k, g[1] * k, g[2] * k)
        self._draw_hud(frame.ui, p)

    def _draw_descent(self, r: Any, size: tuple[int, int], p: float) -> None:
        reading = self.reading
        R = 600.0
        e = ease_out(p * 0.92) if p < 1 else 1.0
        alt = R * (2.6 * (1.0 - e) ** 1.4 + 0.035)
        # The camera falls along a slanted path towards a point on the upper limb.
        eye = (0.0, R + alt, alt * 0.55 + R * 0.2)
        ground = (0.0, R * 0.93, -R * (0.15 + 0.35 * e))
        target = (ground[0], ground[1] + alt * 0.12, ground[2])
        view = look_view(eye, target, 50.0, size, near=1.0, far=40000.0)
        light = mathx.normalize((0.75, 0.35, -0.55))
        r.begin(view, self.time, (light, (2.3, 2.2, 2.1)))
        r.sky(view, reading.seed % 997, ("indigo", "teal"), 0.8)
        # The descent comes down on the top of the sphere: tip the planet over so that is the equator
        # (otherwise every world shows its polar cap, and ocean worlds look all white).
        r.planet(reading.profile, reading.seed, R, (0.0, 0.0, 0.0), self.time * 0.01, 1.45)
        # The ship, ahead of and below the camera, nose down along the descent.
        fwd, up, right = view.forward, view.up, view.right
        wobble = math.sin(self.time * 23.0) * 0.12 * _smooth((p - 0.4) / 0.3)
        ship = tuple(eye[i] + fwd[i] * 40 - up[i] * 9 + right[i] * (4 + wobble) for i in range(3))
        d = mathx.normalize(tuple(target[i] - ship[i] for i in range(3)))  # type: ignore[arg-type]
        yaw = math.atan2(-d[2], d[0])
        pitch = math.asin(max(-1.0, min(1.0, d[1])))
        model = mathx.model(*ship, yaw=yaw, pitch=pitch, roll=0.35 + math.sin(self.time * 1.7) * 0.12)
        heat = _smooth((p - 0.3) / 0.5) if not self.airless else 0.0
        r.model(r.player_ship(), model, emissive=linear((110, 210, 255)),
                emissive_gain=0.8, wear=0.12, flash=heat * 0.25, flash_color=linear("orange"))
        nose = mathx.transform(model, (10.0, 0.0, 0.0))[:3]
        if heat > 0:
            # Plasma sheath: a hot cap on the nose and streamers trailing back past the hull.
            r.glow(nose, 5.0 + 5.0 * heat, linear((255, 170, 90)), 2.5 * heat)
            r.glow(nose, 14.0 * heat + 2.0, linear((255, 100, 50)), 0.9 * heat)
            for i in range(14):
                a = i * 2.39996 + self.time * 9.0
                off = (math.cos(a) * 4.5, math.sin(a) * 2.2)
                start = mathx.transform(model, (8.0, off[1], off[0]))[:3]
                end = mathx.transform(model, (-14.0 - 10.0 * unit_float(i, int(self.time * 30)), off[1] * 1.8,
                                              off[0] * 1.8))[:3]
                r.beam(start, end, 1.1 + heat, linear((255, 140, 70)), 1.6 * heat)
        else:
            # Airless: retro burn only.
            burn = _smooth((p - 0.55) / 0.3)
            if burn > 0:
                r.glow(nose, 3.0 + burn * 2, linear((150, 210, 255)), 2.0 * burn)
        # Streaks rushing up past the camera (the original's re-entry lines).
        speed = 0.4 + p * 1.6
        for i in range(36):
            u = unit_float(i, 0x57) * 2 - 1
            v = unit_float(i, 0x58) * 2 - 1
            t = (unit_float(i, 0x59) + self.time * speed) % 1.0
            depth = 70.0 - t * 90.0
            base = (eye[0] + fwd[0] * depth + view.right[0] * u * 60 + up[0] * v * 34,
                    eye[1] + fwd[1] * depth + view.right[1] * u * 60 + up[1] * v * 34,
                    eye[2] + fwd[2] * depth + view.right[2] * u * 60 + up[2] * v * 34)
            tail = (base[0] - fwd[0] * 6 * speed, base[1] - fwd[1] * 6 * speed, base[2] - fwd[2] * 6 * speed)
            col = linear((255, 190, 140)) if heat > 0.2 else linear("ice")
            r.beam(base, tail, 0.25, col, 1.2 * (0.3 + heat))
        r.finish()

    def _draw_hud(self, c: Canvas, p: float) -> None:
        w, h = c.size
        pw, ph = c.px(720), c.px(118)
        rect = pygame.Rect(w // 2 - pw // 2, h - c.px(64) - ph, pw, ph)
        c.panel(rect, alpha=170, accent=UI["highlight"])
        reading = self.reading
        c.text(f"Descending to {reading.name}", (rect.centerx, rect.y + c.px(16)), 28, UI["title"], "display",
               align="center")
        ready = self.next_scene is not None and self.next_scene.terrain.missing_near(
            *self.next_scene.opening_focus(), OPENING_REACH) is None
        status = "Touchdown" if ready and p > 0.8 else "Surveying landing zone"
        prof = reading.profile
        c.text(f"{status}  ·  {prof.type_label}  ·  {prof.gravity:.2f} g  ·  {prof.atmosphere.label} atmosphere",
               (rect.centerx, rect.y + c.px(56)), 17, UI["text_dim"], "medium", align="center",
               max_width=pw - c.px(40))
        c.bar(pygame.Rect(rect.x + c.px(40), rect.bottom - c.px(26), pw - c.px(80), c.px(7)), p, UI["highlight"])


# =========================================================================================================
# Takeoff
# =========================================================================================================
class TakeoffScene(Scene):
    """Ascent animation; applies the visit to the space world and returns to flight."""

    def __init__(self, app, flight, reading: WorldReading, region: int, seconds_on_surface: float,  # type: ignore[no-untyped-def]
                 carried: dict[str, int], surface: "SurfaceScene | None" = None) -> None:
        super().__init__(app)
        self.flight = flight
        self.gameplay = flight
        self.surface = surface
        self.time = 0.0
        self.color = PALETTE[BIOMES[reading.profile.biomes[0].biome].colors[0]]
        self.glow_color = _atmo_glow(reading.profile)
        world = flight.world
        world.advance_clock(seconds_on_surface)
        world.surface_visit(seconds_on_surface, reading.profile.atmosphere.breathable)
        left = world.bank_samples(carried, reading.id)
        self.placed = world.place_after_takeoff(reading.id, region)
        flight.camera.snap_to(world.ship.pos.x, world.ship.pos.y)
        app.audio.play("takeoff")
        flight.autosave(quiet=True)
        stored = sum(carried.values()) - sum(left.values())
        if left:
            flight.notify(f"CARGO FULL - {sum(left.values())} SAMPLES LEFT BEHIND", UI["warning"])
        elif stored:
            flight.notify(f"{stored} SAMPLE{'S' if stored != 1 else ''} STORED IN CARGO")

    def update(self, dt: float) -> None:
        self.time += dt
        if self.surface is not None:
            self.surface.time_visual(dt)
        if self.time >= ASCENT_SECONDS:
            self.app.scenes.pop()

    def render(self, frame, alpha: float) -> None:  # type: ignore[no-untyped-def]
        p = min(1.0, (self.time + alpha / 60.0) / ASCENT_SECONDS)
        g = self.glow_color
        if self.surface is None or p > 0.78:
            # Back in space: the flight view, with the atmosphere's glow fading off the screen.
            self.flight.render(frame, alpha)
            k = (1.0 - p) * (1.0 if self.surface is None else 1.0 / 0.22) * 1.2
            k = max(0.0, min(1.2, k))
            frame.window.flash = (g[0] * k, g[1] * k, g[2] * k)
            if frame.r is None:
                frame.ui.fill_rect(pygame.Rect(0, 0, *frame.ui.size), self.color, int(255 * min(1.0, k / 1.2)))
            return
        lift = 26.0 * (p / 0.78) ** 2.2
        self.surface.draw_world(frame, alpha, ship_lift=lift, takeoff=p / 0.78)
        k = _smooth((p - 0.55) / 0.23) * 1.2
        frame.window.flash = (g[0] * k, g[1] * k, g[2] * k)
        c = frame.ui
        w, h = c.size
        c.text("Lifting off", (w / 2, h - c.px(120)), 26, UI["title"], "display", align="center", shadow=True)


# =========================================================================================================
# Surface
# =========================================================================================================
class FollowCamera:
    """A third-person orbit camera over the explorer.

    Holding the right mouse button and dragging orbits it (``heading`` and ``pitch``), the wheel zooms.
    The walking keys move relative to ``heading``: forward is away from the camera. It follows the
    explorer's position on a spring and its height (jumps included) a little more loosely, and shakes on
    tremors and hard landings."""

    def __init__(self, stiffness: float = 9.0, lookahead: float = 0.15) -> None:
        self.stiffness = stiffness
        self.lookahead = lookahead
        self.x = self.y = self.prev_x = self.prev_y = 0.0
        self.h = self.prev_h = 0.0
        self.heading = -math.pi / 2  # plane direction the camera looks along (0 = +x); starts up the map
        self.prev_heading = self.heading
        self.pitch = CAM_PITCH
        self.prev_pitch = self.pitch
        self.shake = 0.0
        self.shake_enabled = True
        self.time = 0.0
        self.zoom = 1.0
        self.dragging = False

    def snap_to(self, x: float, y: float, h: float | None = None) -> None:
        self.x = self.prev_x = x
        self.y = self.prev_y = y
        if h is not None:
            self.h = self.prev_h = h

    def orbit(self, dx: float, dy: float) -> None:
        self.heading = (self.heading + dx * CAM_DRAG + math.pi) % (2 * math.pi) - math.pi
        self.pitch = max(CAM_PITCH_RANGE[0], min(CAM_PITCH_RANGE[1], self.pitch + dy * CAM_DRAG))

    def forward(self) -> tuple[float, float]:
        return math.cos(self.heading), math.sin(self.heading)

    def follow(self, pos: tuple[float, float], vel: tuple[float, float], ground: float, dt: float) -> None:
        self.prev_x, self.prev_y, self.prev_h = self.x, self.y, self.h
        self.prev_heading, self.prev_pitch = self.heading, self.pitch
        k = 1.0 - math.exp(-self.stiffness * dt)
        tx, ty = pos[0] + vel[0] * self.lookahead, pos[1] + vel[1] * self.lookahead
        self.x += (tx - self.x) * k
        self.y += (ty - self.y) * k
        self.h += (ground - self.h) * (1.0 - math.exp(-5.0 * dt))
        self.shake = max(0.0, self.shake - dt * 9.0)
        self.time += dt

    def add_shake(self, amount: float) -> None:
        if self.shake_enabled:
            self.shake = min(8.0, self.shake + amount)

    def view_center(self, alpha: float = 1.0) -> tuple[float, float]:
        return (self.prev_x + (self.x - self.prev_x) * alpha, self.prev_y + (self.y - self.prev_y) * alpha)

    def height(self, alpha: float = 1.0) -> float:
        return self.prev_h + (self.h - self.prev_h) * alpha

    def interpolated(self, alpha: float) -> tuple[float, float]:
        diff = (self.heading - self.prev_heading + math.pi) % (2 * math.pi) - math.pi
        return self.prev_heading + diff * alpha, self.prev_pitch + (self.pitch - self.prev_pitch) * alpha


class SurfaceScene(Scene):
    """Walking around a landing zone."""

    music = "surface"

    def __init__(self, app, flight, reading: WorldReading, region: int, surface_map: SurfaceMap,  # type: ignore[no-untyped-def]
                 landing_time: float = 0.0, cutscene: bool = True) -> None:
        super().__init__(app)
        self.flight = flight
        self.gameplay = flight
        self.reading = reading
        self.region = region
        self.map = surface_map
        world = flight.world
        if world.story_running:
            world.story.notify(world, "landed", reading.id)
            world.sidequests.notify(world, "landed", reading.id)
        # First landing anywhere on this world? (Checked before this visit records its region.)
        prefix = f"{reading.id}:r"
        self.first_landing = not any(rid.startswith(prefix) for rid in world.region_changes)
        self.changes = world.changes_for(surface_map.region_id)
        # The session shares the region's change sets, so progress survives leaving and returning.
        self.session = SurfaceSession(surface_map, reading.profile, hash_ints(reading.seed, region),
                                      self.changes.collected, self.changes.discovered)
        self.terrain = TerrainModel(surface_map, hash_ints(reading.seed, region, 0x7E44))
        self.look = SkyLook(reading.profile, surface_map.biome_ids, reading.seed)
        self.camera = FollowCamera()
        self.camera.snap_to(self.session.explorer.pos.x, self.session.explorer.pos.y)
        self._camera_grounded = False
        # Planet gravity and the explorer's body (height, jumps) and motion.
        self.body = Body(reading.profile.gravity)
        self._body_placed = False
        self.animator = humanoid.HumanAnimator(EXPLORER_SCALE, yaw=-math.pi / 2)  # facing the camera
        self.puffs: list[list[float]] = []  # dust: [x, y, h, age, size, strength]
        self.sprinting = False
        self.time = 0.0
        self.visual_time = 0.0
        self.extra_time = landing_time  # counted towards the time spent away from the ship
        self.arrival = 0.0  # atmosphere glow fading out after the descent
        self.toasts: list[Toast] = []
        self.discovery: tuple[Discovery, float] | None = None
        self.walk_tick = 0
        self.leaving = False
        self.storm_level = 0.0
        self.view: FrameView | None = None
        # The arrival cutscene (touchdown, canopy, climbing out and jumping down) and the boarding one.
        self.cut: Timeline | None = None
        self.cut_t = self.cut_prev = 0.0
        self.flame_tick = 0
        self.board_t = -1.0  # >= 0 while climbing back aboard
        self.board_prev = 0.0
        self._board: dict | None = None
        self._held_toasts: list[Toast] = []
        self.actor = Actor()
        if cutscene:
            self._start_cut()
        profile = reading.profile
        self.toast(f"LANDED ON {reading.name.upper()}", UI["title"])
        worst = profile.hazards[0] if profile.hazards else None
        if worst is not None:
            self.toast(f"HAZARD: {HAZARDS[worst.kind].name.upper()}", UI["warning"])
        if self.session.ambient_drain() <= 0:
            self.toast("CONDITIONS SAFE", UI["good"])

    # Helpers ---------------------------------------------------------------------------------------------
    def toast(self, text: str, color: Color) -> None:
        if self.cutting:
            self._held_toasts.append(Toast(text, color))  # shown when the cutscene hands over
            return
        self.toasts.append(Toast(text, color))
        self.toasts = self.toasts[-MAX_TOASTS:]

    def read_controls(self) -> SurfaceControls:
        """The walking keys turned by the camera's heading (forward walks away from the camera).

        Sprint is the brake key (shift); in the air the explorer has little grip to change course."""
        held = self.app.input.held_actions() if self.app.input else frozenset()
        fwd = (1 if "thrust" in held else 0) - (1 if "reverse" in held else 0)
        side = (1 if "rotate_right" in held else 0) - (1 if "rotate_left" in held else 0)
        fx, fy = self.camera.forward()
        move = Vector2(fx * fwd - fy * side, fy * fwd + fx * side)
        if move.length_squared() > 1e-9:
            move.normalize_ip()
        self.sprinting = "sprint" in held and move.length_squared() > 0
        grade = 0.0
        if move.length_squared() > 0:
            ex = self.session.explorer
            h = self.terrain.height_at
            grade = (h(ex.pos.x + move.x * 3.0, ex.pos.y + move.y * 3.0) - h(ex.pos.x, ex.pos.y)) / 3.0
        return SurfaceControls(move=move, sprint=self.sprinting, grade=grade,
                               grip=1.0 if self.body.grounded else AIR_GRIP)

    def jump(self) -> bool:
        if self.body.request_jump():
            return True
        return False

    # Cutscenes -------------------------------------------------------------------------------------------
    @property
    def cutting(self) -> bool:
        """A cutscene has the controls (arrival or boarding)."""
        return getattr(self, "cut", None) is not None or getattr(self, "board_t", -1.0) >= 0.0

    def _ship_y(self, lift: float = 0.0) -> float:
        ship = self.session.ship_pos
        return self.terrain.height_at(ship.x, ship.y) + 3.25 * SHIP_SCALE + lift

    def _model_point(self, m: tuple[float, float, float], lift: float = 0.0) -> tuple[float, float, float]:
        ship = self.session.ship_pos
        return self._ship_point(ship.x, ship.y, self._ship_y(lift), *m)

    def _jump_line(self) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float]]:
        """(hull step, landing spot on the ground, unit plane direction between them)."""
        step = self._model_point(meshes.HULL_STEP)
        lx, ly, _ = self._model_point(JUMP_LANDING)
        land = (lx, ly, self.terrain.height_at(lx, ly))
        d = Vector2(land[0] - step[0], land[1] - step[1])
        d = d.normalize() if d.length_squared() > 1e-6 else Vector2(0, 1)
        return step, land, (d.x, d.y)

    def _start_cut(self) -> None:
        step, land, _ = self._jump_line()
        self.cut = Timeline(self.first_landing, self.reading.profile.gravity, step[2] - land[2])
        self.cut_t = self.cut_prev = 0.0
        x, y, h = self._model_point(meshes.COCKPIT_FLOOR)
        self.actor.place(x, y, h)
        self.actor.on_ground = False

    def _awe_spot(self) -> tuple[float, float]:
        _, land, d = self._jump_line()
        return land[0] + d[0] * AWE_STEP, land[1] + d[1] * AWE_STEP

    def _cut_update(self, dt: float) -> None:
        cut = self.cut
        assert cut is not None
        before = self.cut_t
        self.cut_prev = self.cut_t
        self.cut_t += dt
        t = self.cut_t
        for beat in cut.crossed(before, t):
            self._cut_beat(beat)
            if self.cut is None:
                return
        step, land, d = self._jump_line()
        animator = self.animator
        vh = 0.0
        grounded = True
        windup = 0.0
        if t < cut.climb_at:
            x, y, h = self._model_point(meshes.COCKPIT_FLOOR, cut.ship_lift(t))
        elif t < cut.jump_at:
            rise, onto = cut.climb(t)
            a = self._model_point(meshes.COCKPIT_FLOOR)
            b = self._model_point(meshes.COCKPIT_STAND)
            x, y, h = (a[i] + (b[i] - a[i]) * rise for i in range(3))
            if onto > 0:
                hop = math.sin(math.pi * onto) * 0.9
                x, y, h = (x + (step[0] - x) * onto, y + (step[1] - y) * onto, h + (step[2] - h) * onto + hop)
            crouch_from = cut.jump_at - cut.crouch_len
            animator.cine["hold"] = smooth((t - crouch_from) / cut.crouch_len) if t >= crouch_from else 0.0
        elif t < cut.land_at:
            u, up, vh = cut.jump(t)
            x, y = step[0] + (land[0] - step[0]) * u, step[1] + (land[1] - step[1]) * u
            h = max(self.terrain.height_at(x, y), step[2] + up)
            grounded = False
            animator.cine["hold"] = 0.0
        else:
            k = cut.step(t)
            x, y = land[0] + d[0] * AWE_STEP * k, land[1] + d[1] * AWE_STEP * k
            h = self.terrain.height_at(x, y)
            self.actor.on_ground = True
        self.actor.move(x, y, h)
        animator.cine["look"] = cut.look(t)
        animator.cine["reach"] = cut.shade(t)
        animator.cine["point"] = cut.shade(t) * 0.0  # the left arm stays down: one gesture reads better
        animator.cine["awe"] = cut.awe(t)
        vel = ((self.actor.x - self.actor.px) / dt, (self.actor.y - self.actor.py) / dt) if dt > 0 else (0.0, 0.0)
        if t < cut.jump_at:
            vel = (0.0, 0.0)  # climbing: no walking stride
        steps = animator.update(dt, vel, d, grounded, vh, windup, self.reading.profile.gravity, 0.0)
        for _ in steps:
            self.app.audio.play(self.step_sound, 0.35)
            self._puff(self.actor.x, self.actor.y, self.actor.h, 1.2, 0.25)
        # Touchdown dust and engine wash while the ship comes down.
        lift = cut.ship_lift(t)
        jets = cut.jets(t)
        if jets > 0.05 and lift < 32.0:
            ship = self.session.ship_pos
            ground = self.terrain.height_at(ship.x, ship.y)
            wash = jets * (1.0 - max(0.0, lift) / 32.0)
            if self.flame_tick % 2 == 0:
                for i in range(3 if self.look.airless else 5):
                    a = unit_float(self.flame_tick, i) * math.tau
                    r = 6.0 + 16.0 * unit_float(self.flame_tick, i + 9)
                    self._puff(ship.x + math.cos(a) * r, ship.y + math.sin(a) * r, ground, 3.5 + 4.0 * wash,
                               0.35 * wash)
        self.flame_tick += 1
        for puff in self.puffs:
            puff[3] += dt
        self.puffs = [p for p in self.puffs if p[3] < 1.2][-60:]

    def _cut_beat(self, beat: str) -> None:
        cut = self.cut
        assert cut is not None
        audio = self.app.audio
        if beat == "touchdown":
            audio.play("touchdown")
            self.camera.add_shake(3.5 if cut.first else 2.0)
            ship = self.session.ship_pos
            ground = self.terrain.height_at(ship.x, ship.y)
            for i in range(14):
                a = i * math.tau / 14
                self._puff(ship.x + math.cos(a) * 12, ship.y + math.sin(a) * 12, ground, 5.0, 0.5)
        elif beat == "canopy":
            audio.play("hatch")
        elif beat == "jump":
            audio.play(self.step_sound, 0.7)
        elif beat == "land":
            k = cut.landing_severity()
            self.animator.landed(max(0.35, k))
            audio.play("bump" if k > 0.45 else self.step_sound, min(1.0, 0.6 + k))
            if k > 0.3:
                self.camera.add_shake(k * 3.0)
            _, land, _ = self._jump_line()
            # Few and faint: the cutscene camera is low, where overlapping glows pile up into a slab.
            for i in range(int(4 + 3 * k)):
                a = i * 2.39996
                r = 1.8 + 2.5 * k
                self._puff(land[0] + math.cos(a) * r, land[1] + math.sin(a) * r, land[2], 1.6 + 2.0 * k,
                           0.1 + 0.15 * k)
        elif beat == "card":
            audio.play("discovery")
        elif beat == "end":
            self._cut_finish()

    def skip_cut(self) -> None:
        if self.cut is not None:
            if self.first_landing and self.cut_t < self.cut.shade_at:
                self._held_toasts.insert(0, Toast(f"NEW WORLD DISCOVERED: {self.reading.name.upper()}", UI["title"]))
            self._cut_finish()
        elif self.board_t >= 0:
            self.take_off()

    def _cut_finish(self) -> None:
        """Hand the controls over: the explorer stands where the cutscene left them, the camera behind."""
        cut = self.cut
        self.cut = None
        if cut is None:
            return
        _, land, d = self._jump_line()
        x, y = self._awe_spot() if cut.first else (land[0], land[1])
        ex = self.session.explorer
        ex.pos.update(x, y)
        ex.prev_pos.update(x, y)
        ex.vel.update(0, 0)
        ex.facing.update(d[0], d[1])
        ground = self.terrain.height_at(x, y)
        self.body.place(x, y, ground)
        self._body_placed = True
        self.actor.place(x, y, ground)
        self.actor.on_ground = True
        self.animator.reset_cine()
        cam = self.camera
        self.cut = cut  # (handover_heading reads where the cutscene ends)
        heading = self.handover_heading()
        self.cut = None
        cam.heading = cam.prev_heading = heading
        cam.pitch = cam.prev_pitch = CAM_PITCH
        cam.snap_to(x, y, ground)
        self._camera_grounded = True
        self.time = 0.0  # the control hints show from now
        for t in self._held_toasts:
            self.toasts.append(t)
        self.toasts = self.toasts[-MAX_TOASTS:]
        self._held_toasts = []

    def _start_board(self) -> None:
        """Climb back aboard: a jump up onto the hull, into the cockpit, and the canopy closes."""
        if self.board_t >= 0 or self.leaving:
            return
        ex = self.session.explorer
        step = self._model_point(meshes.HULL_STEP)
        start = (ex.pos.x, ex.pos.y, self.body.h)
        g = max(0.05, self.reading.profile.gravity) * 34.0
        air = max(0.55, min(1.5, 0.45 + 0.45 / math.sqrt(max(0.05, self.reading.profile.gravity))))
        rise = step[2] - start[2]
        vh0 = (rise + 0.5 * g * air * air) / air
        self._board = {"start": start, "step": step, "air": air, "vh0": vh0, "g": g, "crouch": 0.18}
        self.board_t = self.board_prev = 0.0
        self.actor.place(*start)
        self.actor.on_ground = True
        self.app.audio.play(self.step_sound, 0.6)

    def _board_update(self, dt: float) -> None:
        b = self._board
        assert b is not None
        self.board_prev = self.board_t
        self.board_t += dt
        t = self.board_t
        crouch, air = b["crouch"], b["air"]
        sx, sy, sh = b["start"]
        px, py, ph = b["step"]
        d = Vector2(px - sx, py - sy)
        facing = (d.normalize().x, d.normalize().y) if d.length_squared() > 1e-6 else (0.0, -1.0)
        grounded, vh = True, 0.0
        if t < crouch:
            x, y, h = sx, sy, sh
            self.animator.cine["hold"] = 1.0
        elif t < crouch + air:
            k = t - crouch
            u = k / air
            x, y = sx + (px - sx) * u, sy + (py - sy) * u
            h = sh + b["vh0"] * k - 0.5 * b["g"] * k * k
            vh = b["vh0"] - b["g"] * k
            grounded = False
            self.animator.cine["hold"] = 0.0
            self.actor.on_ground = False
        else:
            # On the hull: step over to the cockpit and lower in.
            k = t - crouch - air
            a = self._model_point(meshes.COCKPIT_STAND)
            f = self._model_point(meshes.COCKPIT_FLOOR)
            u1 = smooth(k / 0.35)
            u2 = smooth((k - 0.3) / 0.45)
            x = px + (a[0] - px) * u1
            y = py + (a[1] - py) * u1
            h = ph + (a[2] - ph) * u1 + math.sin(math.pi * u1) * 0.8
            h += (f[2] - a[2]) * u2
        if self.board_prev < crouch <= t:
            self.app.audio.play(self.step_sound, 0.7)
        if self.board_prev < crouch + air <= t:
            self.app.audio.play(self.step_sound, 0.8)
            self.animator.landed(0.4)
        if self.board_prev < crouch + air + 0.6 <= t:
            self.app.audio.play("hatch")
        self.actor.move(x, y, h)
        self.animator.update(dt, (0.0, 0.0) if grounded else ((x - self.actor.px) / dt, (y - self.actor.py) / dt),
                             facing, grounded, vh, 0.0, self.reading.profile.gravity, 0.0)
        if t >= crouch + air + 0.6 + BOARD_CANOPY + 0.15:
            self.take_off()

    def canopy_open(self, alpha: float = 1.0) -> float:
        """0 closed .. 1 open, for drawing."""
        if self.cut is not None:
            t = self.cut_prev + (self.cut_t - self.cut_prev) * alpha
            return self.cut.canopy(t)
        if self.board_t >= 0 and self._board is not None:
            t = self.board_prev + (self.board_t - self.board_prev) * alpha
            closing = t - (self._board["crouch"] + self._board["air"] + 0.6)
            return 1.0 - smooth(closing / BOARD_CANOPY)
        return 0.0 if self.leaving else 1.0

    # Lifecycle -------------------------------------------------------------------------------------------
    def on_background(self, top: bool) -> None:
        if top:
            self.pause()

    def on_focus_lost(self) -> None:
        if self.app.pause_on_focus_loss:
            self.pause()

    def pause(self) -> None:
        from starbound_remastered.scenes.pause import PauseScene

        self.app.scenes.push(PauseScene(self.app))

    def handle_action(self, action: str) -> None:
        if self.cutting:
            if action in SKIP_ACTIONS:
                self.skip_cut()
            return
        if action == "pause":
            self.pause()
        elif action == "leap":  # jump on foot (space by default)
            self.jump()
        elif action == "interact":
            self._on_event(self.session.interact())
        elif action == "inventory":
            from starbound_remastered.scenes.inventory import InventoryScene

            self.app.scenes.push(InventoryScene(self.app, self.flight.world, self.flight))

    def handle_mouse(self, event) -> bool:  # type: ignore[no-untyped-def]
        if self.cutting:
            if event.type == pygame.MOUSEBUTTONDOWN and event.button in (1, 3):
                self.skip_cut()
            return True
        cam = self.camera
        if event.type == pygame.MOUSEWHEEL:
            cam.zoom = max(CAM_ZOOM_RANGE[0], min(CAM_ZOOM_RANGE[1], cam.zoom * (0.9 if event.y > 0 else 1.1)))
            return True
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 3:
            cam.dragging = True
            return True
        if event.type == pygame.MOUSEBUTTONUP and event.button == 3:
            cam.dragging = False
            return True
        if event.type == pygame.MOUSEMOTION and (cam.dragging or (event.buttons and event.buttons[2])):
            cam.orbit(event.rel[0], event.rel[1])
            return True
        return False

    def take_off(self) -> None:
        if self.leaving:
            return
        self.leaving = True
        carried = dict(self.session.explorer.carried)
        self.app.scenes.replace(TakeoffScene(self.app, self.flight, self.reading, self.region,
                                             self.time + self.extra_time, carried, surface=self))

    # Simulation ------------------------------------------------------------------------------------------
    def reach_scale(self) -> float:
        """How far terrain and props are kept, relative to the defaults (the view-distance setting)."""
        from starbound_remastered.core.config import detail

        return REACH_SCALE.get(detail(self.app.config.display, "view_distance"), 1.0)

    def update(self, dt: float) -> None:
        if self.cutting:
            if self.cut is not None:
                self._cut_update(dt)
            else:
                self._board_update(dt)
            self.camera.follow((self.camera.x, self.camera.y), (0.0, 0.0), self.camera.h, dt)  # shake decay
            self.terrain.build_step(self.actor.x, self.actor.y, BUILD_REACH * self.reach_scale(), PLAY_BUDGET_MS)
            self.visual_time += dt
            self.arrival = max(0.0, self.arrival - dt)
            return
        self.time += dt
        for event in self.session.step(self.read_controls(), dt):
            self._on_event(event)
        ex = self.session.explorer
        self.camera.shake_enabled = self.app.config.display.camera_shake
        ground = self.terrain.height_at(ex.pos.x, ex.pos.y)
        body = self.body
        if not self._body_placed:
            body.place(ex.pos.x, ex.pos.y, ground)
            self._body_placed = True
        for event in body.step(ex.pos.x, ex.pos.y, self.terrain.height_at, dt):
            self._on_body_event(event)
        # The lunar lope: in low gravity a run is a train of low hops, one per stride.
        hop = self.session.lope_hop()
        if hop > 0 and body.grounded and body.ground_time > 0.06:
            body.hop(hop)
        if not self._camera_grounded:
            self.camera.snap_to(ex.pos.x, ex.pos.y, body.h)
            self._camera_grounded = True
        # The camera rises with a jump (a little less than the explorer on long low-gravity arcs).
        alt = max(0.0, body.h - ground)
        cam_h = ground + min(alt, 3.0 + alt * 0.8)
        self.camera.follow((ex.pos.x, ex.pos.y), (ex.vel.x, ex.vel.y), cam_h, dt)
        if self.session.quake_active:
            self.camera.add_shake(0.6)
        if ex.moving:
            self.walk_tick += 1
        # Build terrain ahead of the view a little at a time.
        cx, cy = self.camera.view_center()
        fx, fy = self.camera.forward()
        build = BUILD_REACH * self.reach_scale()
        self.terrain.build_step(cx + fx * build * 0.25, cy + fy * build * 0.25, build, PLAY_BUDGET_MS)
        for t in self.toasts:
            t.time_left -= dt
        self.toasts = [t for t in self.toasts if t.time_left > 0]
        if self.discovery is not None:
            found, left = self.discovery
            self.discovery = (found, left - dt) if left - dt > 0 else None
        self.time_visual(dt)

    def time_visual(self, dt: float) -> None:
        """Presentation-only state (also advanced by the takeoff while this scene is drawn under it)."""
        self.visual_time += dt
        self.arrival = max(0.0, self.arrival - dt)
        target = 1.0 if self.session.storm_active else 0.0
        self.storm_level += (target - self.storm_level) * (1.0 - math.exp(-1.5 * dt))
        if self.leaving:
            return
        self._animate(dt)

    def _animate(self, dt: float) -> None:
        """Advance the explorer's motion from what the body actually did this step."""
        ex = self.session.explorer
        body = self.body
        moved = (ex.pos - ex.prev_pos) / dt if dt > 0 else Vector2()
        height = self.terrain.height_at
        grade = 0.0
        if moved.length_squared() > 1.0:
            d = moved.normalize() * 3.0
            grade = (height(ex.pos.x + d.x, ex.pos.y + d.y) - height(ex.pos.x - d.x, ex.pos.y - d.y)) / 6.0
        from starbound_remastered.sim.surface.body import WINDUP_SECONDS

        windup = body.windup / WINDUP_SECONDS if body.winding_up else 0.0
        steps = self.animator.update(dt, (moved.x, moved.y), (ex.facing.x, ex.facing.y), body.grounded, body.vh,
                                     windup, self.reading.profile.gravity, grade)
        for _ in steps:
            self.app.audio.play(self.step_sound, 0.35 + 0.25 * self.animator.cur["run"])
            self._puff(ex.pos.x, ex.pos.y, body.h, 1.2 + 1.2 * self.animator.cur["run"], 0.25)
        for puff in self.puffs:
            puff[3] += dt
        self.puffs = [p for p in self.puffs if p[3] < 1.2][-40:]

    def _puff(self, x: float, y: float, h: float, size: float, strength: float) -> None:
        if self.terrain.liquid_at(x, y) is None:
            self.puffs.append([x, y, h, 0.0, size, strength])

    def _on_body_event(self, event) -> None:  # type: ignore[no-untyped-def]
        ex = self.session.explorer
        match event:
            case Jumped():
                self.app.audio.play(self.step_sound, 0.7)
                self._puff(ex.pos.x, ex.pos.y, self.body.h, 2.0, 0.35)
            case Landed():
                k = event.severity
                self.animator.landed(k)
                self.app.audio.play("bump" if k > 0.45 else self.step_sound, min(1.0, 0.5 + k))
                if k > 0.35:
                    self.camera.add_shake(k * 4.0)
                for i in range(int(3 + 6 * k)):
                    a = i * 2.39996
                    r = 1.5 + 2.5 * k
                    self._puff(ex.pos.x + math.cos(a) * r, ex.pos.y + math.sin(a) * r, self.body.h, 2.0 + 3.0 * k,
                               0.25 + 0.4 * k)
            case LeftGround():
                pass

    def _on_event(self, event) -> None:  # type: ignore[no-untyped-def]
        match event:
            case None:
                pass
            case TakeoffRequested():
                self._start_board()
            case SampleCollected(node=node):
                self.app.audio.play("sample")
                self.toast(f"+{node.amount} {resource(node.resource).name.upper()}", PALETTE[resource(node.resource).color])
            case StructureDiscovered(structure=s):
                self.app.audio.play("discovery")
                d = Discovery(s.id, s.kind, s.definition.name, self.reading.name, s.finding,
                              self.flight.world.elapsed + self.time)
                self.flight.world.record_discovery(d)
                self.discovery = (d, DISCOVERY_SECONDS)
            case Message(text=text):
                self.toast(text, UI["text_dim"])
            case SuitWarning(level=level):
                self.app.audio.play("warning")
                self.toast("SUIT INTEGRITY CRITICAL - RETURN TO SHIP" if level == "critical" else "SUIT INTEGRITY LOW",
                           UI["danger"] if level == "critical" else UI["warning"])
            case Incapacitated(lost=lost):
                self.app.audio.play("lost")
                n = sum(lost.values())
                self.toast("SUIT FAILURE - RECOVERED TO SHIP", UI["danger"])
                if n:
                    self.toast(f"{n} SAMPLE{'S' if n != 1 else ''} LOST", UI["danger"])
                ex = self.session.explorer
                self.camera.snap_to(ex.pos.x, ex.pos.y, self.terrain.height_at(ex.pos.x, ex.pos.y))
            case Tremor(damaged=damaged):
                self.app.audio.play("hull_hit" if damaged else "bump")
                self.camera.add_shake(5.0)
                self.toast("TREMOR - FALLING ROCK!" if damaged else "TREMOR", UI["warning"])
            case StormChanged(active=active):
                self.app.audio.play("warning" if active else "chime")
                self.toast("STORM INCOMING" if active else "STORM PASSING", UI["warning"] if active else UI["text_dim"])

    @property
    def airless(self) -> bool:
        """Too thin an atmosphere to carry sound (SHR-019): the walker hears only the suit."""
        return self.reading.profile.atmosphere.pressure <= 0.01

    @property
    def step_sound(self) -> str:
        """Footsteps crunch in air; on an airless world they are felt through the suit."""
        return "suit_step" if self.airless else "step"

    def sound_frame(self, audio) -> None:  # type: ignore[no-untyped-def]
        """Wind on worlds with air, louder in thicker atmospheres and storms; on airless ones, the suit's
        fan and breathing."""
        audio.radio = True  # the suit's headset
        pressure = self.reading.profile.atmosphere.pressure
        if pressure > 0.01:
            level = min(1.0, 0.25 + 0.25 * pressure ** 0.5) + (0.4 if self.session.storm_active else 0.0)
            audio.loop("wind", min(1.0, level))
        elif not self.cutting:
            audio.loop("suit_fan", 0.4)
            audio.loop("breath", 0.45)

    # Terrain preparation --------------------------------------------------------------------------------
    def opening_focus(self) -> tuple[float, float]:
        px, py = self.map.pad_px()
        return px, py - OPENING_REACH * 0.3

    def prewarm_chunk(self) -> bool:
        """Build a few ms of the opening view's terrain. Returns ``False`` when it is all ready."""
        return self.terrain.build_step(*self.opening_focus(), OPENING_REACH, TERRAIN_BUDGET_MS)

    # Camera ------------------------------------------------------------------------------------------------
    def make_view(self, size: tuple[int, int], alpha: float) -> FrameView:
        cam = self.camera
        if self.cutting:
            eye, target = self._cut_shot(alpha)
        else:
            ox, oy = cam.view_center(alpha)
            eye, target = self._follow_shot(ox, oy, cam.height(alpha), cam.heading, cam.pitch, cam.zoom)
        eye, target = list(eye), list(target)
        if cam.shake > 0:
            s = cam.shake * 0.3
            t = cam.time * 37.0
            for i in range(3):
                j = (unit_float(int(t), i + 1) - 0.5) * s
                eye[i] += j
                target[i] += j * 0.5
        # Shots are (plane x, plane y, height); the view is relative to the eye's plane position.
        ox, oy = eye[0], eye[1]
        return look_view((0.0, eye[2], 0.0), (target[0] - ox, target[2], target[1] - oy), CAM_FOV, size,
                         origin=(ox, oy), near=0.5, far=4000.0)

    def _follow_shot(self, ox: float, oy: float, ground: float, heading: float, pitch: float,
                     zoom: float) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """The play camera's (eye, target) as (plane x, plane y, height)."""
        dist = CAM_DISTANCE * zoom
        fx, fy = math.cos(heading), math.sin(heading)
        cp, sp = math.cos(pitch), math.sin(pitch)
        look_h = ground + 4.0 * EXPLORER_SCALE * (0.55 + 0.25 * (1.0 - min(1.0, zoom)))
        ex, ey, eh = ox - fx * dist * cp, oy - fy * dist * cp, look_h + dist * sp
        # Keep the camera above hills and crags between it and the explorer.
        clear = max(self.terrain.height_at(ox + (ex - ox) * k, oy + (ey - oy) * k) for k in (0.35, 0.7, 1.0))
        eh = max(eh, clear + 3.5)
        return (ex, ey, eh), (ox + fx * 4.0, oy + fy * 4.0, look_h)

    def _cut_shot(self, alpha: float) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """The cutscene camera: a wide low shot of the ship coming down, a medium shot of the canopy and the
        jump, an over-the-shoulder view of the horizon on a new world, then a glide into the play camera."""
        ship = self.session.ship_pos
        ground = self.terrain.height_at(ship.x, ship.y)
        step, land, d = self._jump_line()
        if self.cut is None:  # boarding: the medium shot
            return self._medium_shot(step, land, 0.5)
        cut = self.cut
        t = self.cut_prev + (self.cut_t - self.cut_prev) * alpha
        if t < cut.touch + (0.7 if cut.first else 0.35):
            u = t / cut.touch
            a = SHIP_YAW + 1.05 + 0.35 * u  # from the starboard bow, drifting round
            dist = 82.0 - 14.0 * smooth(u) if cut.first else 62.0
            eye = (ship.x + math.cos(a) * dist, ship.y + math.sin(a) * dist, ground + 5.5)
            lift = max(0.0, cut.ship_lift(t))
            target = (ship.x, ship.y, ground + 5.0 + lift * 0.9)
            return eye, target
        if t < cut.look_at or not cut.first:
            u = (t - cut.touch) / max(0.1, cut.land_at - cut.touch)
            shot = self._medium_shot(step, land, u)
            if not cut.first:
                return self._blend_to_play(shot, t, cut.end - 0.55, 0.55)
            return shot
        # Over the shoulder, looking where the explorer looks: out over the new world.
        ax, ay, ah = self.actor.at(alpha)
        rx, ry = self._open_side(ax, ay, d)
        # The visor-shading hand is the one on the camera's side (the explorer's side +1 points along
        # (sin yaw, cos yaw)), so the backpack never hides the gesture.
        yaw = self.animator.cur.get("yaw", 0.0)
        self.animator.gesture_side = 1 if math.sin(yaw) * rx + math.cos(yaw) * ry > 0 else -1
        push = smooth((t - cut.look_at) / (cut.end - cut.look_at))
        back = 11.0 - 3.0 * push
        # A three-quarter rear view, wide enough that the raised arm clears the backpack's outline.
        eye = (ax - d[0] * back + rx * 6.0, ay - d[1] * back + ry * 6.0, ah + 5.2 - 0.6 * push)
        target = (ax + d[0] * 60.0 - rx * 6.0, ay + d[1] * 60.0 - ry * 6.0, ah + 7.5 + 2.0 * push)
        return self._blend_to_play((eye, target), t, cut.end - 1.0, 1.0)

    def _open_side(self, x: float, y: float, d: tuple[float, float]) -> tuple[float, float]:
        """The unit side vector (perpendicular to ``d``) pointing away from the ship."""
        ship = self.session.ship_pos
        rx, ry = -d[1], d[0]
        return (rx, ry) if (ship.x - x) * rx + (ship.y - y) * ry < 0 else (-rx, -ry)

    def handover_heading(self) -> float:
        """The play camera's heading after the cutscene: behind the explorer, looking where they look,
        turned (as little as needed) so the camera isn't hanging over the ship."""
        _, land, d = self._jump_line()
        x, y = self._awe_spot() if self.cut is not None and self.cut.first else (land[0], land[1])
        ship = self.session.ship_pos
        base = math.atan2(d[1], d[0])
        side = self._open_side(x, y, d)
        turn = 1.0 if (math.cos(base + 0.1) * side[0] + math.sin(base + 0.1) * side[1]) < \
            (math.cos(base - 0.1) * side[0] + math.sin(base - 0.1) * side[1]) else -1.0
        back = CAM_DISTANCE * math.cos(CAM_PITCH)
        for k in (0.0, 0.35, 0.6, 0.85, 1.1):
            a = base + turn * k
            ex, ey = x - math.cos(a) * back, y - math.sin(a) * back
            if math.hypot(ex - ship.x, ey - ship.y) > back * 0.95:
                return a
        return base + turn * 1.1

    def _medium_shot(self, step, land, u: float):  # type: ignore[no-untyped-def]
        """Off the starboard bow, framing the cockpit and where the explorer comes down."""
        ship = self.session.ship_pos
        ground = self.terrain.height_at(ship.x, ship.y)
        # Ahead of the nose and out to starboard: the jump crosses the frame instead of coming at the lens.
        e = self._model_point((28.0 - 3.0 * smooth(u), 0.0, 5.0 + 1.5 * smooth(u)))
        eye = (e[0], e[1], ground + 5.0 + 1.5 * (1.0 - u))
        target = ((step[0] + land[0]) / 2, (step[1] + land[1]) / 2, (step[2] + land[2]) / 2 + 1.0)
        return eye, target

    def _blend_to_play(self, shot, t: float, start: float, length: float):  # type: ignore[no-untyped-def]
        """Glide from a cutscene shot into where the play camera will be when control is handed over."""
        k = smooth((t - start) / length)
        if k <= 0:
            return shot
        x, y = self._awe_spot() if self.cut is not None and self.cut.first else self._jump_line()[1][:2]
        play = self._follow_shot(x, y, self.terrain.height_at(x, y), self.handover_heading(), CAM_PITCH, 1.0)
        return (tuple(a + (b - a) * k for a, b in zip(shot[0], play[0])),
                tuple(a + (b - a) * k for a, b in zip(shot[1], play[1])))

    # Drawing ---------------------------------------------------------------------------------------------
    def render(self, frame, alpha: float) -> None:  # type: ignore[no-untyped-def]
        view = self.draw_world(frame, alpha)
        if self.cutting:
            self._draw_cinema(frame.ui, alpha)
        else:
            self._draw_hud(frame.ui, view, alpha)
        if self.arrival > 0:
            t = self.arrival / ARRIVAL_FLASH
            if self.look.airless:
                frame.window.fade = t * t * 0.92
            else:
                g = self.look.horizon
                k = t * t * 1.6
                frame.window.flash = (g[0] * k, g[1] * k, g[2] * k)

    def draw_world(self, frame, alpha: float, ship_lift: float = 0.0, takeoff: float = -1.0) -> FrameView:  # type: ignore[no-untyped-def]
        """The 3D landing zone. During the takeoff (``takeoff`` 0..1) the explorer has boarded, the ship
        rises ``ship_lift`` units and the camera tilts up after it."""
        size = frame.window.render_size if frame.window is not None else (1600, 900)
        view = self.make_view(size, alpha)
        if takeoff >= 0:
            view = self._takeoff_view(size, alpha, ship_lift, takeoff)
        self.view = view
        r = frame.r
        if r is None:
            return view
        look = self.look
        terrain = self.terrain
        session = self.session
        time_s = self.visual_time
        fog, density = look.storm(self.storm_level)
        r.begin(view, time_s, (look.sun_dir, look.sun_color), sky=look.ambient_sky, ground=look.ambient_ground)
        painter = painter_for(r)
        painter.sky(view, look, sky_scale=1.0 - 0.45 * self.storm_level, stars=look.stars)
        reach = self.reach_scale()
        density /= reach
        painter.terrain(terrain, view, time_s, fog, density, VIEW_REACH * reach)
        prop_reach = PROP_REACH * reach

        ox, oy = view.origin
        rel = view.rel
        height = terrain.height_at

        def visible(x: float, y: float, h: float, radius: float) -> bool:
            if (x - ox) ** 2 + (y - oy) ** 2 > prop_reach * prop_reach:
                return False
            return view.in_view(rel(x, y, h), radius)

        def draw(mesh, x: float, y: float, h: float, emissive=(0.0, 0.0, 0.0), gain: float = 0.0,  # type: ignore[no-untyped-def]
                 wear: float = 0.2, **kw) -> None:
            p = rel(x, y, h)
            tint, f, fc = fog_tint(view, p, fog, density)
            r.model(mesh, mathx.model(*p, **kw), tint=tint, emissive=emissive, emissive_gain=gain * (1 - f), wear=wear,
                    flash=f, flash_color=fc)

        shadows: list = []
        # The landed ship on its pad (coming down on its landing burn during the arrival).
        ship = session.ship_pos
        ship_ground = height(ship.x, ship.y)
        lift = ship_lift
        jets = 0.0
        cut_t = -1.0
        if self.cut is not None and takeoff < 0:
            cut_t = self.cut_prev + (self.cut_t - self.cut_prev) * alpha
            lift = self.cut.ship_lift(cut_t)
            jets = self.cut.jets(cut_t)
        ship_y = ship_ground + 3.25 * SHIP_SCALE + lift
        ship_mesh = r.model_mesh(("landed_ship_open", r.ship_paint),
                                 lambda paint=r.ship_paint: meshes.landed_ship(canopy=False, paint=paint))
        engine = 0.6 + (2.5 if takeoff >= 0 else 0.0) + 2.5 * jets
        sway = math.sin(time_s * 9) * 0.01 * max(0.0, lift) + (math.sin(time_s * 1.3) * 0.02 * jets if jets else 0.0)
        draw(ship_mesh, ship.x, ship.y, ship_y, emissive=linear((110, 210, 255)), gain=engine, wear=0.15,
             yaw=SHIP_YAW, size=SHIP_SCALE, roll=sway)
        # The canopy, swung up about its hinge as far as it is open.
        opening = 0.0 if takeoff >= 0 else self.canopy_open(alpha)
        hx, hy, hz = meshes.CANOPY_HINGE
        p0 = rel(ship.x, ship.y, ship_y)
        base = mathx.model(*p0, yaw=SHIP_YAW, size=SHIP_SCALE, roll=sway)
        hinge = mathx.mul(mathx.translate(hx, hy, hz), mathx.mul(mathx.rotate_x(-opening * meshes.CANOPY_OPEN),
                                                                  mathx.translate(-hx, -hy, -hz)))
        tint, f, fc = fog_tint(view, p0, fog, density)
        r.model(r.model_mesh("ship_canopy", meshes.ship_canopy), mathx.mul(base, hinge), tint=tint, wear=0.1,
                flash=f, flash_color=fc)
        if opening > 0.02:
            q = self._ship_point(ship.x, ship.y, ship_y, *meshes.COCKPIT_LIGHT)
            r.glow(rel(*q), 2.2 + 1.5 * opening, linear((255, 190, 120)), 0.9 * opening * (1 - f))
        if jets > 0.01:
            # Landing burn: plumes straight down from the engine bells and the belly, and the glow they
            # throw on the ground.
            flick = 0.85 + 0.15 * math.sin(time_s * 47.0)
            core, outer = linear((170, 230, 255)), linear((80, 130, 255))
            for (nx, ny, nz), k in ((meshes.NOZZLES[0], 1.0), (meshes.NOZZLES[1], 1.0), (meshes.CORE_NOZZLE, 0.8),
                                    ((3.0, -1.2, 0.0), 0.7)):
                q = self._ship_point(ship.x, ship.y, ship_y, nx + 0.9, ny - 1.4, nz)
                top = rel(*q)
                length = (7.0 + 5.0 * jets) * flick * k
                bottom = rel(q[0], q[1], max(ship_ground + 0.3, q[2] - length))
                r.beam(top, bottom, 2.6 * k, outer, 1.4 * jets, taper=True)
                r.beam(top, bottom, 1.1 * k, core, 3.2 * jets, taper=True)
                r.glow(top, 2.4 * k, core, 2.5 * jets)
            near = max(0.0, 1.0 - max(0.0, lift) / 40.0)
            r.glow(rel(ship.x, ship.y, ship_ground + 0.6), 16.0 + 10 * near, linear((150, 200, 255)),
                   0.35 * jets * near)
        shadows.append((rel(ship.x, ship.y, ship_ground + 0.25), 13.0 + max(0.0, lift) * 0.4,
                        0.55 / (1 + max(0.0, lift) * 0.08)))
        blink = int(time_s * 1.3) % 2 == 0
        if blink and takeoff < 0:
            for name in ("starboard", "port"):
                (mx, my, mz), col = meshes.NAV_LIGHTS[name]
                q = self._ship_point(ship.x, ship.y, ship_y, mx, my, mz)
                r.glow(rel(*q), 1.0, linear(col), 3.0)
        if takeoff >= 0:
            heat = 0.6 + 0.4 * math.sin(time_s * 50)
            for nx, _, z in (*meshes.NOZZLES, meshes.CORE_NOZZLE):
                q = self._ship_point(ship.x, ship.y, ship_y, nx + 0.9, -1.5, z)
                for i in range(6):
                    r.glow(rel(q[0], q[1], q[2] - i * 2.2), (3.2 - i * 0.35) * heat, linear((150, 210, 255)),
                           3.0 - i * 0.45)
            for i in range(24):
                a = i * 0.26 + time_s * 0.7
                rad = 8 + (time_s * 30 + i * 7) % 26
                q = rel(ship.x + math.cos(a) * rad, ship.y + math.sin(a) * rad, ship_ground + 1.2)
                r.glow(q, 3.5, linear("silver", 0.6), 0.5 * (1 - rad / 34))

        # Structures.
        for s in self.map.structures:
            cx, cy = s.centre_px()
            g = height(cx, cy)
            if not visible(cx, cy, g, max(s.w, s.h) * TILE_SIZE):
                continue
            seed = hash_ints(self.reading.seed, sum(map(ord, s.id))) & 0xFFFF
            mesh = r.model_mesh(("structure", s.id), lambda s=s, seed=seed: meshes.structure(
                s.kind, s.w * TILE_SIZE, s.h * TILE_SIZE, seed), dynamic=True)
            found = s.id in session.discovered
            gain = 0.6 if found else 1.5 + 1.5 * pulse(time_s, 0.8)
            draw(mesh, cx, cy, g - 0.3, emissive=linear("cyan"), gain=gain, wear=0.55, yaw=(seed % 4) * math.pi / 2)
            if not found:
                r.glow(rel(cx, cy, g + 2.0), 3.0 + 1.5 * pulse(time_s, 0.8), linear("cyan"), 1.2)
            shadows.append((rel(cx, cy, g + 0.2), max(s.w, s.h) * TILE_SIZE * 0.6, 0.4))

        # Sample deposits: crystal clusters tinted by their resource.
        for node in session.remaining_nodes():
            px, py = node.centre_px()
            g = height(px, py)
            if not visible(px, py, g, 4.0):
                continue
            color = PALETTE[resource(node.resource).color]
            mesh = r.model_mesh(("crystal", node.resource), lambda c=color, n=node: meshes.crystal(
                hash_ints(len(n.resource), 0xC2) & 0xFFFF, c))
            spin = (node.x * 0.7 + node.y * 1.3) % 6.28
            draw(mesh, px, py, g - 0.3, emissive=linear(color), gain=1.4 + 0.8 * pulse(time_s + node.x, 1.0), wear=0.0,
                 yaw=spin, size=1.45)
            if (int(time_s * 2) + node.x) % 4 == 0:
                r.glow(rel(px + 1.5, py, g + 4.6), 0.6, linear("white"), 3.0)
            r.glow(rel(px, py, g + 1.2), 3.5, linear(color), 0.4)
            shadows.append((rel(px, py, g + 0.2), 3.2, 0.4))

        # Vents: smouldering, erupting plumes when active.
        for index, (vx, vy) in enumerate(self.map.vents):
            px, py = (vx + 0.5) * TILE_SIZE, (vy + 0.5) * TILE_SIZE
            g = height(px, py)
            if not visible(px, py, g + 8, 14.0):
                continue
            if session.vent_active(index):
                for k in range(16):
                    rise = (k * 2.1 + time_s * 26) % 30
                    q = rel(px + math.sin(k * 2.1 + time_s * 9) * (1.0 + rise * 0.12), py + math.cos(k * 1.7) * 1.5,
                            g + 0.5 + rise)
                    r.glow(q, 2.2 + rise * 0.12, linear("orange" if k % 2 else "gold"), 1.6 * (1 - rise / 32))
                r.glow(rel(px, py, g + 1.0), 7.0, linear("orange"), 1.5)
            else:
                r.glow(rel(px, py, g + 0.6), 2.4, linear("rust"), 0.9 + 0.4 * math.sin(time_s * 3 + index))
                if (int(time_s * 3) + index) % 5 == 0:
                    r.glow(rel(px, py, g + 2.5 + (time_s * 4) % 3), 1.5, linear("slate", 0.5), 0.4)

        # The explorer: an articulated human posed by the motion system.
        ex = session.explorer
        hidden = self.cut is not None and not self.cut.explorer_shown(cut_t)
        if takeoff < 0 and not hidden:
            if self.cutting:
                ax, ay, bh = self.actor.at(alpha)
                ipos = Vector2(ax, ay)
                feet_on = height if self.actor.on_ground else None  # on the hull: level footing
            else:
                ipos = ex.prev_pos + (ex.pos - ex.prev_pos) * alpha
                bh = self.body.interpolated(alpha)
                feet_on = height
            g = height(ipos.x, ipos.y)
            pose = self.animator.pose(alpha, rel(ipos.x, ipos.y, bh), (ipos.x, ipos.y), bh, feet_on)
            tint, f, fc = fog_tint(view, rel(ipos.x, ipos.y, bh), fog, density)
            for name, matrix in pose.parts:
                mesh = r.model_mesh(("human", name), lambda n=name: humanoid.build_part(n))
                r.model(mesh, matrix, tint=tint, emissive=linear((255, 170, 60)), emissive_gain=1.6 * (1 - f),
                        wear=0.12, flash=f, flash_color=fc)
            alt = max(0.0, bh - g)
            shadows.append((rel(ipos.x, ipos.y, g + 0.2), 2.4 * EXPLORER_SCALE / (1.0 + alt * 0.06),
                            0.55 / (1.0 + alt * 0.08)))
            # Helmet lamp: a small warm light ahead of the visor.
            r.glow(pose.lamp, 0.35, linear("pale_yellow"), 1.5)
            liquid = terrain.liquid_at(ipos.x, ipos.y)
            if liquid is not None and ex.moving and liquid[0] == 1 and alt < 0.5:
                for i in range(3):
                    ph = (time_s * 2 + i / 3) % 1.0
                    r.glow(rel(ipos.x, ipos.y, liquid[1] + 0.1), 1.5 + ph * 3, linear("ice", 0.6), 0.5 * (1 - ph))
            if session.near_ship() and not self.cutting:
                r.glow(rel(ship.x, ship.y, ship_ground + 0.4), 22.0, linear("teal", 0.6), 0.18 + 0.08 * pulse(time_s))
        # Dust kicked up by footfalls, jumps and landings.
        base_dust = lerp_color(PALETTE["silver"], PALETTE["sand"], 0.4)
        horizon = tuple(int(255 * min(1.0, max(0.0, v)) ** (1 / 2.2)) for v in self.look.horizon)
        dust = linear(lerp_color(base_dust, horizon, 0.0 if self.look.airless else 0.3), 0.55)  # type: ignore[arg-type]
        for x, y, h, age, size, strength in self.puffs:
            k = age / 1.2
            # Lifted by a fraction of its size so the soft disc isn't sliced flat by the ground.
            r.glow(rel(x, y, h + 0.4 + 0.3 * size + age * 1.6), size * (0.6 + 1.6 * k), dust, strength * (1 - k) ** 2)

        painter.shadows(view, shadows)
        self._weather(r, view, time_s)
        r.finish()
        return view

    def _ship_point(self, x: float, y: float, h: float, mx: float, my: float, mz: float) -> tuple[float, float, float]:
        """A point in the landed ship's model space as world (plane x, plane y, height)."""
        c, s = math.cos(SHIP_YAW), math.sin(SHIP_YAW)
        wx = (mx * c + mz * s) * SHIP_SCALE
        wz = (-mx * s + mz * c) * SHIP_SCALE
        return (x + wx, y + wz, h + my * SHIP_SCALE)

    def _takeoff_view(self, size: tuple[int, int], alpha: float, lift: float, t: float) -> FrameView:
        ship = self.session.ship_pos
        ground = self.terrain.height_at(ship.x, ship.y)
        ox, oy = ship.x, ship.y
        a = 0.6 + t * 0.5
        dist = 58.0 - 10.0 * t
        eye = (math.sin(a) * dist, ground + 14.0 + lift * 0.35, math.cos(a) * dist)
        target = (0.0, ground + 4.0 + lift * 0.9, 0.0)
        return look_view(eye, target, CAM_FOV, size, origin=(ox, oy), near=0.5, far=4000.0)

    def _weather(self, r: Any, view: FrameView, time_s: float) -> None:
        level = self.storm_level
        if level < 0.02:
            return
        wind = self.session.wind
        if wind.length_squared() < 1:
            wind = Vector2(40.0, 12.0)
        d = wind.normalize()
        colour = linear(lerp_color(PALETTE[BIOMES[self.map.biome_ids[0]].colors[1]], (220, 220, 220), 0.3))
        ox, oy = view.origin
        span = 120.0
        g = self.camera.h
        for i in range(110):
            x = (unit_float(i, 0x31) * span + wind.x * time_s * 0.9) % span - span / 2
            y = (unit_float(i, 0x32) * span + wind.y * time_s * 0.9) % span - span / 2 - 20
            h = g + 0.5 + unit_float(i, 0x33) * 22
            a = (x, h, y)
            r.beam(a, (x - d.x * 4.5, h - 0.2, y - d.y * 4.5), 0.18, colour, 1.3 * level)

    # HUD ------------------------------------------------------------------------------------------------
    def _draw_hud(self, c: Canvas, view: FrameView, alpha: float) -> None:
        top = self.app.scenes.top is self
        w, h = c.size
        session = self.session
        ex = session.explorer
        profile = self.reading.profile
        m = c.px(28)
        self._world_markers(c, view)
        # Suit and conditions (top left).
        pw, ph = c.px(400), c.px(196)
        panel = pygame.Rect(m, m, pw, ph)
        c.panel(panel, alpha=170)
        x, y = panel.x + c.px(22), panel.y + c.px(16)
        frac = ex.suit / SUIT_MAX
        colour = UI["danger"] if ex.suit < SUIT_CRITICAL else UI["warning"] if ex.suit < SUIT_LOW else UI["good"]
        c.text("SUIT", (x, y + c.px(4)), 16, UI["text"], "medium")
        c.text(f"{ex.suit:3.0f}%", (panel.right - c.px(22), y - c.px(4)), 30, colour, "display", align="right")
        bar_x = x + c.px(62)
        c.bar(pygame.Rect(bar_x, y + c.px(10), panel.right - c.px(110) - bar_x, c.px(10)), frac, colour)
        drain = session.ambient_drain()
        near = session.near_ship()
        status = "RECHARGING" if near else f"DRAIN {drain:.1f}/S" if drain > 0 else "SAFE"
        s_col = UI["good"] if near or drain <= 0 else UI["warning"]
        y2 = y + c.px(44)
        c.text(status, (x, y2), 16, s_col, "medium")
        c.text(f"{profile.temperature_c:+.0f} °C   GRAVITY {profile.gravity:.2f} g", (panel.right - c.px(22), y2), 16,
               UI["text_dim"], "medium", align="right")
        tx, ty = int(ex.pos.x // TILE_SIZE), int(ex.pos.y // TILE_SIZE)
        biome_index = self.map.biome[ty * self.map.size + tx] if self.map.is_reachable(tx, ty) else 0
        c.line((x, y2 + c.px(32)), (panel.right - c.px(22), y2 + c.px(32)), UI["border_dark"])
        c.text(BIOMES[self.map.biome_ids[biome_index]].name, (x, y2 + c.px(44)), 22, UI["accent"], "display")
        carried = sum(ex.carried.values())
        c.text("SAMPLES CARRIED", (x, y2 + c.px(84)), 15, UI["text_dim"], "medium")
        c.text(str(carried), (panel.right - c.px(22), y2 + c.px(78)), 24, UI["text_bright"], "display", align="right")
        # On foot: the gait (by Froude number), pace and, after a sprint, the breath coming back.
        gait = {"stand": "STANDING", "walk": "WALKING", "run": "RUNNING", "lope": "LOPING", "sprint": "SPRINTING",
                "slide": "SLIPPING", "air": "AIRBORNE"}.get(ex.gait, ex.gait.upper())
        move = pygame.Rect(m, panel.bottom + c.px(10), pw, c.px(40 if ex.stamina >= 0.999 else 56))
        c.panel(move, alpha=150)
        c.text(gait, (move.x + c.px(22), move.y + c.px(10)), 15, UI["warning"] if ex.gait == "slide" else UI["accent"],
               "bold")
        c.text(f"{ex.speed_ms:0.1f} m/s", (move.right - c.px(22), move.y + c.px(8)), 18, UI["text_bright"],
               "display", align="right")
        if ex.stamina < 0.999:
            c.bar(pygame.Rect(move.x + c.px(22), move.y + c.px(38), pw - c.px(44), c.px(6)), ex.stamina,
                  UI["danger"] if ex.winded else UI["highlight"])

        # World and survey (top right).
        info = pygame.Rect(w - m - c.px(440), m, c.px(440), c.px(122))
        c.panel(info, alpha=150)
        right = info.right - c.px(22)
        c.text(self.reading.name, (right, m + c.px(10)), 34, UI["highlight"], "display", align="right", shadow=True)
        c.text(f"{profile.type_label}  ·  {profile.atmosphere.label} atmosphere", (right, m + c.px(54)), 17,
               UI["text"], "medium", align="right", shadow=True)
        found = sum(1 for s in self.map.structures if s.id in session.discovered)
        left_nodes = len(session.remaining_nodes())
        c.text(f"SITES {found}/{len(self.map.structures)}   ·   DEPOSITS {left_nodes}", (right, m + c.px(84)), 16,
               UI["text_dim"], "medium", align="right")
        yy = info.bottom + c.px(12)
        blink = pulse(self.visual_time, 2.0) > 0.35
        for flag, label in ((session.storm_active, "STORM"), (session.quake_active, "TREMOR")):
            if not flag:
                continue
            tw = c.text_size(label, 16, "display")[0] + c.px(28)
            badge = pygame.Rect(right - tw, yy, tw, c.px(30))
            c.fill_rect(badge, UI["warning"], 70 if blink else 40, radius=8)
            c.text(label, badge.center, 16, UI["warning"], "display", align="center", valign="middle")
            yy += c.px(38)

        # The way back to the ship when it is off screen.
        self._ship_pointer(c, view)

        # Toasts.
        ty0 = c.px(150)
        for i, t in enumerate(self.toasts):
            a = int(255 * min(1.0, t.time_left / 0.6))
            c.text(t.text, (w / 2, ty0 + i * c.px(34)), 22, t.color, "display", align="center", shadow=True, alpha=a)

        if not top:
            return
        # Context prompt.
        prompt, key = "", ""
        if near:
            prompt, key = "BOARD SHIP AND TAKE OFF", _key(self.app, "interact")
        else:
            structure = session.nearby_structure()
            if structure is not None:
                done = structure.id in session.discovered
                name = structure.definition.name.upper()
                prompt, key = (f"SURVEY {name}", _key(self.app, "interact")) if not done else (f"{name} (SURVEYED)", "")
        if prompt:
            self._prompt(c, prompt, key, h - c.px(150))
        if self.time < 8.0:
            k = lambda a: _key(self.app, a)  # noqa: E731
            self._hint(c, [(f"{k('thrust')} {k('rotate_left')} {k('reverse')} {k('rotate_right')}", "WALK"),
                           (k("sprint"), "SPRINT"), (k("leap"), "JUMP"), ("RMB", "LOOK"),
                           (k("interact"), "INTERACT"), (k("inventory"), "CARGO"), (k("pause"), "PAUSE")],
                       h - c.px(70), alpha=int(255 * min(1.0, (8.0 - self.time) / 1.0)))
        # Discovery card.
        if self.discovery is not None:
            found_d, left = self.discovery
            self._discovery_card(c, found_d, left)

    def _draw_cinema(self, c: Canvas, alpha: float) -> None:
        """Cinema bars, a caption for each beat, the new-world title card and the skip hint."""
        w, h = c.size
        cut = self.cut
        if cut is not None:
            t = self.cut_prev + (self.cut_t - self.cut_prev) * alpha
            bars = cut.letterbox(t)
        else:
            t = self.board_t
            bars = smooth(t / 0.4)
        bar = round(c.px(92) * bars)
        if bar > 0:
            c.fill_rect(pygame.Rect(0, 0, w, bar), (0, 0, 0), 255)
            c.fill_rect(pygame.Rect(0, h - bar, w, bar), (0, 0, 0), 255)
        reading = self.reading
        profile = reading.profile
        caption, sub, life = "", "", 1.0
        if cut is not None:
            if t < cut.touch:
                caption = f"Touchdown on {reading.name}" if cut.first else f"Returning to {reading.name}"
                sub = f"{profile.type_label}  ·  {profile.gravity:.2f} g  ·  {profile.atmosphere.label} atmosphere"
                life = min(1.0, t / 0.6, (cut.touch + 0.6 - t) / 0.6)
            elif cut.canopy_at <= t < cut.land_at + 0.4:
                caption = "Canopy open" if t < cut.jump_at else ""
                sub = ("Suit sealed  ·  " + ("air is breathable" if profile.atmosphere.breathable
                                              else f"{profile.temperature_c:+.0f} °C outside")) if t < cut.jump_at else ""
                life = min(1.0, (t - cut.canopy_at) / 0.4, (cut.jump_at - t) / 0.3)
        else:
            caption, life = "Boarding", min(1.0, t / 0.3)
        if caption and life > 0:
            a = int(255 * max(0.0, min(1.0, life)))
            c.text(caption, (w / 2, h - bar - c.px(96)), 30, UI["text_bright"], "display", align="center",
                   shadow=True, alpha=a)
            if sub:
                c.text(sub, (w / 2, h - bar - c.px(56)), 17, UI["text"], "medium", align="center", shadow=True,
                       alpha=a)
        if cut is not None and cut.first and t >= cut.shade_at - 0.9:
            self._new_world_card(c, t - (cut.shade_at - 0.9), cut.end - t, bar)
        hint_a = int(150 * bars)
        if hint_a > 10:
            key = _key(self.app, "leap")
            cap = c.key_cap(key, (w - c.px(150), h - bar / 2 - c.px(12)), 14)
            c.text("skip", (cap.right + c.px(8), h - bar / 2 - c.px(10)), 15, UI["text_dim"], "medium", alpha=hint_a)

    def _new_world_card(self, c: Canvas, shown: float, left: float, bar: int) -> None:
        """The title card over the vista on a first landing: the world's name and what it is."""
        w = c.width
        a = max(0.0, min(1.0, shown / 0.6, left / 0.5))
        if a <= 0.01:
            return
        reading = self.reading
        profile = reading.profile
        y = bar + c.px(70) - round((1.0 - ease_out(min(1.0, shown / 0.8))) * c.px(16))
        alpha = int(255 * a)
        c.text("NEW WORLD DISCOVERED", (w / 2, y), 16, UI["title"], "bold", align="center", shadow=True, alpha=alpha)
        tw = c.text_size("NEW WORLD DISCOVERED", 16, "bold")[0]
        for sgn in (-1, 1):
            x0 = w / 2 + sgn * (tw / 2 + c.px(18))
            c.line((x0, y + c.px(10)), (x0 + sgn * c.px(90), y + c.px(10)), UI["title"], 1)
        c.text(reading.name, (w / 2, y + c.px(28)), 54, UI["text_bright"], "display", align="center", shadow=True,
               alpha=alpha)
        biomes = ", ".join(BIOMES[b.biome].name for b in profile.biomes[:3])
        c.text(f"{profile.type_label}  ·  {biomes}", (w / 2, y + c.px(100)), 18, UI["text"], "medium",
               align="center", shadow=True, alpha=alpha)

    def _world_markers(self, c: Canvas, view: FrameView) -> None:
        """Small labels over sites within reach, so they can be found in the relief."""
        session = self.session
        ex = session.explorer
        for s in self.map.structures:
            cx, cy = s.centre_px()
            d = math.hypot(cx - ex.pos.x, cy - ex.pos.y)
            if d > 260 or d < 18:
                continue
            g = self.terrain.height_at(cx, cy)
            p = view.project_world(cx, cy, g + 14.0)
            if p is None or not (0 <= p[0] < c.width and 0 <= p[1] < c.height):
                continue
            found = s.id in session.discovered
            col = UI["text_dim"] if found else UI["highlight"]
            c.diamond((p[0], p[1]), c.px(6), col, 0 if not found else 2)
            c.text(s.definition.name if not found else f"{s.definition.name} ✓", (p[0], p[1] - c.px(30)), 15, col,
                   "medium", align="center", shadow=True)
            c.text(f"{d / 8:.0f} m", (p[0], p[1] + c.px(10)), 13, UI["text_dim"], "condensed", align="center",
                   shadow=True)

    def _ship_pointer(self, c: Canvas, view: FrameView) -> None:
        session = self.session
        ship = session.ship_pos
        ex = session.explorer
        g = self.terrain.height_at(ship.x, ship.y)
        p = view.project_world(ship.x, ship.y, g + 6.0)
        w, h = c.size
        on = p is not None and 0 <= p[0] < w and 0 <= p[1] < h
        label = f"SHIP {ex.pos.distance_to(ship) / 8:.0f} M"
        if on:
            return
        dx, dy, _ = view.screen_direction(ship.x, ship.y, g + 6.0)
        cx, cy = w / 2, h / 2
        reach = min((w / 2 - c.px(60)) / max(abs(dx), 1e-6), (h / 2 - c.px(110)) / max(abs(dy), 1e-6))
        px, py = cx + dx * reach, cy + dy * reach
        c.chevron((px, py), (dx, dy), c.px(14), UI["good"])
        tw = c.text_size(label, 16, "display")[0]
        lx = max(c.px(8) + tw / 2, min(w - tw / 2 - c.px(8), px - dx * c.px(46)))
        c.text(label, (lx, py - dy * c.px(34)), 16, UI["good"], "display", align="center", valign="middle",
               shadow=True)

    def _prompt(self, c: Canvas, text: str, key: str, y: float) -> None:
        w = c.width
        tw, th = c.text_size(text, 22, "display")
        kw = (c.text_size(key, 16, "bold")[0] + c.px(14) + c.px(12)) if key else 0
        pw = tw + kw + c.px(48)
        rect = pygame.Rect(round(w / 2 - pw / 2), round(y), pw, th + c.px(22))
        c.panel(rect, alpha=180, accent=UI["highlight"], glow=True)
        x = rect.x + c.px(24)
        if key:
            cap = c.key_cap(key, (x, rect.centery - c.px(13)), 16)
            x = cap.right + c.px(12)
        c.text(text, (x, rect.centery), 22, UI["text_bright"], "display", valign="middle")

    def _hint(self, c: Canvas, parts: list[tuple[str, str]], y: float, alpha: int = 255) -> None:
        if alpha <= 0:
            return
        widths = []
        for keys, label in parts:
            kw = sum(c.text_size(k, 14, "bold")[0] + c.px(14) + c.px(6) for k in keys.split())
            widths.append(kw + c.px(6) + c.text_size(label, 15, "medium")[0])
        gap = c.px(30)
        total = sum(widths) + gap * (len(parts) - 1)
        x = c.width / 2 - total / 2
        for (keys, label), width in zip(parts, widths):
            for k in keys.split():
                cap = c.key_cap(k, (x, y), 14)
                x = cap.right + c.px(6)
            c.text(label, (x + c.px(2), y + c.px(3)), 15, UI["text"], "medium", shadow=True, alpha=alpha)
            x = x + c.text_size(label, 15, "medium")[0] + gap + c.px(6)

    def _discovery_card(self, c: Canvas, found: Discovery, left: float) -> None:
        w = c.width
        pw = c.px(640)
        inner = pw - c.px(64)
        lines = c.wrap(found.finding, inner, 18)
        ph = c.px(96) + len(lines) * c.px(28)
        appear = ease_out((DISCOVERY_SECONDS - left) / 0.35)
        fade = min(1.0, left / 0.5)
        rect = pygame.Rect(round(w / 2 - pw / 2), round(c.px(260) - (1 - appear) * c.px(20)), pw, ph)
        if fade <= 0.05:
            return
        c.panel(rect, alpha=int(215 * fade), accent=UI["title"], glow=True)
        a = int(255 * fade)
        c.text("DISCOVERY", (rect.centerx, rect.y + c.px(16)), 14, UI["text_dim"], "bold", align="center", alpha=a)
        c.text(found.name, (rect.centerx, rect.y + c.px(38)), 28, UI["title"], "display", align="center", alpha=a)
        for i, line in enumerate(lines):
            c.text(line, (rect.centerx, rect.y + c.px(84) + i * c.px(28)), 18, UI["text"], align="center", alpha=a)

    def diagnostics(self) -> list[str]:
        painter_drawn = 0
        r = self.app.renderer
        if r is not None:
            painter_drawn = painter_for(r).last_chunks_drawn
        return [f"SURFACE {self.map.region_id}  CHUNKS {len(self.terrain.chunks)}/{len(self.terrain.all_keys)}  "
                f"DRAWN {painter_drawn}",
                f"POS {self.session.explorer.pos.x:.0f},{self.session.explorer.pos.y:.0f} "
                f"TILE {self.session.tile_under().name}"]
