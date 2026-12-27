"""The flight screen: reads the controls, and draws the newest view of the match. It decides nothing about the game."""

from __future__ import annotations

import math
import random
import time
from collections import deque
from typing import TYPE_CHECKING, Any

import pygame

from ..content import DASH, REPAIR, SHOCKWAVE
from ..netplay.client import View
from ..protocol.snapshots import ShipView
from ..simulation import blackout as bo
from ..simulation import heist as he
from ..simulation.presets import PRESETS
from ..simulation.ships import (ABILITY, ACTIVE, AIM_STEPS, BRAKE, DOWN, DOWNED, EXTRACTED, FIRE, GONE, INTERACT, LEFT, RIGHT, SCAN, TAU, TICK_RATE, UP)
from . import art
from .ui import Color, mix

if TYPE_CHECKING:
    from .main import App

ACTIONS = (("up", "Thrust up", UP, "w"), ("down", "Thrust down", DOWN, "s"), ("left", "Thrust left", LEFT, "a"), ("right", "Thrust right", RIGHT, "d"),
           ("brake", "Brake", BRAKE, "left shift"), ("fire", "Fire", FIRE, "mouse 1"), ("ability", "Use utility module", ABILITY, "mouse 3"),
           ("interact", "Tow, restart, leave, pass", INTERACT, "e"), ("scan", "Scan a wreck", SCAN, "f"), ("diagnostics", "Show connection details", 0, "f3"))
SPAN = 940.0  # world units from the top of the screen to the bottom


def bindings(settings: dict) -> dict[str, str]:
    return {name: settings["keys"].get(name, default) for name, _, _, default in ACTIONS}


def pressed_name(event: pygame.event.Event) -> str:
    if event.type == pygame.KEYDOWN:
        return pygame.key.name(event.key)
    return f"mouse {event.button}" if event.type == pygame.MOUSEBUTTONDOWN and event.button <= 5 else ""


def key_label(name: str) -> str:
    return {"mouse 1": "Left mouse", "mouse 2": "Middle mouse", "mouse 3": "Right mouse"}.get(name, name.title() if len(name) > 1 else name.upper())


def clock(seconds: float) -> str:
    seconds = max(0, math.ceil(seconds))
    return f"{seconds // 60}:{seconds % 60:02}"


def outcome_words(result: dict, team: int, heist: bool, you: dict | None = None) -> tuple[str, str]:
    """A headline and one sentence, for every way a match can end."""
    outcome = result["outcome"]
    if heist:
        if outcome == "draw":
            return "Draw", "Sudden death ran out with the score level."
        return ("Victory", "Your side made its deliveries.") if result["winner"] == team else ("Defeat", "The other side delivered first.")
    head, words = {
        "success": ("Everyone home", "The whole crew left through the gate with a rescue banked."),
        "partial": ("Partial extraction", "Some of the crew made it out; the rest were lost."),
        "destroyed": ("Crew lost", "Every ship was destroyed. Banked rescues stand; the salvage is gone."),
        "timeout": ("Out of time", "The last storm closed the sector. Banked rescues stand; the salvage is gone."),
    }.get(outcome, (outcome.title(), ""))
    if you and outcome == "partial":
        words = "You made it out; not everyone did." if you.get("extracted") else "You were lost. Banked rescues stand; your salvage is gone."
    return head, words


class Flight:
    def __init__(self, app: App, session: Any, tutorial: Any = None) -> None:
        self.app, self.session, self.tutorial = app, session, tutorial
        self.client = session.client
        self.preset = PRESETS[session.config["preset"]]
        self.team = self.client.roster[session.slot].team
        self.sky = art.Sky(app.ui.t, app.store.settings["effects"])
        self.rocks: list[pygame.Surface] = []
        self.zoom = 0.0
        self.cam: list[float] | None = None
        self.sparks: list[list] = []
        self.rings: list[list] = []
        self.feed: deque[tuple[float, str, Color]] = deque(maxlen=5)
        self.shots: set[int] = set()
        self.shake = 0.0
        self.menu = False
        self.over_at = 0.0
        self.phase = ""
        self.fps = 60.0
        self.last = time.monotonic()
        self.big: tuple[float, str, Color] | None = None  # a headline, until when

    # --- controls ---
    def read_controls(self, view: View) -> None:
        keys, mouse = pygame.key.get_pressed(), pygame.mouse.get_pressed(5)
        buttons = 0
        if not self.menu and self.session.phase == "playing" and self.app.focused:
            bound = self.app.bindings
            for name, _, bit, _ in ACTIONS:
                key = bound[name]
                if not bit:
                    continue
                if key.startswith("mouse "):
                    down = mouse[int(key[6:]) - 1]
                else:
                    try:
                        down = keys[pygame.key.key_code(key)]
                    except ValueError:
                        down = False
                buttons |= bit if down else 0
        x, y = pygame.mouse.get_pos()
        if view.me is not None and self.cam is not None:
            sx, sy = self.at(view.me.x, view.me.y)
            angle = math.atan2(y - sy, x - sx) if math.hypot(x - sx, y - sy) > 4 else view.me.angle
        else:
            angle = 0.0
        self.session.controls = (buttons, int(angle % TAU / TAU * AIM_STEPS) % AIM_STEPS)

    def handle(self, event: pygame.event.Event) -> None:
        name = pressed_name(event)
        if name == self.app.bindings["diagnostics"]:
            self.app.change_setting("diagnostics", not self.app.store.settings["diagnostics"])
        elif name == "escape":
            self.menu = not self.menu

    # --- geometry ---
    def at(self, x: float, y: float) -> tuple[float, float]:
        assert self.cam is not None
        return (x - self.cam[0]) * self.zoom + self.w / 2, (y - self.cam[1]) * self.zoom + self.h / 2

    def look(self, view: View, dt: float) -> None:
        ui = self.app.ui
        self.w, self.h = ui.surface.get_size()
        zoom = self.h / SPAN
        if zoom != self.zoom:
            self.zoom = zoom
            self.rocks = [art.rock(r.radius * zoom, i) for i, r in enumerate(self.client.world.rocks)]
        me = view.me
        if me is None:
            self.cam = self.cam or [0.0, 0.0]
            return
        if me.state in (GONE, EXTRACTED):  # watch someone who is still flying
            mates = [s for s in view.ships if s.id < 100 and s.id != me.id and s.state == ACTIVE and self.side(s) == "mate"]
            me = mates[0] if mates else me
        mx, my = pygame.mouse.get_pos()
        tx = me.x + me.vx * 0.22 + (mx - self.w / 2) / self.zoom * 0.16
        ty = me.y + me.vy * 0.22 + (my - self.h / 2) / self.zoom * 0.16
        if self.cam is None or math.hypot(tx - self.cam[0], ty - self.cam[1]) > 900:
            self.cam = [tx, ty]
        k = 1 - math.exp(-dt * 7)
        self.cam[0] += (tx - self.cam[0]) * k
        self.cam[1] += (ty - self.cam[1]) * k
        if self.shake > 0.3 and self.app.store.settings["shake"]:
            self.cam[0] += random.uniform(-1, 1) * self.shake
            self.cam[1] += random.uniform(-1, 1) * self.shake
        self.shake *= math.exp(-dt * 9)

    def side(self, s: ShipView) -> str:
        if s.id >= 100:
            return "foe"
        return "mate" if self.client.roster[s.id].team == self.team else "foe"

    # --- a frame ---
    def draw(self, now: float) -> None:
        dt, self.last = min(0.1, now - self.last), now
        self.fps += ((1 / dt if dt else 60) - self.fps) * 0.05
        ui = self.app.ui
        view = self.client.view(now)
        self.look(view, dt)
        self.read_controls(view)
        self.hear(view)
        self.sky.draw(ui.surface, *self.cam, self.zoom)
        if view.ships:
            world = self.client.world
            tick = int(view.tick)
            if world.mode == "blackout":
                self.draw_storm_ground(view)
            self.draw_bounds(world)
            self.draw_rocks(world, max(0, tick))
            (self.draw_blackout if world.mode == "blackout" else self.draw_heist)(view, now)
            self.draw_shots(view)
            for s in view.ships:
                self.draw_ship(s, view, dt)
            self.draw_sparks(dt)
            if world.mode == "blackout":
                self.draw_storm_air(view)
            self.draw_markers(view)
            self.hud(view, now)
        self.overlays(view, now)

    def draw_bounds(self, world: Any) -> None:
        bx, by = world.bounds
        a, b = self.at(-bx, -by), self.at(bx, by)
        pygame.draw.rect(self.app.ui.surface, mix(self.app.ui.t.space, self.app.ui.t.foe, 0.4), (a[0], a[1], b[0] - a[0], b[1] - a[1]), 2)

    def draw_rocks(self, world: Any, tick: int) -> None:
        for i, rock in enumerate(world.rocks):
            x, y, r, *_ = rock.at(tick)
            sx, sy = self.at(x, y)
            m = r * self.zoom * 1.2
            if -m < sx < self.w + m and -m < sy < self.h + m:
                image = self.rocks[i]
                self.app.ui.surface.blit(image, (sx - image.get_width() / 2, sy - image.get_height() / 2))

    # --- Blackout Run ---
    def lanes(self, view: View) -> list:
        world = self.client.world
        world.wave = view.mode["wave"]
        return world.lanes()

    def draw_storm_ground(self, view: View) -> None:
        """The safe channels: faint in calm, bright when they matter. Edges and arrows show them without any colour."""
        surface, t = self.app.ui.surface, self.app.ui.t
        phase = view.mode["phase"]
        glow = {"calm": 0.05, "warning": 0.2, "storm": 0.26}[phase]
        if phase == "storm":
            surface.fill((22, 10, 36), special_flags=pygame.BLEND_RGB_ADD)
        half = bo.CHANNEL_HALF
        edge = mix(t.space, t.friend, min(0.8, 0.12 + glow * 2.4))
        lanes = self.lanes(view)
        # The light in the channels is added to what is behind it, from a small picture stretched over the screen.
        small = pygame.Surface((int(self.w) // 6 + 1, int(self.h) // 6 + 1))
        fill = mix((0, 0, 0), t.friend, glow)
        for lane in lanes:
            for a, b in zip(lane, lane[1:], strict=False):
                length = math.hypot(b[0] - a[0], b[1] - a[1]) or 1
                nx, ny = -(b[1] - a[1]) / length * half, (b[0] - a[0]) / length * half
                corners = ((a[0] + nx, a[1] + ny), (b[0] + nx, b[1] + ny), (b[0] - nx, b[1] - ny), (a[0] - nx, a[1] - ny))
                pygame.draw.polygon(small, fill, [(px / 6, py / 6) for px, py in (self.at(*c) for c in corners)])
            for p in lane:
                px, py = self.at(*p)
                pygame.draw.circle(small, fill, (px / 6, py / 6), half * self.zoom / 6)
        gx, gy = self.at(*bo.GATE)
        pygame.draw.circle(small, mix((0, 0, 0), t.signal, 0.13), (gx / 6, gy / 6), bo.GATE_RADIUS * self.zoom / 6)
        surface.blit(pygame.transform.smoothscale(small, (small.get_width() * 6, small.get_height() * 6)), (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        for lane in lanes:
            for a, b in zip(lane, lane[1:], strict=False):
                length = math.hypot(b[0] - a[0], b[1] - a[1]) or 1
                nx, ny = -(b[1] - a[1]) / length * half, (b[0] - a[0]) / length * half
                quad = [self.at(a[0] + nx, a[1] + ny), self.at(b[0] + nx, b[1] + ny), self.at(b[0] - nx, b[1] - ny), self.at(a[0] - nx, a[1] - ny)]
                pygame.draw.aaline(surface, edge, quad[0], quad[1])
                pygame.draw.aaline(surface, edge, quad[2], quad[3])
        if phase != "calm":
            for lane in lanes:
                for a, b in zip(lane, lane[1:], strict=False):
                    length = math.hypot(b[0] - a[0], b[1] - a[1])
                    for i in range(1, int(length // 180) + 1):
                        k = i * 180 / length
                        x, y = self.at(b[0] + (a[0] - b[0]) * k, b[1] + (a[1] - b[1]) * k)
                        if 0 < x < self.w and 0 < y < self.h:
                            angle = math.atan2(a[1] - b[1], a[0] - b[0])
                            pygame.draw.lines(surface, edge, False, art.turn([(-0.5, -0.8), (0.5, 0), (-0.5, 0.8)], x, y, 11 * self.zoom, angle), 2)

    def draw_storm_air(self, view: View) -> None:
        if view.mode["phase"] != "storm":
            return
        surface, t, effects = self.app.ui.surface, self.app.ui.t, self.app.store.settings["effects"]
        rng = random.Random(int(time.monotonic() * 20))
        for _ in range({"low": 14, "medium": 40, "high": 80}[effects]):
            x, y, n = rng.uniform(0, self.w), rng.uniform(0, self.h), rng.uniform(20, 90) * self.zoom
            pygame.draw.aaline(surface, mix(t.space, t.storm, rng.uniform(0.25, 0.7)), (x, y), (x - n, y + n * 0.25))
        if self.app.store.settings["flashes"] and rng.random() < 0.03:
            surface.fill((34, 24, 48), special_flags=pygame.BLEND_RGB_ADD)
        me = view.me
        if me and me.state == ACTIVE and not self.client.world.sheltered(me.x, me.y):
            pygame.draw.rect(surface, t.storm, (0, 0, self.w, self.h), max(4, int(9 * self.app.ui.s)))

    def draw_blackout(self, view: View, now: float) -> None:
        ui, t, surface = self.app.ui, self.app.ui.t, self.app.ui.surface
        me = view.me
        x, y = self.at(*bo.GATE)
        r = bo.GATE_RADIUS * self.zoom
        if -r < x < self.w + r:
            pygame.draw.circle(surface, t.signal, (x, y), r, 2)
            for i in range(12):
                a = now * 0.2 + math.tau * i / 12
                pygame.draw.circle(surface, t.signal, (x + math.cos(a) * r, y + math.sin(a) * r), 3)
            ui.text(x / ui.s, (y - r) / ui.s + 12, "Extraction gate", 15, t.signal, align="center")
        for _id, wx, wy, scan, pod in view.mode["wrecks"]:
            x, y = self.at(wx, wy)
            if not (-200 < x < self.w + 200 and -200 < y < self.h + 200):
                continue
            color = t.signal if scan < 100 else mix(t.dim, t.space, 0.35)
            hulk = [(-1.4, 0.5), (-0.9, -0.5), (-0.2, -0.3), (0.1, -0.8), (0.9, -0.55), (1.5, 0.1), (0.7, 0.55), (0.2, 0.3), (-0.5, 0.75)]
            points = art.turn(hulk, x, y, 44 * self.zoom, wx % 6.28)
            pygame.draw.polygon(surface, (44, 48, 68), points)
            pygame.draw.aalines(surface, color, True, points)
            if scan < 100 and me is not None:
                near = math.hypot(wx - me.x, wy - me.y) < bo.SCAN_RANGE
                if near or scan:
                    pygame.draw.circle(surface, mix(t.space, t.signal, 0.4), (x, y), 66 * self.zoom, 3)
                    if scan:
                        pygame.draw.arc(surface, t.signal, (x - 66 * self.zoom, y - 66 * self.zoom, 132 * self.zoom, 132 * self.zoom), math.pi / 2,
                                        math.pi / 2 + math.tau * scan / 100, 5)
                if near and self.session.controls[0] & SCAN:
                    pygame.draw.aaline(surface, t.signal, self.at(me.x, me.y), (x, y))
            elif scan >= 100:
                ui.text(x / ui.s, y / ui.s + 46 * self.zoom / ui.s, "empty" if not pod else "pod released", 12, t.dim, align="center")
        ships = {s.id: s for s in view.ships}
        for _id, px, py, carrier in view.mode["pods"]:
            x, y = self.at(px, py)
            if carrier in ships:
                pygame.draw.aaline(surface, t.signal, self.at(ships[carrier].x, ships[carrier].y), (x, y))
            pygame.draw.circle(surface, mix(t.space, t.signal, 0.35 + 0.15 * math.sin(now * 5)), (x, y), 24 * self.zoom)
            art.symbol(surface, "pod", x, y, 14 * self.zoom, t.signal, 3)

    # --- Signal Heist ---
    def draw_heist(self, view: View, now: float) -> None:
        ui, t, surface = self.app.ui, self.app.ui.t, self.app.ui.surface
        for team, (ux, uy) in enumerate(he.UPLINKS):
            x, y = self.at(ux, uy)
            r = he.UPLINK_RADIUS * self.zoom
            mine = team == self.team
            color = t.friend if mine else t.foe
            pygame.draw.circle(surface, mix(t.space, color, 0.14), (x, y), r)
            pygame.draw.circle(surface, color, (x, y), r, 3 if mine else 1)
            art.symbol(surface, "uplink", x, y, 30 * self.zoom, color, 3)
            ui.text(x / ui.s, (y + r) / ui.s + 6, "Your uplink" if mine else "Their uplink", 14, color, align="center")
        mode = view.mode
        if mode["carrier"] != -2:
            at = next(((s.x, s.y) for s in view.ships if s.id == mode["carrier"]), mode["core"])
            x, y = self.at(*at)
            pulse = 0.5 + 0.5 * math.sin(now * 6)
            pygame.draw.circle(surface, mix(t.space, t.signal, 0.3 + 0.2 * pulse), (x, y), (he.CORE_RADIUS + 6 * pulse) * self.zoom, 2)
            if mode["carrier"] == -1:
                art.symbol(surface, "core", x, y, 24 * self.zoom, t.signal, 3)

    # --- ships and what flies between them ---
    def draw_ship(self, s: ShipView, view: View, dt: float) -> None:
        if s.state in (GONE, EXTRACTED):
            return
        ui, t, surface = self.app.ui, self.app.ui.t, self.app.ui.surface
        x, y = self.at(s.x, s.y)
        if not (-120 < x < self.w + 120 and -120 < y < self.h + 120):
            return
        mine, side = s.id == self.session.slot, self.side(s)
        color = t.foe if side == "foe" else t.friend
        stats = self.client.world.ships[s.id].stats if s.id in self.client.world.ships else None
        r = (stats.radius if stats else 14 if s.kind == "raider" else 19) * self.zoom * 1.25  # drawn a little larger than it is hit
        paint = art.PAINT.get(self.client.roster[s.id].paint, art.PAINT["dusk"]) if s.id < 100 else (126, 74, 84)
        buttons = self.session.controls[0] if mine else 0
        speed = math.hypot(s.vx, s.vy)
        if s.state == ACTIVE:
            power = 1.0 if buttons & 15 else 0.0 if mine else min(1.0, speed / 260)
            heading = math.atan2(s.vy, s.vx) if speed > 40 else s.angle
            art.flame(surface, x, y, r, s.angle if mine and not buttons & 15 else heading if not mine else self.push(buttons), power, mix(color, (255, 150, 70), 0.5))
        art.ship(surface, s.kind, x, y, r, s.angle, paint, t.text if mine else color, s.state == DOWNED)
        if s.shield > 0.02 and s.state == ACTIVE:
            pygame.draw.circle(surface, mix(t.space, (120, 190, 255), 0.25 + 0.5 * s.shield), (x, y), r * 1.75, 1 + int(s.shield * 2))
        if s.guard:
            pygame.draw.circle(surface, t.text, (x, y), r * 2.1, 1)
        if s.beam != 65535:
            to = next((o for o in view.ships if o.id == s.beam), None)
            if to is not None:
                end = self.at(to.x, to.y) if to.id != s.id else (x, y - r)
                pygame.draw.line(surface, t.good, (x, y), end, 3)
                pygame.draw.circle(surface, t.good, end, r * 1.3, 2)
        if s.state == DOWNED:
            pygame.draw.circle(surface, t.foe, (x, y), r * 2.2, 2)
            pygame.draw.arc(surface, t.good, (x - r * 2.2, y - r * 2.2, r * 4.4, r * 4.4), math.pi / 2, math.pi / 2 + math.tau * s.progress, 5)
            ui.text(x / ui.s, (y - r * 2.2) / ui.s - 22, f"Down: {s.seconds} s", 14, t.foe, True, "center")
        elif s.progress > 0.01:
            pygame.draw.arc(surface, t.signal, (x - r * 2.4, y - r * 2.4, r * 4.8, r * 4.8), math.pi / 2, math.pi / 2 + math.tau * s.progress, 5)
        if mine:
            if self.app.pref("aim_line") and s.state == ACTIVE:
                a = self.session.controls[1] / AIM_STEPS * TAU
                for i in range(3, 12):
                    pygame.draw.circle(surface, mix(t.space, t.text, 0.55 - i * 0.035), (x + math.cos(a) * i * 26 * self.zoom, y + math.sin(a) * i * 26 * self.zoom), 1)
            return
        top = y / ui.s - r * 2.4 / ui.s
        art.symbol(surface, "mate" if side == "mate" else "foe", x, top * ui.s, 6 * ui.s, color, max(1, int(2 * ui.s)))
        if s.id < 100:
            ui.text(x / ui.s, top - 26, self.client.roster[s.id].callsign, 13, color, align="center")
        if s.hull < 0.999 and s.state == ACTIVE:
            ui.bar((x / ui.s - 20, y / ui.s + r * 2 / ui.s, 40, 4), s.hull, color)

    @staticmethod
    def push(buttons: int) -> float:
        return math.atan2(bool(buttons & DOWN) - bool(buttons & UP), bool(buttons & RIGHT) - bool(buttons & LEFT))

    def draw_shots(self, view: View) -> None:
        """Your side's shots are streaks; hostile ones are beads."""
        t, surface, z = self.app.ui.t, self.app.ui.surface, self.zoom
        for _id, team, x, y, a in view.shots:
            sx, sy = self.at(x, y)
            if team == self.team:
                pygame.draw.line(surface, t.friend, (sx, sy), (sx - math.cos(a) * 20 * z, sy - math.sin(a) * 20 * z), max(2, int(3 * z)))
            else:
                pygame.draw.circle(surface, t.foe, (sx, sy), max(3, 5 * z))
                pygame.draw.circle(surface, t.text, (sx, sy), max(1, 2 * z))

    def burst(self, x: float, y: float, n: int, speed: float, color: Color, life: float = 0.6) -> None:
        n = {"low": n // 4, "medium": n // 2, "high": n}[self.app.store.settings["effects"]]
        for _ in range(n):
            a, v = random.uniform(0, math.tau), random.uniform(0.2, 1) * speed
            self.sparks.append([x, y, math.cos(a) * v, math.sin(a) * v, life * random.uniform(0.5, 1), life, color])
        del self.sparks[:-400]

    def draw_sparks(self, dt: float) -> None:
        surface, space = self.app.ui.surface, self.app.ui.t.space
        for p in self.sparks:
            p[0] += p[2] * dt
            p[1] += p[3] * dt
            p[4] -= dt
        self.sparks = [p for p in self.sparks if p[4] > 0]
        for x, y, _, _, left, life, color in self.sparks:
            sx, sy = self.at(x, y)
            surface.fill(mix(space, color, left / life), (sx, sy, max(2, 3 * self.zoom), max(2, 3 * self.zoom)))
        for ring in self.rings:
            ring[2] += dt * ring[3]
            if ring[2] < ring[4]:
                pygame.draw.circle(surface, mix(space, ring[5], 1 - ring[2] / ring[4]), self.at(ring[0], ring[1]), ring[2] * self.zoom, 3)
        self.rings = [r for r in self.rings if r[2] < r[4]]

    # --- what happened ---
    def hear(self, view: View) -> None:
        t, play = self.app.ui.t, self.app.sounds.play
        me = view.me
        ships = {s.id: s for s in view.ships}

        def near(x: float, y: float) -> float:
            return max(0.0, 1 - math.hypot(x - self.cam[0], y - self.cam[1]) / 1300) if self.cam else 0.0

        ids = {s[0] for s in view.shots}
        fresh = [s for s in view.shots if s[0] not in self.shots]
        self.shots = ids
        for _, team, x, y, _ in fresh[:3]:
            play("fire" if team == self.team else "foe_fire", near(x, y) * 0.7)
        names = {slot: ("You" if slot == self.session.slot else p.callsign) for slot, p in self.client.roster.items()}

        def who(i: int) -> str:
            return names.get(i, "A raider")

        def side_color(i: int) -> Color:
            return t.friend if i in self.client.roster and self.client.roster[i].team == self.team else t.foe

        for kind, *a in self.client.take_events():
            s = ships.get(a[0]) if a and isinstance(a[0], int) else None
            if kind == "hit" and s is not None:
                self.burst(s.x, s.y, 7, 190, t.text, 0.3)
                play("hit", near(s.x, s.y) * 0.6)
                if me and s.id == me.id:
                    self.shake = min(14, self.shake + a[2] * 0.5)
            elif kind in ("destroyed", "downed"):
                if s is not None:
                    self.burst(s.x, s.y, 60, 330, (255, 170, 90), 0.9)
                    self.rings.append([s.x, s.y, 10, 420, 190, t.signal])
                    play("boom", near(s.x, s.y))
                if a[0] in names and kind == "destroyed":
                    self.say(f"{who(a[0])} {'were' if who(a[0]) == 'You' else 'was'} destroyed" + (f" by {who(a[1]).lower() if a[1] in names and a[1] == self.session.slot else who(a[1])}"
                             if a[1] >= 0 else ""), side_color(a[0]))
                elif kind == "downed":
                    self.say(f"{who(a[0])} {'are' if who(a[0]) == 'You' else 'is'} down: hold {self.key('interact')} beside them to restart", t.foe)
            elif kind == "restarted":
                self.say(f"{who(a[0])} {'are' if who(a[0]) == 'You' else 'is'} flying again", t.good)
                play("ready", 0.6)
            elif kind == "lost":
                self.say(f"{who(a[0])} {'are' if who(a[0]) == 'You' else 'is'} lost", t.foe)
            elif kind == "scanned":
                self.say(f"{who(a[0])} scanned a wreck: " + ("a pod is loose!" if a[2] else "salvage, but no pod"), t.signal if a[2] else t.dim)
                play("scan")
            elif kind == "tow":
                self.say(f"{who(a[0])} {'have' if who(a[0]) == 'You' else 'has'} the pod in tow", t.signal)
                play("tow")
            elif kind == "dropped":
                self.say(f"{who(a[0])} let go of the pod", t.dim)
            elif kind == "banked":
                self.headline("Pod rescued", t.good)
                play("bank")
            elif kind == "extracted":
                self.say(f"{who(a[0])} {'are' if who(a[0]) == 'You' else 'is'} home", t.good)
                play("bank", 0.7)
            elif kind == "wave":
                self.headline(f"Wave {a[0]}: new wrecks on the scanner", t.signal)
                play("wave")
            elif kind == "stolen":
                mine = a[0] == self.session.slot
                self.say(f"{who(a[0])} {'have' if mine else 'has'} the core", side_color(a[0]))
                play("tow")
            elif kind == "core_loose":
                self.say("The core is loose", t.signal)
            elif kind == "core_reset":
                self.say("The core went back to the middle", t.dim)
            elif kind == "delivered":
                ours = a[1] == self.team
                self.headline(f"{who(a[0])} delivered: {a[2 + self.team]} – {a[3 - self.team]}", t.good if ours else t.foe)
                play("bank" if ours else "bad")
            elif kind == "sudden_death":
                self.headline("Sudden death: the next delivery wins", t.signal)
                play("warn")
            elif kind == "left":
                self.say(f"{who(a[0])} left the match", t.dim)
            elif kind == "dash" and s is not None:
                self.burst(s.x, s.y, 18, 160, t.friend, 0.4)
                play("dash", near(s.x, s.y))
            elif kind == "shockwave" and s is not None:
                self.rings.append([s.x, s.y, 20, 700, 300, t.text])
                play("boom", near(s.x, s.y) * 0.6)
            elif kind == "overheat" and me and a[0] == me.id:
                self.say("Weapon overheated: it fires again once it has cooled", t.foe)
                play("bad", 0.6)
        phase = view.mode.get("phase", "")
        if phase != self.phase:
            if phase == "warning":
                self.headline("Storm coming: get to a marked channel or the gate", t.signal)
                play("warn")
            elif phase == "storm":
                play("storm")
            self.phase = phase

    def say(self, text: str, color: Color) -> None:
        self.feed.append((time.monotonic(), text, color))

    def headline(self, text: str, color: Color) -> None:
        self.big = (time.monotonic() + 3.2, text, color)

    def key(self, action: str) -> str:
        return key_label(self.app.bindings[action])

    # --- where things are ---
    def targets(self, view: View) -> list[tuple[float, float, str, Color, str]]:
        """What is worth pointing at: ``(x, y, symbol, colour, words)``."""
        t, mode, me, out = self.app.ui.t, view.mode, view.me, []
        for s in view.ships:
            if s.id < 100 and s.id != self.session.slot and s.state in (ACTIVE, DOWNED) and self.side(s) == "mate":
                out.append((s.x, s.y, "down" if s.state == DOWNED else "mate", t.foe if s.state == DOWNED else t.friend, self.client.roster[s.id].callsign))
        if "wave" in mode:
            towing = me is not None and me.carry
            out += [(x, y, "pod", t.signal, "Pod") for _, x, y, carrier in mode["pods"] if carrier < 0]
            if not towing:
                out += [(x, y, "wreck", t.signal, "Wreck") for _, x, y, scan, _ in mode["wrecks"] if scan < 100]
            if towing or mode["banked"] or mode["phase"] != "calm":
                out.append((*bo.GATE, "gate", t.signal, "Gate"))
        else:
            mine = he.UPLINKS[self.team]
            if mode["carrier"] == self.session.slot:
                out.append((*mine, "uplink", t.friend, "Your uplink"))
            elif mode["carrier"] == -1:
                out.append((*mode["core"], "core", t.signal, "Core"))
            elif mode["carrier"] >= 0:
                s = next((s for s in view.ships if s.id == mode["carrier"]), None)
                if s is not None and self.side(s) == "foe":
                    out.append((s.x, s.y, "core", t.foe, "They have the core"))
        return out

    def draw_markers(self, view: View) -> None:
        """An arrow at the edge of the screen for everything that matters and can't be seen."""
        ui, surface = self.app.ui, self.app.ui.surface
        me = view.me
        if me is None:
            return
        mx, my = self.w / 2 - 74 * ui.s, self.h / 2 - 96 * ui.s
        for x, y, name, color, words in self.targets(view):
            sx, sy = self.at(x, y)
            dx, dy = sx - self.w / 2, sy - self.h / 2
            if abs(dx) < mx + 40 * ui.s and abs(dy) < my + 40 * ui.s:
                continue
            k = min(mx / max(1, abs(dx)), my / max(1, abs(dy)))
            ex, ey = self.w / 2 + dx * k, self.h / 2 + dy * k
            a = math.atan2(dy, dx)
            pygame.draw.circle(surface, mix(ui.t.space, color, 0.2), (ex, ey), 17 * ui.s)
            art.symbol(surface, name, ex, ey, 9 * ui.s, color, max(1, int(2 * ui.s)))
            pygame.draw.polygon(surface, color, art.turn([(1, 0), (0, 0.6), (0, -0.6)], ex + math.cos(a) * 20 * ui.s, ey + math.sin(a) * 20 * ui.s, 9 * ui.s, a))
            ui.text(ex / ui.s, ey / ui.s + 20, f"{words}  {math.hypot(x - me.x, y - me.y) / 10:.0f} m", 12, color, align="center")

    # --- the instruments ---
    def hud(self, view: View, now: float) -> None:
        ui, t, me = self.app.ui, self.app.ui.t, view.me
        k = self.app.pref("hud_scale")
        if me is None:
            return
        self.instruments(me, k)
        self.minimap(view, k)
        self.crew(view, k)
        (self.storm_clock if "wave" in view.mode else self.score_board)(view, k, now)
        if self.big and now < self.big[0]:
            ui.text(ui.w / 2, 168, self.big[1], 30, self.big[2], True, "center")
        y = ui.h - 250 * k
        for at, words, color in reversed(self.feed):
            if now - at < 7:
                ui.text(ui.w - 20, y, words, 14 * k, color, align="right")
                y -= 21 * k
        prompt = self.prompt(view)
        if prompt:
            w = ui.measure(prompt, 17 * k, True) + 40
            ui.panel((ui.w / 2 - w / 2, ui.h - 116 * k, w, 36 * k), t.panel, t.signal, 9)
            ui.text(ui.w / 2, ui.h - 116 * k + 7 * k, prompt, 17 * k, t.text, True, "center")
        if self.app.store.settings["diagnostics"]:
            self.diagnostics(view)

    def instruments(self, me: ShipView, k: float) -> None:
        ui, t = self.app.ui, self.app.ui.t
        spec = self.client.roster[self.session.slot]
        stats = self.client.world.ships[self.session.slot].stats
        x, y, w = 20, ui.h - 132 * k, 270 * k
        ui.panel((x, y, w + 24, 114 * k), t.panel, t.line)
        tool = {REPAIR: "Repair beam", DASH: "Dash", SHOCKWAVE: "Shockwave"}[stats.utility]
        gun = "Weapon off: towing" if me.carry and self.preset.mode == "blackout" else "OVERHEATED" if me.hot else "Heat"
        rows = (("Hull", me.hull, t.good if me.hull > 0.35 else t.foe, f"{me.hull * stats.hull:.0f}"), ("Shield", me.shield, (120, 190, 255), f"{me.shield * stats.shield:.0f}"),
                (gun, me.heat, t.foe if me.hot or me.heat > 0.75 else t.signal, f"{me.heat * 100:.0f}%"), (tool, me.charge, t.friend, f"{me.charge * 100:.0f}%"))
        for i, (label, value, color, number) in enumerate(rows):
            at = y + 9 * k + i * 25 * k
            ui.text(x + 12, at, label, 13 * k, t.foe if label in ("OVERHEATED",) else t.dim)
            ui.text(x + w + 12, at, number, 13 * k, t.text, align="right")
            ui.bar((x + 12, at + 17 * k, w, 5 * k), value, color)
        _ = spec

    def crew(self, view: View, k: float) -> None:
        ui, t = self.app.ui, self.app.ui.t
        ships = {s.id: s for s in view.ships}
        y = 20.0
        for slot, spec in self.client.roster.items():
            if spec.team != self.team or slot == self.session.slot:
                continue
            s = ships.get(slot)
            ui.panel((20, y, 210 * k, 40 * k), t.panel, t.line, 9)
            words, color = "no signal", t.dim
            if s is not None:
                words, color = {ACTIVE: ("", t.friend), DOWNED: (f"down {s.seconds} s", t.foe), GONE: (f"back in {s.seconds} s" if self.preset.mode == "heist" else "lost", t.dim),
                                EXTRACTED: ("home", t.good)}[s.state]
                if s.left:
                    words, color = "left", t.dim
                elif s.carry and s.state == ACTIVE:
                    words = "towing" if self.preset.mode == "blackout" else "has the core"
                art.symbol(ui.surface, "down" if s.state == DOWNED else "mate", (20 + 16 * k) * ui.s, (y + 14 * k) * ui.s, 6 * k * ui.s, color)
                if s.state == ACTIVE:
                    ui.bar((20 + 12 * k, y + 29 * k, 186 * k, 4 * k), s.hull, t.good if s.hull > 0.35 else t.foe)
            ui.text(20 + 32 * k, y + 5 * k, spec.callsign, 14 * k, t.text, width=100 * k)
            ui.text(20 + 198 * k, y + 5 * k, words, 13 * k, color, align="right")
            y += 46 * k

    def storm_clock(self, view: View, k: float, now: float) -> None:
        ui, t, mode = self.app.ui, self.app.ui.t, view.mode
        phase, left, banked = mode["phase"], mode["left"], mode["banked"]
        cx, w = ui.w / 2, 330 * k
        color = {"calm": t.dim, "warning": t.signal, "storm": t.storm}[phase]
        ui.panel((cx - w / 2, 14, w, 62 * k), t.panel, color if phase != "calm" else t.line)
        words = {"calm": "Next storm in", "warning": "STORM IN", "storm": "STORM: stay in a channel"}[phase]
        if phase == "calm":
            left += bo.WARNING / TICK_RATE
        big = phase == "warning" and now % 1 < 0.5
        ui.text(cx - w / 2 + 44 * k, 20, words, 14 * k, color, phase != "calm")
        ui.text(cx - w / 2 + 44 * k, 38, clock(left), 25 * k, t.text if big else color, True)
        art.symbol(ui.surface, "storm", (cx - w / 2 + 23 * k) * ui.s, (14 + 31 * k) * ui.s, 15 * k * ui.s, color)
        ui.text(cx + w / 2 - 14 * k, 20, f"Wave {mode['wave']} of {bo.WAVES}", 14 * k, t.dim, align="right")
        ui.text(cx + w / 2 - 14 * k, 40, f"{len(banked)} rescued", 18 * k, t.good if banked else t.dim, True, "right")
        me = view.me
        if banked and me is not None and me.state in (ACTIVE, DOWNED):
            # The choice the whole mission turns on, with its numbers.
            y, w = 14 + 70 * k, 540 * k
            bonus, isotope = sum(25 * (p - 1) for p in banked), sum(p - 1 for p in banked)
            ui.panel((cx - w / 2, y, w, 50 * k), t.panel, t.line, 9)
            ui.text(cx - w / 2 + 14 * k, y + 5 * k, "Leave now", 14 * k, t.good, True)
            ui.text(cx - w / 2 + 14 * k, y + 25 * k, f"keep your salvage, +{bonus} cr, {isotope} isotope", 13 * k, t.text)
            wave = mode["wave"] + 1
            if wave <= bo.WAVES:
                ui.text(cx + 16 * k, y + 5 * k, f"Stay for wave {wave}", 14 * k, t.storm, True)
                burn = (bo.STORM_DAMAGE + bo.STORM_GROWTH * (wave - 1)) / (bo.STORM_DAMAGE + bo.STORM_GROWTH * (wave - 2)) - 1
                ui.text(cx + 16 * k, y + 25 * k, f"+{25 * (wave - 1)} cr, {wave - 1} isotope a pod; storm +{burn:.0%}", 13 * k, t.text)
            else:
                ui.text(cx + 16 * k, y + 5 * k, "No more waves", 14 * k, t.storm, True)
                ui.text(cx + 16 * k, y + 25 * k, "after this the storm never ends", 13 * k, t.text)

    def score_board(self, view: View, k: float, now: float) -> None:
        ui, t, mode = self.app.ui, self.app.ui.t, view.mode
        ours, theirs = mode["score"][self.team], mode["score"][1 - self.team]
        cx, w = ui.w / 2, 330 * k
        played = max(0, mode["tick"] - he.COUNTDOWN)
        sudden = played >= he.REGULATION
        left = (he.REGULATION + (he.SUDDEN_DEATH if sudden else 0) - played) / TICK_RATE
        ui.panel((cx - w / 2, 14, w, 60 * k), t.panel, t.signal if sudden else t.line)
        for side, score, color, label in ((-1, ours, t.friend, "Us"), (1, theirs, t.foe, "Them")):
            ui.text(cx + side * 120 * k, 18, label, 13 * k, color, align="center")
            ui.text(cx + side * 120 * k, 32, str(score), 27 * k, color, True, "center")
            for i in range(he.TARGET):
                spot = ((cx + side * (62 + i * 14) * k) * ui.s, (14 + 40 * k) * ui.s)
                pygame.draw.circle(ui.surface, color if i < score else t.raised, spot, 5 * k * ui.s)
        ui.text(cx, 18, "Sudden death" if sudden else f"First to {he.TARGET}", 13 * k, t.signal if sudden else t.dim, align="center")
        ui.text(cx, 32, clock(left), 24 * k, t.text, True, "center")
        if mode["tick"] <= he.COUNTDOWN:
            ui.text(cx, ui.h * 0.3, str(math.ceil((he.COUNTDOWN - mode["tick"] + 1) / TICK_RATE)), 80, t.signal, True, "center")
        carrier = mode["carrier"]
        words, color = "The core is loose", t.signal
        if carrier == self.session.slot:
            words, color = ("You have the core. They can see you now!" if mode["revealed"] else "You have the core: take it to your uplink"), t.signal
        elif carrier >= 0:
            mate = self.client.roster[carrier].team == self.team
            words, color = (f"{self.client.roster[carrier].callsign} has the core: escort them", t.friend) if mate else (f"{self.client.roster[carrier].callsign} has the core: stop them", t.foe)
        elif carrier == -2:
            words, color = "They have the core, off your sensors", t.foe
        ui.text(cx, 14 + 66 * k, words, 15 * k, color, align="center")

    def minimap(self, view: View, k: float) -> None:
        ui, t = self.app.ui, self.app.ui.t
        bx, by = self.client.world.bounds
        w = 232 * k
        h = w * by / bx
        x, y = ui.w - 20 - w, ui.h - 20 - h
        ui.panel((x - 6, y - 6, w + 12, h + 12), t.panel, t.line)

        def spot(px: float, py: float) -> tuple[float, float]:
            return (x + (px + bx) / (2 * bx) * w) * ui.s, (y + (py + by) / (2 * by) * h) * ui.s

        if "wave" in view.mode:
            color = mix(t.panel, t.friend, 0.25 if view.mode["phase"] == "calm" else 0.6)
            for lane in self.lanes(view):
                pygame.draw.lines(ui.surface, color, False, [spot(min(bx, a), b) for a, b in lane], max(2, int(9 * k * ui.s)))
            art.symbol(ui.surface, "gate", *spot(*bo.GATE), 7 * k * ui.s, t.signal)
            for _, a, b, scan, _pod in view.mode["wrecks"]:
                art.symbol(ui.surface, "wreck", *spot(a, b), 5 * k * ui.s, t.signal if scan < 100 else t.line, 1)
            for _, a, b, _c in view.mode["pods"]:
                art.symbol(ui.surface, "pod", *spot(a, b), 6 * k * ui.s, t.signal)
        else:
            for rock in self.client.world.rocks:
                a, b, *_ = rock.at(int(view.tick))
                pygame.draw.circle(ui.surface, t.line, spot(a, b), 2 * k * ui.s)
            for team, link in enumerate(he.UPLINKS):
                art.symbol(ui.surface, "uplink", *spot(*link), 7 * k * ui.s, t.friend if team == self.team else t.foe)
            if view.mode["carrier"] == -1:
                art.symbol(ui.surface, "core", *spot(*view.mode["core"]), 6 * k * ui.s, t.signal)
        for s in view.ships:
            if s.state not in (ACTIVE, DOWNED):
                continue
            side = self.side(s)
            color = t.text if s.id == self.session.slot else t.friend if side == "mate" else t.foe
            if s.id == self.session.slot:
                pygame.draw.polygon(ui.surface, color, art.turn([(1.4, 0), (-1, 0.8), (-1, -0.8)], *spot(s.x, s.y), 5 * k * ui.s, s.angle))
            else:
                art.symbol(ui.surface, "down" if s.state == DOWNED else side, *spot(s.x, s.y), 4.5 * k * ui.s, color, 2)

    def prompt(self, view: View) -> str:
        me, mode = view.me, view.mode
        assert me is not None
        if me.state == DOWNED:
            return f"Your ship is restarting itself: {me.progress:.0%}" if self.preset.key == "blackout_solo" else f"You are down. A crewmate can restart you: {me.seconds} s"
        if me.state == GONE:
            return f"Back in {me.seconds} s" if self.preset.mode == "heist" else "Your ship is lost. Watching the crew."
        if me.state == EXTRACTED:
            return "You are home. Waiting for the crew."
        if "wave" not in mode:
            return f"{self.key('interact')}: throw the core ahead" if mode["carrier"] == self.session.slot else ""
        if me.carry:
            return f"Tow it to the gate. {self.key('interact')}: let go (your weapon comes back)"
        at_gate = math.hypot(me.x - bo.GATE[0], me.y - bo.GATE[1]) < bo.GATE_RADIUS
        for s in view.ships:
            if s.id < 100 and s.state == DOWNED and math.hypot(s.x - me.x, s.y - me.y) < 110:
                return f"Hold {self.key('interact')}: restart {self.client.roster[s.id].callsign}"
        for _, x, y, carrier in mode["pods"]:
            d = math.hypot(x - me.x, y - me.y)
            if carrier < 0 and d < bo.TOW_RANGE:
                return f"{self.key('interact')}: tow the pod"
            if carrier >= 0 and d < bo.TOW_RANGE + 60:
                return f"{self.key('interact')}: take over the tow"
        for _, x, y, scan, _ in mode["wrecks"]:
            if scan < 100 and math.hypot(x - me.x, y - me.y) < bo.SCAN_RANGE:
                return f"Hold {self.key('scan')}: scan the wreck"
        if at_gate:
            return f"Hold {self.key('interact')}: leave with what you have" if mode["banked"] else "Bank a rescued pod here before you can leave"
        return ""

    def diagnostics(self, view: View) -> None:
        ui, t, s, c = self.app.ui, self.app.ui.t, self.session, self.client
        role = "in charge: match server" if s.dedicated else "in charge: you" if s.hosting else "in charge: " + c.roster[s.host].callsign
        lines = [f"Connection: {s.connection}", role + f" (host {s.generation})", f"Round trip: {s.rtt:.0f} ms" if not s.hosting else "Round trip: none, you host",
                 f"Match server: {s.worker_rtt:.0f} ms" if s.worker_ok else "Match server: not in this match" if not s.verified else "Match server: connecting",
                 f"Tick {c.latest}, inputs {c.margin:.1f} ticks early", f"Lost {c.lost}, stale {c.stale}, refused {s.bad}", f"Largest correction {c.largest_correction:.0f} units",
                 f"Host off by {s.divergence:.1f} units" if s.hosting and s.verified else "", f"{self.fps:.0f} frames a second"]
        lines = [line for line in lines if line]
        y = 210.0
        ui.panel((20, y, 280, 14 + 18 * len(lines)), t.panel, t.line, 9)
        for i, line in enumerate(lines):
            ui.text(30, y + 7 + i * 18, line, 13, t.dim)
        _ = view

    # --- on top of it all ---
    def overlays(self, view: View, now: float) -> None:
        ui, t, s = self.app.ui, self.app.ui.t, self.session
        if self.tutorial is not None:
            self.tutorial.draw(view)
        if s.phase in ("connecting", "waiting"):
            ui.shade(120)
            ui.panel((ui.w / 2 - 260, 180, 520, 330), t.panel, t.line)
            ui.text(ui.w / 2, 204, self.preset.name, 28, t.text, True, "center")
            for i, spec in enumerate(self.client.roster.values()):
                mine = spec.team == self.team
                y = 256 + i * 32
                art.symbol(ui.surface, "mate" if mine else "foe", (ui.w / 2 - 210) * ui.s, (y + 12) * ui.s, 7 * ui.s, t.friend if mine else t.foe)
                ui.text(ui.w / 2 - 186, y, spec.callsign, 18, t.text)
                here = spec.slot == s.slot or spec.slot in getattr(s, "welcomed", ())
                ui.text(ui.w / 2 + 216, y + 2, "here" if here else "", 14, t.good, align="right")
            ui.spinner(ui.w / 2 - 210, 430)
            ui.text(ui.w / 2 - 186, 418, s.note, 17, t.dim)
            words = "Practice: nothing here is recorded or rewarded." if not s.verified else "The match server checks this one: rewards count."
            ui.text(ui.w / 2, 466, words, 14, t.dim, align="center")
        elif s.phase == "frozen":
            ui.shade(130)
            ui.panel((ui.w / 2 - 260, 250, 520, 120), t.panel, t.signal)
            ui.spinner(ui.w / 2 - 210, 300)
            ui.text(ui.w / 2 - 180, 284, s.note, 20, t.text, True)
            ui.text(ui.w / 2 - 180, 318, "The match is paused. Your place is kept.", 15, t.dim)
        elif s.phase == "over":
            self.over_at = self.over_at or now
            head, _ = outcome_words(s.result, self.team, self.preset.mode == "heist")
            ui.text(ui.w / 2, ui.h * 0.36, head, 54, t.signal, True, "center")
        elif s.phase == "failed":
            x, y = ui.dialog(520, 210)
            ui.text(x + 30, y + 24, "The match can't go on", 24, t.text, True)
            ui.wrap(x + 30, y + 66, s.note + " It counts for nobody: no loss, no rewards.", 460, 16, t.dim)
            if ui.button("Back to the station", (x + 30, y + 146, 220, 40), "main") or ui.enter:
                self.app.leave_match()
        if self.menu and s.phase not in ("over", "failed"):
            self.pause_menu()

    def pause_menu(self) -> None:
        ui, t = self.app.ui, self.app.ui.t
        x, y = ui.dialog(480, 270)
        ui.text(x + 30, y + 22, "Menu", 24, t.text, True)
        ui.text(x + 30, y + 56, "The match goes on while this is open.", 14, t.dim)
        if ui.button("Keep flying", (x + 30, y + 88, 420, 42), "main"):
            self.menu = False
        words = ("Leaving a ranked match counts as a loss for you." if self.preset.key == "ranked" else
                 "Leaving gives up your place and any rewards from this match." if self.session.verified else "Nothing is lost by leaving practice.")
        if self.tutorial is not None:
            words = "You can take the tutorial again from the station."
        ui.wrap(x + 30, y + 146, words, 420, 14, t.dim)
        if ui.button("Leave the match" if self.tutorial is None else "Leave the tutorial", (x + 30, y + 204, 420, 40), "danger"):
            self.app.leave_match()
