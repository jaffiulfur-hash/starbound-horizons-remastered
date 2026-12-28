"""The title screen: a cinematic 3D backdrop and the main menu."""

from __future__ import annotations

import math
import random
from typing import Any

import pygame

from starbound_remastered import GAME_TITLE, __version__
from starbound_remastered.gfx import mathx, meshes
from starbound_remastered.gfx.camera import look_view
from starbound_remastered.ui.canvas import ease_out
from starbound_remastered.ui.theme import UI, linear
from starbound_remastered.ui.widgets import Item

from starbound_remastered.scenes.common import MenuScene, footer_hint


class TitleBackdrop:
    """A ringed gas giant, a moon, a distant star and the player's ship cruising past."""

    def __init__(self) -> None:
        from starbound_remastered.sim.universe.planets import generate_profile

        self.giant = generate_profile(11, 60, "large", "G", 900.0)
        self.moon = generate_profile(4242, 20, "small", "G", 300.0)

    def draw(self, r: Any, t: float, size: tuple[int, int]) -> tuple[Any, float]:
        """Draw the backdrop; returns the view and the ship's distance (the cinematic camera's focus)."""
        ship_x = -60.0 + math.sin(t * 0.07) * 30.0
        ship = (ship_x, 6.0 + math.sin(t * 0.6) * 1.5, 40.0 + math.cos(t * 0.05) * 10)
        eye = (ship[0] - 70.0 + math.sin(t * 0.05) * 18, ship[1] + 14.0 + math.sin(t * 0.08) * 6, ship[2] + 46.0)
        target = (ship[0] + 40.0, ship[1] - 6.0, ship[2] - 60.0)
        view = look_view(eye, target, 48.0, size, near=1.0, far=40000.0)
        light = mathx.normalize((-0.75, 0.35, 0.45))
        r.begin(view, t, (light, (3.4, 3.2, 3.0)))
        if r.astronomical:
            r.sol_sky(view)  # the real sky: the scene is staged near the Sun
        else:
            r.sky(view, 88, ("indigo", "nebula_pink"), 1.25)  # a sky with its core behind the ship
        r.star((-9000.0, 3500.0, 6000.0), 380.0, "gold", "amber", 3)
        r.planet(self.giant, 11, 900.0, (1500.0, -500.0, -3600.0), t * 0.01, 0.42)
        r.planet(self.moon, 4242, 60.0, (380.0, 160.0, -1500.0), t * 0.02, 0.2)
        model = mathx.model(*ship, yaw=mathx.heading_to_yaw(-0.35 + math.sin(t * 0.07) * 0.08),
                            roll=math.sin(t * 0.5) * 0.12, pitch=math.sin(t * 0.3) * 0.04)
        r.model(r.player_ship(), model, emissive=linear((110, 210, 255)), emissive_gain=4.0,
                wear=0.1)
        heading = (math.cos(-0.35), 0.0, math.sin(-0.35))
        flick = 0.9 + 0.1 * math.sin(t * 53.0)
        for z, size in ((3.4, 1.0), (-3.4, 1.0), (0.0, 0.8)):
            base = mathx.transform(model, (-9.4, 0.4, z))[:3]
            tip = (base[0] - heading[0] * 13 * size * flick, base[1], base[2] - heading[2] * 13 * size * flick)
            mid = (base[0] - heading[0] * 6 * size, base[1], base[2] - heading[2] * 6 * size)
            r.beam(base, tip, 2.6 * size, linear((70, 120, 255)), 1.0, taper=True)
            r.beam(base, mid, 1.3 * size, linear((170, 230, 255)), 2.6, taper=True)
            r.glow(base, 2.0 * size, linear((170, 230, 255)), 1.8)
        for i in range(120):
            a = i * 2.39996
            rr = 40 + (i * 37 % 200)
            p = (ship[0] + math.cos(a) * rr - (t * 30 + i * 13) % 300 + 150, ship[1] + math.sin(a * 1.7) * 40,
                 ship[2] + math.sin(a) * rr)
            r.glow(p, 0.35, linear("slate"), 0.5)
        r.finish()
        return view, math.dist(eye, ship)


class TitleScene(MenuScene):
    music = "title"
    panel_width = 520

    def __init__(self, app) -> None:  # type: ignore[no-untyped-def]
        super().__init__(app)
        self.backdrop: TitleBackdrop | None = None

    def build_items(self) -> list[Item]:
        saves = self.app.saves
        latest = saves.latest()
        hint = "No saved game yet"
        if latest is not None:
            summary = saves.summary(latest)
            hint = f"{summary.location} — {summary.when}" if summary else ""
        self._update_shown = self.app.updates.available
        update = [Item(f"Update to {self.app.updates.release.version}", self.open_updates,
                       hint="A new version from your update server", key="update")] if self._update_shown else []
        return update + [
            Item("Continue", self.continue_game, enabled=latest is not None, hint=hint, key="continue"),
            Item("New Flight", self.new_game, hint="Launch from your home system", key="new"),
            Item("Lunar Frontier", self.new_sol_game,
                 hint="A new pilot arriving in the real Solar System: Earth, the Moon and the planets", key="sol"),
            Item("Load Game", self.load_game, hint="Pick a save slot", key="load"),
            Item("Multiplayer", self.multiplayer, hint="Join a server: a shared galaxy with other pilots",
                 key="multiplayer"),
            Item("Import 2D Saves", self.import_saves, hint="Bring flights over from the original Starbound Horizons",
                 key="import"),
            Item("Settings", self.open_settings, hint="Graphics, display, audio and controls", key="settings"),
            Item("Controls", self.open_controls, hint="Every key at a glance", key="controls"),
            Item("Credits", self.open_credits, hint="Who made what", key="credits"),
            Item("Quit", self.app.quit, hint="Return to the desktop", key="quit"),
        ]

    # Actions ---------------------------------------------------------------------------------------------
    def new_game(self) -> None:
        from starbound_remastered.scenes.flight import FlightScene

        seed = self.app.start_seed if self.app.start_seed is not None else random.SystemRandom().getrandbits(31)
        self.app.scenes.push(FlightScene(self.app, seed))

    def new_sol_game(self) -> None:
        """A new pilot who starts at Sol: the same new flight, jumped straight to the Milky Way. The home
        galaxy waits on the other side of the intergalactic jump."""
        from starbound_remastered.scenes.solflight import SolFlightScene
        from starbound_remastered.sim.world import SpaceWorld

        seed = self.app.start_seed if self.app.start_seed is not None else random.SystemRandom().getrandbits(31)
        world = SpaceWorld(seed=seed)
        world.enter_sol()
        world.frontier.join()
        scene = SolFlightScene(self.app, world)
        scene.notify("SOL, MILKY WAY - EARTH AHEAD", UI["highlight"])
        scene.notify(world.sol.date, UI["text"])
        self.app.scenes.push(scene)

    def continue_game(self) -> None:
        from starbound_remastered.scenes.saves import start_loaded_game

        slot = self.app.saves.latest()
        error = start_loaded_game(self.app, slot) if slot is not None else "No saved game"
        if error:
            self.flash(error)

    def multiplayer(self) -> None:
        from starbound_remastered.scenes.multiplayer import MultiplayerScene

        self.app.scenes.push(MultiplayerScene(self.app))

    def load_game(self) -> None:
        from starbound_remastered.scenes.saves import SaveSlotScene

        self.app.scenes.push(SaveSlotScene(self.app, "load"))

    def import_saves(self) -> None:
        from starbound_remastered.scenes.saves import ImportSavesScene

        self.app.scenes.push(ImportSavesScene(self.app))

    def open_settings(self) -> None:
        from starbound_remastered.scenes.settings import SettingsScene

        self.app.scenes.push(SettingsScene(self.app))

    def open_updates(self) -> None:
        from starbound_remastered.scenes.updates import UpdatesScene

        self.app.scenes.push(UpdatesScene(self.app))

    def update(self, dt: float) -> None:
        super().update(dt)
        if self._update_shown != self.app.updates.available:
            self.refresh_items()

    def open_controls(self) -> None:
        from starbound_remastered.scenes.info import ControlsScene

        self.app.scenes.push(ControlsScene(self.app))

    def open_credits(self) -> None:
        from starbound_remastered.scenes.info import CreditsScene

        self.app.scenes.push(CreditsScene(self.app))

    def on_resume(self) -> None:
        self.refresh_items()

    def back(self) -> None:
        pass  # Escape does nothing on the title screen; use Quit

    # Drawing -------------------------------------------------------------------------------------------------
    def draw_backdrop(self, frame: Any, alpha: float) -> None:
        if frame.r is None:
            return
        if self.backdrop is None:
            self.backdrop = TitleBackdrop()
        view, focus = self.backdrop.draw(frame.r, self.app.time + 20.0, frame.window.render_size)
        frame.window.cinema_shot(view, focus)

    @property
    def row_height(self) -> int:
        return 56 if len(self.menu.items) <= 10 else 50  # with the update on top

    def panel_rect(self, c) -> pygame.Rect:  # type: ignore[no-untyped-def]
        w = c.px(self.panel_width)
        h = c.px(22) + len(self.menu.items) * c.px(self.row_height) + c.px(82)
        return pygame.Rect(c.px(110), c.height // 2 - h // 2 + c.px(110), w, h)

    def render(self, frame: Any, alpha: float) -> None:
        c = frame.ui
        self.draw_backdrop(frame, alpha)
        t = ease_out(self.time / 1.2)
        c.gradient_h(pygame.Rect(0, 0, c.width * 3 // 5, c.height), (2, 4, 12), 225, 0)
        x, y = c.px(110), c.px(110) - round((1 - t) * c.px(20))
        c.text("STARBOUND", (x, y), 92, UI["text_bright"], "display", alpha=int(255 * t))
        c.text("HORIZONS", (x, y + c.px(92)), 92, UI["text_bright"], "display", alpha=int(255 * t))
        sub_w = c.text_size("REMASTERED", 26, "display")[0]
        c.fill_rect(pygame.Rect(x, y + c.px(202), sub_w + c.px(28), c.px(42)), UI["accent"], int(230 * t), radius=6)
        c.text("REMASTERED", (x + c.px(14), y + c.px(208)), 26, (20, 14, 6), "display", alpha=int(255 * t))
        c.text("A 3D space exploration sandbox", (x + sub_w + c.px(48), y + c.px(212)), 20, UI["text"], "medium",
               alpha=int(255 * t))
        rect = self.panel_rect(c)
        rect.y = max(rect.y, y + c.px(270))
        self._draw_menu_panel(c, rect)
        if self.app.gpu_notice:
            c.paragraph(self.app.gpu_notice, pygame.Rect(c.width - c.px(588), c.px(28), c.px(560), c.px(120)), 16,
                         UI["warning"])
        c.text(f"{GAME_TITLE} {__version__}", (c.width - c.px(28), c.height - c.px(36)), 14, UI["text_dim"],
               align="right")
        footer_hint(c, [("↑↓", "choose"), ("Enter", "select"), ("F11", "fullscreen"), ("F3", "diagnostics")],
                    c.height - c.px(44))
        self.draw_toast(c)

    def _draw_menu_panel(self, c, rect: pygame.Rect) -> None:  # type: ignore[no-untyped-def]
        c.panel(rect, alpha=170, glow=True)
        body = pygame.Rect(rect.x + c.px(14), rect.y + c.px(22), rect.width - c.px(34), rect.height - c.px(82))
        self.menu.draw(c, body, row_height=self.row_height, size=24, time=self.time)
        item = self.menu.current
        if item is not None and item.hint:
            c.text(item.hint, (rect.x + c.px(34), rect.bottom - c.px(46)), 16, UI["text_dim"],
                   max_width=rect.width - c.px(60))
