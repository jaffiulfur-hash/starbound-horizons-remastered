"""Remaster menus: title, pause, 3D graphics, controls reference, credits and 2D save import.

They reuse the original menu framework (``MenuScene``), font, palette, sounds and its settings,
save/load and key-rebinding screens.
"""

from __future__ import annotations

import logging
import random

import pygame

from starbound_horizons import __version__ as ORIGINAL_VERSION
from starbound_horizons.core.input import display_key_name
from starbound_horizons.core.saves import MANUAL_SLOTS, SLOT_LABELS, SaveError
from starbound_horizons.render.font import BitmapFont
from starbound_horizons.render.palette import UI
from starbound_horizons.render.ui import MenuItem
from starbound_horizons.scenes.common import MenuScene, draw_title
from starbound_horizons.scenes.main_menu import MainMenuScene
from starbound_horizons.scenes.pause import PauseScene
from starbound_horizons.core.config import FPS_CHOICES, QUALITY_LEVELS
from starbound_horizons.scenes.settings import cycle

from remastered import REMASTER_TITLE, __version__
from remastered.settings import CAMERA_MODES, FOV_CHOICES, MSAA_LEVELS, RENDER_SCALES, TEXTURE_FILTERS

log = logging.getLogger(__name__)


def _on_off(value: bool) -> str:
    return "ON" if value else "OFF"


class RemasteredTitleScene(MainMenuScene):
    """The title screen over a live 3D backdrop (a ringed gas giant and the player's ship)."""

    subtitle = "ARROWS/WASD + ENTER"

    def __init__(self, app) -> None:  # type: ignore[no-untyped-def]
        super().__init__(app)
        self.t = 0.0
        self.small_title = BitmapFont(scale=2)

    def build_items(self) -> list[MenuItem]:
        items = super().build_items()
        quit_item = items.pop()
        legacy = getattr(self.app, "legacy_slots", lambda: [])()
        items += [
            MenuItem("Import 2D Saves", self.open_import, enabled=bool(legacy),
                     hint=f"{len(legacy)} SAVE(S) FROM THE 2D GAME" if legacy else "NO 2D SAVES FOUND"),
            MenuItem("3D Graphics", self.open_graphics, hint="CAMERA, ANTI-ALIASING, RENDER SCALE"),
            MenuItem("Controls", self.open_controls, hint="KEYS AND CAMERA"),
            MenuItem("Credits", self.open_credits),
            quit_item,
        ]
        return items

    def new_game(self) -> None:
        from remastered.scenes.flight3d import Flight3DScene

        seed = self.app.start_seed if self.app.start_seed is not None else random.SystemRandom().getrandbits(31)
        self.app.scenes.push(Flight3DScene(self.app, seed))

    def open_graphics(self) -> None:
        self.app.scenes.push(Graphics3DScene(self.app))

    def open_controls(self) -> None:
        self.app.scenes.push(ControlsReferenceScene(self.app))

    def open_credits(self) -> None:
        self.app.scenes.push(CreditsScene(self.app))

    def open_import(self) -> None:
        self.app.scenes.push(ImportSavesScene(self.app))

    def update(self, dt: float) -> None:
        super().update(dt)
        self.t += dt

    def render(self, surface: pygame.Surface, alpha: float) -> None:
        display = self.app.display
        if display is not None and getattr(display, "gl_ready", False):
            surface.fill((0, 0, 0, 0))
            display.submit_title(self.t)
        else:
            self.backdrop.draw(surface)
        font = self.app.font
        assert font is not None
        w = surface.get_width()
        draw_title(surface, self.title_font, "STARBOUND", (w // 2, 40), self.t)
        draw_title(surface, self.title_font, "HORIZONS", (w // 2, 78), self.t + 1.3)
        text = self.small_title.render("REMASTERED", UI["highlight"])
        shadow = self.small_title.render("REMASTERED", (0, 0, 0))
        surface.blit(shadow, (w // 2 - text.get_width() // 2 + 1, 117))
        surface.blit(text, (w // 2 - text.get_width() // 2, 116))
        self.render_menu(surface)
        font.draw(surface, f"V{__version__} (2D V{ORIGINAL_VERSION})", (w - 4, surface.get_height() - 11),
                  UI["text_dim"], align="right")
        if not self.app.touch_ui:
            font.draw(surface, "F11 FULLSCREEN  F3 DIAGNOSTICS", (4, surface.get_height() - 11), UI["text_dim"])

    def panel_rect(self, surface: pygame.Surface) -> pygame.Rect:
        rect = MenuScene.panel_rect(self, surface)
        rect.top = 140
        return rect


class _SubMenu(MenuScene):
    """A menu over whatever is below: the title's 3D backdrop or a dimmed flight."""

    close_button = True
    overlay = True
    panel_width = 340

    def render(self, surface: pygame.Surface, alpha: float) -> None:
        dim = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
        dim.fill((*UI["background"], 170))
        surface.blit(dim, (0, 0))
        self.render_menu(surface)


class RemasteredPauseScene(PauseScene):
    def build_items(self) -> list[MenuItem]:
        items = super().build_items()
        at = next(i for i, item in enumerate(items) if item.label == "Settings") + 1
        items[at:at] = [MenuItem("3D Graphics", lambda: self.app.scenes.push(Graphics3DScene(self.app))),
                        MenuItem("Controls", lambda: self.app.scenes.push(ControlsReferenceScene(self.app)))]
        return items


class Graphics3DScene(_SubMenu):
    title = "3D GRAPHICS"
    subtitle = "LEFT/RIGHT TO CHANGE"

    def build_items(self) -> list[MenuItem]:
        s = self.app.remaster
        d = self.app.config.display
        items = [
            MenuItem("Camera", value=lambda: s.camera_mode.upper(), on_adjust=self.adjust_camera,
                     hint="OVERHEAD KEEPS NORTH UP; CHASE FOLLOWS THE SHIP (V)"),
            MenuItem("Field of view", value=lambda: f"{s.fov} DEG",
                     on_adjust=lambda k: self._set("fov", cycle(FOV_CHOICES, s.fov, k)),
                     hint="FRAMING AT THE SHIP STAYS THE SAME"),
            MenuItem("Anti-aliasing", value=lambda: f"MSAA {s.msaa}X" if s.msaa else "OFF",
                     on_adjust=lambda k: self._set("msaa", cycle(MSAA_LEVELS, s.msaa, k))),
            MenuItem("Render scale", value=lambda: f"{round(s.render_scale * 100)}%",
                     on_adjust=lambda k: self._set("render_scale", cycle(RENDER_SCALES, s.render_scale, k)),
                     hint="LOWER IS FASTER; THE HUD STAYS SHARP"),
            MenuItem("Textures", value=lambda: s.texture_filter.upper(),
                     on_adjust=lambda k: self._set("texture_filter", cycle(TEXTURE_FILTERS, s.texture_filter, k)),
                     hint="RETRO: CRISP PIXELS ON PLANETS"),
            MenuItem("Nebula backdrop", value=lambda: _on_off(s.nebula),
                     on_adjust=lambda _: self._set("nebula", not s.nebula)),
            MenuItem("Space dust", value=lambda: _on_off(s.space_dust),
                     on_adjust=lambda _: self._set("space_dust", not s.space_dust), hint="MOTES THAT SHOW YOUR SPEED"),
            MenuItem("Detail", value=lambda: d.quality.upper(),
                     on_adjust=lambda k: setattr(d, "quality", cycle(QUALITY_LEVELS, d.quality, k)),
                     hint="LOW: FEWER STARS, NO NEBULA"),
            MenuItem("VSync", value=lambda: _on_off(d.vsync), on_adjust=lambda _: self.toggle_vsync()),
            MenuItem("Frame limit", value=lambda: f"{d.fps_cap} FPS",
                     on_adjust=lambda k: setattr(d, "fps_cap", cycle(FPS_CHOICES, d.fps_cap, k))),
            MenuItem("Back", self.back),
        ]
        return items

    def _set(self, name: str, value) -> None:  # type: ignore[no-untyped-def]
        setattr(self.app.remaster, name, value)
        self.app.remaster.validate()
        self.app.apply_remaster_settings()

    def adjust_camera(self, direction: int) -> None:
        mode = cycle(CAMERA_MODES, self.app.remaster.camera_mode, direction)
        self._set("camera_mode", mode)
        from remastered.scenes.flight3d import Flight3DScene

        for scene in self.app.scenes.stack:
            if isinstance(scene, Flight3DScene):
                scene.camera.set_mode(mode, scene.world.ship.angle)

    def toggle_vsync(self) -> None:
        d = self.app.config.display
        d.vsync = not d.vsync
        try:
            self.app.display.apply_config(reopen=True)
        except Exception:  # noqa: BLE001 - keep playing and say so
            log.exception("Could not apply vsync")
            d.vsync = not d.vsync
            self.flash("COULD NOT CHANGE VSYNC")

    def back(self) -> None:
        self.app.save_config()
        self.app.save_remaster_settings()
        super().back()


#: The reference card: (action, label). Key names come from the live bindings.
FLIGHT_ACTIONS = (
    ("thrust", "THRUST"), ("reverse", "REVERSE"), ("rotate_left", "TURN LEFT"), ("rotate_right", "TURN RIGHT"),
    ("brake", "BRAKE"), ("mine", "MINING LASER"), ("fire", "PULSE CANNON"), ("evade", "EVASIVE BURST"),
    ("interact", "LAND / DOCK"), ("hail", "HAIL"), ("journal", "JOURNAL"), ("map", "NAV MAP"), ("jump", "JUMP"),
    ("repair", "FIELD REPAIR"), ("inventory", "INVENTORY"), ("pause", "PAUSE"),
    ("toggle_fullscreen", "FULLSCREEN"), ("toggle_debug", "DIAGNOSTICS"),
)


class ControlsReferenceScene(_SubMenu):
    title = "CONTROLS"
    subtitle = "ENTER ON REBIND TO CHANGE KEYS"
    max_visible_rows = 15

    def build_items(self) -> list[MenuItem]:
        bindings = self.app.config.controls.bindings
        items = [MenuItem("Rebind keys...", self.open_rebind, hint="THE ORIGINAL REBINDING SCREEN")]
        for action, label in FLIGHT_ACTIONS:
            keys = " / ".join(display_key_name(k) for k in bindings.get(action, [])) or "---"
            items.append(MenuItem(label.title(), value=lambda keys=keys: keys))
        items.append(MenuItem("Camera mode (3D)", value=lambda: "V"))
        items.append(MenuItem("Recentre camera (3D)", value=lambda: "C"))
        items.append(MenuItem("Back", self.back))
        return items

    def open_rebind(self) -> None:
        from starbound_horizons.scenes.settings import ControlsScene

        self.app.scenes.push(ControlsScene(self.app, None))

    def on_resume(self) -> None:
        self.refresh_items()


CREDITS = (
    ("STARBOUND HORIZONS", UI["title"]),
    (f"THE ORIGINAL 2D GAME, V{ORIGINAL_VERSION}", UI["text"]),
    ("DESIGN, CODE, PIXEL ART, CHIPTUNE MUSIC AND SOUND", UI["text_dim"]),
    ("ALL GENERATED IN CODE FROM ONE 32-COLOUR PALETTE", UI["text_dim"]),
    ("", UI["text"]),
    (REMASTER_TITLE.upper(), UI["highlight"]),
    ("3D RENDERER AND CAMERA BUILT ON THE ORIGINAL SIMULATION", UI["text_dim"]),
    ("SHIPS REBUILT AS VOXEL FORMS FROM THEIR SPRITES", UI["text_dim"]),
    ("", UI["text"]),
    ("BUILT WITH PYTHON, PYGAME AND MODERNGL", UI["text"]),
)


class CreditsScene(_SubMenu):
    title = "CREDITS"
    panel_width = 400

    def build_items(self) -> list[MenuItem]:
        return [MenuItem("Back", self.back)]

    def render(self, surface: pygame.Surface, alpha: float) -> None:
        super().render(surface, alpha)
        font = self.app.font
        assert font is not None
        y = 54
        for text, color in CREDITS:
            font.draw(surface, text, (surface.get_width() // 2, y), color, align="center", shadow=(0, 0, 0))
            y += 12

    def panel_rect(self, surface: pygame.Surface) -> pygame.Rect:
        rect = super().panel_rect(surface)
        rect.top = 200
        return rect


class ImportSavesScene(_SubMenu):
    title = "IMPORT 2D SAVES"
    subtitle = "THE 2D GAME'S FILES ARE ONLY READ"
    panel_width = 420

    def __init__(self, app) -> None:  # type: ignore[no-untyped-def]
        self._confirm: str | None = None
        super().__init__(app)

    def build_items(self) -> list[MenuItem]:
        items = []
        for legacy in self.app.legacy_slots():
            if legacy.summary is not None:
                s = legacy.summary
                hint = f"{s.location} - {s.credits:,} CR"
                items.append(MenuItem(f"{legacy.label}", lambda slot=legacy.slot: self.do_import(slot),
                                      value=lambda s=s: s.when, hint=hint))
            else:
                items.append(MenuItem(f"{legacy.label}", enabled=False, value=lambda: "DAMAGED",
                                      hint=legacy.problem.upper()[:60]))
        items.append(MenuItem("Back", self.back))
        return items

    def target_slot(self) -> str | None:
        """The first empty manual slot in the remaster, or ``None`` if all are used."""
        for slot in MANUAL_SLOTS:
            if self.app.saves.summary(slot) is None and not self.app.saves.problem(slot):
                return slot
        return None

    def do_import(self, slot: str) -> None:
        from remastered.legacy_import import import_save

        target = self.target_slot()
        if target is None:
            target = MANUAL_SLOTS[-1]
            if self._confirm != slot:
                self._confirm = slot
                self.flash(f"ALL SLOTS USED: ENTER AGAIN TO OVERWRITE {SLOT_LABELS[target]}")
                return
        self._confirm = None
        try:
            import_save(self.app.legacy_dir, slot, self.app.saves, target)
        except SaveError as error:
            self.app.audio.play("ui_error")
            self.flash(str(error).upper()[:56])
            return
        self.flash(f"IMPORTED INTO {SLOT_LABELS[target]}")
        self.refresh_items()
