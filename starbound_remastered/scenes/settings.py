"""Settings and key rebinding. Changes apply immediately and are saved on the way out.

The settings screen has two panes: sections on the left (Display, Graphics, Audio, Gameplay, Controls)
and that section's settings on the right. Up/Down choose, Right or Enter step into a section, Left/Right
change a value, Esc steps back out. From the title screen it sits in the title's 3D scene; opened from
the pause menu it floats over the frozen, blurred game.

Ported from the original's ``SettingsScene`` and ``ControlsScene`` (rebinding). The CRT, scanline,
vignette, pixel-perfect and window-scale options are gone with the pixel renderer; touch options are gone
with touch screens. New here: resolution, MSAA, render scale, bloom, field of view, UI scale and camera shake.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import pygame

from starbound_remastered.core.config import (
    ACTION_LABELS,
    DEFAULT_BINDINGS,
    FPS_CHOICES,
    MAX_KEYS_PER_ACTION,
    MSAA_CHOICES,
    VISUAL_STYLES,
    QUALITY_LEVELS,
    DETAIL_CHOICES,
    DETAIL_SETTINGS,
    REBINDABLE_ACTIONS,
    exclusive_group,
    RESOLUTIONS,
    AudioConfig,
    DisplayConfig,
    default_config,
)
from starbound_remastered.core.input import key_name, rebind
from starbound_remastered.gfx.window import fullscreen_sizes, game_size
from starbound_remastered.ui.canvas import Canvas, ease_out, pulse
from starbound_remastered.ui.theme import UI
from starbound_remastered.ui.widgets import Item, Menu, clamp_step, cycle

from starbound_remastered.scenes.common import MenuScene, footer_hint
from starbound_remastered.scenes.info import draw_menu_backdrop, key_label
from starbound_remastered.core import pointer

log = logging.getLogger(__name__)

SECTIONS: tuple[tuple[str, str], ...] = (
    ("display", "Display"),
    ("graphics", "Graphics"),
    ("detail", "Graphics detail"),
    ("audio", "Audio"),
    ("gameplay", "Gameplay"),
    ("controls", "Controls"),
    ("updates", "Updates"),
)
SECTION_HINTS = {
    "display": "Window, resolution, frame rate and interface size",
    "graphics": "3D quality, visual style, anti-aliasing, bloom and camera",
    "detail": "Each graphics setting on its own: changing one makes the quality preset Custom",
    "audio": "Master, music, effects, ambience and interface volume, and sound in space",
    "gameplay": "How the game behaves",
    "controls": "Rebind keys and see every control",
    "updates": "New versions from a private update server",
}


def on_off(value: bool) -> str:
    return "On" if value else "Off"


def percent(value: float) -> str:
    return f"{round(value * 100)}%"


def resolution_text(size: tuple[int, int]) -> str:
    return f"{size[0]} × {size[1]}"


class SettingsScene(MenuScene):
    title = "Settings"
    blur = 0.9

    def __init__(self, app, in_game: bool = False) -> None:  # type: ignore[no-untyped-def]
        self.in_game = in_game
        self.overlay = in_game
        self.section = SECTIONS[0][0]
        self.focus = "sections"  # or "items"
        self.display_cfg: DisplayConfig = app.config.display
        super().__init__(app)  # builds self.menu: the section list
        self.items = Menu(self.section_items(self.section))
        self._section_rects: list[tuple[int, pygame.Rect]] = []
        self._items_rect = pygame.Rect(0, 0, 0, 0)

    # Sections -----------------------------------------------------------------------------------------
    def build_items(self) -> list[Item]:
        items = [Item(label, (lambda k=key: self.enter_section(k)), hint=SECTION_HINTS[key], key=key)
                 for key, label in SECTIONS]
        items += [
            Item("Restore defaults", self.restore_defaults, hint="Display, graphics and sound back to their defaults",
                 key="defaults"),
            Item("Back", self.back, hint="Save the settings and close", key="back"),
        ]
        return items

    def section_items(self, section: str) -> list[Item]:
        builders: dict[str, Callable[[], list[Item]]] = {
            "display": self.display_items, "graphics": self.graphics_items, "detail": self.detail_items,
            "audio": self.audio_items,
            "gameplay": self.gameplay_items, "controls": self.controls_items,
            "updates": self.updates_items}
        return builders[section]()

    def display_items(self) -> list[Item]:
        d = self.display_cfg
        return [
            Item("Resolution", value=self.resolution_label, adjust=self.adjust_resolution, key="resolution",
                 hint="Window size; in fullscreen, the resolution the game draws at, stretched to the screen "
                      "(lower is faster)"),
            Item("Fullscreen", value=lambda: on_off(d.fullscreen), adjust=lambda _: self.toggle_fullscreen(),
                 key="fullscreen", hint="Also F11"),
            Item("VSync", value=lambda: on_off(d.vsync), adjust=lambda _: self.toggle_vsync(), key="vsync",
                 hint="Sync frames to the display to stop tearing"),
            Item("Frame limit", value=lambda: f"{d.fps_cap} FPS", adjust=self.adjust_fps, key="fps_cap"),
            Item("Interface scale", value=lambda: percent(d.ui_scale), adjust=self.adjust_ui_scale, key="ui_scale",
                 hint="Size of menus, text and the HUD"),
            Item("Show FPS", value=lambda: on_off(self.app.show_debug), adjust=self.toggle_debug, key="show_fps",
                 hint="Frame rate and diagnostics overlay (also F3)"),
        ]

    def graphics_items(self) -> list[Item]:
        d = self.display_cfg

        def cinematic() -> bool:
            return d.visual_style == "cinematic"

        return [
            Item("Graphics card", value=self.gpu_label, enabled=lambda: False, key="gpu",
                 hint=self.app.gpu_notice or "The GPU the game is running on"),
            Item("Quality", value=self.quality_label, adjust=self.adjust_quality, key="quality",
                 hint="Preset for every detail setting: Low, Medium, High, Ultra (Custom after changing one "
                      "in Graphics detail)"),
            Item("Visual style", value=lambda: d.visual_style.title(), adjust=self.adjust_visual_style,
                 key="visual_style",
                 hint="Cinematic: the Milky Way in a long exposure, film lens and grade, light shafts, cutscene depth of field. "
                      "Astronomical: the real sky by magnitude, eye adaptation"),
            Item("Light shafts", value=lambda: on_off(d.light_shafts), adjust=lambda _: self.toggle("light_shafts"),
                 enabled=cinematic, key="light_shafts", hint="Cinematic: god rays from a star past planets and ships"),
            Item("Film grain", value=lambda: on_off(d.film_grain), adjust=lambda _: self.toggle("film_grain"),
                 enabled=cinematic, key="film_grain", hint="Cinematic: fine grain over the image"),
            Item("Depth of field", value=lambda: on_off(d.depth_of_field),
                 adjust=lambda _: self.toggle("depth_of_field"), enabled=cinematic, key="depth_of_field",
                 hint="Cinematic: cutscenes and the title screen focus on their subject"),
            Item("Motion blur", value=lambda: on_off(d.motion_blur), adjust=lambda _: self.toggle("motion_blur"),
                 enabled=cinematic, key="motion_blur", hint="Cinematic: camera motion blur in cutscenes and the title"),
            Item("Letterbox", value=lambda: on_off(d.letterbox), adjust=lambda _: self.toggle("letterbox"),
                 enabled=cinematic, key="letterbox", hint="Cinematic: widescreen 2.39:1 bars over the flight view"),
            Item("Eye adaptation", value=lambda: "Auto" if d.eye_adaptation else "Dark-adapted",
                 adjust=lambda _: self.toggle("eye_adaptation"), enabled=lambda: d.visual_style == "astronomical",
                 key="eye_adaptation", hint="In space the exposure follows the light, as your eyes would"),
            Item("Exposure", value=lambda: f"{d.exposure_ev:+.1f} EV", adjust=self.adjust_exposure,
                 enabled=lambda: d.visual_style == "astronomical", key="exposure_ev",
                 hint="Brighter or darker than the adapted eye, in space"),
            Item("Adaptation speed", value=lambda: f"{d.adaptation_speed:g}×", adjust=self.adjust_adaptation_speed,
                 enabled=lambda: d.visual_style == "astronomical" and d.eye_adaptation, key="adaptation_speed",
                 hint="How fast the exposure follows the light: 1× is the human eye's"),
            Item("HDR buffers", value=lambda: "Full 16-bit" if d.hdr_buffers == "full" else "Compact 11-bit",
                 adjust=self.toggle_hdr_buffers, key="hdr_buffers",
                 hint="Rendering is always HDR; compact buffers use half the memory and bandwidth"),
            Item("HD textures", value=self.hd_textures_label, adjust=lambda _: self.toggle("hd_textures"),
                 enabled=self.hd_textures_installed, key="hd_textures",
                 hint="The high-resolution texture pack: up to 8K hulls on ultra, 4K on high, fitted to the card's memory"),
            Item("Ray tracing", value=self.ray_tracing_label, adjust=lambda _: self.toggle("ray_tracing"),
                 key="ray_tracing",
                 hint="Real sun shadows and reflections on ships, stations and rocks. For NVIDIA RTX and similar cards"),
            Item("Anti-aliasing", value=lambda: f"{d.msaa}× MSAA" if d.msaa else "Off", adjust=self.adjust_msaa,
                 key="msaa", hint="Smooths jagged edges; higher costs more"),
            Item("Render scale", value=lambda: percent(d.render_scale), adjust=self.adjust_render_scale,
                 key="render_scale", hint="3D resolution relative to the window; the interface stays sharp"),
            Item("Bloom", value=lambda: on_off(d.bloom), adjust=lambda _: self.toggle("bloom"), key="bloom",
                 hint="Glow around stars, engines and lights"),
            Item("Bloom strength", value=lambda: percent(d.bloom_strength), adjust=self.adjust_bloom_strength,
                 enabled=lambda: d.bloom, key="bloom_strength"),
            Item("Field of view", value=lambda: f"{round(d.fov)}°", adjust=self.adjust_fov, key="fov",
                 hint="Vertical field of view of the chase camera"),
            Item("Camera shake", value=lambda: on_off(d.camera_shake), adjust=lambda _: self.toggle("camera_shake"),
                 key="camera_shake", hint="Shake on hits, explosions and jumps"),
        ]

    def audio_items(self) -> list[Item]:
        a = self.app.config.audio
        return [
            Item("Master volume", value=lambda: percent(a.master_volume),
                 adjust=lambda step: self.adjust_volume("master_volume", step), key="master_volume"),
            Item("Music volume", value=lambda: percent(a.music_volume),
                 adjust=lambda step: self.adjust_volume("music_volume", step), key="music_volume"),
            Item("Effects volume", value=lambda: percent(a.sfx_volume),
                 adjust=lambda step: self.adjust_volume("sfx_volume", step), key="sfx_volume",
                 hint="Engines, thrusters, weapons, impacts, alarms and dialogue"),
            Item("Ambience volume", value=lambda: percent(a.ambience_volume),
                 adjust=lambda step: self.adjust_volume("ambience_volume", step), key="ambience_volume",
                 hint="The ship's interior, life support, wind, and the suit's breathing and fan"),
            Item("Interface volume", value=lambda: percent(a.ui_volume),
                 adjust=lambda step: self.adjust_volume("ui_volume", step), key="ui_volume",
                 hint="Menu and trading sounds"),
            Item("Sound in space", value=lambda: a.vacuum.title(),
                 adjust=lambda _: setattr(a, "vacuum", "cinematic" if a.vacuum == "realistic" else "realistic"),
                 key="vacuum",
                 hint="Realistic: space is silent; you hear the ship and suit, and the cockpit's sensor tones. "
                      "Cinematic: every explosion"),
        ]

    def detail_items(self) -> list[Item]:
        d = self.display_cfg
        items = [Item("Quality preset", value=self.quality_label, adjust=self.adjust_quality, key="quality_preset",
                      hint="Back to a preset: every setting below follows it again")]
        for key, (label, hint) in DETAIL_SETTINGS.items():
            items.append(Item(label, value=lambda k=key: self.detail_label(k),
                              adjust=lambda step, k=key: self.adjust_detail(k, step), key=key, hint=hint))
        return items

    def gameplay_items(self) -> list[Item]:
        g = self.app.config.gameplay
        return [
            Item("Pause when unfocused", value=lambda: on_off(g.pause_on_focus_loss),
                 adjust=lambda _: setattr(g, "pause_on_focus_loss", not g.pause_on_focus_loss),
                 key="pause_on_focus_loss", hint="Pause the flight when the window loses focus"),
            Item("Camera lookahead", value=lambda: on_off(g.camera_lookahead),
                 adjust=lambda _: setattr(g, "camera_lookahead", not g.camera_lookahead), key="camera_lookahead",
                 hint="The camera leads the ship in the direction of travel"),
            Item("Flight controls", value=lambda: "Mouse orders" if g.flight_controls == "mouse" else "Classic keys",
                 adjust=lambda _: setattr(g, "flight_controls",
                                          "classic" if g.flight_controls == "mouse" else "mouse"),
                 key="flight_controls",
                 hint="Mouse: click to give orders (approach, orbit, mine), drag to turn the camera. "
                      "Classic: steer with the keys"),
        ]

    def controls_items(self) -> list[Item]:
        return [
            Item("Rebind keys…", self.open_rebind, key="rebind", hint="Change the keys for flight and screens"),
            Item("Controls reference", self.open_reference, key="reference", hint="Every key at a glance"),
            Item("Reset controls", self.reset_controls, key="reset_controls", hint="Every key back to its default"),
        ]

    # Navigation ---------------------------------------------------------------------------------------
    def select_section(self, section: str) -> None:
        if section == self.section:
            return
        self.section = section
        self.items = Menu(self.section_items(section))

    def enter_section(self, section: str) -> None:
        self.select_section(section)
        self.focus = "items"

    def _sync_section(self) -> None:
        item = self.menu.current
        if item is not None and item.key in dict(SECTIONS):
            self.select_section(item.key)

    def handle_action(self, action: str) -> None:
        if self.focus == "items":
            current = self.items.current
            if action == "ui_back" or (action == "ui_left" and (current is None or current.adjust is None)):
                self.focus = "sections"
                return
            self.items.handle_action(action)
            return
        if action == "ui_back":
            self.back()
            return
        if action == "ui_right" and self.menu.current is not None and self.menu.current.key in dict(SECTIONS):
            self.enter_section(self.menu.current.key)
            return
        self.menu.handle_action(action)
        if action in ("ui_up", "ui_down"):
            self._sync_section()

    def handle_mouse(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 3:
            self.handle_action("ui_back")
            return True
        if event.type in (pygame.MOUSEMOTION, pygame.MOUSEBUTTONDOWN):
            for i, rect in self._section_rects:
                if rect.collidepoint(event.pos):
                    self.menu.index = i
                    if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                        self.app.audio.play("ui_select")
                        item = self.menu.items[i]
                        if item.key in dict(SECTIONS):
                            self.select_section(item.key)
                            self.focus = "items"
                        elif item.action:
                            item.action()
                    elif self.focus == "sections":
                        self._sync_section()
                    return True
        if self._items_rect.collidepoint(getattr(event, "pos", pointer.pos())) or \
                event.type == pygame.MOUSEWHEEL:
            used = self.items.handle_mouse(event)
            if used:
                self.focus = "items"
                if event.type == pygame.MOUSEBUTTONDOWN:
                    self.app.audio.play("ui_select")
            return used
        return False

    # Display ------------------------------------------------------------------------------------------
    def resolutions(self) -> list[tuple[int, int]]:
        """The window sizes offered: those that fit the desktop (all of them when headless)."""
        options = list(RESOLUTIONS)
        if not self.app.headless:
            try:
                desktop = pygame.display.get_desktop_sizes()[0]
            except (pygame.error, IndexError):
                desktop = None
            if desktop:
                fitting = [r for r in options if r[0] <= desktop[0] and r[1] <= desktop[1]]
                options = fitting or options[:1]
        return options

    def screen_size(self) -> tuple[int, int]:
        """The screen's own resolution (the desktop's, or the window's when that isn't known)."""
        window = self.app.window
        if not self.app.headless:
            try:
                return tuple(pygame.display.get_desktop_sizes()[0])  # type: ignore[return-value]
            except (pygame.error, IndexError):
                pass
        if window is not None:
            return window.screen_size
        return (self.display_cfg.width, self.display_cfg.height)

    def resolution_label(self) -> str:
        d = self.display_cfg
        if not d.fullscreen:
            return resolution_text((d.width, d.height))
        screen = self.screen_size()
        size = game_size(screen, True, d.fullscreen_height)
        return f"{resolution_text(size)} (native)" if size == screen else resolution_text(size)

    def adjust_resolution(self, step: int) -> None:
        d = self.display_cfg
        if d.fullscreen:
            screen = self.screen_size()
            options = fullscreen_sizes(screen)
            current = game_size(screen, True, d.fullscreen_height)
            if current not in options:
                current = options[0]
            # The list runs from the screen's own resolution down: "right" (+1) steps up towards it.
            size = cycle(options, current, -step)
            d.fullscreen_height = 0 if size == screen else size[1]
            self.app.graphics_changed()
            return
        options = self.resolutions()
        current = (d.width, d.height)
        if current in options:
            size = cycle(options, current, step)
        else:  # a size the player dragged the window to: step to the nearest listed one
            area = current[0] * current[1]
            bigger = [r for r in options if r[0] * r[1] > area]
            smaller = [r for r in options if r[0] * r[1] < area]
            size = (bigger[0] if bigger else options[-1]) if step > 0 else (smaller[-1] if smaller else options[0])
        self.apply_resolution(size)

    def apply_resolution(self, size: tuple[int, int]) -> None:
        d = self.display_cfg
        d.width, d.height = size
        window = self.app.window
        if window is not None and not d.fullscreen:
            try:
                window.resize(size)
            except pygame.error:
                log.exception("Could not resize the window")
                self.flash("Could not apply that resolution", UI["danger"])
        self.app.graphics_changed()

    def toggle_fullscreen(self) -> None:
        window = self.app.window
        if window is not None and not window.headless:
            window.toggle_fullscreen()
        else:
            self.display_cfg.fullscreen = not self.display_cfg.fullscreen
        self.app.graphics_changed()

    def toggle_vsync(self) -> None:
        d = self.display_cfg
        d.vsync = not d.vsync
        window = self.app.window
        if window is not None and not window.headless and not d.fullscreen:
            try:
                window.resize(window.size)  # reopens the mode with the new swap interval
            except pygame.error:
                log.exception("Could not change vsync")
                self.flash("VSync applies after a restart", UI["warning"])
        self.app.graphics_changed()

    def adjust_fps(self, step: int) -> None:
        self.display_cfg.fps_cap = cycle(list(FPS_CHOICES), self.display_cfg.fps_cap, step)

    def adjust_ui_scale(self, step: int) -> None:
        self.display_cfg.ui_scale = clamp_step(self.display_cfg.ui_scale, 0.05, 0.75, 1.5, step)
        self.app.graphics_changed()

    def toggle_debug(self, _: int) -> None:
        self.app.show_debug = not self.app.show_debug
        self.display_cfg.show_fps = self.app.show_debug

    # Graphics -----------------------------------------------------------------------------------------
    def quality_label(self) -> str:
        d = self.display_cfg
        return f"Custom ({d.quality.title()} base)" if d.custom else d.quality.title()

    def adjust_quality(self, step: int) -> None:
        d = self.display_cfg
        # From Custom, the first step returns to the preset it was based on.
        quality = d.quality if d.custom else cycle(list(QUALITY_LEVELS), d.quality, step)
        d.apply_preset(quality)
        self.app.graphics_changed()

    def detail_label(self, key: str) -> str:
        value = getattr(self.display_cfg, key)
        if value == "auto":
            return f"Auto ({self.display_cfg.quality.title()})"
        return value.title()

    def adjust_detail(self, key: str, step: int) -> None:
        setattr(self.display_cfg, key, cycle(list(DETAIL_CHOICES), getattr(self.display_cfg, key), step))
        self.app.graphics_changed()

    def adjust_adaptation_speed(self, step: int) -> None:
        speeds = [0.25, 0.5, 1.0, 2.0, 4.0]
        d = self.display_cfg
        current = min(speeds, key=lambda s: abs(s - d.adaptation_speed))
        d.adaptation_speed = speeds[max(0, min(len(speeds) - 1, speeds.index(current) + step))]

    def toggle_hdr_buffers(self, _: int) -> None:
        d = self.display_cfg
        d.hdr_buffers = "compact" if d.hdr_buffers == "full" else "full"
        self.app.graphics_changed()

    def adjust_visual_style(self, step: int) -> None:
        self.display_cfg.visual_style = cycle(list(VISUAL_STYLES), self.display_cfg.visual_style, step)

    def adjust_exposure(self, step: int) -> None:
        self.display_cfg.exposure_ev = clamp_step(self.display_cfg.exposure_ev, 0.5, -3.0, 3.0, step)

    def adjust_msaa(self, step: int) -> None:
        self.display_cfg.msaa = cycle(list(MSAA_CHOICES), self.display_cfg.msaa, step)
        self.app.graphics_changed()

    def adjust_render_scale(self, step: int) -> None:
        self.display_cfg.render_scale = clamp_step(self.display_cfg.render_scale, 0.05, 0.5, 1.0, step)
        self.app.graphics_changed()

    def adjust_bloom_strength(self, step: int) -> None:
        self.display_cfg.bloom_strength = clamp_step(self.display_cfg.bloom_strength, 0.1, 0.0, 1.5, step)

    def adjust_fov(self, step: int) -> None:
        self.display_cfg.fov = clamp_step(self.display_cfg.fov, 2.0, 45.0, 90.0, step)

    def gpu_label(self) -> str:
        renderer = self.app.window.renderer if self.app.window is not None else None
        return renderer.gpu.name if renderer is not None else "None"

    @staticmethod
    def hd_textures_installed() -> bool:
        from starbound_remastered.gfx import texpack

        return texpack.find() is not None

    def ray_tracing_hint(self) -> str:
        """Why it is off although it was switched on."""
        from starbound_remastered.gfx import raytrace

        return f"Off: {raytrace.unavailable}" if self.display_cfg.ray_tracing and raytrace.unavailable else ""

    def ray_tracing_label(self) -> str:
        from starbound_remastered.gfx import raytrace

        if self.display_cfg.ray_tracing and raytrace.unavailable:
            return "Not on this computer"
        return on_off(self.display_cfg.ray_tracing)

    def hd_textures_label(self) -> str:
        if not self.hd_textures_installed():
            return "Not installed"
        return on_off(self.display_cfg.hd_textures)

    def toggle(self, name: str) -> None:
        setattr(self.display_cfg, name, not getattr(self.display_cfg, name))
        self.app.graphics_changed()

    # Audio --------------------------------------------------------------------------------------------
    def adjust_volume(self, name: str, step: int) -> None:
        """Volume in steps of 10%; heard at once (the audio manager reads the config every frame)."""
        audio = self.app.config.audio
        value = round(getattr(audio, name) * 10 + step) / 10
        setattr(audio, name, max(0.0, min(1.0, value)))

    # Updates ------------------------------------------------------------------------------------------
    def updates_items(self) -> list[Item]:
        return [Item("Update server", self.open_updates, value=self.updates_label, key="updates",
                     hint="Paste its link, look for a new version and install it")]

    def updates_label(self) -> str:
        updates = self.app.updates
        if updates.available:
            return f"{updates.release.version} is out"
        return "Set" if self.app.config.network.update_link else "None"

    def open_updates(self) -> None:
        from starbound_remastered.scenes.updates import UpdatesScene

        self.app.scenes.push(UpdatesScene(self.app, self.in_game))

    # Controls -----------------------------------------------------------------------------------------
    def open_rebind(self) -> None:
        self.app.scenes.push(KeyBindingsScene(self.app, overlay=self.in_game))

    def open_reference(self) -> None:
        from starbound_remastered.scenes.info import ControlsScene

        self.app.scenes.push(ControlsScene(self.app, overlay=self.in_game))

    def reset_controls(self) -> None:
        reset_bindings(self.app)
        self.flash("Controls restored", UI["good"])

    # Defaults and leaving -----------------------------------------------------------------------------------
    def restore_defaults(self) -> None:
        cfg = self.app.config
        defaults = default_config(self.app.platform).display
        old_size, old_full = (cfg.display.width, cfg.display.height), cfg.display.fullscreen
        for name in DisplayConfig.__dataclass_fields__:
            if name == "fullscreen":
                continue
            setattr(cfg.display, name, getattr(defaults, name))
        audio_defaults = AudioConfig()
        for name in AudioConfig.__dataclass_fields__:
            setattr(cfg.audio, name, getattr(audio_defaults, name))
        self.app.show_debug = cfg.display.show_fps
        if old_full != defaults.fullscreen:
            self.toggle_fullscreen()
        if (cfg.display.width, cfg.display.height) != old_size:
            self.apply_resolution((cfg.display.width, cfg.display.height))
        self.app.graphics_changed()
        self.flash("Display, graphics and sound settings restored", UI["good"])

    def back(self) -> None:
        if not self.app.save_config():
            log.warning("Settings could not be saved")
        self.app.scenes.pop()

    # Drawing --------------------------------------------------------------------------------------------------
    def render(self, frame: Any, alpha: float) -> None:
        c = frame.ui
        draw_menu_backdrop(frame, self.app, self.overlay, self.blur)
        w = min(c.px(1180), c.width - c.px(80))
        h = min(c.px(720), c.height - c.px(150))
        t = ease_out(self.time / 0.3)
        rect = pygame.Rect(c.width // 2 - w // 2, c.height // 2 - h // 2 - c.px(10) + round((1 - t) * c.px(30)), w, h)
        c.panel(rect, alpha=240 if self.overlay else 205, glow=True)
        c.text(self.title, (rect.x + c.px(40), rect.y + c.px(30)), 40, UI["text_bright"], "display")
        c.text("Changes apply at once and are saved when you leave.", (rect.x + c.px(40), rect.y + c.px(86)), 17,
               UI["text_dim"])
        split = rect.x + c.px(330)
        top = rect.y + c.px(136)
        pygame.draw.line(c.surface, UI["border_dark"], (split, top), (split, rect.bottom - c.px(30)), max(1, c.px(1)))
        self._draw_sections(c, pygame.Rect(rect.x + c.px(20), top, split - rect.x - c.px(40),
                                           rect.bottom - top - c.px(30)))
        right = pygame.Rect(split + c.px(24), top, rect.right - split - c.px(56), rect.bottom - top - c.px(96))
        self._items_rect = right
        name = dict(SECTIONS).get(self.section, "")
        c.text(name.upper(), (right.x + c.px(20), top - c.px(4)), 15, UI["highlight"], "bold")
        body = pygame.Rect(right.x, top + c.px(34), right.width, right.height - c.px(34))
        if self.focus == "items":
            self.items.draw(c, body, row_height=54, size=22, value_width=0.4, time=self.time)
        else:
            self._draw_preview(c, body)
        hint = ""
        current = self.items.current if self.focus == "items" else self.menu.current
        if current is not None:
            hint = (current.key == "ray_tracing" and self.ray_tracing_hint()) or current.hint
        if hint:
            c.text(hint, (right.x + c.px(20), rect.bottom - c.px(56)), 17, UI["text_dim"],
                   max_width=right.width - c.px(20))
        if self.focus == "items":
            footer_hint(c, [("↑↓", "choose"), ("←→", "change"), ("Enter", "select"), ("Esc", "sections")])
        else:
            footer_hint(c, [("↑↓", "section"), ("→ Enter", "open"), ("Esc", "save and close")])
        self.draw_toast(c)

    def _draw_sections(self, c: Canvas, area: pygame.Rect) -> None:
        self._section_rects = []
        rh = c.px(58)
        y = area.y
        for i, item in enumerate(self.menu.items):
            if item.key == "defaults":
                y = max(y + c.px(20), area.bottom - rh * 2)
            r = pygame.Rect(area.x, y, area.width, rh - c.px(8))
            selected = i == self.menu.index
            active = item.key == self.section
            if selected and self.focus == "sections":
                c.gradient_h(r, UI["highlight"], 80, 10)
                pygame.draw.rect(c.surface, UI["highlight"], (r.x, r.y, c.px(4), r.height))
            elif active:
                c.fill_rect(r, (255, 255, 255), 16, radius=6)
                pygame.draw.rect(c.surface, UI["accent"], (r.x, r.y, c.px(4), r.height))
            color = UI["text_bright"] if (selected and self.focus == "sections") or active else UI["text"]
            weight = "display" if item.key in dict(SECTIONS) else "medium"
            c.text(item.label, (r.x + c.px(22), r.centery), 23 if weight == "display" else 20, color, weight,
                   valign="middle")
            if item.key in dict(SECTIONS):
                c.chevron((r.right - c.px(18), r.centery), (1, 0), c.px(6),
                          UI["highlight"] if active else UI["text_dim"])
            self._section_rects.append((i, r))
            y += rh

    def _draw_preview(self, c: Canvas, area: pygame.Rect) -> None:
        """The section's settings, read-only, while the section list has the focus."""
        rh = c.px(54)
        for row, item in enumerate(self.items.items[: max(1, area.height // rh)]):
            r = pygame.Rect(area.x, area.y + row * rh, area.width, rh - c.px(6))
            color = UI["text"] if item.is_enabled else UI["text_dim"]
            c.text(item.label, (r.x + c.px(20), r.centery), 22, color, "medium", valign="middle")
            if item.value is not None:
                c.text(item.value(), (r.right - c.px(16), r.centery), 20, UI["text_dim"], "medium", align="right",
                       valign="middle")


def reset_bindings(app) -> None:  # type: ignore[no-untyped-def]
    for action in REBINDABLE_ACTIONS:
        app.config.controls.bindings[action] = list(DEFAULT_BINDINGS[action])
    if app.input_map is not None:
        app.apply_bindings()


class KeyBindingsScene(MenuScene):
    """Rebinding flight and screen keys: Enter, then press the new key. Left/Right pick the key slot."""

    title = "Rebind Keys"

    def __init__(self, app, overlay: bool = False) -> None:  # type: ignore[no-untyped-def]
        self.overlay = overlay
        self.slot = 0
        self.capturing: str | None = None
        self._cells: list[tuple[int, int, pygame.Rect]] = []  # (row, slot, rect)
        self._rows: list[tuple[int, pygame.Rect]] = []
        super().__init__(app)

    @property
    def bindings(self) -> dict[str, list[str]]:
        return self.app.config.controls.bindings

    def build_items(self) -> list[Item]:
        items = [Item(ACTION_LABELS[action], (lambda a=action: self.begin_capture(a)), adjust=self.change_slot,
                      key=action) for action in REBINDABLE_ACTIONS]
        items.append(Item("Reset controls", self.reset_controls, key="reset"))
        items.append(Item("Back", self.back, key="back"))
        return items

    def change_slot(self, step: int) -> None:
        self.slot = (self.slot + step) % MAX_KEYS_PER_ACTION

    def begin_capture(self, action: str) -> None:
        self.capturing = action
        self._toast = None

    def cancel_capture(self) -> None:
        self.capturing = None
        self.flash("Cancelled", UI["text_dim"])

    def handle_event(self, event: pygame.event.Event) -> bool:
        if self.capturing is None or event.type != pygame.KEYDOWN:
            return False
        action = self.capturing
        self.capturing = None
        if event.key == pygame.K_ESCAPE and action != "pause":
            self.flash("Cancelled", UI["text_dim"])
            return True
        name = key_name(event.key)
        if not name or name == "unknown key":
            self.app.audio.play("ui_error")
            self.flash("That key can't be bound", UI["danger"])
            return True
        displaced = rebind(self.bindings, action, self.slot, name, exclusive_group(action))
        if self.app.input_map is not None:
            self.app.apply_bindings()
        self.app.audio.play("ui_select")
        if displaced:
            self.flash(f"{key_label(name)} moved from {ACTION_LABELS[displaced[0]]}", UI["warning"])
        else:
            self.flash(f"{ACTION_LABELS[action]} = {key_label(name)}", UI["good"])
        return True

    def reset_controls(self) -> None:
        reset_bindings(self.app)
        self.flash("Controls restored", UI["good"])

    def handle_action(self, action: str) -> None:
        if self.capturing is not None:
            return
        super().handle_action(action)

    def handle_mouse(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.MOUSEBUTTONDOWN and self.capturing is not None:
            self.cancel_capture()
            return True
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 3:
            self.back()
            return True
        if event.type == pygame.MOUSEWHEEL:
            self.menu.scroll = max(0, min(len(self.menu.items) - self.menu.visible_rows, self.menu.scroll - event.y))
            return True
        if event.type not in (pygame.MOUSEMOTION, pygame.MOUSEBUTTONDOWN):
            return False
        for row, slot, rect in self._cells:
            if rect.collidepoint(event.pos):
                self.menu.index = row
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    self.slot = slot
                    self.app.audio.play("ui_select")
                    self.begin_capture(REBINDABLE_ACTIONS[row])
                return True
        for row, rect in self._rows:
            if rect.collidepoint(event.pos):
                self.menu.index = row
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    self.app.audio.play("ui_select")
                    item = self.menu.items[row]
                    if item.action:
                        item.action()
                return True
        return False

    def back(self) -> None:
        if not self.app.save_config():
            log.warning("Controls could not be saved")
        self.app.scenes.pop()

    # Drawing ----------------------------------------------------------------------------------------------
    def render(self, frame: Any, alpha: float) -> None:
        c = frame.ui
        draw_menu_backdrop(frame, self.app, self.overlay, self.blur)
        w = min(c.px(1100), c.width - c.px(80))
        h = min(c.px(900), c.height - c.px(130))
        t = ease_out(self.time / 0.3)
        rect = pygame.Rect(c.width // 2 - w // 2, c.height // 2 - h // 2 - c.px(14) + round((1 - t) * c.px(30)), w, h)
        c.panel(rect, alpha=240 if self.overlay else 210, glow=True)
        x = rect.x + c.px(40)
        c.text(self.title, (x, rect.y + c.px(28)), 38, UI["text_bright"], "display")
        c.text("Enter, then press the new key. A key drives one action: taking it moves it from another.",
               (x, rect.y + c.px(80)), 17, UI["text_dim"], max_width=rect.width - c.px(80))
        col1 = rect.x + int(rect.width * 0.52)
        col_w = (rect.right - c.px(40) - col1) // MAX_KEYS_PER_ACTION
        header_y = rect.y + c.px(124)
        c.text("ACTION", (x, header_y), 14, UI["text_dim"], "bold")
        for s, name in enumerate(("PRIMARY", "SECONDARY")[:MAX_KEYS_PER_ACTION]):
            c.text(name, (col1 + s * col_w + col_w // 2, header_y), 14, UI["text_dim"], "bold", align="center")
        body = pygame.Rect(rect.x + c.px(24), header_y + c.px(30), rect.width - c.px(48),
                           rect.bottom - header_y - c.px(30) - c.px(24))
        rh = c.px(44)
        menu = self.menu
        menu.visible_rows = max(1, body.height // rh)
        if menu.index < menu.scroll:
            menu.scroll = menu.index
        elif menu.index >= menu.scroll + menu.visible_rows:
            menu.scroll = menu.index - menu.visible_rows + 1
        menu.scroll = max(0, min(menu.scroll, max(0, len(menu.items) - menu.visible_rows)))
        self._cells, self._rows = [], []
        for row in range(menu.scroll, min(len(menu.items), menu.scroll + menu.visible_rows)):
            item = menu.items[row]
            r = pygame.Rect(body.x, body.y + (row - menu.scroll) * rh, body.width, rh - c.px(4))
            selected = row == menu.index
            if selected:
                c.gradient_h(r, UI["highlight"], 60, 6)
                pygame.draw.rect(c.surface, UI["highlight"], (r.x, r.y, c.px(4), r.height))
            elif row % 2 == 0:
                c.fill_rect(r, (255, 255, 255), 8, radius=6)
            c.text(item.label, (r.x + c.px(18), r.centery), 20, UI["text_bright"] if selected else UI["text"],
                   "medium", valign="middle")
            self._rows.append((row, r))
            if item.key not in REBINDABLE_ACTIONS:
                continue
            keys = self.bindings.get(item.key, [])
            for s in range(MAX_KEYS_PER_ACTION):
                cell = pygame.Rect(col1 + s * col_w + c.px(10), r.y + c.px(4), col_w - c.px(20), r.height - c.px(8))
                active = selected and s == self.slot
                if self.capturing == item.key and s == self.slot:
                    glow = int(90 + 120 * pulse(self.time, 1.5))
                    c.fill_rect(cell, UI["accent"], glow, radius=6)
                    c.text("Press a key…", cell.center, 17, (20, 14, 6), "bold", align="center", valign="middle")
                else:
                    if active:
                        c.fill_rect(cell, UI["highlight"], 40, radius=6)
                        pygame.draw.rect(c.surface, UI["highlight"], cell, max(1, c.px(2)), border_radius=c.px(6))
                    if s < len(keys):
                        th = c.text_size("Ag", 16, "bold")[1] + c.px(4)
                        c.key_cap(key_label(keys[s]), (cell.centerx, cell.centery - th // 2), 16, align="center")
                    else:
                        c.text("—", cell.center, 18, UI["text_dim"], align="center", valign="middle")
                self._cells.append((row, s, cell))
        if len(menu.items) > menu.visible_rows:
            track = pygame.Rect(rect.right - c.px(16), body.y, c.px(4), body.height)
            c.fill_rect(track, (255, 255, 255), 30, radius=2)
            frac = menu.visible_rows / len(menu.items)
            c.fill_rect(pygame.Rect(track.x, track.y + round(track.height * menu.scroll / len(menu.items)),
                                    track.width, max(c.px(20), round(track.height * frac))), UI["highlight"], 200,
                        radius=2)
        if self.capturing is not None:
            esc = "Esc binds Pause; click to cancel" if self.capturing == "pause" else "Esc or a click cancels"
            footer_hint(c, [("Key", f"bind to {ACTION_LABELS[self.capturing]}"), ("Esc", esc)])
        else:
            footer_hint(c, [("↑↓", "action"), ("←→", "key slot"), ("Enter", "rebind"), ("Esc", "save and close")])
        self.draw_toast(c)
