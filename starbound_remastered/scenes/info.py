"""Reference screens: every control at a glance, and the credits.

Both sit in a live 3D scene: over the title screen's cinematic backdrop, or (the controls, opened from
the pause menu) over the frozen game, blurred and dimmed. The helpers at the top are shared by the
other menu screens in ``saves`` and ``settings``.
"""

from __future__ import annotations

from typing import Any

import pygame

from starbound_remastered import GAME_TITLE, RULES_ORIGIN, __version__
from starbound_remastered.core.config import ACTION_LABELS
from starbound_remastered.core.scene import Scene
from starbound_remastered.ui.canvas import Canvas, ease_out
from starbound_remastered.ui.theme import UI, Color

from starbound_remastered.scenes.common import footer_hint

# Shared backdrop ------------------------------------------------------------------------------------------------
_BACKDROP: Any = None


def title_backdrop() -> Any:
    """One :class:`~starbound_remastered.scenes.title.TitleBackdrop` for every menu (its planets are costly)."""
    global _BACKDROP
    if _BACKDROP is None:
        from starbound_remastered.scenes.title import TitleBackdrop

        _BACKDROP = TitleBackdrop()
    return _BACKDROP


def draw_menu_backdrop(frame: Any, app: Any, overlay: bool, blur: float = 0.85, shade: int = 110) -> None:
    """Behind a menu: the blurred, dimmed game (``overlay``) or the title screen's 3D scene, shaded.

    Over the game the interface drawn below (the HUD, the pause menu this was opened from) is wiped, so only
    the blurred 3D scene shows behind this menu."""
    c = frame.ui
    if overlay:
        frame.window.blur = max(frame.window.blur, blur)
        c.surface.fill((0, 0, 0, 0))
        c.dim(120, (2, 4, 12))
        return
    if frame.r is not None:
        view, focus = title_backdrop().draw(frame.r, app.time + 20.0, frame.window.render_size)
        frame.window.cinema_shot(view, focus)
    c.dim(shade, (2, 4, 12))


def under_title(app: Any) -> bool:
    """Whether the stack below is the title screen (no game is running)."""
    from starbound_remastered.scenes.title import TitleScene

    stack = app.scenes.stack
    return not stack or isinstance(stack[0], TitleScene)


KEY_LABELS = {
    "left shift": "L Shift", "right shift": "R Shift", "left ctrl": "L Ctrl", "right ctrl": "R Ctrl",
    "left alt": "L Alt", "right alt": "R Alt", "return": "Enter", "escape": "Esc", "backspace": "Backspace",
    "space": "Space", "tab": "Tab", "delete": "Delete", "up": "↑", "down": "↓", "left": "←", "right": "→",
    "page up": "PgUp", "page down": "PgDn", "keypad enter": "Num Enter",
}


def key_label(name: str) -> str:
    """A pygame key name as shown on a key cap: ``"left shift"`` → ``"L Shift"``, ``"f11"`` → ``"F11"``."""
    if name in KEY_LABELS:
        return KEY_LABELS[name]
    if len(name) <= 3:
        return name.upper()
    return name.title()


def key_caps(c: Canvas, keys: list[str], right: int, cy: int, size: float = 15, color: Color = UI["text_bright"],
             empty: str = "—") -> int:
    """Key caps right-aligned to ``right``, vertically centred on ``cy``; returns the left edge used."""
    x = right
    if not keys:
        w = c.text(empty, (x, cy), size, UI["text_dim"], align="right", valign="middle").width
        return x - w
    for name in reversed(keys):
        h = c.text_size("Ag", size, "bold")[1] + c.px(4)
        r = c.key_cap(key_label(name), (x, cy - h // 2), size, color, align="right")
        x = r.x - c.px(8)
    return x


def page_title(c: Canvas, title: str, subtitle: str, time: float, x: int | None = None, y: int | None = None) -> None:
    t = ease_out(time / 0.5)
    x = c.px(110) if x is None else x
    y = (c.px(70) if y is None else y) - round((1 - t) * c.px(16))
    c.text(title, (x, y), 52, UI["text_bright"], "display", alpha=int(255 * t))
    if subtitle:
        c.text(subtitle, (x + c.px(2), y + c.px(66)), 19, UI["text_dim"], "body", alpha=int(255 * t))


# Controls reference -------------------------------------------------------------------------------------------------
CONTROL_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Flight", ("thrust", "reverse", "rotate_left", "rotate_right", "brake", "evade", "jump")),
    ("Ship systems", ("mine", "fire", "repair", "interact", "hail")),
    ("Screens", ("map", "journal", "inventory", "pause")),
    ("Menus", ("ui_up", "ui_down", "ui_left", "ui_right", "ui_confirm", "ui_back", "ui_drop")),
    ("Window", ("toggle_fullscreen", "toggle_debug", "photo")),
)
#: Which groups share each column, left to right.
CONTROL_COLUMNS: tuple[tuple[str, ...], ...] = (("Flight", "Window"), ("Ship systems", "Screens"), ("Menus",))


def control_groups() -> list[tuple[str, list[str]]]:
    """The groups, plus "Other" for any action the groups miss, so every action is listed."""
    groups = [(name, list(actions)) for name, actions in CONTROL_GROUPS]
    listed = {a for _, actions in groups for a in actions}
    rest = [a for a in ACTION_LABELS if a not in listed]
    if rest:
        groups.append(("Other", rest))
    return groups


class ControlsScene(Scene):
    """A read-only sheet of every action and the keys bound to it, in grouped columns."""

    ui_sounds = True

    def __init__(self, app, overlay: bool = False) -> None:  # type: ignore[no-untyped-def]
        super().__init__(app)
        self.overlay = overlay
        self.time = 0.0

    def keys_for(self, action: str) -> list[str]:
        return list(self.app.config.controls.bindings.get(action, []))

    def rows(self) -> list[tuple[str, list[tuple[str, list[str]]]]]:
        """``[(group, [(action label, keys)])]`` in display order (for drawing and tests)."""
        return [(name, [(ACTION_LABELS.get(a, a), self.keys_for(a)) for a in actions])
                for name, actions in control_groups()]

    def handle_action(self, action: str) -> None:
        if action in ("ui_back", "pause"):
            self.back()
        elif action == "ui_confirm":
            self.open_rebind()

    def handle_mouse(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.MOUSEBUTTONDOWN and event.button in (1, 3):
            self.app.audio.play("ui_back")
            self.back()
            return True
        return False

    def open_rebind(self) -> None:
        from starbound_remastered.scenes.settings import KeyBindingsScene

        self.app.scenes.push(KeyBindingsScene(self.app, overlay=self.overlay))

    def back(self) -> None:
        self.app.scenes.pop()

    def update(self, dt: float) -> None:
        self.time += dt

    def render(self, frame: Any, alpha: float) -> None:
        c = frame.ui
        draw_menu_backdrop(frame, self.app, self.overlay)
        page_title(c, "Controls", "Every action and its keys. Rebind them under Settings → Controls.", self.time)
        groups = dict(self.rows())
        columns = [list(col) for col in CONTROL_COLUMNS]
        extra = [name for name in groups if not any(name in col for col in columns)]
        columns[-1].extend(extra)
        gap = c.px(28)
        left = c.px(110)
        width = (c.width - left * 2 - gap * (len(columns) - 1)) // len(columns)
        top = c.px(190)
        row_h = c.px(44)
        for ci, names in enumerate(columns):
            t = ease_out((self.time - 0.06 * ci) / 0.4)
            x = left + ci * (width + gap)
            y = top + round((1 - t) * c.px(24))
            for name in names:
                entries = groups.get(name, [])
                h = c.px(64) + len(entries) * row_h + c.px(14)
                rect = pygame.Rect(x, y, width, h)
                c.panel(rect, alpha=int((235 if self.overlay else 190) * t), glow=True)
                c.text(name.upper(), (x + c.px(24), y + c.px(20)), 16, UI["highlight"], "bold", alpha=int(255 * t))
                ry = y + c.px(58)
                for i, (label, keys) in enumerate(entries):
                    cy = ry + i * row_h + row_h // 2
                    if i % 2 == 0:
                        c.fill_rect(pygame.Rect(x + c.px(10), cy - row_h // 2, width - c.px(20), row_h),
                                    (255, 255, 255), 10, radius=6)
                    edge = key_caps(c, keys, x + width - c.px(22), cy, 15)
                    c.text(label, (x + c.px(24), cy), 19, UI["text"], "medium", valign="middle",
                           max_width=max(c.px(60), edge - x - c.px(40)))
                y += h + c.px(22)
        footer_hint(c, [("Esc", "back"), ("Enter", "rebind keys")])


# Credits -------------------------------------------------------------------------------------------------------------------
#: (style, text): "title", "subtitle", "heading", "name", "line", "small" or "gap" (text = design pixels).
CREDITS: tuple[tuple[str, str], ...] = (
    ("title", "STARBOUND HORIZONS"),
    ("subtitle", "REMASTERED"),
    ("small", f"{GAME_TITLE} {__version__} — a 3D space exploration sandbox"),
    ("gap", "90"),
    ("heading", "Created by"),
    ("name", "Jafet Egill Jafetsson"),
    ("line", "Icelandic game developer · Reykjavík, Iceland"),
    ("small", "Starbound Horizons began as the idea of one individual, who imagined a galaxy to explore"),
    ("small", "and saw it through from a single spark to the game you are playing."),
    ("gap", "90"),
    ("heading", "Game rules"),
    ("line", f"The universe, economy, ships, missions and every other rule come from {RULES_ORIGIN},"),
    ("line", "the original 2D Starbound Horizons, unchanged: its saves fly here too."),
    ("gap", "60"),
    ("heading", "Remastered edition"),
    ("line", "A hardware-accelerated 3D renderer: HDR lighting, bloom and multisampling"),
    ("line", "A hover chase camera, high-resolution interface and frosted-glass menus"),
    ("line", "Every ship, station, planet, star and nebula is generated in code"),
    ("gap", "60"),
    ("heading", "Sound and music"),
    ("line", "All sound effects and music are procedural, composed and synthesised in Python"),
    ("line", "on first launch: orchestral and synth models, convolution reverb, no sample files."),
    ("small", "Horizons · Deep Drift · Orbital Commons · Alien Soil · Hostile Contact"),
    ("gap", "60"),
    ("heading", "The Meridian Signal"),
    ("line", "Story campaign voices: Piper neural text-to-speech (GNU GPL 3.0 or later)"),
    ("line", "Voice model en_US-libritts_r-medium, trained on LibriTTS-R"),
    ("small", "LibriTTS-R by Koizumi et al. (openslr.org/141), CC BY 4.0 · radio and alien voice processing in Python"),
    ("gap", "60"),
    ("heading", "The sky"),
    ("line", "Bright stars: the HYG database v4.4 by David Nash (astronexus), codeberg.org/astronexus/hyg"),
    ("small", "CC BY-SA 4.0 · converted (stars to magnitude 6.5, reformatted); the converted file is under the same licence"),
    ("line", "Fainter stars, the Milky Way and every other galaxy are modelled in code"),
    ("gap", "60"),
    ("heading", "Fonts"),
    ("line", "Quicksand — © 2011 The Quicksand Project Authors"),
    ("small", "SIL Open Font License 1.1"),
    ("gap", "22"),
    ("line", "DejaVu Sans — © 2003 Bitstream, Inc.; DejaVu changes are in the public domain"),
    ("small", "Bitstream Vera Fonts licence"),
    ("gap", "60"),
    ("heading", "Built with"),
    ("line", "Python"),
    ("line", "Pygame — windowing, input, text and sound (GNU LGPL 2.1)"),
    ("line", "ModernGL — OpenGL 3.3 rendering (MIT licence)"),
    ("line", "NumPy — signal processing for the sound and voices (BSD licence)"),
    ("line", "ONNX Runtime — runs the voice model (MIT licence)"),
    ("gap", "60"),
    ("heading", "Licence"),
    ("line", "Starbound Horizons Remastered is free software under the MIT licence"),
    ("gap", "120"),
    ("subtitle", "Thanks for flying"),
    ("gap", "40"),
)

_STYLE: dict[str, tuple[float, str, str, float]] = {  # size, weight, colour role, line height (design px)
    "title": (76, "display", "text_bright", 88),
    "subtitle": (30, "display", "accent", 52),
    "name": (46, "display", "text_bright", 62),
    "heading": (18, "bold", "highlight", 40),
    "line": (22, "medium", "text", 36),
    "small": (17, "body", "text_dim", 30),
}


def credits_height() -> float:
    return sum(float(text) if style == "gap" else _STYLE[style][3] for style, text in CREDITS)


class CreditsScene(Scene):
    """The credits roll slowly over the title screen's 3D scene; arrows or the wheel move them, Esc closes."""

    ui_sounds = True
    speed = 42.0  # design pixels per second

    def __init__(self, app) -> None:  # type: ignore[no-untyped-def]
        super().__init__(app)
        self.time = 0.0
        self.offset = 0.0  # design pixels scrolled
        self.nudge = 0.0  # extra scroll asked for with the arrows or wheel, applied smoothly

    def handle_action(self, action: str) -> None:
        if action in ("ui_back", "ui_confirm", "pause"):
            self.back()
        elif action == "ui_down":
            self.nudge += 160.0
        elif action == "ui_up":
            self.nudge -= 160.0

    def handle_mouse(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.MOUSEWHEEL:
            self.nudge -= event.y * 90.0
            return True
        if event.type == pygame.MOUSEBUTTONDOWN and event.button in (1, 3):
            self.app.audio.play("ui_back")
            self.back()
            return True
        return False

    def back(self) -> None:
        self.app.scenes.pop()

    def update(self, dt: float) -> None:
        self.time += dt
        step = self.nudge * min(1.0, dt * 6.0)
        self.nudge -= step
        self.offset += self.speed * dt + step
        period = credits_height() + 1080.0
        self.offset = max(-200.0, self.offset)
        if self.offset > period:
            self.offset -= period

    def render(self, frame: Any, alpha: float) -> None:
        c = frame.ui
        draw_menu_backdrop(frame, self.app, False, shade=60)
        band = pygame.Rect(c.width // 2 - c.px(620), 0, c.px(1240), c.height)
        c.gradient_h(pygame.Rect(band.x, 0, band.width // 2, c.height), (2, 4, 12), 0, 185)
        c.gradient_h(pygame.Rect(band.centerx, 0, band.width // 2, c.height), (2, 4, 12), 185, 0)
        design_h = c.height / c.scale
        y = design_h - self.offset
        cx = c.width // 2
        for style, text in CREDITS:
            if style == "gap":
                y += float(text)
                continue
            size, weight, role, line_h = _STYLE[style]
            sy = c.px(y)
            if -c.px(line_h) < sy < c.height:
                c.text(text, (cx, sy), size, UI[role], weight, align="center", shadow=style != "title")
            y += line_h
        edge = c.px(190)  # the roll fades in at the bottom and out at the top
        c.gradient_v(pygame.Rect(0, 0, c.width, edge), (2, 4, 12), 225, 0)
        c.gradient_v(pygame.Rect(0, c.height - edge, c.width, edge), (2, 4, 12), 0, 225)
        footer_hint(c, [("↑↓", "scroll"), ("Esc", "back")])
