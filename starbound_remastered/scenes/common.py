"""Shared pieces of the menu screens.

:class:`MenuScene` is a titled panel with a :class:`~starbound_remastered.ui.widgets.Menu`, drawn over a
live 3D scene: either the scene below (``overlay = True``: the game keeps showing, blurred and dimmed)
or a backdrop of its own (override :meth:`draw_backdrop`).
"""

from __future__ import annotations

from typing import Any

import pygame

from starbound_remastered.core.scene import Scene
from starbound_remastered.ui.canvas import Canvas, ease_out
from starbound_remastered.ui.theme import UI, Color
from starbound_remastered.ui.widgets import Item, Menu


class MenuScene(Scene):
    ui_sounds = True
    overlay = False
    title = ""
    subtitle = ""
    panel_width = 640
    blur = 0.85  # how much an overlay blurs the scene below

    def __init__(self, app) -> None:  # type: ignore[no-untyped-def]
        super().__init__(app)
        self.time = 0.0
        self.menu = Menu(self.build_items())
        self._toast: tuple[str, Color, float] | None = None

    # Items ------------------------------------------------------------------------------------------
    def build_items(self) -> list[Item]:
        return []

    def refresh_items(self) -> None:
        key = self.menu.current.key or self.menu.current.label if self.menu.current else ""
        self.menu = Menu(self.build_items())
        if key:
            self.menu.select_key(key)

    def flash(self, text: str, color: Color = UI["warning"]) -> None:
        self._toast = (text, color, 3.0)

    # Input ----------------------------------------------------------------------------------------------
    def handle_action(self, action: str) -> None:
        if action == "ui_back":
            self.back()
            return
        self.menu.handle_action(action)

    def handle_mouse(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 3:
            self.back()
            return True
        used = self.menu.handle_mouse(event)
        if used and event.type == pygame.MOUSEBUTTONDOWN:
            self.app.audio.play("ui_select")
        return used

    def back(self) -> None:
        self.app.scenes.pop()

    def update(self, dt: float) -> None:
        self.time += dt
        if self._toast is not None:
            text, color, left = self._toast
            self._toast = (text, color, left - dt) if left > dt else None

    # Drawing -------------------------------------------------------------------------------------------
    def draw_backdrop(self, frame: Any, alpha: float) -> None:
        """3D behind the panel when this is not an overlay (override)."""

    def panel_rect(self, c: Canvas) -> pygame.Rect:
        w = c.px(self.panel_width)
        rows = len(self.menu.items)
        h = c.px(150) + min(rows, 11) * c.px(56) + c.px(70)
        h = min(h, c.height - c.px(120))
        return pygame.Rect(c.width // 2 - w // 2, c.height // 2 - h // 2, w, h)

    def render(self, frame: Any, alpha: float) -> None:
        c = frame.ui
        if self.overlay:
            frame.window.blur = max(frame.window.blur, self.blur)
            c.dim(70)
        else:
            self.draw_backdrop(frame, alpha)
        self.draw_panel(c)
        self.draw_toast(c)

    def draw_panel(self, c: Canvas) -> pygame.Rect:
        rect = self.panel_rect(c)
        t = ease_out(self.time / 0.25)
        rect = rect.move(0, round((1 - t) * c.px(30)))
        c.panel(rect, alpha=205, glow=True)
        x = rect.x + c.px(36)
        c.text(self.title, (x, rect.y + c.px(30)), 34, UI["text_bright"], "display")
        if self.subtitle:
            c.text(self.subtitle, (x, rect.y + c.px(80)), 17, UI["text_dim"], "body", max_width=rect.width - c.px(72))
        body = pygame.Rect(rect.x + c.px(16), rect.y + c.px(124), rect.width - c.px(36),
                           rect.height - c.px(124) - c.px(64))
        self.menu.draw(c, body, time=self.time)
        item = self.menu.current
        if item is not None and item.hint:
            c.text(item.hint, (x, rect.bottom - c.px(44)), 16, UI["text_dim"], "body", max_width=rect.width - c.px(72))
        return rect

    def draw_toast(self, c: Canvas) -> None:
        if self._toast is None:
            return
        text, color, left = self._toast
        alpha = int(255 * min(1.0, left / 0.4))
        tw, th = c.text_size(text, 20, "display")
        r = pygame.Rect(c.width // 2 - tw // 2 - c.px(24), c.height - c.px(120), tw + c.px(48), th + c.px(20))
        c.fill_rect(r, UI["panel"], min(230, alpha), radius=10)
        c.text(text, r.center, 20, color, "display", align="center", valign="middle", alpha=alpha)


def footer_hint(c: Canvas, parts: list[tuple[str, str]], y: int | None = None) -> None:
    """Key hints along the bottom edge: [(key, what it does)]."""
    y = c.height - c.px(44) if y is None else y
    widths = []
    for key, label in parts:
        widths.append(c.text_size(key, 14, "bold")[0] + c.px(14) + c.px(8) + c.text_size(label, 14)[0] + c.px(26))
    x = c.width // 2 - sum(widths) // 2
    for (key, label), w in zip(parts, widths):
        r = c.key_cap(key, (x, y), 14)
        c.text(label, (r.right + c.px(8), r.centery), 14, UI["text"], valign="middle")
        x += w


def choice_item(label: str, options: list, get, set_, fmt=str, hint: str = "", key: str = "") -> Item:  # type: ignore[no-untyped-def]
    """A setting that cycles through ``options`` with left/right."""
    from starbound_remastered.ui.widgets import cycle

    def adjust(step: int) -> None:
        set_(cycle(options, get(), step))

    return Item(label, value=lambda: fmt(get()), adjust=adjust, hint=hint, key=key or label)
