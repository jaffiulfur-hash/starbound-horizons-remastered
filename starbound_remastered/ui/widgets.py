"""Interactive interface pieces: menus with values, keyboard and mouse.

A :class:`Menu` is a list of :class:`Item` s. Keys arrive as the game's actions (``ui_up``,
``ui_down``, ``ui_left``, ``ui_right``, ``ui_confirm``, ``ui_back``); the mouse hovers, clicks and
scrolls. Items with ``adjust`` show a value with arrows and change with left/right or a click on
an arrow.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import pygame

from starbound_remastered.ui.canvas import Canvas
from starbound_remastered.ui.theme import UI, Color
from starbound_remastered.core import pointer


@dataclass
class Item:
    label: str
    action: Callable[[], None] | None = None
    value: Callable[[], str] | None = None
    adjust: Callable[[int], None] | None = None
    enabled: Callable[[], bool] | bool = True
    hint: str = ""
    color: Color | None = None
    key: str = ""  # a stable id for tests

    @property
    def is_enabled(self) -> bool:
        return self.enabled() if callable(self.enabled) else bool(self.enabled)


@dataclass
class Menu:
    items: list[Item]
    index: int = 0
    scroll: int = 0
    visible_rows: int = 12
    hover: int | None = None
    _rects: list[tuple[int, pygame.Rect, pygame.Rect | None, pygame.Rect | None]] = field(default_factory=list)
    on_change: Callable[[], None] | None = None

    def __post_init__(self) -> None:
        self._skip_disabled(1)

    @property
    def current(self) -> Item | None:
        return self.items[self.index] if 0 <= self.index < len(self.items) else None

    def select_key(self, key: str) -> None:
        for i, item in enumerate(self.items):
            if item.key == key or item.label == key:
                self.index = i
                self._keep_visible()
                return

    def row_rect(self, key: str) -> pygame.Rect | None:
        """Where the item was last drawn."""
        return next((row for i, row, _, _ in self._rects if self.items[i].key == key), None)

    def _skip_disabled(self, step: int) -> None:
        if not self.items:
            return
        for _ in range(len(self.items)):
            if self.items[self.index].is_enabled:
                return
            self.index = (self.index + step) % len(self.items)

    def move(self, step: int) -> None:
        if not self.items:
            return
        self.index = (self.index + step) % len(self.items)
        self._skip_disabled(step)
        self._keep_visible()
        if self.on_change:
            self.on_change()

    def _keep_visible(self) -> None:
        if self.index < self.scroll:
            self.scroll = self.index
        elif self.index >= self.scroll + self.visible_rows:
            self.scroll = self.index - self.visible_rows + 1

    def handle_action(self, action: str) -> bool:
        item = self.current
        if action == "ui_up":
            self.move(-1)
        elif action == "ui_down":
            self.move(1)
        elif action in ("ui_left", "ui_right") and item is not None and item.adjust and item.is_enabled:
            item.adjust(-1 if action == "ui_left" else 1)
        elif action == "ui_confirm" and item is not None and item.is_enabled:
            if item.action:
                item.action()
            elif item.adjust:
                item.adjust(1)
        else:
            return False
        return True

    def handle_mouse(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.MOUSEMOTION:
            for i, row, _, _ in self._rects:
                if row.collidepoint(event.pos) and self.items[i].is_enabled:
                    if self.index != i:
                        self.index = i
                        if self.on_change:
                            self.on_change()
                    self.hover = i
                    return True
            self.hover = None
            return False
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for i, row, left, right in self._rects:
                if not row.collidepoint(event.pos) or not self.items[i].is_enabled:
                    continue
                self.index = i
                item = self.items[i]
                if item.adjust and left is not None and left.collidepoint(event.pos):
                    item.adjust(-1)
                elif item.adjust and right is not None and right.collidepoint(event.pos):
                    item.adjust(1)
                elif item.action:
                    item.action()
                elif item.adjust:
                    item.adjust(1)
                return True
        if event.type == pygame.MOUSEWHEEL:
            if self._rects and any(r.collidepoint(pointer.pos()) for _, r, _, _ in self._rects):
                self.scroll = max(0, min(len(self.items) - self.visible_rows, self.scroll - event.y))
                return True
        return False

    def draw(self, c: Canvas, rect: pygame.Rect, row_height: float = 52, size: float = 24,
             value_width: float = 0.42, time: float = 0.0, weight: str = "medium") -> None:
        """Rows inside ``rect``; the selected one gets a highlight bar. Values sit at the right."""
        self._rects = []
        rh = c.px(row_height)
        self.visible_rows = max(1, rect.height // rh)
        self._keep_visible()
        end = min(len(self.items), self.scroll + self.visible_rows)
        for row, i in enumerate(range(self.scroll, end)):
            item = self.items[i]
            r = pygame.Rect(rect.x, rect.y + row * rh, rect.width, rh - c.px(6))
            selected = i == self.index
            enabled = item.is_enabled
            if selected:
                c.gradient_h(r, UI["highlight"], 70, 8)
                pygame.draw.rect(c.surface, UI["highlight"], (r.x, r.y, c.px(4), r.height))
            color = item.color or (UI["text_bright"] if selected else UI["text"])
            if not enabled:
                color = UI["text_dim"]
            c.text(item.label, (r.x + c.px(20), r.centery), size, color, weight, valign="middle",
                   max_width=int(r.width * (1 - value_width)) - c.px(24) if item.value else r.width - c.px(30))
            left = right = None
            if item.value is not None:
                v = item.value()
                vx = r.right - c.px(16)
                if item.adjust is not None:
                    arrow = c.px(10)
                    right = pygame.Rect(vx - arrow * 2, r.y, arrow * 3, r.height)
                    c.chevron((vx - arrow, r.centery), (1, 0), arrow * 0.7,
                              UI["highlight"] if selected else UI["text_dim"])
                    vx -= arrow * 3
                tw = c.text(v, (vx, r.centery), size * 0.9, UI["accent"] if selected else UI["text"], "medium",
                            align="right", valign="middle").width
                if item.adjust is not None:
                    arrow = c.px(10)
                    lx = vx - tw - arrow * 2
                    left = pygame.Rect(lx - arrow, r.y, arrow * 3, r.height)
                    c.chevron((lx + arrow * 0.5, r.centery), (-1, 0), arrow * 0.7,
                              UI["highlight"] if selected else UI["text_dim"])
            self._rects.append((i, r, left, right))
        if len(self.items) > self.visible_rows:
            track = pygame.Rect(rect.right + c.px(6), rect.y, c.px(4), rect.height)
            c.fill_rect(track, (255, 255, 255), 30, radius=2)
            frac = self.visible_rows / len(self.items)
            top = self.scroll / len(self.items)
            c.fill_rect(pygame.Rect(track.x, track.y + round(track.height * top), track.width,
                                    max(c.px(20), round(track.height * frac))), UI["highlight"], 200, radius=2)


def cycle(options: list, current, step: int):  # type: ignore[no-untyped-def]
    """The option ``step`` places from ``current`` (wrapping)."""
    try:
        i = options.index(current)
    except ValueError:
        i = 0
    return options[(i + step) % len(options)]


def clamp_step(value: float, step: float, lo: float, hi: float, direction: int) -> float:
    return round(max(lo, min(hi, value + step * direction)), 4)
