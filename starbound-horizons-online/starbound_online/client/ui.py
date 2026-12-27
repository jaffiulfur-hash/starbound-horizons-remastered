"""A small immediate-mode toolkit: each frame a screen says what is there, and learns at once what was pressed.

Coordinates are in a virtual space at least 1280 by 720, scaled to the window. Everything that can be pressed can also be
reached with Tab and pressed with Enter.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from importlib import resources

import pygame

BASE_W, BASE_H = 1280, 720
Color = tuple[int, int, int]


@dataclass
class Theme:
    space: Color = (9, 12, 26)
    panel: Color = (18, 24, 46)
    raised: Color = (31, 40, 72)
    line: Color = (58, 72, 118)
    text: Color = (232, 236, 250)
    dim: Color = (154, 166, 202)
    signal: Color = (255, 190, 92)  # what matters now: objectives, the main button
    friend: Color = (92, 212, 198)
    foe: Color = (255, 112, 104)
    storm: Color = (184, 132, 255)
    good: Color = (140, 220, 130)


THEMES = {
    "deep": Theme(),
    "contrast": Theme(space=(0, 0, 0), panel=(12, 12, 20), raised=(40, 44, 66), line=(150, 160, 200), text=(255, 255, 255), dim=(208, 214, 236),
                      signal=(255, 214, 64), friend=(84, 190, 255), foe=(255, 132, 44), storm=(226, 172, 255), good=(150, 240, 150)),
}


def mix(a: Color, b: Color, t: float) -> Color:
    return (round(a[0] + (b[0] - a[0]) * t), round(a[1] + (b[1] - a[1]) * t), round(a[2] + (b[2] - a[2]) * t))


@dataclass
class Field:
    text: str = ""
    cursor: int = 0


@dataclass
class UI:
    surface: pygame.Surface
    t: Theme = field(default_factory=Theme)

    def __post_init__(self) -> None:
        self.fonts: dict[tuple[int, bool], pygame.font.Font] = {}
        self.cache: dict[tuple, pygame.Surface] = {}
        self.fields: dict[str, Field] = {}
        self.focus = ""
        self.order: list[str] = []
        self.hits: dict[str, pygame.Rect] = {}  # what can be pressed now, by name: for the keyboard and for tests
        self.mouse = (0.0, 0.0)
        self.clicked = self.enter = self.escape = False
        self.wheel = 0
        self.typed: list[tuple[str, str]] = []
        self.on_press = lambda: None
        self.layer = 0  # 1 while a dialog is up: what is under it can't be pressed
        self.modal = False
        self.resize(self.surface)

    # --- frames ---
    def resize(self, surface: pygame.Surface) -> None:
        self.surface = surface
        w, h = surface.get_size()
        s = max(0.4, min(w / BASE_W, h / BASE_H))
        if s != getattr(self, "s", None):
            self.fonts.clear()
            self.cache.clear()
        self.s, self.w, self.h = s, w / s, h / s

    def begin(self, events: list[pygame.event.Event]) -> None:
        self.clicked = self.enter = self.escape = False
        self.wheel, self.typed = 0, []
        x, y = pygame.mouse.get_pos()
        self.mouse = (x / self.s, y / self.s)
        for e in events:
            if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                self.clicked = True
                self.mouse = (e.pos[0] / self.s, e.pos[1] / self.s)
                self.focus = ""
            elif e.type == pygame.MOUSEWHEEL:
                self.wheel += e.y
            elif e.type == pygame.TEXTINPUT:
                self.typed.append(("text", e.text))
            elif e.type == pygame.KEYDOWN:
                if e.key == pygame.K_TAB and self.order:
                    step = -1 if e.mod & pygame.KMOD_SHIFT else 1
                    at = self.order.index(self.focus) if self.focus in self.order else (-1 if step > 0 else 0)
                    self.focus = self.order[(at + step) % len(self.order)]
                elif e.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                    self.enter = True
                elif e.key == pygame.K_ESCAPE:
                    self.escape = True
                elif e.key in (pygame.K_BACKSPACE, pygame.K_DELETE, pygame.K_LEFT, pygame.K_RIGHT, pygame.K_HOME, pygame.K_END):
                    self.typed.append(("key", pygame.key.name(e.key)))
                elif e.key == pygame.K_v and e.mod & (pygame.KMOD_CTRL | pygame.KMOD_META):
                    self.typed.append(("text", paste()))
        self.order, self.hits = [], {}
        self.layer = 0
        self.under = self.modal  # whether last frame ended with a dialog up
        self.modal = False

    # --- drawing ---
    def font(self, size: float, bold: bool = False) -> pygame.font.Font:
        px = max(8, round(size * self.s))
        if (px, bold) not in self.fonts:
            name = "ChakraPetch-Bold.ttf" if bold else "ChakraPetch-Medium.ttf"
            with resources.as_file(resources.files("starbound_online") / "assets" / "fonts" / name) as path:
                self.fonts[px, bold] = pygame.font.Font(str(path), px)
        return self.fonts[px, bold]

    def measure(self, text: str, size: float = 16, bold: bool = False) -> float:
        return self.font(size, bold).size(text)[0] / self.s

    def text(self, x: float, y: float, text: str, size: float = 16, color: Color | None = None, bold: bool = False, align: str = "left",
             width: float = 0) -> float:
        """Draw one line, cut short to ``width``. Returns the x it ended at."""
        if width and self.measure(text, size, bold) > width:
            while text and self.measure(text + "…", size, bold) > width:
                text = text[:-1]
            text += "…"
        color = color or self.t.text
        key = (text, size, bold, color)
        image = self.cache.get(key)
        if image is None:
            if len(self.cache) > 900:
                self.cache.clear()
            image = self.cache[key] = self.font(size, bold).render(text, True, color)
        w = image.get_width() / self.s
        x -= w * {"left": 0, "center": 0.5, "right": 1}[align]
        self.surface.blit(image, (x * self.s, y * self.s))
        return x + w

    def wrap(self, x: float, y: float, text: str, width: float, size: float = 16, color: Color | None = None, gap: float = 1.35) -> float:
        """Draw text over as many lines as it needs. Returns the y below it."""
        for part in text.split("\n"):
            line = ""
            for word in part.split(" "):
                longer = f"{line} {word}".strip()
                if line and self.measure(longer, size) > width:
                    self.text(x, y, line, size, color)
                    y, line = y + size * gap, word
                else:
                    line = longer
            self.text(x, y, line, size, color)
            y += size * gap
        return y

    def px(self, r: tuple[float, float, float, float]) -> pygame.Rect:
        x, y, w, h = r
        return pygame.Rect(round(x * self.s), round(y * self.s), max(1, round(w * self.s)), max(1, round(h * self.s)))

    def panel(self, r: tuple[float, float, float, float], fill: Color | None = None, line: Color | None = None, cut: float = 14) -> None:
        """A plate with one corner cut off."""
        x, y, w, h = r
        points = [(x, y), (x + w - cut, y), (x + w, y + cut), (x + w, y + h), (x, y + h)]
        points = [(round(a * self.s), round(b * self.s)) for a, b in points]
        pygame.draw.polygon(self.surface, fill or self.t.panel, points)
        if line is not None:
            pygame.draw.aalines(self.surface, line, True, points)

    def rule(self, x: float, y: float, w: float) -> None:
        pygame.draw.line(self.surface, self.t.line, (x * self.s, y * self.s), ((x + w) * self.s, y * self.s))

    def bar(self, r: tuple[float, float, float, float], value: float, color: Color, back: Color | None = None) -> None:
        pygame.draw.rect(self.surface, back or self.t.raised, self.px(r))
        if value > 0:
            pygame.draw.rect(self.surface, color, self.px((r[0], r[1], r[2] * min(1.0, value), r[3])))

    def shade(self, alpha: int = 170) -> None:
        veil = pygame.Surface(self.surface.get_size(), pygame.SRCALPHA)
        veil.fill((*self.t.space, alpha))
        self.surface.blit(veil, (0, 0))

    def spinner(self, x: float, y: float, r: float = 12) -> None:
        at = time.monotonic() * 5
        pygame.draw.arc(self.surface, self.t.signal, self.px((x - r, y - r, 2 * r, 2 * r)), at, at + 4.2, max(2, round(2.5 * self.s)))

    # --- things to press ---
    def hot(self, name: str, r: tuple[float, float, float, float], enabled: bool = True) -> tuple[bool, bool, bool]:
        """Register an area. ``(under the mouse, focused, pressed)``"""
        live = enabled and (self.layer == 1 or not self.under)
        if live:
            self.order.append(name)
            self.hits[name] = self.px(r)
        x, y, w, h = r
        over = live and x <= self.mouse[0] < x + w and y <= self.mouse[1] < y + h
        focused = live and self.focus == name
        pressed = (over and self.clicked) or (focused and self.enter)
        if pressed:
            self.clicked = self.enter = False
            self.on_press()
        return over, focused, pressed

    def button(self, label: str, r: tuple[float, float, float, float], kind: str = "plain", enabled: bool = True, name: str = "", size: float = 16) -> bool:
        """kind: ``main`` (the one thing to do), ``plain``, ``quiet`` (no plate) or ``danger``."""
        over, focused, pressed = self.hot(name or label, r, enabled)
        t = self.t
        fill, ink = {"main": (t.signal, t.space), "plain": (t.raised, t.text), "quiet": (None, t.dim), "danger": (t.raised, t.foe)}[kind]
        if not enabled:
            fill, ink = (mix(t.panel, t.raised, 0.5) if fill else None), mix(t.dim, t.panel, 0.45)
        elif over or focused:
            fill, ink = (mix(fill, t.text, 0.16) if fill else t.raised), (ink if kind == "main" else t.text)
        if fill:
            self.panel(r, fill, None, 9)
        if focused:
            pygame.draw.rect(self.surface, t.text, self.px((r[0] - 3, r[1] - 3, r[2] + 6, r[3] + 6)), max(1, round(1.5 * self.s)))
        self.text(r[0] + r[2] / 2, r[1] + r[3] / 2 - size * 0.66, label, size, ink, kind == "main", "center", r[2] - 10)
        return pressed

    def row(self, name: str, r: tuple[float, float, float, float], selected: bool = False, enabled: bool = True) -> bool:
        """A pressable plate the caller fills in."""
        over, focused, pressed = self.hot(name, r, enabled)
        self.panel(r, mix(self.t.panel, self.t.raised, 1.0 if selected else 0.7 if over or focused else 0.35),
                   self.t.signal if selected else self.t.text if focused else None, 10)
        return pressed

    def toggle(self, label: str, x: float, y: float, value: bool, note: str = "", width: float = 420, enabled: bool = True) -> bool:
        """Returns the new value."""
        _, focused, pressed = self.hot(label, (x, y, width, 30), enabled)
        box = self.px((x, y + 5, 20, 20))
        pygame.draw.rect(self.surface, self.t.signal if value else self.t.raised, box)
        pygame.draw.rect(self.surface, self.t.text if focused else self.t.line, box, max(1, round(self.s * 1.5)))
        if value:
            points = [(x + 4, y + 15), (x + 9, y + 20), (x + 17, y + 9)]
            pygame.draw.lines(self.surface, self.t.space, False, [(a * self.s, b * self.s) for a, b in points], max(2, round(3 * self.s)))
        self.text(x + 32, y + 4, label, 16, self.t.text if enabled else self.t.dim)
        if note:
            self.wrap(x + 32, y + 27, note, width - 32, 13, self.t.dim)
        return not value if pressed else value

    def choice(self, name: str, options: list[tuple[str, str]], value: str, x: float, y: float, width: float, height: float = 34, size: float = 15) -> str:
        """Pick one of a few, side by side. Returns the new value."""
        w = width / len(options)
        for i, (key, label) in enumerate(options):
            r = (x + i * w, y, w - 3, height)
            over, focused, pressed = self.hot(f"{name}:{key}", r)
            on = key == value
            self.panel(r, self.t.signal if on else mix(self.t.raised, self.t.text, 0.12) if over or focused else self.t.raised, self.t.text if focused else None, 7)
            self.text(r[0] + r[2] / 2, y + height / 2 - size * 0.66, label, size, self.t.space if on else self.t.text, on, "center", w - 8)
            if pressed:
                value = key
        return value

    def slider(self, name: str, x: float, y: float, width: float, value: float, lo: float, hi: float, step: float) -> float:
        for sign, at in ((-1, x), (1, x + width - 32)):
            if self.button("−" if sign < 0 else "+", (at, y, 32, 30), name=f"{name}{'-' if sign < 0 else '+'}"):
                value = round(max(lo, min(hi, value + sign * step)), 3)
        self.bar((x + 42, y + 11, width - 84, 8), (value - lo) / (hi - lo), self.t.signal)
        return value

    def input(self, name: str, label: str, r: tuple[float, float, float, float], secret: bool = False, limit: int = 128, hint: str = "") -> str:
        """A line of text. Returns what is in it."""
        f = self.fields.setdefault(name, Field())
        over, focused, pressed = self.hot(name, r)
        if pressed:
            self.focus, focused = name, True
            self.enter = not over  # Enter in a field presses the screen's main button
        self.text(r[0], r[1] - 21, label, 14, self.t.dim)
        pygame.draw.rect(self.surface, mix(self.t.space, self.t.raised, 0.6), self.px(r))
        pygame.draw.rect(self.surface, self.t.signal if focused else self.t.line, self.px(r), max(1, round((2 if focused else 1) * self.s)))
        if focused:
            for kind, what in self.typed:
                self._type(f, kind, what, limit)
        shown = "•" * len(f.text) if secret else f.text
        self.text(r[0] + 10, r[1] + r[3] / 2 - 11, shown or (hint if not focused else ""), 17, self.t.text if shown else mix(self.t.dim, self.t.panel, 0.3),
                  width=r[2] - 20)
        if focused and time.monotonic() % 1 < 0.6:
            x = r[0] + 11 + min(r[2] - 22, self.measure(shown[:f.cursor], 17))
            pygame.draw.rect(self.surface, self.t.text, self.px((x, r[1] + 8, 1.5, r[3] - 16)))
        return f.text

    @staticmethod
    def _type(f: Field, kind: str, what: str, limit: int) -> None:
        f.cursor = min(f.cursor, len(f.text))
        if kind == "text":
            what = "".join(c for c in what if c.isprintable())[:max(0, limit - len(f.text))]
            f.text, f.cursor = f.text[:f.cursor] + what + f.text[f.cursor:], f.cursor + len(what)
        elif what == "backspace" and f.cursor:
            f.text, f.cursor = f.text[:f.cursor - 1] + f.text[f.cursor:], f.cursor - 1
        elif what == "delete":
            f.text = f.text[:f.cursor] + f.text[f.cursor + 1:]
        elif what in ("left", "right"):
            f.cursor = max(0, min(len(f.text), f.cursor + (1 if what == "right" else -1)))
        elif what in ("home", "end"):
            f.cursor = 0 if what == "home" else len(f.text)

    def set_field(self, name: str, text: str = "") -> None:
        self.fields[name] = Field(text, len(text))

    def dialog(self, w: float, h: float) -> tuple[float, float]:
        """Open a dialog over the screen: only what is drawn after this can be pressed. Returns its top left corner."""
        self.shade()
        self.layer, self.modal = 1, True
        self.order, self.hits = [], {}
        x, y = (self.w - w) / 2, (self.h - h) / 2
        self.panel((x, y, w, h), self.t.panel, self.t.line, 20)
        return x, y


def paste() -> str:
    try:
        return pygame.scrap.get_text()
    except (pygame.error, AttributeError):
        return ""


def polar(x: float, y: float, r: float, a: float) -> tuple[float, float]:
    return x + math.cos(a) * r, y + math.sin(a) * r
