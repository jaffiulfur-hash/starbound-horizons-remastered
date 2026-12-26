"""Drawing the interface: smooth TrueType text, translucent panels, bars, icons.

Everything is drawn at the window's resolution into a transparent pygame surface that the window
composites over the 3D image (see ``gfx.window``). Sizes are given in *design pixels* for a 1080p
window and scaled with :meth:`Canvas.px`, so the interface keeps its proportions at any size.

Fonts (bundled, see ``assets/fonts``): Quicksand for headings and numbers, DejaVu Sans (and its
condensed cut) for body text. Rendered text is cached, so redrawing the same HUD each frame is cheap.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from pathlib import Path

import pygame
import pygame.gfxdraw

from starbound_remastered.ui.theme import UI, Color

FONT_DIR = Path(__file__).resolve().parent.parent / "assets" / "fonts"
FONTS = {
    "display": "Quicksand-Bold.ttf",
    "medium": "Quicksand-Medium.ttf",
    "body": "DejaVuSans.ttf",
    "bold": "DejaVuSans-Bold.ttf",
    "condensed": "DejaVuSansCondensed.ttf",
}
TEXT_CACHE = 1200
DESIGN_HEIGHT = 1080.0


class Canvas:
    def __init__(self, surface: pygame.Surface, ui_scale: float = 1.0) -> None:
        self.surface = surface
        self.ui_scale = ui_scale
        self._fonts: dict[tuple[str, int], pygame.font.Font] = {}
        self._text: OrderedDict = OrderedDict()
        self._panels: OrderedDict = OrderedDict()
        if not pygame.font.get_init():
            pygame.font.init()

    # Geometry ------------------------------------------------------------------------------------------
    def bind(self, surface: pygame.Surface, ui_scale: float | None = None) -> None:
        self.surface = surface
        if ui_scale is not None and ui_scale != self.ui_scale:
            self.ui_scale = ui_scale
            self._fonts.clear()
            self._text.clear()

    @property
    def size(self) -> tuple[int, int]:
        return self.surface.get_size()

    @property
    def width(self) -> int:
        return self.surface.get_width()

    @property
    def height(self) -> int:
        return self.surface.get_height()

    @property
    def scale(self) -> float:
        return max(0.45, self.surface.get_height() / DESIGN_HEIGHT) * self.ui_scale

    def px(self, v: float) -> int:
        return max(1, round(v * self.scale)) if v > 0 else round(v * self.scale)

    def rect(self, x: float, y: float, w: float, h: float) -> pygame.Rect:
        return pygame.Rect(round(x), round(y), round(w), round(h))

    # Text ---------------------------------------------------------------------------------------------
    def font(self, size: float, weight: str = "body") -> pygame.font.Font:
        px = max(6, round(size * self.scale))
        key = (weight, px)
        f = self._fonts.get(key)
        if f is None:
            path = FONT_DIR / FONTS.get(weight, FONTS["body"])
            try:
                f = pygame.font.Font(str(path), px)
            except (OSError, FileNotFoundError):
                f = pygame.font.Font(None, px)
            self._fonts[key] = f
        return f

    def render_text(self, text: str, size: float, color: Color, weight: str = "body",
                    alpha: int = 255) -> pygame.Surface:
        key = (text, round(size * self.scale), weight, color, alpha)
        surf = self._text.get(key)
        if surf is not None:
            self._text.move_to_end(key)
            return surf
        surf = self.font(size, weight).render(text, True, color)
        if alpha < 255:
            surf.set_alpha(alpha)
        self._text[key] = surf
        if len(self._text) > TEXT_CACHE:
            self._text.popitem(last=False)
        return surf

    def text_size(self, text: str, size: float, weight: str = "body") -> tuple[int, int]:
        return self.font(size, weight).size(text)

    def text(self, text: str, pos: tuple[float, float], size: float = 20, color: Color = UI["text"],
             weight: str = "body", align: str = "left", valign: str = "top", shadow: bool = False,
             alpha: int = 255, max_width: int | None = None) -> pygame.Rect:
        if not text:
            return pygame.Rect(int(pos[0]), int(pos[1]), 0, 0)
        if max_width is not None and self.text_size(text, size, weight)[0] > max_width:
            while len(text) > 1 and self.text_size(text + "…", size, weight)[0] > max_width:
                text = text[:-1]
            text = text.rstrip() + "…"
        surf = self.render_text(text, size, color, weight, alpha)
        x, y = pos
        w, h = surf.get_size()
        if align == "center":
            x -= w / 2
        elif align == "right":
            x -= w
        if valign == "middle":
            y -= h / 2
        elif valign == "bottom":
            y -= h
        if shadow:
            sh = self.render_text(text, size, (0, 0, 0), weight, min(alpha, 170))
            off = max(1, self.px(2))
            self.surface.blit(sh, (round(x) + off, round(y) + off))
        return self.surface.blit(surf, (round(x), round(y)))

    def wrap(self, text: str, width: int, size: float, weight: str = "body") -> list[str]:
        lines: list[str] = []
        for para in text.split("\n"):
            line = ""
            for word in para.split():
                trial = f"{line} {word}" if line else word
                if line and self.text_size(trial, size, weight)[0] > width:
                    lines.append(line)
                    line = word
                else:
                    line = trial
            lines.append(line)
        return lines

    def paragraph(self, text: str, rect: pygame.Rect, size: float = 18, color: Color = UI["text"],
                  weight: str = "body", line_gap: float = 1.35) -> int:
        """Wrapped text in a rectangle; returns the height used."""
        y = rect.y
        step = round(self.font(size, weight).get_height() * line_gap * 0.85)
        for line in self.wrap(text, rect.width, size, weight):
            if y + step > rect.bottom + step * 0.5:
                break
            self.text(line, (rect.x, y), size, color, weight)
            y += step
        return y - rect.y

    # Shapes ---------------------------------------------------------------------------------------------
    def panel(self, rect: pygame.Rect, alpha: int = 200, accent: Color | None = None, radius: float = 10,
              glow: bool = False) -> None:
        """A frosted dark glass panel with a thin border and an accent line on top."""
        accent = accent or UI["border"]
        key = (rect.size, alpha, accent, round(radius * self.scale), glow)
        surf = self._panels.get(key)
        if surf is None:
            surf = _make_panel(rect.size, alpha, accent, max(2, self.px(radius)), glow, self.scale)
            self._panels[key] = surf
            if len(self._panels) > 96:
                self._panels.popitem(last=False)
        self.surface.blit(surf, rect.topleft)

    def fill_rect(self, rect: pygame.Rect, color: Color, alpha: int = 255, radius: float = 0) -> None:
        if alpha >= 255 and not radius:
            self.surface.fill(color, rect)
            return
        tmp = pygame.Surface(rect.size, pygame.SRCALPHA)
        pygame.draw.rect(tmp, (*color, alpha), tmp.get_rect(), border_radius=max(0, self.px(radius)) if radius else 0)
        self.surface.blit(tmp, rect.topleft)

    def line(self, a: tuple[float, float], b: tuple[float, float], color: Color, width: float = 1.0,
             alpha: int = 255) -> None:
        w = max(1, self.px(width))
        if alpha >= 255 and w == 1:
            pygame.draw.aaline(self.surface, color, a, b)
        elif alpha >= 255:
            pygame.draw.line(self.surface, color, a, b, w)
        else:
            x0, y0 = min(a[0], b[0]) - w, min(a[1], b[1]) - w
            tmp = pygame.Surface((abs(b[0] - a[0]) + 2 * w + 2, abs(b[1] - a[1]) + 2 * w + 2), pygame.SRCALPHA)
            pygame.draw.line(tmp, (*color, alpha), (a[0] - x0, a[1] - y0), (b[0] - x0, b[1] - y0), w)
            self.surface.blit(tmp, (x0, y0))

    def bar(self, rect: pygame.Rect, fraction: float, color: Color, back: Color = (255, 255, 255),
            back_alpha: int = 28, segments: int = 0) -> None:
        fraction = max(0.0, min(1.0, fraction))
        r = rect.height // 2
        self.fill_rect(rect, back, back_alpha, radius=r / max(self.scale, 1e-3))
        if fraction > 0:
            fill = pygame.Rect(rect.x, rect.y, max(rect.height, round(rect.width * fraction)), rect.height)
            pygame.draw.rect(self.surface, color, fill, border_radius=r)
            hi = pygame.Rect(fill.x + r // 2, fill.y + max(1, rect.height // 5), max(0, fill.width - r), max(1, rect.height // 5))
            self.fill_rect(hi, (255, 255, 255), 60)
        if segments:
            for i in range(1, segments):
                x = rect.x + rect.width * i // segments
                pygame.draw.line(self.surface, (0, 0, 0), (x, rect.y), (x, rect.bottom - 1), max(1, self.px(2)))

    def circle(self, centre: tuple[float, float], radius: float, color: Color, width: int = 0,
               alpha: int = 255) -> None:
        x, y, r = round(centre[0]), round(centre[1]), max(1, round(radius))
        if alpha < 255:
            tmp = pygame.Surface((r * 2 + 4, r * 2 + 4), pygame.SRCALPHA)
            self._circle_on(tmp, r + 2, r + 2, r, (*color, alpha), width)
            self.surface.blit(tmp, (x - r - 2, y - r - 2))
        else:
            self._circle_on(self.surface, x, y, r, color, width)

    @staticmethod
    def _circle_on(surf: pygame.Surface, x: int, y: int, r: int, color, width: int) -> None:  # type: ignore[no-untyped-def]
        if width == 0:
            pygame.gfxdraw.filled_circle(surf, x, y, r, color)
            pygame.gfxdraw.aacircle(surf, x, y, r, color)
        else:
            for i in range(width):
                pygame.gfxdraw.aacircle(surf, x, y, max(1, r - i), color)

    def arc(self, centre: tuple[float, float], radius: float, start: float, end: float, color: Color,
            width: float = 2) -> None:
        r = max(2, round(radius))
        rect = pygame.Rect(round(centre[0] - r), round(centre[1] - r), r * 2, r * 2)
        pygame.draw.arc(self.surface, color, rect, start, end, max(1, self.px(width)))

    def polygon(self, points: list[tuple[float, float]], color: Color, alpha: int = 255) -> None:
        pts = [(round(x), round(y)) for x, y in points]
        if alpha < 255:
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            x0, y0 = min(xs) - 1, min(ys) - 1
            tmp = pygame.Surface((max(xs) - x0 + 2, max(ys) - y0 + 2), pygame.SRCALPHA)
            local = [(x - x0, y - y0) for x, y in pts]
            pygame.gfxdraw.filled_polygon(tmp, local, (*color, alpha))
            pygame.gfxdraw.aapolygon(tmp, local, (*color, alpha))
            self.surface.blit(tmp, (x0, y0))
        else:
            pygame.gfxdraw.filled_polygon(self.surface, pts, color)
            pygame.gfxdraw.aapolygon(self.surface, pts, color)

    def chevron(self, centre: tuple[float, float], direction: tuple[float, float], size: float, color: Color,
                alpha: int = 255) -> None:
        dx, dy = direction
        sx, sy = -dy, dx
        cx, cy = centre
        s = size
        pts = [(cx + dx * s, cy + dy * s), (cx - dx * s * 0.6 + sx * s * 0.75, cy - dy * s * 0.6 + sy * s * 0.75),
               (cx - dx * s * 0.25, cy - dy * s * 0.25),
               (cx - dx * s * 0.6 - sx * s * 0.75, cy - dy * s * 0.6 - sy * s * 0.75)]
        self.polygon(pts, color, alpha)

    def brackets(self, rect: pygame.Rect, color: Color, length: float = 10, width: float = 2) -> None:
        """Corner brackets around a target."""
        L, w = self.px(length), max(1, self.px(width))
        for (x, y), (dx, dy) in (((rect.left, rect.top), (1, 1)), ((rect.right, rect.top), (-1, 1)),
                                 ((rect.left, rect.bottom), (1, -1)), ((rect.right, rect.bottom), (-1, -1))):
            pygame.draw.line(self.surface, color, (x, y), (x + dx * L, y), w)
            pygame.draw.line(self.surface, color, (x, y), (x, y + dy * L), w)

    def diamond(self, centre: tuple[float, float], size: float, color: Color, width: int = 0) -> None:
        cx, cy = centre
        pts = [(cx, cy - size), (cx + size, cy), (cx, cy + size), (cx - size, cy)]
        if width:
            pygame.draw.lines(self.surface, color, True, pts, width)
        else:
            self.polygon(pts, color)

    def dim(self, alpha: int = 120, color: Color = (0, 0, 0)) -> None:
        alpha = max(0, min(255, int(alpha)))
        if alpha == 0:
            return
        tmp = pygame.Surface(self.size, pygame.SRCALPHA)
        tmp.fill((*color, alpha))
        self.surface.blit(tmp, (0, 0))

    def gradient_h(self, rect: pygame.Rect, color: Color, alpha_left: int, alpha_right: int) -> None:
        self.surface.blit(_gradient(rect.size, tuple(color[:3]), alpha_left, alpha_right, True), rect.topleft)

    def gradient_v(self, rect: pygame.Rect, color: Color, alpha_top: int, alpha_bottom: int) -> None:
        self.surface.blit(_gradient(rect.size, tuple(color[:3]), alpha_top, alpha_bottom, False), rect.topleft)

    def key_cap(self, label: str, pos: tuple[float, float], size: float = 15, color: Color = UI["text_bright"],
                align: str = "left") -> pygame.Rect:
        """A keyboard key drawn as a small rounded cap (control hints)."""
        tw, th = self.text_size(label, size, "bold")
        pad = self.px(7)
        w, h = tw + pad * 2, th + self.px(4)
        x, y = pos
        if align == "right":
            x -= w
        elif align == "center":
            x -= w / 2
        r = pygame.Rect(round(x), round(y), w, h)
        self.fill_rect(r, (255, 255, 255), 34, radius=5)
        pygame.draw.rect(self.surface, (*color, ), r, 1, border_radius=self.px(5))
        self.text(label, (r.centerx, r.centery), size, color, "bold", align="center", valign="middle")
        return r


def _make_panel(size: tuple[int, int], alpha: int, accent: Color, radius: int, glow: bool,
                scale: float) -> pygame.Surface:
    w, h = size
    surf = pygame.Surface((w, h), pygame.SRCALPHA)
    if w <= 0 or h <= 0:
        return surf
    base = UI["panel"]
    body = pygame.Surface((w, h), pygame.SRCALPHA)
    pygame.draw.rect(body, (*base, alpha), body.get_rect(), border_radius=radius)
    # Subtle vertical sheen.
    sheen = _ramp((w, h), (90, 140, 200, 26), (0, 0, 0, 0), False)
    mask = pygame.Surface((w, h), pygame.SRCALPHA)
    pygame.draw.rect(mask, (255, 255, 255, 255), mask.get_rect(), border_radius=radius)
    sheen.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
    body.blit(sheen, (0, 0))
    surf.blit(body, (0, 0))
    border = max(1, round(scale))
    pygame.draw.rect(surf, (*UI["border_dark"], 220), surf.get_rect(), border, border_radius=radius)
    line_w = max(2, round(2 * scale))
    inset = radius + max(2, round(6 * scale))
    if w > inset * 2:
        pygame.draw.line(surf, (*accent, 255), (inset, 0), (w - inset, 0), line_w)
        if glow:
            for i in range(1, 6):
                pygame.draw.line(surf, (*accent, max(0, 60 - i * 12)), (inset, i * border),
                                 (w - inset, i * border), border)
    return surf


def _ramp(size: tuple[int, int], first: tuple, last: tuple, horizontal: bool) -> pygame.Surface:
    """A smooth ramp between two RGBA colours. Not ``smoothscale`` from a two-pixel surface: pygame reads past
    the end of sources that small, which crashed the game on Windows."""
    w, h = max(1, size[0]), max(1, size[1])
    surf = pygame.Surface((w, h), pygame.SRCALPHA)
    n = w if horizontal else h
    for i in range(n):
        t = i / max(1, n - 1)
        surf.fill([round(a + (b - a) * t) for a, b in zip(first, last)], (i, 0, 1, h) if horizontal else (0, i, w, 1))
    return surf


_GRADIENTS: dict[tuple, pygame.Surface] = {}


def _gradient(size: tuple[int, int], color: tuple, a0: int, a1: int, horizontal: bool) -> pygame.Surface:
    """A smooth alpha ramp, cached: rebuilding it each frame would cost milliseconds."""
    key = (size, color, a0, a1, horizontal)
    surf = _GRADIENTS.get(key)
    if surf is None:
        surf = _ramp(size, (*color, a0), (*color, a1), horizontal)
        if len(_GRADIENTS) > 64:
            _GRADIENTS.clear()
        _GRADIENTS[key] = surf
    return surf


def ease_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1 - (1 - t) ** 3


def pulse(time: float, speed: float = 2.0) -> float:
    return 0.5 + 0.5 * math.sin(time * speed * math.pi)
