"""Everything drawn, drawn by code: hulls, symbols, stars, rock and the station."""

from __future__ import annotations

import math
import random

import pygame

from .ui import Color, Theme, mix

# Outlines pointing right, in units of the hull's radius. Each has a shape of its own, so it is known without its colour.
HULLS: dict[str, list[tuple[float, float]]] = {
    "kestrel": [(1.5, 0), (0.45, 0.32), (-0.35, 1.35), (-0.85, 1.25), (-0.45, 0.35), (-1.0, 0.25), (-0.8, 0), (-1.0, -0.25), (-0.45, -0.35), (-0.85, -1.25),
                (-0.35, -1.35), (0.45, -0.32)],
    "heron": [(1.15, 0.3), (0.55, 0.3), (0.75, 1.05), (-0.95, 1.3), (-1.2, 0.8), (-0.45, 0.6), (-0.5, 0.35), (-1.0, 0.35), (-1.0, -0.35), (-0.5, -0.35), (-0.45, -0.6),
              (-1.2, -0.8), (-0.95, -1.3), (0.75, -1.05), (0.55, -0.3), (1.15, -0.3)],
    "swift": [(1.95, 0), (0.2, 0.28), (-0.6, 0.95), (-1.1, 0.95), (-0.7, 0.2), (-1.25, 0), (-0.7, -0.2), (-1.1, -0.95), (-0.6, -0.95), (0.2, -0.28)],
    "raider": [(1.2, 0.75), (0.25, 0.4), (-0.5, 1.2), (-0.95, 0.5), (-0.6, 0), (-0.95, -0.5), (-0.5, -1.2), (0.25, -0.4), (1.2, -0.75), (0.55, 0)],
    "hunter": [(1.5, 0.5), (0.9, 0.95), (-0.3, 1.15), (-1.25, 0.6), (-0.7, 0.25), (-0.7, -0.25), (-1.25, -0.6), (-0.3, -1.15), (0.9, -0.95), (1.5, -0.5),
               (0.6, -0.42), (0.35, 0), (0.6, 0.42)],
}
PAINT: dict[str, Color] = {"dusk": (112, 142, 214), "aurora": (88, 204, 150), "ember": (240, 134, 74), "ivory": (232, 226, 206)}


def turn(points: list[tuple[float, float]], x: float, y: float, r: float, a: float) -> list[tuple[float, float]]:
    c, s = math.cos(a) * r, math.sin(a) * r
    return [(x + px * c - py * s, y + px * s + py * c) for px, py in points]


def ship(surface: pygame.Surface, kind: str, x: float, y: float, r: float, angle: float, paint: Color, edge: Color, dead: bool = False) -> None:
    points = turn(HULLS[kind], x, y, r, angle)
    pygame.draw.polygon(surface, mix(paint, (20, 24, 40), 0.7 if dead else 0.15), points)
    if not dead:  # a darker spine and a lit canopy
        pygame.draw.polygon(surface, mix(paint, (12, 16, 34), 0.55), turn([(0.7, 0), (-0.5, 0.3), (-0.75, 0), (-0.5, -0.3)], x, y, r, angle))
        pygame.draw.polygon(surface, mix(paint, (255, 255, 255), 0.6), turn([(0.75, 0), (0.3, 0.13), (0.1, 0), (0.3, -0.13)], x, y, r, angle))
    pygame.draw.aalines(surface, edge, True, points)


def flame(surface: pygame.Surface, x: float, y: float, r: float, angle: float, power: float, color: Color) -> None:
    if power > 0.05:
        long = 1.0 + power * (1.1 + 0.3 * random.random())
        pygame.draw.polygon(surface, color, turn([(-0.8, 0.22), (-0.8 - long, 0), (-0.8, -0.22)], x, y, r, angle))
        pygame.draw.polygon(surface, (255, 246, 224), turn([(-0.8, 0.1), (-0.8 - long * 0.5, 0), (-0.8, -0.1)], x, y, r, angle))


def symbol(surface: pygame.Surface, name: str, x: float, y: float, r: float, color: Color, width: int = 2) -> None:
    """Marks that go with every colour: a mate is a chevron, a hostile a diamond, a pod a capsule, and so on."""
    p = pygame.draw
    if name == "mate":
        p.lines(surface, color, False, [(x - r, y + r * 0.5), (x, y - r * 0.6), (x + r, y + r * 0.5)], width + 1)
    elif name == "foe":
        p.polygon(surface, color, [(x, y - r), (x + r, y), (x, y + r), (x - r, y)], width)
    elif name == "pod":
        p.rect(surface, color, (x - r * 0.6, y - r, r * 1.2, r * 2), width, border_radius=int(r * 0.6))
        p.line(surface, color, (x - r * 0.6, y), (x + r * 0.6, y), width)
    elif name == "wreck":
        p.polygon(surface, color, [(x - r, y + r * 0.7), (x - r * 0.4, y - r), (x + r * 0.2, y - r * 0.1), (x + r, y - r * 0.6), (x + r * 0.7, y + r * 0.8)], width)
    elif name == "gate":
        p.circle(surface, color, (x, y), r, width)
        p.lines(surface, color, False, [(x + r * 0.45, y - r * 0.5), (x - r * 0.35, y), (x + r * 0.45, y + r * 0.5)], width)
    elif name == "core":
        p.polygon(surface, color, [(x + r * math.cos(a), y + r * math.sin(a)) for a in (math.tau * i / 6 for i in range(6))], width)
        p.circle(surface, color, (x, y), max(2, r * 0.35))
    elif name == "uplink":
        p.arc(surface, color, (x - r, y - r, 2 * r, 2 * r), 0.3, 2.84, width)
        p.arc(surface, color, (x - r * 0.55, y - r * 0.55, 1.1 * r, 1.1 * r), 0.3, 2.84, width)
        p.line(surface, color, (x, y), (x, y + r), width)
    elif name == "down":
        p.line(surface, color, (x, y - r), (x, y + r * 0.25), width + 1)
        p.circle(surface, color, (x, y + r * 0.8), max(1, width))
    elif name == "storm":
        p.polygon(surface, color, [(x + r * 0.25, y - r), (x - r * 0.65, y + r * 0.15), (x - r * 0.05, y + r * 0.15), (x - r * 0.25, y + r), (x + r * 0.65, y - r * 0.2),
                                   (x + r * 0.05, y - r * 0.2)])
    elif name == "rank":
        p.polygon(surface, color, [(x - r, y - r * 0.7), (x + r, y - r * 0.7), (x + r * 0.75, y + r * 0.25), (x, y + r), (x - r * 0.75, y + r * 0.25)], width)
        p.line(surface, color, (x - r * 0.5, y - r * 0.15), (x + r * 0.5, y - r * 0.15), width)


def rock(radius: float, seed: int) -> pygame.Surface:
    """A lit lump of stone, drawn once and kept."""
    rng = random.Random(seed)
    size = int(radius * 2.3)
    image = pygame.Surface((size, size), pygame.SRCALPHA)
    c = size / 2
    n = 11
    points = [(c + math.cos(math.tau * i / n) * radius * k, c + math.sin(math.tau * i / n) * radius * k) for i, k in enumerate(rng.uniform(0.86, 1.08) for _ in range(n))]
    pygame.draw.polygon(image, (52, 54, 74), points)
    lit = [(c + (x - c) * 0.82 - radius * 0.1, c + (y - c) * 0.82 - radius * 0.12) for x, y in points]
    pygame.draw.polygon(image, (74, 77, 100), lit)
    for _ in range(3):
        a, d, r = rng.uniform(0, math.tau), rng.uniform(0, 0.5) * radius, rng.uniform(0.1, 0.22) * radius
        pygame.draw.circle(image, (60, 62, 83), (c + math.cos(a) * d - radius * 0.1, c + math.sin(a) * d - radius * 0.1), r)
    pygame.draw.aalines(image, (118, 122, 152), True, points)
    return image


class Sky:
    """Stars in three depths over two faint clouds. Drawn from tiles, so a frame costs a few blits."""

    TILE = 640

    def __init__(self, theme: Theme, effects: str) -> None:
        rng = random.Random(11)
        self.layers = []
        for depth, count, bright in ((0.08, 90, 70), (0.18, 60, 120), (0.34, 26, 200)):
            tile = pygame.Surface((self.TILE, self.TILE), pygame.SRCALPHA)
            for _ in range(count if effects != "low" else count // 2):
                shade = mix((bright, bright, bright), rng.choice(((190, 200, 255), (255, 224, 190), (200, 255, 246))), 0.3)
                tile.fill(shade, (rng.randrange(self.TILE), rng.randrange(self.TILE), 1 + (depth > 0.3), 1 + (depth > 0.3)))
            self.layers.append((depth, tile))
        self.cloud = self._cloud(rng, theme) if effects != "low" else None
        self.space = theme.space

    @staticmethod
    def _cloud(rng: random.Random, theme: Theme) -> pygame.Surface:
        small = pygame.Surface((96, 64))
        small.fill(theme.space)
        for color, cx, cy in ((mix(theme.space, (70, 56, 130), 0.3), 26, 22), (mix(theme.space, (24, 92, 110), 0.26), 70, 44)):
            for _ in range(60):
                blob = pygame.Surface((26, 26))
                pygame.draw.circle(blob, tuple(max(0, (a - b) // 9) for a, b in zip(color, theme.space, strict=True)), (13, 13), rng.randint(5, 13))
                small.blit(blob, (cx + rng.gauss(0, 13) - 13, cy + rng.gauss(0, 9) - 13), special_flags=pygame.BLEND_RGB_ADD)
        return small

    def draw(self, surface: pygame.Surface, x: float, y: float, scale: float = 1.0) -> None:
        w, h = surface.get_size()
        if self.cloud is not None:
            if getattr(self, "_big", None) is None or self._big.get_size() != (w + 160, h + 120):
                self._big = pygame.transform.smoothscale(self.cloud, (w + 160, h + 120))
            surface.blit(self._big, (-80 - max(-80, min(80, x * 0.02)), -60 - max(-60, min(60, y * 0.02))))
        else:
            surface.fill(self.space)
        for depth, tile in self.layers:
            ox, oy = int(-x * depth * scale) % self.TILE - self.TILE, int(-y * depth * scale) % self.TILE - self.TILE
            for tx in range(ox, w, self.TILE):
                for ty in range(oy, h, self.TILE):
                    surface.blit(tile, (tx, ty))


def station(surface: pygame.Surface, x: float, y: float, r: float, t: float, theme: Theme) -> None:
    """The shared station: a slow wheel with a lit dock."""
    steel, dark = mix(theme.line, theme.text, 0.2), mix(theme.space, theme.line, 0.55)
    w = max(1, int(r * 0.012))
    pygame.draw.circle(surface, dark, (x, y), r, int(r * 0.13))
    pygame.draw.circle(surface, steel, (x, y), r, w)
    pygame.draw.circle(surface, steel, (x, y), r * 0.87, w)
    for i in range(6):
        a = t * 0.05 + math.tau * i / 6
        px, py = math.cos(a), math.sin(a)
        pygame.draw.line(surface, dark, (x + px * r * 0.25, y + py * r * 0.25), (x + px * r * 0.88, y + py * r * 0.88), int(r * 0.05))
        qx, qy = x + math.cos(a + 0.5) * r * 0.935, y + math.sin(a + 0.5) * r * 0.935
        pygame.draw.circle(surface, theme.signal if i % 2 else theme.friend, (qx, qy), max(2, r * 0.016))
    for i in range(48):
        a = t * 0.05 + math.tau * i / 48
        pygame.draw.circle(surface, mix(dark, theme.signal, 0.7 if i % 5 else 0.2), (x + math.cos(a) * r * 0.935, y + math.sin(a) * r * 0.935), max(1, r * 0.006))
    pygame.draw.circle(surface, dark, (x, y), r * 0.27)
    pygame.draw.circle(surface, steel, (x, y), r * 0.27, w)
    pygame.draw.circle(surface, mix(dark, theme.friend, 0.4), (x, y), r * 0.13)


def icon(size: int) -> pygame.Surface:
    """The program's icon: a ship over a storm-lit ring."""
    out = pygame.Surface((size, size), pygame.SRCALPHA)
    c = size / 2
    pygame.draw.circle(out, (22, 26, 52), (c, c), size * 0.48)
    pygame.draw.circle(out, (255, 186, 82), (c, c), size * 0.47, max(1, size // 28))
    ship(out, "kestrel", c, c, size * 0.27, -math.pi / 4, PAINT["dusk"], (235, 240, 255))
    return out
