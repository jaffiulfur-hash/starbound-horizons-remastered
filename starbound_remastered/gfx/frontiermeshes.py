"""The Lunar Frontier's models: the old spacecraft, the rover, the instruments and the base (``sim.sol.frontier.PROPS``).

Metres, standing on the origin with +Y up; vehicles face +X. The historic craft are drawn from their published
dimensions: the lunar module's descent stage is 4.2 m across its octagon and 9.4 m across its footpads.
"""

from __future__ import annotations

import math
from typing import Callable

from starbound_remastered.gfx.meshes import (
    DARK_METAL,
    GLASS,
    GLOW,
    MATTE,
    METAL,
    PAINT,
    MeshData,
    _lattice,
    box,
    cylinder,
    loft,
    torus,
)
from starbound_remastered.ui.theme import linear

FOIL_MAT = (0.75, 0.42, 0.0)
GOLD, BLACK, SILVER = linear((206, 148, 62)), linear((38, 38, 42)), linear((190, 194, 200))
WHITE, GREY, DARK = linear((226, 228, 232)), linear((132, 136, 144)), linear((58, 62, 70))
ORANGE, PANEL_BLUE = linear((240, 130, 36)), linear((26, 40, 96))
WARM, RED, CYAN = linear((255, 214, 150)), linear((255, 70, 50)), linear((120, 220, 255))
SOIL = linear((124, 121, 116))


def _up(mesh: MeshData) -> MeshData:
    """A part built along +X, stood on end."""
    return mesh.moved(pitch=math.pi / 2)


def _post(radius: float, height: float, color, mat, segments: int = 10, r2: float | None = None) -> MeshData:  # type: ignore[no-untyped-def]
    return _up(cylinder(radius, height, segments, color, mat, r2))


def _strut(a: tuple[float, float, float], b: tuple[float, float, float], radius: float, color, mat) -> MeshData:  # type: ignore[no-untyped-def]
    d = [b[i] - a[i] for i in range(3)]
    n = math.sqrt(sum(v * v for v in d)) or 1.0
    return cylinder(radius, n, 6, color, mat).moved(*a, pitch=math.asin(d[1] / n), yaw=-math.atan2(d[2], d[0]))


def _dome(radius: float, color, mat, rings: int = 10, segments: int = 28, low: float = 0.0) -> MeshData:  # type: ignore[no-untyped-def]
    """A hemisphere on the ground (from ``low`` of its height)."""
    sections = []
    for i in range(rings + 1):
        a = low + (math.pi / 2 - low) * i / rings
        r = max(0.001, radius * math.cos(a))
        sections.append((radius * math.sin(a), 0.0, r, r, 0.0))
    return _up(loft(sections, segments, color, mat))


def _dish(radius: float, depth: float, color, mat) -> MeshData:  # type: ignore[no-untyped-def]
    """A dish looking along +X, its back closed."""
    front = [(depth * (k / 6) ** 2, 0.0, max(0.02, radius * k / 6), max(0.02, radius * k / 6), 0.0) for k in range(7)]
    mesh = loft(front, 28, color, mat, cap_front=False, cap_back=False)
    inner = loft([(x + 0.03, y, a * 0.985, b * 0.985, f) for x, y, a, b, f in reversed(front)], 28, color, mat,
                 cap_front=False, cap_back=False)
    return mesh.merge(inner)


# The old ships ------------------------------------------------------------------------------------------------
def lander() -> MeshData:
    """An Apollo lunar module's descent stage: the gold octagon, four legs, the engine bell and the ladder."""
    mesh = _post(2.1, 1.65, GOLD, FOIL_MAT, 8).moved(dy=1.45, yaw=math.pi / 8)
    mesh.merge(_post(2.14, 0.35, BLACK, MATTE, 8).moved(dy=1.95, yaw=math.pi / 8))
    mesh.merge(_post(1.7, 0.08, SILVER, FOIL_MAT, 8).moved(dy=3.1, yaw=math.pi / 8))
    mesh.merge(_post(0.72, 0.9, BLACK, DARK_METAL, 20, 0.35).moved(dy=0.6))
    for k in range(4):
        a = k * math.pi / 2
        out = (math.cos(a), math.sin(a))
        foot = (out[0] * 4.3, 0.12, out[1] * 4.3)
        mesh.merge(_strut((out[0] * 2.0, 2.9, out[1] * 2.0), foot, 0.1, GOLD, FOIL_MAT))
        for side in (-0.75, 0.75):
            mesh.merge(_strut((out[0] * 1.9 - out[1] * side, 1.6, out[1] * 1.9 + out[0] * side),
                              (out[0] * 3.5, 0.95, out[1] * 3.5), 0.05, BLACK, DARK_METAL))
        mesh.merge(_post(0.46, 0.14, GOLD, FOIL_MAT, 16, 0.3).moved(foot[0], 0.0, foot[2]))
    for k in range(9):  # the ladder, down the front leg
        t = k / 8
        mesh.merge(box(0.05, 0.05, 0.5, SILVER, METAL).moved(dx=2.35 + t * 1.45, dy=2.75 - t * 1.75))
    mesh.merge(_flag().moved(dx=7.5, dz=3.2))
    mesh.merge(box(0.6, 0.35, 0.5, SILVER, METAL).moved(dx=4.5, dy=0.25, dz=-3.5, yaw=0.4))
    return mesh


def _flag() -> MeshData:
    mesh = _post(0.018, 2.3, SILVER, METAL, 6)
    mesh.merge(cylinder(0.012, 1.25, 6, SILVER, METAL).moved(dy=2.25))
    stripes = (linear((206, 60, 62)), WHITE)
    for k in range(7):  # sun-bleached
        mesh.merge(box(1.2, 0.1, 0.012, stripes[k % 2], MATTE).moved(dx=0.62, dy=2.19 - k * 0.1))
    mesh.merge(box(0.5, 0.38, 0.02, linear((70, 80, 130)), MATTE).moved(dx=0.27, dy=2.05))
    return mesh


def lander_with_rover() -> MeshData:
    return lander().merge(old_rover().moved(dx=-9.0, dz=7.0, yaw=0.9))


def old_rover() -> MeshData:
    """The Lunar Roving Vehicle: 3.1 m long, wire wheels, the umbrella dish."""
    mesh = box(2.9, 0.09, 1.1, SILVER, METAL).moved(dy=0.55)
    for x in (-1.1, 1.1):
        for z in (-0.95, 0.95):
            mesh.merge(_wheel(0.41, 0.23, SILVER, METAL).moved(x, 0.41, z))
            mesh.merge(box(0.95, 0.05, 0.34, ORANGE, MATTE).moved(dx=x, dy=0.92, dz=z))
    for z in (-0.38, 0.38):
        mesh.merge(box(0.45, 0.06, 0.45, WHITE, MATTE).moved(dx=-0.15, dy=0.82, dz=z))
        mesh.merge(box(0.06, 0.5, 0.45, WHITE, MATTE).moved(dx=-0.42, dy=1.05, dz=z, pitch=0.2))
    mesh.merge(box(0.5, 0.55, 0.9, linear((214, 206, 180)), MATTE).moved(dx=-1.1, dy=0.88))
    mesh.merge(box(0.3, 0.4, 0.5, GOLD, FOIL_MAT).moved(dx=1.25, dy=0.8))
    mesh.merge(_post(0.02, 1.5, SILVER, METAL, 6).moved(dx=1.2, dy=0.7))
    mesh.merge(_dish(0.48, 0.2, SILVER, METAL).moved(dx=1.2, dy=2.2, pitch=1.0))
    return mesh


def _wheel(radius: float, width: float, color, mat) -> MeshData:  # type: ignore[no-untyped-def]
    mesh = torus(radius * 0.82, radius * 0.18, 24, 8, color, mat).moved(sy=width / (radius * 0.36), roll=math.pi / 2)
    mesh.merge(cylinder(radius * 0.72, 0.05, 18, GREY, METAL).moved(dx=-0.025).moved(yaw=math.pi / 2))
    return mesh.merge(cylinder(radius * 0.2, width * 1.1, 10, DARK, DARK_METAL).moved(dx=-width * 0.55)
                      .moved(yaw=math.pi / 2))


def surveyor() -> MeshData:
    """Surveyor: a tripod of tubes, the solar panel and antenna on a mast."""
    mesh = MeshData()
    top = (0.0, 1.5, 0.0)
    for k in range(3):
        a = k * 2 * math.pi / 3
        b = a + 2 * math.pi / 3
        foot = (2.0 * math.cos(a), 0.1, 2.0 * math.sin(a))
        knee, nxt = (1.0 * math.cos(a), 0.85, 1.0 * math.sin(a)), (1.0 * math.cos(b), 0.85, 1.0 * math.sin(b))
        for p, q in ((knee, foot), (knee, top), (knee, nxt), (top, foot)):
            mesh.merge(_strut(p, q, 0.035, SILVER, METAL))
        mesh.merge(_post(0.2, 0.12, WHITE, MATTE, 14).moved(foot[0], 0.0, foot[2]))
        mesh.merge(box(0.45, 0.4, 0.4, WHITE if k else BLACK, PAINT).moved(0.7 * math.cos(b), 1.05, 0.7 * math.sin(b)))
    mesh.merge(_post(0.35, 0.5, GOLD, FOIL_MAT, 14).moved(dy=0.55))
    mesh.merge(_post(0.04, 1.6, SILVER, METAL, 8).moved(dy=1.4))
    mesh.merge(box(1.2, 0.03, 1.05, PANEL_BLUE, GLASS).moved(dx=0.35, dy=2.95, pitch=0.7))
    mesh.merge(box(0.9, 0.03, 0.9, WHITE, MATTE).moved(dx=-0.65, dy=2.85, pitch=-0.8))
    mesh.merge(_strut((0.9, 0.8, 0.3), (2.2, 0.3, 0.9), 0.03, SILVER, METAL))
    return mesh


def lunokhod() -> MeshData:
    """Lunokhod 1: a tub on eight wheels, its lid of solar cells open behind it."""
    mesh = _post(0.72, 0.75, linear((176, 180, 176)), METAL, 26, 1.02).moved(dy=0.6)
    mesh.merge(_post(1.02, 0.05, SILVER, METAL, 26).moved(dy=1.35))
    mesh.merge(_post(1.04, 0.06, PANEL_BLUE, GLASS, 26).moved(dy=0.0).moved(dx=-1.55, dy=1.75, pitch=0.9))
    for x in (-0.9, -0.3, 0.3, 0.9):
        for z in (-0.85, 0.85):
            mesh.merge(_wheel(0.255, 0.2, SILVER, METAL).moved(x, 0.255, z))
        mesh.merge(cylinder(0.04, 1.7, 6, DARK, DARK_METAL).moved(dx=-0.85).moved(yaw=math.pi / 2).moved(dx=x, dy=0.3))
    for z in (-0.25, 0.25):
        mesh.merge(cylinder(0.09, 0.22, 12, BLACK, GLASS).moved(dx=0.85, dy=1.05, dz=z))
    mesh.merge(_post(0.03, 0.9, SILVER, METAL, 6).moved(dx=0.4, dy=1.35))
    mesh.merge(_post(0.02, 0.5, SILVER, METAL, 6, 0.2).moved(dx=0.4, dy=2.2))
    return mesh


# The rover and what it carries ------------------------------------------------------------------------------------
def rover() -> MeshData:
    """The pilot's rover: driven standing, a rail to hold, open mesh wheels, headlights."""
    mesh = box(2.6, 0.12, 1.25, DARK, DARK_METAL).moved(dy=0.55)
    mesh.merge(box(2.3, 0.03, 1.15, GREY, METAL).moved(dy=0.625))
    for x in (-1.05, 1.05):
        for z in (-0.95, 0.95):
            mesh.merge(_wheel(0.45, 0.3, SILVER, METAL).moved(x, 0.45, z))
            mesh.merge(_strut((x * 0.75, 0.55, z * 0.5), (x, 0.47, z * 0.85), 0.05, ORANGE, PAINT))
            mesh.merge(box(0.85, 0.05, 0.42, WHITE, PAINT).moved(dx=x, dy=1.0, dz=z))
    # The driver stands amidships, behind the console and its rail.
    mesh.merge(box(0.28, 0.72, 0.9, WHITE, PAINT).moved(dx=0.78, dy=0.98, pitch=0.12))
    mesh.merge(box(0.05, 0.3, 0.7, CYAN, (0.0, 0.3, 0.35)).moved(dx=0.62, dy=1.28, pitch=0.3))
    for z in (-0.55, 0.55):
        mesh.merge(_strut((0.55, 0.62, z), (0.5, 1.62, z), 0.025, ORANGE, PAINT))
        mesh.merge(_strut((-0.55, 0.62, z), (-0.55, 1.5, z), 0.025, ORANGE, PAINT))
        mesh.merge(_strut((-0.55, 1.5, z), (0.5, 1.62, z), 0.025, ORANGE, PAINT))
        mesh.merge(cylinder(0.11, 0.1, 14, WARM, (0.0, 0.3, 1.0)).moved(dx=1.28, dy=0.82, dz=z * 0.8))
    mesh.merge(_strut((0.5, 1.62, -0.55), (0.5, 1.62, 0.55), 0.025, ORANGE, PAINT))
    mesh.merge(box(0.55, 0.45, 1.0, linear((214, 206, 180)), MATTE).moved(dx=-0.98, dy=0.86))
    for z in (-0.3, 0.3):
        mesh.merge(cylinder(0.16, 0.5, 14, WHITE, PAINT).moved(dx=-1.25, dy=1.24, dz=z))
    mesh.merge(_post(0.015, 1.6, SILVER, METAL, 6).moved(dx=-1.2, dy=1.05, dz=0.5))
    mesh.merge(box(0.1, 0.1, 0.1, RED, GLOW).moved(dx=-1.2, dy=2.65, dz=0.5))
    return mesh


def seismometer() -> MeshData:
    mesh = _post(0.35, 0.28, GOLD, FOIL_MAT, 16, 0.28).moved(dy=0.05)
    mesh.merge(_post(0.6, 0.05, SILVER, METAL, 20))
    for z in (-1, 1):
        mesh.merge(box(0.9, 0.03, 0.55, PANEL_BLUE, GLASS).moved(dy=0.5, dz=z * 0.75, roll=-z * 0.6))
        mesh.merge(_strut((0.0, 0.25, 0.0), (0.0, 0.5, z * 0.7), 0.02, SILVER, METAL))
    mesh.merge(_post(0.015, 1.5, SILVER, METAL, 6).moved(dy=0.3))
    return mesh.merge(box(0.07, 0.07, 0.07, linear((120, 255, 150)), GLOW).moved(dy=1.82))


def drill() -> MeshData:
    mesh = _lattice(4.6, 0.42, ORANGE, PAINT, 7).moved(dy=0.5)
    for k in range(3):
        a = k * 2 * math.pi / 3 + 0.5
        mesh.merge(_strut((0.0, 1.6, 0.0), (1.7 * math.cos(a), 0.05, 1.7 * math.sin(a)), 0.07, DARK, DARK_METAL))
        mesh.merge(_post(0.28, 0.08, GREY, METAL, 14).moved(1.7 * math.cos(a), 0.0, 1.7 * math.sin(a)))
    mesh.merge(_post(0.1, 5.0, SILVER, METAL, 12).moved(dy=0.0))
    mesh.merge(box(0.7, 0.8, 0.7, WHITE, PAINT).moved(dy=3.3))
    mesh.merge(_post(0.55, 0.9, WHITE, PAINT, 18).moved(dx=1.7, dz=-0.7))
    mesh.merge(_post(0.9, 0.3, SOIL, MATTE, 18, 0.1).moved(dx=-0.9, dz=1.0))
    return mesh.merge(box(0.22, 0.12, 0.22, WARM, GLOW).moved(dy=5.2))


def dish() -> MeshData:
    """The far side's radio telescope: a dish on a turning mount."""
    mesh = _post(1.7, 0.35, GREY, METAL, 28, 1.5)
    mesh.merge(_post(0.55, 2.2, WHITE, PAINT, 18, 0.4).moved(dy=0.3))
    mesh.merge(box(0.9, 0.7, 1.7, WHITE, PAINT).moved(dy=2.7))
    tilt = 0.85
    head = _dish(4.2, 1.5, WHITE, PAINT)
    for k in range(3):
        a = k * 2 * math.pi / 3
        head.merge(_strut((1.35, 3.9 * math.cos(a), 3.9 * math.sin(a)), (3.9, 0.0, 0.0), 0.05, SILVER, METAL))
    head.merge(cylinder(0.22, 0.6, 12, GOLD, FOIL_MAT).moved(dx=3.6))
    head.merge(torus(4.2, 0.07, 40, 6, SILVER, METAL).moved(pitch=math.pi / 2).moved(dx=1.5))
    return mesh.merge(head.moved(dy=3.1, dx=0.2, pitch=tilt))


def relay() -> MeshData:
    mesh = MeshData()
    for k in range(3):
        a = k * 2 * math.pi / 3
        mesh.merge(_strut((0.0, 1.0, 0.0), (0.9 * math.cos(a), 0.03, 0.9 * math.sin(a)), 0.04, SILVER, METAL))
    mesh.merge(_post(0.06, 3.2, SILVER, METAL, 8).moved(dy=0.8))
    mesh.merge(box(0.5, 0.45, 0.5, GOLD, FOIL_MAT).moved(dy=1.1))
    mesh.merge(_dish(0.7, 0.25, WHITE, PAINT).moved(dy=3.6, pitch=0.5))
    mesh.merge(box(1.3, 0.03, 0.6, PANEL_BLUE, GLASS).moved(dy=2.2, dz=0.4, roll=0.5))
    return mesh.merge(box(0.1, 0.1, 0.1, RED, GLOW).moved(dy=4.1))


def _case(l: float, h: float, w: float, color) -> MeshData:  # type: ignore[no-untyped-def]
    mesh = box(l, h, w, color, PAINT).moved(dy=h / 2)
    for x in (-0.5, 0.5):
        mesh.merge(box(0.08, h * 1.04, w * 1.04, DARK, DARK_METAL).moved(dx=x * l * 0.96, dy=h / 2))
    return mesh.merge(box(l * 0.5, 0.04, w * 0.5, ORANGE, PAINT).moved(dy=h + 0.02))


def crates() -> MeshData:
    mesh = _case(1.4, 0.8, 1.0, WHITE).merge(_case(1.0, 0.7, 0.9, linear((150, 160, 150))).moved(dx=1.5, dz=0.4, yaw=0.5))
    mesh.merge(_case(0.9, 0.6, 0.8, WHITE).moved(dx=0.1, dy=0.84, yaw=0.3))
    for z in (0.0, 0.42):
        mesh.merge(_post(0.17, 1.1, linear((90, 150, 200)), PAINT, 14).moved(dx=-1.1, dz=z - 0.6))
    return mesh


def crate() -> MeshData:
    """A module as it arrives: the folded thing under its strapping, on its landing legs."""
    mesh = _case(3.2, 2.2, 2.2, WHITE).moved(dy=0.45)
    for x in (-1.3, 1.3):
        for z in (-0.9, 0.9):
            mesh.merge(_strut((x, 0.6, z), (x * 1.35, 0.05, z * 1.4), 0.07, DARK, DARK_METAL))
            mesh.merge(_post(0.22, 0.07, GREY, METAL, 12).moved(x * 1.35, 0.0, z * 1.4))
    for x in (-0.8, 0.8):
        mesh.merge(box(0.14, 2.3, 2.3, ORANGE, PAINT).moved(dx=x, dy=1.55))
    return mesh.merge(box(0.3, 0.14, 0.3, WARM, GLOW).moved(dy=2.8))


def wreck() -> MeshData:
    """Hopper Nine, on its side: a cracked tank, a bent leg, scorched ground."""
    body = _post(1.5, 2.6, linear((196, 150, 70)), PAINT, 12, 1.2)
    body.merge(_post(1.1, 1.2, GREY, METAL, 14, 0.7).moved(dy=2.6))
    body.merge(_post(0.62, 0.8, BLACK, DARK_METAL, 16, 0.3).moved(dy=-0.7))
    for k in range(4):
        a = k * math.pi / 2 + 0.4
        body.merge(_strut((1.3 * math.cos(a), 1.0, 1.3 * math.sin(a)),
                          (2.8 * math.cos(a), -0.7 + 0.8 * (k == 2), 2.8 * math.sin(a)), 0.09, DARK, DARK_METAL))
        body.merge(cylinder(0.42, 1.2, 14, WHITE if k != 1 else BLACK, PAINT).moved(dx=-0.6).moved(
            1.55 * math.cos(a + 0.8), 0.9, 1.55 * math.sin(a + 0.8), pitch=math.pi / 2))
    body.merge(box(0.9, 0.7, 0.08, CYAN, GLASS).moved(dy=3.0, dz=1.0, roll=-0.3))
    mesh = body.moved(dy=1.5, dx=-1.2, pitch=-1.25, roll=0.25)
    for k in range(9):  # torn plates and foil around it
        a, r = k * 2.4, 2.6 + (k * 1.7) % 3.4
        mesh.merge(box(0.9 - 0.06 * k, 0.03, 0.55, GOLD if k % 3 else GREY, FOIL_MAT).moved(
            r * math.cos(a), 0.12, r * math.sin(a), yaw=a * 1.3, roll=0.3 * math.sin(k * 3.0)))
    return mesh.merge(box(0.12, 0.12, 0.12, RED, GLOW).moved(dy=3.1, dx=0.4))


def stranded() -> MeshData:
    """Someone sitting against their pack, waving a light."""
    suit = linear((224, 150, 70))
    mesh = _post(0.24, 0.62, suit, MATTE, 14, 0.2).moved(dy=0.18, pitch=0.18)
    mesh.merge(_dome(0.2, WHITE, PAINT).moved(dx=-0.1, dy=0.82))
    mesh.merge(_dome(0.17, linear((230, 170, 80)), GLASS).moved(dx=-0.02, dy=0.84))
    mesh.merge(box(0.28, 0.62, 0.45, GREY, MATTE).moved(dx=-0.36, dy=0.5, pitch=0.18))
    for z in (-0.14, 0.14):
        mesh.merge(_strut((0.0, 0.2, z), (0.5, 0.42, z * 1.4), 0.1, suit, MATTE))
        mesh.merge(_strut((0.5, 0.42, z * 1.4), (0.85, 0.1, z * 1.5), 0.085, suit, MATTE))
        mesh.merge(box(0.3, 0.14, 0.14, GREY, MATTE).moved(dx=0.93, dy=0.09, dz=z * 1.5))
    mesh.merge(_strut((-0.05, 0.7, 0.24), (0.15, 1.12, 0.42), 0.07, suit, MATTE))
    mesh.merge(_strut((-0.05, 0.68, -0.24), (0.3, 0.45, -0.3), 0.07, suit, MATTE))
    return mesh.merge(box(0.1, 0.1, 0.1, WARM, GLOW).moved(dx=0.17, dy=1.22, dz=0.44))


# The base -----------------------------------------------------------------------------------------------------------
def _window(x: float, y: float, z: float, yaw: float = 0.0, size: float = 0.55) -> MeshData:
    mesh = box(size, size * 0.75, 0.06, WARM, GLOW)
    mesh.merge(box(size * 1.25, size * 0.95, 0.04, DARK, DARK_METAL).moved(dz=-0.02))
    return mesh.moved(x, y, z, yaw=yaw)


def _airlock(color=WHITE) -> MeshData:  # type: ignore[no-untyped-def]
    """A porch along +X with a lit door."""
    mesh = loft([(0.0, 1.25, 1.15, 1.05, 0.3), (2.4, 1.25, 1.15, 1.05, 0.3)], 20, color, PAINT, squareness=0.5)
    mesh.merge(box(0.08, 1.7, 0.95, DARK, DARK_METAL).moved(dx=2.42, dy=1.1))
    mesh.merge(box(0.05, 0.35, 0.35, WARM, GLOW).moved(dx=2.48, dy=1.55))
    mesh.merge(box(0.06, 0.12, 0.5, linear((120, 255, 150)), GLOW).moved(dx=2.46, dy=2.18))
    for k in range(3):
        mesh.merge(box(0.35, 0.1 * (3 - k), 1.3, GREY, METAL).moved(dx=2.6 + 0.35 * k, dy=0.05 * (3 - k)))
    return mesh


def habitat() -> MeshData:
    """Two pressure hulls side by side under a heap of soil bags, a cupola and the airlock."""
    mesh = MeshData()
    for z in (-1.9, 1.9):
        hull = loft([(-4.6, 1.9, 0.9, 0.9, 0.0), (-4.0, 1.9, 1.75, 1.75, 0.0), (3.4, 1.9, 1.75, 1.75, 0.0),
                     (4.0, 1.9, 0.9, 0.9, 0.0)], 28, WHITE, PAINT)
        for x in (-3.2, -1.1, 1.1, 3.0):
            hull.merge(torus(1.78, 0.07, 32, 6, GREY, METAL).moved(pitch=math.pi / 2).moved(dx=x, dy=1.9))
        mesh.merge(hull.moved(dz=z))
        for x in (-2.2, 0.0, 2.1):
            mesh.merge(_window(x, 2.2, z + math.copysign(1.72, z), 0.0 if z > 0 else math.pi))
        for x in (-3.6, 3.0):
            mesh.merge(box(0.3, 0.9, 2.6, DARK, DARK_METAL).moved(dx=x, dy=0.35, dz=z))
    # Soil bags along the roof: the shield against radiation.
    for side in (-1.9, 1.9):
        for i in range(8):
            for j in range(-3, 4):
                a = j * 0.33 + 0.03 * math.sin(i * 5.0 + j * 3.0)
                mesh.merge(box(0.84, 0.3, 0.68, SOIL, MATTE).moved(roll=a).moved(
                    dx=-3.0 + i * 0.86 + 0.2 * (j % 2), dy=1.9 + 1.92 * math.cos(a), dz=side + 1.92 * math.sin(a)))
    mesh.merge(_airlock().moved(dx=3.6))
    mesh.merge(_dome(0.95, WARM, (0.0, 0.12, 0.55), 6, 18).moved(dx=-4.0, dy=3.5))
    mesh.merge(_post(1.05, 0.3, GREY, METAL, 18).moved(dx=-4.0, dy=3.1))
    mesh.merge(_post(0.04, 3.2, SILVER, METAL, 6).moved(dx=-2.0, dy=3.8, dz=2.4))
    mesh.merge(box(0.14, 0.14, 0.14, RED, GLOW).moved(dx=-2.0, dy=7.0, dz=2.4))
    return mesh


def solar() -> MeshData:
    """Tall sails that turn with a Sun that circles the horizon."""
    mesh = MeshData()
    for z in (-6.5, 0.0, 6.5):
        mast = _post(0.12, 11.0, SILVER, METAL, 10)
        mast.merge(_post(0.7, 0.4, DARK, DARK_METAL, 14, 0.4))
        for k in range(7):
            for side in (-1, 1):
                mast.merge(box(0.05, 1.12, 1.9, PANEL_BLUE, (0.3, 0.18, 0.0)).moved(dy=2.6 + k * 1.2, dz=side * 1.12))
                mast.merge(box(0.07, 0.05, 1.95, SILVER, METAL).moved(dy=2.02 + k * 1.2, dz=side * 1.12))
        for k in range(3):
            a = k * 2 * math.pi / 3
            mast.merge(_strut((0.0, 1.7, 0.0), (1.5 * math.cos(a), 0.02, 1.5 * math.sin(a)), 0.05, SILVER, METAL))
        mesh.merge(mast.moved(dz=z))
    return mesh.merge(_case(1.6, 1.0, 1.0, WHITE).moved(dx=1.8, dz=3.2))


def isru() -> MeshData:
    """The oxygen plant: a hopper, the furnace, a conveyor and round tanks."""
    mesh = box(4.4, 1.9, 3.0, WHITE, PAINT).moved(dy=1.35)
    mesh.merge(box(4.6, 0.25, 3.2, ORANGE, PAINT).moved(dy=2.4))
    mesh.merge(_post(0.7, 1.9, DARK, DARK_METAL, 18, 0.5).moved(dx=1.2, dy=2.4))
    mesh.merge(_post(0.52, 0.12, linear((255, 140, 50)), GLOW, 18).moved(dx=1.2, dy=4.3))
    mesh.merge(box(0.06, 0.5, 1.6, linear((255, 150, 60)), GLOW).moved(dx=2.22, dy=1.2))
    for k, z in enumerate((-3.4, 3.4)):
        for x in (-1.3, 1.5):
            mesh.merge(_ball(1.15, WHITE if k else linear((150, 190, 220)), PAINT).moved(x, 1.75, z))
            for a in (0.6, 2.2, 3.9, 5.4):
                mesh.merge(_strut((x + 0.8 * math.cos(a), 1.2, z + 0.8 * math.sin(a)),
                                  (x + 1.1 * math.cos(a), 0.0, z + 1.1 * math.sin(a)), 0.05, DARK, DARK_METAL))
        mesh.merge(_strut((-1.3, 1.9, z), (0.0, 1.9, math.copysign(1.4, z)), 0.08, SILVER, METAL))
    mesh.merge(_strut((-6.2, 0.3, 0.0), (-1.6, 3.2, 0.0), 0.28, DARK, DARK_METAL))
    mesh.merge(_post(1.9, 1.0, SOIL, MATTE, 22, 0.1).moved(dx=-6.6))
    mesh.merge(_window(0.4, 1.5, 1.53))
    return mesh


def _ball(radius: float, color, mat) -> MeshData:  # type: ignore[no-untyped-def]
    n = 12
    return loft([(-radius * math.cos(math.pi * i / n), 0.0, max(0.01, radius * math.sin(math.pi * i / n)),
                  max(0.01, radius * math.sin(math.pi * i / n)), 0.0) for i in range(n + 1)], 24, color, mat)


def reactor() -> MeshData:
    """The fusion reactor: a ring under a cooling crown, in a bank of soil."""
    mesh = torus(4.7, 0.95, 40, 8, SOIL, MATTE).moved(sy=0.9)
    mesh.merge(_post(2.6, 0.7, GREY, METAL, 30, 2.4))
    mesh.merge(torus(1.9, 0.62, 40, 14, SILVER, METAL).moved(dy=1.35))
    mesh.merge(torus(1.9, 0.2, 40, 8, CYAN, GLOW).moved(dy=1.98))
    for k in range(12):
        a = k * math.pi / 6
        mesh.merge(box(0.18, 1.7, 0.42, WHITE, PAINT).moved(dx=2.55).moved(yaw=a).moved(dy=1.35))
    mesh.merge(_post(0.8, 2.6, WHITE, PAINT, 24, 0.55).moved(dy=0.7))
    for k in range(8):  # radiators
        a = k * math.pi / 4 + 0.2
        mesh.merge(box(1.9, 2.4, 0.05, linear((214, 218, 224)), MATTE).moved(dx=1.5, dy=4.4).moved(yaw=a))
    mesh.merge(_post(0.1, 3.0, SILVER, METAL, 10).moved(dy=3.0))
    return mesh.merge(_ball(0.16, RED, GLOW).moved(dy=6.1))


def mast() -> MeshData:
    mesh = _lattice(20.0, 0.75, ORANGE, PAINT, 16)
    mesh.merge(_lattice(10.0, 0.42, WHITE, PAINT, 9).moved(dy=20.0))
    for y, turn in ((14.0, 0.3), (17.5, 2.4), (22.0, 4.3)):
        mesh.merge(_dish(1.1, 0.4, WHITE, PAINT).moved(dx=0.8).moved(dy=y, yaw=turn))
    for k in range(3):
        a = k * 2 * math.pi / 3
        mesh.merge(_strut((0.0, 19.0, 0.0), (9.0 * math.cos(a), 0.0, 9.0 * math.sin(a)), 0.02, SILVER, METAL))
    for y in (10.0, 20.2):
        mesh.merge(torus(0.95, 0.09, 24, 6, RED, GLOW).moved(dy=y))
    mesh.merge(_ball(0.45, WARM, GLOW).moved(dy=30.4))
    return mesh.merge(_case(1.8, 1.4, 1.4, WHITE).moved(dx=2.0))


def landing_pad() -> MeshData:
    """A sintered disc under the ship: a ring, a cross and lights at its edge (its top a hand above the ground)."""
    mesh = _post(13.0, 0.5, linear((92, 92, 96)), MATTE, 48, 12.8).moved(dy=-0.42)
    mesh.merge(torus(11.6, 0.18, 64, 4, WHITE, MATTE).moved(sy=0.25, dy=0.07))
    for k in range(4):
        mesh.merge(box(4.0, 0.02, 0.45, ORANGE, MATTE).moved(dx=8.2, dy=0.09).moved(yaw=k * math.pi / 2))
    for k in range(16):
        a = k * math.pi / 8
        mesh.merge(_post(0.12, 0.3, GREY, METAL, 8).moved(12.6 * math.cos(a), 0.05, 12.6 * math.sin(a)))
        mesh.merge(_ball(0.13, WARM if k % 4 else linear((90, 170, 255)), GLOW).moved(
            12.6 * math.cos(a), 0.42, 12.6 * math.sin(a)))
    return mesh


def greenhouse() -> MeshData:
    """The dome: a frame of ribs over rows of green under grow lights."""
    mesh = _post(8.0, 0.6, GREY, METAL, 40, 7.7)
    leaf, wheat = linear((70, 150, 60)), linear((196, 176, 80))
    for i in range(-3, 4):
        half = math.sqrt(max(0.0, 6.6 ** 2 - (i * 1.75) ** 2))
        mesh.merge(box(2 * half, 0.5, 1.0, SOIL, MATTE).moved(dy=0.8, dz=i * 1.75))
        n = int(half * 2 / 0.7)
        for k in range(n):
            x = -half + 0.4 + k * 0.7
            tall = 0.5 + 0.35 * math.sin(i * 7.0 + k * 2.3) ** 2
            mesh.merge(_post(0.3, tall, wheat if i in (-2, 1) else leaf, MATTE, 6, 0.08).moved(x, 1.0, i * 1.75))
    mesh.merge(_post(0.14, 1.7, linear((110, 80, 50)), MATTE, 8).moved(dy=1.0))  # the orange tree
    mesh.merge(_ball(1.0, leaf, MATTE).moved(dy=3.2))
    for k in range(7):
        mesh.merge(_ball(0.13, ORANGE, MATTE).moved(0.95 * math.cos(k * 2.4), 3.1 + 0.5 * math.sin(k * 1.7),
                                                    0.95 * math.sin(k * 2.4)))
    for k in range(12):  # ribs
        a = k * math.pi / 6
        last = None
        for j in range(9):
            b = j * math.pi / 16
            p = (7.8 * math.cos(b) * math.cos(a), 0.5 + 7.0 * math.sin(b), 7.8 * math.cos(b) * math.sin(a))
            if last is not None:
                mesh.merge(_strut(last, p, 0.07, WHITE, PAINT))
            last = p
    for b in (0.35, 0.75, 1.15):
        mesh.merge(torus(7.8 * math.cos(b), 0.06, 40, 6, WHITE, PAINT).moved(dy=0.5 + 7.0 * math.sin(b)))
    for z in (-2.6, 2.6):
        mesh.merge(box(5.0, 0.08, 0.2, linear((255, 170, 230)), GLOW).moved(dy=5.1, dz=z))
    return mesh.merge(_airlock().moved(dx=7.4))


def garage() -> MeshData:
    """An open arch with a work light and a ramp."""
    mesh = MeshData()
    for k in range(9):
        a = math.pi * k / 8
        nxt = math.pi * (k + 1) / 8
        if k < 8:
            mid = (a + nxt) / 2
            length = 3.4 * 2 * math.sin((nxt - a) / 2) * 1.04
            mesh.merge(box(7.0, 0.16, length, WHITE, PAINT).moved(roll=math.pi / 2 - mid).moved(
                dy=3.4 * math.sin(mid), dz=3.4 * math.cos(mid)))
    mesh.merge(box(0.16, 3.1, 5.6, GREY, METAL).moved(dx=-3.4, dy=1.5))
    mesh.merge(box(7.0, 0.1, 6.0, DARK, DARK_METAL).moved(dy=0.05))
    mesh.merge(box(1.8, 0.06, 4.0, GREY, METAL).moved(dx=4.3, dy=0.03, pitch=-0.05))
    mesh.merge(box(4.0, 0.08, 0.25, WARM, GLOW).moved(dy=3.2))
    mesh.merge(box(0.12, 0.3, 5.2, ORANGE, PAINT).moved(dx=3.5, dy=3.25))
    mesh.merge(_case(1.4, 0.9, 0.7, ORANGE).moved(dx=-2.4, dz=2.0))
    return mesh.merge(_wheel(0.45, 0.3, SILVER, METAL).moved(-2.6, 0.55, -1.8, yaw=0.5))


def observatory() -> MeshData:
    """A small white dome, its shutter open on the telescope."""
    mesh = _post(3.4, 2.4, WHITE, PAINT, 32)
    mesh.merge(_post(3.55, 0.3, GREY, METAL, 32).moved(dy=2.3))
    dome_ = _dome(3.4, SILVER, METAL, 10, 32).moved(dy=2.6)
    mesh.merge(dome_)
    slit = MeshData()
    for j in range(7):
        b = 0.35 + j * 0.17
        slit.merge(box(0.08, 0.62, 1.25, BLACK, MATTE).moved(pitch=b).moved(dx=3.42 * math.cos(b),
                                                                            dy=2.6 + 3.42 * math.sin(b)))
    mesh.merge(slit)
    mesh.merge(cylinder(0.5, 2.0, 20, WHITE, PAINT).moved(dx=2.6).moved(pitch=0.8).moved(dy=2.7))
    mesh.merge(cylinder(0.44, 0.04, 20, CYAN, GLASS).moved(dx=4.6).moved(pitch=0.8).moved(dy=2.7))
    for a in (1.2, 2.4, 3.6, 4.9):
        mesh.merge(_window(3.4 * math.cos(a), 1.4, 3.4 * math.sin(a), math.pi / 2 - a))
    return mesh.merge(_airlock().moved(dx=3.0, sy=0.85))


BUILDERS: dict[str, Callable[[], MeshData]] = {
    "lm": lander, "lm_rover": lander_with_rover, "surveyor": surveyor, "lunokhod": lunokhod, "rover": rover,
    "seismometer": seismometer, "drill": drill, "dish": dish, "relay": relay, "crates": crates, "crate": crate,
    "wreck": wreck, "stranded": stranded, "habitat": habitat, "solar": solar, "isru": isru, "reactor": reactor,
    "mast": mast, "pad": landing_pad, "dome": greenhouse, "garage": garage, "observatory": observatory,
}
#: The colour of a prop's lit parts (a mesh has one); warm white for the rest.
LIT: dict[str, tuple[float, float, float]] = {
    "reactor": CYAN, "isru": linear((255, 150, 60)), "dome": linear((255, 170, 230)), "relay": RED, "wreck": RED,
    "seismometer": linear((120, 255, 150)),
}
#: Glows over a prop's own lights: (x, y, z) in its frame, size, colour, strength, blink period (s, 0 steady).
LIGHTS: dict[str, tuple[tuple[tuple[float, float, float], float, tuple[float, float, float], float, float], ...]] = {
    "habitat": (((6.1, 2.2, 0.0), 1.6, WARM, 0.8, 0.0), ((-2.0, 7.0, 2.4), 0.9, RED, 2.0, 1.6),
                ((-4.0, 3.8, 0.0), 2.2, WARM, 0.7, 0.0)),
    "mast": (((0.0, 30.4, 0.0), 3.4, WARM, 3.0, 2.0), ((0.0, 20.2, 0.0), 1.8, RED, 1.2, 0.0)),
    "reactor": (((0.0, 2.2, 0.0), 6.0, CYAN, 0.9, 0.0),),
    "isru": (((1.2, 4.6, 0.0), 2.4, linear((255, 140, 50)), 1.4, 0.0),),
    "dome": (((0.0, 4.4, 0.0), 9.0, linear((255, 170, 230)), 0.4, 0.0), ((9.9, 1.6, 0.0), 1.2, WARM, 0.8, 0.0)),
    "observatory": (((5.5, 1.4, 0.0), 1.2, WARM, 0.8, 0.0),),
    "garage": (((1.0, 3.0, 0.0), 2.6, WARM, 0.7, 0.0),),
    "rover": (((1.42, 0.82, 0.44), 0.6, WARM, 1.4, 0.0), ((1.42, 0.82, -0.44), 0.6, WARM, 1.4, 0.0)),
    "seismometer": (((0.0, 1.82, 0.0), 0.3, linear((120, 255, 150)), 1.6, 2.0),),
    "relay": (((0.0, 4.1, 0.0), 0.5, RED, 2.0, 1.4),), "drill": (((0.0, 5.2, 0.0), 0.8, WARM, 1.6, 0.0),),
    "wreck": (((0.4, 3.1, 0.0), 0.8, RED, 3.0, 1.0),), "stranded": (((0.17, 1.22, 0.44), 0.8, WARM, 3.0, 0.8),),
    "crate": (((0.0, 2.85, 0.0), 1.0, WARM, 1.6, 1.2),),
}
