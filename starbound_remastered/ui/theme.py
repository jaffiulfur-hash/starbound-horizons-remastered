"""Colours of the remastered edition.

``PALETTE`` keeps the original colour *names*, because the game rules refer to them (biomes, star
classes, civilisations, resources), but the values are retuned for a modern, lit, high-resolution
look: deeper space, cleaner metals, saturated but not neon accents. ``UI`` holds the interface roles
the scenes use; ``linear`` converts a colour for the HDR renderer.
"""

from __future__ import annotations

Color = tuple[int, int, int]

PALETTE: dict[str, Color] = {
    "void": (3, 4, 10),
    "space": (8, 10, 22),
    "deep_navy": (16, 22, 48),
    "midnight": (30, 38, 84),
    "indigo": (44, 58, 138),
    "violet": (104, 70, 176),
    "orchid": (170, 104, 206),
    "nebula_pink": (226, 112, 178),
    "gunmetal": (52, 58, 72),
    "steel": (96, 108, 130),
    "slate": (134, 146, 168),
    "silver": (192, 200, 214),
    "white": (242, 245, 250),
    "teal_dark": (14, 84, 98),
    "teal": (24, 150, 160),
    "cyan": (80, 214, 228),
    "ice": (180, 236, 246),
    "moss": (52, 104, 64),
    "green": (82, 168, 92),
    "lime": (160, 220, 100),
    "umber": (86, 58, 46),
    "rust": (150, 80, 54),
    "clay": (192, 124, 84),
    "sand": (226, 192, 136),
    "amber": (246, 168, 56),
    "gold": (255, 210, 96),
    "pale_yellow": (255, 240, 196),
    "maroon": (110, 28, 44),
    "crimson": (196, 44, 60),
    "red": (240, 78, 70),
    "orange": (250, 124, 56),
    "sky": (104, 162, 240),
}

UI: dict[str, Color] = {
    "background": (6, 8, 18),
    "panel": (12, 18, 34),
    "panel_light": (24, 34, 60),
    "border": (70, 160, 190),
    "border_dark": (34, 64, 88),
    "text": (206, 216, 230),
    "text_bright": (250, 252, 255),
    "text_dim": (130, 146, 170),
    "highlight": (96, 222, 240),
    "accent": (255, 176, 72),
    "title": (255, 214, 120),
    "good": (120, 230, 140),
    "warning": (255, 184, 70),
    "danger": (255, 92, 86),
    "shield": (110, 180, 255),
}


def color(name: str) -> Color:
    try:
        return PALETTE[name]
    except KeyError:
        raise KeyError(f"Unknown palette colour {name!r}") from None


def lerp_color(a: Color, b: Color, t: float) -> Color:
    t = max(0.0, min(1.0, t))
    return (round(a[0] + (b[0] - a[0]) * t), round(a[1] + (b[1] - a[1]) * t), round(a[2] + (b[2] - a[2]) * t))


def linear(c: Color | str, intensity: float = 1.0) -> tuple[float, float, float]:
    """sRGB 0..255 (or a palette name) to linear light, for the HDR renderer."""
    if isinstance(c, str):
        c = PALETTE[c]
    return tuple(((v / 255.0) ** 2.2) * intensity for v in c)  # type: ignore[return-value]
