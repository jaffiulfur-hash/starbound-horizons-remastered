"""Mouse positions in game pixels.

In fullscreen the game can draw at a lower resolution than the screen and stretch the image to fit (see
``gfx.window``). pygame reports the mouse in screen pixels, so the window sets the factor here and both
mouse events (``App.handle_event``) and direct reads (:func:`pos`) are mapped to the interface's pixels.
"""

from __future__ import annotations

from typing import Any

import pygame

_scale = (1.0, 1.0)


def set_scale(sx: float, sy: float) -> None:
    """Game pixels per screen pixel."""
    global _scale
    _scale = (sx, sy)


def scale() -> tuple[float, float]:
    return _scale


def to_game(p: tuple[float, float]) -> tuple[int, int]:
    return (int(p[0] * _scale[0]), int(p[1] * _scale[1]))


def pos() -> tuple[int, int]:
    """The mouse position in game pixels (``pygame.mouse.get_pos`` gives screen pixels)."""
    return to_game(pygame.mouse.get_pos())


def map_event(event: Any) -> None:
    """Rewrite a mouse event's ``pos`` and ``rel`` in game pixels (in place)."""
    if _scale == (1.0, 1.0):
        return
    if hasattr(event, "pos"):
        event.pos = to_game(event.pos)
    if hasattr(event, "rel"):
        event.rel = (round(event.rel[0] * _scale[0]), round(event.rel[1] * _scale[1]))
