"""Starbound Horizons Remastered: the 3D edition of Starbound Horizons, built with Pygame and ModernGL.

A separate game from the original 2D release. ``sim``, ``content``, ``audio``, ``platform`` and the
non-drawing parts of ``core`` began as a copy of the original's rules (same universe, same saves);
everything you see is new: ``gfx`` (3D renderer), ``ui`` (modern interface) and ``scenes``.
"""

__all__ = ["__version__", "GAME_TITLE", "RULES_ORIGIN"]

__version__ = "1.10.0"
GAME_TITLE = "Starbound Horizons Remastered"
#: The original release these rules were copied from (saves of that version can be imported).
RULES_ORIGIN = "starbound-horizons 0.1.0"
