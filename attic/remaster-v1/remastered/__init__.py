"""Starbound Horizons Remastered: the original game's simulation, drawn in 3D with ModernGL.

The 2D game in ``starbound_horizons`` is left untouched and still launches on its own
(``python -m starbound_horizons``). This package reuses its simulation (``sim/``), content,
audio, saves and menus, and replaces only the window, the flight view and the camera.
"""

__all__ = ["REMASTER_TITLE", "__version__"]

__version__ = "0.1.0"
REMASTER_TITLE = "Starbound Horizons Remastered"
