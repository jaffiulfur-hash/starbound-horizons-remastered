"""High-precision positions for a real-scale universe, and the floating origin.

A 64-bit float has 53 bits of mantissa: at 1e20 m (across the galaxy) it resolves only ~16 km, and even
at the edge of a star system (1e13 m) about 2 mm. So:

* **Stored positions** are :class:`GalacticPosition`: an integer cell (Python ints are exact at any size)
  and a float offset in metres inside the cell. Cells are ``CELL`` = 2^40 m (~7.35 AU) on a side, so the
  offset always resolves better than 0.2 mm.
* **The active simulation** (the ship, whatever is near it) works in plain float64 metres relative to a
  :class:`FloatingOrigin`. When the focus drifts more than ``REBASE_DISTANCE`` from the origin, the origin
  moves to it and every active position shifts by the same exact amount, so nothing jumps and precision
  near the player stays at sub-micrometre level.
* **Rendering** is camera-relative already (``gfx.camera.FrameView.rel``): the GPU only ever sees
  float32 offsets from the eye, and reversed-Z depth (``gfx.depth``) with an infinite far plane keeps
  depth precision constant from 0.5 m to the stars.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

CELL_BITS = 40
CELL = float(1 << CELL_BITS)  # metres per cell edge (1.0995e12 m)
REBASE_DISTANCE = 1.0e8  # metres: the floating origin follows the focus beyond this (float64 keeps ~15 nm here)

Vec3 = tuple[float, float, float]


@dataclass(frozen=True)
class GalacticPosition:
    """A position anywhere in the universe: ``cell * CELL + local`` metres on each axis, with ``local``
    kept in [0, CELL). Build with :meth:`at` (normalises); compare with :meth:`offset_to`."""

    cell: tuple[int, int, int]
    local: Vec3

    @staticmethod
    def at(cell: tuple[int, int, int], local: Vec3) -> "GalacticPosition":
        out_cell = []
        out_local = []
        for c, x in zip(cell, local):
            if not math.isfinite(x):
                raise ValueError("position must be finite")
            k = math.floor(x / CELL)
            out_cell.append(int(c) + k)
            out_local.append(x - k * CELL)
        return GalacticPosition((out_cell[0], out_cell[1], out_cell[2]),
                                (out_local[0], out_local[1], out_local[2]))

    @staticmethod
    def from_metres(x: float, y: float, z: float = 0.0) -> "GalacticPosition":
        return GalacticPosition.at((0, 0, 0), (x, y, z))

    @staticmethod
    def from_absolute(x: float, y: float, z: float = 0.0) -> "GalacticPosition":
        """The exact galactic position of a plain float64 position in metres from the universe's origin
        (how the generators and the galaxy-scale code store places: quantised at their float's resolution,
        but converted here without any further rounding)."""
        return GalacticPosition.at((0, 0, 0), (x, y, z))

    def absolute(self) -> Vec3:
        """Metres from the universe's origin, as float64 (rounded to the float's resolution there)."""
        return tuple(c * CELL + loc for c, loc in zip(self.cell, self.local))  # type: ignore[return-value]

    def moved(self, d: Vec3) -> "GalacticPosition":
        """This position moved by ``d`` metres."""
        return GalacticPosition.at(self.cell, (self.local[0] + d[0], self.local[1] + d[1], self.local[2] + d[2]))

    def offset_to(self, other: "GalacticPosition") -> Vec3:
        """``other - self`` in metres: the cell difference is exact (integers), so the result is as precise as
        its own size allows, however far both lie from the universe's origin."""
        return tuple((o_c - s_c) * CELL + (o_l - s_l)  # type: ignore[return-value]
                     for s_c, s_l, o_c, o_l in zip(self.cell, self.local, other.cell, other.local))

    def distance_to(self, other: "GalacticPosition") -> float:
        d = self.offset_to(other)
        return math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])

    def to_json(self) -> dict:
        return {"cell": list(self.cell), "local": list(self.local)}

    @staticmethod
    def from_json(data: dict) -> "GalacticPosition":
        cell = data["cell"]
        local = data["local"]
        if len(cell) != 3 or len(local) != 3:
            raise ValueError("a position needs three cell and three local components")
        return GalacticPosition.at((int(cell[0]), int(cell[1]), int(cell[2])),
                                   (float(local[0]), float(local[1]), float(local[2])))


class FloatingOrigin:
    """The origin of the active simulation's float64 coordinates."""

    def __init__(self, origin: GalacticPosition | None = None, rebase_distance: float = REBASE_DISTANCE) -> None:
        self.origin = origin or GalacticPosition.from_metres(0.0, 0.0, 0.0)
        self.rebase_distance = rebase_distance
        self.rebases = 0

    def to_local(self, p: GalacticPosition) -> Vec3:
        """``p`` in metres from the origin."""
        return self.origin.offset_to(p)

    def to_galactic(self, local: Vec3) -> GalacticPosition:
        return self.origin.moved(local)

    def local_xy(self, x: float, y: float) -> tuple[float, float]:
        """An absolute (galaxy-scale) plane position, in local metres: exact, so a place stored once maps to
        the same local point whatever the origin."""
        d = self.origin.offset_to(GalacticPosition.from_absolute(x, y))
        return d[0], d[1]

    def absolute_xy(self, x: float, y: float) -> tuple[float, float]:
        """A local plane position as absolute (galaxy-scale) metres."""
        a = self.origin.moved((x, y, 0.0)).absolute()
        return a[0], a[1]

    def rebase(self, focus_local: Vec3) -> Vec3:
        """Move the origin to the focus if it has drifted past ``rebase_distance``. Returns the shift (metres)
        to subtract from every active position: (0, 0, 0) when nothing moved."""
        d2 = focus_local[0] ** 2 + focus_local[1] ** 2 + focus_local[2] ** 2
        if d2 <= self.rebase_distance ** 2:
            return (0.0, 0.0, 0.0)
        self.origin = self.origin.moved(focus_local)
        self.rebases += 1
        return focus_local

    @staticmethod
    def shift(p: Vec3, shift: Vec3) -> Vec3:
        return (p[0] - shift[0], p[1] - shift[1], p[2] - shift[2])


def resolution_at(metres: float) -> float:
    """The smallest step a float64 can represent near ``metres`` (its ULP)."""
    return math.ulp(abs(metres)) if metres else math.ulp(0.0)
