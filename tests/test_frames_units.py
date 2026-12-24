"""Lunar Frontier, Phase 1: units, high-precision positions, the floating origin and the infinite projection
(docs/lunar-frontier.md)."""

from __future__ import annotations

import math

import pytest

from starbound_remastered.core import units
from starbound_remastered.gfx import mathx
from starbound_remastered.sim.frames import CELL, FloatingOrigin, GalacticPosition, resolution_at


def test_unit_definitions() -> None:
    assert units.AU == 149_597_870_700.0
    assert units.PARSEC / units.LIGHT_YEAR == pytest.approx(3.261_563_777, rel=1e-9)
    assert units.PARSEC / units.AU == pytest.approx(206_264.806_247, rel=1e-10)
    assert units.SOLAR_CONSTANT == pytest.approx(1361.0, abs=1.0)
    assert units.SOLAR_MASS == pytest.approx(1.988_4e30, rel=1e-3)
    assert units.light_time(units.AU) == pytest.approx(499.0, abs=0.1)


@pytest.mark.parametrize("unit", ["m", "km", "AU", "ly", "pc"])
def test_unit_round_trip(unit: str) -> None:
    assert units.from_metres(units.to_metres(3.25, unit), unit) == pytest.approx(3.25, rel=1e-15)


def test_distance_formatting_picks_the_navigators_unit() -> None:
    assert units.distance(950.0) == "950 m"
    assert units.distance(384_400_000.0) == "384,400 km"
    assert units.distance(5.2 * units.AU) == "5.20 AU"
    assert units.distance(4.2465 * units.LIGHT_YEAR) == "4.25 ly"
    assert units.distance(8.2 * units.PARSEC * 1000) == "8.2 kpc"
    with pytest.raises(ValueError):
        units.to_metres(1.0, "furlong")


def test_galactic_offsets_are_exact_far_from_the_origin() -> None:
    # Two points 1 m apart, 26,000 ly from the universe's origin: plain float64 can't tell them apart.
    far = 26_000 * units.LIGHT_YEAR
    assert resolution_at(far) > 1.0  # float64 alone cannot hold a metre there
    a = GalacticPosition.from_metres(far, 0.0)
    b = a.moved((1.0, 0.25, -0.5))
    d = a.offset_to(b)
    assert d == pytest.approx((1.0, 0.25, -0.5), abs=1e-6)
    assert all(0.0 <= x < CELL for x in b.local)


def test_positions_normalise_and_survive_json() -> None:
    p = GalacticPosition.at((3, -2, 0), (-5.0, 2.5 * CELL, 10.0))
    assert p.cell == (2, 0, 0) and p.local[0] == pytest.approx(CELL - 5.0) and p.local[1] == pytest.approx(0.5 * CELL)
    assert GalacticPosition.from_json(p.to_json()) == p
    with pytest.raises(ValueError):
        GalacticPosition.at((0, 0, 0), (math.inf, 0.0, 0.0))


def test_floating_origin_rebases_without_moving_anything() -> None:
    origin = FloatingOrigin(GalacticPosition.from_metres(4.0 * units.LIGHT_YEAR, 0.0), rebase_distance=1e6)
    ship = (2.0e6, -3.0, 1.0)
    rock = (2.0e6 + 40.0, 5.0, 0.0)
    ship_abs, rock_abs = origin.to_galactic(ship), origin.to_galactic(rock)
    shift = origin.rebase(ship)
    assert origin.rebases == 1 and shift == ship
    ship2, rock2 = FloatingOrigin.shift(ship, shift), FloatingOrigin.shift(rock, shift)
    assert ship2 == (0.0, 0.0, 0.0)
    assert origin.to_galactic(rock2).offset_to(rock_abs) == pytest.approx((0.0, 0.0, 0.0), abs=1e-6)
    assert ship_abs.offset_to(origin.origin) == pytest.approx((0.0, 0.0, 0.0), abs=1e-6)
    assert origin.rebase((10.0, 0.0, 0.0)) == (0.0, 0.0, 0.0)  # near the origin: no rebase


def _depth(proj: tuple, distance: float) -> float:
    """Reversed-Z depth (gfx.depth.gpu's conversion) of a point ``distance`` in front of the camera."""
    m = list(proj)
    for col in range(4):
        m[col * 4 + 2] = 0.5 * (proj[col * 4 + 3] - proj[col * 4 + 2])
    z, w = m[10] * -distance + m[14], m[11] * -distance + m[15]
    return z / w


def test_infinite_projection_stores_near_over_distance() -> None:
    proj = mathx.perspective(math.radians(60), 16 / 9, 0.5, math.inf)
    for d in (0.5, 10.0, 384_400_000.0, units.AU, units.LIGHT_YEAR):
        assert _depth(proj, d) == pytest.approx(0.5 / d, rel=1e-12)
    # The finite projection is unchanged.
    finite = mathx.perspective(math.radians(60), 16 / 9, 0.5, 60000.0)
    assert _depth(finite, 60000.0) == pytest.approx(0.0, abs=1e-9)
