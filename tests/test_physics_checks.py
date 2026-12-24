"""Physical checks from SHR-023 that the other test files don't make directly: angular diameters seen from
Earth, the Moon's surface gravity from its GM and radius, and the orbital angular momentum of a coasting ship."""

from __future__ import annotations

import math

import pytest

from starbound_remastered.sim.sol.bodies import BY_ID
from starbound_remastered.sim.sol.flight import Controls6
from starbound_remastered.sim.sol.system import gravity, sunlit_fraction
from starbound_remastered.sim.world import SpaceWorld

DT = 1 / 60
SOL_DATE = 1798372800.0  # 2026-12-27


def _sub(a, b):  # type: ignore[no-untyped-def]
    return tuple(a[i] - b[i] for i in range(3))


def _len(v) -> float:  # type: ignore[no-untyped-def]
    return math.sqrt(sum(x * x for x in v))


def _cross(a, b):  # type: ignore[no-untyped-def]
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


@pytest.fixture
def world() -> SpaceWorld:
    w = SpaceWorld(seed=3)
    w.enter_sol(now=SOL_DATE)
    return w


def angular_diameter_deg(radius: float, distance: float) -> float:
    return math.degrees(2.0 * math.asin(radius / distance))


def test_the_sun_and_moon_are_half_a_degree_across_from_earth(world: SpaceWorld) -> None:
    s = world.sol
    earth, moon, sun = (s.snapshot[k].pos for k in ("earth", "moon", "sun"))
    # Late December, a week before perihelion: the Sun at its largest, 32.5 arcminutes.
    sun_deg = angular_diameter_deg(BY_ID["sun"].radius, _len(_sub(sun, earth)))
    assert 0.538 < sun_deg < 0.545
    # The Moon between apogee (29.4') and perigee (33.5').
    moon_deg = angular_diameter_deg(BY_ID["moon"].radius, _len(_sub(moon, earth)))
    assert 0.488 < moon_deg < 0.560
    # From Mars the Sun is smaller by Mars's distance in AU.
    mars = s.snapshot["mars"].pos
    ratio = _len(_sub(sun, mars)) / _len(_sub(sun, earth))
    assert angular_diameter_deg(BY_ID["sun"].radius, _len(_sub(sun, mars))) == pytest.approx(sun_deg / ratio, rel=1e-3)


def test_eclipse_geometry_uses_the_true_discs(world: SpaceWorld) -> None:
    """Standing in the Moon's shadow cone: a total eclipse where the Moon's disc covers the Sun's, partial
    where it is smaller (an annular one), daylight off the line."""
    s = world.sol
    places = s.places()
    sun, moon = places["sun"][0], places["moon"][0]
    to_sun = _sub(sun, moon)
    u = tuple(x / _len(to_sun) for x in to_sun)
    # The umbra's length: where the two discs are exactly the same size.
    umbra = BY_ID["moon"].radius * _len(to_sun) / (BY_ID["sun"].radius - BY_ID["moon"].radius)
    inside = tuple(moon[i] - u[i] * umbra * 0.9 for i in range(3))
    beyond = tuple(moon[i] - u[i] * umbra * 1.3 for i in range(3))
    off = tuple(inside[i] + (1.0e7 if i == 2 else 0.0) for i in range(3))
    assert sunlit_fraction(inside, places, ("moon",)) == pytest.approx(0.0, abs=1e-6)
    assert 0.0 < sunlit_fraction(beyond, places, ("moon",)) < 0.5  # annular: a ring of Sun around the Moon
    assert sunlit_fraction(off, places, ("moon",)) == pytest.approx(1.0)


def test_the_moons_surface_gravity_is_a_sixth_of_earths(world: SpaceWorld) -> None:
    s = world.sol
    places = s.places()
    moon = places["moon"][0]
    b = BY_ID["moon"]
    assert b.gm / b.radius ** 2 == pytest.approx(b.gravity, rel=0.01) == pytest.approx(1.62, rel=0.01)
    for direction in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (-1, 0, 0)):
        surface = tuple(moon[i] + direction[i] * b.radius for i in range(3))
        # What a walker feels: the field relative to the Moon's own free fall (tides from Earth and Sun are
        # under a part in 10^5 of it).
        felt = _sub(gravity(surface, places), gravity(moon, places))
        assert _len(felt) == pytest.approx(1.625, rel=0.005)
        assert _len(felt) / 9.80665 == pytest.approx(1 / 6.03, rel=0.01)


def test_a_coasting_orbit_keeps_its_angular_momentum(world: SpaceWorld) -> None:
    s = world.sol
    s.target = "moon"
    assert s.engage_warp(world) == ""
    for _ in range(int(120 / DT)):
        s.step(world, Controls6(), DT)
        if s.trip is None:
            break
    assert s.trip is None and s.reference == "moon"

    def h():  # type: ignore[no-untyped-def]
        rel, vel = s.relative("moon")
        return _cross(rel, vel)

    h0 = h()
    s.set_warp(2)  # 10x, still full physics
    for _ in range(int(60 / DT)):  # ten minutes of a two-hour orbit
        s.step(world, Controls6(), DT)
    h1 = h()
    assert _len(_sub(h1, h0)) / _len(h0) < 1e-4  # only the Earth's and Sun's tides change it
