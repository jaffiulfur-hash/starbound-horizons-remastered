"""Eclipses on any body: which bodies' shadows touch which (``sim.sol.system.shadow_casters``). The six-axis
view draws those shadows on planets and moons; it used to know only the Earth and the Moon."""

from __future__ import annotations

from starbound_remastered.core.units import AU, SOLAR_RADIUS
from starbound_remastered.sim.planet import system as planet_system
from starbound_remastered.sim.sol.bodies import BY_ID
from starbound_remastered.sim.sol.system import family, shadow_casters
from starbound_remastered.sim.world import SpaceWorld

ZERO = (0.0, 0.0, 0.0)
SUN = ZERO
MOON_ORBIT = 384_400e3


def places(moon: tuple[float, float, float]) -> dict:
    """The Earth 1 AU from the Sun on +x, the Moon at ``moon`` from the Earth."""
    return {"sun": (ZERO, ZERO), "earth": ((AU, 0.0, 0.0), ZERO), "moon": ((AU + moon[0], moon[1], moon[2]), ZERO)}


def casters(body: str, where: dict) -> list[str]:
    return shadow_casters(body, where, SUN, SOLAR_RADIUS)


def test_families_are_planet_moons_and_sisters_never_stars() -> None:
    assert family("earth") == ("moon",) and family("moon") == ("earth",)
    assert family("mars") == ()  # no moons in the game: nothing can eclipse it
    assert "sun" not in family("earth") and all(not BY_ID[k].stellar for k in family("sun"))


def test_a_solar_eclipse_a_lunar_eclipse_and_neither() -> None:
    new_moon = places((-MOON_ORBIT, 0.0, 0.0))  # between the Earth and the Sun
    assert casters("earth", new_moon) == ["moon"] and casters("moon", new_moon) == []
    full_moon = places((MOON_ORBIT, 0.0, 0.0))  # behind the Earth
    assert casters("moon", full_moon) == ["earth"] and casters("earth", full_moon) == []
    quarter = places((0.0, MOON_ORBIT, 0.0))  # off to the side
    assert casters("earth", quarter) == [] and casters("moon", quarter) == []
    # A new moon five degrees above the line (most months): its shadow passes over the Earth's pole.
    high = places((-MOON_ORBIT * 0.996, 0.0, MOON_ORBIT * 0.087))
    assert casters("earth", high) == []
    # A grazing one: the umbra misses but the penumbra still touches.
    graze = places((-MOON_ORBIT, 0.0, BY_ID["earth"].radius + BY_ID["moon"].radius + 1.0e6))
    assert casters("earth", graze) == ["moon"]
    assert shadow_casters("earth", graze, SUN, 1.0) == []  # a point-like star has no penumbra to reach it


def test_a_body_missing_from_the_frame_casts_nothing() -> None:
    where = places((-MOON_ORBIT, 0.0, 0.0))
    del where["moon"]
    assert casters("earth", where) == [] and casters("moon", where) == []


def test_a_procedural_giant_eclipses_its_moons_and_they_it() -> None:
    for seed in range(1, 80):
        world = SpaceWorld(seed=seed)
        contents = world.system_contents(world.home)
        giant = next((p for p in contents.planets if p.profile is not None
                      and len([m for m in p.moons if m.profile is not None]) >= 2), None)
        if giant is not None:
            break
    else:
        raise AssertionError("no planet with two moons in any home system tried")
    sid = planet_system.register_system(world.home, contents)
    gid = planet_system.gx(giant.id)
    moons = [planet_system.gx(m.id) for m in giant.moons if m.profile is not None]
    assert set(family(gid)) == set(moons)
    assert set(family(moons[0])) == {gid, *moons[1:]}  # its planet and its sisters
    star_id = planet_system.REGISTRY[sid].star
    star = BY_ID[star_id]
    # Line the first moon up behind its planet, and the second in front of it, as seen from the star.
    d = 3.0e11
    r0, r1 = giant.radius * 6.0, giant.radius * 4.0
    where = {star_id: (ZERO, ZERO), gid: ((d, 0.0, 0.0), ZERO), moons[0]: ((d + r0, 0.0, 0.0), ZERO),
             moons[1]: ((d - r1, 0.0, 0.0), ZERO)}
    assert shadow_casters(moons[0], where, ZERO, star.radius) == [gid, moons[1]]  # the nearest the axis first
    assert shadow_casters(gid, where, ZERO, star.radius) == [moons[1]]
    assert shadow_casters(moons[1], where, ZERO, star.radius) == []
    assert shadow_casters(moons[0], where, ZERO, star.radius, limit=1) == [gid]
