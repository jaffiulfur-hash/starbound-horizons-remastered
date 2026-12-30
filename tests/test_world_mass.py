"""Every world has a mass: from its surface gravity and radius, the same numbers that give its pull."""

from __future__ import annotations

import pytest

from starbound_remastered.core.units import EARTH_MASS, G, G0
from starbound_remastered.sim import scale
from starbound_remastered.sim.planet import system as planet_system
from starbound_remastered.sim.sol.bodies import BY_ID
from starbound_remastered.sim.world import SpaceWorld


def test_mass_follows_from_gravity_and_radius() -> None:
    assert scale.body_mass(1.0, 6.371e6) == pytest.approx(EARTH_MASS, rel=0.003)  # an Earth weighs an Earth
    assert scale.body_mass(0.0, 6.371e6) == 0.0
    assert scale.body_mass(2.0, 1.0e7) * G == pytest.approx(scale.body_gm(2.0, 1.0e7))
    assert BY_ID["earth"].mass == pytest.approx(EARTH_MASS, rel=0.001)


@pytest.mark.parametrize("earths, text", [(1.0, "1.00 Earth mass"), (0.82, "0.82 Earth masses"),
                                          (317.8, "318 Earth masses"), (14.54, "14.5 Earth masses"),
                                          (0.0123, "0.012 Earth masses"), (2500.0, "2,500 Earth masses")])
def test_mass_label(earths: float, text: str) -> None:
    assert scale.mass_label(earths * EARTH_MASS) == text


def test_readings_and_six_axis_bodies_agree_on_a_worlds_mass() -> None:
    world = SpaceWorld(seed=4242)
    contents = world.system_contents(world.home)
    planet_system.register_system(world.home, contents)
    checked = 0
    for planet in contents.planets:
        if planet.profile is None:
            continue
        reading = world.find_world(planet.id)
        assert reading is not None and reading.mass > 0
        assert reading.mass == pytest.approx(planet.profile.gravity * G0 * planet.radius ** 2 / G)
        body = BY_ID[planet_system.gx(planet.id)]
        assert body.mass == pytest.approx(reading.mass, rel=1e-6)
        assert dict(body.facts)["Mass"] == scale.mass_label(reading.mass)
        checked += 1
    assert checked
