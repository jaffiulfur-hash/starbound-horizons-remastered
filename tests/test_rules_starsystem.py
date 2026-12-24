"""SH-005 star systems: orbits, planets, moons, belts, stations and their integration with the world."""

import math

import pytest
from pygame.math import Vector2

from starbound_remastered.sim.ship import ShipControls
from starbound_remastered.sim.universe import Universe, find_home_system, generate_sector
from starbound_remastered.core.units import AU
from starbound_remastered.sim import scale
from starbound_remastered.sim.universe.starsystem import (
    INNER_CLEARANCE,
    PLANET_COUNT,
    SIZE_CLASSES,
    STATION_KINDS,
    SYSTEM_ORBIT_LIMIT,
    Orbit,
    Station,
    _generate_legacy,
    _legacy_star_radius,
    contents_of,
    generate_contents,
)
from starbound_remastered.sim.universe.generator import SYSTEM_SPACING
from starbound_remastered.sim.world import SpaceWorld


def sample_systems(seed=1234, span=8):
    galaxy = Universe(seed).galaxy(0)
    return [s for x in range(-span, span) for y in range(-span, span) for s in generate_sector(galaxy, x, y).systems]


SYSTEMS = sample_systems()


def summary(contents):
    return (
        [(p.id, p.name, p.radius, p.orbit, p.size_class, [(m.id, m.radius, m.orbit) for m in p.moons])
         for p in contents.planets],
        [(b.id, b.inner, b.outer, [(r.orbit, r.radius, r.seed) for r in b.rocks]) for b in contents.belts],
        [(s.id, s.name, s.kind, s.orbit, s.parent.id if s.parent else None) for s in contents.stations],
    )


# --- Orbits -------------------------------------------------------------------------------


def test_orbit_position_and_velocity():
    orbit = Orbit(radius=200, period=100, phase=0.5)
    for t in (0, 13.3, 250):
        assert orbit.offset_at(t).length() == pytest.approx(200)
        h = 1e-4
        numeric = (orbit.offset_at(t + h) - orbit.offset_at(t - h)) / (2 * h)
        assert (numeric - orbit.velocity_at(t)).length() < 1e-3
    assert orbit.offset_at(100) == orbit.offset_at(0)  # one full period
    assert orbit.speed == pytest.approx(2 * math.pi * 200 / 100)
    # A negative period means the opposite direction.
    assert Orbit(200, -100, 0.0).velocity_at(0) == -Orbit(200, 100, 0.0).velocity_at(0)


def test_moon_position_is_relative_to_planet():
    system = next(s for s in SYSTEMS if any(p.moons for p in contents_of(s).planets))
    planet = next(p for p in contents_of(system).planets if p.moons)
    moon = planet.moons[0]
    for t in (0.0, 42.0):
        offset = moon.position(system.pos, t) - planet.position(system.pos, t)
        assert offset.length() == pytest.approx(moon.orbit.radius)
        assert moon.velocity(t) == planet.velocity(t) + moon.orbit.velocity_at(t)


# --- Generation ------------------------------------------------------------------------------


def test_contents_are_deterministic_and_cached():
    system = SYSTEMS[0]
    assert summary(generate_contents(system)) == summary(generate_contents(system))
    assert contents_of(system) is contents_of(system)
    regenerated = next(s for s in sample_systems() if s.id == system.id)
    assert summary(contents_of(regenerated)) == summary(contents_of(system))


def test_layout_invariants_hold_across_many_systems():
    """The compressed layout the real one is converted from (its draws decide every id, name and profile)."""
    assert len(SYSTEMS) > 100
    kinds, sizes, belts, stations_on_planets, stations_on_star = set(), set(), 0, 0, 0
    for system in SYSTEMS:
        c = _generate_legacy(system)
        star_r = _legacy_star_radius(system.star)
        lo, hi = PLANET_COUNT[system.star.star_class]
        assert len(c.planets) <= hi
        assert c.extent <= SYSTEM_ORBIT_LIMIT
        assert c.extent < SYSTEM_SPACING / 2  # neighbouring systems can never overlap
        radii = [p.orbit.radius for p in c.planets]
        assert radii == sorted(radii)
        periods = [abs(p.orbit.period) for p in c.planets]
        assert periods == sorted(periods)  # Kepler: further out is slower
        for i, planet in enumerate(c.planets):
            sizes.add(planet.size_class)
            rmin, rmax, max_moons = SIZE_CLASSES[planet.size_class]
            assert rmin <= planet.radius <= rmax and len(planet.moons) <= max_moons
            assert planet.orbit.radius - planet.influence >= star_r + INNER_CLEARANCE - 1e-6
            if i:
                prev = c.planets[i - 1]
                assert prev.orbit.radius + prev.influence + 40 <= planet.orbit.radius - planet.influence
            edges = [planet.radius]
            for moon in planet.moons:
                assert moon.orbit.radius - moon.radius >= edges[-1]  # moons are radially separated
                edges.append(moon.orbit.radius + moon.radius)
            assert edges[-1] < planet.influence
        for belt in c.belts:
            belts += 1
            assert belt.rocks and belt.inner < belt.outer
            for planet in c.planets:
                gap_out = belt.inner - (planet.orbit.radius + planet.influence)
                gap_in = (planet.orbit.radius - planet.influence) - belt.outer
                assert gap_out >= 0 or gap_in >= 0
            for rock in belt.rocks:
                assert belt.inner <= rock.orbit.radius - rock.radius
                assert rock.orbit.radius + rock.radius <= belt.outer
        for station in c.stations:
            kinds.add(station.kind)
            if station.parent is None:
                stations_on_star += 1
                for planet in c.planets:
                    assert abs(station.orbit.radius - planet.orbit.radius) >= planet.influence + station.radius
                for belt in c.belts:
                    assert not (belt.inner - station.radius < station.orbit.radius < belt.outer + station.radius)
            else:
                stations_on_planets += 1
                assert station.orbit.radius - station.radius > station.parent.moon_extent - 6
                assert station.orbit.radius + station.radius <= station.parent.influence
    assert sizes == set(SIZE_CLASSES)
    assert kinds == set(STATION_KINDS)
    assert belts > 10 and stations_on_planets > 5 and stations_on_star > 5


def _hill(a, gm_body, gm_star):
    return a * (gm_body / (3 * gm_star)) ** (1 / 3)


def test_real_scale_layout_is_physical():
    """Real sizes for every class, Kepler periods, moons inside their planet's Hill sphere, stations in low
    orbit clear of the moons, belts holding their rocks, and systems far smaller than the gaps between them."""
    classes = set()
    for system in SYSTEMS:
        c = contents_of(system)
        gm_star = scale.star_gm(system.star.star_class)
        lo, hi = scale.STAR_RADIUS_RSUN[system.star.star_class]
        assert lo * scale.SOLAR_RADIUS - 1 <= system.star.radius <= hi * scale.SOLAR_RADIUS + 1
        assert c.extent < 200 * AU < scale.sector_offset(SYSTEM_SPACING) / 2
        for planet in c.planets:
            classes.add(planet.size_class)
            rlo, rhi = scale.PLANET_RADIUS_M[planet.size_class]
            assert rlo <= planet.radius <= rhi
            a = planet.orbit.radius
            assert abs(planet.orbit.period) == pytest.approx(2 * math.pi * math.sqrt(a ** 3 / gm_star))
            assert a > 5 * system.star.radius
            hill = _hill(a, planet.gm, gm_star)
            edge = planet.radius
            for moon in planet.moons:
                assert moon.radius <= scale.MOON_MAX_SHARE * planet.radius + 1
                assert moon.orbit.radius - moon.radius > edge
                assert moon.orbit.radius < 0.5 * hill
                assert abs(moon.orbit.period) == pytest.approx(
                    2 * math.pi * math.sqrt(moon.orbit.radius ** 3 / planet.gm))
                edge = moon.orbit.radius + moon.radius
        radii = [p.orbit.radius for p in c.planets]
        assert radii == sorted(radii)
        for belt in c.belts:
            for rock in belt.rocks:
                assert belt.inner <= rock.orbit.radius <= belt.outer
        for station in c.stations:
            assert station.radius == scale.STATION_RADIUS
            host = station.parent
            if host is not None:
                altitude = station.orbit.radius - host.radius
                assert scale.STATION_ALTITUDE[0] - 1 <= altitude <= scale.STATION_ALTITUDE[1] + 1
                if host.moons:
                    inner = host.moons[0]
                    assert station.orbit.radius + station.radius < inner.orbit.radius - inner.radius
            else:
                for planet in c.planets:
                    gap = abs(station.orbit.radius - planet.orbit.radius)
                    assert gap > _hill(planet.orbit.radius, planet.gm, gm_star)
    assert classes == set(SIZE_CLASSES)


def test_planet_and_moon_names():
    system = next(s for s in SYSTEMS if len(contents_of(s).planets) >= 3)
    planets = contents_of(system).planets
    assert [p.name for p in planets[:3]] == [f"{system.name} {n}" for n in ("I", "II", "III")]
    for planet in planets:
        for i, moon in enumerate(planet.moons):
            assert moon.name == planet.name + "abcd"[i]


def test_home_system_has_a_station():
    for seed in (1, 2, 3, 4, 5, 1234):
        home = find_home_system(Universe(seed))
        assert contents_of(home).stations


# --- World integration ------------------------------------------------------------------------


def test_ship_starts_next_to_home_station_moving_with_it():
    world = SpaceWorld(seed=1234)
    station = world.home_station
    assert isinstance(station, Station)
    pos = station.position(world.home_pos, 0.0)
    assert 0 < world.ship.pos.distance_to(pos) - station.radius <= 60
    assert world.ship.vel == station.velocity(0.0)


def test_planets_move_and_ship_collides_with_a_moving_planet():
    world = SpaceWorld(seed=1234)
    system = next(s for s in world.nearby_systems() if s.id == world.home.id)  # the local copy
    planet = contents_of(system).planets[0]
    p0 = planet.position(system.pos, world.elapsed)
    later = planet.position(system.pos, world.elapsed + 10)
    assert p0.distance_to(later) > 1  # it orbits
    # Park the ship right in front of the planet's path, at rest.
    t = world.elapsed + 1 / 60
    ahead = planet.velocity(t).normalize()
    world.ship.pos = planet.position(system.pos, t) + ahead * (planet.radius + world.ship.spec.radius - 1)
    world.ship.vel = Vector2()
    events = world.step(ShipControls(), 1 / 60)
    assert events or world.ship.vel.length() > 0
    assert world.ship.pos.distance_to(planet.position(system.pos, world.elapsed)) >= \
        planet.radius + world.ship.spec.radius - 0.1


def test_ship_collides_with_belt_rock():
    world = SpaceWorld(seed=1234)
    system, belt = next((s, contents_of(s).belts[0]) for s in world.nearby_systems() if contents_of(s).belts)
    rock = belt.rocks[0]
    t = world.elapsed + 1 / 60
    pos = rock.position(system.pos, t)
    away = (pos - system.pos).normalize()
    world.ship.pos = pos + away * (rock.radius + world.ship.spec.radius - 1)
    world.ship.vel = -away * 50
    world.step(ShipControls(), 1 / 60)
    assert world.ship.pos.distance_to(rock.position(system.pos, world.elapsed)) >= \
        rock.radius + world.ship.spec.radius - 0.1


def test_render_time_interpolates_between_steps():
    world = SpaceWorld(seed=1)
    world.step(ShipControls(), 1 / 60)
    assert world.render_time(1.0) == pytest.approx(world.elapsed)
    assert world.render_time(0.0) == pytest.approx(world.elapsed - 1 / 60)
