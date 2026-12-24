"""The real Solar System (the Lunar Frontier, Phase 3): ephemeris, rotation, 6DOF flight, the warp drive,
landing, saves, and the intergalactic jump in and out. Headless; the GPU side is in the smoke stages."""

from __future__ import annotations

import math

import pytest

from starbound_remastered.core.units import AU
from starbound_remastered.sim.sol import ephemeris as E, geography
from starbound_remastered.sim.sol.bodies import BODIES, BY_ID
from starbound_remastered.sim.sol.flight import Controls6, Performance, Ship6, from_axes, qrotate
from starbound_remastered.sim.sol.session import (
    INTERGALACTIC_FUEL,
    GroundContact,
    JUMP_CHARGE,
    JumpOut,
    SolSession,
    Touchdown,
    WarpDropped,
)
from starbound_remastered.sim.world import SpaceWorld

DT = 1 / 60
SOL_DATE = 1798372800.0  # 2026-12-27 12:00 UTC


def _len(v) -> float:  # type: ignore[no-untyped-def]
    return math.sqrt(sum(x * x for x in v))


def _sub(a, b):  # type: ignore[no-untyped-def]
    return tuple(a[i] - b[i] for i in range(3))


def _angle(a, b) -> float:  # type: ignore[no-untyped-def]
    return math.degrees(math.acos(max(-1.0, min(1.0, sum(a[i] * b[i] for i in range(3)) / (_len(a) * _len(b))))))


def _lon(v) -> float:  # type: ignore[no-untyped-def]
    return math.degrees(math.atan2(v[1], v[0])) % 360.0


@pytest.fixture
def world() -> SpaceWorld:
    w = SpaceWorld(seed=4242)
    w.enter_sol(now=SOL_DATE)
    return w


# Ephemeris ------------------------------------------------------------------------------------------------------
def test_meeus_moon_example() -> None:
    # Meeus, Astronomical Algorithms, example 47.a: 1992 April 12, 0h TD. Geometric longitude of date 133.16726
    # (the book's 133.162655 includes nutation, +0.004610), latitude -3.229126, distance 368,409.7 km.
    t = (2448724.5 - E.JD_J2000) * 86400.0
    p = E.moon_geocentric(t)
    of_date = _lon(p) + 5029.0966 * (t / E.CENTURY) / 3600.0  # the series is precessed to J2000: back to date
    assert of_date == pytest.approx(133.16726, abs=0.01)
    assert math.degrees(math.asin(p[2] / _len(p))) == pytest.approx(-3.229126, abs=0.01)
    assert _len(p) / 1000 == pytest.approx(368409.7, abs=60.0)  # the truncated series: tens of km


def test_earth_at_j2000() -> None:
    e = E.states(0.0)["earth"].pos
    assert e[0] / AU == pytest.approx(-0.1771, abs=0.001)
    assert e[1] / AU == pytest.approx(0.9672, abs=0.001)
    assert abs(e[2]) / AU < 1e-4


def test_eclipses_and_opposition_dates() -> None:
    # The total solar eclipse of 2024 April 8 (greatest at 18:17 UTC): Sun and Moon within a disc of each other.
    st = E.states(E.from_utc(2024, 4, 8, 18, 17))
    e = st["earth"].pos
    assert _angle(_sub(st["moon"].pos, e), _sub(st["sun"].pos, e)) < 0.6
    # The total lunar eclipse of 2025 March 14 (06:58 UTC): the Moon in the Earth's shadow, opposite the Sun.
    st = E.states(E.from_utc(2025, 3, 14, 6, 58))
    e = st["earth"].pos
    assert _angle(_sub(st["moon"].pos, e), e) < 0.6
    # Mars at opposition on 2025 January 16: opposite the Sun in ecliptic longitude.
    st = E.states(E.from_utc(2025, 1, 16, 2, 38))
    e = st["earth"].pos
    diff = (_lon(_sub(st["mars"].pos, e)) - _lon(_sub(st["sun"].pos, e))) % 360.0
    assert diff == pytest.approx(180.0, abs=1.0)


def test_orbital_periods() -> None:
    expected = {"mercury": 87.97, "venus": 224.70, "earth": 365.26, "mars": 686.98, "jupiter": 4332.6,
                "saturn": 10759, "uranus": 30685, "neptune": 60190, "pluto": 90560}
    for body_id, days in expected.items():
        assert BY_ID[body_id].orbital_period_days == pytest.approx(days, rel=0.01), body_id


def test_rotation_earth_and_moon() -> None:
    # The Earth's pole is tilted 23.44 degrees to the ecliptic; at 12:00 UTC on the 2026 March equinox the Sun
    # stands over the equator near the prime meridian (east of it by the equation of time, about 2 degrees).
    t = E.from_utc(2026, 3, 20, 12, 0)
    axes = E.orientation(BY_ID["earth"], t)
    assert math.degrees(math.acos(axes[2][2])) == pytest.approx(23.44, abs=0.02)
    b = E.to_body(axes, tuple(-x for x in E.states(t)["earth"].pos))
    assert math.degrees(math.atan2(b[1], b[0])) == pytest.approx(1.9, abs=1.0)
    assert math.degrees(math.asin(b[2] / _len(b))) == pytest.approx(0.0, abs=0.5)
    # The Moon is locked: the Earth stays within libration (under 8 degrees) of its sub-Earth point, all month.
    for day in range(0, 30, 3):
        t = E.from_utc(2026, 6, 1) + day * 86400.0
        st = E.states(t)
        b = E.to_body(E.orientation(BY_ID["moon"], t), _sub(st["earth"].pos, st["moon"].pos))
        assert _angle(b, (1.0, 0.0, 0.0)) < 10.0


def test_rotation_rate_matches_the_day() -> None:
    for b in BODIES:
        if b.id == "sun" or b.field:  # an asteroid field's centre is a place: it doesn't turn
            continue
        day = 2 * math.pi / abs(b.rotation_rate) / 3600.0
        assert day == pytest.approx(abs(b.rotation_hours), rel=0.01), b.id


def test_utc_round_trip() -> None:
    t = E.from_utc(2026, 12, 22, 18, 30, 15)
    assert E.format_utc(t) == "2026-12-22 18:30:15 UTC"
    assert E.to_unix(E.from_unix(1798000000.0)) == pytest.approx(1798000000.0, abs=1e-6)


# Geography (Earth's map is the game's own outlines) ----------------------------------------------------------------
def test_earth_map_geography() -> None:
    assert 0.27 < geography.land_fraction() < 0.32  # the real Earth: 0.29
    land = {"paris": (2.35, 48.85), "nairobi": (36.8, -1.3), "sydney": (151.0, -33.9), "chicago": (-87.7, 41.9),
            "sao paulo": (-46.6, -23.5), "beijing": (116.4, 39.9), "antarctica": (0.0, -82.0)}
    sea = {"atlantic": (-40.0, 30.0), "pacific": (-150.0, 0.0), "mediterranean": (18.0, 35.0),
           "caspian": (50.5, 42.0), "hudson bay": (-85.0, 60.0), "lake michigan": (-87.0, 43.0)}
    for name, (lon, lat) in land.items():
        assert geography.is_land(lon, lat), name
    for name, (lon, lat) in sea.items():
        assert not geography.is_land(lon, lat), name


# Flight -------------------------------------------------------------------------------------------------------------
def test_free_rotation_conserves_energy_and_momentum() -> None:
    ship = Ship6(assist=False)
    ship.omega = (0.3, -0.2, 0.5)
    perf = Performance(10.0, 5.0, 2.0, (1.0, 1.0, 1.0), 100.0)
    from starbound_remastered.sim.sol.flight import INERTIA_SHAPE

    def invariants(s: Ship6) -> tuple[float, tuple[float, float, float]]:
        w = s.omega
        energy = sum(INERTIA_SHAPE[i] * w[i] * w[i] for i in range(3))
        momentum = qrotate(s.q, tuple(INERTIA_SHAPE[i] * w[i] for i in range(3)))  # world frame
        return energy, momentum

    e0, l0 = invariants(ship)
    for _ in range(600):
        ship.step(Controls6(), perf, lambda p, v: (0.0, 0.0, 0.0), DT)
    e1, l1 = invariants(ship)
    assert e1 == pytest.approx(e0, rel=1e-3)
    assert _len(_sub(l1, l0)) < 1e-3 * _len(l0)


def test_flight_assist_stops_the_spin() -> None:
    ship = Ship6(assist=True)
    ship.omega = (0.4, 0.3, -0.5)
    perf = Performance(10.0, 5.0, 2.0, (1.5, 1.0, 1.0), 100.0)
    for _ in range(600):
        ship.step(Controls6(), perf, lambda p, v: (0.0, 0.0, 0.0), DT)
    assert _len(ship.omega) < 1e-3


def test_low_orbit_is_stable_at_time_warp(world: SpaceWorld) -> None:
    s = world.sol
    e = s.snapshot["earth"]
    r = BY_ID["earth"].radius + 400_000.0
    v = math.sqrt(BY_ID["earth"].gm / r)
    s.ship.pos = s.ship.prev_pos = (e.pos[0] + r, e.pos[1], e.pos[2])
    s.ship.vel = (e.vel[0], e.vel[1] + v, e.vel[2])
    s.ship.q = s.ship.prev_q = from_axes((0.0, 1.0, 0.0), (1.0, 0.0, 0.0))
    s.target = "earth"
    s.step(world, Controls6(), DT)
    s.warp_index = 5  # 1000x: on rails
    o0 = s.orbit("earth")
    period = 2 * math.pi * math.sqrt(r ** 3 / BY_ID["earth"].gm)
    for _ in range(int(period / (1000 * DT)) + 1):
        s.step(world, Controls6(), DT)
    o1 = s.orbit("earth")
    assert abs(o1["periapsis"] - o0["periapsis"]) < 50.0
    assert abs(o1["apoapsis"] - o0["apoapsis"]) < 50.0


def test_warp_to_the_moon_drops_into_orbit(world: SpaceWorld) -> None:
    s = world.sol
    s.target = "moon"
    fuel = world.systems.fuel.value
    assert s.engage_warp(world) == ""
    dropped = []
    for _ in range(60 * 60):
        for ev in s.step(world, Controls6(), DT):
            if isinstance(ev, WarpDropped):
                dropped.append(ev)
        if s.trip is None and dropped:
            break
    assert dropped, "never dropped out of warp"
    o = s.orbit("moon")
    assert s.reference == "moon"
    assert o["e"] < 0.01
    assert world.systems.fuel.value < fuel


def _hover_over_moon(world: SpaceWorld, height: float) -> SolSession:
    s = world.sol
    s._prev_snap = None
    snap = s.snapshot
    moon = snap["moon"]
    sun = tuple(-x for x in moon.pos)
    up = tuple(x / _len(sun) for x in sun)
    b = BY_ID["moon"]
    rel = tuple(up[i] * b.radius for i in range(3))
    from starbound_remastered.sim.sol import landing, terrain

    ground = s.ground.radius(b, moon.axes, rel, terrain.FINEST)  # the Moon's terrain (Phase 4)
    r = ground + landing.PAD_DEPTH + height
    rel = tuple(up[i] * r for i in range(3))
    s.ship.pos = s.ship.prev_pos = tuple(moon.pos[i] + rel[i] for i in range(3))
    s.ship.vel = tuple(moon.vel[i] + E.surface_velocity(b, moon.axes, rel)[i] for i in range(3))
    s.ship.q = s.ship.prev_q = from_axes((0.0, 0.0, 1.0) if abs(up[2]) < 0.9 else (1.0, 0.0, 0.0), up)
    s.target = "moon"
    return s


def test_soft_landing_then_time_warp_then_liftoff(world: SpaceWorld) -> None:
    s = _hover_over_moon(world, 3.0)
    touch = []
    for _ in range(60 * 8):
        touch += [e for e in s.step(world, Controls6(), DT) if isinstance(e, Touchdown)]
        if s.landed is not None:
            break
    assert s.landed is not None and s.landed.body == "moon"
    assert world.systems.hull.value == pytest.approx(world.systems.hull.capacity)
    alt = s.altitude
    s.warp_index = 7  # 100,000x: a landed ship stays put while the Moon turns
    for _ in range(120):
        s.step(world, Controls6(), DT)
    assert s.landed is not None
    assert s.altitude == pytest.approx(alt, abs=0.5)
    s.warp_index = 0
    for _ in range(60 * 3):
        s.step(world, Controls6(strafe=(0.0, 0.0, 1.0)), DT)  # the RCS lifts a ship in the Moon's gravity
    assert s.landed is None and s.altitude > alt + 1.0


def test_hard_impact_damages_the_hull(world: SpaceWorld) -> None:
    s = _hover_over_moon(world, 200.0)  # 25 m/s at the ground with no assist braking
    s.ship.assist = False
    hits = []
    for _ in range(60 * 20):
        hits += [e for e in s.step(world, Controls6(), DT) if isinstance(e, (Touchdown, GroundContact))]
        if hits:
            break
    assert hits and max(e.speed for e in hits) > 10.0  # the gear is stowed in flight: the hull strikes first
    s.step(world, Controls6(), DT)
    assert world.systems.hull.value < world.systems.hull.capacity


# The intergalactic jump, saves ---------------------------------------------------------------------------------------
def test_jump_to_sol_and_back() -> None:
    from starbound_remastered.sim.navigation import JumpCompleted

    w = SpaceWorld(seed=77)
    contents = w.system_contents(w.home)
    w.relocate(w.galactic(w.home_pos) + (contents.extent * 3.0, 0.0))  # out of the system's well
    w.ship.vel.update(w.ship.frame_vel)
    w.sol_course = True
    leg, reason = w.jump_status()
    assert leg is not None and leg.kind == "intergalactic" and reason == "", reason
    assert w.start_jump() in ("", None)
    fuel = w.systems.fuel.value
    from starbound_remastered.sim.ship import ShipControls

    done = []
    for _ in range(int((JUMP_CHARGE + 2) / DT)):
        w.step(ShipControls(), DT)
        done += [e for e in w.nav_events if isinstance(e, JumpCompleted)]
        if w.sol is not None:
            break
    assert done and w.sol is not None
    assert w.systems.fuel.value == pytest.approx(fuel - INTERGALACTIC_FUEL, abs=0.5)
    s = w.sol
    assert s.reference == "earth" and s.jump_status(w) == ""
    assert s.start_jump(w) == ""
    out = []
    for _ in range(int((JUMP_CHARGE + 1) / DT)):
        out += [e for e in s.step(w, Controls6(), DT) if isinstance(e, JumpOut)]
        if out:
            break
    assert out
    t_sol = s.t
    w.leave_sol()
    assert w.sol is None and w.sol_offset == pytest.approx(t_sol - w.elapsed)


def test_sol_is_single_player() -> None:
    w = SpaceWorld(seed=5)
    w.sol_allowed = False
    w.sol_course = True
    leg, reason = w.jump_status()
    assert leg is None and reason == "SOL IS SINGLE-PLAYER ONLY"


def test_save_round_trip_in_sol(world: SpaceWorld) -> None:
    from starbound_remastered.sim.snapshot import capture_world, restore_world

    s = world.sol
    for _ in range(30):
        s.step(world, Controls6(throttle=1.0, yaw=0.5), DT)
    s.target = "mars"
    s.ship.hold = "prograde"
    data = capture_world(world)
    back = restore_world(data)
    b = back.sol
    assert b is not None
    assert b.t == s.t and b.ship.pos == s.ship.pos and b.ship.vel == s.ship.vel
    assert b.ship.q == pytest.approx(s.ship.q) and b.target == "mars" and b.ship.hold == "prograde"
    assert back.sol_offset == world.sol_offset


def test_old_saves_have_no_sol() -> None:
    from starbound_remastered.sim.snapshot import capture_world, restore_world

    w = SpaceWorld(seed=9)
    data = capture_world(w)
    for key in ("sol", "sol_offset", "sol_course"):
        data.pop(key, None)
    back = restore_world(data)
    assert back.sol is None and back.sol_offset is None and not back.sol_course


def test_saving_while_warping_is_settled_at_the_drop_out(world: SpaceWorld) -> None:
    s = world.sol
    s.target = "moon"
    assert s.engage_warp(world) == ""
    for _ in range(240):
        s.step(world, Controls6(), DT)
        if s.trip is not None and s.trip.phase == "travel":
            break
    assert world.save_blocker() == ""  # the easier rules (1.9.0)
    saved = s.save_dict()
    p = s.snapshot["moon"].pos
    gap = math.dist(saved["pos"], p)
    assert gap == pytest.approx(s.trip.exit_distance, rel=1e-6)


def test_ship_lost_in_sol_reports_it(world: SpaceWorld) -> None:
    from starbound_remastered.sim.survival import ShipLost

    world.systems.damage(world.systems.hull.value + world.systems.shield.value + 1.0, "collision")
    world.sol.step(world, Controls6(), DT)
    assert any(isinstance(e, ShipLost) for e in world.survival_events)
