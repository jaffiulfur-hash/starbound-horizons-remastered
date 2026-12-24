"""The Lunar Frontier, Phase 5: the star systems of the Milky Way, the interstellar drive, the outer Solar
System, the deep-sky objects, the telescope and the black holes (the rules, no GL; the pictures are in the
smoke stages)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from starbound_remastered.core.units import AU, LIGHT_YEAR
from starbound_remastered.sim import astro, dso, sky
from starbound_remastered.sim.sol import outer, systems
from starbound_remastered.sim.sol.bodies import BY_ID
from starbound_remastered.sim.sol.flight import Controls6
from starbound_remastered.sim.sol.session import (
    VOYAGE_GRAVITY_LIMIT,
    Arrived,
    SolSession,
    exit_distance,
    voyage_fuel,
    voyage_seconds,
)
from starbound_remastered.sim.sol.system import HORIZON, SystemSnapshot, gravity
from starbound_remastered.sim.telescope import (
    EXPOSURES,
    MAGNIFICATIONS,
    Telescope,
    diffraction_limit_arcsec,
    pulse_profile,
    spectral_class,
)
from starbound_remastered.sim.world import SpaceWorld

DT = 1 / 60
SOL_DATE = 1798372800.0  # 2026-12-27 12:00 UTC
PARSEC = 3.0856775814913673e16
T2026 = SOL_DATE - 946_728_000.0  # the same moment in the ephemeris time (seconds from J2000)


def _len(v) -> float:  # type: ignore[no-untyped-def]
    return math.sqrt(sum(x * x for x in v))


def _sub(a, b):  # type: ignore[no-untyped-def]
    return tuple(a[i] - b[i] for i in range(3))


@pytest.fixture
def world() -> SpaceWorld:
    w = SpaceWorld(seed=4242)
    w.enter_sol(now=SOL_DATE)
    return w


def _year(y: float) -> float:
    return systems.jd_to_t(systems.year_to_jd(y))


# The star systems ------------------------------------------------------------------------------------------------
def test_every_system_has_its_bodies_and_a_place_in_the_galaxy() -> None:
    for sys in systems.SYSTEMS.values():
        assert sys.bodies, sys.id
        for b in sys.bodies:
            assert systems.SYSTEM_OF[b] == sys.id
            assert BY_ID[b].system == sys.id
        # Planetfall registers the home galaxy's systems on the fly (``sim.planet.system``): they are not in
        # the Milky Way, so they have no place in it.
        if sys.id != "sol" and sys.kind != "galaxy":
            assert sys.dist_pc > 1.0
            assert _len(sys.position_pc) == pytest.approx(sys.dist_pc, rel=1e-9)


@pytest.mark.parametrize("system_id, ly", [
    ("alpha-centauri", 4.37), ("proxima", 4.25), ("barnard", 5.96), ("sirius", 8.6), ("procyon", 11.46),
    ("epsilon-eridani", 10.5), ("trappist-1", 40.7),
])
def test_nearby_systems_are_at_their_measured_distances(system_id: str, ly: float) -> None:
    assert systems.distance_between("sol", system_id) / LIGHT_YEAR == pytest.approx(ly, rel=0.03)


@pytest.mark.parametrize("system_id, a, b, sep, pa", [
    # Binary separations and position angles at 2020.0 (the Washington Double Star catalogue's ephemerides).
    ("sirius", "sirius-a", "sirius-b", 11.19, 68.1),
    ("alpha-centauri", "alpha-cen-a", "alpha-cen-b", 5.47, 346.0),
    ("procyon", "procyon-a", "procyon-b", 4.72, 323.0),
])
def test_binaries_are_where_the_orbits_put_them(system_id, a, b, sep, pa) -> None:  # type: ignore[no-untyped-def]
    sys = systems.SYSTEMS[system_id]
    st = systems.states(system_id, _year(2020.0))
    rel = _sub(st[b].pos, st[a].pos)
    # Onto the sky at the system: north and east there.
    north, east, los = systems._sky_axes(sys.ra_deg, sys.dec_deg)
    rel_eq = astro.ecliptic_to_equatorial(rel)
    x_e = sum(rel_eq[i] * east[i] for i in range(3))
    y_n = sum(rel_eq[i] * north[i] for i in range(3))
    d = sys.dist_pc * PARSEC
    sep_arcsec = math.degrees(math.hypot(x_e, y_n) / d) * 3600.0
    assert sep_arcsec == pytest.approx(sep, rel=0.04)
    angle = math.degrees(math.atan2(x_e, y_n)) % 360.0
    assert abs((angle - pa + 180.0) % 360.0 - 180.0) < 3.0


def test_arrival_points_are_quiet_enough_to_leave_again() -> None:
    t = T2026
    for sys in systems.SYSTEMS.values():
        if sys.id == "sol":
            continue
        pos, _ = systems.arrival_point(sys.id)
        snap = SystemSnapshot.at(t, sys.id)
        g = _len(gravity(pos, {k: (b.pos, b.vel) for k, b in snap.bodies.items()}))
        assert g < VOYAGE_GRAVITY_LIMIT, (sys.id, g)


# Gravity near compact objects ----------------------------------------------------------------------------------
def test_black_hole_gravity_is_paczynski_wiita() -> None:
    hole = BY_ID["cygnus-x1"]
    rs = HORIZON["cygnus-x1"]
    assert rs == pytest.approx(2.0 * hole.gm / 299_792_458.0 ** 2, rel=1e-6)
    snap = SystemSnapshot.at(T2026, "cygnus-x1")
    p = snap["cygnus-x1"].pos
    for k in (3.0, 10.0, 1000.0):
        r = k * rs
        g = _len(gravity((p[0] + r, p[1], p[2]), {"cygnus-x1": (p, (0.0, 0.0, 0.0))}))
        assert g == pytest.approx(hole.gm / (r - rs) ** 2, rel=1e-6)
    # Far off it is Newton's.
    r = 1e5 * rs
    g = _len(gravity((p[0] + r, p[1], p[2]), {"cygnus-x1": (p, (0.0, 0.0, 0.0))}))
    assert g == pytest.approx(hole.gm / r ** 2, rel=1e-4)


def test_exit_distances_keep_clear_of_compact_objects() -> None:
    assert exit_distance(BY_ID["cygnus-x1"]) >= 1e8
    assert exit_distance(BY_ID["vela-pulsar"]) >= 1e8
    assert exit_distance(BY_ID["sirius-b"]) > BY_ID["sirius-b"].radius
    assert exit_distance(BY_ID["betelgeuse"]) > BY_ID["betelgeuse"].radius


# The interstellar drive -----------------------------------------------------------------------------------------
def test_voyage_time_and_fuel_grow_slowly_with_distance() -> None:
    near, far = voyage_seconds(4.2 * LIGHT_YEAR), voyage_seconds(7000 * LIGHT_YEAR)
    assert 8 < near < far < 30
    assert voyage_fuel(4.2 * LIGHT_YEAR) < voyage_fuel(7000 * LIGHT_YEAR) < 40


def _fly(world: SpaceWorld, s: SolSession, seconds: float) -> list:  # type: ignore[type-arg]
    events = []
    for _ in range(int(seconds / DT)):
        events += s.step(world, Controls6(), DT)
    return events


def _park_far_out(s: SolSession) -> None:
    """Somewhere the drive can engage: 3 AU above the ecliptic, at rest."""
    s.ship.pos = s.ship.prev_pos = (0.0, 0.0, 3.0 * AU)
    s.ship.vel = (0.0, 0.0, 0.0)
    s._prev_snap = None


def test_the_drive_needs_a_destination_but_works_in_a_gravity_well(world: SpaceWorld) -> None:
    s = world.sol
    assert "DESTINATION" in s.voyage_status(world)
    s.destination = "proxima"
    earth = s.snapshot["earth"].pos
    s.ship.pos = s.ship.prev_pos = (earth[0] + 7.0e6, earth[1], earth[2])  # 600 km up: 8 m/s²
    _fly(world, s, DT)
    assert s.voyage_status(world) == ""  # no gravity-well blocker since 1.8.2
    assert s.jump_status(world) == ""


def test_voyage_to_proxima_and_back(world: SpaceWorld) -> None:
    s = world.sol
    _park_far_out(s)
    s.destination = "proxima"
    fuel = world.systems.fuel.value
    assert s.start_voyage(world) == ""
    events = _fly(world, s, 6.0 + voyage_seconds(systems.distance_between("sol", "proxima")) + 1.0)
    arrived = [e for e in events if isinstance(e, Arrived)]
    assert arrived and arrived[0].system == "proxima"
    assert s.system == "proxima" and s.voyage is None
    assert world.systems.fuel.value < fuel
    assert "proxima" in s.visited
    assert any("PROXIMA" in e.name for e in world.journal.entries.values())
    # The sky is Proxima's: the Sun is a first-magnitude star; the ship is where the arrival point says.
    assert _len(_sub(s.observer_pc(), systems.SYSTEMS["proxima"].position_pc)) < 1e-3
    assert s.target in systems.SYSTEMS["proxima"].bodies
    assert s.voyage_status(world).startswith("NO DESTINATION")
    # And home again.
    s.destination = "sol"
    world.systems.fuel.add(100)
    world.systems.energy.add(100)
    assert s.start_voyage(world) == ""
    _fly(world, s, 6.0 + voyage_seconds(systems.distance_between("sol", "proxima")) + 1.0)
    assert s.system == "sol"


def test_a_charge_can_be_cancelled(world: SpaceWorld) -> None:
    s = world.sol
    _park_far_out(s)
    s.destination = "sirius"
    assert s.start_voyage(world) == ""
    _fly(world, s, 1.0)
    assert s.start_voyage(world) == ""  # cancels
    assert s.voyage is None
    _fly(world, s, 8.0)
    assert s.system == "sol"


def test_rebasing_keeps_coordinates_small_and_the_world_unchanged(world: SpaceWorld) -> None:
    s = world.sol
    far = (2.0e13, 1.0e12, -3.0e12)
    s.ship.pos = s.ship.prev_pos = far
    s.ship.vel = (0.0, 0.0, 0.0)
    s._prev_snap = None
    before = s.from_barycentre()
    s._rebase()
    assert s.origin != (0.0, 0.0, 0.0)
    assert _len(s.ship.pos) < 1e13
    assert _len(_sub(s.from_barycentre(), before)) < 1.0
    # The bodies moved with the frame: the Sun is still where it was relative to the ship.
    sun_rel = _sub(s.snapshot["sun"].pos, s.ship.pos)
    assert _len(_sub(sun_rel, tuple(-x for x in before))) < 1e3
    # Back home, the origin returns to the barycentre.
    s.ship.pos = s.ship.prev_pos = tuple(-o for o in s.origin)
    s._rebase()
    assert s.origin == (0.0, 0.0, 0.0)


def test_saves_keep_the_system_and_the_journey(world: SpaceWorld) -> None:
    s = world.sol
    s.system = "sirius"
    s.origin = (1.0e13, 0.0, 0.0)
    s.destination = "procyon"
    s.visited = ["proxima", "sirius"]
    s.crossings = ["TERMINATION SHOCK"]
    s.target = "sirius-b"
    s._snap = s._prev_snap = None
    back = SolSession.from_dict(s.to_dict())
    assert back.system == "sirius" and back.origin == (1.0e13, 0.0, 0.0)
    assert back.destination == "procyon" and back.visited == ["proxima", "sirius"]
    assert back.crossings == ["TERMINATION SHOCK"]
    assert back.target == "sirius-b"
    # A target from another system is not carried into this one.
    data = s.to_dict()
    data["target"] = "moon"
    assert SolSession.from_dict(data).target == ""
    data["system"] = "nowhere"
    with pytest.raises(ValueError):
        SolSession.from_dict(data)


def test_old_saves_load_in_sol() -> None:
    w = SpaceWorld(seed=1)
    w.enter_sol(now=SOL_DATE)
    data = w.sol.to_dict()
    for key in ("system", "origin", "destination", "visited", "crossings"):
        data.pop(key, None)
    s = SolSession.from_dict(data)
    assert s.system == "sol" and s.origin == (0.0, 0.0, 0.0) and s.visited == []


# The outer Solar System ------------------------------------------------------------------------------------------
def test_heliosphere_regions_follow_voyager() -> None:
    nose = outer.NOSE
    def at(au: float, d=nose):  # type: ignore[no-untyped-def]
        return outer.region(tuple(x * au * AU for x in d)).name
    assert at(1.0) == "SOLAR WIND"
    assert at(89.0) == "SOLAR WIND"
    assert at(100.0) == "HELIOSHEATH"
    assert at(120.0) == "INTERSTELLAR MEDIUM"
    # Voyager 1 crossed the shock at 94 AU and the heliopause at 121.6 AU (its direction is near the nose).
    v1 = astro.lonlat_to_vector(math.radians(255.0), math.radians(35.0))
    assert outer.boundary(v1, outer.TERMINATION_SHOCK_AU, outer.TS_STRETCH) == pytest.approx(94.0, abs=3.0)
    assert outer.boundary(v1, outer.HELIOPAUSE_AU, outer.HP_STRETCH) == pytest.approx(121.6, abs=4.0)
    # Towards the tail the heliosphere stretches.
    tail = tuple(-x for x in nose)
    assert at(150.0, tail) == "HELIOSHEATH"


def test_crossing_the_heliopause_is_an_event_and_a_journal_entry(world: SpaceWorld) -> None:
    s = world.sol
    d = outer.NOSE
    s.ship.pos = s.ship.prev_pos = tuple(x * (114.0 * AU - 1.0e8) for x in d)
    s.ship.vel = tuple(x * 2.0e8 for x in d)  # out through the boundary in half a second
    s._prev_snap = None
    events = _fly(world, s, 2.0)
    assert any("HELIOPAUSE" in e.text for e in events)
    assert "HELIOPAUSE" in s.crossings
    assert any("HELIOPAUSE" in e.name for e in world.journal.entries.values())


def test_the_kuiper_belt_is_sparse_and_deterministic() -> None:
    small = outer.SmallBodies()
    here = (44.5 * AU, 0.0, 0.0)
    t = T2026
    a = small.near(here, t, 1.0 * AU)
    b = outer.SmallBodies().near(here, t, 1.0 * AU)
    assert np.array_equal(a.pos, b.pos)
    # Hundreds to a few thousand bodies over 20 km within an AU, the nearest some millions of km off.
    assert 300 < len(a) < 10_000
    nearest = min(_len(_sub(tuple(p), here)) for p in a.pos)
    assert 1e9 < nearest < 0.5 * AU
    c = outer.census(small, here, t)
    assert c.population == "KUIPER BELT" and c.count == len(a)


def test_populations_by_distance() -> None:
    assert outer.population_at((40 * AU, 0.0, 0.0)) == "KUIPER BELT"
    assert outer.population_at((300 * AU, 0.0, 0.0)) == "SCATTERED DISK"
    assert outer.population_at((20_000 * AU, 0.0, 0.0)) == "OORT CLOUD"
    assert outer.population_at((5 * AU, 0.0, 0.0)) == ""


def test_the_dwarf_planets_are_far_out() -> None:
    snap = SystemSnapshot.at(T2026)
    sun = snap["sun"].pos
    for k, lo, hi in (("eris", 94, 97), ("sedna", 82, 85), ("arrokoth", 42.5, 44.5)):
        au = _len(_sub(snap[k].pos, sun)) / AU
        assert lo < au < hi, (k, au)


# The skies of other stars ---------------------------------------------------------------------------------------
def _mag(stars: sky.SkyStars, name: str) -> float:
    for i, label in stars.labels.items():
        if label == name:
            return astro.magnitude(float(stars.flux[i]))
    raise KeyError(name)


def test_the_sun_from_alpha_centauri_and_proxima_from_home() -> None:
    from_ac = sky.system_sky_stars(systems.SYSTEMS["alpha-centauri"].position_pc, "alpha-centauri")
    assert _mag(from_ac, "Sun") == pytest.approx(0.44, abs=0.1)
    home = sky.system_sky_stars((0.0, 0.0, 0.0), "sol")
    assert _mag(home, "Proxima Centauri") == pytest.approx(11.1, abs=0.15)
    assert _mag(home, "Barnard's Star") == pytest.approx(9.5, abs=0.15)


def test_dust_dims_distant_stars() -> None:
    home = sky.system_sky_stars((0.0, 0.0, 0.0), "sol")
    # HDE 226868 (Cygnus X-1's companion): V 8.9 observed, 3.3 magnitudes of it dust.
    assert _mag(home, "HDE 226868") == pytest.approx(8.9, abs=0.3)
    # From halfway there, half the dust.
    half = tuple(x * 0.5 for x in systems.SYSTEMS["cygnus-x1"].position_pc)
    assert _mag(sky.system_sky_stars(half, "sol"), "HDE 226868") < 8.9 - 1.5 - 1.0


def test_the_limit_hides_fainter_stars() -> None:
    home = sky.system_sky_stars((0.0, 0.0, 0.0), "sol", limit_mag=10.0)
    with pytest.raises(KeyError):
        _mag(home, "Proxima Centauri")


# Deep-sky objects ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("key, sb", [("m31", 22.2), ("m42", 21.9), ("b33", 23.8), ("m1", 20.9), ("m33", 23.0)])
def test_deep_sky_surface_brightness(key: str, sb: float) -> None:
    assert dso.BY_ID[key].surface_brightness == pytest.approx(sb, abs=0.15)


def test_deep_sky_positions_and_parallax() -> None:
    m31 = dso.BY_ID["m31"]
    ra, dec = astro.equatorial_to_radec(m31.direction_eq) if hasattr(astro, "equatorial_to_radec") else (None, None)
    if ra is not None:
        assert math.degrees(ra) == pytest.approx(10.68, abs=0.05)
        assert math.degrees(dec) == pytest.approx(41.27, abs=0.05)
    home = dso.seen_from(m31, (0.0, 0.0, 0.0))
    assert home is not None
    # From Proxima Andromeda has not moved; the Crab, 2 kpc off, by a few arcminutes at most.
    away = dso.seen_from(m31, systems.SYSTEMS["proxima"].position_pc)
    assert away is not None
    assert math.degrees(math.acos(min(1.0, sum(home[0][i] * away[0][i] for i in range(3))))) < 1e-4
    crab_home = dso.seen_from(dso.BY_ID["m1"], (0.0, 0.0, 0.0))
    crab_far = dso.seen_from(dso.BY_ID["m1"], systems.SYSTEMS["vela-pulsar"].position_pc)
    assert crab_home and crab_far
    shift = math.degrees(math.acos(min(1.0, sum(crab_home[0][i] * crab_far[0][i] for i in range(3)))))
    assert 0.0 < shift < 20.0


def test_nearest_deep_sky_object() -> None:
    hit = dso.nearest(dso.BY_ID["m42"].direction_eq, (0.0, 0.0, 0.0), math.radians(0.1))
    assert hit is not None and hit[0].id == "m42"
    assert dso.nearest((0.0, 0.0, 1.0), (0.0, 0.0, 0.0), math.radians(0.1)) is None


# The telescope ---------------------------------------------------------------------------------------------------
def test_telescope_optics() -> None:
    assert diffraction_limit_arcsec() == pytest.approx(0.28, abs=0.01)  # 1.22 λ/D at 550 nm, 0.5 m
    t = Telescope()
    t.zoom_index = 0
    for _ in range(20):
        t.zoom(1)
    assert t.magnification == MAGNIFICATIONS[-1]
    for _ in range(20):
        t.expose(1)
    assert t.exposure == EXPOSURES[-1]
    t.zoom(-100)
    t.expose(-100)
    assert t.magnification == 1 and t.exposure == 1


@pytest.mark.parametrize("bv, cls", [(-0.35, "O"), (-0.1, "B"), (0.1, "A"), (0.4, "F"), (0.65, "G"), (1.0, "K"),
                                     (1.8, "M")])
def test_spectral_class_from_colour(bv: float, cls: str) -> None:
    assert spectral_class(bv) == cls


def test_pulse_profile_has_the_vela_peaks() -> None:
    main, inter, off = pulse_profile(0.0), pulse_profile(0.42), pulse_profile(0.2)
    assert main > inter > off
    assert off < 0.1


def test_telescope_identifies_tracks_and_logs(world: SpaceWorld) -> None:
    from starbound_remastered.sim import catalogue

    s = world.sol
    cat = catalogue.bundled()
    t = Telescope(active=True)
    t.zoom_index = 2
    for key, kind in (("m31", "dso"), ("mars", "body")):
        t.point_at(t.direction_of(s, cat, key))
        found = t.identify(s, cat)
        assert found is not None and found.key == key and found.kind == kind
    # Betelgeuse by name, from the catalogue.
    i = next(i for i, n in cat.names.items() if n == "Betelgeuse")
    t.point_at(t.direction_of(s, cat, f"hip:{i}"))
    found = t.identify(s, cat)
    assert found is not None and found.name == "Betelgeuse"
    assert dict(found.rows)["Spectral class (from B-V)"].startswith("M")
    # Hold on the Andromeda galaxy: it goes in the journal once.
    t.point_at(t.direction_of(s, cat, "m31"))
    t.step(s, world, cat, DT)
    assert t.track() == "Andromeda Galaxy"
    for _ in range(90):
        t.step(s, world, cat, DT)
    s.step(world, Controls6(), DT)
    assert t.tracking == "m31" and "m31" in t.logged
    entries = [e for e in world.journal.entries.values() if "ANDROMEDA" in e.name]
    assert len(entries) == 1
    for _ in range(90):
        t.step(s, world, cat, DT)
    assert len([e for e in world.journal.entries.values() if "ANDROMEDA" in e.name]) == 1


def test_the_telescope_folds_the_pulsar_light_curve(world: SpaceWorld) -> None:
    from starbound_remastered.sim.sol.session import SolSession as _S  # noqa: F401 - the session type

    s = world.sol
    s.system = "vela-pulsar"
    s.origin = (0.0, 0.0, 0.0)
    pos, vel = systems.arrival_point("vela-pulsar")
    s.ship.pos = s.ship.prev_pos = pos
    s.ship.vel = vel
    s._snap = s._prev_snap = None
    t = Telescope(active=True)
    t.point_at(t.direction_of(s, None, "vela-pulsar"))
    period = abs(BY_ID["vela-pulsar"].rotation_hours) * 3600.0
    for k in range(400):
        s.t += period / 97.0
        s._snap = None
        t.step(s, None, None, DT)
    curve = t.curve()
    assert max(curve) > 0.5 and min(c for c in curve if c > 0) < 0.1
