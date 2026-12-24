"""1.9.0, the easier rules: mining sites marked and one key away (3), drives without their old gates (warp turns
the ship itself, cruise and jumps work in a system, at speed and with hostiles about, the galaxy's drives work
from planetfall), saving anywhere (a drive in mid-trip is saved as arrived), half the fuel and power, and a
longer docking reach."""

from __future__ import annotations

import math

import numpy as np
import pytest
from pygame.math import Vector2

from starbound_remastered.sim import cruise, mining_sites, warp
from starbound_remastered.sim.navigation import JUMP_FUEL_BASE, JUMP_FUEL_PER_SECTOR, STORY_JUMP_FUEL, jump_fuel
from starbound_remastered.sim.ship import ShipControls
from starbound_remastered.sim.snapshot import capture_world, restore_world
from starbound_remastered.sim.sol import belts, systems
from starbound_remastered.sim.sol.flight import Controls6
from starbound_remastered.sim.sol.session import INTERGALACTIC_FUEL, VOYAGE_ENERGY, WARP_ENERGY, voyage_fuel
from starbound_remastered.sim.station import DOCK_RANGE, DOCK_SPEED
from starbound_remastered.sim.universe.starsystem import contents_of
from starbound_remastered.sim.world import PLANETFALL_HOLD, PlanetfallBegan, SpaceWorld

DT = 1 / 60
SEED = 4242
DATE = 1798372800.0  # 2026-12-27 12:00 UTC
FIELD = "field-koronis"


def _sol() -> SpaceWorld:
    w = SpaceWorld(seed=SEED)
    w.enter_sol(now=DATE)
    return w


def _restored(w: SpaceWorld) -> SpaceWorld:
    import json

    return restore_world(json.loads(json.dumps(capture_world(w))))


# Fuel, power and docking --------------------------------------------------------------------------------------
def test_the_drives_cost_half_what_they_did():
    assert warp.warp_fuel(warp.WARP_MIN) == pytest.approx(0.25)
    assert warp.warp_fuel(warp.WARP_MIN * 10) == pytest.approx(0.55)
    assert warp.WARP_ENERGY == WARP_ENERGY == 12.5
    assert (JUMP_FUEL_BASE, JUMP_FUEL_PER_SECTOR, STORY_JUMP_FUEL) == (2.5, 2.0, 2.5)
    assert jump_fuel(5.0) == pytest.approx(12.5)
    assert (cruise.CRUISE_FUEL_BASE, cruise.CRUISE_FUEL_PER_BETA) == (0.025, 0.15)
    assert INTERGALACTIC_FUEL == 20.0 and VOYAGE_ENERGY == 20.0
    assert voyage_fuel(0.0) == pytest.approx(4.0)


def test_docking_reaches_further_and_allows_more_speed():
    w = SpaceWorld(seed=SEED)
    home = next(s for s in w.nearby_systems() if s.id == w.home.id)
    station = next(st for st in contents_of(home).stations if st.id == w.home_station.id)
    centre = station.position(home.pos, w.elapsed)
    w.ship.pos.update(centre + Vector2(station.radius + 140.0, 0.0))
    w.ship.prev_pos.update(w.ship.pos)
    w.ship.vel.update(station.velocity(w.elapsed) + Vector2(0.0, 70.0))
    check = w.check_docking()
    assert (DOCK_RANGE, DOCK_SPEED) == (150.0, 80.0)
    assert check.allowed, check.reason
    w.place_beside_station(home, station)  # undocking leaves the ship inside the reach (it was 45.6 m of 45)
    assert w.ship.pos.distance_to(station.position(home.pos, w.elapsed)) - station.radius < DOCK_RANGE


# The drives' gates ---------------------------------------------------------------------------------------------
def test_jumps_go_at_speed_and_with_hostiles_about(monkeypatch):
    w = SpaceWorld(seed=SEED)
    g = w.galactic(w.ship.pos)
    w.nav.add_waypoint(w.nav.point_waypoint(g.x + 6.0e17, g.y, "Far point"))
    w.ship.vel.update(w.ship.frame_vel + Vector2(400.0, 0.0))  # well over the old 80 m/s limit
    enemy = type("E", (), {"hostile": True, "pos": w.ship.pos + Vector2(200, 0)})()
    monkeypatch.setattr(w.combat, "enemies", [enemy])
    monkeypatch.setattr(type(w.combat), "hostiles", property(lambda self: [enemy]))
    leg, reason = w.jump_status()
    assert leg is not None and reason == ""
    assert cruise.refusal(w) == ""


def test_the_warp_autopilot_goes_without_lining_up():
    from starbound_remastered.sim.autopilot import Autopilot, Order

    w = SpaceWorld(seed=SEED)
    w.ship.pos.update(w.ship.pos + Vector2(4.0e7, 4.0e7))
    w.ship.prev_pos.update(w.ship.pos)
    w.ship.vel.update(w.ship.frame_vel)
    w.ship.angle = math.pi  # facing away from the destination
    ap = Autopilot()
    ap.command(Order("warp", point=w.ship.pos + Vector2(5.0e8, 0.0), name="there"), w)
    w.step(ap.step(w, DT), DT)
    assert w.warp.active  # the first step: no turning and accelerating first


def test_sol_warps_inside_an_atmosphere():
    w = _sol()
    s = w.sol
    s.target = "moon"
    s.density = 1.0e-3  # as low in the Earth's air
    assert s.warp_status(w) == ""


# Planetfall: the galaxy's drives from low over the world ----------------------------------------------------
def _over_home_world(altitude: float = 290e3):  # type: ignore[no-untyped-def]
    world = SpaceWorld(seed=SEED)
    reading = world.find_world(world.home_station.parent.id)
    r = reading.radius + altitude
    gm = reading.profile.gravity * 9.80665 * reading.radius ** 2
    world.ship.pos = reading.position + Vector2(r, 0)
    world.ship.vel = reading.velocity + Vector2(0, math.sqrt(gm / r))
    return world


@pytest.fixture
def app(tmp_path):
    from starbound_remastered.core.app import App
    from starbound_remastered.core.config import config_path, load_config
    from starbound_remastered.platform import current as current_platform

    config = load_config(config_path(tmp_path), current_platform())
    application = App(config, tmp_path, seed=1234, save_config_on_exit=False, sound=False, headless=True)
    application.init()
    yield application
    application.shutdown()


def test_the_jump_key_in_planetfall_leaves_for_the_galaxy_and_jumps(app):
    from starbound_remastered.scenes.flight import FlightScene
    from starbound_remastered.scenes.solflight import SolFlightScene

    world = _over_home_world()
    world.step(ShipControls(), DT)
    assert any(isinstance(e, PlanetfallBegan) for e in world.nav_events)
    g = world.galactic(world.ship.pos)
    world.nav.add_waypoint(world.nav.point_waypoint(g.x + 6.0e17, g.y, "Far point"))
    world.systems.fuel.value = world.systems.fuel.capacity
    app.start(SolFlightScene(app, world))
    app.scenes.apply_pending()
    app.scenes.top.handle_action("jump")
    app.scenes.apply_pending()
    assert world.sol is None and world.planetfall is None
    assert isinstance(app.scenes.top, FlightScene)
    assert world.jump_charge is not None  # the galaxy's flight took the key
    assert world.planetfall_hold == PLANETFALL_HOLD
    for _ in range(int(2.0 / DT)):
        world.step(ShipControls(), DT)
    assert world.planetfall is None  # still low over the world, but planetfall waits (and a jump is charging)


def test_planetfall_waits_out_its_hold_then_begins_again():
    world = _over_home_world()
    world.step(ShipControls(), DT)
    assert world.planetfall is not None
    world.leave_planetfall(hold=True)
    steps = 0
    while world.planetfall is None and steps < int((PLANETFALL_HOLD + 2.0) / DT):
        world.step(ShipControls(), DT)
        steps += 1
    assert world.planetfall is not None
    assert steps * DT >= PLANETFALL_HOLD - DT


# Saving anywhere -----------------------------------------------------------------------------------------------
def test_a_save_in_galaxy_warp_loads_at_the_drop_out():
    w = SpaceWorld(seed=1234)
    ship = w.ship
    ship.pos.update(ship.pos + Vector2(4.0e7, 4.0e7))
    ship.prev_pos.update(ship.pos)
    assert warp.start(w, ship.pos + Vector2(5.0e8, 0)) == ""
    while not w.warp.in_warp:
        w.step(ShipControls(), DT)
    for _ in range(30):
        w.step(ShipControls(), DT)
    assert w.save_blocker() == ""
    end, end_vel = warp.arrival(w)
    expected = w.origin.to_galactic((end.x, end.y, 0.0))
    back = _restored(w)
    assert back.ship_galactic.distance_to(expected) < 1.0
    assert not back.warp.active
    assert (back.ship.vel - end_vel).length() < 1e-6


def test_a_save_in_cruise_loads_back_in_normal_space():
    w = SpaceWorld(seed=SEED)
    w.ship.vel.update(w.ship.frame_vel + Vector2(10.0, 0.0))
    assert cruise.engage(w) == ""
    for _ in range(int(4.0 / DT)):
        w.step(ShipControls(thrust=True), DT)
    assert w.cruise.folded
    back = _restored(w)
    assert not back.cruise.active
    assert back.ship.rel_vel.length() < 20.0  # the speed it engaged at, not the fold's


def test_a_save_in_interstellar_transit_loads_at_the_destination():
    w = _sol()
    s = w.sol
    s.destination = "sirius"
    w.systems.fuel.value = w.systems.fuel.capacity
    w.systems.energy.value = w.systems.energy.capacity
    assert s.start_voyage(w) == ""
    for _ in range(int(10.0 / DT)):
        s.step(w, Controls6(), DT)
        if s.voyage is not None and s.voyage.phase == "travel":
            break
    assert s.voyage is not None and s.voyage.phase == "travel"
    fuel = w.systems.fuel.value
    back = _restored(w)
    assert back.sol.system == "sirius" and back.sol.voyage is None
    pos, _ = systems.arrival_point("sirius")
    assert math.dist(back.sol.ship.pos, pos) < 1.0
    assert back.systems.fuel.value == pytest.approx(fuel)  # spent once, when the drive went


def test_a_disabled_ship_still_cannot_be_saved():
    w = SpaceWorld(seed=SEED)
    w.systems.hull.value = 0
    w.step(ShipControls(), DT)
    assert w.systems.lost and w.save_blocker() == "CAN'T SAVE A DISABLED SHIP"


# Mining sites ------------------------------------------------------------------------------------------------------
def test_galaxy_mining_sites_are_nearest_first_with_depots_and_fields():
    w = SpaceWorld(seed=SEED)
    near = mining_sites.galaxy_sites(w, charted=False)
    assert {s.kind for s in near} == {"depot", "field"}
    assert [s.distance for s in near] == sorted(s.distance for s in near)
    every = mining_sites.galaxy_sites(w)
    assert every[:len(near)] == near  # the charted systems' depots come after the loaded ones
    for site in near[:6]:
        assert w.waypoint_position(site.waypoint) is not None  # each one resolves for the warp


def test_the_mining_key_sets_the_course_and_cycles(app):
    from starbound_remastered.scenes.flight import FlightScene

    app.start(FlightScene(app, SEED))
    app.scenes.apply_pending()
    scene = app.scenes.top
    world = scene.world
    sites = mining_sites.galaxy_sites(world)
    scene.handle_action("mining_site")
    assert world.nav.route and world.nav.route[0].id == sites[0].waypoint.id
    assert "COURSE 1/" in scene.notices[-1].text
    scene.handle_action("mining_site")
    assert world.nav.route[0].id == sites[1].waypoint.id
    assert "COURSE 2/" in scene.notices[-1].text
    scene.update(DT)  # the HUD's marker list fills in on the first frame
    assert scene.mining_sites


def test_sol_mining_key_targets_the_nearest_field_and_the_warp_ends_by_its_depot(app):
    from starbound_remastered.scenes.solflight import SolFlightScene

    w = _sol()
    w.systems.fuel.value = w.systems.fuel.capacity
    w.systems.energy.value = w.systems.energy.capacity
    app.start(SolFlightScene(app, w))
    app.scenes.apply_pending()
    scene = app.scenes.top
    s = w.sol
    sites = mining_sites.sol_sites(s)
    scene.handle_action("mining_site")
    assert s.target == sites[0].body_id and "VANECROFT DEPOT" in scene.notices[-1].text
    s.target = FIELD
    assert s.engage_warp(w) == ""
    for _ in range(int(40.0 / DT)):
        s.step(w, Controls6(), DT)
        if s.trip is None:
            break
    assert s.trip is None
    s.step(w, Controls6(), DT)
    depot = np.asarray(s.snapshot[FIELD].pos) + np.asarray(belts.depot_for(FIELD).offset)
    gap = float(np.linalg.norm(np.asarray(s.ship.pos) - depot)) - belts.DEPOT_RADIUS
    assert gap < belts.DEPOT_DOCK_REACH
    assert s.depot_here is not None and s.can_dock(), s.dock_status()[1]


def test_the_mining_key_is_bound_without_clashes():
    from starbound_remastered.core.config import DEFAULT_BINDINGS, REBINDABLE_ACTIONS, exclusive_group

    assert "mining_site" in REBINDABLE_ACTIONS and DEFAULT_BINDINGS["mining_site"] == ["3"]
    for other in exclusive_group("mining_site"):
        if other != "mining_site":
            assert "3" not in DEFAULT_BINDINGS.get(other, ()), other
