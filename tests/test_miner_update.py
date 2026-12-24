"""The miner update: belt fields and Vanecroft Mining Company depots in every belt system, mining rigs bought
from the company and anchored to belt rocks, the depots and belts on both maps, and docking at the depots in
six-axis Sol."""

from __future__ import annotations

import numpy as np
import pytest
from pygame.math import Vector2

from starbound_remastered.content.company import (
    RIG_CAPACITY,
    RIG_ITEM,
    RIG_MAX,
    RIG_PRICE,
    RIG_RATE,
    RIG_ROYALTY,
)
from starbound_remastered.sim.rigs import RigError, RigLog, royalty
from starbound_remastered.sim.ship import ShipControls
from starbound_remastered.sim.snapshot import capture_world, restore_world
from starbound_remastered.sim.sol import belts
from starbound_remastered.sim.sol.bodies import BY_ID
from starbound_remastered.sim.sol.flight import Controls6
from starbound_remastered.sim.station import StationVisit, TradeError
from starbound_remastered.sim.universe.starsystem import BeltField, contents_of
from starbound_remastered.sim.world import SpaceWorld

DT = 1 / 60
SEED = 4242
DATE = 1798372800.0  # 2026-12-27 12:00 UTC
FIELD = "field-koronis"


def _belt_system(w: SpaceWorld):  # type: ignore[no-untyped-def]
    return next(s for s in w.nearby_systems() if contents_of(s).depots)


def _beside_rock(w: SpaceWorld, system, k: int = 0, rock=None):  # type: ignore[no-untyped-def]
    """The ship 60 m off the biggest of the first rocks of the system's belt, moving with it."""
    belt = contents_of(system).belts[0]
    rock = max(belt.rocks[k:k + 40], key=lambda r: r.radius) if rock is None else rock
    p = rock.position(system.pos, w.elapsed)
    w.ship.pos.update(p + Vector2(rock.radius + 60.0, 0.0))
    w.ship.prev_pos.update(w.ship.pos)
    w.ship.vel.update(rock.velocity(w.elapsed))
    w.refresh_frame()
    return rock


# Galaxy: fields and depots ---------------------------------------------------------------------------------
def test_every_belt_has_fields_and_one_depot_by_field_one():
    w = SpaceWorld(seed=SEED)
    systems = [s for s in w.nearby_systems() if contents_of(s).belts]
    assert systems
    for system in systems:
        c = contents_of(system)
        belt = c.belts[0]
        assert belt.fields and all(isinstance(f, BeltField) for f in belt.fields)
        assert [f.index for f in belt.fields] == list(range(len(belt.fields)))
        assert len(c.depots) == 1
        depot = c.depots[0]
        assert depot.kind == "mining_depot" and depot.id == f"{belt.id}:depot"
        f0 = belt.fields[0]
        gap = depot.position(system.pos, 0.0).distance_to(f0.position(system.pos, 0.0))
        assert 5_000 < gap < 10_000  # just outside field I, on its orbit
        assert depot.orbit.period == pytest.approx(f0.orbit.period)


def test_depots_are_deterministic():
    from starbound_remastered.sim.universe.starsystem import generate_contents

    w = SpaceWorld(seed=SEED)
    a = [(d.id, d.name, d.seed) for s in w.nearby_systems() for d in contents_of(s).depots]
    b = [(d.id, d.name, d.seed) for s in w.nearby_systems() for d in generate_contents(s).depots]
    assert a and a == b


def test_depots_are_not_civil_stations():
    w = SpaceWorld(seed=SEED)
    for system in w.nearby_systems():
        c = contents_of(system)
        assert all(s.kind != "mining_depot" for s in c.civil_stations)
        assert set(c.stations) == set(c.civil_stations) | set(c.depots)
    assert w.home_station.kind != "mining_depot"


def test_field_waypoint_resolves_for_warp():
    from starbound_remastered.sim.autopilot import TargetRef, resolve

    w = SpaceWorld(seed=SEED)
    system = _belt_system(w)
    f = contents_of(system).belts[0].fields[1]
    wp = w.nav.body_waypoint(system, f.id, f.name, "field")
    assert w.waypoint_position(wp).distance_to(f.position(system.pos, w.elapsed)) < 1.0
    track = resolve(w, TargetRef("field", f.id, f.name))
    assert track is not None and track.pos.distance_to(f.position(system.pos, w.elapsed)) < 1.0


# Galaxy: the depot's trade and rigs ------------------------------------------------------------------------
def test_depot_sells_and_buys_back_rigs():
    w = SpaceWorld(seed=SEED)
    system = _belt_system(w)
    depot = contents_of(system).depots[0]
    visit = StationVisit(w, system, depot)
    assert visit.depot
    w.credits = 10_000
    price = visit.buy_rig()
    assert 0.5 * RIG_PRICE < price < 1.5 * RIG_PRICE
    assert w.credits == 10_000 - price and w.ship.cargo.units(RIG_ITEM) == 1
    back = visit.sell_rig()
    assert 0 < back < price and w.ship.cargo.units(RIG_ITEM) == 0
    w.credits = 10
    with pytest.raises(TradeError):
        visit.buy_rig()
    civil = StationVisit(w, system, contents_of(system).civil_stations[0]) if contents_of(system).civil_stations \
        else StationVisit(w, w.home, w.home_station)
    w.credits = 10_000
    with pytest.raises(TradeError):
        civil.buy_rig()


def test_kit_items_are_not_traded_on_the_ore_market():
    w = SpaceWorld(seed=SEED)
    system = _belt_system(w)
    visit = StationVisit(w, system, contents_of(system).depots[0])
    assert not visit.trades(RIG_ITEM)


def test_anchor_produce_collect_royalty_and_save():
    w = SpaceWorld(seed=SEED)
    system = _belt_system(w)
    rock = _beside_rock(w, system)
    assert w.rig_interaction()[0] == ""  # nothing to anchor without a rig in the hold
    w.ship.cargo.add(RIG_ITEM, 1)
    kind, near, _ = w.rig_interaction()
    assert kind == "anchor"
    rig = w.anchor_rig(near)
    assert w.ship.cargo.units(RIG_ITEM) == 0 and rig.held == 0
    assert rig.schedule == "sell"  # 1.9.1: new rigs auto-sell (``tests/test_rig_scheduler.py``); here, held ore
    rig.schedule = "hold"
    w.advance_clock(2 * 3600)
    _beside_rock(w, system, rock=rock)  # the rock has moved on along its orbit: catch it up
    kind, found, text = w.rig_interaction()
    assert kind == "collect" and found is rig
    assert rig.held == min(int(2 * RIG_RATE), rig.total)
    data = capture_world(w)
    before = w.ship.cargo.mass
    got = w.rigs.collect(w, rig)
    taken, cut = sum(got.taken.values()), sum(got.royalty.values())
    assert taken + cut == int(2 * RIG_RATE)
    assert cut == round(int(2 * RIG_RATE) * RIG_ROYALTY)
    assert w.ship.cargo.mass > before
    loaded = restore_world(data)
    assert [(r.id, r.rock_id, r.held) for r in loaded.rigs.rigs] == [(rig.id, rig.rock_id, int(2 * RIG_RATE))]


def test_hopper_caps_and_idle_time_does_not_bank():
    w = SpaceWorld(seed=SEED)
    system = _belt_system(w)
    _beside_rock(w, system)
    w.ship.cargo.add(RIG_ITEM, 1)
    rig = w.anchor_rig(w.rig_interaction()[1])
    rig.schedule = "hold"
    w.advance_clock(100 * 3600)
    w.rigs.update(w)
    assert rig.held == min(RIG_CAPACITY, rig.total)


def test_a_rig_in_a_worked_out_field_packs_back_into_the_hold(monkeypatch):
    from starbound_remastered.sim import rigs as rigs_module

    w = SpaceWorld(seed=SEED)
    system = _belt_system(w)
    _beside_rock(w, system)
    w.ship.cargo.add(RIG_ITEM, 1)
    rig = w.anchor_rig(w.rig_interaction()[1])
    rig.schedule = "hold"
    first = rig.rock_id
    w.ship.cargo.capacity = 10_000  # room for the whole rock
    w.mining.mined[rig.rock_id] = rig.total - 5  # nearly cut out already
    monkeypatch.setattr(rigs_module, "next_rock", lambda world, rig, claimed: None)  # no free rock left
    w.advance_clock(3600)
    got = w.rigs.collect(w, rig)
    assert got.packed and not w.rigs.rigs
    assert w.ship.cargo.units(RIG_ITEM) == 1
    assert first in w.mining.destroyed


def test_claim_limit_and_one_rig_per_rock():
    w = SpaceWorld(seed=SEED)
    log = w.rigs
    w.ship.cargo.add(RIG_ITEM, 1)
    assert log.can_anchor(w, "x:r0") == ""
    for i in range(RIG_MAX):
        log.rigs.append(type("R", (), {"rock_id": f"x:r{i}"})())  # stand-ins: only rock ids are read
    assert "LIMIT" in log.can_anchor(w, "x:r99")
    log.rigs = log.rigs[:1]
    assert "ALREADY" in log.can_anchor(w, "x:r0")
    log.rigs = []
    w.ship.cargo.remove(RIG_ITEM, 1)
    assert "NO MINING RIG" in log.can_anchor(w, "x:r0")
    with pytest.raises(RigError):
        log.anchor(w, place="galaxy", field_id="f", field_name="F", rock_id="x:r0", rock_seed=1, rock_radius=8.0,
                   composition=None)


def test_royalty_takes_a_tenth_by_largest_remainder():
    assert royalty({}) == {}
    assert sum(royalty({"iron": 26, "nickel": 10, "copper": 2}).values()) == round(38 * RIG_ROYALTY)
    assert sum(royalty({"iron": 4}).values()) == 0
    assert royalty({"iron": 100}) == {"iron": 10}


def test_old_saves_load_with_no_rigs():
    assert RigLog.from_dict(None).rigs == []
    w = SpaceWorld(seed=SEED)
    data = capture_world(w)
    data.pop("rigs", None)
    assert restore_world(data).rigs.rigs == []


# Six-axis Sol: depots and rigs -----------------------------------------------------------------------------
def _sol() -> SpaceWorld:
    w = SpaceWorld(seed=SEED)
    w.enter_sol(now=DATE)
    return w


def _depot_pos(s) -> np.ndarray:  # type: ignore[no-untyped-def]
    return np.asarray(s.snapshot[FIELD].pos) + np.asarray(belts.depot_for(FIELD).offset)


def test_every_sol_field_has_a_named_depot():
    for fid in belts.FIELD_IDS if hasattr(belts, "FIELD_IDS") else [b for b in BY_ID if BY_ID[b].field]:
        d = belts.depot_for(fid)
        assert d.field_id == fid and d.name
        assert np.linalg.norm(d.offset) == pytest.approx(belts.DEPOT_DISTANCE, rel=1e-6)


def test_sol_dock_and_undock_beside_the_depot():
    w = _sol()
    s = w.sol
    s.ship.pos = s.ship.prev_pos = tuple(_depot_pos(s) + [0.0, 0.0, belts.DEPOT_RADIUS + 300.0])
    s.ship.vel = tuple(s.snapshot[FIELD].vel)
    s.step(w, Controls6(), DT)
    assert s.depot_here is not None and s.can_dock()
    s.ship.vel = tuple(np.asarray(s.snapshot[FIELD].vel) + [0.0, 0.0, 40.0])
    assert not s.can_dock() and s.dock_status()[1]  # too fast
    s.place_beside_depot()
    gap = np.linalg.norm(np.asarray(s.ship.pos) - _depot_pos(s)) - belts.DEPOT_RADIUS
    assert gap == pytest.approx(belts.DEPOT_UNDOCK, abs=1.0)


def test_sol_depot_is_solid():
    w = _sol()
    s = w.sol
    s.ship.pos = s.ship.prev_pos = tuple(_depot_pos(s) + [0.0, 0.0, belts.DEPOT_RADIUS + 60.0])
    s.ship.vel = tuple(np.asarray(s.snapshot[FIELD].vel) + [0.0, 0.0, -15.0])
    s.ship.assist = False
    closest = 1e9
    for _ in range(600):
        s.step(w, Controls6(), DT)
        closest = min(closest, np.linalg.norm(np.asarray(s.ship.pos) - _depot_pos(s)) - belts.DEPOT_RADIUS)
    assert closest > 0.0


def test_sol_rig_anchor_and_collect():
    w = _sol()
    s = w.sol
    rocks = belts.field_rocks(FIELD)
    i = int(np.argmax(rocks.radii))
    rock = np.asarray(s.snapshot[FIELD].pos) + rocks.offsets[i]
    s.ship.pos = s.ship.prev_pos = tuple(rock + [0.0, 0.0, rocks.radii[i] + 100.0])
    s.ship.vel = tuple(s.snapshot[FIELD].vel)
    s.step(w, Controls6(), DT)
    assert s.rig_interaction(w)[0] == ""
    w.ship.cargo.add(RIG_ITEM, 1)
    kind, k, _ = s.rig_interaction(w)
    assert kind == "anchor"
    rig = s.anchor_rig(w, k)
    assert rig.place == s.system and rig.field_id == FIELD
    rig.schedule = "hold"
    w.advance_clock(3600)
    kind, found, text = s.rig_interaction(w)
    assert kind == "collect" and found is rig and "COLLECT" in text
    got = w.rigs.collect(w, rig)
    assert sum(got.taken.values()) + sum(got.royalty.values()) == int(RIG_RATE)


def test_sol_dock_key_is_bound_without_clashes():
    from starbound_remastered.core.config import DEFAULT_BINDINGS, REBINDABLE_ACTIONS, SOL_ACTIONS

    assert "sol_dock" in REBINDABLE_ACTIONS and "sol_dock" in SOL_ACTIONS
    keys = set(DEFAULT_BINDINGS["sol_dock"])
    for action in SOL_ACTIONS:
        if action != "sol_dock":
            assert not keys & set(DEFAULT_BINDINGS.get(action, ())), action


# Scenes: the map's mining sites and the depot's rigs tab ---------------------------------------------------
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


def test_navmap_b_picks_the_nearest_depot(app):
    from starbound_remastered.scenes.flight import FlightScene
    from starbound_remastered.scenes.navmap import NavMapScene

    scene = FlightScene(app, SEED)
    app.start(scene)
    for _ in range(3):
        app.frame(DT)
    nav = NavMapScene(app, scene)
    app.scenes.push(nav)
    sites = nav.mining_sites()
    assert sites and all(contents_of(s).depots for s in sites)
    nav.next_mining_site()
    assert nav.system is sites[0]
    lines = " ".join(str(x) for x in nav.selection())
    assert "Vanecroft" in lines or "VANECROFT" in lines
    app.frame(DT)  # draws headless without error


def test_depot_screen_has_a_rigs_tab_that_buys(app):
    from starbound_remastered.scenes.flight import FlightScene
    from starbound_remastered.scenes.station import DEPOT_TAB_LABELS, RIGS_TAB, StationScene

    scene = FlightScene(app, SEED)
    app.start(scene)
    app.frame(DT)
    w = scene.world
    system = _belt_system(w)
    depot = contents_of(system).depots[0]
    w.place_beside_station(system, depot)
    station = StationScene(app, scene, system, depot)
    app.scenes.push(station)
    assert station.tab_labels == DEPOT_TAB_LABELS and DEPOT_TAB_LABELS[RIGS_TAB] == "Rigs"
    station.tab = RIGS_TAB
    w.credits = 10_000
    rows = station.rows()
    assert rows and rows[0] == ("rig_buy",)
    station.index[RIGS_TAB] = 0
    station.handle_action("ui_confirm")
    assert w.ship.cargo.units(RIG_ITEM) == 1 and w.credits < 10_000
    app.frame(DT)


def test_depots_pay_a_premium_on_ore_without_an_arbitrage_loop():
    from starbound_remastered.content.company import DEPOT_ORE_PREMIUM

    w = SpaceWorld(seed=SEED)
    system = _belt_system(w)
    visit = StationVisit(w, system, contents_of(system).depots[0])
    assert visit._premium("iron") == DEPOT_ORE_PREMIUM > 1.0
    assert visit._premium(RIG_ITEM) == 1.0
    for r in ("iron", "nickel", "silicates", "water_ice"):
        assert visit.buy_price(r) < visit.sell_price(r)  # selling back what you just bought always loses


def test_accepting_a_hail_keeps_the_flight(app):
    """1.8.0 regression: accepting a side-quest hail popped the flight scene too, and the game closed."""
    import pygame

    from starbound_remastered.scenes.flight import FlightScene
    from tests.conftest import key_event

    flight = FlightScene(app, SEED)
    app.start(flight)
    for _ in range(3):
        app.frame(DT)
    log = flight.world.sidequests
    log.hail, log.hail_left = log._make_hail(flight.world), 60.0
    assert log.hail is not None
    flight.answer_hail()
    app.frame(DT)
    assert [s.name for s in app.scenes.stack] == ["FlightScene", "HailScene"]
    app.handle_event(key_event(pygame.K_RETURN, True))
    app.handle_event(key_event(pygame.K_RETURN, False))
    for _ in range(3):
        app.frame(DT)
    assert app.scenes.stack and app.scenes.stack[0] is flight
    assert log.active and log.hail is None
