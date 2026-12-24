"""1.9.1, the mining rig's scheduler: a rig cuts nonstop, the company's hauler sells its ore at the field's depot
every game hour and pays the pilot (or holds it for pickup), and its tug moves it to the next free rock of its
field when one is spent. Plus the "anchor here" marker, the longer anchor reach and the 3 key with a rig aboard."""

from __future__ import annotations

import numpy as np
import pytest
from pygame.math import Vector2

from starbound_remastered.content.company import HAUL_INTERVAL, RIG_CAPACITY, RIG_ITEM, RIG_RATE, RIG_REACH
from starbound_remastered.sim import rigs as rigs_module
from starbound_remastered.sim.rigs import RigLog, RigMoved, RigsSold, depot_visit
from starbound_remastered.sim.snapshot import capture_world, restore_world
from starbound_remastered.sim.sol import belts
from starbound_remastered.sim.sol.flight import Controls6
from starbound_remastered.sim.universe.starsystem import contents_of
from starbound_remastered.sim.world import SpaceWorld

DT = 1 / 60
SEED = 4242
DATE = 1798372800.0  # 2026-12-27 12:00 UTC
FIELD = "field-koronis"


def _belt_system(w: SpaceWorld):  # type: ignore[no-untyped-def]
    return next(s for s in w.nearby_systems() if contents_of(s).depots)


def _rigged(w: SpaceWorld):  # type: ignore[no-untyped-def]
    """A rig anchored on the nearest free rock of the first belt system (the ship flown there)."""
    system = _belt_system(w)
    depot = contents_of(system).depots[0]
    w.place_beside_station(system, depot)
    gap, system, belt, i, rock = w.nearest_rig_rock(free=True)
    p = rock.position(system.pos, w.elapsed)
    w.ship.pos.update(p + Vector2(rock.radius + 100.0, 0.0))
    w.ship.prev_pos.update(w.ship.pos)
    w.ship.vel.update(rock.velocity(w.elapsed))
    w.ship.cargo.add(RIG_ITEM, 1)
    kind, near, _ = w.rig_interaction()
    assert kind == "anchor"
    return w.anchor_rig(near)


def test_new_rigs_auto_sell_every_game_hour_and_pay_the_pilot():
    w = SpaceWorld(seed=SEED)
    rig = _rigged(w)
    assert rig.schedule == "sell"
    credits = w.credits
    visit = depot_visit(w, rig)
    assert visit is not None and visit.station.kind == "mining_depot"
    w.advance_clock(3 * HAUL_INTERVAL + 600)
    w.rigs.update(w)
    events = w.rigs.take_events()
    sold = [e for e in events if isinstance(e, RigsSold)]
    assert sold and sold[0].credits == w.credits - credits > 0
    assert sold[0].units == pytest.approx(3 * RIG_RATE * 0.9, abs=3)  # three hauls, less the 10% royalty
    assert rig.earned == sold[0].credits
    assert rig.held < RIG_RATE  # only the part-hour since the last haul waits
    assert rig.cut == int(3 * RIG_RATE + 600 * RIG_RATE / 3600)


def test_hold_keeps_the_ore_for_pickup_and_pays_nothing():
    w = SpaceWorld(seed=SEED)
    rig = _rigged(w)
    w.rigs.set_schedule(w, rig, "hold")
    credits = w.credits
    w.advance_clock(100 * HAUL_INTERVAL)
    w.rigs.update(w)
    assert w.credits == credits and rig.held == min(RIG_CAPACITY, rig.total)


def test_the_tug_moves_a_spent_rig_to_a_fresh_rock_and_it_mines_on():
    w = SpaceWorld(seed=SEED)
    rig = _rigged(w)
    first = rig.rock_id
    w.mining.mined[first] = rig.total - 5  # nearly cut out
    w.advance_clock(2 * HAUL_INTERVAL)
    w.rigs.update(w)
    events = w.rigs.take_events()
    assert any(isinstance(e, RigMoved) and not e.stopped for e in events)
    assert rig.rock_id != first and first in w.mining.destroyed and rig.moves == 1
    assert rig.status(w.mining) == "AUTO-SELLING"
    cut = rig.cut
    w.advance_clock(HAUL_INTERVAL)
    w.rigs.update(w)
    assert rig.cut >= cut + int(RIG_RATE) - 1  # cutting the new rock
    p = w.rig_position(rig)
    assert p is not None  # the new rock is a real one of the field, where the rig now is


def test_a_worked_out_field_stops_the_rig_once(monkeypatch):
    w = SpaceWorld(seed=SEED)
    rig = _rigged(w)
    monkeypatch.setattr(rigs_module, "next_rock", lambda world, rig, claimed: None)
    w.mining.mined[rig.rock_id] = rig.total - 1
    w.advance_clock(2 * HAUL_INTERVAL)
    w.rigs.update(w)
    w.advance_clock(2 * HAUL_INTERVAL)
    w.rigs.update(w)
    stops = [e for e in w.rigs.take_events() if isinstance(e, RigMoved) and e.stopped]
    assert len(stops) == 1 and rig.worked_out and rig.status(w.mining) == "FIELD WORKED OUT"


def test_a_long_jump_in_time_is_worked_out_in_hauls():
    w = SpaceWorld(seed=SEED)
    rig = _rigged(w)
    credits = w.credits
    w.advance_clock(500 * HAUL_INTERVAL)
    w.rigs.update(w)
    assert w.credits > credits
    assert rig.hauled == pytest.approx(rig.anchored + 500 * HAUL_INTERVAL)


def test_schedule_and_earnings_are_saved_and_old_rigs_join_the_scheduler():
    w = SpaceWorld(seed=SEED)
    rig = _rigged(w)
    w.advance_clock(2 * HAUL_INTERVAL)
    w.rigs.update(w)
    w.rigs.set_schedule(w, rig, "hold")
    back = restore_world(capture_world(w)).rigs.rigs[0]
    assert (back.schedule, back.earned, back.moves) == ("hold", rig.earned, rig.moves)
    old = rig.to_dict()
    for key in ("schedule", "hauled", "earned", "moves", "worked_out"):
        old.pop(key)
    loaded = RigLog.from_dict({"serial": 1, "rigs": [old]}).rigs[0]
    assert loaded.schedule == "sell" and loaded.hauled < 0


def test_a_sol_rig_sells_at_its_depot():
    w = SpaceWorld(seed=SEED)
    w.enter_sol(now=DATE)
    s = w.sol
    rocks = belts.field_rocks(FIELD)
    i = int(np.argmax(rocks.radii))
    rock = np.asarray(s.snapshot[FIELD].pos) + rocks.offsets[i]
    s.ship.pos = s.ship.prev_pos = tuple(rock + [0.0, 0.0, rocks.radii[i] + 100.0])
    s.ship.vel = tuple(s.snapshot[FIELD].vel)
    s.step(w, Controls6(), DT)
    w.ship.cargo.add(RIG_ITEM, 1)
    kind, k, _ = s.rig_interaction(w)
    rig = s.anchor_rig(w, k)
    credits = w.credits
    w.advance_clock(2 * HAUL_INTERVAL)
    w.rigs.update(w)
    assert w.credits > credits and rig.earned == w.credits - credits
    assert depot_visit(w, rig).station.id == belts.depot_for(FIELD).id


def test_the_anchor_reach_is_two_kilometres_and_the_nearest_free_rock_is_found():
    assert RIG_REACH == 2000.0
    w = SpaceWorld(seed=SEED)
    rig = _rigged(w)
    nearest = w.nearest_rig_rock(free=True)
    assert nearest is not None and nearest[4].id != rig.rock_id  # a rigged rock is not offered again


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


def test_with_a_rig_aboard_the_hud_marks_a_rock_and_3_flies_there(app):
    from starbound_remastered.scenes.flight import FlightScene

    scene = FlightScene(app, SEED)
    app.start(scene)
    app.scenes.apply_pending()
    w = scene.world
    system = _belt_system(w)
    w.place_beside_station(system, contents_of(system).depots[0])
    w.ship.cargo.add(RIG_ITEM, 1)
    scene.update(DT)
    assert scene.rig_rock is not None
    scene.handle_action("mining_site")
    order = scene.autopilot.order
    assert order is not None and order.kind == "approach" and order.target.id == scene.rig_rock[4].id
    assert "ROCK FOR YOUR RIG" in scene.notices[-1].text
    scene.handle_action("mining_site")  # again: the mining sites as before
    assert w.nav.route


def test_the_flight_scene_announces_the_haulers_sales(app):
    from starbound_remastered.scenes.flight import RIG_SERVICE_SECONDS, FlightScene

    scene = FlightScene(app, SEED)
    app.start(scene)
    app.scenes.apply_pending()
    _rigged(scene.world)
    scene.world.advance_clock(2 * HAUL_INTERVAL)
    scene.update(RIG_SERVICE_SECONDS + 0.01)
    assert any("ORE SOLD AT THE DEPOTS" in n.text for n in scene.notices)


def test_the_depot_screen_switches_a_rigs_schedule(app):
    from starbound_remastered.scenes.flight import FlightScene
    from starbound_remastered.scenes.station import RIGS_TAB, StationScene

    scene = FlightScene(app, SEED)
    app.start(scene)
    app.frame(DT)
    w = scene.world
    rig = _rigged(w)
    system = _belt_system(w)
    depot = contents_of(system).depots[0]
    w.place_beside_station(system, depot)
    station = StationScene(app, scene, system, depot)
    app.scenes.push(station)
    app.scenes.apply_pending()
    station.tab = RIGS_TAB
    rows = station.rows()
    station.index[RIGS_TAB] = rows.index(("rig", rig))
    station.handle_action("ui_confirm")
    assert rig.schedule == "hold"
    station.handle_action("ui_confirm")
    assert rig.schedule == "sell"
    app.frame(DT)
