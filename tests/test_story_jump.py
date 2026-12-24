"""The story jump: one jump, any distance, straight to the current story or side-quest objective, so the
campaign isn't a long ride between its sites."""

from __future__ import annotations

import pytest
from pygame.math import Vector2

from starbound_remastered.core import config
from starbound_remastered.sim import sidequests
from starbound_remastered.sim.navigation import (
    ARRIVAL_RANGE,
    STORY_JUMP_CHARGE,
    STORY_JUMP_FUEL,
    STORY_JUMP_PARK,
    JumpCancelled,
    JumpCompleted,
)
from starbound_remastered.sim.planet.planetfall import ENTRY_ALTITUDE
from starbound_remastered.sim.ship import ShipControls
from starbound_remastered.sim.snapshot import capture_world, restore_world
from starbound_remastered.sim.world import SpaceWorld

DT = 1 / 60
pytestmark = pytest.mark.campaign


def run(world: SpaceWorld, seconds: float) -> list:
    events = []
    for _ in range(int(seconds * 60)):
        world.step(ShipControls(), DT)
        events += world.nav_events
        world.story.drain()
        world.sidequests.drain()
    return events


def at_step(world: SpaceWorld, kind: str, chapter_limit: int = 12) -> None:
    """Run the campaign (skipping its waits and the steps that need a pilot) until a step of ``kind`` with a
    place far away is current."""
    story = world.story
    for _ in range(600):
        if not story.begun:
            story.wait = 0.0
        step = story.current_step
        if step is not None and step.kind == kind:
            leg, reason = world.story_jump_status()
            if leg is not None and not reason:
                return
        if step is None or step.kind in ("talk", "cutscene", "wait"):
            run(world, 1.0)
            continue
        assert story.current is not None and story.current.number <= chapter_limit
        wp = story.waypoint(step.target) if step.target else None
        if step.kind == "dock" and wp is not None:
            story.notify(world, "docked", wp.id)
        elif step.kind == "land" and wp is not None:
            story.notify(world, "landed", wp.id)
        else:  # goto, hold, destroy, contact...: as if flown and done
            story._complete_step(world, story.current, step)
            world.combat.clear()
        run(world, 0.2)
    raise AssertionError(f"no {kind} step found")


def test_a_story_jump_goes_straight_to_a_far_objective_and_completes_it() -> None:
    w = SpaceWorld(seed=4321)
    at_step(w, "goto")
    step = w.story.current_step
    label, wp = w.story_objective()
    assert label == "STORY"
    leg, _ = w.story_jump_status()
    assert leg.sectors > 1.5  # beyond the cruise drive: the normal route would be several jumps and a flight
    fuel, clock = w.systems.fuel.value, w.elapsed
    assert w.start_story_jump() == ""
    events = run(w, STORY_JUMP_CHARGE + 0.5)
    assert any(isinstance(e, JumpCompleted) and e.leg.kind == "story" for e in events)
    assert w.story.current_step is not step  # arrived: the goto step is done
    assert fuel - w.systems.fuel.value == pytest.approx(STORY_JUMP_FUEL, abs=0.5)
    assert w.elapsed - clock > leg.sectors * 15  # the trip still takes the jump's time in transit


def test_a_story_jump_to_a_station_ends_alongside_it_ready_to_dock() -> None:
    w = SpaceWorld(seed=4321)
    at_step(w, "dock")
    _, wp = w.story_objective()
    w.start_story_jump()
    run(w, STORY_JUMP_CHARGE + 0.5)
    system, station = w.find_station(wp.id)
    assert w.ship.pos.distance_to(station.position(system.pos, w.elapsed)) < station.radius + 500
    assert (w.ship.vel - station.velocity(w.elapsed)).length() < 1.0
    assert w.check_docking().station_id == wp.id


def test_a_story_jump_to_a_world_parks_in_orbit_above_planetfall() -> None:
    w = SpaceWorld(seed=4321)
    at_step(w, "land")
    _, wp = w.story_objective()
    w.start_story_jump()
    run(w, STORY_JUMP_CHARGE + 0.5)
    reading = w.find_world(wp.id)
    assert ENTRY_ALTITUDE < reading.distance <= ARRIVAL_RANGE
    assert reading.distance == pytest.approx(STORY_JUMP_PARK, rel=0.05)
    run(w, 30.0)  # in orbit: it doesn't fall into planetfall
    assert w.planetfall is None and w.find_world(wp.id).distance > ENTRY_ALTITUDE


def test_side_quests_get_the_story_jump_too() -> None:
    w = SpaceWorld(seed=4321)
    w.story.enabled = False
    station = w.home_station
    giver = w.nav.body_waypoint(w.home, station.id, station.name, "station")
    for n in range(40):
        quest = sidequests.bind(w, sidequests.content.make_id("anomaly", n), giver, Vector2(w.home.pos), "station")
        if quest is not None:
            break
    w.sidequests.accept(w, quest)
    run(w, 1.0)
    found = w.story_objective()
    assert found is not None and found[0] == "SIDE QUEST"
    if w.story_jump_status()[1] == "":
        assert w.start_story_jump() == ""
        events = run(w, STORY_JUMP_CHARGE + 0.5)
        assert any(isinstance(e, JumpCompleted) for e in events)


def test_the_story_jump_refuses_and_cancels_when_it_should() -> None:
    w = SpaceWorld(seed=4321)
    w.story.enabled = False
    assert w.story_jump_status() == (None, "NO STORY OR SIDE-QUEST OBJECTIVE TO JUMP TO")
    w.story.enabled = True
    at_step(w, "goto")
    w.systems.fuel.value = 1.0
    assert "NOT ENOUGH FUEL" in w.start_story_jump()
    w.systems.fuel.value = 100.0
    assert w.start_story_jump() == ""
    assert w.save_blocker() == ""  # the easier rules (1.9.0): the charge is simply not saved
    w.story.enabled = False  # no objective any more, mid-charge (a next step at the same place keeps it)
    events = run(w, 1.0)
    assert any(isinstance(e, JumpCancelled) for e in events) and w.jump_charge is None
    w.enter_sol()
    assert w.story_jump_status()[0] is None


def test_a_story_jump_in_progress_is_never_saved_and_loads_cleanly() -> None:
    w = SpaceWorld(seed=4321)
    at_step(w, "goto")
    run(w, 0.5)
    loaded = restore_world(capture_world(w))
    assert loaded.jump_charge is None and loaded.story_jump_to is None
    assert loaded.story_objective()[1].id == w.story_objective()[1].id


def test_the_story_jump_key_does_not_clash() -> None:
    assert config.DEFAULT_BINDINGS["story_jump"] == ["b"]
    taken = {k for a in config.exclusive_group("story_jump") if a != "story_jump"
             for k in config.DEFAULT_BINDINGS.get(a, [])}
    assert "b" not in taken
