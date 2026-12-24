"""Saves in the Solar System (SHR-022): everything the spec lists survives a save file, older saves load, and
nothing is ever destroyed silently."""

from __future__ import annotations

import json

import pytest

from starbound_remastered.core.saves import SAVE_VERSION, SaveError, SaveManager
from starbound_remastered.sim.sol.eva import EvaControls
from starbound_remastered.sim.sol.flight import Controls6
from starbound_remastered.sim.sol.session import SolSession
from tests.test_lunar import DT, moon_world, place, settle


def moonwalk():  # type: ignore[no-untyped-def]
    world, s, up = moon_world()
    place(s, up, 5.0, -0.5)
    settle(world, s)
    assert s.landed is not None
    assert s.start_eva(world) == ""
    for _ in range(int(6 / DT)):
        s.step(world, Controls6(), DT, EvaControls(forward=1.0))
    for _ in range(int(3 / DT)):
        s.step(world, Controls6(), DT, EvaControls())
    assert s.eva.grounded
    s.eva.take_sample()
    s.eva.o2 = s.eva.o2 * 0.2  # past the low-oxygen warning
    s.step(world, Controls6(), DT, EvaControls())
    assert ("oxygen", "low") in s.eva.alarms
    world.record_sol_observation("Andromeda Galaxy", "dso")
    return world, s


def test_a_save_file_keeps_everything_the_spec_lists(tmp_path) -> None:  # type: ignore[no-untyped-def]
    world, s = moonwalk()
    world.systems.fuel.value = 37.25
    s.target = "earth"
    saves = SaveManager(tmp_path)
    saves.save("slot1", world)
    back, _ = saves.load("slot1")
    b = back.sol
    assert b is not None
    # The ship: position, orientation, linear and angular velocity, fuel, the clock and the body it is on.
    assert b.ship.pos == pytest.approx(s.ship.pos) and b.ship.vel == pytest.approx(s.ship.vel)
    assert b.ship.q == pytest.approx(s.ship.q) and b.ship.omega == pytest.approx(s.ship.omega)
    assert back.systems.fuel.value == pytest.approx(37.25)
    assert b.t == pytest.approx(s.t) and b.target == "earth"
    assert b.landed is not None and b.landed.body == "moon" and b.landed.rel == pytest.approx(s.landed.rel)
    assert b.gear_down == s.gear_down and b.landings == s.landings
    # The astronaut: where they stand, their oxygen and their samples.
    assert b.eva is not None
    assert b.eva.pos == pytest.approx(s.eva.pos) and b.eva.o2 == pytest.approx(s.eva.o2)
    assert [(x.geology, x.resource) for x in b.eva.samples] == [(x.geology, x.resource) for x in s.eva.samples]
    assert len(b.eva.samples) == 1 and len(b.footprints) == len(s.footprints)
    # What has been found, and the seeds everything procedural comes from.
    assert set(back.journal.entries) == set(world.journal.entries)
    assert any("ANDROMEDA" in e.name for e in back.journal.entries.values())
    assert back.seed == world.seed
    assert b.eva.alarms == s.eva.alarms and b.eva.stride == pytest.approx(s.eva.stride)
    # A loaded game carries on the same way every time (determinism). Loading stands the walker still on the
    # ground, so two loads of one save are compared, not the save against the game that wrote it.
    again, _ = saves.load("slot1")
    for a, ses in ((back, b), (again, again.sol)):
        for _ in range(60):
            ses.step(a, Controls6(), DT, EvaControls(forward=1.0, lope=True))
    assert again.sol.eva.pos == b.eva.pos and again.sol.t == b.t


def test_a_session_from_before_the_lunar_frontier_loads() -> None:
    """Version 1.4 wrote only the flight state: everything newer takes its default."""
    world, s, _ = moon_world()
    full = s.to_dict()
    old = {k: full[k] for k in ("t", "pos", "vel", "q", "assist", "hold", "target")}
    back = SolSession.from_dict(old)
    assert back.ship.pos == pytest.approx(s.ship.pos) and back.ship.omega == (0.0, 0.0, 0.0)
    assert back.system == "sol" and back.eva is None and back.landed is None and not back.footprints


def test_a_newer_save_is_refused_and_left_alone(tmp_path) -> None:  # type: ignore[no-untyped-def]
    world, _ = moonwalk()
    saves = SaveManager(tmp_path)
    saves.save("slot2", world)
    path = saves.path("slot2")
    doc = json.loads(path.read_text())
    doc["version"] = SAVE_VERSION + 1
    path.write_text(json.dumps(doc))
    before = path.read_bytes()
    with pytest.raises(SaveError):
        saves.load("slot2")
    assert path.read_bytes() == before
    assert "newer" in saves.problem("slot2")
