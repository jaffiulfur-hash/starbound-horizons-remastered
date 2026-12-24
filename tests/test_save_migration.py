"""Phase 1b: save format 2 (real scale) and the migration of format 1 (compressed galaxy) saves.

A format 1 document is built the way the old game wrote one: the same snapshot, with every galaxy-scale
position in the compressed map's units (a sector 6,144 units across) and the ship's position as plain
``pos``. Loading it must keep everything the player has, move the ship beside a station, say so, and keep
the old file for good when the slot is next written.
"""

import copy
import json

import pytest
from pygame.math import Vector2

from starbound_remastered.core.saves import SAVE_FORMAT, SaveError, SaveManager, checksum
from starbound_remastered.sim import legacy_scale
from starbound_remastered.sim.frames import GalacticPosition
from starbound_remastered.sim.navigation import sector_coords_of
from starbound_remastered.sim.scale import SECTOR_SCALE
from starbound_remastered.sim.ship import ShipControls
from starbound_remastered.sim.snapshot import capture_world, restore_world
from starbound_remastered.sim.world import SpaceWorld


def legacy_snapshot(world: SpaceWorld) -> dict:
    """``world`` as the compressed-scale game stored it."""
    data = copy.deepcopy(capture_world(world))
    del data["scale"]
    ship = data["ship"]
    x, y, _ = GalacticPosition.from_json(ship.pop("at")).absolute()
    ship["pos"] = [x / SECTOR_SCALE, y / SECTOR_SCALE]
    for group in ("active", "history"):
        for mission in data["missions"].get(group, []):
            if mission.get("target_pos") is not None:
                mission["target_pos"] = [v / SECTOR_SCALE for v in mission["target_pos"]]
    for raw in data["navigation"].get("route", []):
        raw["x"], raw["y"] = raw["x"] / SECTOR_SCALE, raw["y"] / SECTOR_SCALE
        if "standoff" in raw:
            raw["standoff"] = 900.0  # the old game's units: meaningless now, recomputed on load
    for market in data.get("markets", []):
        market["position"] = [v / SECTOR_SCALE for v in market["position"]]
    return data


def write_v1(saves: SaveManager, slot: str, world: SpaceWorld) -> dict:
    snapshot = legacy_snapshot(world)
    document = {"format": SAVE_FORMAT, "version": 1, "game_version": "1.4.1", "saved_at": "2026-12-01T10:00:00+00:00",
                "summary": {"game_time": world.elapsed, "credits": world.credits, "location": "Somewhere",
                            "seed": world.seed, "discoveries": len(world.journal.entries)},
                "world": snapshot, "checksum": checksum(snapshot)}
    saves.directory.mkdir(parents=True, exist_ok=True)
    saves.path(slot).write_text(json.dumps(document, indent=1, sort_keys=True), encoding="utf-8")
    return document


@pytest.fixture
def world() -> SpaceWorld:
    w = SpaceWorld(seed=1234)
    w.credits = 98765
    w.ship.cargo.add("iron", 7)
    system = w.home
    w.nav.set_destination(w.nav.system_waypoint(system))
    return w


def test_a_format_1_save_loads_at_real_scale_and_keeps_everything(tmp_path, world):
    saves = SaveManager(tmp_path)
    old = write_v1(saves, "slot1", world)
    loaded, summary = saves.load("slot1")
    assert loaded.credits == 98765 and loaded.ship.cargo.units("iron") == 7
    assert len(loaded.journal.entries) == len(world.journal.entries)
    assert loaded.migration_note == legacy_scale.RELOCATION_NOTE
    # Beside a station, at rest with it, in the same part of the galaxy as before.
    assert loaded.near_station(5000.0)
    loaded.step(ShipControls(), 1 / 60)  # (the local frame is found on the first step)
    assert loaded.ship.rel_speed < 1.0 and loaded.ship.frame_name
    before = Vector2(old["world"]["ship"]["pos"]) * SECTOR_SCALE
    assert sector_coords_of(*loaded.galactic(loaded.ship.pos)) == sector_coords_of(before.x, before.y)
    # Galaxy-scale places point at the same things: the route still leads to the home system.
    route = loaded.nav.route
    assert route and route[0].system_id == world.home.id
    assert route[0].pos.distance_to(world.home.galactic) < 1e3
    assert route[0].standoff > 1e9  # worked out again in metres, past the system's edge
    # The file itself is untouched until the slot is written again.
    assert json.loads(saves.path("slot1").read_text())["version"] == 1


def test_writing_the_slot_again_keeps_the_old_file_for_good(tmp_path, world):
    saves = SaveManager(tmp_path)
    write_v1(saves, "slot1", world)
    original = saves.path("slot1").read_text()
    loaded, _ = saves.load("slot1")
    saves.save("slot1", loaded)
    archive = saves.archive_path("slot1", 1)
    assert archive.exists() and archive.read_text() == original
    assert json.loads(saves.path("slot1").read_text())["version"] == 2
    saves.save("slot1", loaded)  # later saves leave the archive alone
    assert archive.read_text() == original
    again, _ = saves.load("slot1")
    assert again.migration_note == ""  # moved once, not on every load
    assert again.ship_galactic.distance_to(loaded.ship_galactic) < 1e-3


def test_a_damaged_format_1_save_is_refused_not_rewritten(tmp_path, world):
    saves = SaveManager(tmp_path)
    document = write_v1(saves, "slot2", world)
    document["world"]["credits"] = 10**9  # tampered: the checksum no longer matches
    text = json.dumps(document)
    saves.path("slot2").write_text(text, encoding="utf-8")
    with pytest.raises(SaveError):
        saves.load("slot2")
    assert saves.path("slot2").read_text() == text


def test_format_2_round_trip_is_exact(tmp_path):
    saves = SaveManager(tmp_path)
    w = SpaceWorld(seed=77)
    w.ship.pos += Vector2(1234.5678, -9876.5432)
    saves.save("slot3", w)
    loaded, _ = saves.load("slot3")
    assert loaded.ship_galactic.distance_to(w.ship_galactic) < 1e-6
    assert loaded.migration_note == "" and json.loads(saves.path("slot3").read_text())["version"] == 2
    assert not saves.archive_path("slot3", 1).exists()


def test_server_stored_worlds_are_upgraded_too(world):
    """The multiplayer server keeps bare snapshots: restoring an old one upgrades it the same way."""
    restored = restore_world(legacy_snapshot(world))
    assert restored.credits == 98765 and restored.near_station(5000.0)
    assert restored.migration_note == legacy_scale.RELOCATION_NOTE
