"""Importing 2D saves: validated, written to a new file, and the 2D files never change."""

import hashlib
import json

import pytest

from starbound_horizons.core.saves import SaveError, SaveManager
from starbound_horizons.sim.world import SpaceWorld

from remastered.legacy_import import import_save, legacy_data_dir, remaster_data_dir, scan_legacy


def _digest(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.rglob("*")) if p.is_file()}


@pytest.fixture
def legacy(tmp_path):
    folder = tmp_path / "legacy"
    world = SpaceWorld(seed=4242)
    world.credits = 777
    SaveManager(folder / "saves").save("slot2", world)
    return folder


def test_valid_save_is_imported_into_a_new_file(legacy, tmp_path):
    before = _digest(legacy)
    target = SaveManager(tmp_path / "remaster" / "saves")
    summary = import_save(legacy, "slot2", target, "slot1")
    assert summary.credits == 777 and summary.seed == 4242
    world, _ = target.load("slot1")
    assert world.credits == 777
    assert _digest(legacy) == before  # read only


def test_scan_lists_slots_and_problems(legacy):
    (legacy / "saves" / "slot3.json").write_text("{broken")
    found = {s.slot: s for s in scan_legacy(legacy)}
    assert found["slot2"].summary is not None
    assert found["slot3"].summary is None and "damaged" in found["slot3"].problem


@pytest.mark.parametrize("content, reason", [
    ("{not json", "not valid JSON"),
    (json.dumps({"format": "something-else"}), "not a Starbound Horizons save"),
    (json.dumps({"format": "starbound-horizons-save", "version": 99, "world": {}}), "newer"),
])
def test_malformed_saves_are_refused_cleanly(tmp_path, content, reason):
    legacy = tmp_path / "legacy"
    (legacy / "saves").mkdir(parents=True)
    (legacy / "saves" / "slot1.json").write_text(content)
    before = _digest(legacy)
    target = SaveManager(tmp_path / "remaster" / "saves")
    with pytest.raises(SaveError) as error:
        import_save(legacy, "slot1", target, "slot1")
    assert reason.lower() in str(error.value).lower()
    assert not target.path("slot1").exists()
    assert _digest(legacy) == before


def test_tampered_world_fails_the_checksum(legacy, tmp_path):
    path = legacy / "saves" / "slot2.json"
    doc = json.loads(path.read_text())
    doc["world"]["credits"] = 10 ** 9
    path.write_text(json.dumps(doc))
    with pytest.raises(SaveError, match="checksum"):
        import_save(legacy, "slot2", SaveManager(tmp_path / "r" / "saves"), "slot1")


def test_refuses_to_share_a_folder(legacy):
    with pytest.raises(SaveError):
        import_save(legacy, "slot2", SaveManager(legacy / "saves"), "slot1")


def test_data_directories_are_separate(tmp_path, monkeypatch):
    from starbound_horizons.platform.desktop import DesktopPlatform

    monkeypatch.delenv("SBH_DATA_DIR", raising=False)
    monkeypatch.delenv("SBH_REMASTERED_DATA_DIR", raising=False)
    platform = DesktopPlatform({"XDG_DATA_HOME": str(tmp_path)}, "linux")
    legacy = legacy_data_dir(platform)
    ours = remaster_data_dir(platform)
    assert legacy != ours and ours.name == legacy.name + "-remastered"
    assert not legacy.exists()  # looking for 2D saves never creates the 2D folder
    monkeypatch.setenv("SBH_DATA_DIR", str(tmp_path / "custom2d"))
    assert remaster_data_dir(platform) == ours  # the 2D override is not followed


def test_import_menu(tmp_path, legacy):
    import pygame

    from tests_remastered.conftest import make_app

    app = make_app(tmp_path / "app", legacy_dir=legacy)
    try:
        title = app.scenes.top
        item = next(i for i in title.menu.items if i.label == "Import 2D Saves")
        assert item.enabled
        title.open_import()
        app.scenes.apply_pending()
        scene = app.scenes.top
        scene.menu.items[0].on_select()
        assert app.saves.summary("slot1") is not None
        assert "IMPORTED" in scene.message
    finally:
        app.shutdown()
        pygame.display.init()
