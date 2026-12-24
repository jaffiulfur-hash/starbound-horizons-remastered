"""Importing saves from the original 2D game: always with fixture copies in tmp_path, never real files."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from starbound_remastered.core.legacy_import import (
    default_legacy_dir,
    free_slots,
    import_save,
    legacy_dir_for,
    scan_legacy,
    suggest_slot,
)
from starbound_remastered.core.saves import SaveError, SaveManager
from starbound_remastered.sim.world import SpaceWorld


def _snapshot(folder: Path) -> dict[str, tuple[bytes, int]]:
    return {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in sorted(folder.rglob("*")) if p.is_file()}


@pytest.fixture
def legacy(tmp_path: Path) -> Path:
    """A fake 2D data dir: slot1 and the autosave valid, slot2 damaged."""
    root = tmp_path / "legacy"
    manager = SaveManager(root / "saves")
    manager.save("slot1", SpaceWorld(seed=11))
    manager.save("autosave", SpaceWorld(seed=22))
    (root / "saves").joinpath("slot2.json").write_text("{not json", encoding="utf-8")
    return root


@pytest.fixture
def target(tmp_path: Path) -> SaveManager:
    return SaveManager(tmp_path / "data" / "saves")


def test_default_legacy_dir_follows_the_original_rules(tmp_path: Path) -> None:
    assert default_legacy_dir({"XDG_DATA_HOME": str(tmp_path)}, "linux") == tmp_path / "starbound-horizons"
    assert default_legacy_dir({"SBH_DATA_DIR": str(tmp_path / "x")}, "linux") == tmp_path / "x"
    assert default_legacy_dir({"APPDATA": str(tmp_path)}, "win32") == tmp_path / "StarboundHorizons"
    assert default_legacy_dir({}, "darwin").name == "StarboundHorizons"
    assert default_legacy_dir({}, "linux").name == "starbound-horizons"


def test_legacy_dir_for_prefers_the_app_setting(tmp_path: Path) -> None:
    class A:
        legacy_dir = tmp_path

    assert legacy_dir_for(A()) == tmp_path


def test_scan_lists_readable_and_damaged_slots(legacy: Path) -> None:
    found = {e.slot: e for e in scan_legacy(legacy)}
    assert set(found) == {"slot1", "slot2", "autosave"}
    assert found["slot1"].readable and found["slot1"].summary.seed == 11
    assert not found["slot2"].readable and "damaged" in found["slot2"].problem


def test_scan_of_a_missing_folder_is_empty(tmp_path: Path) -> None:
    assert scan_legacy(tmp_path / "nothing") == []
    assert not (tmp_path / "nothing").exists()


def test_import_copies_byte_for_byte_and_leaves_the_original_alone(legacy: Path, target: SaveManager) -> None:
    before = _snapshot(legacy)
    summary = import_save(legacy, "slot1", target, "slot1")
    assert summary.seed == 11
    assert target.path("slot1").read_bytes() == (legacy / "saves" / "slot1.json").read_bytes()
    world, _ = target.load("slot1")
    assert world.seed == 11
    assert _snapshot(legacy) == before


def test_import_refuses_damaged_and_missing(legacy: Path, target: SaveManager) -> None:
    before = _snapshot(legacy)
    with pytest.raises(SaveError):
        import_save(legacy, "slot2", target, "slot1")
    with pytest.raises(SaveError):
        import_save(legacy, "slot3", target, "slot1")
    assert not target.path("slot1").exists()
    assert _snapshot(legacy) == before


def test_import_refuses_foreign_and_newer_files(legacy: Path, target: SaveManager) -> None:
    saves = legacy / "saves"
    saves.joinpath("slot3.json").write_text(json.dumps({"format": "something-else"}), encoding="utf-8")
    with pytest.raises(SaveError, match="not a Starbound Horizons save"):
        import_save(legacy, "slot3", target, "slot1")
    doc = json.loads(saves.joinpath("slot1.json").read_text(encoding="utf-8"))
    doc["version"] = 99
    saves.joinpath("slot3.json").write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(SaveError, match="newer version"):
        import_save(legacy, "slot3", target, "slot1")


def test_import_uses_the_backup_when_the_main_file_is_damaged(legacy: Path, target: SaveManager) -> None:
    manager = SaveManager(legacy / "saves")
    manager.save("slot1", SpaceWorld(seed=33))  # the seed-11 save becomes slot1.json.bak
    (legacy / "saves" / "slot1.json").write_text("garbage", encoding="utf-8")
    summary = import_save(legacy, "slot1", target, "slot2")
    assert summary.seed == 11 and not summary.recovered


def test_collisions_need_overwrite_and_keep_a_backup(legacy: Path, target: SaveManager) -> None:
    target.save("slot1", SpaceWorld(seed=99))
    assert suggest_slot(target, "slot1") == "slot2"
    assert free_slots(target) == ["slot2", "slot3"]
    with pytest.raises(SaveError, match="already holds"):
        import_save(legacy, "slot1", target, "slot1")
    assert target.summary("slot1").seed == 99
    import_save(legacy, "slot1", target, "slot1", overwrite=True)
    assert target.summary("slot1").seed == 11
    backup = json.loads(target.backup_path("slot1").read_text(encoding="utf-8"))
    assert backup["summary"]["seed"] == 99


def test_suggestion_when_every_slot_is_taken(target: SaveManager) -> None:
    for slot in ("slot1", "slot2", "slot3"):
        target.save(slot, SpaceWorld(seed=1))
    assert suggest_slot(target, "autosave") is None
    assert suggest_slot(SaveManager(target.directory.parent / "empty"), "autosave") == "slot1"


def test_import_only_into_manual_slots_and_never_into_the_same_folder(legacy: Path) -> None:
    with pytest.raises(SaveError):
        import_save(legacy, "slot1", SaveManager(legacy / "saves"), "slot3")
    with pytest.raises(SaveError):
        import_save(legacy, "slot1", SaveManager(legacy.parent / "x"), "autosave")
