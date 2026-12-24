"""Importing saves from the original 2D game.

The 2D game's data directory is only ever *read*: a legacy save is parsed, validated (format,
version migration, checksum, and a full restore of the world) by the original ``SaveManager``, and
the restored world is written as a new save in the remaster's own directory. A malformed or
foreign file gives a readable error and changes nothing.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from starbound_horizons.core.paths import ENV_DATA_DIR
from starbound_horizons.core.saves import ALL_SLOTS, SLOT_LABELS, SaveError, SaveManager, SaveSummary

log = logging.getLogger(__name__)

ENV_REMASTER_DATA_DIR = "SBH_REMASTERED_DATA_DIR"
REMASTER_SUFFIX = "-remastered"


def legacy_data_dir(platform) -> Path:  # type: ignore[no-untyped-def]
    """Where the 2D game keeps its data (``$SBH_DATA_DIR`` or its default). Never created here."""
    env = os.environ.get(ENV_DATA_DIR)
    return Path(env).expanduser() if env else platform.default_data_dir()


def remaster_data_dir(platform, override: str | None = None) -> Path:  # type: ignore[no-untyped-def]
    """The remaster's own directory: ``--data-dir``, ``$SBH_REMASTERED_DATA_DIR``, or the 2D default + suffix.

    ``$SBH_DATA_DIR`` (the 2D game's override) is deliberately ignored, so the two never share files.
    """
    if override:
        path = Path(override)
    elif os.environ.get(ENV_REMASTER_DATA_DIR):
        path = Path(os.environ[ENV_REMASTER_DATA_DIR])
    else:
        base = platform.default_data_dir()
        path = base.with_name(base.name + REMASTER_SUFFIX)
    path = path.expanduser()
    path.mkdir(parents=True, exist_ok=True)
    return path


@dataclass(frozen=True)
class LegacySlot:
    slot: str
    label: str
    summary: SaveSummary | None
    problem: str


def scan_legacy(legacy_dir: Path) -> list[LegacySlot]:
    """The 2D game's save slots that hold something (readable or not)."""
    manager = SaveManager(legacy_dir / "saves")
    found = []
    for slot in ALL_SLOTS:
        if not manager.path(slot).exists() and not manager.backup_path(slot).exists():
            continue
        found.append(LegacySlot(slot, SLOT_LABELS[slot], manager.summary(slot), manager.problem(slot)))
    return found


def import_save(legacy_dir: Path, slot: str, target: SaveManager, target_slot: str) -> SaveSummary:
    """Validate a legacy slot and write it to ``target_slot``; raises :class:`SaveError` with a reason."""
    if target.directory.resolve() == (legacy_dir / "saves").resolve():
        raise SaveError("the remaster and the 2D game would share a save folder")
    source = SaveManager(legacy_dir / "saves")
    try:
        world, summary = source.load(slot)
    except SaveError:
        raise
    except Exception as error:  # noqa: BLE001 - anything malformed must become a readable error
        log.exception("Legacy save %s could not be restored", slot)
        raise SaveError(f"{SLOT_LABELS.get(slot, slot)} could not be read: {error}") from error
    written = target.save(target_slot, world)
    log.info("Imported 2D save %s (%s) into %s", slot, summary.location, target.path(target_slot))
    return written
