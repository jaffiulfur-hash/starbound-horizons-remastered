"""Importing saves from the original 2D game (``starbound-horizons 0.1.0``).

The 2D game writes ``SAVE_FORMAT`` version 1, which this edition reads through its migration chain
(version 1 is the compressed galaxy; version 2, real scale, is what this edition writes). Importing is a copy:
the legacy slot is first validated by loading it completely with a :class:`SaveManager` pointed at
the legacy folder (format, version migration, checksum and a full restore of the world), and then
the exact file that loaded is copied into one of this edition's slots.

The legacy folder is only ever **read**: nothing there is created, changed, moved or deleted. A
malformed or foreign file gives a readable :class:`SaveError` and changes nothing.
"""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from starbound_remastered.core.fileio import write_text_atomic
from starbound_remastered.core.saves import ALL_SLOTS, MANUAL_SLOTS, SLOT_LABELS, SaveError, SaveManager, SaveSummary

log = logging.getLogger(__name__)

#: The original game's data-directory override (its ``core/paths.ENV_DATA_DIR``).
LEGACY_ENV_DATA_DIR = "SBH_DATA_DIR"


def default_legacy_dir(environ: Mapping[str, str] | None = None, system: str | None = None) -> Path:
    """Where the original 2D game keeps its data, computed as it does (never created here).

    ``$SBH_DATA_DIR`` if set, else ``%APPDATA%\\StarboundHorizons`` on Windows,
    ``~/Library/Application Support/StarboundHorizons`` on macOS and
    ``$XDG_DATA_HOME/starbound-horizons`` (usually ``~/.local/share/starbound-horizons``) elsewhere.
    """
    env = os.environ if environ is None else environ
    system = sys.platform if system is None else system
    if env.get(LEGACY_ENV_DATA_DIR):
        return Path(env[LEGACY_ENV_DATA_DIR]).expanduser()
    if system.startswith("win"):
        base = env.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
        return Path(base) / "StarboundHorizons"
    if system == "darwin":
        return Path.home() / "Library" / "Application Support" / "StarboundHorizons"
    base = env.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base).expanduser() / "starbound-horizons"


def legacy_dir_for(app) -> Path:  # type: ignore[no-untyped-def]
    """``app.legacy_dir`` (``--legacy-dir``) when set, else the original game's default."""
    chosen = getattr(app, "legacy_dir", None)
    return Path(chosen).expanduser() if chosen else default_legacy_dir()


def legacy_saves_dir(legacy_dir: Path) -> Path:
    return Path(legacy_dir) / "saves"


@dataclass(frozen=True)
class LegacySlot:
    """A legacy slot that holds something: its summary, or why it can't be read."""

    slot: str
    summary: SaveSummary | None
    problem: str

    @property
    def label(self) -> str:
        return SLOT_LABELS[self.slot]

    @property
    def readable(self) -> bool:
        return self.summary is not None


def scan_legacy(legacy_dir: Path) -> list[LegacySlot]:
    """The original game's slots that hold a file (readable or not), in slot order. Read-only."""
    source = SaveManager(legacy_saves_dir(legacy_dir))
    found: list[LegacySlot] = []
    if not source.directory.is_dir():
        return found
    for slot in ALL_SLOTS:
        if not source.path(slot).exists() and not source.backup_path(slot).exists():
            continue
        summary = source.summary(slot)
        problem = "" if summary is not None else (source.problem(slot) or f"{SLOT_LABELS[slot]} can't be read")
        found.append(LegacySlot(slot, summary, problem))
    return found


def slot_is_free(target: SaveManager, slot: str) -> bool:
    return not target.path(slot).exists() and not target.backup_path(slot).exists()


def free_slots(target: SaveManager) -> list[str]:
    """This edition's manual slots with nothing in them (not even a backup)."""
    return [slot for slot in MANUAL_SLOTS if slot_is_free(target, slot)]


def suggest_slot(target: SaveManager, legacy_slot: str) -> str | None:
    """Where to import ``legacy_slot`` without overwriting anything: the same manual slot if it's free,
    else the first free manual slot; ``None`` when all three are taken (the player must choose)."""
    free = free_slots(target)
    if legacy_slot in free:
        return legacy_slot
    return free[0] if free else None


def _same_folder(a: Path, b: Path) -> bool:
    try:
        return a.resolve() == b.resolve()
    except OSError:
        return False


def import_save(legacy_dir: Path, slot: str, target: SaveManager, target_slot: str,
                overwrite: bool = False) -> SaveSummary:
    """Validate legacy ``slot`` and copy it, byte for byte, into ``target_slot`` of ``target``.

    Raises :class:`SaveError` with a readable reason when the legacy save is missing, damaged, foreign
    or from a newer game, when ``target_slot`` already holds a save and ``overwrite`` is false, or when
    the copy can't be written. A valid save that is overwritten is kept as the slot's backup, as an
    ordinary save would do. Returns the imported slot's summary as this edition reads it.
    """
    if slot not in ALL_SLOTS:
        raise SaveError(f"unknown legacy slot {slot!r}")
    if target_slot not in MANUAL_SLOTS:
        raise SaveError(f"saves can only be imported into {', '.join(SLOT_LABELS[s] for s in MANUAL_SLOTS)}")
    source = SaveManager(legacy_saves_dir(legacy_dir))
    if _same_folder(source.directory, target.directory):
        raise SaveError("the original game and this edition would share a save folder")
    if not overwrite and not slot_is_free(target, target_slot):
        raise SaveError(f"{SLOT_LABELS[target_slot]} already holds a save")
    try:
        _world, summary = source.load(slot)  # validates everything, reads only
    except SaveError:
        raise
    except Exception as error:  # noqa: BLE001 - anything malformed must become a readable error
        log.exception("Legacy save %s could not be restored", slot)
        raise SaveError(f"{SLOT_LABELS[slot]} could not be read: {error}") from error
    origin = source.backup_path(slot) if summary.recovered else source.path(slot)
    try:
        text = origin.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise SaveError(f"could not read {origin.name}: {error}") from error
    destination = target.path(target_slot)
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists() and target.summary(target_slot) is not None \
                and not target.summary(target_slot).recovered:  # type: ignore[union-attr]
            write_text_atomic(target.backup_path(target_slot), destination.read_text(encoding="utf-8"))
        write_text_atomic(destination, text)
    except OSError as error:
        raise SaveError(f"could not write {destination.name}: {error.strerror or error}") from error
    imported = target.summary(target_slot)
    if imported is None or imported.recovered:
        raise SaveError(f"the copy in {SLOT_LABELS[target_slot]} did not verify")
    log.info("Imported 2D save %s (%s) from %s into %s", slot, summary.location, origin, destination)
    return imported
