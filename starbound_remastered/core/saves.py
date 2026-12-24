"""Save games (SH-019): slots, autosave, a versioned JSON format, migrations, atomic writes and backups.

Files live in ``<data>/saves``: ``slot1.json`` to ``slot3.json`` (manual) and
``autosave.json``. Each document holds:
* ``format`` and ``version``: what it is and which format version wrote it;
* ``game_version``, ``saved_at`` (UTC, ISO 8601) and a ``summary`` for the
  slot lists;
* ``world``: the snapshot from :mod:`starbound_remastered.sim.snapshot`;
* ``checksum``: CRC-32 of the canonical world JSON, to catch damage and
  hand edits.

Safety:
* Writes are atomic (temporary file, fsync, rename), so a crash never leaves
  a half-written save.
* Before a slot is overwritten, its current file is kept as ``<slot>.json.bak``,
  but only if it is valid: a damaged file never replaces a good backup.
* Loading tries the slot and falls back to its backup, saying so.

Versioning: ``SAVE_VERSION`` is the current format. Loading an older save
runs ``MIGRATIONS[v]`` for each version from the saved one up to the current
one, each turning version ``v`` into ``v + 1``. Saves from a newer game are
refused rather than guessed at.

* Format 1 -> 2 (Lunar Frontier): the galaxy moved to real scale; ``sim.legacy_scale`` upgrades the world
  (positions scaled to metres, the ship moved beside the nearest station). Before a format 1 file is first
  overwritten it is kept for good as ``<slot>.v1.json``, so the old save is never lost.
"""

from __future__ import annotations

import json
import logging
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from starbound_remastered import __version__
from starbound_remastered.core.fileio import write_text_atomic

log = logging.getLogger(__name__)

SAVE_FORMAT = "starbound-horizons-save"
SAVE_VERSION = 2
MANUAL_SLOTS: tuple[str, ...] = ("slot1", "slot2", "slot3")
AUTOSAVE = "autosave"
ALL_SLOTS: tuple[str, ...] = (*MANUAL_SLOTS, AUTOSAVE)
AUTOSAVE_INTERVAL = 300.0  # seconds of flight between autosaves
SLOT_LABELS = {"slot1": "SLOT 1", "slot2": "SLOT 2", "slot3": "SLOT 3", "autosave": "AUTOSAVE"}

def _upgrade_v1(document: dict[str, Any]) -> dict[str, Any]:
    """Format 1 (compressed galaxy) to format 2 (real scale)."""
    from starbound_remastered.sim import legacy_scale

    world = document["world"]
    if not isinstance(world, dict) or checksum(world) != document.get("checksum"):
        raise ValueError("the format 1 world data is damaged (checksum mismatch)")
    document["world"] = legacy_scale.upgrade(world)
    document["checksum"] = checksum(document["world"])
    return document


#: version -> function upgrading a document from that version to the next.
MIGRATIONS: dict[int, Callable[[dict[str, Any]], dict[str, Any]]] = {1: _upgrade_v1}


class SaveError(Exception):
    """A save could not be written, read or understood."""


@dataclass(frozen=True)
class SaveSummary:
    slot: str
    saved_at: str
    game_time: float
    credits: int
    location: str
    seed: int
    discoveries: int
    recovered: bool = False  # read from the backup because the main file is damaged

    @property
    def when(self) -> str:
        """Local date and time of the save, for menus."""
        try:
            return datetime.fromisoformat(self.saved_at).astimezone().strftime("%Y-%m-%d %H:%M")
        except ValueError:
            return "?"


def checksum(world: dict[str, Any]) -> str:
    canonical = json.dumps(world, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return f"{zlib.crc32(canonical.encode('utf-8')):08x}"


def describe_location(world) -> str:  # type: ignore[no-untyped-def]
    sol = getattr(world, "sol", None)
    if sol is not None:
        from starbound_remastered.sim.sol.bodies import BY_ID

        where = sol.landed.body if sol.landed is not None else sol.reference
        verb = "ON" if sol.landed is not None else "NEAR"
        return f"SOL - {verb} {BY_ID[where].name.upper()}"
    system = world.current_system()
    if system is not None:
        return system.name.upper()
    return f"SECTOR {world.current_sector.label()}"


def migrate(document: dict[str, Any]) -> dict[str, Any]:
    """Bring a document up to ``SAVE_VERSION``; raises :class:`SaveError` if that's impossible."""
    version = document.get("version")
    if not isinstance(version, int) or version < 1:
        raise SaveError("the save has no valid version number")
    if version > SAVE_VERSION:
        raise SaveError(f"the save was made by a newer version of the game (format {version})")
    while version < SAVE_VERSION:
        step = MIGRATIONS.get(version)
        if step is None:
            raise SaveError(f"no way to upgrade a format {version} save")
        try:
            document = step(document)
        except (KeyError, TypeError, ValueError) as error:
            raise SaveError(f"upgrading from format {version} failed: {error}") from error
        version += 1
        document["version"] = version
    return document


class SaveManager:
    def __init__(self, directory: Path) -> None:
        self.directory = directory

    # Paths ------------------------------------------------------------------------------------------
    def path(self, slot: str) -> Path:
        if slot not in ALL_SLOTS:
            raise ValueError(f"unknown save slot {slot!r}")
        return self.directory / f"{slot}.json"

    def backup_path(self, slot: str) -> Path:
        return self.path(slot).with_suffix(".json.bak")

    def archive_path(self, slot: str, version: int) -> Path:
        """Where a slot's last file in an older ``version`` of the format is kept for good."""
        return self.path(slot).with_suffix(f".v{version}.json")

    def _archive_old_format(self, slot: str, path: Path) -> None:
        """Keep a slot's file for good if an older format wrote it (before it is overwritten)."""
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, UnicodeDecodeError):
            return
        version = raw.get("version") if isinstance(raw, dict) else None
        if isinstance(version, int) and version < SAVE_VERSION:
            archive = self.archive_path(slot, version)
            if not archive.exists():
                write_text_atomic(archive, path.read_text(encoding="utf-8"))
                log.info("Kept the format %d save as %s", version, archive.name)

    # Writing ----------------------------------------------------------------------------------------
    def save(self, slot: str, world) -> SaveSummary:  # type: ignore[no-untyped-def]
        """Write ``world`` to ``slot``; raises :class:`SaveError` if it can't be written."""
        from starbound_remastered.sim.snapshot import capture_world

        path = self.path(slot)
        snapshot = capture_world(world)
        summary = SaveSummary(slot, datetime.now(timezone.utc).isoformat(timespec="seconds"), world.elapsed,
                              world.credits, describe_location(world), world.seed, len(world.journal.entries))
        document = {
            "format": SAVE_FORMAT,
            "version": SAVE_VERSION,
            "game_version": __version__,
            "saved_at": summary.saved_at,
            "summary": {"game_time": summary.game_time, "credits": summary.credits, "location": summary.location,
                        "seed": summary.seed, "discoveries": summary.discoveries},
            "world": snapshot,
        }
        try:
            document["checksum"] = checksum(snapshot)
            text = json.dumps(document, indent=1, sort_keys=True, allow_nan=False) + "\n"
        except ValueError as error:
            raise SaveError(f"the game state can't be saved: {error}") from error
        try:
            if path.exists():
                self._archive_old_format(slot, path)
                try:
                    self._read(path)  # only a valid save becomes the backup
                    write_text_atomic(self.backup_path(slot), path.read_text(encoding="utf-8"))
                except SaveError:
                    log.warning("Not backing up damaged save %s", path)
            write_text_atomic(path, text)
        except OSError as error:
            raise SaveError(f"could not write {path.name}: {error.strerror or error}") from error
        log.info("Saved %s (%d bytes)", path, len(text))
        return summary

    # Reading ----------------------------------------------------------------------------------------
    def _read(self, path: Path) -> dict[str, Any]:
        """Parse, validate and migrate a save file."""
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except OSError as error:
            raise SaveError(f"could not read {path.name}: {error.strerror or error}") from error
        except (ValueError, UnicodeDecodeError) as error:
            raise SaveError(f"{path.name} is damaged (not valid JSON)") from error
        if not isinstance(document, dict) or document.get("format") != SAVE_FORMAT:
            raise SaveError(f"{path.name} is not a Starbound Horizons save")
        document = migrate(document)
        world = document.get("world")
        if not isinstance(world, dict):
            raise SaveError(f"{path.name} has no world data")
        try:
            matches = checksum(world) == document.get("checksum")
        except ValueError:
            matches = False
        if not matches:
            raise SaveError(f"{path.name} is damaged (checksum mismatch)")
        return document

    def _summary(self, slot: str, document: dict[str, Any], recovered: bool) -> SaveSummary:
        s = document.get("summary", {})
        try:
            return SaveSummary(slot, str(document.get("saved_at", "")), float(s.get("game_time", 0.0)),
                               int(s.get("credits", 0)), str(s.get("location", "?")), int(s.get("seed", 0)),
                               int(s.get("discoveries", 0)), recovered)
        except (TypeError, ValueError) as error:
            raise SaveError(f"the {slot} summary is damaged") from error

    def _read_slot(self, slot: str) -> tuple[dict[str, Any], bool]:
        """The slot's document, from the backup if the main file is damaged (``recovered``)."""
        path, backup = self.path(slot), self.backup_path(slot)
        if not path.exists() and not backup.exists():
            raise SaveError(f"{SLOT_LABELS[slot]} is empty")
        try:
            return self._read(path), False
        except SaveError as error:
            if not backup.exists():
                raise
            log.warning("%s; trying the backup", error)
            try:
                return self._read(backup), True
            except SaveError as backup_error:
                raise SaveError(f"{error}; the backup is damaged too ({backup_error})") from backup_error

    def summary(self, slot: str) -> SaveSummary | None:
        """What's in a slot, or ``None`` if it is empty or unreadable."""
        try:
            document, recovered = self._read_slot(slot)
            return self._summary(slot, document, recovered)
        except SaveError:
            return None

    def problem(self, slot: str) -> str:
        """Why a non-empty slot can't be read (``""`` if it's fine or empty)."""
        if not self.path(slot).exists() and not self.backup_path(slot).exists():
            return ""
        try:
            self._read_slot(slot)
        except SaveError as error:
            return str(error)
        return ""

    def summaries(self) -> dict[str, SaveSummary | None]:
        return {slot: self.summary(slot) for slot in ALL_SLOTS}

    def latest(self) -> str | None:
        """The most recently saved readable slot (for Continue)."""
        found = [s for s in self.summaries().values() if s is not None]
        return max(found, key=lambda s: s.saved_at).slot if found else None

    def load(self, slot: str):  # type: ignore[no-untyped-def]
        """``(world, summary)`` from a slot; raises :class:`SaveError` with a readable reason on failure."""
        from starbound_remastered.sim.snapshot import SnapshotError, restore_world

        document, recovered = self._read_slot(slot)
        try:
            world = restore_world(document["world"])
        except SnapshotError as error:
            raise SaveError(f"{SLOT_LABELS[slot]} could not be restored: {error}") from error
        log.info("Loaded %s%s", self.path(slot), " (from backup)" if recovered else "")
        return world, self._summary(slot, document, recovered)
