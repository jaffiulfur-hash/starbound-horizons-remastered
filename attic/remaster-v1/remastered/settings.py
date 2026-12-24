"""Settings that only the remaster has (3D graphics and camera), kept in ``remastered.json``.

Everything the two versions share (volumes, key bindings, window, frame limit, quality) stays in
the original ``config.json`` format, but in the remaster's own data directory, so changing a
setting in one version never changes the other.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

FILENAME = "remastered.json"
SETTINGS_VERSION = 1
CAMERA_MODES = ("overhead", "chase")
MSAA_LEVELS = (0, 2, 4, 8)
RENDER_SCALES = (0.5, 0.67, 0.75, 0.85, 1.0)
TEXTURE_FILTERS = ("retro", "smooth")
FOV_CHOICES = (40, 45, 50, 55, 60, 70)


@dataclass
class RemasterSettings:
    camera_mode: str = "overhead"
    msaa: int = 4
    render_scale: float = 1.0
    texture_filter: str = "retro"
    fov: int = 50
    space_dust: bool = True
    nebula: bool = True

    def validate(self) -> list[str]:
        """Replace bad values with defaults; returns what was fixed (for the log)."""
        fixed = []
        default = RemasterSettings()
        checks = {
            "camera_mode": self.camera_mode in CAMERA_MODES,
            "msaa": self.msaa in MSAA_LEVELS,
            "render_scale": isinstance(self.render_scale, (int, float)) and 0.25 <= self.render_scale <= 1.0,
            "texture_filter": self.texture_filter in TEXTURE_FILTERS,
            "fov": isinstance(self.fov, int) and 30 <= self.fov <= 90,
            "space_dust": isinstance(self.space_dust, bool),
            "nebula": isinstance(self.nebula, bool),
        }
        for name, ok in checks.items():
            if not ok:
                fixed.append(f"{name}={getattr(self, name)!r}")
                setattr(self, name, getattr(default, name))
        return fixed

    @classmethod
    def from_dict(cls, data: Any) -> "RemasterSettings":
        settings = cls()
        if isinstance(data, dict):
            known = {f.name for f in fields(cls)}
            for key, value in data.items():
                if key in known:
                    setattr(settings, key, value)
        fixed = settings.validate()
        if fixed:
            log.warning("Invalid remaster settings replaced with defaults: %s", ", ".join(fixed))
        return settings


def settings_path(data_dir: Path) -> Path:
    return data_dir / FILENAME


def load_settings(path: Path) -> RemasterSettings:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return RemasterSettings()
    except (OSError, ValueError) as exc:
        log.warning("Could not read %s (%s); using defaults", path, exc)
        return RemasterSettings()
    return RemasterSettings.from_dict(data.get("settings") if isinstance(data, dict) else None)


def save_settings(settings: RemasterSettings, path: Path) -> bool:
    document = {"version": SETTINGS_VERSION, "settings": asdict(settings)}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".remastered-", suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(document, handle, indent=2)
        os.replace(tmp, path)
        return True
    except OSError:
        log.exception("Could not save %s", path)
        return False
