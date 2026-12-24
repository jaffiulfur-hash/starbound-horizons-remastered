"""Desktop platforms: Linux (and other Unix-likes), Windows and macOS (SHM-001)."""

from __future__ import annotations

import sys
from pathlib import Path

from starbound_remastered.platform.base import AudioSettings, DisplaySettings, PerformanceDefaults, Platform


class DesktopPlatform(Platform):
    name = "desktop"
    display = DisplaySettings(windowed=True, resizable=True)
    audio = AudioSettings(buffer=1024)
    performance = PerformanceDefaults(fps_cap=144, background_fps=10, quality="high")

    def __init__(self, environ=None, system: str | None = None) -> None:  # type: ignore[no-untyped-def]
        super().__init__(environ)
        self.system = system if system is not None else sys.platform

    @property
    def os_name(self) -> str:
        if self.system.startswith("win"):
            return "windows"
        if self.system == "darwin":
            return "macos"
        return "linux"

    def default_data_dir(self) -> Path:
        """``%APPDATA%\\StarboundHorizonsRemastered`` on Windows, ``~/Library/Application Support/StarboundHorizonsRemastered``
        on macOS, ``$XDG_DATA_HOME/starbound-horizons-remastered`` (usually ``~/.local/share``) elsewhere."""
        if self.os_name == "windows":
            base = self.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
            return Path(base) / "StarboundHorizonsRemastered"
        if self.os_name == "macos":
            return Path.home() / "Library" / "Application Support" / "StarboundHorizonsRemastered"
        base = self.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
        return Path(base) / "starbound-horizons-remastered"
