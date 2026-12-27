"""What this device keeps: settings that belong to the machine, the way back into the account, and saves not sent yet.

The refresh token goes to the system's own credential store (Windows Credential Manager, or Secret Service on Linux). Without
one it is kept in memory only, and the game says that signing in will be needed next time.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

APP = "StarboundHorizonsOnline"
DEFAULT_SERVER = "http://127.0.0.1:8600"
DEFAULTS: dict[str, Any] = {
    "server": DEFAULT_SERVER, "fullscreen": False, "effects": "high", "shake": True, "flashes": True, "volume": 0.6, "fps": 60,
    "diagnostics": False, "keys": {},
}


def data_dir(profile: str = "default") -> Path:
    if custom := os.environ.get("SHO_DATA_DIR"):
        base = Path(custom)
    elif sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home())) / APP
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "starbound-horizons-online"
    path = base / profile
    path.mkdir(parents=True, exist_ok=True)
    return path


class Store:
    def __init__(self, profile: str = "default", use_keyring: bool = True) -> None:
        self.profile = profile
        self.dir = data_dir(profile)
        self.file = self.dir / "settings.json"
        self.settings = {**DEFAULTS, **self._read(self.file)}
        self.memory: str | None = None
        self.keyring = self._keyring() if use_keyring else None

    @staticmethod
    def _read(path: Path) -> dict:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    @staticmethod
    def _write(path: Path, data: dict) -> None:
        part = path.with_suffix(".part")
        part.write_text(json.dumps(data, indent=1), encoding="utf-8")
        part.replace(path)  # whole, or not at all

    @staticmethod
    def _keyring() -> Any:
        try:
            import keyring
            from keyring.backends import fail
            backend = keyring.get_keyring()
            # Only stores the system protects: never a plain-text fallback.
            if isinstance(backend, fail.Keyring) or "plaintext" in type(backend).__module__.lower() or getattr(backend, "priority", 0) < 1:
                return None
            return keyring
        except Exception:  # no usable store, for whatever reason: do without
            return None

    @property
    def remembers(self) -> bool:
        return self.keyring is not None

    def save(self) -> None:
        self._write(self.file, self.settings)

    # --- the way back in ---
    def _name(self, server: str) -> str:
        return f"{self.profile}@{server}"

    def refresh_token(self, server: str) -> str | None:
        if self.keyring is not None:
            try:
                return self.keyring.get_password(APP, self._name(server))
            except Exception:
                return None
        return self.memory

    def keep_refresh(self, server: str, token: str | None) -> None:
        self.memory = token
        if self.keyring is None:
            return
        try:
            if token is None:
                self.keyring.delete_password(APP, self._name(server))
            else:
                self.keyring.set_password(APP, self._name(server), token)
        except Exception:
            if token is not None:
                self.keyring = None

    # --- cloud saves waiting to go ---
    def pending(self, pilot: str) -> dict | None:
        return self._read(self.dir / f"save-{pilot}.json") or None

    def keep_pending(self, pilot: str, data: dict | None) -> None:
        path = self.dir / f"save-{pilot}.json"
        if data is None:
            path.unlink(missing_ok=True)
        else:
            self._write(path, data)
