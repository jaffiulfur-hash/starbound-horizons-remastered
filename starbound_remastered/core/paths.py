"""Locations for configuration, logs and saves.

The platform layer (SHM-001) decides the default per system; this module
keeps the long-standing entry point and the ``SBH_REMASTERED_DATA_DIR`` override.
"""

from __future__ import annotations

import os
from pathlib import Path

ENV_DATA_DIR = "SBH_REMASTERED_DATA_DIR"


def user_data_dir(override: str | os.PathLike[str] | None = None) -> Path:
    """Return the directory used for config, logs and saves, creating it if needed.

    Resolution order: explicit ``override`` → ``$SBH_REMASTERED_DATA_DIR`` → the platform's default:
    * Windows: ``%APPDATA%\\StarboundHorizons``
    * macOS: ``~/Library/Application Support``
    * other desktops: ``$XDG_DATA_HOME/starbound-horizons-remastered``
    * Android: app-private storage
    """
    from starbound_remastered.platform import current

    return current().data_dir(override)
