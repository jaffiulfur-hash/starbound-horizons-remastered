"""Platform abstraction layer (SHM-001).

Shared game code asks the current :class:`Platform` about anything that
differs between desktop and Android, and never checks the OS itself. That
covers:
* where files live;
* how the window opens;
* SDL hints, applied before SDL starts;
* platform keys, such as Android's Back button;
* how the mixer opens;
* how the app's life cycle (background, foreground, low memory) is
  reported;
* default performance settings.

* :func:`detect` builds the platform for the running system.
* :func:`current` returns the one in use, detecting it on first call.
* :func:`use` replaces it (tests, or ``SBH_PLATFORM=android`` on a desktop to
  try the mobile code paths).
"""

from __future__ import annotations

from starbound_remastered.platform.base import (
    AudioSettings,
    DisplaySettings,
    Lifecycle,
    LifecycleSignal,
    PerformanceDefaults,
    Platform,
)
from starbound_remastered.platform.detect import ENV_PLATFORM, current, detect, is_android_runtime, use

__all__ = [
    "AudioSettings",
    "DisplaySettings",
    "ENV_PLATFORM",
    "Lifecycle",
    "LifecycleSignal",
    "PerformanceDefaults",
    "Platform",
    "current",
    "detect",
    "is_android_runtime",
    "use",
]
