"""Choosing the platform (SHM-001)."""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Mapping

from starbound_remastered.platform.base import Platform

log = logging.getLogger(__name__)

ENV_PLATFORM = "SBH_PLATFORM"  # "android" or "desktop": override detection

_current: Platform | None = None


def is_android_runtime(environ: Mapping[str, str] | None = None, system: str | None = None) -> bool:
    """True when running on an Android device.

    Checks, in order:
    * ``sys.platform`` is ``"android"`` (CPython 3.13 and later built for Android);
    * ``sys.getandroidapilevel`` exists (any CPython built for Android);
    * python-for-android's ``ANDROID_ARGUMENT`` environment variable is set.
    """
    env = os.environ if environ is None else environ
    system = sys.platform if system is None else system
    return system == "android" or hasattr(sys, "getandroidapilevel") or "ANDROID_ARGUMENT" in env


def detect(environ: Mapping[str, str] | None = None, system: str | None = None) -> Platform:
    """The platform for this system (or the one ``$SBH_PLATFORM`` names)."""
    from starbound_remastered.platform.desktop import DesktopPlatform

    env = os.environ if environ is None else environ
    return DesktopPlatform(env, system)  # the remastered edition is a desktop game


def current() -> Platform:
    """The platform in use (detected the first time)."""
    global _current
    if _current is None:
        _current = detect()
    return _current


def use(platform: Platform | None) -> None:
    """Replace the platform in use; ``None`` re-detects on the next :func:`current` call."""
    global _current
    _current = platform
