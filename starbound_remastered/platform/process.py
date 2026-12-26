"""Helper processes (sound rendering, terrain) and message boxes, on every desktop system.

In the packaged Windows game there is no Python to run ``-m module`` with: ``sys.executable`` is the game
itself, so its launcher (``packaging/windows/launcher.py``) takes the helper's name as its first argument.
"""

from __future__ import annotations

import os
import sys

#: First argument of the packaged game that runs the sound renderer instead of the game.
RENDER_AUDIO = "--render-audio"

_BELOW_NORMAL_PRIORITY_CLASS = 0x4000
_CREATE_NO_WINDOW = 0x08000000


def frozen() -> bool:
    """Whether this is the packaged game (PyInstaller)."""
    return bool(getattr(sys, "frozen", False))


def audio_render_command() -> list[str]:
    """The command that runs :mod:`starbound_remastered.audio.render` in a fresh process, less its arguments."""
    if frozen():
        return [sys.executable, RENDER_AUDIO]
    return [sys.executable, "-m", "starbound_remastered.audio.render"]


def creation_flags() -> int:
    """``subprocess`` creation flags for a background helper: no console window on Windows."""
    return _CREATE_NO_WINDOW if sys.platform == "win32" else 0


def lower_priority() -> None:
    """Run this helper process behind the game."""
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            kernel32.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
            kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), _BELOW_NORMAL_PRIORITY_CLASS)
        else:
            os.nice(5)
    except (AttributeError, OSError):
        pass


def wait_for_parent_exit(parent: int) -> None:
    """Block until the process that started this worker is gone. ``parent``: its id when the worker started."""
    if sys.platform == "win32":
        # Windows keeps reporting the old parent's id: wait on the handle multiprocessing holds.
        import multiprocessing

        process = multiprocessing.parent_process()
        if process is not None:
            process.join()
        return
    import time

    while os.getppid() == parent:
        time.sleep(1.0)


def show_error(title: str, text: str) -> None:
    """Tell a player who has no terminal what went wrong (the packaged Windows game only)."""
    if sys.platform != "win32" or not frozen() or os.environ.get("SBH_NO_DIALOGS"):
        return
    import ctypes

    ctypes.windll.user32.MessageBoxW(None, text, title, 0x10)  # MB_ICONERROR
