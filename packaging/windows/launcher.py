"""The packaged Windows game's entry point: the game, or one of its helper processes.

There is no Python in the package to run ``-m module`` with, so the game starts itself again with a first
argument naming the helper (``starbound_remastered.platform.process``). ``--smoke`` runs the smoke test on the
package itself (the build does)."""

from __future__ import annotations

import multiprocessing
import os
import sys


def main() -> int:
    multiprocessing.freeze_support()  # the terrain's worker processes start here and never return
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:  # a windowed program has no console
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))
    from starbound_remastered.platform.process import RENDER_AUDIO

    helper = sys.argv[1] if len(sys.argv) > 1 else ""
    if helper == RENDER_AUDIO:
        from starbound_remastered.audio.render import main as render

        return render(sys.argv[2:])
    import ctypes

    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # sharp on scaled screens, not stretched
    except (AttributeError, OSError):
        pass
    if helper == "--smoke":
        from starbound_remastered.smoke import main as smoke

        return smoke(sys.argv[2:])
    from starbound_remastered.main import main as game

    return game()


if __name__ == "__main__":
    sys.exit(main())
