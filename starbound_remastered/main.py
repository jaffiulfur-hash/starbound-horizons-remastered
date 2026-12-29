"""Command-line entry point: ``starbound-horizons-remastered`` or ``python -m starbound_remastered``."""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
from collections.abc import Sequence
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

from starbound_remastered import GAME_TITLE, __version__  # noqa: E402

log = logging.getLogger("starbound_remastered.main")

WINDOWS_GRAPHICS_HELP = """\
{title} needs a graphics card and driver with OpenGL 3.3.
  * Install the newest driver from NVIDIA, AMD or Intel (Windows Update's may leave OpenGL out).
  * Remote Desktop and virtual machines often have no OpenGL: play on the computer itself.
"""

GRAPHICS_HELP = """\
{title} needs OpenGL 3.3 (core profile).
  * Check the driver:   glxinfo -B | grep -i "core profile"
  * Debian packages:    sudo apt install libgl1 libgl1-mesa-dri mesa-utils
  * Under Wayland try:  SDL_VIDEODRIVER=x11 starbound-horizons-remastered
  * NVIDIA laptops:     __NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia starbound-horizons-remastered
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="starbound-horizons-remastered",
                                     description=f"{GAME_TITLE}: the 3D edition of Starbound Horizons")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--data-dir", help="directory for config, logs and saves (default: per-user data dir)")
    parser.add_argument("--legacy-dir", help="the original 2D game's data directory, for importing saves")
    parser.add_argument("--debug", action="store_true", help="verbose logging and the diagnostics overlay")
    parser.add_argument("--dev", action="store_true",
                        help="developer tools: frame-time graph and memory in the overlay (F3), simulation "
                             "pause (F6) and single step (F7)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fullscreen", action="store_true", help="start in fullscreen")
    mode.add_argument("--windowed", action="store_true", help="start in a window")
    parser.add_argument("--size", metavar="WxH", help="window size, e.g. 1920x1080")
    parser.add_argument("--seed", type=int, help="universe seed for new flights")
    parser.add_argument("--quick-start", action="store_true", help="skip the title screen and start flying")
    parser.add_argument("--no-sound", action="store_true", help="run without audio")
    parser.add_argument("--max-frames", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--screenshot", help=argparse.SUPPRESS)
    parser.add_argument("--no-save-config", action="store_true", help=argparse.SUPPRESS)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from starbound_remastered.core import gpu

    # Before SDL loads OpenGL: on an NVIDIA PRIME laptop, draw on the NVIDIA GPU however the game was started.
    offloaded = gpu.prefer_discrete()
    import pygame

    from starbound_remastered.core.app import App
    from starbound_remastered.core.config import config_path, load_config
    from starbound_remastered.core.logging_setup import configure_logging, shutdown_logging
    from starbound_remastered.core.paths import user_data_dir
    from starbound_remastered.gfx.window import GraphicsInitError
    from starbound_remastered.platform import current as current_platform
    from starbound_remastered.platform.process import show_error

    platform = current_platform()
    try:
        data_dir = user_data_dir(args.data_dir)
    except OSError as exc:
        print(f"{GAME_TITLE}: cannot create data directory: {exc}", file=sys.stderr)
        return 2
    log_path = configure_logging(data_dir, debug=args.debug)
    log.info("Data in %s", data_dir)
    if offloaded:
        log.info("NVIDIA PRIME laptop: drawing on the NVIDIA GPU (set SBH_GPU=integrated to use the other one)")
    config = load_config(config_path(data_dir), platform)
    if args.fullscreen:
        config.display.fullscreen = True
    if args.windowed:
        config.display.fullscreen = False
    if args.size:
        try:
            w, h = (int(v) for v in args.size.lower().split("x"))
            config.display.width, config.display.height = max(640, w), max(360, h)
        except ValueError:
            print(f"--size expects WIDTHxHEIGHT, e.g. 1920x1080 (got {args.size!r})", file=sys.stderr)
            return 2
    app = App(config, data_dir, seed=args.seed, save_config_on_exit=not args.no_save_config,
              sound=not args.no_sound, platform=platform,
              legacy_dir=Path(args.legacy_dir).expanduser() if args.legacy_dir else None, dev=args.dev)
    if args.debug or args.dev:
        app.show_debug = True
    try:
        signal.signal(signal.SIGTERM, lambda _s, _f: app.quit())
    except ValueError:
        pass
    started = False
    try:
        app.init()
        started = True
        from starbound_remastered.scenes.title import TitleScene

        app.start(TitleScene(app))
        if args.quick_start:
            app.scenes.top.new_game()  # type: ignore[union-attr]
            app.scenes.apply_pending()
        if args.screenshot and args.max_frames and app.window is not None:
            _capture_on_frame(app, Path(args.screenshot), args.max_frames)
        app.run(max_frames=args.max_frames)
    except (GraphicsInitError, pygame.error) as exc:
        if offloaded and not started:
            # The NVIDIA GPU could not open the window (driver trouble): start again on the integrated one.
            log.exception("The NVIDIA GPU could not open the window; starting again on the integrated GPU")
            shutdown_logging()
            os.environ["SBH_GPU"] = gpu.FALLBACK
            for key in gpu.OFFLOAD:
                os.environ.pop(key, None)
            os.execv(sys.executable, [sys.executable, "-m", "starbound_remastered.main", *sys.argv[1:]])
        log.exception("Graphics initialisation or rendering failed")
        print(f"{GAME_TITLE}: graphics error: {exc}", file=sys.stderr)
        advice = (WINDOWS_GRAPHICS_HELP if sys.platform == "win32" else GRAPHICS_HELP).format(title=GAME_TITLE)
        print(advice, file=sys.stderr)
        details = f"Details were written to {log_path}" if log_path else ""
        if details:
            print(details, file=sys.stderr)
        app.shutdown()
        show_error(GAME_TITLE, f"{exc}\n\n{advice}\n{details}")
        return 1
    except Exception:
        log.exception("Unhandled error")
        print(f"{GAME_TITLE} crashed unexpectedly.", file=sys.stderr)
        details = f"Details were written to {log_path}" if log_path else ""
        if details:
            print(details, file=sys.stderr)
        app.shutdown()
        show_error(GAME_TITLE, f"{GAME_TITLE} crashed unexpectedly.\n\n{details}")
        return 1
    finally:
        shutdown_logging()
    return 0


def _capture_on_frame(app, path: Path, frame_number: int) -> None:  # type: ignore[no-untyped-def]
    original = app.frame

    def frame(seconds: float) -> None:
        if app.stats.frames == frame_number - 1 and app.window is not None:
            app.window.capture_next = path
        original(seconds)

    app.frame = frame  # type: ignore[method-assign]


if __name__ == "__main__":
    raise SystemExit(main())
