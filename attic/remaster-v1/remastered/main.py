"""Command-line entry point: ``python -m remastered`` (the 2D game stays ``python -m starbound_horizons``)."""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
from collections.abc import Sequence
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

from remastered import REMASTER_TITLE, __version__  # noqa: E402

log = logging.getLogger("remastered.main")

GRAPHICS_HELP = """\
{title} needs OpenGL 3.3 (core profile).
  * Check the driver: glxinfo -B | grep -i "core profile"   (Debian: apt install mesa-utils)
  * Try a window first: python -m remastered --windowed --scale 1
  * Under Wayland you can try: SDL_VIDEODRIVER=x11 python -m remastered
  * The 2D game still runs without OpenGL: python -m starbound_horizons"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="starbound-horizons-remastered", description=REMASTER_TITLE)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--data-dir", help="directory for the remaster's config, logs and saves")
    parser.add_argument("--debug", action="store_true", help="verbose logging and the diagnostics overlay")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fullscreen", action="store_true", help="start in fullscreen")
    mode.add_argument("--windowed", action="store_true", help="start in a window")
    parser.add_argument("--scale", type=int, choices=range(1, 7), metavar="1-6", help="window size (640x360 * N)")
    parser.add_argument("--seed", type=int, help="universe seed for new flights")
    parser.add_argument("--quick-start", action="store_true", help="skip the title screen and start flying")
    parser.add_argument("--camera", choices=("overhead", "chase"), help="camera for this run")
    parser.add_argument("--no-sound", action="store_true", help="run without audio")
    parser.add_argument("--max-frames", type=int, help="quit after this many frames (testing)")
    parser.add_argument("--screenshot", metavar="PATH", help="save the last frame to PATH (with --max-frames)")
    parser.add_argument("--no-save-config", action="store_true", help="do not write settings on exit")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    import pygame

    from starbound_horizons.core.config import config_path, load_config
    from starbound_horizons.core.logging_setup import configure_logging, shutdown_logging
    from starbound_horizons.platform import current as current_platform

    from remastered.app3d import RemasteredApp, install_scene_overrides
    from remastered.gfx.display import GraphicsInitError
    from remastered.legacy_import import legacy_data_dir, remaster_data_dir
    from remastered.settings import load_settings, settings_path

    platform = current_platform()
    try:
        data_dir = remaster_data_dir(platform, args.data_dir)
    except OSError as exc:
        print(f"{REMASTER_TITLE}: cannot create data directory: {exc}", file=sys.stderr)
        return 2
    log_path = configure_logging(data_dir, debug=args.debug)
    _share_log_handlers(args.debug)
    legacy_dir = legacy_data_dir(platform)
    log.info("Platform %s; remaster data in %s; 2D game data (read only) in %s", platform.name, data_dir, legacy_dir)

    config = load_config(config_path(data_dir), platform)
    if args.fullscreen:
        config.display.fullscreen = True
    if args.windowed:
        config.display.fullscreen = False
    if args.scale:
        config.display.window_scale = args.scale
    remaster = load_settings(settings_path(data_dir))
    if args.camera:
        remaster.camera_mode = args.camera

    install_scene_overrides()
    app = RemasteredApp(config, data_dir, remaster=remaster, legacy_dir=legacy_dir, seed=args.seed,
                        save_config_on_exit=not args.no_save_config, sound=not args.no_sound, platform=platform)
    if args.debug:
        app.show_debug = True
    try:
        signal.signal(signal.SIGTERM, lambda _signum, _frame: app.quit())
    except ValueError:
        pass
    try:
        app.init()
        from remastered.scenes.menus import RemasteredTitleScene

        app.start(RemasteredTitleScene(app))
        if args.quick_start:
            app.scenes.top.new_game()  # type: ignore[union-attr]
            app.scenes.apply_pending()
        if args.screenshot and args.max_frames:
            _capture_on_last_frame(app, Path(args.screenshot), args.max_frames)
        app.run(max_frames=args.max_frames)
    except (GraphicsInitError, pygame.error) as exc:
        log.exception("Graphics initialisation or rendering failed")
        print(f"{REMASTER_TITLE}: graphics error: {exc}", file=sys.stderr)
        print(GRAPHICS_HELP.format(title=REMASTER_TITLE), file=sys.stderr)
        if log_path:
            print(f"Details were written to {log_path}", file=sys.stderr)
        app.shutdown()
        return 1
    except Exception:
        log.exception("Unhandled error")
        print(f"{REMASTER_TITLE} crashed unexpectedly.", file=sys.stderr)
        if log_path:
            print(f"Details were written to {log_path}", file=sys.stderr)
        app.shutdown()
        return 1
    finally:
        logging.getLogger("remastered").handlers.clear()
        shutdown_logging()
    return 0


def _share_log_handlers(debug: bool) -> None:
    """Send the remaster's log records to the original's log file and console handlers."""
    ours = logging.getLogger("remastered")
    ours.setLevel(logging.DEBUG if debug else logging.INFO)
    ours.propagate = False
    ours.handlers.clear()
    for handler in logging.getLogger("starbound_horizons").handlers:
        ours.addHandler(handler)


def _capture_on_last_frame(app, path: Path, frames: int) -> None:  # type: ignore[no-untyped-def]
    """Ask the display to save the frame presented when the frame limit is reached."""
    original = app.frame

    def frame(seconds: float) -> None:
        if app.stats.frames == frames - 1 and app.display is not None:
            app.display.capture_next = path
        original(seconds)

    app.frame = frame


if __name__ == "__main__":
    raise SystemExit(main())
