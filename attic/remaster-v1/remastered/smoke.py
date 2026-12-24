"""Bounded graphics smoke test and benchmark on a real OpenGL context.

    python -m remastered.smoke --out /tmp/sbh-smoke            # smoke: ~10 s, screenshots + JSON report
    python -m remastered.smoke --bench --size 1920x1080         # timings at 1080p (uncapped frame rate)

It opens the real window (not the dummy SDL driver), compiles every shader, starts a flight from a
fixed seed with scripted input, and walks through normal startup, a resize, pause, resume, the 3D
title and shutdown, checking each captured frame for visible scene content. It writes
``report.json`` and PNG screenshots to ``--out`` and exits non-zero on any failure.
Everything goes to a throwaway data directory; no settings or saves are touched.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")


def frame_stats(surface) -> dict:  # type: ignore[no-untyped-def]
    """Distinct colours and the share of pixels brighter than the backdrop, on a coarse grid."""
    w, h = surface.get_size()
    colours = set()
    bright = total = 0
    for y in range(0, h, max(1, h // 90)):
        for x in range(0, w, max(1, w // 160)):
            c = surface.get_at((x, y))
            colours.add((c.r >> 3, c.g >> 3, c.b >> 3))
            total += 1
            if c.r + c.g + c.b > 150:
                bright += 1
    return {"distinct_colours": len(colours), "bright_share": round(bright / max(1, total), 4)}


def _smoke_surface(app, game, run, shot, check) -> None:  # type: ignore[no-untyped-def]
    """Land on the nearest solid world, walk, and take off again."""
    from starbound_horizons.sim.ship import ShipControls
    from starbound_horizons.sim.surface.session import SurfaceControls

    world = game.world
    system = world.current_system() or world.nearest_system()[0]
    planets = [p for p in world.system_contents(system).planets if p.profile and p.profile.planet_type != "gaseous"]
    if not planets:
        check("surface_skipped", True, "no solid world in the start system")
        return
    planet = planets[0]
    pos = planet.position(system.pos, world.elapsed)
    game.read_controls = lambda: ShipControls()
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        world.ship.pos.update(pos.x + dx * (planet.radius + 12), pos.y + dy * (planet.radius + 12))
        world.ship.vel.update(planet.velocity(world.elapsed))
        if world.interaction_target()[0] == "land":
            break
    game.try_land()
    app.scenes.apply_pending()
    run(40)
    descent = shot("07-descent")
    check("descent_visible", descent["distinct_colours"] > 30, descent)
    for _ in range(600):
        run(1)
        if type(app.scenes.top).__name__ == "Surface3DScene":
            break
    surface = app.scenes.top
    check("surface_scene", type(surface).__name__ == "Surface3DScene", type(surface).__name__)
    if type(surface).__name__ != "Surface3DScene":
        return
    start = surface.session.explorer.pos.copy()
    surface.read_controls = lambda: SurfaceControls(down=True)
    run(60)
    check("surface_walk", surface.session.explorer.pos.distance_to(start) > 5,
          f"{surface.session.explorer.pos.distance_to(start):.1f}")
    walk = shot("08-surface")
    check("surface_visible", walk["distinct_colours"] > 40, walk)
    ex = surface.session.explorer
    ex.pos.update(surface.session.ship_pos.x, surface.session.ship_pos.y + 4)
    ex.prev_pos.update(ex.pos)
    surface.read_controls = lambda: SurfaceControls()
    surface.handle_action("interact")
    app.scenes.apply_pending()
    run(90)
    check("takeoff", type(app.scenes.top).__name__ == "Flight3DScene", type(app.scenes.top).__name__)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=None, help="folder for report.json and screenshots")
    parser.add_argument("--bench", action="store_true", help="measure frame times instead of the smoke walk")
    parser.add_argument("--size", default="1280x720", help="window size, e.g. 1920x1080")
    parser.add_argument("--frames", type=int, default=600, help="frames per benchmark scene")
    parser.add_argument("--msaa", type=int, default=4)
    parser.add_argument("--seed", type=int, default=12345)
    args = parser.parse_args(argv)
    out = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix="sbh-smoke-"))
    out.mkdir(parents=True, exist_ok=True)
    width, height = (int(v) for v in args.size.lower().split("x"))

    import pygame

    from starbound_horizons.core.config import Config
    from starbound_horizons.sim.ship import ShipControls

    from remastered.app3d import RemasteredApp, install_scene_overrides
    from remastered.settings import RemasterSettings

    data = Path(tempfile.mkdtemp(prefix="sbh-smoke-data-"))
    install_scene_overrides()
    config = Config()
    config.display.fullscreen = False
    config.display.window_scale = 1
    config.display.fps_cap = 1000 if args.bench else 60
    config.display.vsync = False
    # The test window may lose focus to the desktop while it runs; the original pauses on that, by design.
    config.gameplay.pause_on_focus_loss = False
    remaster = RemasterSettings(msaa=args.msaa)
    app = RemasteredApp(config, data, remaster=remaster, legacy_dir=data / "no-legacy", seed=args.seed,
                        save_config_on_exit=False, sound=False)
    report: dict = {"ok": False, "checks": {}, "size": [width, height]}
    failures: list[str] = []

    def check(name: str, ok: bool, detail: object = "") -> None:
        report["checks"][name] = {"ok": bool(ok), "detail": detail}
        if not ok:
            failures.append(name)

    def resize(w: int, h: int) -> None:
        from pygame._sdl2.video import Window

        Window.from_display_module().size = (w, h)
        for _ in range(5):
            pygame.event.pump()
            time.sleep(0.02)
        app.display.handle_resize()  # some window managers deliver the event late; apply it now

    def run(frames: int, dt: float | None = None) -> list[float]:
        times = []
        for _ in range(frames):
            t0 = time.perf_counter()
            app.frame(dt if dt is not None else 1 / 60)
            times.append((time.perf_counter() - t0) * 1000)
        return times

    def shot(name: str) -> dict:
        path = out / f"{name}.png"
        app.display.capture_next = path
        app.frame(1 / 60)
        stats = frame_stats(app.display.last_capture)
        stats["file"] = str(path)
        stats["window"] = list(app.display.window_size)
        return stats

    try:
        app.init()
        resize(width, height)
        report["renderer"] = app.display.gl_info
        from remastered.scenes.menus import RemasteredTitleScene

        app.start(RemasteredTitleScene(app))
        title = (run(30), shot("01-title"))[1]
        check("title_visible", title["distinct_colours"] > 40, title)
        app.scenes.top.new_game()
        app.scenes.apply_pending()
        game = app.scenes.top
        check("flight_scene", type(game).__name__ == "Flight3DScene", type(game).__name__)
        game.read_controls = lambda: ShipControls(thrust=(game.time % 3) < 1.5, rotate_right=(game.time % 4) < 1.0,
                                                  mine=(game.time % 2) < 1.0)
        if args.bench:
            results = {}
            for mode in ("overhead", "chase"):
                game.camera.set_mode(mode, game.world.ship.angle)
                run(60)
                times = run(args.frames, 0)
                times.sort()
                results[mode] = {"frames": len(times), "mean_ms": round(statistics.mean(times), 2),
                                 "p95_ms": round(times[int(len(times) * 0.95)], 2),
                                 "fps_mean": round(1000 / statistics.mean(times), 1),
                                 "draw_calls": app.display.renderer.draw_calls,
                                 "last_3d_ms": round(app.display.last_3d_ms, 2)}
            report["bench"] = results
            report["bench_scene"] = "home system start, scripted thrust/turn/mining laser, MSAA x%d" % args.msaa
            check("bench_ran", True)
        else:
            run(120)
            flight = shot("02-flight-overhead")
            check("flight_visible", flight["distinct_colours"] > 40, flight)
            game.toggle_camera()
            run(90)
            chase = shot("03-flight-chase")
            check("chase_visible", chase["distinct_colours"] > 40, chase)
            resize(max(320, width // 2), max(240, height // 2 + 77))  # a different aspect ratio
            run(30)
            small = shot("04-after-resize")
            check("resize_applied", tuple(small["window"]) == tuple(app.display.window_size)
                  and small["window"][0] < width, small)
            check("resize_visible", small["distinct_colours"] > 30, small)
            pos_before = game.world.ship.pos.copy()
            game.pause()
            app.scenes.apply_pending()
            check("paused", type(app.scenes.top).__name__ == "RemasteredPauseScene", type(app.scenes.top).__name__)
            run(60)
            paused = shot("05-paused")
            check("pause_frozen", game.world.ship.pos == pos_before, str(game.world.ship.pos - pos_before))
            check("pause_visible", paused["distinct_colours"] > 20, paused)
            app.scenes.top.back()
            app.scenes.apply_pending()
            run(30)
            check("resumed", app.scenes.top is game and game.world.ship.pos != pos_before,
                  type(app.scenes.top).__name__)
            resize(width, height)
            run(10)
            final = shot("06-resumed")
            check("final_visible", final["distinct_colours"] > 40, final)
            _smoke_surface(app, game, run, shot, check)
        report["ok"] = not failures
    except Exception as exc:  # noqa: BLE001 - report it
        import traceback

        report["error"] = traceback.format_exc()
        failures.append(f"exception: {exc}")
    finally:
        app.shutdown()
        report["shutdown_clean"] = not pygame.get_init()
        check("shutdown", report["shutdown_clean"])
        report["ok"] = not failures
        report["failures"] = failures
        (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in report if k != "checks"}, indent=2))
    for name, result in report["checks"].items():
        print(f"{'PASS' if result['ok'] else 'FAIL'}  {name}")
    print(f"report: {out / 'report.json'}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
