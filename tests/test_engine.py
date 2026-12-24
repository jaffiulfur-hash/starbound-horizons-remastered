"""Engine checks that need no GPU: meshes, matrices, the hover camera, headless scene flow."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from starbound_remastered.core.app import App
from starbound_remastered.core.config import config_path, load_config
from starbound_remastered.gfx import mathx, meshes
from starbound_remastered.gfx.camera import HoverCamera
from starbound_remastered.platform import current


def outward(data: meshes.MeshData) -> float:
    """Fraction of triangles whose winding faces away from the mesh centre."""
    v = data.vertices
    stride = meshes.STRIDE
    pts = [(v[i], v[i + 1], v[i + 2]) for i in range(0, len(v), stride)]
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    cz = sum(p[2] for p in pts) / len(pts)
    idx = data.indices
    good = total = 0
    for t in range(0, len(idx), 3):
        a, b, c = pts[idx[t]], pts[idx[t + 1]], pts[idx[t + 2]]
        n = meshes._cross(tuple(b[i] - a[i] for i in range(3)), tuple(c[i] - a[i] for i in range(3)))
        m = tuple((a[i] + b[i] + c[i]) / 3 - (cx, cy, cz)[i] for i in range(3))
        if abs(sum(n[i] * m[i] for i in range(3))) < 1e-9:
            continue
        total += 1
        good += sum(n[i] * m[i] for i in range(3)) > 0
    return good / max(1, total)


@pytest.mark.parametrize("build", [
    lambda: meshes.icosphere(2, (1, 1, 1), meshes.MATTE),
    lambda: meshes.uv_sphere(12, 24),
    lambda: meshes.asteroid(42, 2),
    lambda: meshes.box(2, 1, 3, (1, 1, 1), meshes.MATTE),
])
def test_convex_meshes_wind_outward(build) -> None:  # type: ignore[no-untyped-def]
    assert outward(build()) > 0.97


@pytest.mark.parametrize("build", [
    meshes.player_ship, meshes.beacon, meshes.cargo_pod, meshes.explorer, meshes.landed_ship,
    lambda: meshes.hostile_ship("raider", None), lambda: meshes.hostile_ship("gunship", None),
    lambda: meshes.hostile_ship("patrol", None), lambda: meshes.station("trade_hub"),
    lambda: meshes.station("refinery"), lambda: meshes.station("research"), lambda: meshes.station("outpost"),
    lambda: meshes.station("shipyard"), lambda: meshes.derelict(7), lambda: meshes.crystal(3, (200, 100, 255)),
])
def test_models_build_with_valid_data(build) -> None:  # type: ignore[no-untyped-def]
    data = build()
    n = len(data.vertices) // meshes.STRIDE
    assert n > 0 and len(data.indices) % 3 == 0
    assert max(data.indices) < n
    assert all(math.isfinite(x) for x in data.vertices)


def test_matrix_helpers_round_trip() -> None:
    m = mathx.model(10, 2, -5, yaw=0.7, size=3.0)
    p = mathx.transform(m, (1, 0, 0))
    assert p[:3] == pytest.approx((10 + 3 * math.cos(0.7), 2, -5 - 3 * math.sin(0.7)), abs=1e-6)
    assert mathx.mul(mathx.IDENTITY, m) == pytest.approx(m)


def test_heading_maps_to_screen_forward() -> None:
    # Original heading 0 points to +x; the model's nose is +X, so yaw 0 keeps it there.
    m = mathx.model(0, 0, 0, yaw=mathx.heading_to_yaw(math.pi / 2))
    nose = mathx.transform(m, (1, 0, 0))
    assert nose[0] == pytest.approx(0, abs=1e-6) and nose[2] == pytest.approx(1, abs=1e-6)  # +y in the game


def test_hover_camera_stays_behind_the_ship_and_sees_it() -> None:
    cam = HoverCamera()
    cam.snap_to(500.0, 300.0, 0.0)
    for _ in range(240):
        cam.follow(500.0, 300.0, 0.0, 0.0, 1 / 60)
    view = cam.frame(1.0, (1920, 1080))
    assert view.eye[0] < 0 and view.eye[1] > 0  # behind (heading +x) and above, camera-relative
    s = view.project_world(500.0, 300.0)
    assert s is not None
    assert 0.3 * 1920 < s[0] < 0.7 * 1920 and 0.4 * 1080 < s[1] < 0.9 * 1080
    ahead = view.project_world(900.0, 300.0)
    assert ahead is not None and ahead[1] < s[1]  # what lies ahead is higher on screen


def test_hover_camera_turns_with_the_ship() -> None:
    cam = HoverCamera()
    cam.snap_to(0.0, 0.0, 0.0)
    for _ in range(600):
        cam.follow(0.0, 0.0, math.pi / 2, 0.0, 1 / 60)
    view = cam.frame(1.0, (1600, 900))
    assert view.eye[2] < 0 and abs(view.eye[0]) < 2.0


def make_app(tmp_path: Path) -> App:
    (tmp_path / "config.json").write_text(json.dumps({"gameplay": {"pause_on_focus_loss": False}}))
    config = load_config(config_path(tmp_path), current())
    app = App(config, tmp_path, seed=99, save_config_on_exit=False, sound=False, platform=current(), headless=True)
    app.init()
    return app


def test_headless_flight_runs_and_autosaves(tmp_path: Path) -> None:
    from starbound_remastered.scenes.flight import FlightScene
    from starbound_remastered.scenes.title import TitleScene
    from starbound_remastered.sim.ship import ShipControls

    app = make_app(tmp_path)
    try:
        app.start(TitleScene(app))
        app.scenes.top.new_game()  # type: ignore[union-attr]
        app.scenes.apply_pending()
        scene = app.scenes.top
        assert isinstance(scene, FlightScene)
        scene.read_controls = lambda: ShipControls(thrust=True)  # type: ignore[method-assign]
        start = scene.world.ship.pos.copy()
        for _ in range(120):
            app.frame(1 / 60)
        assert scene.world.ship.pos.distance_to(start) > 20
        assert scene.autosave(quiet=True)
        assert app.saves.latest() is not None
    finally:
        app.shutdown()


def test_pause_overlay_freezes_and_resumes(tmp_path: Path) -> None:
    from starbound_remastered.scenes.flight import FlightScene
    from starbound_remastered.scenes.pause import PauseScene

    app = make_app(tmp_path)
    try:
        flight = FlightScene(app, 5)
        app.start(flight)
        app.frame(1 / 60)
        flight.handle_action("pause")
        app.scenes.apply_pending()
        assert isinstance(app.scenes.top, PauseScene)
        steps = flight.world.steps
        for _ in range(30):
            app.frame(1 / 60)
        assert flight.world.steps == steps
        app.scenes.top.handle_action("ui_confirm")  # Resume is first
        app.scenes.apply_pending()
        app.frame(1 / 60)
        app.frame(1 / 60)
        assert app.scenes.top is flight and flight.world.steps > steps
    finally:
        app.shutdown()


def test_pause_menu_offers_save_when_allowed(tmp_path: Path) -> None:
    from starbound_remastered.scenes.flight import FlightScene
    from starbound_remastered.scenes.pause import PauseScene

    app = make_app(tmp_path)
    try:
        flight = FlightScene(app, 6)
        app.start(flight)
        pause = PauseScene(app, flight)
        save = next(item for item in pause.menu.items if item.key == "save")
        assert flight.world.save_blocker() == ""
        assert save.is_enabled
    finally:
        app.shutdown()
