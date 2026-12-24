"""The 3D camera's projection, and its agreement with the original 2D camera."""

import math

import pytest

from starbound_horizons.render.camera import Camera

from remastered import mathx
from remastered.camera3d import Camera3D


def test_matrix_basics():
    m = mathx.mul(mathx.translate(1, 2, 3), mathx.scale(2))
    assert mathx.transform(m, (1, 1, 1))[:3] == (3, 4, 5)
    # rotate_y turns +X towards -Z; a heading of +90 deg (screen down, world +Z) is yaw -90 deg.
    x, _, z, _ = mathx.transform(mathx.rotate_y(mathx.heading_to_yaw(math.pi / 2)), (1, 0, 0))
    assert x == pytest.approx(0, abs=1e-9) and z == pytest.approx(1)


def test_straight_down_camera_matches_the_2d_camera_one_to_one():
    """Looking straight down, the 3D camera frames the plane exactly like the original 640x360 view."""
    flat = Camera(640, 360)
    cam = Camera3D(640, 360, pitch_override=0.0)
    for c in (flat, cam):
        c.snap_to(1000.0, -2000.0)
    for wx, wy in ((1000, -2000), (1100, -2050), (700, -1830), (1319, -1821)):
        assert cam.world_to_screen(wx, wy) == pytest.approx(flat.world_to_screen(wx, wy), abs=1)
        assert cam.is_visible(wx, wy, 0) == flat.is_visible(wx, wy, 0)


def test_tilted_camera_keeps_the_ship_centred_and_north_up():
    cam = Camera3D(640, 360)
    cam.snap_to(50.0, 50.0)
    sx, sy = cam.world_to_screen(50, 50)
    assert (sx, sy) == (320, 180)
    north = cam.world_to_screen(50, -50)
    east = cam.world_to_screen(150, 50)
    assert north[1] < sy and abs(north[0] - sx) <= 1  # north is up the screen
    assert east[0] > sx and abs(east[1] - sy) <= 1  # east is right


def test_screen_to_world_inverts_world_to_screen():
    cam = Camera3D(640, 360, window_size=(1920, 1080), hud_rect=(0, 0, 1920, 1080))
    cam.snap_to(-300.0, 900.0)
    for wx, wy in ((-300, 900), (-200, 950), (-500, 760)):
        sx, sy, _ = cam.project(wx, wy)
        bx, by = cam.screen_to_world(sx, sy)
        assert (bx, by) == pytest.approx((wx, wy), abs=1e-6)


def test_chase_camera_puts_the_heading_up_the_screen():
    cam = Camera3D(640, 360, mode="chase")
    cam.snap_to(0.0, 0.0)
    heading = 0.0  # facing +x (east)
    cam.recenter(heading)
    ahead = cam.world_to_screen(100, 0)
    assert ahead[1] < 180 and abs(ahead[0] - 320) <= 1
    assert cam.screen_direction(100, 0) == pytest.approx((0.0, -1.0))


def test_chase_yaw_lag_is_frame_rate_independent():
    a, b = Camera3D(640, 360, mode="chase"), Camera3D(640, 360, mode="chase")
    for _ in range(60):
        a.follow_heading(1.0, 1 / 60)
    for _ in range(30):
        b.follow_heading(1.0, 1 / 60)
        b.follow_heading(1.0, 1 / 60)
    assert a.yaw == pytest.approx(b.yaw)


def test_points_behind_the_eye_are_off_screen():
    cam = Camera3D(640, 360, mode="chase")
    cam.snap_to(0.0, 0.0)
    cam.recenter(-math.pi / 2)  # facing north: south is behind
    assert not cam.is_visible(0, 100000, 10)


def test_letterboxed_hud_mapping():
    """A 4:3 window with the HUD letterboxed: the focus still projects to the HUD centre."""
    cam = Camera3D(640, 360, window_size=(1024, 768), hud_rect=(0, 96, 1024, 576))
    cam.snap_to(10.0, 10.0)
    sx, sy, depth = cam.project(10, 10)
    assert (sx, sy) == pytest.approx((320, 180), abs=1e-6) and depth > 0
