"""The remastered player ship and the quality-gated shading/post settings."""

from __future__ import annotations

import math
import time

from starbound_remastered.core.config import QUALITY_LEVELS
from starbound_remastered.gfx import meshes
from starbound_remastered.gfx.renderer import QUALITY_DETAIL
from starbound_remastered.gfx.window import POST_QUALITY


def _bounds(data: meshes.MeshData) -> tuple[tuple[float, float], ...]:
    v = data.vertices
    return tuple((min(v[i::meshes.STRIDE]), max(v[i::meshes.STRIDE])) for i in range(3))


def test_ship_keeps_its_scale_and_builds_fast() -> None:
    t0 = time.perf_counter()
    ship = meshes.player_ship()
    assert time.perf_counter() - t0 < 0.3
    (x0, x1), (y0, y1), (z0, z1) = _bounds(ship)
    assert 16.0 <= x1 - x0 <= 22.0  # about the same length as before (collision radius 6)
    assert z1 == -z0 or math.isclose(z1, -z0, abs_tol=1e-4)  # symmetric
    assert ship.panels > 0
    assert len(ship.indices) // 3 < 12000


def test_fitted_points_sit_on_the_hull() -> None:
    (x0, x1), (y0, y1), (z0, z1) = _bounds(meshes.player_ship())
    ex, ey, ez = meshes.MINING_EMITTER
    assert ex > 6.0 and ey < 0.0 and ez == 0.0  # under the nose
    for (px, py, pz) in meshes.NOZZLES + (meshes.CORE_NOZZLE,):
        assert px < -8.0 and x0 - 0.5 <= px
    lights = meshes.NAV_LIGHTS
    assert lights["starboard"][0][2] > 0 > lights["port"][0][2]  # starboard is +Z
    for (p, _colour) in lights.values():
        assert x0 - 0.5 <= p[0] <= x1 and y0 - 0.5 <= p[1] <= y1 + 0.5 and z0 - 0.5 <= p[2] <= z1 + 0.5
    for (p, d) in meshes.RCS_PORTS:
        assert abs(math.hypot(*d) - 1.0) < 1e-6 and p[2] * d[2] > 0  # they point outboard


def test_landed_ship_stands_on_its_feet() -> None:
    (_, _), (y0, _), _ = _bounds(meshes.landed_ship())
    assert -3.4 <= y0 <= -3.1  # the surface scene rests it 3.25 units above the ground


def test_every_quality_level_has_shading_and_post_settings() -> None:
    for level in QUALITY_LEVELS:
        assert level in QUALITY_DETAIL and level in POST_QUALITY
    assert POST_QUALITY["low"][:2] == (0.0, 0.0)  # low skips the extra post taps
