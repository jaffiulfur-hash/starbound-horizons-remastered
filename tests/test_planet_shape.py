"""The planet shape port (``sim.planet.shape``): the same function the planet maps are baked from.

The GPU comparison is opt-in like ``test_gl_smoke.py``: ``SBH_GL_SMOKE=1 .venv/bin/python -m pytest
tests/test_planet_shape.py``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from starbound_remastered.sim.planet import shape

GL = pytest.mark.skipif(
    not os.environ.get("SBH_GL_SMOKE") or not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")),
    reason="set SBH_GL_SMOKE=1 on a machine with a display to compare with the GPU bake")

PARAMS = {"kind": 0, "colors": ((0.2, 0.2, 0.2), (0.3, 0.25, 0.2), (0.4, 0.4, 0.38), (0.1, 0.2, 0.4)),
          "water": 0.3, "seed": 12.3}


@GL
def test_the_port_equals_the_gpu_bake() -> None:
    root = Path(__file__).resolve().parents[1]
    env = {k: v for k, v in os.environ.items() if k not in ("SDL_VIDEODRIVER", "SDL_AUDIODRIVER")}
    result = subprocess.run([sys.executable, str(root / "tests" / "gl_planet_check.py")], cwd=root, env=env,
                            capture_output=True, text=True, timeout=300)
    lines = [ln for ln in result.stdout.splitlines() if ln.startswith("{")]
    assert lines, f"{result.stdout[-2000:]}\n{result.stderr[-3000:]}"
    measured = json.loads(lines[-1])
    assert set(measured) == {"0", "1", "2", "3", "4"}
    for kind, m in measured.items():
        # Single-precision GPU arithmetic against float64: a few millionths (the maps hold 8 bits of albedo).
        assert m["h_p99"] < 1e-4 and m["albedo_p99"] < 1e-3 and m["glow_p99"] < 1e-3, kind
        assert m["h_range"] > 0.3, kind  # a real relief, not a flat field


def test_hash_wraps_like_32_bit_unsigned_arithmetic() -> None:
    # Negative lattice points reinterpret as uint32, as the shader's uvec3(ivec3) does.
    a = shape.h1(np.array([-1]), np.array([5]), np.array([-7]))
    b = shape.h1(np.array([0xFFFFFFFF]), np.array([5]), np.array([0xFFFFFFF9]))
    assert a[0] == b[0] and 0.0 <= a[0] < 1.0


def test_more_octaves_only_add_finer_detail() -> None:
    rng = np.random.default_rng(3)
    d = rng.normal(size=(400, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    coarse = shape.evaluate(d, PARAMS, True, 6)
    fine = shape.evaluate(d, PARAMS, True, 11, extra=4)
    # The continents are the same; the finer octaves move the height by a few hundredths at most.
    assert np.median(np.abs(coarse.t - fine.t)) < 0.02
    assert np.percentile(np.abs(coarse.ground - fine.ground), 90) < 0.06


def test_the_sea_is_flat_and_its_floor_is_not() -> None:
    rng = np.random.default_rng(5)
    d = rng.normal(size=(3000, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    s = shape.evaluate(d, {**PARAMS, "kind": 2, "water": 0.58}, False, 8)
    wet = s.sea > 0
    assert 0.2 < wet.mean() < 0.9
    assert np.allclose(s.h[wet], 0.58)
    assert np.all(s.ground[wet] < 0.58 + 1e-9)
    assert np.ptp(s.ground[wet]) > 0.2


def test_octaves_follow_the_spacing() -> None:
    near = shape.octaves_for_spacing(1.0, 6.0e6)
    far = shape.octaves_for_spacing(40_000.0, 6.0e6)
    assert near[0] == 12 and near[1] > 5
    assert far == (5, 0) or far[0] < 12
