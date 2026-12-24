"""The astronomical sky on a real GPU: the bake equals the model, the cubemap is not mirrored, star sprites
carry their flux, and the eye adapts. Opt-in like ``test_gl_smoke.py``:
``SBH_GL_SMOKE=1 .venv/bin/python -m pytest tests/test_gl_sky.py``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    not os.environ.get("SBH_GL_SMOKE") or not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")),
    reason="set SBH_GL_SMOKE=1 on a machine with a display to run the real-GPU sky checks")


@pytest.fixture(scope="module")
def measured() -> dict:
    env = {k: v for k, v in os.environ.items() if k not in ("SDL_VIDEODRIVER", "SDL_AUDIODRIVER")}
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, str(root / "tests" / "gl_sky_check.py")], cwd=root, env=env,
                            capture_output=True, text=True, timeout=300)
    lines = [ln for ln in result.stdout.splitlines() if ln.startswith("{")]
    assert lines, f"{result.stdout[-2000:]}\n{result.stderr[-3000:]}"
    return json.loads(lines[-1])


def test_gpu_bake_equals_the_model(measured: dict) -> None:
    # Half floats (about 0.1%), single-precision marching: within 2%.
    assert 0.98 < measured["bake_ratio_min"] and measured["bake_ratio_max"] < 1.02


def test_the_sky_is_where_it_belongs(measured: dict) -> None:
    # A mirrored or rotated cubemap would put these landmarks (clouds, rifts, the LMC) elsewhere: factors off,
    # not percent. (Bilinear filtering of the cube softens steep gradients by a few percent.)
    for name, ratio in measured["centre_ratio"].items():
        assert 0.95 < ratio < 1.05, name


def test_star_sprites_carry_their_flux(measured: dict) -> None:
    # The brighter sprites (several pixels wide) to 3%; the faintest, 2.6 pixels, are their Gaussian sampled at
    # a handful of pixel centres, which sums to within 10% of its integral. -6 is drawn at BRIGHTEST_DRAWN.
    for mag, ratio in measured["star_energy_ratio"].items():
        tol = 0.10 if float(mag) > 3.0 else 0.03
        assert abs(ratio - 1.0) < tol, mag


def test_eye_adaptation(measured: dict) -> None:
    assert measured["adapt_dark"] > 15.0
    assert measured["adapt_light"] < 1.05
    assert measured["adapt_none"] == pytest.approx(1.0, abs=0.02)
    assert measured["adapt_manual_rising"] > 1.5  # manual: the dark-adapted eye, whatever the light
