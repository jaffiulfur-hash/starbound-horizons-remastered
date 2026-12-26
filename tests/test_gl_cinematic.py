"""The cinematic style on a real GPU: light shafts, the depth copy, depth of field, motion blur, the letterbox
and the dramatic sky. Opt-in like ``test_gl_smoke.py``:
``SBH_GL_SMOKE=1 .venv/bin/python -m pytest tests/test_gl_cinematic.py``.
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
    reason="set SBH_GL_SMOKE=1 on a machine with a display to run the real-GPU cinematic checks")


@pytest.fixture(scope="module")
def measured() -> dict:
    env = {k: v for k, v in os.environ.items() if k not in ("SDL_VIDEODRIVER", "SDL_AUDIODRIVER")}
    root = Path(__file__).resolve().parents[1]
    env["PYTHONPATH"] = str(root)
    result = subprocess.run([sys.executable, str(root / "tests" / "gl_cinematic_check.py")], cwd=root, env=env,
                            capture_output=True, text=True, timeout=300)
    lines = [ln for ln in result.stdout.splitlines() if ln.startswith("{")]
    assert lines, f"{result.stdout[-2000:]}\n{result.stderr[-3000:]}"
    return json.loads(lines[-1])


def test_a_star_on_screen_casts_light_shafts(measured: dict) -> None:
    assert measured["star_lights"] == 1
    assert measured["shafts_on"] > 0 and measured["shafts_energy"] > 0
    assert measured["shafts_behind"] == 0.0  # a star behind the camera casts none


def test_the_depth_copy_reads_true_distances(measured: dict) -> None:
    # The ship's centre is 40 m off; its nearest point (nose or tail of a ~20 m hull) about 30 m.
    assert 25.0 < measured["centre_distance"] < 40.0


def test_depth_of_field_blurs_what_is_out_of_focus(measured: dict) -> None:
    assert measured["dof_far_ratio_near_focus"] < 0.8  # the far ship blurs when the near one is in focus
    assert measured["dof_near_ratio_near_focus"] > 0.9  # the one in focus stays sharp
    assert measured["dof_near_ratio_far_focus"] < 0.8  # and blurs when the focus moves away


def test_motion_blur_smears_a_turning_camera(measured: dict) -> None:
    assert measured["motion_blur_ratio"] < 0.85
    assert measured["motion_still_diff"] < 1.0  # a still camera: the same picture (8-bit dither aside)


def test_letterbox_bars(measured: dict) -> None:
    assert measured["letterbox_top"] <= 1.0  # black, but for the dither
    assert measured["letterbox_middle"] > 10.0
    assert measured["no_letterbox_top"] > 10.0


def test_the_dramatic_sky_is_bright_where_the_galaxy_is_and_dark_elsewhere(measured: dict) -> None:
    assert measured["sky_core"] > 0.03 > 0.01 > measured["sky_off_band"]
    red, _, blue = measured["sky_core_colour"]
    assert red > 1.2 * blue  # the core is warm
    assert measured["nebulae_dramatic"] > measured["nebulae_plain"]
    assert measured["sky_cinematic_face"] >= 1024
