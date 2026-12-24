"""Real OpenGL smoke test: opens a window, renders every screen, checks the screenshots aren't blank.

Opt-in because it needs a display and a GPU: ``SBH_GL_SMOKE=1 .venv/bin/python -m pytest tests/test_gl_smoke.py``.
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
    reason="set SBH_GL_SMOKE=1 on a machine with a display to run the real-GPU smoke test")


def test_every_screen_renders(tmp_path: Path) -> None:
    env = {k: v for k, v in os.environ.items() if k not in ("SDL_VIDEODRIVER", "SDL_AUDIODRIVER")}
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, "-m", "starbound_remastered.smoke", "--out", str(tmp_path),
                             "--size", "1280x720"], cwd=root, env=env, capture_output=True, text=True, timeout=600)
    report = json.loads((tmp_path / "report.json").read_text())
    failed = {name: stage.get("error") for name, stage in report["stages"].items() if not stage["ok"]}
    assert not failed, f"{failed}\n{result.stdout[-2000:]}\n{result.stderr[-2000:]}"
