"""Real OpenGL: runs ``python -m remastered.smoke`` in its own process on the real display.

Skipped when there is no display (CI over SSH); the dummy SDL driver cannot test OpenGL.
Set SBH_SKIP_GL=1 to skip it on purpose.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HAS_DISPLAY = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def _real_display_env(tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in ("SDL_VIDEODRIVER", "SDL_AUDIODRIVER")}
    env["SBH_DATA_DIR"] = str(tmp_path / "no-2d-data")  # never read the real 2D data in tests
    env["PYTHONPATH"] = str(ROOT)
    return env


@pytest.mark.skipif(not HAS_DISPLAY or os.environ.get("SBH_SKIP_GL") == "1", reason="needs a real display")
def test_opengl_smoke(tmp_path):
    out = tmp_path / "smoke"
    proc = subprocess.run([sys.executable, "-m", "remastered.smoke", "--out", str(out), "--size", "960x540"],
                          cwd=ROOT, env=_real_display_env(tmp_path), capture_output=True, text=True, timeout=180)
    report_path = out / "report.json"
    assert report_path.exists(), proc.stdout + proc.stderr
    report = json.loads(report_path.read_text())
    failed = [name for name, r in report["checks"].items() if not r["ok"]]
    assert report["ok"], f"failed: {failed}\n{report.get('error', '')}\n{proc.stderr[-2000:]}"
    assert "GL_RENDERER" in report["renderer"]
    for name in ("01-title", "02-flight-overhead", "03-flight-chase", "04-after-resize", "05-paused"):
        assert (out / f"{name}.png").stat().st_size > 10_000


def test_original_2d_entry_point_still_runs(tmp_path):
    """The untouched 2D game launches, flies a few frames and exits cleanly (headless)."""
    legacy_python = ROOT / ".venv" / "bin" / "python"
    python = str(legacy_python) if legacy_python.exists() else sys.executable
    env = {**os.environ, "SDL_VIDEODRIVER": "dummy", "SDL_AUDIODRIVER": "dummy", "PYTHONPATH": str(ROOT)}
    proc = subprocess.run([python, "-m", "starbound_horizons", "--quick-start", "--max-frames", "60", "--no-sound",
                           "--no-save-config", "--data-dir", str(tmp_path / "2d")], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    log = (tmp_path / "2d" / "logs" / "starbound.log").read_text()
    assert "GameplayScene" in log and "Shutdown complete" in log
    assert "remastered" not in log.lower()


def test_remaster_help_and_version():
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    proc = subprocess.run([sys.executable, "-m", "remastered", "--version"], cwd=ROOT, env=env, capture_output=True,
                          text=True, timeout=60)
    assert proc.returncode == 0 and "0.1.0" in proc.stdout
