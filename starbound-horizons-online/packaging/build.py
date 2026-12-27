"""Build the standalone client for this system into dist/, check it, and pack it.

    python packaging/build.py             Windows: a zip, and an installer if Inno Setup is here. Linux: a tar.gz

Build on the oldest system you want to support; a build only runs on its own kind of system.
"""

from __future__ import annotations

import hashlib
import importlib.metadata as metadata
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame  # noqa: E402

from starbound_online import __version__  # noqa: E402
from starbound_online.client import art  # noqa: E402

WINDOWS = sys.platform == "win32"


def icon(build: Path) -> None:
    """The game's own ship, drawn by its own code. An .ico may simply hold a PNG."""
    pygame.init()
    pygame.image.save(art.icon(256), build / "icon.png")
    png = (build / "icon.png").read_bytes()
    (build / "icon.ico").write_bytes(struct.pack("<HHHBBBBHHII", 0, 1, 1, 0, 0, 0, 0, 1, 32, len(png), 22) + png)


def licences(folder: Path) -> None:
    """Every package in the client, with the licence files it came with."""
    folder.mkdir()
    shutil.copy(ROOT / "CREDITS.md", folder)
    shutil.copy(ROOT / "starbound_online" / "assets" / "fonts" / "OFL.txt", folder / "Chakra Petch (OFL).txt")
    names = re.findall(r"^([a-z0-9][a-z0-9._-]*)==", (ROOT / "requirements" / "client.txt").read_text(encoding="utf-8"), re.M)
    lines = []
    for name in names:
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue  # for the other system
        info = dist.metadata
        lines.append(f"{info['Name']} {dist.version}: {info.get('License-Expression') or (info.get('License') or 'see its files').splitlines()[0]}")
        for f in dist.files or []:
            if re.search(r"(licen[sc]e|copying|notice|authors)", f.name, re.I) and f.locate().is_file() and f.suffix not in (".py", ".pyc"):
                to = folder / name / f.name
                to.parent.mkdir(exist_ok=True)
                shutil.copy(f.locate(), to)
    (folder / "packages.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def check(program: Path) -> None:
    """Run the finished program, away from the source, with none of this Python's settings."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        said = Path(folder) / "said.txt"
        env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")} | {"SHO_DATA_DIR": folder, "SHO_OUTPUT": str(said)}
        done = subprocess.run([str(program), "--smoke-test"], cwd=folder, env=env, capture_output=True, text=True, timeout=120)
        words = done.stdout + done.stderr + (said.read_text(encoding="utf-8") if said.exists() else "")
        print(words.strip())
        if done.returncode or "smoke test: webrtc ok, flight ok" not in words:
            sys.exit(f"the finished program doesn't work (code {done.returncode})")


def main() -> None:
    build, dist = ROOT / "build", ROOT / "dist"
    build.mkdir(exist_ok=True)
    dist.mkdir(exist_ok=True)
    icon(build)
    subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--log-level=WARN", "--workpath", str(build / "work"), "--distpath", str(build / "out"),
                    str(ROOT / "packaging" / "client.spec")], check=True, cwd=ROOT)
    folder = build / "out" / "StarboundHorizonsOnline"
    licences(folder / "licences")
    shutil.copy(ROOT / "packaging" / "READ ME.txt", folder)
    shutil.copy(build / "icon.png", folder)
    name = f"StarboundHorizonsOnline-{__version__}-{'windows' if WINDOWS else 'linux'}-{platform.machine().lower().replace('amd64', 'x86_64')}"
    check(folder / ("StarboundHorizonsOnline.exe" if WINDOWS else "starbound-horizons-online"))
    if not WINDOWS:
        shutil.copy(ROOT / "packaging" / "install-linux.sh", folder / "install.sh")
    made = [Path(shutil.make_archive(str(dist / name), "zip" if WINDOWS else "gztar", folder.parent, folder.name))]
    inno = Path(os.environ.get("ProgramFiles(x86)", "")) / "Inno Setup 6" / "ISCC.exe"
    if WINDOWS and inno.exists():
        subprocess.run([str(inno), "/Q", f"/DVersion={__version__}", f"/O{dist}", f"/F{name}-setup", str(ROOT / "packaging" / "windows.iss")], check=True)
        made.append(dist / f"{name}-setup.exe")
    for path in made:
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        Path(f"{path}.sha256").write_text(f"{digest}  {path.name}\n", encoding="utf-8")
        print(f"{path.relative_to(ROOT)}  {path.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
