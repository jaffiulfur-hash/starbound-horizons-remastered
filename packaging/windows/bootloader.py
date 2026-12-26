"""Installs PyInstaller with a bootloader that asks for the fast GPU (run by the Windows build).

    python packaging/windows/bootloader.py

NVIDIA's and AMD's drivers look for two exported variables in the *program file* to choose the discrete GPU on
a PC with two. The program file is PyInstaller's bootloader, so it is built from source with them added (needs
Visual Studio's C compiler, which GitHub's Windows machines have)."""

from __future__ import annotations

import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

VERSION = "6.22.3"
EXPORTS = """
/* Starbound Horizons Remastered: run on the discrete GPU of a PC with two. */
__declspec(dllexport) unsigned long NvOptimusEnablement = 0x00000001;
__declspec(dllexport) int AmdPowerXpressRequestHighPerformance = 1;
"""


def main() -> int:
    pip = [sys.executable, "-m", "pip"]
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([*pip, "download", f"pyinstaller=={VERSION}", "--no-binary", "pyinstaller", "--no-deps",
                        "-d", tmp], check=True)
        archive = next(Path(tmp).glob("pyinstaller-*.tar.gz"))
        with tarfile.open(archive) as tar:
            tar.extractall(tmp, filter="data")
        source = Path(tmp) / archive.name.removesuffix(".tar.gz")
        main_c = source / "bootloader" / "src" / "main.c"
        main_c.write_text(main_c.read_text("utf-8") + EXPORTS, "utf-8")
        subprocess.run([*pip, "install", "--force-reinstall", "--no-cache-dir", str(source)], check=True,
                       env={**os.environ, "PYINSTALLER_COMPILE_BOOTLOADER": "1"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
