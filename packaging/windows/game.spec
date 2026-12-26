# PyInstaller: the game as a folder with StarboundHorizons.exe (see packaging/README.md).
#   pyinstaller --noconfirm packaging/windows/game.spec
import re
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules, copy_metadata
from PyInstaller.utils.win32.versioninfo import (
    FixedFileInfo, StringFileInfo, StringStruct, StringTable, VarFileInfo, VarStruct, VSVersionInfo)

ROOT = Path(SPECPATH).parents[1]
HERE = ROOT / "packaging" / "windows"
VERSION = re.search(r'__version__ = "(.*)"', (ROOT / "starbound_remastered" / "__init__.py").read_text("utf-8")).group(1)
NUMBERS = tuple(int(n) for n in VERSION.split(".")) + (0,)

datas = [(str(ROOT / "starbound_remastered" / "assets"), "starbound_remastered/assets")]
binaries = []
hidden = collect_submodules("starbound_remastered")  # scenes import each other inside functions
# The voices: Piper with its espeak-ng data, and onnxruntime. The voice model is downloaded on first run.
for package in ("piper_tts", "onnxruntime"):
    d, b, h = collect_all(package, exclude_datas=["**/tools/**", "**/transformers/**", "**/quantization/**"],
                          filter_submodules=lambda name: not re.search(r"\.(tools|transformers|quantization|train)\b", name))
    datas += d
    binaries += b
    hidden += h
hidden += ["vulkan", "_cffi_backend"]  # ray tracing: imported only when it is switched on
datas += collect_data_files("vulkan")  # its C declarations
for package in ("pygame", "moderngl", "glcontext", "numpy", "vulkan", "cffi", "piper-tts", "onnxruntime"):
    datas += copy_metadata(package)  # their licences

version = VSVersionInfo(
    ffi=FixedFileInfo(filevers=NUMBERS, prodvers=NUMBERS),
    kids=[StringFileInfo([StringTable("040904B0", [
        StringStruct("FileDescription", "Starbound Horizons Remastered"),
        StringStruct("ProductName", "Starbound Horizons Remastered"),
        StringStruct("FileVersion", VERSION), StringStruct("ProductVersion", VERSION),
        StringStruct("OriginalFilename", "StarboundHorizons.exe"),
    ])]), VarFileInfo([VarStruct("Translation", [1033, 1200])])])

a = Analysis([str(HERE / "launcher.py")], pathex=[str(ROOT)], binaries=binaries, datas=datas, hiddenimports=hidden,
             excludes=["tkinter", "pytest", "torch", "sympy", "PIL"])
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="StarboundHorizons", console=False, upx=False,
          icon=str(HERE / "game.ico"), version=version)
COLLECT(exe, a.binaries, a.datas, upx=False, name="StarboundHorizonsRemastered")
