# The standalone game: pyinstaller packaging/client.spec (packaging/build.py does that, and what comes before and after).
import sys
from pathlib import Path

ROOT = Path(SPECPATH).parent
a = Analysis([str(ROOT / "packaging" / "launch.py")], pathex=[str(ROOT)],
             datas=[(str(ROOT / "starbound_online" / "assets"), "starbound_online/assets")],
             hiddenimports=["keyring.backends.Windows", "keyring.backends.SecretService", "keyring.backends.fail"],
             excludes=["tkinter", "numpy", "PIL", "sqlalchemy", "fastapi", "uvicorn", "alembic", "pytest", "setuptools", "starbound_online.backend", "starbound_online.worker"])
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, exclude_binaries=True, name="StarboundHorizonsOnline" if sys.platform == "win32" else "starbound-horizons-online",
          console=False, icon=str(ROOT / "build" / "icon.ico") if sys.platform == "win32" else None, upx=False)
COLLECT(exe, a.binaries, a.datas, name="StarboundHorizonsOnline", upx=False)
