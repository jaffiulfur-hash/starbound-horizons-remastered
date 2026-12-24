"""The remaster's application object and its scene wiring.

:class:`RemasteredApp` is the original :class:`App` (same loop: fixed 60 Hz simulation step with a
bounded catch-up, events, scenes, audio, saves) with the OpenGL display and the remaster settings.

:func:`install_scene_overrides` points the original code's scene lookups at the remaster's scenes.
The original modules look scenes up by module attribute when they need one (a new flight, loading a
save, back to the title, pausing, landing, the surface), so swapping those attributes in this
process makes every path open the 3D versions without editing a line of the 2D game. The 2D game, started on its own, never runs this.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pygame

from starbound_horizons import __version__ as ORIGINAL_VERSION
from starbound_horizons.core.app import App
from starbound_horizons.core.config import Config
from starbound_horizons.core.input import InputMap, InputState
from starbound_horizons.core.perf import Profiler
from starbound_horizons.core.touch import TouchInput
from starbound_horizons.render.font import BitmapFont

from remastered import REMASTER_TITLE, __version__
from remastered.gfx.display import GLDisplay
from remastered.legacy_import import LegacySlot, scan_legacy
from remastered.settings import RemasterSettings, save_settings, settings_path

log = logging.getLogger(__name__)

_ORIGINALS: dict[str, object] = {}


def _override_table() -> list[tuple[object, str, object]]:
    """(module, name, remaster class) for every scene the original code looks up by name."""
    import starbound_horizons.scenes.gameplay as gameplay
    import starbound_horizons.scenes.main_menu as main_menu
    import starbound_horizons.scenes.pause as pause
    import starbound_horizons.scenes.surface as surface

    from remastered.scenes.flight3d import Flight3DScene
    from remastered.scenes.menus import RemasteredPauseScene, RemasteredTitleScene
    from remastered.scenes.surface3d import Landing3DScene, Surface3DScene

    return [(gameplay, "GameplayScene", Flight3DScene), (main_menu, "MainMenuScene", RemasteredTitleScene),
            (pause, "PauseScene", RemasteredPauseScene), (surface, "LandingScene", Landing3DScene),
            (surface, "SurfaceScene", Surface3DScene)]


def install_scene_overrides() -> None:
    for module, name, replacement in _override_table():
        key = f"{module.__name__}.{name}"  # type: ignore[attr-defined]
        _ORIGINALS.setdefault(key, getattr(module, name))
        setattr(module, name, replacement)


def remove_scene_overrides() -> None:
    """Undo :func:`install_scene_overrides` (tests)."""
    for module, name, _ in _override_table():
        key = f"{module.__name__}.{name}"  # type: ignore[attr-defined]
        if key in _ORIGINALS:
            setattr(module, name, _ORIGINALS[key])


class RemasteredApp(App):
    def __init__(self, config: Config, data_dir: Path, remaster: RemasterSettings | None = None,
                 legacy_dir: Path | None = None, headless: bool = False, **kwargs) -> None:  # type: ignore[no-untyped-def]
        super().__init__(config, data_dir, **kwargs)
        self.remaster = remaster if remaster is not None else RemasterSettings()
        self.legacy_dir = legacy_dir
        self.headless = headless
        self.display: GLDisplay | None = None  # type: ignore[assignment]

    def init(self) -> None:
        """As the original, but the window is the OpenGL display."""
        log.info("Starting %s %s on Starbound Horizons %s (pygame %s, SDL %s)", REMASTER_TITLE, __version__,
                 ORIGINAL_VERSION, pygame.version.ver, ".".join(map(str, pygame.get_sdl_version())))
        self.platform.prepare()
        pygame.display.init()
        self.display = GLDisplay(self.config.display, f"{REMASTER_TITLE} {__version__}", self.platform,
                                 settings=self.remaster, headless=self.headless)
        self._initialized = True  # so shutdown() releases what was made if opening fails
        self.display.open()
        pygame.key.set_repeat(0)
        self.input_map = InputMap(self.config.controls.bindings, fixed=self.platform.fixed_bindings)
        self.input = InputState(self.input_map)
        self.touch = TouchInput(self.display)
        self.touch_active = self.platform.display.touch_primary
        self.font = BitmapFont(scale=1)
        self.font_large = BitmapFont(scale=2)
        self.audio.init()  # no audio device: the original manager logs it and runs silently
        self._clock = pygame.time.Clock()
        self.profiler = Profiler(self.data_dir)

    def shutdown(self) -> None:
        if self._initialized and self.display is not None:
            try:
                self.display.release_gl()  # GPU objects go before the window and context do
            except Exception:  # noqa: BLE001 - shutdown must continue regardless
                log.exception("Error releasing OpenGL resources")
        super().shutdown()

    # Remaster settings -----------------------------------------------------------------------------
    def save_remaster_settings(self) -> bool:
        if not self.save_config_on_exit:
            return True
        return save_settings(self.remaster, settings_path(self.data_dir))

    def save_config(self) -> bool:
        ok = super().save_config()
        return self.save_remaster_settings() and ok

    def apply_remaster_settings(self) -> None:
        import math

        from remastered.scenes.flight3d import Flight3DScene

        if self.display is not None:
            self.display.settings = self.remaster
            self.display.settings_changed()
        for scene in self.scenes.stack:
            if isinstance(scene, Flight3DScene):
                scene.camera.fov = math.radians(self.remaster.fov)

    def legacy_slots(self) -> list[LegacySlot]:
        if self.legacy_dir is None:
            return []
        try:
            return scan_legacy(self.legacy_dir)
        except OSError:
            log.exception("Could not look for 2D saves in %s", self.legacy_dir)
            return []
