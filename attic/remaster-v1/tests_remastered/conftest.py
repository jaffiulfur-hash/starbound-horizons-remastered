"""Headless setup for the remaster's tests (the GL smoke test starts its own process with a real display)."""

import os

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

import pygame  # noqa: E402
import pytest  # noqa: E402

from starbound_horizons.core.config import Config  # noqa: E402
from starbound_horizons.platform.desktop import DesktopPlatform  # noqa: E402

from remastered.app3d import RemasteredApp, install_scene_overrides, remove_scene_overrides  # noqa: E402
from remastered.settings import RemasterSettings  # noqa: E402


@pytest.fixture(autouse=True, scope="session")
def _pygame_session():
    pygame.display.init()
    install_scene_overrides()
    yield
    remove_scene_overrides()
    pygame.quit()


def make_app(tmp_path, seed: int = 1234, mode: str = "overhead", legacy_dir=None):  # type: ignore[no-untyped-def]
    from remastered.scenes.menus import RemasteredTitleScene

    app = RemasteredApp(Config(), tmp_path, remaster=RemasterSettings(camera_mode=mode),
                        legacy_dir=legacy_dir if legacy_dir is not None else tmp_path / "no-legacy",
                        headless=True, seed=seed, sound=False, save_config_on_exit=False,
                        platform=DesktopPlatform({}, "linux"))
    app.init()
    app.start(RemasteredTitleScene(app))
    return app


@pytest.fixture
def app(tmp_path):
    application = make_app(tmp_path)
    yield application
    application.shutdown()
    pygame.display.init()


@pytest.fixture
def flight(app):
    app.scenes.top.new_game()
    app.scenes.apply_pending()
    return app.scenes.top
