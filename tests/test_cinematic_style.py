"""The cinematic style upgrade: the default visual style, its own switches, the dramatic sky layout, the settings
menu, and the scenes that hand the window a cinematic camera or a letterbox."""

from __future__ import annotations

import math

import pytest

from starbound_remastered.core.config import Config
from starbound_remastered.gfx.renderer import sky_layout

SEED = 4242


def test_cinematic_is_the_default_and_its_switches_load():
    d = Config().display
    assert d.visual_style == "cinematic"
    assert (d.film_grain, d.light_shafts, d.motion_blur, d.depth_of_field, d.letterbox) == (True, True, True, True,
                                                                                           False)
    loaded = Config.from_dict({"display": {"film_grain": False, "letterbox": True, "motion_blur": "yes"}}).display
    assert loaded.film_grain is False and loaded.letterbox is True
    assert loaded.motion_blur is True  # a value of the wrong type is repaired to the default
    # A settings file saved in the astronomical style keeps it.
    assert Config.from_dict({"display": {"visual_style": "astronomical"}}).display.visual_style == "astronomical"


def test_the_dramatic_sky_has_nebulae_along_a_band_the_camera_sees():
    for seed in (1, 17, SEED, 99991):
        plain, dramatic = sky_layout(seed), sky_layout(seed, dramatic=True)
        assert 2 <= len(plain["nebulae"]) <= 4
        assert len(dramatic["nebulae"]) >= 6
        assert abs(sum(a * b for a, b in zip(dramatic["pole"], dramatic["centre"]))) < 1e-9
        assert 0.84 < dramatic["pole"][1] < 0.97  # it leans 15 to 32 degrees from the flight plane...
        assert dramatic["centre"][1] < 0.0  # ...with the core on the side the camera looks down on
        wide, *small = dramatic["nebulae"]
        assert 0.04 <= min(r for _, r, _ in small) and max(r for _, r, _ in small) < 0.2 < wide[1] <= 0.5
        assert dramatic["galaxies"][0][1] > max(g[1] for g in dramatic["galaxies"][1:])  # one large near neighbour
        heights = [abs(sum(a * b for a, b in zip(d, dramatic["pole"]))) for d, _, _ in small]
        assert max(heights) < 0.35  # in the band, as our galaxy's are
        for d, _, _ in dramatic["nebulae"]:
            assert math.isclose(sum(c * c for c in d), 1.0, rel_tol=1e-9)
    assert sky_layout(SEED) == sky_layout(SEED)  # deterministic
    assert sky_layout(SEED, True) == sky_layout(SEED, True)


@pytest.fixture
def app(tmp_path):
    from starbound_remastered.core.app import App
    from starbound_remastered.core.config import config_path, load_config
    from starbound_remastered.platform import current as current_platform

    config = load_config(config_path(tmp_path), current_platform())
    application = App(config, tmp_path, seed=1234, save_config_on_exit=False, sound=False, headless=True)
    application.init()
    yield application
    application.shutdown()


def test_the_settings_menu_has_the_cinematic_switches(app):
    from starbound_remastered.scenes.settings import SettingsScene

    scene = SettingsScene(app)
    items = {item.key: item for item in scene.section_items("graphics")}
    for key in ("light_shafts", "film_grain", "depth_of_field", "motion_blur", "letterbox"):
        assert key in items
        assert items[key].enabled()
    d = app.config.display
    items["letterbox"].adjust(1)
    assert d.letterbox is True
    d.visual_style = "astronomical"
    assert not items["film_grain"].enabled()  # the cinematic switches only mean something in that style
    assert items["eye_adaptation"].enabled()


class _Window:
    """What the scenes hand the window each frame (headless runs have no GL window to receive it)."""

    def __init__(self) -> None:
        self.shots: list = []
        self.letterbox = False

    def cinema_shot(self, view, focus: float) -> None:  # type: ignore[no-untyped-def]
        self.shots.append((view, focus))


def test_the_title_backdrop_returns_its_view_and_focus():
    from starbound_remastered.scenes.title import TitleBackdrop

    class _R:  # a renderer that records nothing: only the camera maths is under test
        astronomical = False

        def __getattr__(self, name):  # type: ignore[no-untyped-def]
            if name == "model_mesh":
                return lambda *a, **k: None
            return lambda *a, **k: None

    backdrop = TitleBackdrop.__new__(TitleBackdrop)  # without its GPU planet textures
    backdrop.giant = backdrop.moon = None
    view, focus = backdrop.draw(_R(), 25.0, (1280, 720))
    assert 60.0 < focus < 150.0  # the camera rides 70-90 m behind the ship
    assert view.size == (1280, 720)


def test_cutscenes_focus_on_the_ship_or_what_they_look_at(app):
    from starbound_remastered.scenes.cutscene import CutsceneScene
    from starbound_remastered.scenes.flight import FlightScene

    flight = FlightScene(app, SEED)
    app.start(flight)
    app.scenes.apply_pending()
    from starbound_remastered.content.story import CUTSCENES

    cut_id = next(iter(CUTSCENES))
    scene = CutsceneScene(app, flight, cut_id)
    window = _Window()
    frame = type("F", (), {"r": object(), "ui": None, "size": (1280, 720), "window": window})()
    flight._space_view = type("S", (), {"draw": staticmethod(lambda *a, **k: None)})()
    scene.draw_ui = lambda *a, **k: None  # type: ignore[method-assign]
    scene.render(frame, 1.0)
    assert len(window.shots) == 1
    view, focus = window.shots[0]
    assert 5.0 < focus < 2000.0
