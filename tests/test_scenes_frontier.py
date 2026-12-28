"""The Lunar Frontier's scenes, headless: its screen, the flight's part in it, the ending."""

from __future__ import annotations

import pytest

from starbound_remastered.content import frontier as content
from starbound_remastered.core.app import App
from starbound_remastered.scenes.frontier import FrontierEndingScene, FrontierScene
from starbound_remastered.scenes.rescue import RescueScene
from starbound_remastered.sim.sol import frontier as F
from starbound_remastered.sim.sol.flight import Controls6
from tests.test_scenes_sol import DT, app, key_of, press, sol_game  # noqa: F401  (``app`` is a fixture)


def frontier_game(app: App, at: str = "", mission: int = 0, seen: bool = False):  # type: ignore[no-untyped-def]  # noqa: F811
    scene = sol_game(app)
    f = scene.world.frontier
    f.join()
    f.mission = mission
    f.ending_seen = seen
    if mission >= 7:
        f.built = ["habitat"]
    if at:
        scene.session.set_down(F.pad(at))
    scene.read_controls = lambda: Controls6()
    for _ in range(4):
        app.frame(DT)
    return scene


def choose(app: App, key: str) -> None:  # noqa: F811
    top = app.scenes.top
    assert top.menu.select_key(key) is not False
    assert top.menu.current.key == key, key
    top.handle_action("ui_confirm")
    app.scenes.apply_pending()
    app.frame(DT)


def test_a_new_pilot_is_in_the_programme(app: App) -> None:  # noqa: F811
    from starbound_remastered.scenes.solflight import SolFlightScene
    from starbound_remastered.scenes.title import TitleScene

    title = TitleScene(app)
    app.start(title)
    title.new_sol_game()
    for _ in range(200):
        app.frame(DT)
        if isinstance(app.scenes.top, SolFlightScene):
            break
    scene = app.scenes.top
    for _ in range(5):
        app.frame(DT)
    assert scene.world.frontier.active and scene.transmissions.active


def test_every_page_opens_and_draws(app: App) -> None:  # noqa: F811
    scene = frontier_game(app, content.BASE, 8)
    scene.world.frontier.visited = ["tranquility"]
    press(app, key_of(app, "frontier"))
    screen = app.scenes.top
    assert isinstance(screen, FrontierScene)
    for page in ("missions", "sites", "base", "contracts"):
        choose(app, page)
        assert screen.page == page
        for i in range(len(screen.menu.items)):
            screen.menu.index = i
            app.frame(DT)
            assert screen.details()
        screen.handle_action("ui_back")
        assert screen.page == ""
    press(app, key_of(app, "frontier"))
    app.frame(DT)
    assert app.scenes.top is scene


def test_joining_from_an_older_save(app: App) -> None:  # noqa: F811
    scene = sol_game(app)
    press(app, key_of(app, "frontier"))
    app.frame(DT)
    assert not scene.world.frontier.active
    choose(app, "join")
    assert scene.world.frontier.active
    app.frame(DT)
    assert app.scenes.top.menu.current is not None


def test_courses_contracts_and_orders(app: App) -> None:  # noqa: F811
    scene = frontier_game(app, content.BASE, 13, seen=True)
    f, world = scene.world.frontier, scene.world
    world.credits, f.materials = 50000, 200
    scene.open_frontier("base")
    app.scenes.apply_pending()
    choose(app, "solar")
    assert f.ordered == ["solar"]
    app.scenes.top.back()
    app.scenes.apply_pending()
    assert app.scenes.top is scene
    scene.open_frontier("contracts")
    app.scenes.apply_pending()
    offer = f.offers(world.seed)[0]
    choose(app, offer.id)
    assert f.contract == offer
    choose(app, "contracts")
    choose(app, "drop")
    assert f.contract is not None
    choose(app, "drop")
    assert f.contract is None
    app.scenes.top.back()
    choose(app, "sites")
    choose(app, "taurus")
    assert app.scenes.top is scene
    assert scene.session.trip is not None and scene.session.trip.hop
    for _ in range(10):
        app.frame(DT)


def test_the_course_to_earth_from_the_ground(app: App) -> None:  # noqa: F811
    scene = frontier_game(app, content.BASE, 12)
    press(app, key_of(app, "frontier"))
    choose(app, "course")
    assert scene.session.trip is not None and scene.session.trip.target == "earth" and scene.session.landed is None


def test_a_tow_keeps_the_flight_in_sol(app: App) -> None:  # noqa: F811
    scene = frontier_game(app)
    old = scene.session
    scene.open_rescue("hull")
    app.scenes.apply_pending()
    assert isinstance(app.scenes.top, RescueScene)
    app.scenes.top.handle_action("ui_confirm")
    for _ in range(5):
        app.frame(DT)
    assert app.scenes.top is scene and scene.session is not old and scene.session is scene.world.sol


def test_the_ending_plays_once_and_gives_the_flight_back(app: App) -> None:  # noqa: F811
    scene = frontier_game(app, content.BASE, 13)
    for _ in range(30):
        app.frame(DT)
        if isinstance(app.scenes.top, FrontierEndingScene):
            break
    ending = app.scenes.top
    assert isinstance(ending, FrontierEndingScene) and scene.photo is ending
    for k in (0.0, 0.5, 0.99):
        ending.time = k * ending.length
        app.frame(DT)
        assert scene.view.fov == ending.view(scene.view).fov
    ending.time = ending.length
    for _ in range(3):
        app.frame(DT)
    assert app.scenes.top is scene and scene.photo is None and scene.world.frontier.ending_seen


@pytest.mark.parametrize("mission", range(0, 13, 3))
def test_the_tracker_draws_on_foot_and_in_flight(app: App, mission: int) -> None:  # noqa: F811
    scene = frontier_game(app, content.MISSIONS[mission].steps[0].site or "tranquility", mission)
    assert scene.session.start_eva(scene.world) == ""
    for _ in range(5):
        app.frame(DT)
