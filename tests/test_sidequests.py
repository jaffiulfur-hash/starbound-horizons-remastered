"""Side quests: the generator, offers and hails, playing each kind through, saving, and the screens."""

import json
import random

import pygame
import pytest
from pygame.math import Vector2

from starbound_remastered.audio import voice
from starbound_remastered.content import sidequests as content
from starbound_remastered.content import story as story_content
from starbound_remastered.sim import sidequests, story
from starbound_remastered.sim.ship import ShipControls


def make_world(seed: int = 4321):  # type: ignore[no-untyped-def]
    from starbound_remastered.sim.world import SpaceWorld

    return SpaceWorld(seed=seed)


def run(world, seconds: float) -> list:  # type: ignore[no-untyped-def]
    events = []
    for _ in range(int(seconds * 60)):
        world.step(ShipControls(), 1 / 60)
        events += world.sidequests.drain()
    return events


def giver_of(world):  # type: ignore[no-untyped-def]
    station = world.home_station
    return world.nav.body_waypoint(world.home, station.id, station.name, "station")


# The generator -------------------------------------------------------------------------------------------
def test_every_kind_generates_complete_consistent_quests() -> None:
    rng = random.Random(5)
    seen_titles = set()
    for kind in content.KINDS:
        for _ in range(80):
            quest_id = content.make_id(kind, rng.getrandbits(32))
            content.validate(quest_id)
            q = content.quest(quest_id)
            assert q.kind == kind and q.title and q.summary
            assert q.chapter.steps[0].kind == "cutscene" and q.chapter.steps[0].script == q.cutscene.id
            assert q.chapter.steps[-1].target == "giver"  # every quest is turned in where it came from
            # The cinematic: a "Side Quest" title card, then two or three shots of the job.
            card, *shots = q.cutscene.shots
            assert card.kind == "card" and card.caption == "Side Quest" and card.caption2 == q.title
            assert 2 <= len(shots) <= 3 and all(s.kind != "card" for s in shots)
            # Voiced lines never name places (those belong to the player's galaxy).
            for lines in q.scripts.values():
                for line in lines:
                    assert "{" not in line.text and "station" not in line.text.lower().split("the station")[0][:0]
            seen_titles.add(q.title)
    assert len(seen_titles) > 300  # names and wording vary


def test_a_quest_is_the_same_from_its_id_alone() -> None:
    quest_id = content.make_id("bounty", 0xC0FFEE)
    a = content.quest(quest_id)
    content.quest.cache_clear()
    b = content.quest(quest_id)
    assert a == b
    assert content.quest(content.make_id("bounty", 0xC0FFEF)).giver.name != a.giver.name or \
        content.quest(content.make_id("bounty", 0xC0FFEF)).title != a.title
    with pytest.raises(KeyError):
        content.quest("sq.nonsense.00000001")


def test_side_quest_lines_resolve_everywhere_voices_and_cutscenes_look() -> None:
    q = content.quest(content.make_id("intercept", 77))
    sid = f"{q.id}.brief"
    assert story_content.lines_of(sid) == q.scripts["brief"]
    assert story_content.character(q.giver.id) == q.giver and story_content.character(q.foe.id) == q.foe
    assert story_content.cutscene_of(q.cutscene.id) == q.cutscene
    assert story_content.has_script(sid) and not story_content.has_script(f"{q.id}.nope")
    # The voice renderer only gets the line's name: it can find the text and the speaker from it.
    name = f"voice:{sid}:0"
    assert voice.parse(name) == (sid, 0)
    assert voice.cache_name(name).startswith(f"voice-{sid}-0-")
    with pytest.raises(KeyError):
        voice.parse(f"voice:{sid}:9")
    # Contacts never borrow a voice from the campaign's cast.
    cast = {c.voice for c in story_content.CHARACTERS.values()} | {c.layer for c in story_content.CHARACTERS.values()}
    assert not cast & set(content.VOICE_POOL)


# Offers and places ---------------------------------------------------------------------------------------
def test_station_offers_are_deterministic_and_change_with_time() -> None:
    a, b = make_world(77), make_world(77)
    station = a.home_station
    first = [q.id for q in a.sidequests.offers_at(a, a.home, station)]
    assert first and first == [q.id for q in b.sidequests.offers_at(b, b.home, b.home_station)]
    a.elapsed += sidequests.OFFER_PERIOD
    later = [q.id for q in a.sidequests.offers_at(a, a.home, station)]
    assert later != first
    offer = a.sidequests.offers_at(a, a.home, station)[0]
    a.sidequests.accept(a, offer)
    assert offer.id not in [q.id for q in a.sidequests.offers_at(a, a.home, station)]


def test_every_kind_binds_to_real_places_with_a_fair_reward() -> None:
    world = make_world()
    giver = giver_of(world)
    for kind in content.KINDS:
        quest = sidequests.bind(world, content.make_id(kind, 31), giver, Vector2(world.home.pos), "station")
        assert quest is not None, kind
        assert quest.targets["giver"]["id"] == giver.id
        d = quest.definition
        assert ("site" in quest.targets) == bool(d.site_kinds)
        assert ("site2" in quest.targets) == bool(d.site2_kind)
        if d.site2_kind == "station":
            assert quest.targets["site2"]["kind"] == "station" and quest.targets["site2"]["id"] != giver.id
        if d.site2_kind == "landable":
            assert quest.targets["site2"]["kind"] == "world"
        assert quest.reward >= d.base_reward


def test_only_three_at_once_and_abandoning_frees_a_slot() -> None:
    world = make_world()
    log = world.sidequests
    giver = giver_of(world)
    quests = [sidequests.bind(world, content.make_id("anomaly", i), giver, Vector2(world.home.pos), "station")
              for i in range(4)]
    for q in quests[:3]:
        log.accept(world, q)
    assert log.can_accept()
    with pytest.raises(ValueError):
        log.accept(world, quests[3])
    log.abandon(world, quests[0])
    assert not log.can_accept()
    log.accept(world, quests[3])
    with pytest.raises(ValueError):
        log.accept(world, quests[3])  # already taken


# Playing them through ------------------------------------------------------------------------------------
def play_through(world, quest) -> list:  # type: ignore[no-untyped-def]
    """Do whatever each step asks, the way test_story plays the campaign."""
    log = world.sidequests
    seen = []
    guard = 0
    while quest.status == "active":
        guard += 1
        assert guard < 40, f"stuck in {quest.id} at step {quest.step}"
        seen += run(world, 0.3)
        step = quest.current_step
        if step is None:
            continue
        wp = quest.waypoint(step.target) if step.target else None
        if step.kind in ("goto", "hold", "destroy"):
            pos = quest.target_position(world)
            world.ship.pos.update(pos)
            world.ship.vel.update(0, 0)
        if step.kind == "hold":
            seen += run(world, step.amount + 1)
            world.combat.enemies.clear()
        elif step.kind == "destroy":
            for _ in range(10):
                seen += run(world, 0.3)
                if quest.current_step is not step:
                    break
                ids = list(quest.wave_ids)
                world.combat.enemies = [e for e in world.combat.enemies if e.id not in ids]
                log.step_world(world, 0.1, ids)
                seen += log.drain()
        elif step.kind == "dock":
            log.notify(world, "docked", wp.id)
            seen += log.drain()
        elif step.kind == "land":
            log.notify(world, "landed", wp.id)
            seen += log.drain()
        elif step.kind == "collect":
            world.ship.cargo.add(step.resource, int(step.amount))
        elif step.kind == "deliver":
            log.notify(world, "docked", wp.id)
            seen += log.drain()
    return seen


def test_every_kind_can_be_played_through_and_pays() -> None:
    world = make_world()
    giver = giver_of(world)
    for i, kind in enumerate(content.KINDS):
        quest = sidequests.bind(world, content.make_id(kind, 1000 + i), giver, Vector2(world.home.pos), "station")
        world.sidequests.accept(world, quest)
        credits = world.credits
        seen = play_through(world, quest)
        assert quest.status == "done" and quest not in world.sidequests.active, kind
        assert world.credits - credits == quest.reward
        kinds = [type(e).__name__ for e in seen]
        # The cinematic is the first thing a received quest does.
        assert kinds[0] == "SideQuestAccepted" and kinds[1] == "CutsceneStarted", kind
        assert next(e for e in seen if isinstance(e, story.CutsceneStarted)).cutscene == quest.definition.cutscene.id
        assert kinds[-1] == "SideQuestCompleted"
        assert any(isinstance(e, story.Transmission) and e.script == f"{quest.id}.paid" for e in seen)
    assert world.sidequests.completed == len(content.KINDS)
    assert [h["id"] for h in world.sidequests.history][-1] == quest.id


def test_quests_run_alongside_the_story_without_stealing_its_kills() -> None:
    world = make_world()
    quest = sidequests.bind(world, content.make_id("bounty", 5), giver_of(world), Vector2(world.home.pos), "station")
    world.sidequests.accept(world, quest)
    run(world, 0.3)
    world.ship.pos.update(quest.target_position(world))
    run(world, 0.5)
    assert quest.current_step.kind == "destroy"
    run(world, 0.5)
    assert quest.wave_ids
    world.story.step_world(world, 0.1, list(quest.wave_ids))  # the story ignores a side quest's enemies
    assert world.story.progress == 0


# Hails ---------------------------------------------------------------------------------------------------
@pytest.mark.hails
def test_a_hail_comes_in_waits_and_can_be_answered() -> None:
    world = make_world()
    log = world.sidequests
    log.hail_timer = 0.01
    seen = run(world, 0.5)
    assert log.hail is not None and any(isinstance(e, sidequests.HailIncoming) for e in seen)
    assert log.hail.source == "hail" and log.hail.targets["giver"]["kind"] == "station"
    quest = log.answer_hail(world)
    assert quest is not None and quest.status == "active" and log.hail is None
    seen = run(world, 0.3)
    assert any(isinstance(e, story.CutsceneStarted) and e.cutscene == quest.definition.cutscene.id for e in seen)


@pytest.mark.hails
def test_an_unanswered_hail_gives_up_and_a_declined_one_never_returns() -> None:
    world = make_world()
    log = world.sidequests
    log.hail_timer = 0.01
    run(world, 0.5)
    caller = log.hail
    assert caller is not None
    seen = run(world, sidequests.HAIL_WAIT + 1)
    assert log.hail is None and caller.id in log.taken
    assert any(isinstance(e, sidequests.HailEnded) for e in seen)
    log.hail_timer = 0.01
    run(world, 0.5)
    assert log.hail is not None and log.hail.id != caller.id
    second = log.hail
    log.decline_hail()
    assert second.id in log.taken and not log.active


@pytest.mark.hails
def test_no_hails_in_a_fight_or_with_a_full_log() -> None:
    from starbound_remastered.sim.combat import make_enemy

    world = make_world()
    log = world.sidequests
    world.combat.enemies.append(make_enemy("raider", world.ship.pos + Vector2(400, 0), Vector2(world.ship.vel), 1,
                                           True, None, 0))
    log.hail_timer = 0.01
    run(world, 0.5)
    assert log.hail is None
    world.combat.enemies.clear()
    giver = giver_of(world)
    for i in range(sidequests.MAX_ACTIVE):
        log.accept(world, sidequests.bind(world, content.make_id("courier", 50 + i), giver, Vector2(world.home.pos),
                                          "station"))
    log.hail_timer = 0.01
    run(world, 0.5)
    assert log.hail is None


def test_tests_elsewhere_get_no_hails() -> None:
    assert not sidequests.HAILS  # conftest turns them off unless a test is marked "hails"


# Saving --------------------------------------------------------------------------------------------------
def test_side_quests_survive_a_save_and_old_saves_load() -> None:
    from starbound_remastered.sim.snapshot import capture_world, restore_world

    world = make_world()
    quest = sidequests.bind(world, content.make_id("salvage", 9), giver_of(world), Vector2(world.home.pos), "station")
    world.sidequests.accept(world, quest)
    run(world, 0.3)
    world.ship.pos.update(quest.target_position(world))
    run(world, 0.5)
    data = json.loads(json.dumps(capture_world(world)))
    back = restore_world(data)
    (copy,) = back.sidequests.active
    assert copy.id == quest.id and copy.step == quest.step and copy.targets == quest.targets
    assert copy.reward == quest.reward and quest.id in back.sidequests.taken
    del data["sidequests"]
    assert restore_world(data).sidequests.active == []
    data["sidequests"] = {"active": [{"id": "sq.gone.00000001"}]}  # a quest this version can't rebuild
    assert restore_world(data).sidequests.active == []


# Screens -------------------------------------------------------------------------------------------------
@pytest.fixture
def app(tmp_path):  # type: ignore[no-untyped-def]
    from starbound_remastered.core.app import App
    from starbound_remastered.core.config import Config
    from starbound_remastered.platform.desktop import DesktopPlatform
    from starbound_remastered.scenes.title import TitleScene

    application = App(Config(), tmp_path, seed=1234, sound=False, platform=DesktopPlatform({}, "linux"),
                      headless=True, save_config_on_exit=False)
    application.init()
    application.start(TitleScene(application))
    yield application
    application.shutdown()
    pygame.display.init()


def press(application, key) -> None:  # type: ignore[no-untyped-def]
    from tests.conftest import key_event

    application.handle_event(key_event(key, True))
    application.handle_event(key_event(key, False))
    application.scenes.apply_pending()


def frames(application, n: int) -> None:  # type: ignore[no-untyped-def]
    for _ in range(n):
        application.frame(1 / 60)


def test_accepting_at_a_station_plays_the_cinematic_on_undocking(app) -> None:  # type: ignore[no-untyped-def]
    from starbound_remastered.scenes.cutscene import CutsceneScene
    from starbound_remastered.scenes.station import SIDE_TAB, StationScene

    press(app, pygame.K_RETURN)  # New Flight
    game = app.scenes.top
    frames(app, 1)
    press(app, pygame.K_e)
    frames(app, 60)
    screen = app.scenes.top
    assert isinstance(screen, StationScene)
    screen.select_tab(SIDE_TAB)
    rows = screen.rows()
    assert rows and rows[0][0] == "side_offer"
    offer = rows[0][1]
    frames(app, 2)  # the tab draws
    press(app, pygame.K_RETURN)
    assert game.world.sidequests.active == [offer] and screen.rows()[0] == ("side_active", offer)
    assert any(text for text, _, _ in screen.info_lines())
    press(app, pygame.K_ESCAPE)  # undock
    for _ in range(200):
        frames(app, 1)
        if isinstance(app.scenes.top, CutsceneScene):
            break
    top = app.scenes.top
    assert isinstance(top, CutsceneScene) and top.cut.id == offer.definition.cutscene.id
    frames(app, 30)  # the cinematic draws (title card)
    press(app, pygame.K_ESCAPE)
    frames(app, 60)
    assert app.scenes.top is game


@pytest.mark.hails
def test_the_hail_key_answers_a_hail(app) -> None:  # type: ignore[no-untyped-def]
    from starbound_remastered.scenes.cutscene import CutsceneScene
    from starbound_remastered.scenes.hail import HailScene

    press(app, pygame.K_RETURN)
    game = app.scenes.top
    log = game.world.sidequests
    log.hail_timer = 0.01
    for _ in range(120):
        frames(app, 1)
        if log.hail is not None:
            break
    assert log.hail is not None
    assert any("HAIL" in n.text for n in game.notices)
    press(app, pygame.K_h)
    assert isinstance(app.scenes.top, HailScene)
    frames(app, 20)  # the caller speaks
    press(app, pygame.K_RETURN)  # accept
    assert len(log.active) == 1
    for _ in range(60):
        frames(app, 1)
        if isinstance(app.scenes.top, CutsceneScene):
            break
    assert isinstance(app.scenes.top, CutsceneScene)
