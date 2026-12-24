"""Headless test setup (the GL smoke test starts its own process with a real display)."""

import os

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

import pygame  # noqa: E402
import pytest  # noqa: E402


@pytest.fixture(autouse=True, scope="session")
def _pygame_session():
    pygame.display.init()
    yield
    pygame.quit()


def key_event(key: int, down: bool = True) -> pygame.event.Event:
    return pygame.event.Event(pygame.KEYDOWN if down else pygame.KEYUP, key=key, mod=0, unicode="", scancode=0)


@pytest.fixture(autouse=True)
def _no_campaign(request, monkeypatch):
    """Worlds made in tests don't start the story campaign (its cutscenes would cover the scenes under test);
    the story tests opt back in with the ``campaign`` marker."""
    if request.node.get_closest_marker("campaign") is None:
        from starbound_remastered.sim import story

        monkeypatch.setattr(story, "AUTO_START", False)
    if request.node.get_closest_marker("hails") is None:
        from starbound_remastered.sim import sidequests

        monkeypatch.setattr(sidequests, "HAILS", False)
