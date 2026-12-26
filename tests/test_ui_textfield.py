"""Text boxes (login fields, chat) and the multiplayer chat box's key handling."""

from __future__ import annotations

import subprocess
import sys

import pygame
import pytest

from starbound_remastered.ui.chat import ChatBox
from starbound_remastered.ui.textfield import TextField, clipboard_text


def key(k: int, mod: int = 0, unicode: str = "") -> pygame.event.Event:
    return pygame.event.Event(pygame.KEYDOWN, key=k, mod=mod, unicode=unicode)


def text(t: str) -> pygame.event.Event:
    return pygame.event.Event(pygame.TEXTINPUT, text=t)


def test_typing_and_editing():
    f = TextField("name", max_length=8)
    for ch in "hello":
        assert f.handle_event(text(ch))
    assert f.text == "hello" and f.caret == 5
    f.handle_event(key(pygame.K_LEFT))
    f.handle_event(key(pygame.K_BACKSPACE))
    assert f.text == "helo" and f.caret == 3
    f.handle_event(text("p world"))  # longer than the room left: cut at max_length
    assert f.text == "help woo" and len(f.text) == 8
    f.handle_event(key(pygame.K_HOME))
    f.handle_event(key(pygame.K_DELETE))
    assert f.text == "elp woo"
    f.handle_event(key(pygame.K_END))
    f.handle_event(key(pygame.K_BACKSPACE, pygame.KMOD_CTRL))  # a word at a time
    assert f.text == "elp "
    # Printable keys are swallowed (their text arrives as TEXTINPUT), so they don't also fly the ship.
    assert f.handle_event(key(pygame.K_w, unicode="w"))
    assert not f.handle_event(key(pygame.K_F11))


def test_passwords_are_masked():
    f = TextField("password", secret=True)
    f.handle_event(text("s3cret!!"))
    assert f.shown == "•" * 8 and f.text == "s3cret!!"


class FakeSession:
    def __init__(self):
        self.said = []
        self.chat = []

    def say(self, t):
        self.said.append(t)


def test_chat_box_sends_and_ignores_the_opening_key():
    s = FakeSession()
    box = ChatBox(s)
    box.start(frame=10)
    assert box.handle_event(text("t"), frame=10)  # the "t" that opened it, in the same frame
    assert box.field.text == ""
    for ch in "hi all":
        box.handle_event(text(ch), frame=11)
    assert box.handle_event(key(pygame.K_w, unicode="w"), frame=11)  # swallowed while typing
    box.handle_event(key(pygame.K_RETURN), frame=12)
    assert s.said == ["hi all"] and not box.open
    box.start(frame=20)
    box.handle_event(key(pygame.K_UP), frame=21)  # history
    assert box.field.text == "hi all"
    box.handle_event(key(pygame.K_ESCAPE), frame=22)
    assert not box.open and s.said == ["hi all"]


def test_pasting(monkeypatch):
    monkeypatch.setattr("starbound_remastered.ui.textfield.clipboard_text", lambda: "http://a/#b\r\n")
    f = TextField("link")
    f.handle_event(key(pygame.K_v, pygame.KMOD_CTRL))
    assert f.text == "http://a/#b"


@pytest.mark.skipif(sys.platform != "win32", reason="the Windows clipboard")
def test_the_windows_clipboard():
    subprocess.run("clip", input="from Windows".encode("utf-16"), check=True)
    assert clipboard_text().strip() == "from Windows"
