"""A one-line text box: typing (with IME text through ``TEXTINPUT``), editing keys, a caret, and masked
passwords. Scenes forward raw events to :meth:`TextField.handle_event` while it has focus."""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass

import pygame

from starbound_remastered.ui.canvas import Canvas
from starbound_remastered.ui.theme import UI


def clipboard_text() -> str:
    """The text on the clipboard, or ""."""
    try:
        if sys.platform == "win32":
            return _windows_clipboard()
        if not pygame.scrap.get_init():
            pygame.scrap.init()
        for kind in ("text/plain;charset=utf-8", "UTF8_STRING", pygame.SCRAP_TEXT):
            if data := pygame.scrap.get(kind):
                return data.decode("utf-8", "replace").rstrip("\0")
    except (pygame.error, AttributeError, NotImplementedError, OSError):
        pass
    return ""


def _windows_clipboard() -> str:
    user32, kernel32 = ctypes.WinDLL("user32"), ctypes.WinDLL("kernel32")  # type: ignore[attr-defined]
    user32.OpenClipboard.argtypes = (ctypes.c_void_p,)
    user32.GetClipboardData.argtypes, user32.GetClipboardData.restype = (ctypes.c_uint,), ctypes.c_void_p
    kernel32.GlobalLock.argtypes, kernel32.GlobalLock.restype = (ctypes.c_void_p,), ctypes.c_void_p
    kernel32.GlobalUnlock.argtypes = (ctypes.c_void_p,)
    if not user32.OpenClipboard(None):
        return ""
    try:
        handle = user32.GetClipboardData(13)  # CF_UNICODETEXT
        text = kernel32.GlobalLock(handle) if handle else None
        if not text:
            return ""
        try:
            return ctypes.wstring_at(text)
        finally:
            kernel32.GlobalUnlock(handle)
    finally:
        user32.CloseClipboard()


@dataclass
class TextField:
    label: str
    text: str = ""
    max_length: int = 64
    secret: bool = False
    placeholder: str = ""
    caret: int = -1  # -1: at the end

    def __post_init__(self) -> None:
        self.caret = len(self.text) if self.caret < 0 else self.caret

    def set(self, text: str) -> None:
        self.text = text[: self.max_length]
        self.caret = len(self.text)

    def clear(self) -> None:
        self.set("")

    def handle_event(self, event: pygame.event.Event) -> bool:
        """Edit the text; ``True`` if the event was a typing or editing key (the scene should swallow it)."""
        if event.type == pygame.TEXTINPUT:
            room = self.max_length - len(self.text)
            typed = "".join(ch for ch in event.text if ch.isprintable())[:max(0, room)]
            if typed:
                self.text = self.text[: self.caret] + typed + self.text[self.caret:]
                self.caret += len(typed)
            return True
        if event.type != pygame.KEYDOWN:
            return False
        key, mods = event.key, event.mod
        word = bool(mods & (pygame.KMOD_CTRL | pygame.KMOD_ALT))
        if key == pygame.K_BACKSPACE:
            if self.caret > 0:
                start = self._word_left() if word else self.caret - 1
                self.text = self.text[:start] + self.text[self.caret:]
                self.caret = start
        elif key == pygame.K_DELETE:
            end = self._word_right() if word else self.caret + 1
            self.text = self.text[: self.caret] + self.text[end:]
        elif key == pygame.K_LEFT:
            self.caret = self._word_left() if word else max(0, self.caret - 1)
        elif key == pygame.K_RIGHT:
            self.caret = self._word_right() if word else min(len(self.text), self.caret + 1)
        elif key == pygame.K_HOME:
            self.caret = 0
        elif key == pygame.K_END:
            self.caret = len(self.text)
        elif key == pygame.K_u and mods & pygame.KMOD_CTRL:
            self.text, self.caret = self.text[self.caret:], 0
        elif key == pygame.K_v and mods & pygame.KMOD_CTRL:
            self._paste()
        else:
            # Printable keys arrive again as TEXTINPUT; swallow their KEYDOWN so they don't also act as game keys.
            return bool(event.unicode and event.unicode.isprintable() and not mods & pygame.KMOD_CTRL)
        return True

    def _paste(self) -> None:
        pasted = clipboard_text()
        if pasted:
            self.handle_event(pygame.event.Event(pygame.TEXTINPUT, text=pasted.strip().replace("\r", "").replace("\n", " ")))

    def _word_left(self) -> int:
        i = self.caret
        while i > 0 and self.text[i - 1] == " ":
            i -= 1
        while i > 0 and self.text[i - 1] != " ":
            i -= 1
        return i

    def _word_right(self) -> int:
        i, n = self.caret, len(self.text)
        while i < n and self.text[i] == " ":
            i += 1
        while i < n and self.text[i] != " ":
            i += 1
        return i

    @property
    def shown(self) -> str:
        return "•" * len(self.text) if self.secret else self.text

    def draw(self, c: Canvas, rect: pygame.Rect, focused: bool, time: float, size: float = 19) -> None:
        c.fill_rect(rect, UI["panel_light"] if focused else UI["panel"], 235, radius=6)
        c.line((rect.x + c.px(6), rect.bottom - 1), (rect.right - c.px(6), rect.bottom - 1),
               UI["highlight"] if focused else UI["border_dark"], 2 if focused else 1)
        pad = c.px(12)
        inner = rect.width - 2 * pad
        shown = self.shown
        if not shown and not focused and self.placeholder:
            c.text(self.placeholder, (rect.x + pad, rect.centery), size, UI["text_dim"], valign="middle")
            return
        # Keep the caret in view: drop characters from the left until the text before it fits.
        start = 0
        while start < self.caret and c.text_size(shown[start: self.caret], size)[0] > inner:
            start += 1
        visible = shown[start:]
        while visible and c.text_size(visible, size)[0] > inner:
            visible = visible[:-1]
        c.text(visible, (rect.x + pad, rect.centery), size, UI["text_bright"], valign="middle")
        if focused and (time % 1.0) < 0.6:
            x = rect.x + pad + c.text_size(shown[start: self.caret], size)[0]
            h = c.px(size * 0.62)
            c.line((x + 1, rect.centery - h), (x + 1, rect.centery + h), UI["highlight"], 2)
