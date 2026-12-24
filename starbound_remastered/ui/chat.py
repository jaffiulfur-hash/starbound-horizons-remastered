"""The multiplayer chat box in flight: recent lines fade out at the left edge. Enter opens the input,
Enter sends, Esc closes. See :mod:`starbound_remastered.net.session` for the slash commands."""

from __future__ import annotations

from typing import Any

import pygame

from starbound_remastered.ui.canvas import Canvas
from starbound_remastered.ui.textfield import TextField
from starbound_remastered.ui.theme import UI

LINES_SHOWN = 7
LINES_OPEN = 14
FADE_AFTER = 12.0  # seconds a line stays when the box is closed

CHANNEL_COLORS = {
    "all": UI["text"], "local": (170, 220, 255), "fleet": UI["good"], "whisper": (230, 160, 255),
    "system": UI["warning"],
}
CHANNEL_TAGS = {"all": "", "local": "[local] ", "fleet": "[fleet] ", "whisper": ""}


class ChatBox:
    def __init__(self, session: Any) -> None:
        self.session = session
        self.field = TextField("chat", max_length=240, placeholder="Say something - /help for commands")
        self.open = False
        self._opened_frame = -1
        self.history: list[str] = []
        self._history_at = 0

    def start(self, frame: int, prefix: str = "") -> None:
        self.open = True
        self._opened_frame = frame
        self.field.set(prefix)
        self._history_at = len(self.history)
        try:
            pygame.key.start_text_input()
        except pygame.error:
            pass

    def close(self) -> None:
        self.open = False
        self.field.clear()

    def handle_event(self, event: pygame.event.Event, frame: int) -> bool:
        """Typing while the box is open (all keys are swallowed so they don't fly the ship)."""
        if not self.open:
            return False
        if event.type == pygame.TEXTINPUT:
            if frame == self._opened_frame:
                return True  # the key that opened the box also arrives as text: drop it
            return self.field.handle_event(event)
        if event.type != pygame.KEYDOWN:
            return False
        if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            text = self.field.text.strip()
            if text:
                self.session.say(text)
                if not self.history or self.history[-1] != text:
                    self.history.append(text)
                    del self.history[:-30]
            self.close()
        elif event.key == pygame.K_ESCAPE:
            self.close()
        elif event.key in (pygame.K_UP, pygame.K_DOWN) and self.history:
            step = -1 if event.key == pygame.K_UP else 1
            self._history_at = max(0, min(len(self.history), self._history_at + step))
            self.field.set(self.history[self._history_at] if self._history_at < len(self.history) else "")
        else:
            self.field.handle_event(event)
        return True

    def draw(self, c: Canvas, now: float, time: float) -> None:
        session = self.session
        x, w = c.px(28), c.px(560)
        bottom = c.height - c.px(372)  # clear of the speed and systems panel below
        lines = session.chat[-(LINES_OPEN if self.open else LINES_SHOWN):]
        rows: list[tuple[str, tuple, int]] = []
        for line in lines:
            age = now - line.at
            if not self.open and age > FADE_AFTER:
                continue
            alpha = 255 if self.open else int(255 * max(0.0, min(1.0, (FADE_AFTER - age) / 2.0)))
            if line.system:
                text, color = line.text, CHANNEL_COLORS["system"]
            elif line.channel == "whisper":
                arrow = f"to {line.to}" if line.sender == session.me_name else f"from {line.sender}"
                text, color = f"[{arrow}] {line.text}", CHANNEL_COLORS["whisper"]
            else:
                text = f"{CHANNEL_TAGS.get(line.channel, '')}{line.sender}: {line.text}"
                color = CHANNEL_COLORS.get(line.channel, UI["text"])
            for part in c.wrap(text, w - c.px(20), 15):
                rows.append((part, color, alpha))
        rows = rows[-(LINES_OPEN if self.open else LINES_SHOWN):]
        row_h = c.px(21)
        top = bottom - len(rows) * row_h
        if self.open:
            back = pygame.Rect(x - c.px(10), top - c.px(34), w + c.px(20), bottom - top + c.px(84))
            c.fill_rect(back, UI["panel"], 175, radius=8)
            online = len(session.roster)
            fleet = f" · fleet of {len(session.fleet_members)}" if session.in_fleet else ""
            ping = f" · {session.latency_ms:.0f} ms" if session.latency_ms is not None else ""
            c.text(f"CHAT · {online} online{fleet}{ping}", (x, top - c.px(28)), 13, UI["text_dim"], "condensed")
        for i, (part, color, alpha) in enumerate(rows):
            y = top + i * row_h
            if not self.open:
                tw = c.text_size(part, 15)[0]
                c.fill_rect(pygame.Rect(x - c.px(6), y - c.px(1), tw + c.px(12), row_h), (4, 6, 14),
                            int(alpha * 0.45), radius=4)
            c.text(part, (x, y), 15, color, alpha=alpha)
        if self.open:
            box = pygame.Rect(x - c.px(4), bottom + c.px(8), w + c.px(8), c.px(38))
            self.field.draw(c, box, True, time, size=16)
