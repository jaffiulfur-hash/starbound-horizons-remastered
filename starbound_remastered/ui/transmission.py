"""Voiced transmissions: the dialogue player and the comms panel of the flight HUD.

:class:`Dialogue` plays a script (``content/story.py``) line by line. Each line is spoken by its
character's voice when the voice is ready; the subtitle types out in step with it. Without voices (no
engine, or a line still rendering after a short wait) the line is shown for a reading time with the old
comms "blip" chatter, so the story never stalls on audio.

:class:`TransmissionPanel` is the flight HUD's comms window: a queue of scripts, shown one at a time in a
frosted panel with an animated hologram portrait whose mouth follows the voice. It never pauses the game.

:func:`draw_portrait` draws the procedural portraits: humans, the station AI, alien and chorus.
"""

from __future__ import annotations

import math
import zlib
from collections import deque

import pygame

from starbound_remastered.content.story import Character, Line, character, has_script, lines_of
from starbound_remastered.ui.canvas import Canvas
from starbound_remastered.ui.theme import PALETTE, UI

GAP = 0.45  # seconds between lines
VOICE_WAIT = 2.5  # seconds to wait for a line still rendering before showing it unvoiced
READ_SPEED = 15.0  # characters per second when a line has no voice
BLIP_EVERY = 3  # characters per chatter blip (unvoiced lines)


def voice_name(script: str, index: int) -> str:
    return f"voice:{script}:{index}"


class Dialogue:
    """One script being played."""

    def __init__(self, audio, script: str) -> None:  # type: ignore[no-untyped-def]
        self.audio = audio
        self.script = script
        self.lines: tuple[Line, ...] = lines_of(script)
        self.index = 0
        self.t = 0.0  # seconds into the current line
        self.length: float | None = None  # the current line's length once it has started
        self.voiced = False
        self.waited = 0.0
        self._blips = 0
        for i in range(len(self.lines)):
            audio.request_voice(voice_name(script, i))

    @property
    def done(self) -> bool:
        return self.index >= len(self.lines)

    @property
    def line(self) -> Line | None:
        return None if self.done else self.lines[self.index]

    @property
    def character(self) -> Character | None:
        line = self.line
        return character(line.speaker) if line is not None else None

    @property
    def typed(self) -> float:
        """How much of the current line's text is shown (0-1)."""
        if self.length is None:
            return 0.0
        return min(1.0, self.t / max(0.3, self.length * 0.92))

    @property
    def speaking(self) -> bool:
        return self.length is not None and self.t < self.length

    def update(self, dt: float) -> None:
        if self.done:
            return
        line = self.lines[self.index]
        if self.length is None:
            length = self.audio.play_voice(voice_name(self.script, self.index))
            if length is not None:
                self.length, self.voiced, self.t = length, True, 0.0
                return
            self.waited += dt
            if self.audio.voice_failed or not self.audio.available or self.waited >= VOICE_WAIT:
                self.length, self.voiced, self.t = len(line.text) / READ_SPEED + 0.8, False, 0.0
            return
        self.t += dt
        if not self.voiced:
            shown = int(self.typed * len(line.text))
            if shown // BLIP_EVERY > self._blips and self.t < self.length - 0.8:
                self._blips = shown // BLIP_EVERY
                self.audio.play("blip", 0.45)
        if self.t >= self.length + GAP:
            self.next()

    def next(self) -> None:
        """Skip to the next line."""
        if self.voiced and self.speaking:
            self.audio.stop_voice()
        self.index += 1
        self.t, self.length, self.voiced, self.waited, self._blips = 0.0, None, False, 0.0, 0

    def stop(self) -> None:
        if self.voiced and self.speaking:
            self.audio.stop_voice()
        self.index = len(self.lines)

    def mouth(self) -> float:
        if not self.speaking:
            return 0.0
        if self.voiced:
            return self.audio.mouth()
        return 0.5 + 0.5 * math.sin(self.t * 22.0) if self.typed < 1.0 else 0.0


class TransmissionPanel:
    """The flight HUD's comms window."""

    def __init__(self, audio) -> None:  # type: ignore[no-untyped-def]
        self.audio = audio
        self.queue: deque[str] = deque()
        self.current: Dialogue | None = None
        self.shown = 0.0  # slide-in / out, 0-1
        self.time = 0.0

    @property
    def active(self) -> bool:
        return self.current is not None or bool(self.queue)

    def push(self, script: str) -> None:
        if has_script(script) and (self.current is None or self.current.script != script) and script not in self.queue:
            self.queue.append(script)
            for i in range(len(lines_of(script))):
                self.audio.request_voice(voice_name(script, i))

    def skip(self) -> None:
        if self.current is not None:
            self.current.next()

    def clear(self) -> None:
        if self.current is not None:
            self.current.stop()
        self.current = None
        self.queue.clear()

    def update(self, dt: float) -> None:
        self.time += dt
        if self.current is None and self.queue:
            self.current = Dialogue(self.audio, self.queue.popleft())
            self.audio.play("hail", 0.7)
        if self.current is not None:
            if self.shown >= 0.6:
                self.current.update(dt)
            if self.current.done:
                self.current = None
        target = 1.0 if self.current is not None else 0.0
        self.shown += max(-dt * 3.0, min(dt * 4.0, target - self.shown))

    def draw(self, c: Canvas) -> pygame.Rect | None:
        if self.shown <= 0.01:
            return None
        dialogue = self.current
        e = 1 - (1 - self.shown) ** 3
        w, h = c.px(540), c.px(156)
        x = round(c.px(28) - (1 - e) * (w + c.px(40)))
        rect = pygame.Rect(x, c.px(196), w, h)
        character = dialogue.character if dialogue is not None else None
        color = PALETTE.get(character.color, UI["accent"]) if character is not None else UI["accent"]
        c.panel(rect, alpha=190, accent=color)
        pad = c.px(14)
        blink = int(self.time * 2.5) % 2 == 0
        c.circle((rect.x + pad + c.px(5), rect.y + pad + c.px(8)), c.px(4), UI["danger"] if blink else UI["text_dim"])
        c.text("INCOMING TRANSMISSION", (rect.x + pad + c.px(16), rect.y + pad), 13, UI["text_dim"], "condensed")
        if dialogue is None or character is None:
            return rect
        portrait = pygame.Rect(rect.x + pad, rect.y + pad + c.px(24), c.px(104), c.px(104))
        draw_portrait(c, portrait, character, dialogue.mouth(), self.time)
        tx = portrait.right + c.px(16)
        c.text(character.name, (tx, rect.y + pad + c.px(20)), 20, color, "display", shadow=True)
        c.text(character.role.upper(), (tx, rect.y + pad + c.px(46)), 13, UI["text_dim"], "condensed")
        line = dialogue.line
        if line is not None and dialogue.length is not None:
            text = line.text[:max(0, int(dialogue.typed * len(line.text) + 0.999))]
            c.paragraph(text, pygame.Rect(tx, rect.y + pad + c.px(68), rect.right - tx - pad, h), 16, UI["text_bright"])
        elif line is not None:
            dots = "." * (1 + int(self.time * 3) % 3)
            c.text(f"decoding{dots}", (tx, rect.y + pad + c.px(68)), 15, UI["text_dim"], "medium")
        # Line pips.
        n = len(dialogue.lines)
        for i in range(n):
            px = rect.right - pad - (n - i) * c.px(12)
            c.circle((px, rect.bottom - pad), c.px(3), color if i <= dialogue.index else UI["text_dim"])
        return rect


# Portraits -------------------------------------------------------------------------------------------------
def _ellipse(cx: float, cy: float, rx: float, ry: float, n: int = 28) -> list[tuple[float, float]]:
    return [(cx + rx * math.cos(2 * math.pi * i / n), cy + ry * math.sin(2 * math.pi * i / n)) for i in range(n)]


def _scale(color, k: float):  # type: ignore[no-untyped-def]
    return tuple(max(0, min(255, int(v * k))) for v in color[:3])


def draw_portrait(c: Canvas, rect: pygame.Rect, character: Character, mouth: float, t: float) -> None:
    """A hologram of the speaker: a tinted, scan-lined, slightly flickering procedural face."""
    color = PALETTE.get(character.color, UI["accent"])
    seed = zlib.crc32(character.id.encode())
    c.fill_rect(rect, _scale(color, 0.12), 235, radius=6)
    cx, cy = rect.centerx, rect.centery
    s = rect.width / 100.0
    flick = 0.85 + 0.15 * math.sin(t * 13.0 + seed) * math.sin(t * 3.1)
    glow = _scale(color, 0.9 * flick)
    dark = _scale(color, 0.25)
    kind = character.portrait
    if kind == "human":
        head_w = (19 + seed % 5) * s
        head_h = (25 + (seed >> 3) % 4) * s
        hy = cy - 6 * s
        c.polygon([(cx - 40 * s, rect.bottom), (cx - 30 * s, cy + 26 * s), (cx - 9 * s, cy + 18 * s),
                   (cx + 9 * s, cy + 18 * s), (cx + 30 * s, cy + 26 * s), (cx + 40 * s, rect.bottom)], dark, 255)
        c.polygon(_ellipse(cx, hy, head_w, head_h), glow, 235)
        hair = (seed >> 6) % 3
        if hair == 0:  # short
            c.polygon(_ellipse(cx, hy - head_h * 0.55, head_w * 1.05, head_h * 0.55, 20)[10:] +
                      [(cx + head_w, hy - head_h * 0.3)], dark, 255)
        elif hair == 1:  # swept
            c.polygon([(cx - head_w * 1.1, hy), (cx - head_w * 0.9, hy - head_h * 1.05), (cx + head_w * 0.6,
                       hy - head_h * 1.15), (cx + head_w * 1.1, hy - head_h * 0.4), (cx, hy - head_h * 0.6)], dark, 255)
        else:  # tied back
            c.polygon(_ellipse(cx, hy - head_h * 0.62, head_w * 0.95, head_h * 0.5, 20)[10:], dark, 255)
            c.circle((cx + head_w * 0.9, hy - head_h * 0.7), 7 * s, dark)
        eye_y = hy - 2 * s
        blink = (t * 0.37 + (seed % 7) / 7.0) % 1.0 < 0.03
        for side in (-1, 1):
            ex = cx + side * head_w * 0.42
            if blink:
                c.line((ex - 4 * s, eye_y), (ex + 4 * s, eye_y), dark, 2)
            else:
                c.circle((ex, eye_y), 2.6 * s, dark)
        my = hy + head_h * 0.52
        open_h = 1.5 * s + mouth * 7 * s
        c.polygon(_ellipse(cx, my, 6.5 * s, open_h, 16), dark, 255)
    elif kind == "ai":
        for i in range(4):
            r = (14 + i * 9) * s
            spin = t * (0.6 + i * 0.35) * (-1 if i % 2 else 1)
            c.arc((cx, cy), r, spin, spin + 4.0 - i * 0.5, glow, 2)
        core = (7 + mouth * 12) * s
        c.circle((cx, cy), core, glow)
        c.circle((cx, cy), core * 0.45, (255, 255, 255))
    elif kind == "alien":
        c.polygon([(cx - 36 * s, rect.bottom), (cx - 14 * s, cy + 20 * s), (cx + 14 * s, cy + 20 * s),
                   (cx + 36 * s, rect.bottom)], dark, 255)
        c.polygon(_ellipse(cx, cy - 4 * s, 15 * s, 34 * s), glow, 230)
        for i, (ox, oy) in enumerate(((-6, -8), (6, -8), (0, -20))):
            pulse = 0.6 + 0.4 * math.sin(t * 2.0 + i)
            c.circle((cx + ox * s, cy + oy * s), (2.8 + mouth * 2.2) * s, _scale((255, 255, 255), pulse))
        c.line((cx - 5 * s, cy + 14 * s), (cx + 5 * s, cy + 14 * s + mouth * 4 * s), dark, 2)
    else:  # the chorus: interfering rings of light
        for i in range(6):
            a = t * 0.5 + i * math.tau / 6
            r = (10 + 8 * math.sin(t * 0.8 + i)) * s
            px, py = cx + math.cos(a) * 16 * s, cy + math.sin(a * 1.3) * 16 * s
            c.circle((px, py), r * (1 + mouth * 0.6), glow, 2)
        c.circle((cx, cy), (6 + mouth * 14) * s, _scale((255, 255, 255), 0.6 + 0.4 * mouth))
    # Hologram scan lines and the odd glitch line.
    step = max(3, c.px(4))
    for y in range(rect.y + (int(t * 20) % step), rect.bottom, step):
        c.line((rect.x, y), (rect.right - 1, y), (0, 0, 0), 1, alpha=60)
    glitch = (t * 1.7 + seed % 10) % 4.0
    if glitch < 0.12:
        gy = rect.y + int(rect.height * ((seed * 7 + int(t * 50)) % 97) / 97)
        c.fill_rect(pygame.Rect(rect.x, gy, rect.width, max(2, c.px(3))), glow, 120)
    c.brackets(rect, color, c.px(10), 2)
