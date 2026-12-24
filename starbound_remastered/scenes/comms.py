"""The comms screen (SH-014): first contact, talking to a civilisation, and the contacts list.

Three modes:

* **first contact:** a civilisation hails you as you enter its space. Pick
  an answer; Esc counts as staying silent. Their reply and your standing
  follow.
* **talk:** press H in a contacted civilisation's space to exchange
  greetings, ask about them or their neighbours, or offer a gift.
* **contacts:** press H anywhere else to list the civilisations you have
  met, with standing, comprehension and how they regard each other.

Their words are drawn in their own script until you understand them. As
comprehension grows with every exchange, more of each line (earlier ones
too) comes through in plain text.

Behind the panels, the channel's video feed: one of their ships, turning slowly in their colours.
"""

from __future__ import annotations

import math
from typing import Any

import pygame

from starbound_remastered.content.civilisations import (
    FIRST_CONTACT_GIFT,
    FIRST_CONTACT_OPTIONS,
    TALK_GIFT,
    TALK_TOPICS,
    temperament,
)
from starbound_remastered.core.input import display_key_name
from starbound_remastered.core.scene import Scene
from starbound_remastered.sim.civilisations import ALIEN_GLYPH_BASE, ALIEN_GLYPH_COUNT, garble, relation_label
from starbound_remastered.ui.canvas import Canvas, ease_out
from starbound_remastered.ui.theme import PALETTE, UI, Color, lerp_color, linear

TRANSCRIPT_LINES = 11
TYPE_SPEED = 90.0  # characters per second for incoming lines
WRAP = 46
#: Their script: the rules write it in private-use code points; the remastered fonts draw Tifinagh there.
ALIEN_SCRIPT = "ⴰⴲⴴⴵⴷⴹⴻⴼⵀⵃⵇⵉⵋⵎⵙⵜ"
_ALIEN_TABLE = {ALIEN_GLYPH_BASE + i: ALIEN_SCRIPT[i % len(ALIEN_SCRIPT)] for i in range(ALIEN_GLYPH_COUNT)}


def _wrap(text: str, width: int = WRAP) -> list[str]:
    lines: list[str] = []
    line = ""
    for word in text.split(" "):
        if line and len(line) + 1 + len(word) > width:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}" if line else word
    return lines + ([line] if line else [])


def alien_text(text: str) -> str:
    """Garbled text with the rules' private-use glyphs swapped for ones the fonts can draw."""
    return text.translate(_ALIEN_TABLE)


KEEP_UPPER = {"CR"}


def sentence_case(text: str, proper: set[str] = frozenset()) -> str:  # type: ignore[assignment]
    """The rules' capitals as a sentence: "WE ARE THE VELARI." -> "We are the Velari." (names in ``proper``)."""
    if not text.isupper():
        return text
    out = []
    for i, word in enumerate(text.lower().split(" ")):
        core = word.strip(".,!?:;'\"()")
        if core.upper() in KEEP_UPPER:
            word = word.replace(core, core.upper(), 1)
        elif core.upper() in proper or i == 0 or (out and out[-1].endswith((".", "!", "?"))):
            word = word.replace(core, core.capitalize(), 1) if core else word
        out.append(word)
    return " ".join(out)


def standing_color(label: str) -> Color:
    return {"HOSTILE": UI["danger"], "UNFRIENDLY": UI["warning"], "NEUTRAL": UI["text"], "FRIENDLY": UI["good"],
            "ALLIED": UI["highlight"]}.get(label, UI["text_dim"])


class CommsScene(Scene):
    overlay = False  # it shows the channel's feed: their ship in 3D
    ui_sounds = True

    def __init__(self, app, gameplay, mode: str, civ=None) -> None:  # type: ignore[no-untyped-def]
        super().__init__(app)
        if mode not in ("first_contact", "talk", "contacts"):
            raise ValueError(f"unknown comms mode {mode!r}")
        self.gameplay = gameplay
        self.world = gameplay.world
        self.mode = mode
        self.index = 0
        self.time = 0.0
        # (speaker, text, salt): speaker "them" lines are garbled by comprehension; salt varies which words.
        self.transcript: list[tuple[str, str, int]] = []
        self.typed = 0.0  # characters of the newest line revealed
        self.answered = False
        self.contacts = [c for c in self.world.civs.civs if c.id in self.world.diplomacy.contacted]
        self.civ = civ if civ is not None else (self.contacts[0] if self.contacts else None)
        self.status = ""
        self.status_color: Color = UI["text"]
        self._proper = {w for c in self.world.civs.civs for w in (c.species, *c.name.split(" "))}
        self._option_rects: list[tuple[int, pygame.Rect]] = []
        self._contact_rects: list[tuple[int, pygame.Rect]] = []
        if mode == "first_contact" and civ is not None:
            self.add("sys", f"INCOMING HAIL: {civ.name}")
            for line in temperament(civ.temperament).greeting:
                self.add("them", line.format(name=civ.name))
        elif mode == "talk" and civ is not None:
            self.add("sys", f"CHANNEL OPEN: {civ.name}")

    # Transcript -----------------------------------------------------------------------------------
    def add(self, speaker: str, text: str) -> None:
        self.transcript.append((speaker, text, len(self.transcript)))
        self.typed = 0.0

    def options(self) -> list[tuple[str, str]]:
        if self.mode == "first_contact":
            if self.answered:
                return [("close", "CLOSE CHANNEL")]
            return [(i, label.format(gift=FIRST_CONTACT_GIFT)) for i, label in FIRST_CONTACT_OPTIONS]
        if self.mode == "talk":
            return [(i, label.format(gift=TALK_GIFT)) for i, label in TALK_TOPICS]
        return [(c.id, c.name) for c in self.contacts]

    def describe_changes(self, changes: dict[str, float]) -> str:
        by_id = self.world.civs.by_id
        parts = [f"{by_id[c].species} {d:+.0f}" for c, d in sorted(changes.items(), key=lambda kv: -abs(kv[1]))
                 if round(d) != 0]
        return "STANDING: " + ", ".join(parts) if parts else ""

    # Input ------------------------------------------------------------------------------------------
    def handle_action(self, action: str) -> None:
        options = self.options()
        if action == "ui_back" or (action == "hail" and self.mode != "first_contact"):
            if self.mode == "first_contact" and not self.answered:
                self.choose("silence")
            self.app.scenes.pop()
            return
        if action == "ui_up":
            self.index = (self.index - 1) % max(1, len(options))
        elif action == "ui_down":
            self.index = (self.index + 1) % max(1, len(options))
        elif action == "ui_confirm" and options:
            last = self.transcript[-1] if self.transcript else None
            if last is not None and last[0] == "them" and self.typed < len(last[1]):
                self.typed = 1e9  # the first press finishes their line being typed
                return
            self.choose(options[min(self.index, len(options) - 1)][0])
        if self.mode == "contacts" and self.contacts:
            self.civ = self.contacts[min(self.index, len(self.contacts) - 1)]

    def handle_mouse(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.MOUSEMOTION:
            for i, rect in self._option_rects:
                if rect.collidepoint(event.pos):
                    self.index = i
                    return True
            return False
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 3:
            self.handle_action("ui_back")
            return True
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for i, rect in self._option_rects:
                if rect.collidepoint(event.pos):
                    self.tap_option(i)
                    return True
            for i, rect in self._contact_rects:
                if rect.collidepoint(event.pos):
                    self.tap_contact(i)
                    return True
        return False

    def tap_option(self, index: int) -> None:
        """Click an answer: say it (the first click finishes a line still being typed, as Enter does)."""
        self.index = index
        self.app.audio.play("ui_select")
        self.handle_action("ui_confirm")

    def tap_contact(self, index: int) -> None:
        if index != self.index:
            self.app.audio.play("ui_move")
        self.index = index
        self.civ = self.contacts[index]

    def choose(self, option: str) -> None:
        world = self.world
        civ = self.civ
        if option in ("close", "leave"):
            self.app.scenes.pop()
            return
        if self.mode == "contacts" or civ is None:
            return
        label = dict(self.options()).get(option, option.upper())
        try:
            if self.mode == "first_contact":
                outcome = world.answer_first_contact(civ.id, option)
                self.answered = True
                self.index = 0
            else:
                outcome = world.talk(civ.id, option)
        except ValueError as error:
            self.status, self.status_color = str(error), UI["danger"]
            return
        self.add("you", label)
        for line in outcome.lines:
            self.add("them", line)
        self.status = self.describe_changes(outcome.changes)
        self.status_color = UI["good"] if outcome.changes.get(civ.id, 0) >= 0 else UI["danger"]

    def update(self, dt: float) -> None:
        self.time += dt
        before = int(self.typed)
        self.typed += TYPE_SPEED * dt
        last = self.transcript[-1] if self.transcript else None
        if last is not None and last[0] == "them" and before < len(last[1]) and int(self.typed) > before:
            self.app.audio.play("blip", 0.6)  # their words arrive with a chatter of blips

    # Rendering ------------------------------------------------------------------------------------
    def render(self, frame: Any, alpha: float) -> None:
        c = frame.ui
        if frame.r is not None:
            self._draw_feed(frame.r, frame.size, frame.time)
        c.gradient_h(pygame.Rect(c.width // 2, 0, c.width - c.width // 2, c.height), (0, 0, 0), 0, 150)
        self._option_rects, self._contact_rects = [], []
        civ = self.civ
        title = {"first_contact": "First Contact", "talk": "Comms", "contacts": "Contacts"}[self.mode]
        x0 = c.px(56)
        c.text(title, (x0, c.px(40)), 40, UI["text_bright"], "display")
        if self.mode != "contacts" and civ is not None:
            live = 0.5 + 0.5 * math.sin(self.time * 4)
            c.circle((x0 + c.text_size(title, 40, "display")[0] + c.px(26), c.px(66)), c.px(7),
                     UI["danger"], alpha=int(120 + 135 * live))
        if civ is None:
            c.text("No civilisations contacted yet", (c.width // 2, c.height // 2), 26, UI["text_dim"], "medium",
                   align="center", valign="middle")
            self._draw_hint(c)
            return
        t = ease_out(self.time / 0.3)
        slide = round((1 - t) * c.px(40))
        left = pygame.Rect(x0 - slide, c.height - c.px(400), c.px(420), c.px(300))
        self._draw_identity(c, civ, left)
        rx = max(left.right + c.px(40), c.width - c.px(980))
        right = pygame.Rect(rx + slide, c.px(120), c.width - rx - c.px(56), c.height - c.px(120) - c.px(100))
        if self.mode == "contacts":
            self._draw_contacts(c, right)
        else:
            self._draw_transcript(c, civ, right)
        self._draw_hint(c)

    def _draw_feed(self, r: Any, size: tuple[int, int], t: float) -> None:
        """Their ship, turning slowly in a key light of their colour, on the left of the screen."""
        from starbound_remastered.gfx import mathx, meshes
        from starbound_remastered.gfx.camera import look_view

        civ = self.civ
        view = look_view((4.0, 11.0, 62.0), (17.0, 1.0, 0.0), 38.0, size, near=0.5, far=20000.0)
        tint = PALETTE[civ.color] if civ is not None else PALETTE["slate"]
        r.begin(view, t, (mathx.normalize((-0.3, 0.6, 0.75)), (1.5, 1.5, 1.6)),
                sky=linear(tint, 0.35), ground=(0.01, 0.01, 0.02))
        r.sky(view, (civ.seed if civ is not None else 5) & 0xFFFF, ("midnight", civ.color if civ else "violet"), 1.1)
        if civ is not None:
            r.star((-6000.0, 1800.0, -9000.0), 260.0, civ.color, civ.color, civ.seed & 0xFF)
            color = tuple(PALETTE[civ.color])
            mesh = r.model_mesh(("comms_ship", civ.color), lambda: meshes.hostile_ship("patrol", color))
            bob = math.sin(self.time * 1.2) * 0.5
            yaw = 2.5 + 0.35 * math.sin(self.time * 0.15)  # nose towards the camera, swaying slowly
            r.model(mesh, mathx.model(0.0, bob, 0.0, yaw=yaw, size=1.15, roll=0.1 * math.sin(self.time * 0.7)),
                    emissive=linear(lerp_color(color, PALETTE["white"], 0.3)), emissive_gain=2.0, wear=0.3)
            back = (-math.cos(yaw) * 8.8, bob, math.sin(yaw) * 8.8)
            r.glow(back, 1.6 + 0.2 * math.sin(self.time * 20), linear(color), 1.4)
            for side in (-1, 1):  # wingtip lights
                q = (math.sin(yaw) * 7.6 * side - math.cos(yaw) * 6.3, bob + 0.2, math.cos(yaw) * 7.6 * side
                     + math.sin(yaw) * 6.3)
                if int(self.time * 1.5 + (side > 0) * 0.5) % 2 == 0:
                    r.glow(q, 0.9, linear(color), 3.0)
        r.finish()

    def _draw_identity(self, c: Canvas, civ, rect: pygame.Rect) -> None:  # type: ignore[no-untyped-def]
        diplomacy = self.world.diplomacy
        color = PALETTE[civ.color]
        c.panel(rect, alpha=200, accent=color, glow=True)
        x, y, w = rect.x + c.px(28), rect.y + c.px(24), rect.width - c.px(56)
        c.text(civ.species.title(), (x, y), 32, color, "display", max_width=w)
        y += c.px(46)
        c.text(civ.name.title() if len(civ.name) > 18 else civ.government.capitalize(), (x, y), 17, UI["text_dim"],
               max_width=w)
        y += c.px(26)
        c.text(civ.tech_label.capitalize(), (x, y), 17, UI["text_dim"], max_width=w)
        y += c.px(40)
        label = diplomacy.label(civ.id)
        c.text("STANDING", (x, y), 13, UI["text_dim"], "bold")
        c.text(label.capitalize(), (x + w, y - c.px(2)), 17, standing_color(label), "bold", align="right")
        y += c.px(24)
        if civ.id in diplomacy.contacted:
            c.bar(pygame.Rect(x, y, w, c.px(10)), (diplomacy.standing(civ.id) + 100) / 200, standing_color(label))
            y += c.px(26)
            comp = diplomacy.comprehension.get(civ.id, 0.0)
            c.text("LANGUAGE", (x, y), 13, UI["text_dim"], "bold")
            c.text(f"{comp * 100:.0f}%", (x + w, y - c.px(2)), 17, UI["accent"], "bold", align="right")
            y += c.px(24)
            c.bar(pygame.Rect(x, y, w, c.px(10)), comp, UI["accent"])

    def _transcript_lines(self, c: Canvas, civ, width: int, size: float) -> list[tuple[str, Color, str]]:  # type: ignore[no-untyped-def]
        comp = self.world.diplomacy.comprehension.get(civ.id, 0.0)
        lines: list[tuple[str, Color, str]] = []
        for i, (speaker, text, salt) in enumerate(self.transcript):
            if i == len(self.transcript) - 1:
                text = text[:int(self.typed)]
            if speaker == "them":
                shown, color, weight = alien_text(garble(text, civ.seed, comp, salt)), PALETTE[civ.color], "body"
                shown = sentence_case(shown, self._proper)
            elif speaker == "you":
                shown, color, weight = f"› {sentence_case(text, self._proper)}", UI["text_bright"], "bold"
            else:
                shown, color, weight = text, UI["text_dim"], "bold"
            if speaker == "sys":
                lines.append(("", color, "gap"))
            lines += [(line, color, weight) for line in c.wrap(shown, width, size, weight) if line or not shown]
        return lines

    def _draw_transcript(self, c: Canvas, civ, rect: pygame.Rect) -> None:  # type: ignore[no-untyped-def]
        options = self.options()
        opt_h = c.px(50)
        options_h = len(options) * opt_h + c.px(30)
        box = pygame.Rect(rect.x, rect.y, rect.width, rect.height - options_h - c.px(60))
        c.panel(box, alpha=190, accent=PALETTE[civ.color])
        size = 19
        step = c.px(30)
        inner = box.inflate(-c.px(56), -c.px(48))
        lines = self._transcript_lines(c, civ, inner.width, size)
        visible = max(1, inner.height // step)
        y = inner.y
        for text, color, weight in lines[-visible:]:
            if weight != "gap":
                c.text(text, (inner.x, y), size if weight != "bold" or color != UI["text_dim"] else 14, color, weight)
            y += step if weight != "gap" else step // 3
        if self.status:
            c.text(sentence_case(self.status, self._proper), (rect.x + c.px(8), box.bottom + c.px(16)), 16, self.status_color, "bold",
                   max_width=rect.width)
        y = box.bottom + c.px(56)
        for i, (_, label) in enumerate(options):
            r = pygame.Rect(rect.x, y, rect.width, opt_h - c.px(8))
            selected = i == self.index
            if selected:
                c.gradient_h(r, UI["highlight"], 70, 8)
                pygame.draw.rect(c.surface, UI["highlight"], (r.x, r.y, c.px(4), r.height))
            c.text(sentence_case(label, self._proper), (r.x + c.px(22), r.centery), 20, UI["text_bright"] if selected else UI["text"],
                   "medium", valign="middle", max_width=r.width - c.px(30))
            self._option_rects.append((i, r))
            y += opt_h
        if self.mode == "talk" and not self.world.can_talk(civ.id):
            c.text("Out of comms range", (rect.x + c.px(8), y + c.px(6)), 17, UI["warning"], "bold")

    def _draw_contacts(self, c: Canvas, rect: pygame.Rect) -> None:
        diplomacy = self.world.diplomacy
        civs = self.world.civs
        c.panel(rect, alpha=195, glow=True)
        x, w = rect.x + c.px(28), rect.width - c.px(56)
        y = rect.y + c.px(26)
        c.text("PEOPLES MET", (x, y), 13, UI["text_dim"], "bold")
        y += c.px(30)
        for i, civ in enumerate(self.contacts):
            r = pygame.Rect(x - c.px(12), y, w + c.px(24), c.px(46))
            selected = i == self.index
            if selected:
                c.gradient_h(r, UI["highlight"], 70, 8)
                pygame.draw.rect(c.surface, UI["highlight"], (r.x, r.y, c.px(4), r.height))
            c.circle((r.x + c.px(28), r.centery), c.px(7), PALETTE[civ.color])
            label = diplomacy.label(civ.id)
            right = f"{label.capitalize()} {diplomacy.standing(civ.id):+.0f}"
            rw = c.text_size(right, 17, "bold")[0]
            c.text(civ.name.title(), (r.x + c.px(48), r.centery), 19, UI["text_bright"] if selected else UI["text"],
                   "medium", valign="middle", max_width=r.width - rw - c.px(80))
            c.text(right, (r.right - c.px(14), r.centery), 17, standing_color(label), "bold", align="right",
                   valign="middle")
            self._contact_rects.append((i, r))
            y += c.px(50)
        civ = self.civ
        y += c.px(18)
        pygame.draw.line(c.surface, UI["border_dark"], (x, y), (x + w, y), max(1, c.px(1)))
        y += c.px(20)
        c.text(f"The {civ.species.title()} and their neighbours", (x, y), 24, UI["title"], "display", max_width=w)
        y += c.px(42)
        others = [o for o in self.contacts if o.id != civ.id]
        for other in others:
            relation = relation_label(civs.relation(civ.id, other.id))
            c.text(other.species.title(), (x, y), 18, PALETTE[other.color], "medium")
            c.text(relation.capitalize(), (x + w, y), 18, UI["text"], align="right")
            y += c.px(30)
        if not others:
            c.text("No other peoples met yet", (x, y), 18, UI["text_dim"])
            y += c.px(30)
        home = civ.home
        c.text(f"Home sector {home[0]:+d}:{home[1]:+d}", (x, y + c.px(12)), 17, UI["text_dim"])

    def _draw_hint(self, c: Canvas) -> None:
        from starbound_remastered.scenes.common import footer_hint

        names = self.app.input_map.keys_for_action("ui_back") if self.app.input_map else []
        back = display_key_name(names[0]).title() if names else "Esc"
        parts = {"first_contact": [("↑↓", "Choose"), ("Enter", "Answer"), (back, "Stay silent")],
                 "talk": [("↑↓", "Choose"), ("Enter", "Say"), (back, "Close")],
                 "contacts": [("↑↓", "Select"), (back, "Close")]}[self.mode]
        if self.mode == "first_contact" and self.answered:
            parts = [("Enter", "Close"), (back, "Close")]
        footer_hint(c, parts)
