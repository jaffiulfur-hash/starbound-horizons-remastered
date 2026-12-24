"""Answering a hail: a contact calls in flight with a side quest.

Pushed over the flight scene (which keeps drawing underneath, frozen) when the player answers an incoming
hail with the hail key. The caller's hologram speaks their voiced pitch; the panel shows the quest, its
reward and where it is turned in. Enter (or a click on Accept) takes the quest, and its cinematic plays as
soon as the flight resumes; Esc (or Decline) turns it down, and that caller won't ring again.
"""

from __future__ import annotations

from typing import Any

import pygame

from starbound_remastered.core.scene import Scene
from starbound_remastered.scenes.common import footer_hint
from starbound_remastered.ui.canvas import Canvas, ease_out
from starbound_remastered.ui.theme import PALETTE, UI
from starbound_remastered.ui.transmission import Dialogue, draw_portrait


class HailScene(Scene):
    overlay = True

    def __init__(self, app, flight) -> None:  # type: ignore[no-untyped-def]
        super().__init__(app)
        self.flight = flight
        self.world = flight.world
        self.quest = self.world.sidequests.hail
        self.time = 0.0
        self.dialogue: Dialogue | None = None
        self.choice = 0  # 0 accept, 1 decline
        self._closing = False
        self._buttons: list[pygame.Rect] = []
        if self.quest is not None:
            self.dialogue = Dialogue(app.audio, f"{self.quest.id}.pitch")
        app.audio.play("hail", 0.8)

    # Flow ------------------------------------------------------------------------------------------------
    def update(self, dt: float) -> None:
        self.time += dt
        if self.dialogue is not None:
            self.dialogue.update(dt)
        if self._closing:
            return
        if self.world.sidequests.hail is not self.quest:  # the caller gave up meanwhile
            self._close()

    def handle_action(self, action: str) -> None:
        if action in ("ui_left", "ui_right", "ui_up", "ui_down"):
            self.choice = 1 - self.choice
            self.app.audio.play("ui_move", 0.6)
        elif action == "ui_confirm":
            self.accept() if self.choice == 0 else self.decline()
        elif action in ("ui_back", "pause", "ui_drop"):
            self.decline()

    def handle_mouse(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.MOUSEMOTION:
            for i, rect in enumerate(self._buttons):
                if rect.collidepoint(event.pos):
                    self.choice = i
            return True
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for i, rect in enumerate(self._buttons):
                if rect.collidepoint(event.pos):
                    self.accept() if i == 0 else self.decline()
            return True
        return False

    def accept(self) -> None:
        log = self.world.sidequests
        reason = log.can_accept()
        if reason:
            self.flight.notify(reason, UI["warning"])
            self.app.audio.play("ui_error")
            return
        quest = log.answer_hail(self.world)
        self.app.audio.play("ui_select")
        if quest is not None:
            self.flight.notify(f"SIDE QUEST ACCEPTED: {quest.title.upper()}", PALETTE["teal"])
        self._close()

    def decline(self) -> None:
        self.world.sidequests.decline_hail()
        self.app.audio.play("ui_back", 0.7)
        self._close()

    def _close(self) -> None:
        if self.dialogue is not None:
            self.dialogue.stop()
            self.dialogue = None
        # Once only: accepting clears the hail, and update() (run before the pop is applied) would otherwise
        # read that as the caller giving up and pop a second time, taking the flight scene with it.
        if self._closing:
            return
        self._closing = True
        if self.app.scenes.top is self:
            self.app.scenes.pop()

    def on_exit(self) -> None:
        if self.dialogue is not None:
            self.dialogue.stop()

    # Drawing ---------------------------------------------------------------------------------------------
    def render(self, frame: Any, alpha: float) -> None:
        c: Canvas = frame.ui
        quest = self.quest
        if quest is None:
            return
        definition = quest.definition
        giver = definition.giver
        color = PALETTE.get(giver.color, UI["accent"])
        c.dim(int(110 * ease_out(self.time / 0.3)))
        w, h = c.px(760), c.px(430)
        rect = pygame.Rect((c.width - w) // 2, (c.height - h) // 2 + round((1 - ease_out(self.time / 0.3)) * c.px(30)),
                           w, h)
        c.panel(rect, alpha=215, accent=color, glow=True)
        pad = c.px(26)
        blink = int(self.time * 2.5) % 2 == 0
        c.circle((rect.x + pad + c.px(5), rect.y + pad + c.px(8)), c.px(5), UI["danger"] if blink else UI["text_dim"])
        c.text("INCOMING HAIL  ·  SIDE QUEST", (rect.x + pad + c.px(18), rect.y + pad), 14, UI["text_dim"],
               "condensed")
        left = self.world.sidequests.hail_left
        c.text(f"{max(0, left):.0f} s", (rect.right - pad, rect.y + pad), 14, UI["text_dim"], "condensed",
               align="right")
        portrait = pygame.Rect(rect.x + pad, rect.y + pad + c.px(34), c.px(150), c.px(150))
        mouth = self.dialogue.mouth() if self.dialogue is not None else 0.0
        draw_portrait(c, portrait, giver, mouth, self.time)
        tx = portrait.right + c.px(22)
        width = rect.right - pad - tx
        c.text(giver.name, (tx, portrait.y), 24, color, "display", shadow=True)
        c.text(definition.title.upper(), (tx, portrait.y + c.px(36)), 15, PALETTE["teal"], "condensed")
        line = self.dialogue.line if self.dialogue is not None else None
        if line is not None and self.dialogue is not None and self.dialogue.length is not None:
            text = line.text[:max(0, int(self.dialogue.typed * len(line.text) + 0.999))]
            c.paragraph(f"\u201c{text}\u201d", pygame.Rect(tx, portrait.y + c.px(66), width, c.px(90)), 17,
                        UI["text_bright"])
        y = portrait.bottom + c.px(22)
        c.paragraph(definition.summary, pygame.Rect(rect.x + pad, y, w - 2 * pad, c.px(60)), 17, UI["text"])
        y += c.px(62)
        c.text(f"Reward {quest.reward:,} CR", (rect.x + pad, y), 18, UI["highlight"], "medium")
        c.text(f"Turn in at {quest.giver_name}", (rect.right - pad, y), 15, UI["text_dim"], "medium", align="right")
        # Buttons.
        self._buttons = []
        bw, bh = c.px(200), c.px(48)
        by = rect.bottom - pad - bh
        for i, label in enumerate(("Accept", "Decline")):
            bx = rect.centerx - bw - c.px(10) if i == 0 else rect.centerx + c.px(10)
            button = pygame.Rect(bx, by, bw, bh)
            active = i == self.choice
            c.fill_rect(button, UI["panel_light"] if active else UI["panel"], 235 if active else 170, radius=8)
            if active:
                pygame.draw.rect(c.surface, PALETTE["teal"] if i == 0 else UI["warning"], button, max(1, c.px(2)),
                                 border_radius=c.px(8))
            c.text(label, button.center, 20, UI["text_bright"] if active else UI["text_dim"], "display",
                   align="center", valign="middle")
            self._buttons.append(button)
        reason = self.world.sidequests.can_accept()
        if reason:
            c.text(reason.capitalize(), (rect.centerx, by - c.px(22)), 14, UI["warning"], "medium", align="center")
        footer_hint(c, [("Enter", "accept"), ("Esc", "decline")])
