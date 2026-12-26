"""The paint shop: pick the ship's paint in a station's hangar, with the parked ship showing it."""

from __future__ import annotations

from typing import Any

import pygame

from starbound_remastered.content.paints import PAINTS
from starbound_remastered.sim.milestones import paint_source
from starbound_remastered.ui.theme import UI
from starbound_remastered.ui.widgets import Item

from starbound_remastered.scenes.common import MenuScene, footer_hint


class PaintScene(MenuScene):
    overlay = True
    title = "Paint shop"
    subtitle = "Free of charge. Milestones (in the journal) unlock more."
    panel_width = 620

    def __init__(self, app, station) -> None:  # type: ignore[no-untyped-def]
        self.station = station
        self.log = station.world.milestones
        super().__init__(app)
        self.menu.select_key(self.log.paint)
        self.menu.on_change = self.preview
        self.preview()

    def build_items(self) -> list[Item]:
        return [Item(p.name, (lambda p=p: self.choose(p.id)), key=p.id, value=lambda p=p: self.state(p.id),
                     hint=self.source(p.id)) for p in PAINTS.values()]

    def state(self, paint: str) -> str:
        return "On the ship" if paint == self.log.paint else "" if self.log.unlocked(paint) else "Locked"

    def source(self, paint: str) -> str:
        milestone = paint_source(paint)
        return f"Milestone \"{milestone.name}\": {milestone.text}" if milestone else "Came with the ship"

    def preview(self) -> None:
        if self.menu.current is not None:
            self.station.preview_paint = self.menu.current.key

    def choose(self, paint: str) -> None:
        self.preview()
        if self.log.set_paint(paint):
            self.flash(f"Painted: {PAINTS[paint].name}", UI["good"])
        else:
            self.app.audio.play("ui_error")
            self.flash("Not unlocked yet")

    def on_exit(self) -> None:
        self.station.preview_paint = ""

    def panel_rect(self, c) -> pygame.Rect:  # type: ignore[no-untyped-def]
        w = c.px(self.panel_width)
        h = min(c.px(124 + 64) + len(self.menu.items) * c.px(52), c.height - c.px(120))
        return pygame.Rect(c.px(56), c.height // 2 - h // 2, w, h)

    def render(self, frame: Any, alpha: float) -> None:
        self.draw_panel(frame.ui)  # the hangar below stays sharp: the ship is the point
        footer_hint(frame.ui, [("↑↓", "look"), ("Enter", "paint"), ("Esc", "back")])
        self.draw_toast(frame.ui)
