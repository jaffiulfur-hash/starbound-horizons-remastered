"""Ship lost / stranded (SH-010): call the rescue tug home.

An overlay over the frozen, blurred flight view. Enter (or a click on the button) calls the tug,
which tows the ship to the home station and takes every resource in the hold as its fee. A
stranded pilot may decline with Esc and keep waiting; after a hull or oxygen failure there is no
other way on.
"""

from __future__ import annotations

from typing import Any

import pygame

from starbound_remastered.content.items import item
from starbound_remastered.core.input import display_key_name
from starbound_remastered.core.scene import Scene
from starbound_remastered.ui.canvas import ease_out, pulse
from starbound_remastered.ui.theme import UI

REASONS = {
    "hull": ("HULL BREACH", "YOUR HULL HAS FAILED. AN AUTOMATED DISTRESS CALL HAS GONE OUT."),
    "oxygen": ("LIFE SUPPORT FAILURE", "THE AIR RAN OUT AND THE CREW HAS PASSED OUT. THE AUTOPILOT CALLS FOR HELP."),
    "stranded": ("STRANDED", "NO FUEL, NO RESERVE AND NOTHING TO REFINE. A TUG CAN TOW YOU HOME."),
}
# How the remastered panel words them (sentence case for the smooth fonts).
DISPLAY = {
    "hull": ("Hull breach", "Your hull has failed. An automated distress call has gone out."),
    "oxygen": ("Life support failure", "The air ran out and the crew has passed out. The autopilot calls for help."),
    "stranded": ("Stranded", "No fuel, no reserve and nothing to refine. A tug can tow you home."),
}
PANEL_WIDTH = 820
PANEL_HEIGHT = 440


class RescueScene(Scene):
    close_button = True
    overlay = True
    blur = 0.9

    def __init__(self, app, gameplay, cause: str) -> None:  # type: ignore[no-untyped-def]
        super().__init__(app)
        if cause not in REASONS:
            raise ValueError(f"unknown rescue cause {cause!r}")
        self.gameplay = gameplay
        self.flight = gameplay
        self.cause = cause
        self.optional = cause == "stranded"  # a stranded pilot may decline and wait (e.g. drift to a gas giant)
        self.done = False
        self.time = 0.0
        self._call_rect: pygame.Rect | None = None
        self._wait_rect: pygame.Rect | None = None

    def handle_action(self, action: str) -> None:
        if self.done:
            return
        if action == "ui_confirm":
            self.done = True
            world = self.gameplay.world
            lost = world.rescue()
            units = sum(lost.values())
            station = world.home_station
            where = world.towed_to or (station.name.upper() if station is not None else "HOME")
            self.gameplay.notify(f"TOWED TO {where}" + (f" - {units} UNITS OF CARGO LOST" if units else ""),
                                 UI["warning"])
            sol_camera = getattr(self.gameplay.camera, "snap_to", None) if world.sol is not None else None
            if sol_camera is not None:
                sol_camera()
            snap = getattr(self.gameplay, "snap_camera", None)  # the galaxy's chase camera (Sol has its own)
            if snap is not None:
                snap()
            self.app.scenes.pop()
        elif action == "ui_back" and self.optional:
            self.done = True
            self.app.scenes.pop()

    def handle_mouse(self, event: pygame.event.Event) -> bool:
        if event.type != pygame.MOUSEBUTTONDOWN or event.button != 1:
            return False
        if self._call_rect is not None and self._call_rect.collidepoint(event.pos):
            self.app.audio.play("ui_select")
            self.handle_action("ui_confirm")
            return True
        if self._wait_rect is not None and self._wait_rect.collidepoint(event.pos):
            self.app.audio.play("ui_back")
            self.handle_action("ui_back")
            return True
        return False

    def update(self, dt: float) -> None:
        self.time += dt

    def fee(self) -> tuple[int, int]:
        """(resource units in the hold, their base value): what the tug takes."""
        cargo = self.gameplay.world.ship.cargo
        resources = sum(n for i, n in cargo.items.items() if item(i).category == "resource")
        value = sum(item(i).value * n for i, n in cargo.items.items() if item(i).category == "resource")
        return resources, value

    def _key(self, action: str, default: str) -> str:
        names = self.app.input_map.keys_for_action(action) if self.app.input_map else []
        return display_key_name(names[0]) if names else default

    def render(self, frame: Any, alpha: float) -> None:
        c = frame.ui
        frame.window.blur = max(frame.window.blur, self.blur)
        if not self.optional:  # a red alarm wash over the dead ship
            glow = 0.05 + 0.05 * pulse(self.time, 0.8)
            frame.window.flash = tuple(max(a, b) for a, b in zip(frame.window.flash, (glow, 0.0, 0.0)))
        c.dim(110, (6, 2, 4))
        title, text = DISPLAY[self.cause]
        w, h = c.px(PANEL_WIDTH), c.px(PANEL_HEIGHT)
        rise = round((1 - ease_out(self.time / 0.3)) * c.px(30))
        rect = pygame.Rect(c.width // 2 - w // 2, c.height // 2 - h // 2 + rise, w, h)
        c.panel(rect, alpha=240, accent=UI["danger"], glow=True)
        cx = rect.centerx
        # A warning triangle.
        tri = c.px(26)
        ty = rect.y + c.px(54)
        c.polygon([(cx, ty - tri), (cx + tri * 1.1, ty + tri * 0.8), (cx - tri * 1.1, ty + tri * 0.8)], UI["danger"],
                  alpha=int(160 + 95 * pulse(self.time, 1.2)))
        c.text("!", (cx, ty + c.px(6)), 26, UI["background"], "display", align="center", valign="middle")
        c.text(title, (cx, rect.y + c.px(104)), 40, UI["danger"], "display", align="center")
        body = pygame.Rect(rect.x + c.px(60), rect.y + c.px(162), rect.width - c.px(120), c.px(60))
        for i, line in enumerate(c.wrap(text, body.width, 19)):
            c.text(line, (cx, body.y + i * c.px(28)), 19, UI["text"], align="center")
        resources, value = self.fee()
        y = rect.y + c.px(234)
        if resources:
            c.text("The tug takes all resources in the hold as its fee.", (cx, y), 18, UI["warning"], "medium",
                   align="center")
            c.text(f"{resources} units, worth {value:,} CR at base prices. Equipment is kept.",
                   (cx, y + c.px(28)), 16, UI["text_dim"], align="center")
        else:
            c.text("Your hold is empty, so the tow costs nothing.", (cx, y), 18, UI["text_dim"], "medium",
                   align="center")
        # Buttons.
        key = self._key("ui_confirm", "ENTER")
        label = "Call the rescue tug"
        bw = c.text_size(label, 20, "display")[0] + c.px(120)
        bh = c.px(54)
        by = rect.bottom - c.px(110)
        call = pygame.Rect(cx - bw // 2, by, bw, bh)
        wait = None
        if self.optional:
            ww = c.text_size("Keep waiting", 18, "display")[0] + c.px(100)
            total = bw + ww + c.px(20)
            call.x = cx - total // 2
            wait = pygame.Rect(call.right + c.px(20), by, ww, bh)
        c.fill_rect(call, (40, 110, 70), 235, radius=10)
        pygame.draw.rect(c.surface, UI["good"], call, max(1, c.px(2)), border_radius=c.px(10))
        cap = c.key_cap(key, (call.x + c.px(16), call.centery - c.px(13)), 13)
        c.text(label, ((cap.right + call.right) // 2, call.centery), 20, UI["text_bright"], "display",
               align="center", valign="middle")
        if wait is not None:
            c.fill_rect(wait, UI["panel_light"], 220, radius=10)
            pygame.draw.rect(c.surface, UI["border_dark"], wait, max(1, c.px(2)), border_radius=c.px(10))
            cap = c.key_cap(self._key("ui_back", "ESC"), (wait.x + c.px(16), wait.centery - c.px(13)), 13)
            c.text("Keep waiting", ((cap.right + wait.right) // 2, wait.centery), 18, UI["text"], "display",
                   align="center", valign="middle")
        self._call_rect, self._wait_rect = call, wait
