"""Inventory and equipment management (SH-009): frosted panels over the frozen, blurred game.

An overlay over flight (or the station hangar): the game underneath is frozen while it is open.
Left: the cargo hold as stacks. Right: the ship's equipment slots. Bottom: details of the selected
item. Enter fits or removes equipment, X jettisons a stack (press twice to confirm), Left/Right
switch panes, and I, Tab or Esc closes. The mouse selects rows (hover), fits or removes (click),
jettisons (right-click) and scrolls the hold (wheel).
"""

from __future__ import annotations

from typing import Any

import pygame

from starbound_remastered.content.items import SLOT_LABELS, ItemDef, item
from starbound_remastered.core.input import display_key_name
from starbound_remastered.core.scene import Scene
from starbound_remastered.scenes.common import footer_hint
from starbound_remastered.sim.cargo import ItemStack
from starbound_remastered.sim.equipment import SLOT_LAYOUT, EquipmentError
from starbound_remastered.ui.canvas import Canvas, ease_out
from starbound_remastered.ui.theme import PALETTE, UI, Color
from starbound_remastered.core import pointer

HOLD_ROWS = 13  # visible cargo rows before scrolling
MESSAGE_SECONDS = 3.0

# Layout, in design pixels (1080p).
BLOCK_WIDTH = 1560
HOLD_SHARE = 0.56
TOP = 96
PANEL_HEIGHT = 690
GAP = 24
INFO_HEIGHT = 196
HOLD_PITCH = 44
SLOT_PITCH = 76


def panels(c: Canvas) -> tuple[pygame.Rect, pygame.Rect, pygame.Rect]:
    """The hold, equipment and details panels, centred."""
    width = min(c.px(BLOCK_WIDTH), c.width - c.px(80))
    x0 = c.width // 2 - width // 2
    gap = c.px(GAP)
    top = c.px(TOP)
    height = min(c.px(PANEL_HEIGHT), c.height - top - c.px(INFO_HEIGHT) - gap - c.px(90))
    hold_w = round((width - gap) * HOLD_SHARE)
    hold = pygame.Rect(x0, top, hold_w, height)
    equip = pygame.Rect(hold.right + gap, top, width - hold_w - gap, height)
    info = pygame.Rect(x0, hold.bottom + gap, width, c.px(INFO_HEIGHT))
    return hold, equip, info


class InventoryScene(Scene):
    close_button = True
    overlay = True
    ui_sounds = True
    blur = 0.85

    def __init__(self, app, world, flight=None) -> None:  # type: ignore[no-untyped-def]
        super().__init__(app)
        self.world = world
        self.flight = flight
        self.pane = "hold"  # hold | equipment
        self.hold_index = 0
        self.slot_index = 0
        self.scroll = 0
        self.message = ""
        self.message_color: Color = UI["text"]
        self.message_timer = 0.0
        self.confirm_drop: ItemStack | None = None
        self.closing = False
        self.time = 0.0
        self._hold_rects: list[tuple[int, pygame.Rect]] = []
        self._slot_rects: list[tuple[int, pygame.Rect]] = []
        self._hold_panel: pygame.Rect | None = None

    # State ------------------------------------------------------------------------------
    @property
    def stacks(self) -> list[ItemStack]:
        return self.world.ship.cargo.stacks()

    def selected_stack(self) -> ItemStack | None:
        stacks = self.stacks
        return stacks[self.hold_index] if self.pane == "hold" and 0 <= self.hold_index < len(stacks) else None

    def selected_item(self) -> ItemDef | None:
        if self.pane == "hold":
            stack = self.selected_stack()
            return stack.definition if stack else None
        installed = self.world.ship.loadout.slots[self.slot_index]
        return item(installed) if installed else None

    def flash(self, text: str, color: Color | None = None) -> None:
        if color in (UI["danger"], UI["warning"]):
            self.app.audio.play("ui_error")
        self.message = text
        self.message_color = color or UI["text"]
        self.message_timer = MESSAGE_SECONDS

    def _clamp(self) -> None:
        count = len(self.stacks)
        self.hold_index = max(0, min(self.hold_index, count - 1))
        if self.hold_index < self.scroll:
            self.scroll = self.hold_index
        elif self.hold_index >= self.scroll + HOLD_ROWS:
            self.scroll = self.hold_index - HOLD_ROWS + 1
        self.scroll = max(0, min(self.scroll, max(0, count - HOLD_ROWS)))

    # Input ------------------------------------------------------------------------------------
    def close(self) -> None:
        if not self.closing:
            self.closing = True
            self.app.scenes.pop()

    def handle_action(self, action: str) -> None:
        if action in ("ui_back", "inventory"):
            self.close()
            return
        if action in ("ui_up", "ui_down", "ui_left", "ui_right", "ui_confirm"):
            self.confirm_drop = None  # other actions sharing the drop key (e.g. brake) must not cancel it
        if action == "ui_up":
            self._move(-1)
        elif action == "ui_down":
            self._move(1)
        elif action in ("ui_left", "ui_right"):
            self.pane = "equipment" if action == "ui_right" else "hold"
        elif action == "ui_confirm":
            self.activate()
        elif action == "ui_drop":
            self.drop()

    def _move(self, step: int) -> None:
        if self.pane == "hold":
            self.hold_index += step
            self._clamp()
        else:
            self.slot_index = (self.slot_index + step) % len(SLOT_LAYOUT)

    def activate(self) -> None:
        """Enter: fit the selected part from the hold, or remove the selected slot's part."""
        world = self.world
        try:
            if self.pane == "hold":
                stack = self.selected_stack()
                if stack is None:
                    return
                definition = stack.definition
                if definition.slot is None:
                    self.flash(f"{definition.name.upper()} CANNOT BE FITTED", UI["text_dim"])
                    return
                old = world.install(stack.item_id)
                text = f"FITTED {definition.name.upper()}"
                self.flash(text + (f" - {item(old).name.upper()} TO HOLD" if old else ""), UI["good"])
            else:
                if world.ship.loadout.slots[self.slot_index] is None:
                    self.flash("EMPTY SLOT: SELECT A PART IN THE HOLD AND PRESS ENTER", UI["text_dim"])
                    return
                old = world.uninstall(self.slot_index)
                self.flash(f"REMOVED {item(old).name.upper()} TO HOLD", UI["good"])
        except EquipmentError as error:
            self.flash(str(error), UI["danger"])
        self._clamp()

    def drop(self) -> None:
        """X: jettison the selected stack; the first press asks for confirmation."""
        stack = self.selected_stack()
        if stack is None:
            return
        if stack.definition.category == "mission":
            self.flash("MISSION CARGO CANNOT BE JETTISONED - ABANDON THE MISSION AT A STATION", UI["danger"])
            return
        if self.confirm_drop != stack:
            self.confirm_drop = stack
            key = self._key("ui_drop")
            self.flash(f"PRESS {key} AGAIN TO JETTISON {stack.count} {stack.definition.name.upper()}", UI["warning"])
            return
        gone = self.world.jettison(stack.item_id, stack.count)
        self.confirm_drop = None
        self.flash(f"JETTISONED {gone} {stack.definition.name.upper()}", UI["warning"])
        self._clamp()

    def handle_mouse(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.MOUSEMOTION:
            return self._pick(event.pos, select_only=True)
        if event.type == pygame.MOUSEBUTTONDOWN and event.button in (1, 3):
            if not self._pick(event.pos, select_only=True):
                return False
            if event.button == 1:
                self.app.audio.play("ui_select")
                self.activate()
            elif self.pane == "hold":
                self.drop()
            return True
        if event.type == pygame.MOUSEWHEEL and self._hold_panel is not None:
            if self._hold_panel.collidepoint(pointer.pos()):
                count = len(self.stacks)
                self.scroll = max(0, min(self.scroll - event.y, max(0, count - HOLD_ROWS)))
                self.hold_index = max(self.scroll, min(self.hold_index, self.scroll + HOLD_ROWS - 1))
                return True
        return False

    def _pick(self, pos: tuple[int, int], select_only: bool) -> bool:
        for i, rect in self._hold_rects:
            if rect.collidepoint(pos):
                if (self.pane, self.hold_index) != ("hold", i):
                    self.confirm_drop = None
                self.pane, self.hold_index = "hold", i
                return True
        for i, rect in self._slot_rects:
            if rect.collidepoint(pos):
                if (self.pane, self.slot_index) != ("equipment", i):
                    self.confirm_drop = None
                self.pane, self.slot_index = "equipment", i
                return True
        return False

    def update(self, dt: float) -> None:
        self.time += dt
        if self.message_timer > 0:
            self.message_timer = max(0.0, self.message_timer - dt)
            if self.message_timer == 0:
                self.confirm_drop = None

    def _key(self, action: str) -> str:
        names = self.app.input_map.keys_for_action(action) if self.app.input_map else []
        return display_key_name(names[0]) if names else "?"

    # Rendering ---------------------------------------------------------------------------------
    def render(self, frame: Any, alpha: float) -> None:
        c = frame.ui
        frame.window.blur = max(frame.window.blur, self.blur)
        c.dim(120, (2, 4, 10))
        self._clamp()
        hold, equip, info = panels(c)
        rise = round((1 - ease_out(self.time / 0.25)) * c.px(24))
        hold, equip, info = hold.move(0, rise), equip.move(0, rise), info.move(0, rise)
        self._hold_panel = hold
        self._draw_hold(c, hold)
        self._draw_equipment(c, equip)
        self._draw_details(c, info)
        k = self._key
        footer_hint(c, [("↑↓", "select"), ("←→", "hold / equipment"), (k("ui_confirm"), "fit / remove"),
                        (k("ui_drop"), "jettison"), (k("inventory"), "close")])

    def _pane_panel(self, c: Canvas, rect: pygame.Rect, active: bool) -> None:
        c.panel(rect, alpha=215, accent=UI["highlight"] if active else UI["border_dark"], glow=active)

    def _draw_hold(self, c: Canvas, hold: pygame.Rect) -> None:
        cargo = self.world.ship.cargo
        self._pane_panel(c, hold, self.pane == "hold")
        x, y = hold.x + c.px(28), hold.y + c.px(24)
        c.text("Cargo hold", (x, y), 26, UI["text_bright"], "display")
        c.text(f"{cargo.mass:.1f} / {cargo.capacity:.0f} t", (hold.right - c.px(28), y + c.px(4)), 19, UI["text"],
               "medium", align="right")
        c.bar(pygame.Rect(x, y + c.px(44), hold.width - c.px(56), c.px(8)), cargo.fill,
              UI["danger"] if cargo.free_mass < 1 else UI["good"])
        top = y + c.px(70)
        pitch = c.px(HOLD_PITCH)
        stacks = self.stacks
        self._hold_rects = []
        if not stacks:
            c.text("The hold is empty", (hold.centerx, hold.y + hold.height // 2), 20, UI["text_dim"], "medium",
                   align="center", valign="middle")
        for row, stack in enumerate(stacks[self.scroll:self.scroll + HOLD_ROWS]):
            index = self.scroll + row
            r = pygame.Rect(hold.x + c.px(12), top + row * pitch, hold.width - c.px(24), pitch - c.px(4))
            if r.bottom > hold.bottom - c.px(8):
                break
            selected = self.pane == "hold" and index == self.hold_index
            if selected:
                c.gradient_h(r, UI["highlight"], 70, 10)
                pygame.draw.rect(c.surface, UI["highlight"], (r.x, r.y, c.px(4), r.height))
            elif self.confirm_drop is stack:
                c.fill_rect(r, UI["warning"], 30, radius=6)
            definition = stack.definition
            _icon(c, definition, (r.x + c.px(26), r.centery))
            c.text(definition.name, (r.x + c.px(48), r.centery), 19, UI["text_bright"] if selected else UI["text"],
                   "medium", valign="middle", max_width=r.width - c.px(260))
            amount = f"{stack.count} / {definition.stack_size}" if definition.stack_size > 1 else "1"
            c.text(amount, (r.right - c.px(110), r.centery), 17, UI["text_dim"], "medium", align="right",
                   valign="middle")
            c.text(f"{stack.mass:.1f} t", (r.right - c.px(14), r.centery), 17, UI["text_dim"], "medium",
                   align="right", valign="middle")
            self._hold_rects.append((index, r))
        if self.scroll > 0:
            c.chevron((hold.right - c.px(20), top - c.px(10)), (0, -1), c.px(7), UI["accent"])
        if self.scroll + HOLD_ROWS < len(stacks):
            c.chevron((hold.right - c.px(20), hold.bottom - c.px(14)), (0, 1), c.px(7), UI["accent"])

    def _draw_equipment(self, c: Canvas, equip: pygame.Rect) -> None:
        self._pane_panel(c, equip, self.pane == "equipment")
        x, y = equip.x + c.px(28), equip.y + c.px(24)
        c.text("Equipment", (x, y), 26, UI["text_bright"], "display")
        loadout = self.world.ship.loadout
        top = y + c.px(62)
        pitch = c.px(SLOT_PITCH)
        self._slot_rects = []
        for index, kind in enumerate(SLOT_LAYOUT):
            r = pygame.Rect(equip.x + c.px(12), top + index * pitch, equip.width - c.px(24), pitch - c.px(8))
            selected = self.pane == "equipment" and index == self.slot_index
            if selected:
                c.gradient_h(r, UI["highlight"], 70, 10)
                pygame.draw.rect(c.surface, UI["highlight"], (r.x, r.y, c.px(4), r.height))
            else:
                c.fill_rect(r, (255, 255, 255), 10, radius=6)
            c.text(SLOT_LABELS[kind].upper(), (r.x + c.px(20), r.y + c.px(9)), 12, UI["accent"], "bold")
            installed = loadout.slots[index]
            if installed is None:
                c.text("Empty", (r.x + c.px(48), r.y + c.px(32)), 18, UI["text_dim"], "medium")
            else:
                definition = item(installed)
                _icon(c, definition, (r.x + c.px(28), r.y + c.px(44)))
                c.text(definition.name, (r.x + c.px(48), r.y + c.px(32)), 19,
                       UI["text_bright"] if selected else UI["text"], "medium", max_width=r.width - c.px(64))
            self._slot_rects.append((index, r))
        ship = self.world.ship
        laser = self.world.laser
        summary = [f"Drive {ship.spec.thrust * ship.mass_ratio / 9.80665:.1f} g at {ship.mass:.0f} t   ·   "
                   f"Cruise {ship.spec.max_speed:.0f} m/s",
                   f"Scan {self.world.scan_range:.0f}   ·   " +
                   (f"Laser {laser.rate:.1f}/s @ {laser.range:.0f}" if laser.installed else "No mining laser")]
        for i, line in enumerate(summary):
            c.text(line, (x, equip.bottom - c.px(64) + i * c.px(26)), 16, UI["text_dim"])

    def _draw_details(self, c: Canvas, info: pygame.Rect) -> None:
        c.panel(info, alpha=215)
        x, y = info.x + c.px(28), info.y + c.px(22)
        definition = self.selected_item()
        loadout = self.world.ship.loadout
        if definition is None:
            c.text("Nothing selected", (x, y + c.px(4)), 20, UI["text_dim"], "medium")
        else:
            _icon(c, definition, (x + c.px(10), y + c.px(16)), 1.4)
            c.text(definition.name, (x + c.px(34), y), 26, UI["title"], "display")
            kind = f"{SLOT_LABELS[definition.slot]} equipment" if definition.slot else "Resource"
            if definition.category == "mission":
                kind = "Mission cargo"
            elif definition.category == "kit":
                kind = "Packed mining rig"
            c.text(f"{kind}   ·   {definition.mass:.1f} t   ·   {definition.value:,} CR",
                   (info.right - c.px(28), y + c.px(6)), 17, UI["text_dim"], "medium", align="right")
            text_w = info.width // 2 - c.px(40)
            c.paragraph(definition.description, pygame.Rect(x, y + c.px(46), text_w, c.px(80)), 17, UI["text"])
            sx = info.x + info.width // 2
            for i, line in enumerate(definition.stat_lines()[:4]):
                col, row = i % 2, i // 2
                c.text(line, (sx + col * c.px(330), y + c.px(48) + row * c.px(28)), 16, UI["accent"], "medium")
            if self.pane == "hold" and definition.slot is not None:
                current = loadout.slots[loadout.slot_for(definition.id)]
                if current is not None and current != definition.id:
                    c.text(f"Replaces {item(current).name}", (sx, y + c.px(112)), 16, UI["text_dim"])
        if self.message_timer > 0:
            a = int(255 * min(1.0, self.message_timer / 0.4))
            c.text(self.message, (info.right - c.px(28), info.bottom - c.px(24)), 17, self.message_color, "bold",
                   align="right", valign="bottom", alpha=a, max_width=info.width - c.px(56))


def _icon(c: Canvas, definition: ItemDef, centre: tuple[int, int], scale: float = 1.0) -> None:
    """Equipment: a framed square; resources and cargo: a gem."""
    color = PALETTE.get(definition.color, UI["text"])
    s = c.px(8 * scale)
    if definition.category == "equipment":
        r = pygame.Rect(centre[0] - s, centre[1] - s, s * 2, s * 2)
        pygame.draw.rect(c.surface, color, r, max(1, c.px(2)), border_radius=c.px(3))
        c.fill_rect(r.inflate(-s, -s), color, radius=1)
    else:
        c.diamond(centre, s, color)
        c.circle((centre[0] - s * 0.25, centre[1] - s * 0.3), max(1, s * 0.22), PALETTE["white"])
