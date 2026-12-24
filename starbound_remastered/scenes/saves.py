"""Save, load and import screens (SH-019).

Saving offers the three manual slots; a slot that already holds a save asks for a second Enter before
it is overwritten. Loading offers those slots and the autosave. Each slot is a card showing where and
when it was saved, the time flown, the credits and the discoveries. A damaged slot that was recovered
from its backup says so; one that can't be read at all says why.

Importing brings flights over from the original 2D game: its save slots are listed (read-only), and the
chosen one is validated and copied into a free slot here (see :mod:`starbound_remastered.core.legacy_import`).
"""

from __future__ import annotations

import logging
from typing import Any

import pygame

from starbound_remastered.core.legacy_import import (
    LegacySlot,
    import_save,
    legacy_dir_for,
    scan_legacy,
    slot_is_free,
    suggest_slot,
)
from starbound_remastered.core.saves import ALL_SLOTS, MANUAL_SLOTS, SLOT_LABELS, SaveError, SaveSummary
from starbound_remastered.ui.canvas import Canvas, ease_out
from starbound_remastered.ui.theme import UI
from starbound_remastered.ui.widgets import Item

from starbound_remastered.scenes.common import MenuScene, footer_hint
from starbound_remastered.scenes.info import draw_menu_backdrop, under_title

log = logging.getLogger(__name__)


def slot_name(slot: str) -> str:
    """``"slot1"`` → ``"Slot 1"``, ``"autosave"`` → ``"Autosave"``."""
    return SLOT_LABELS.get(slot, slot).title()


def sentence(text: str) -> str:
    """The rules' upper-case messages in sentence case for the menus."""
    if text.isupper():
        return text[:1].upper() + text[1:].lower()
    for label in SLOT_LABELS.values():
        text = text.replace(label, label.title())
    return text[:1].upper() + text[1:]


def place_name(location: str) -> str:
    """``"KRADYR PRIME"`` → ``"Kradyr Prime"``; codes with digits (``"RD-3122"``) stay as they are."""
    return " ".join(w if any(ch.isdigit() for ch in w) else w.capitalize() for w in location.split(" "))


def game_time(seconds: float) -> str:
    total = int(seconds)
    hours, minutes = total // 3600, total // 60 % 60
    return f"{hours}h {minutes:02d}m flown" if hours else f"{minutes}m flown"


def start_loaded_game(app, slot: str) -> str | None:  # type: ignore[no-untyped-def]
    """Load ``slot`` and replace every scene with the loaded flight; returns an error message or ``None``."""
    from starbound_remastered.scenes.solflight import flight_scene_for

    try:
        world, summary = app.saves.load(slot)
    except SaveError as error:
        log.warning("Load failed: %s", error)
        app.audio.play("ui_error")
        return sentence(str(error))
    game = flight_scene_for(app, world)  # Sol's scene for a save made in Sol
    app.scenes.reset(game)
    if summary.recovered:
        game.notify(f"{SLOT_LABELS[slot]} WAS DAMAGED - LOADED ITS BACKUP", UI["warning"])
    else:
        game.notify(f"LOADED {SLOT_LABELS[slot]}: {summary.location}")
    return None


class SlotListScene(MenuScene):
    """A titled column of save-slot cards over the title backdrop or the blurred game."""

    panel_width = 1000
    card_height = 104
    back_height = 64

    def __init__(self, app, in_game: bool) -> None:  # type: ignore[no-untyped-def]
        self.overlay = in_game
        self._cards: list[tuple[int, pygame.Rect]] = []
        super().__init__(app)

    # Hooks --------------------------------------------------------------------------------------------
    def draw_card(self, c: Canvas, rect: pygame.Rect, item: Item, selected: bool) -> None:
        raise NotImplementedError

    def footer(self) -> list[tuple[str, str]]:
        return [("↑↓", "choose"), ("Enter", "select"), ("Esc", "back")]

    def empty_message(self) -> str:
        return ""

    def selection_changed(self) -> None:
        """The highlighted card changed (keys or mouse)."""

    # Input --------------------------------------------------------------------------------------------
    def handle_action(self, action: str) -> None:
        if action in ("ui_up", "ui_down"):
            before = self.menu.index
            super().handle_action(action)
            if self.menu.index != before:
                self.selection_changed()
            return
        super().handle_action(action)

    def handle_mouse(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 3:
            self.app.audio.play("ui_back")
            self.back()
            return True
        if event.type not in (pygame.MOUSEMOTION, pygame.MOUSEBUTTONDOWN):
            return False
        for i, rect in self._cards:
            if not rect.collidepoint(event.pos) or not self.menu.items[i].is_enabled:
                continue
            if self.menu.index != i:
                self.menu.index = i
                self.selection_changed()
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                self.app.audio.play("ui_select")
                item = self.menu.items[i]
                if item.action:
                    item.action()
            return True
        return False

    # Drawing -------------------------------------------------------------------------------------------
    def render(self, frame: Any, alpha: float) -> None:
        c = frame.ui
        draw_menu_backdrop(frame, self.app, self.overlay, self.blur)
        self.draw_cards(c)
        footer_hint(c, self.footer())
        self.draw_toast(c)

    def layout(self, c: Canvas) -> pygame.Rect:
        cards = [i for i, item in enumerate(self.menu.items) if item.key != "back"]
        h = c.px(150) + len(cards) * c.px(self.card_height + 14) + c.px(self.back_height + 40)
        if not cards and self.empty_message():
            h += c.px(120)
        w = min(c.px(self.panel_width), c.width - c.px(80))
        h = min(h, c.height - c.px(140))
        return pygame.Rect(c.width // 2 - w // 2, c.height // 2 - h // 2 - c.px(10), w, h)

    def draw_cards(self, c: Canvas) -> pygame.Rect:
        rect = self.layout(c)
        t = ease_out(self.time / 0.3)
        rect = rect.move(0, round((1 - t) * c.px(30)))
        c.panel(rect, alpha=240 if self.overlay else 200, glow=True)
        x = rect.x + c.px(40)
        c.text(self.title, (x, rect.y + c.px(30)), 38, UI["text_bright"], "display")
        if self.subtitle:
            c.text(self.subtitle, (x, rect.y + c.px(84)), 18, UI["text_dim"], max_width=rect.width - c.px(80))
        y = rect.y + c.px(130)
        self._cards = []
        inner_w = rect.width - c.px(60)
        if not any(item.key != "back" for item in self.menu.items) and self.empty_message():
            area = pygame.Rect(x, y + c.px(10), rect.width - c.px(80), c.px(100))
            c.paragraph(self.empty_message(), area, 19, UI["text"])
            y += c.px(120)
        for i, item in enumerate(self.menu.items):
            selected = i == self.menu.index
            if item.key == "back":
                r = pygame.Rect(rect.x + c.px(30), rect.bottom - c.px(self.back_height + 26), c.px(220),
                                c.px(self.back_height - 8))
                c.fill_rect(r, UI["highlight"] if selected else (255, 255, 255), 60 if selected else 18, radius=8)
                if selected:
                    pygame.draw.rect(c.surface, UI["highlight"], r, max(1, c.px(2)), border_radius=c.px(8))
                c.text(item.label, r.center, 22, UI["text_bright"] if selected else UI["text"], "medium",
                       align="center", valign="middle")
            else:
                r = pygame.Rect(rect.x + c.px(30), y, inner_w, c.px(self.card_height))
                card_t = ease_out((self.time - 0.04 * i) / 0.3)
                r = r.move(round((1 - card_t) * c.px(40)), 0)
                c.fill_rect(r, UI["highlight"] if selected else (255, 255, 255), 34 if selected else 12, radius=10)
                if selected:
                    pygame.draw.rect(c.surface, UI["highlight"], r, max(1, c.px(2)), border_radius=c.px(10))
                    pygame.draw.rect(c.surface, UI["highlight"], (r.x, r.y + c.px(14), c.px(5), r.height - c.px(28)))
                self.draw_card(c, r, item, selected)
                y += c.px(self.card_height + 14)
            self._cards.append((i, r))
        return rect

    def draw_summary(self, c: Canvas, r: pygame.Rect, label: str, summary: SaveSummary | None, problem: str,
                     selected: bool, note: str = "", note_color: Any = None) -> None:
        """The standard slot card: label, location, statistics and date, or empty / damaged."""
        lx = r.x + c.px(30)
        c.text(label, (lx, r.y + c.px(18)), 15, UI["highlight"] if selected else UI["text_dim"], "bold")
        mx = r.x + c.px(200)
        if summary is None:
            if problem:
                c.text("Damaged", (lx, r.y + c.px(48)), 26, UI["danger"], "display")
                c.text(sentence(problem), (mx, r.centery), 17, UI["text_dim"], valign="middle",
                       max_width=r.right - mx - c.px(30))
            else:
                c.text("Empty", (lx, r.y + c.px(48)), 26, UI["text_dim"], "display")
        else:
            c.text(place_name(summary.location), (lx, r.y + c.px(44)), 30, UI["text_bright"], "display",
                   max_width=r.width // 2 - c.px(20))
            stats = f"{game_time(summary.game_time)}   ·   {summary.credits:,} CR   ·   {summary.discoveries} discoveries"
            c.text(stats, (r.x + r.width // 2, r.y + c.px(30)), 18, UI["text"], "medium")
            when = summary.when
            if summary.recovered:
                when += "   ·   recovered from backup"
            c.text(when, (r.x + r.width // 2, r.y + c.px(60)), 16,
                   UI["warning"] if summary.recovered else UI["text_dim"])
        if note:
            tw, th = c.text_size(note, 16, "bold")
            pill = pygame.Rect(r.right - tw - c.px(44), r.y + c.px(12), tw + c.px(28), th + c.px(10))
            col = note_color or UI["warning"]
            c.fill_rect(pill, col, 230, radius=12)
            c.text(note, pill.center, 16, (16, 14, 10), "bold", align="center", valign="middle")


class SaveSlotScene(SlotListScene):
    def __init__(self, app, mode: str, world: Any = None) -> None:  # type: ignore[no-untyped-def]
        if mode not in ("save", "load"):
            raise ValueError(f"unknown mode {mode!r}")
        if mode == "save" and world is None:
            raise ValueError("saving needs the world to save")
        self.mode = mode
        self.world = world
        self.confirm: str | None = None  # a slot waiting for a second Enter to be overwritten
        self._cache: dict[str, tuple[SaveSummary | None, str]] = {}  # slot -> (summary, problem), read once
        self.title = "Save Game" if mode == "save" else "Load Game"
        self.subtitle = ("Choose a slot for this flight. A slot in use asks before it is overwritten."
                         if mode == "save" else "Choose a flight to continue. The current flight is not saved.")
        if mode == "load" and app.scenes.stack and under_title(app):
            self.subtitle = "Choose a flight to continue."
        super().__init__(app, in_game=mode == "save" or not under_title(app))
        latest = app.saves.latest()
        if latest is not None and latest in self.slots():
            self.menu.select_key(latest)  # the flight most likely wanted

    def slots(self) -> tuple[str, ...]:
        return MANUAL_SLOTS if self.mode == "save" else ALL_SLOTS

    def build_items(self) -> list[Item]:
        items = [Item(slot_name(slot), (lambda s=slot: self.choose(s)), key=slot) for slot in self.slots()]
        items.append(Item("Back", self.back, key="back"))
        return items

    def slot_info(self, slot: str) -> tuple[SaveSummary | None, str]:
        if slot not in self._cache:
            self._cache[slot] = (self.app.saves.summary(slot), self.app.saves.problem(slot))
        return self._cache[slot]

    def describe(self, slot: str) -> str:
        """One line about a slot (for tests and the diagnostics)."""
        if self.confirm == slot:
            return "Press Enter again to overwrite"
        summary, problem = self.slot_info(slot)
        if summary is None:
            return "Damaged" if problem else "Empty"
        text = f"{summary.location}  {game_time(summary.game_time)}  {summary.credits} CR  {summary.when}"
        return ("(backup) " + text) if summary.recovered else text

    def choose(self, slot: str) -> None:
        if self.mode == "save":
            self.save(slot)
            return
        summary, problem = self.slot_info(slot)
        if summary is None and not problem:
            self.app.audio.play("ui_error")
            self.flash(f"{slot_name(slot)} is empty")
            return
        error = start_loaded_game(self.app, slot)
        if error:
            self._cache.pop(slot, None)
            self.flash(error[:90], UI["danger"])

    def save(self, slot: str) -> None:
        blocker = self.world.save_blocker()
        if blocker:
            self.app.audio.play("ui_error")
            self.flash(sentence(blocker))
            return
        summary, problem = self.slot_info(slot)
        if (summary is not None or problem) and self.confirm != slot:
            self.confirm = slot
            self.app.audio.play("warning")
            return
        self.confirm = None
        self._cache.pop(slot, None)
        try:
            self.app.saves.save(slot, self.world)
        except SaveError as error:
            log.warning("Save failed: %s", error)
            self.app.audio.play("ui_error")
            self.flash(f"Save failed: {error}"[:90], UI["danger"])
            return
        self.app.audio.play("coin")
        self.flash(f"Saved to {slot_name(slot)}", UI["good"])

    def selection_changed(self) -> None:
        self.confirm = None

    def footer(self) -> list[tuple[str, str]]:
        return [("↑↓", "choose"), ("Enter", "save" if self.mode == "save" else "load"), ("Esc", "back")]

    def draw_card(self, c: Canvas, rect: pygame.Rect, item: Item, selected: bool) -> None:
        slot = item.key
        summary, problem = self.slot_info(slot)
        note = ""
        if self.confirm == slot:
            note = "Enter again to overwrite"
        elif self.mode == "save" and selected and summary is None and not problem:
            note = "Enter to save here"
        self.draw_summary(c, rect, item.label.upper(), summary, problem, selected, note,
                          UI["good"] if note == "Enter to save here" else UI["warning"])


class ImportSavesScene(SlotListScene):
    """Lists the original 2D game's saves; Enter picks one, then a slot here to copy it into."""

    title = "Import 2D Saves"

    def __init__(self, app) -> None:  # type: ignore[no-untyped-def]
        self.legacy_dir = legacy_dir_for(app)
        self.legacy: list[LegacySlot] = scan_legacy(self.legacy_dir)
        self.source: LegacySlot | None = None  # chosen legacy slot: the screen now asks for a target
        self.confirm: str | None = None
        self.imported: list[tuple[str, str]] = []  # (legacy slot, target slot) this visit
        self._targets: dict[str, tuple[SaveSummary | None, str]] = {}  # this edition's slots, read once
        self.subtitle = f"From the original Starbound Horizons: {self.legacy_dir}"
        super().__init__(app, in_game=not under_title(app))

    # Items -------------------------------------------------------------------------------------------
    def build_items(self) -> list[Item]:
        if self.source is None:
            items = [Item(entry.label.title(), (lambda e=entry: self.pick_source(e)), key=entry.slot)
                     for entry in self.legacy]
            items.append(Item("Back", self.back, key="back"))
            return items
        items = [Item(slot_name(slot), (lambda s=slot: self.pick_target(s)), key=slot) for slot in MANUAL_SLOTS]
        items.append(Item("Cancel", self.back, key="back"))
        return items

    def rescan(self) -> None:
        self.legacy = scan_legacy(self.legacy_dir)
        self.refresh_items()

    # Flow ----------------------------------------------------------------------------------------------
    def pick_source(self, entry: LegacySlot) -> None:
        if not entry.readable:
            self.app.audio.play("ui_error")
            self.flash(f"{entry.label.title()} can't be imported: {sentence(entry.problem)}"[:100], UI["danger"])
            return
        self.source = entry
        self.confirm = None
        self._targets = {}
        self.title = "Import Into"
        self.subtitle = (f"Copy {entry.label.title()} ({place_name(entry.summary.location)}) into a slot here. "  # type: ignore[union-attr]
                         "The original stays untouched.")
        self.menu = type(self.menu)(self.build_items())
        target = suggest_slot(self.app.saves, entry.slot)
        if target is not None:
            self.menu.select_key(target)
        else:
            self.flash("Every slot is in use: choose one to overwrite", UI["warning"])

    def pick_target(self, slot: str) -> None:
        assert self.source is not None
        free = slot_is_free(self.app.saves, slot)
        if not free and self.confirm != slot:
            self.confirm = slot
            self.app.audio.play("warning")
            return
        source = self.source
        try:
            import_save(self.legacy_dir, source.slot, self.app.saves, slot, overwrite=not free)
        except SaveError as error:
            log.warning("Import failed: %s", error)
            self.app.audio.play("ui_error")
            self.flash(f"Import failed: {sentence(str(error))}"[:100], UI["danger"])
            self.confirm = None
            return
        self.imported.append((source.slot, slot))
        self.app.audio.play("coin")
        self._leave_target(select=source.slot)
        self.flash(f"Imported {source.label.title()} into {slot_name(slot)}", UI["good"])

    def _leave_target(self, select: str | None = None) -> None:
        self.source = None
        self.confirm = None
        self.title = type(self).title
        self.subtitle = f"From the original Starbound Horizons: {self.legacy_dir}"
        self.rescan()
        if select:
            self.menu.select_key(select)

    def back(self) -> None:
        if self.source is not None:
            self._leave_target(select=self.source.slot)
            return
        self.app.scenes.pop()

    def selection_changed(self) -> None:
        self.confirm = None

    def empty_message(self) -> str:
        return (f"No saves from the original game were found in {self.legacy_dir / 'saves'}. "
                "Start the 2D game with --data-dir, or this one with --legacy-dir, if they live elsewhere.")

    def footer(self) -> list[tuple[str, str]]:
        if self.source is None:
            return [("↑↓", "choose"), ("Enter", "import"), ("Esc", "back")]
        return [("↑↓", "choose"), ("Enter", "copy here"), ("Esc", "cancel")]

    # Drawing ----------------------------------------------------------------------------------------------
    def draw_card(self, c: Canvas, rect: pygame.Rect, item: Item, selected: bool) -> None:
        if self.source is None:
            entry = next(e for e in self.legacy if e.slot == item.key)
            done = [t for s, t in self.imported if s == entry.slot]
            note = f"Imported to {slot_name(done[-1])}" if done else ("Enter to import" if selected and
                                                                        entry.readable else "")
            self.draw_summary(c, rect, f"2D · {entry.label}", entry.summary, entry.problem, selected, note,
                              UI["good"])
            return
        slot = item.key
        saves = self.app.saves
        if slot not in self._targets:
            self._targets[slot] = (saves.summary(slot), saves.problem(slot))
        summary, problem = self._targets[slot]
        if self.confirm == slot:
            note, color = "Enter again to overwrite", UI["warning"]
        elif slot_is_free(saves, slot):
            note, color = ("Free · Enter to copy here" if selected else "Free"), UI["good"]
        else:
            note, color = "In use", UI["text_dim"]
        self.draw_summary(c, rect, item.label.upper(), summary, problem, selected, note, color)
