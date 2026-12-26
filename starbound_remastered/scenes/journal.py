"""The journal screen (SH-016): active and finished missions, side quests, the story so far, and every
discovery by category.

Opened with J in flight, over the paused (blurred) flight view. Left/right switch pages, up/down
pick an entry, Esc or J closes. The mouse picks tabs and entries; the wheel scrolls.
It is read-only: missions are accepted, turned in and abandoned at stations.
"""

from __future__ import annotations

from typing import Any

import pygame

from starbound_remastered.core.scene import Scene
from starbound_remastered.sim.journal import CATEGORIES, CATEGORY_LABELS
from starbound_remastered.ui.canvas import Canvas, ease_out
from starbound_remastered.ui.theme import UI, Color

PAGES: tuple[str, ...] = ("missions", "side", "story", "milestones", *CATEGORIES)
PAGE_TITLES = {"missions": "MISSIONS", "side": "SIDE QUESTS", "story": "STORY", "milestones": "MILESTONES", **CATEGORY_LABELS}
ROW_HEIGHT = 46  # design px


Detail = list[tuple[str, Color, str]]  # (text, colour, style: "title" | "body" | "small" | "gap")


class JournalScene(Scene):
    overlay = True  # the paused flight shows underneath, blurred
    ui_sounds = True

    def __init__(self, app, gameplay) -> None:  # type: ignore[no-untyped-def]
        super().__init__(app)
        self.gameplay = gameplay
        self.world = gameplay.world
        self.page = 0
        self.index = 0
        self.time = 0.0
        self._list_top = 0
        self._tab_rects: list[tuple[int, pygame.Rect]] = []
        self._row_rects: list[tuple[int, pygame.Rect]] = []
        self._list_rect: pygame.Rect | None = None

    # Content ----------------------------------------------------------------------------------------
    def rows(self) -> list[tuple[str, Color, Detail]]:
        """(list label, colour, detail lines) for the current page."""
        page = PAGES[self.page]
        world = self.world
        if page == "missions":
            rows: list[tuple[str, Color, Detail]] = []
            for m in world.missions.active:
                detail: Detail = [(m.title, UI["title"], "title"), (f"From {m.giver_name}", UI["text_dim"], "body"),
                                  (f"Reward {m.reward} CR", UI["good"], "body"), ("", UI["text"], "gap"),
                                  ("NEXT", UI["accent"], "small"), (m.objective, UI["highlight"], "body"),
                                  ("", UI["text"], "gap"), (m.description, UI["text"], "body")]
                rows.append((f"> {m.title}", UI["highlight"], detail))
            for m in reversed(world.missions.history):
                detail = [(m.title, UI["title"], "title"), (f"From {m.giver_name}", UI["text_dim"], "body"),
                          (f"Paid {m.reward} CR", UI["good"], "body"),
                          (f"Done at {_clock(m.completed_at)}", UI["text_dim"], "body")]
                rows.append((f"  {m.title}", UI["text_dim"], detail))
            return rows
        if page == "side":
            return self._side_rows()
        if page == "story":
            return self._story_rows()
        if page == "milestones":
            return self._milestone_rows()
        entries = sorted(world.journal.by_category(page), key=lambda e: -e.time)
        return [(e.name, UI["text"] if e.sold else UI["highlight"],
                 [(e.name, UI["title"], "title"), (e.detail, UI["text"], "body"), ("", UI["text"], "gap"),
                  (e.location, UI["text_dim"], "body"), (f"Found at {_clock(e.time)}", UI["text_dim"], "body"),
                  ("", UI["text"], "gap"),
                  (f"Data sold ({e.value} CR)" if e.sold else f"Data worth {e.value} CR",
                   UI["text_dim"] if e.sold else UI["good"], "body")])
                for e in entries]

    def _side_rows(self) -> list[tuple[str, Color, Detail]]:
        from starbound_remastered.content.sidequests import quest
        from starbound_remastered.ui.theme import PALETTE

        world = self.world
        rows: list[tuple[str, Color, Detail]] = []
        for q in world.sidequests.active:
            d = q.definition
            detail: Detail = [(d.title, UI["title"], "title"), (d.giver.name, PALETTE.get(d.giver.color, UI["accent"]),
                                                                "body"),
                              (f"Turn in at {q.giver_name}", UI["text_dim"], "body"),
                              (f"Reward {q.reward} CR", UI["good"], "body"), ("", UI["text"], "gap"),
                              ("NEXT", UI["accent"], "small"),
                              (q.objective(world) or "Under way", PALETTE["teal"], "body"),
                              ("", UI["text"], "gap"), (d.summary, UI["text"], "body")]
            rows.append((f"> {d.title}", PALETTE["teal"], detail))
        for h in reversed(world.sidequests.history):
            try:
                summary = quest(h["id"]).summary
            except KeyError:
                summary = ""
            rows.append((f"  {h['title']}", UI["text_dim"],
                         [(h["title"], UI["title"], "title"), (f"Paid {h['reward']} CR", UI["good"], "body"),
                          ("", UI["text"], "gap"), (summary, UI["text"], "body")]))
        return rows

    def _story_rows(self) -> list[tuple[str, Color, Detail]]:
        """Every chapter reached so far, newest first; later ones stay hidden."""
        from starbound_remastered.content.story import CHAPTERS
        from starbound_remastered.ui.theme import PALETTE

        story = self.world.story
        rows: list[tuple[str, Color, Detail]] = []
        for chapter in reversed(CHAPTERS[:min(len(CHAPTERS), story.chapter + 1)]):
            done = chapter.number in story.completed
            current = not done and chapter.number == story.chapter + 1
            if current and not story.started:
                detail: Detail = [(f"Chapter {chapter.number}", UI["text_dim"], "small"),
                                  ("Coming soon", UI["title"], "title"),
                                  ("The next chapter opens after a little free flight.", UI["text"], "body")]
                rows.append((f"  {chapter.number}. ...", UI["text_dim"], detail))
                continue
            detail = [(f"Chapter {chapter.number}", PALETTE["gold"], "small"), (chapter.title, UI["title"], "title"),
                      (chapter.summary, UI["text"], "body"), ("", UI["text"], "gap")]
            if current:
                detail += [("NOW", UI["accent"], "small"),
                           (story.objective(self.world) or "Under way", PALETTE["gold"], "body")]
            else:
                detail.append((f"Complete · {chapter.reward} CR", UI["good"], "body"))
            rows.append((f"{'>' if current else ' '} {chapter.number}. {chapter.title}",
                         PALETTE["gold"] if current else UI["text"], detail))
        return rows

    def _milestone_rows(self) -> list[tuple[str, Color, Detail]]:
        """The nearest to being reached first, then those reached, newest first."""
        from starbound_remastered.content.milestones import MILESTONES
        from starbound_remastered.content.paints import PAINTS
        from starbound_remastered.ui.theme import PALETTE

        log = self.world.milestones
        progress = {m.id: log.progress(self.world, m) for m in MILESTONES}
        rows: list[tuple[str, Color, Detail]] = []
        for m in sorted(MILESTONES, key=lambda m: (m.id in log.done, -log.done.get(m.id, progress[m.id] / m.goal))):
            done = m.id in log.done
            detail: Detail = [(m.name, UI["title"], "title"), (m.text, UI["text"], "body"), ("", UI["text"], "gap"),
                              (f"Reached at {_clock(log.done[m.id])}" if done else f"{progress[m.id]:,} of {m.goal:,}",
                               UI["good"] if done else UI["highlight"], "body"),
                              (f"{'Paid' if done else 'Pays'} {m.credits:,} CR", UI["text_dim"] if done else UI["good"], "body")]
            if m.paint:
                detail.append((f"Ship paint: {PAINTS[m.paint].name} (any station's paint shop)", PALETTE["gold"], "body"))
            label = m.name if done or m.goal == 1 else f"{m.name}   {progress[m.id]:,} / {m.goal:,}"
            rows.append((f"{'  ' if done else '> '}{label}", UI["text_dim"] if done else UI["text"], detail))
        return rows

    def count(self, page: str) -> int:
        if page == "missions":
            return len(self.world.missions.active)
        if page == "side":
            return len(self.world.sidequests.active)
        if page == "story":
            return len(self.world.story.completed)
        if page == "milestones":
            return len(self.world.milestones.done)
        return len(self.world.journal.by_category(page))

    # Input ------------------------------------------------------------------------------------------
    def handle_action(self, action: str) -> None:
        if action in ("ui_back", "journal"):
            self.app.scenes.pop()
            return
        count = len(self.rows())
        if action == "ui_left":
            self.page, self.index = (self.page - 1) % len(PAGES), 0
        elif action == "ui_right":
            self.page, self.index = (self.page + 1) % len(PAGES), 0
        elif action == "ui_up" and count:
            self.index = (self.index - 1) % count
        elif action == "ui_down" and count:
            self.index = (self.index + 1) % count

    def select_page(self, page: int) -> None:
        if page != self.page:
            self.page, self.index = page, 0
            self.app.audio.play("ui_move")

    def handle_mouse(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 3:
            self.app.scenes.pop()
            return True
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for page, rect in self._tab_rects:
                if rect.collidepoint(event.pos):
                    self.select_page(page)
                    return True
            for index, rect in self._row_rects:
                if rect.collidepoint(event.pos):
                    if index != self.index:
                        self.index = index
                        self.app.audio.play("ui_move")
                    return True
        if event.type == pygame.MOUSEWHEEL:
            count = len(self.rows())
            if count:
                self.index = max(0, min(count - 1, self.index - event.y))
            return True
        return False

    def update(self, dt: float) -> None:
        self.time += dt

    # Rendering --------------------------------------------------------------------------------------
    def render(self, frame: Any, alpha: float) -> None:
        c = frame.ui
        frame.window.blur = max(frame.window.blur, 0.85)
        c.dim(80)
        w, h = min(c.width - c.px(120), c.px(1560)), min(c.height - c.px(110), c.px(900))
        t = ease_out(self.time / 0.25)
        rect = pygame.Rect(c.width // 2 - w // 2, c.height // 2 - h // 2 + round((1 - t) * c.px(30)), w, h)
        c.panel(rect, alpha=210, glow=True)
        x = rect.x + c.px(40)
        c.text("Journal", (x, rect.y + c.px(28)), 36, UI["text_bright"], "display")
        self._draw_tabs(c, rect, x, rect.y + c.px(92))
        body = pygame.Rect(x, rect.y + c.px(156), rect.width - c.px(80), rect.height - c.px(156) - c.px(84))
        self._draw_body(c, body)
        journal, log = self.world.journal, self.world.missions
        summary = (f"Discoveries {len(journal.entries)}   ·   Unsold data {journal.unsold_value} CR   ·   "
                   f"Missions done {log.completed}   ·   Earned {log.earned} CR")
        c.text(summary, (rect.centerx, rect.bottom - c.px(56)), 17, UI["text"], "medium", align="center")
        from starbound_remastered.scenes.common import footer_hint

        footer_hint(c, [("←→", "Page"), ("↑↓", "Select"), ("Esc", "Close")], rect.bottom + c.px(14)
                    if rect.bottom + c.px(50) < c.height else None)

    def _draw_tabs(self, c: Canvas, rect: pygame.Rect, x: int, y: int) -> None:
        self._tab_rects = []
        for i, page in enumerate(PAGES):
            label = f"{PAGE_TITLES[page].title()}"
            count = str(self.count(page))
            tw, th = c.text_size(label, 18, "medium")
            cw = c.text_size(count, 14, "bold")[0]
            tab = pygame.Rect(x, y, tw + cw + c.px(52), th + c.px(18))
            on = i == self.page
            if on:
                c.fill_rect(tab, UI["highlight"], 46, radius=tab.height / 2 / max(c.scale, 1e-3))
                pygame.draw.rect(c.surface, UI["highlight"], tab, max(1, c.px(1)), border_radius=tab.height // 2)
            c.text(label, (tab.x + c.px(18), tab.centery), 18, UI["text_bright"] if on else UI["text_dim"], "medium",
                   valign="middle")
            badge = pygame.Rect(tab.right - cw - c.px(26), tab.centery - c.px(11), cw + c.px(14), c.px(22))
            c.fill_rect(badge, UI["accent"] if on else UI["panel_light"], 230, radius=11)
            c.text(count, badge.center, 14, UI["background"] if on else UI["text"], "bold", align="center",
                   valign="middle")
            self._tab_rects.append((i, tab))
            x = tab.right + c.px(10)

    def _draw_body(self, c: Canvas, body: pygame.Rect) -> None:
        rows = self.rows()
        self._row_rects = []
        list_w = round(body.width * 0.42)
        list_rect = pygame.Rect(body.x, body.y, list_w, body.height)
        self._list_rect = list_rect
        if not rows:
            empty = {"missions": "No missions yet — take one at a station",
                     "side": "No side quests yet — station contacts and hails offer them",
                     "story": "The story hasn't begun"}.get(PAGES[self.page], "Nothing yet")
            c.text(empty, (list_rect.x + c.px(8), list_rect.y + c.px(10)), 20, UI["text_dim"], "medium")
            return
        self.index = min(self.index, len(rows) - 1)
        rh = c.px(ROW_HEIGHT)
        visible = max(1, list_rect.height // rh)
        top = max(0, min(self.index - visible // 2, len(rows) - visible))
        self._list_top = top
        for i, (label, color, _) in enumerate(rows[top:top + visible]):
            r = pygame.Rect(list_rect.x, list_rect.y + i * rh, list_rect.width, rh - c.px(6))
            if top + i == self.index:
                c.gradient_h(r, UI["highlight"], 70, 8)
                pygame.draw.rect(c.surface, UI["highlight"], (r.x, r.y, c.px(4), r.height))
            active = label.startswith("> ")
            text = label[2:] if label.startswith(("> ", "  ")) else label
            if active:
                c.circle((r.x + c.px(22), r.centery), c.px(5), UI["accent"])
            c.text(text, (r.x + c.px(40), r.centery), 19, UI["text_bright"] if top + i == self.index else color,
                   "medium", valign="middle", max_width=r.width - c.px(52))
            self._row_rects.append((top + i, r))
        if len(rows) > visible:
            c.text(f"{self.index + 1} / {len(rows)}", (list_rect.right, list_rect.bottom + c.px(2)), 14,
                   UI["text_dim"], align="right")
            track = pygame.Rect(list_rect.right + c.px(8), list_rect.y, c.px(4), list_rect.height)
            c.fill_rect(track, (255, 255, 255), 30, radius=2)
            c.fill_rect(pygame.Rect(track.x, track.y + round(track.height * top / len(rows)), track.width,
                                    max(c.px(20), round(track.height * visible / len(rows)))), UI["highlight"], 200,
                        radius=2)
        # Detail pane.
        dx = list_rect.right + c.px(40)
        pane = pygame.Rect(dx, body.y, body.right - dx, body.height)
        c.fill_rect(pane, UI["panel_light"], 90, radius=10)
        x, y, w = pane.x + c.px(28), pane.y + c.px(24), pane.width - c.px(56)
        for text, color, style in rows[self.index][2]:
            if style == "gap":
                y += c.px(14)
                continue
            if style == "title":
                for line in c.wrap(text, w, 28, "display"):
                    c.text(line, (x, y), 28, color, "display")
                    y += c.px(40)
                y += c.px(4)
                continue
            size, weight = (13, "bold") if style == "small" else (18, "body")
            for line in c.wrap(text, w, size, weight):
                if y > pane.bottom - c.px(30):
                    return
                c.text(line, (x, y), size, color, weight)
                y += c.px(28 if style == "body" else 22)


def _clock(seconds: float) -> str:
    total = int(seconds)
    return f"{total // 3600:02d}:{total // 60 % 60:02d}:{total % 60:02d}"
