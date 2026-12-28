"""The Lunar Frontier's screen (missions, sites, Port Selene and its contracts) and its ending.

Opened over the paused flight. Each page is a list; the panel beside it tells about the entry picked. The rules are
in ``sim.sol.frontier``: this only asks and shows."""

from __future__ import annotations

import math
import threading
from dataclasses import replace
from typing import Any

import pygame

from starbound_remastered.content import frontier as content
from starbound_remastered.content.frontier import BASE, MISSIONS, MODULES, SITES
from starbound_remastered.gfx import mathx
from starbound_remastered.gfx.camera import NEAR, FrameView, depth_far
from starbound_remastered.core.scene import Scene
from starbound_remastered.scenes.common import MenuScene, footer_hint
from starbound_remastered.sim.sol import frontier as rules
from starbound_remastered.ui.canvas import Canvas, ease_out
from starbound_remastered.ui.theme import PALETTE, UI
from starbound_remastered.ui.widgets import Item

PAGES = {"": "Lunar Frontier", "missions": "Missions", "sites": "Sites on the Moon", "base": "Port Selene",
         "contracts": "Contracts"}
DAY = 86400.0
Detail = list[tuple[str, str]]  # (text, style: "title" | "body" | "dim" | "good" | "gold")


def survey_site(site_id: str) -> None:
    """Work out a site's ground in the background, so that arriving there is smooth."""
    def run() -> None:
        rules.ground_of(site_id)
        for spot in ("landmark", *SITES[site_id].spots):
            if spot != "landmark" or SITES[site_id].landmark:
                rules.spot_point(site_id, spot)
        if site_id == BASE:
            for module in MODULES:
                rules.spot_point(site_id, module)

    threading.Thread(target=run, name=f"survey-{site_id}", daemon=True).start()


class FrontierScene(MenuScene):
    overlay = True
    panel_width = 1180

    def __init__(self, app, flight, page: str = "") -> None:  # type: ignore[no-untyped-def]
        self.flight = flight
        self.world = flight.world
        self.frontier = flight.world.frontier
        self.page = page if self.frontier.active else ""
        self._entry = self.page  # where the screen was opened: back closes it there
        self._track: list | None = None
        self._confirm_drop = False
        super().__init__(app)

    @property
    def session(self):  # type: ignore[no-untyped-def]
        return self.world.sol

    @property  # type: ignore[override]
    def title(self) -> str:  # type: ignore[override]
        return PAGES[self.page]

    @property  # type: ignore[override]
    def subtitle(self) -> str:  # type: ignore[override]
        f = self.frontier
        if not f.active:
            return "The Selene Programme is hiring pilots"
        built = f"{len(f.built)}/{len(MODULES)} modules"
        return f"{self.world.credits:,} CR   ·   {f.materials} materials   ·   {built}   ·   crew {f.crew}"

    # Pages -------------------------------------------------------------------------------------------------
    def open(self, page: str) -> None:
        self.page = page
        self._entry = self._entry if page else ""
        self._confirm_drop = False
        self.menu.index = self.menu.scroll = 0
        self.menu.items = []
        self.refresh_items()

    def back(self) -> None:
        if self.page != self._entry:
            self.open("")
            self.app.audio.play("ui_back")
        else:
            self.app.scenes.pop()

    def handle_action(self, action: str) -> None:
        if action == "frontier":
            self.app.scenes.pop()
            return
        super().handle_action(action)

    def build_items(self) -> list[Item]:
        if not self.frontier.active:
            return [Item("Join the programme", self.join, key="join"), Item("Not now", self.app.scenes.pop, key="no")]
        return {"": self._main, "missions": self._missions, "sites": self._sites, "base": self._base,
                "contracts": self._contracts}[self.page]()

    def join(self) -> None:
        self.frontier.join()
        self.app.audio.play("fanfare")
        self.open("")

    # The front page ----------------------------------------------------------------------------------------
    def _main(self) -> list[Item]:
        f = self.frontier
        items = []
        step = f.current_step
        if step is not None:
            goal = f.goal()[0] or (step.body if step.kind == "orbit" else "")
            if goal and not (goal in SITES and f.site_here(self.session) == goal) \
                    and not (step.kind == "orbit" and f.count_live(self.session, step)):
                name = SITES[goal].name if goal in SITES else f"{goal.title()} orbit"
                items.append(Item(f"Set course: {name}", lambda: self.course(goal), key="course"))
        items += [Item("Missions", lambda: self.open("missions"), key="missions",
                       value=lambda: "All done" if f.finished else f"{f.mission + 1} of {len(MISSIONS)}"),
                  Item("Sites on the Moon", lambda: self.open("sites"), key="sites",
                       value=lambda: f"{len(f.visited)} of {len(content.HERITAGE)} historic sites seen"),
                  Item("Port Selene", lambda: self.open("base"), key="base",
                       value=lambda: "Waiting to be assembled" if f.ordered else ""),
                  Item("Contracts", lambda: self.open("contracts"), key="contracts",
                       value=lambda: "Under way" if f.contract else "" if "habitat" in f.built else "Needs a habitat")]
        if self.session.landed is not None and self.session.landed.body == "moon":
            items.append(Item("Wait for daylight", self.wait_for_day, key="wait", value=self._until_day))
        items.append(Item("Close", self.app.scenes.pop, key="close"))
        return items

    def _direction(self) -> tuple[float, float, float]:
        rel = self.session.landed.rel
        n = math.sqrt(sum(v * v for v in rel))
        return tuple(v / n for v in rel)  # type: ignore[return-value]

    def _day_in(self, direction) -> float:  # type: ignore[no-untyped-def]
        if self._track is None:
            self._track = rules.sun_track(self.session)
        return rules.daylight_in(self.session, direction, self._track)

    def _until_day(self) -> str:
        left = self._day_in(self._direction())
        return "The Sun is up" if left <= 0 else f"In {left / DAY:.1f} days"

    def wait_for_day(self) -> None:
        left = self._day_in(self._direction())
        if left <= 0:
            self.flash("The Sun is up already")
            return
        reason = self.session.wait(self.world, left)
        if reason:
            self.refuse(reason)
            return
        self._track = None
        self.flash(f"{left / DAY:.1f} days later: morning", UI["good"])

    def course(self, place: str) -> None:
        reason = self.flight.set_course(place)
        if reason:
            self.refuse(reason)
            return
        if place in SITES:
            survey_site(place)
        self.app.scenes.pop()

    def refuse(self, reason: str) -> None:
        self.app.audio.play("ui_error")
        self.flash(reason[:1] + reason[1:].lower() if reason.isupper() else reason)

    # Missions ----------------------------------------------------------------------------------------------
    def _missions(self) -> list[Item]:
        f = self.frontier
        items = []
        for i, m in enumerate(MISSIONS):
            state = "Done" if i < f.mission else "Now" if i == f.mission else ""
            name = m.name if i <= f.mission else "..."
            items.append(Item(f"{i + 1}. {name}", key=m.id, value=lambda state=state: state,
                              color=PALETTE["gold"] if i == f.mission else UI["text"] if i < f.mission
                              else UI["text_dim"]))
        return items

    # Sites -------------------------------------------------------------------------------------------------
    def _sites(self) -> list[Item]:
        goal = self.frontier.goal()[0]
        return [Item(s.name, (lambda s=s: self.course(s.id)), key=s.id,
                     value=lambda s=s: self._site_state(s.id),
                     color=PALETTE["gold"] if s.id == goal else None) for s in SITES.values()]

    def _site_state(self, site_id: str) -> str:
        site = SITES[site_id]
        left = self._day_in(rules.direction(site.lat, site.lon))
        day = "Day" if left <= 0 else f"Day in {left / DAY:.0f} d" if left >= DAY else "Dawn"
        return f"{'Seen · ' if site_id in self.frontier.visited else ''}{day}"

    # The base ----------------------------------------------------------------------------------------------
    def _base(self) -> list[Item]:
        f, world, session = self.frontier, self.world, self.session
        items = []
        here = f.at_base(session)
        if "habitat" in f.built:
            if here:
                cost = f.service_cost()
                items.append(Item("Refuel and repair the ship", self.service, key="service",
                                  value=lambda: "Free" if not cost else f"{cost} CR"))
                units, value = f.sell_value(world)
                items.append(Item("Sell the hold's resources", self.sell, key="sell", enabled=lambda: units > 0,
                                  value=lambda: f"{units} units · {value:,} CR" if units else "Hold empty"))
                items.append(Item("Collect the base's earnings", self.collect, key="collect",
                                  enabled=lambda: f.store >= 1.0, value=lambda: f"{int(f.store):,} CR"))
            elif session.eva is None:
                items.append(Item("Set course: Port Selene", lambda: self.course(BASE), key="course"))
            suit = content.SUITS[min(f.suit + 1, len(content.SUITS) - 1)]
            items.append(Item(f"Suit: {suit[0]}", self.buy_suit, key="suit",
                              value=lambda: self._state(f.suit_status(world, session)) or f"{suit[2]:,} CR"))
        for m in MODULES.values():
            items.append(Item(m.name, (lambda m=m: self.order(m.id)), key=m.id, value=lambda m=m: self._module_state(m.id),
                              color=UI["good"] if m.id in f.built else None))
        return items

    @staticmethod
    def _state(reason: str) -> str:
        words = reason[:1] + reason[1:].lower()
        return words.replace(" cr", " CR").replace("port selene", "Port Selene")

    def _module_state(self, module_id: str) -> str:
        reason = self.frontier.order_status(self.world, module_id)
        if reason:
            return self._state(reason)
        credits, materials = self.frontier.cost(module_id)
        return f"{credits:,} CR + {materials} materials" if credits or materials else "Paid by the programme"

    def order(self, module_id: str) -> None:
        reason = self.frontier.order(self.world, module_id)
        if reason:
            self.refuse(self._state(reason))
            return
        self.app.audio.play("ui_select")
        survey_site(BASE)
        self.refresh_items()
        self.flash("Dropped at Port Selene: go out and assemble it", UI["good"])

    def service(self) -> None:
        reason = self.frontier.service(self.world, self.session)
        if reason:
            self.refuse(reason)
        else:
            self.app.audio.play("repair")
            self.flash("Fuelled, aired and repaired", UI["good"])

    def sell(self) -> None:
        value = self.frontier.sell(self.world, self.session)
        self.flash(f"Sold for {value:,} CR", UI["good"])
        self.refresh_items()

    def collect(self) -> None:
        value = self.frontier.collect(self.world, self.session)
        self.flash(f"Collected {value:,} CR", UI["good"])
        self.refresh_items()

    def buy_suit(self) -> None:
        reason = self.frontier.buy_suit(self.world, self.session)
        if reason:
            self.refuse(self._state(reason))
            return
        self.flash(f"{content.SUITS[self.frontier.suit][0]}: yours from the next walk", UI["good"])
        self.refresh_items()

    # Contracts ---------------------------------------------------------------------------------------------
    def _offers(self):  # type: ignore[no-untyped-def]
        return self.frontier.offers(self.world.seed)

    def _contracts(self) -> list[Item]:
        f = self.frontier
        if f.contract is not None:
            label = "Really give it up?" if self._confirm_drop else "Give the contract up"
            return [Item(f.contract.name, key="current", value=lambda: "Under way", color=PALETTE["gold"]),
                    Item(label, self.drop, key="drop"), Item("Back", lambda: self.open(""), key="back")]
        items = [Item(m.name, (lambda m=m: self.take(m)), key=m.id, value=lambda m=m: f"{f.pay(m):,} CR")
                 for m in self._offers()]
        return [*items, Item("Back", lambda: self.open(""), key="back")]

    def take(self, mission) -> None:  # type: ignore[no-untyped-def]
        reason = self.frontier.take(mission)
        if reason:
            self.refuse(reason)
            return
        self.app.audio.play("ui_select")
        self.open("")
        self.flash("Contract taken", UI["good"])

    def drop(self) -> None:
        if not self._confirm_drop:
            self._confirm_drop = True
            self.refresh_items()
            return
        self.frontier.drop()
        self.open("contracts")

    # The panel beside the list -------------------------------------------------------------------------------
    def details(self) -> Detail:
        f = self.frontier
        key = self.menu.current.key if self.menu.current else ""
        if not f.active:
            return [("A base on the Moon", "title"),
                    ("Thirteen missions: walk among the Apollo landers, find ice in a crater that has never seen the "
                     "Sun, answer a distress call, and build the first town on another world.", "body"),
                    ("Your ship, credits and progress stay as they are.", "dim")]
        if self.page == "missions":
            i = next((k for k, m in enumerate(MISSIONS) if m.id == key), f.mission)
            if i > f.mission:
                return [("Not yet", "title"), ("Finish the mission before it first.", "body")]
            return self._mission_detail(MISSIONS[i], f.step if i == f.mission else 99)
        if self.page == "sites" and key in SITES:
            s = SITES[key]
            lat = f"{abs(s.lat):.2f}° {'N' if s.lat >= 0 else 'S'}"
            lon = f"{abs(s.lon):.2f}° {'E' if s.lon >= 0 else 'W'}"
            out: Detail = [(s.name, "title"), (f"{lat}   {lon}   ·   {s.geology}", "dim"), (s.text, "body")]
            if s.landmark_name:
                out.append((s.landmark_name, "gold"))
            if s.heritage and key in f.visited:
                out.append((s.heritage, "body"))
            elif s.heritage:
                out.append(("Walk up to it to add it to your journal.", "dim"))
            return [*out, ("Confirm to fly there: the ship lands itself.", "dim")]
        if self.page == "base" and key in MODULES:
            m = MODULES[key]
            out = [(m.name, "title"), (m.text, "body")]
            if m.income:
                out.append((f"Earns {m.income:,} CR a day", "good"))
            if m.crew:
                out.append((f"Houses {m.crew}", "good"))
            if key in f.ordered:
                out.append(("Its crate is at Port Selene. Walk up to it and hold still beside it while you work.", "gold"))
            return out
        if self.page == "base" and key == "suit":
            i = min(f.suit + 1, len(content.SUITS) - 1)
            name, factor, _ = content.SUITS[i]
            return [(name, "title"), (f"Carries {factor:g}× the oxygen and battery of a standard suit.", "body"),
                    (f"You wear: {content.SUITS[f.suit][0]}", "dim")]
        if self.page == "base":
            income = sum(MODULES[m].income for m in f.built)
            return [("Port Selene", "title"), (SITES[BASE].text, "body"),
                    (f"Earns {income:,} CR a day", "good") if income else ("It earns nothing yet.", "dim"),
                    ("Step out near the habitat's door to refill your suit.", "dim")]
        if self.page == "contracts":
            if f.contract is not None:
                return self._mission_detail(f.contract, f.contract_step)
            m = next((m for m in self._offers() if m.id == key), None)
            if m is not None:
                return self._mission_detail(m, -1)
            return [("Contracts", "title"),
                    ("Work for others on the Moon: surveys, supplies, rescues and tours. The board changes after each."
                     if "habitat" in f.built else "Build the habitat first: nobody hires a pilot with no address.",
                     "body")]
        mission = f.current
        if mission is None:
            return [("Port Selene is yours", "title"),
                    ("The missions are done. The board always has contracts, and there may be ground left to build on "
                     "and old footprints left to find.", "body"),
                    (f"{f.contracts_done} contracts done", "dim")]
        return self._mission_detail(mission, f.contract_step if f.contract else f.step)

    def _mission_detail(self, mission, at: int) -> Detail:  # type: ignore[no-untyped-def]
        out: Detail = [(mission.name, "title"), (mission.text, "body")]
        for i, step in enumerate(mission.steps):
            mark, style = ("✓", "dim") if i < at else ("›", "gold") if i == at else ("·", "body")
            out.append((f"{mark}  {step.text}", style))
        pay = f"Pays {self.frontier.pay(mission):,} CR"
        if mission.materials:
            pay += f" and {mission.materials} materials"
        return [*out, (pay, "good")]

    # Drawing -------------------------------------------------------------------------------------------------
    def panel_rect(self, c: Canvas) -> pygame.Rect:
        w = min(c.px(self.panel_width), c.width - c.px(40))
        h = min(c.px(680), c.height - c.px(80))
        return pygame.Rect(c.width // 2 - w // 2, c.height // 2 - h // 2, w, h)

    def draw_panel(self, c: Canvas) -> pygame.Rect:
        rect = self.panel_rect(c).move(0, round((1 - ease_out(self.time / 0.25)) * c.px(30)))
        c.panel(rect, alpha=215, accent=PALETTE["gold"], glow=True)
        x = rect.x + c.px(36)
        c.text(self.title, (x, rect.y + c.px(26)), 34, UI["text_bright"], "display")
        c.text(self.subtitle, (x, rect.y + c.px(76)), 16, UI["text_dim"], "body")
        split = rect.x + round(rect.width * 0.56)
        body = pygame.Rect(rect.x + c.px(16), rect.y + c.px(116), split - rect.x - c.px(44), rect.height - c.px(146))
        self.menu.draw(c, body, row_height=44, size=20, value_width=0.52, time=self.time)
        side = pygame.Rect(split, rect.y + c.px(116), rect.right - split - c.px(28), rect.height - c.px(146))
        c.fill_rect(side, (8, 12, 20), 120, radius=10)
        y = side.y + c.px(18)
        for text, style in self.details():
            size, colour, weight = {"title": (24, UI["text_bright"], "display"), "body": (17, UI["text"], "body"),
                                    "dim": (15, UI["text_dim"], "body"), "good": (17, UI["good"], "medium"),
                                    "gold": (17, PALETTE["gold"], "medium")}[style]
            for line in c.wrap(text, side.width - c.px(40), size):
                if y > side.bottom - c.px(24):
                    break
                c.text(line, (side.x + c.px(20), y), size, colour, weight)
                y += c.px(size * 1.38)
            y += c.px(9)
        from starbound_remastered.scenes.station import key_name

        footer_hint(c, [(key_name(self.app, "ui_confirm", "ENTER"), "Choose"), (key_name(self.app, "ui_back", "ESC"),
                                                                                "Back")])
        return rect


# The ending ---------------------------------------------------------------------------------------------------
SHOTS = 7.0  # seconds a caption is shown
FADE = 1.2


class FrontierEndingScene(Scene):
    """After the last mission: the camera goes round Port Selene while the story is told, then the flight goes on."""

    overlay = True

    def __init__(self, app, flight) -> None:  # type: ignore[no-untyped-def]
        super().__init__(app)
        self.flight = flight
        self.time = 0.0
        f, world = flight.world.frontier, flight.world
        sites = f"{len(f.visited)} of {len(content.HERITAGE)} historic sites visited"
        self.captions = (
            ("PORT SELENE", "The first town on another world"),
            ("", "It began with one ship, one pilot and a cold crater."),
            ("", "They found water where the Sun never shines, and a voice nobody else heard."),
            ("", f"Tonight {f.crew} people sleep under the soil of the Moon."),
            ("", "On the far side a dish listens to a sky with no people in it. On the near side, somebody waters an "
                 "orange tree."),
            ("THE LUNAR FRONTIER", f"{len(f.built)} modules built   ·   {sites}   ·   {world.credits:,} CR"),
            ("", "The lights stay on. There is always more to do."),
        )

    def on_enter(self) -> None:
        self.flight.photo = self
        self.app.audio.play("fanfare")

    def on_exit(self) -> None:
        self.flight.photo = None

    @property
    def length(self) -> float:
        return SHOTS * len(self.captions)

    def handle_action(self, action: str) -> None:
        if action in ("ui_back", "pause"):
            self.app.scenes.pop()
        elif action in ("ui_confirm", "interact"):
            self.time = (math.floor(self.time / SHOTS) + 1) * SHOTS
            self._end()

    def update(self, dt: float) -> None:
        self.time += dt
        self._end()

    def _end(self) -> None:
        if self.time >= self.length and self.app.scenes.top is self:
            self.app.scenes.pop()

    # The camera -----------------------------------------------------------------------------------------------
    def view(self, base: FrameView, alpha: float = 1.0) -> FrameView:
        """Round the base's middle, rising as it goes, the ground always below."""
        from starbound_remastered.gfx.moonview import body_frame
        import numpy as np

        session = self.flight.session
        t, ship_pos, _, places = session.render_state(alpha)
        rot, frame_body = body_frame("moon", places, t, ship_pos)
        pad = np.asarray(rules.ground_of(BASE))
        up_b = pad / np.linalg.norm(pad)
        east = np.cross((0.0, 0.0, 1.0), up_b)
        east /= np.linalg.norm(east)
        north = np.cross(up_b, east)
        k = self.time / self.length
        a = 0.6 + 1.7 * k
        reach, rise = 165.0 + 75.0 * k, 20.0 + 85.0 * k * k
        eye_b = pad + (north * math.cos(a) + east * math.sin(a)) * reach + up_b * rise
        n = float(np.linalg.norm(eye_b))
        ground = float(np.linalg.norm(rules.ground(tuple(float(v) / n for v in eye_b))))
        eye_b *= max(n, ground + 12.0) / n
        aim_b = pad + up_b * (8.0 + 20.0 * k)
        eye, aim = rot @ (eye_b - frame_body), rot @ (aim_b - frame_body)
        up = tuple(float(v) for v in rot @ up_b)
        fov = math.radians(46.0)
        view = mathx.look_at(tuple(float(v) for v in eye), tuple(float(v) for v in aim), up)  # type: ignore[arg-type]
        far = depth_far()
        proj = mathx.perspective(fov, base.size[0] / max(1, base.size[1]), NEAR, far)
        return replace(base, eye=tuple(float(v) for v in eye), view=view, proj=proj,  # type: ignore[arg-type]
                       view_proj=mathx.mul(proj, view), right=(view[0], view[4], view[8]),
                       up=(view[1], view[5], view[9]), forward=(-view[2], -view[6], -view[10]), fov=fov, near=NEAR,
                       far=far)

    def render(self, frame: Any, alpha: float) -> None:
        c = frame.ui
        bar = c.px(84)
        c.fill_rect(pygame.Rect(0, 0, c.width, bar), (0, 0, 0), 255)
        c.fill_rect(pygame.Rect(0, c.height - bar, c.width, bar), (0, 0, 0), 255)
        i = min(len(self.captions) - 1, int(self.time / SHOTS))
        at = self.time - i * SHOTS
        shade = int(255 * max(0.0, min(1.0, at / FADE, (SHOTS - at) / FADE)))
        title, text = self.captions[i]
        y = c.height - bar - c.px(150)
        if title:
            c.text(title, (c.width // 2, y), 54, PALETTE["gold"], "display", align="center", shadow=True, alpha=shade)
        for j, line in enumerate(c.wrap(text, c.px(1000), 24)):
            c.text(line, (c.width // 2, y + c.px(74) + j * c.px(32)), 24, UI["text_bright"], "medium", align="center",
                   shadow=True, alpha=shade)
        cover = max(0.0, 1.0 - self.time / 1.5, 1.0 - (self.length - self.time) / 1.5)
        if cover > 0:
            c.fill_rect(pygame.Rect(0, 0, c.width, c.height), (0, 0, 0), int(255 * min(1.0, cover)))


__all__ = ["FrontierEndingScene", "FrontierScene", "PAGES", "survey_site"]
