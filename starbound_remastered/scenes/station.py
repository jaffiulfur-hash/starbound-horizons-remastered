"""Docking, the station screen and undocking (SH-011), in the hangar.

Docking fades the flight view to black and opens the station screen: the ship parked in a live 3D
hangar bay (``gfx.hangar``) with frosted service panels over it. Flight is paused while docked. Five
tabs (Left/Right switch, or click them):

* **Services:** refuel (including the reserve tank), hull repair, oxygen and power, each topped up
  as far as your credits allow; sell exploration data; open the inventory; undock.
* **Market:** resources this station trades. Enter buys one and X sells one; hold either to repeat.
  The top row sells every resource it buys.
* **Shipyard:** equipment sold here, plus spare parts in your hold that you can sell back.
* **Upgrades:** the next tier of each upgrade track, for credits and materials.
* **Missions:** your active missions (Enter turns one in, X abandons it after a second press), then
  this station's board (Enter accepts).
* **Side Quests:** your side quests (X abandons one after a second press), then the station's contacts
  and the side quests they offer (Enter accepts; the quest's cinematic plays when you undock).

I opens the inventory to refit, and Esc undocks. The mouse works too: hover to select, click to do
the row's main action, right-click for its second (sell, abandon), the wheel scrolls.

The rules (prices, services, missions) are the original's, through ``sim.station.StationVisit``.
"""

from __future__ import annotations

from typing import Any

import pygame

from starbound_remastered.content.items import item
from starbound_remastered.content.paints import PAINTS
from starbound_remastered.content.upgrades import MAX_TIER, UPGRADE_TRACKS, upgrade
from starbound_remastered.core.input import display_key_name
from starbound_remastered.core.scene import Scene
from starbound_remastered.scenes.common import footer_hint
from starbound_remastered.sim.missions import MAX_ACTIVE, Mission, board_epoch
from starbound_remastered.sim.station import StationVisit, TradeError
from starbound_remastered.sim.universe.starsystem import STATION_LABELS
from starbound_remastered.sim.upgrades import describe_tier
from starbound_remastered.ui.canvas import Canvas, ease_out
from starbound_remastered.ui.theme import PALETTE, UI, Color
from starbound_remastered.core import pointer

TABS = ("SERVICES", "MARKET", "SHIPYARD", "UPGRADES", "MISSIONS", "SIDE QUESTS")
TAB_LABELS = ("Services", "Market", "Shipyard", "Upgrades", "Missions", "Side Quests")
#: A Vanecroft depot (the miner update): mining gear in the shipyard's place, the company's rigs in the upgrades'
#: and ore contracts (supply missions) on its board. Its contacts don't post side quests.
DEPOT_TAB_LABELS = ("Services", "Ore market", "Mining gear", "Rigs", "Ore contracts")
RIGS_TAB = 3
MISSIONS_TAB = 4
SIDE_TAB = 5
FADE_SECONDS = 0.7
FADE_IN_SECONDS = 0.5  # the hangar fades in from the docking fade's black
REPEAT_DELAY = 0.4
REPEAT_INTERVAL = 0.08
VISIBLE_ROWS = 14
MESSAGE_SECONDS = 3.0
TREND_HIGH = 1.25  # price marker thresholds, relative to the item's base value
TREND_LOW = 0.8
NEWS_ITEMS = 3

# Layout, in design pixels (1080p).
MARGIN = 56
TOP = 214            # the panels' top edge
ROW_PITCH = 46
LIST_WIDTH = 860
INFO_WIDTH = 460
HEADER_ROW = 40      # column headings above the price lists

SERVICE_NAMES = {"fuel": "REFUEL", "repair": "REPAIR HULL", "oxygen": "REFILL OXYGEN", "energy": "RECHARGE POWER"}
SERVICE_LABELS = {"fuel": "Refuel", "repair": "Repair hull", "oxygen": "Refill oxygen", "energy": "Recharge power"}


def sector_label(gx: float, gy: float, galaxy_index: int) -> str:
    from starbound_remastered.sim.universe import sector_of

    return sector_of(gx, gy, galaxy_index).label()


def rig_collection_text(result) -> str:  # type: ignore[no-untyped-def]
    """The notice for a rig collection (``sim.rigs.Collection``)."""
    got = sum(result.taken.values())
    cut = sum(result.royalty.values())
    text = f"COLLECTED {got} ORE FROM THE RIG" if got else "THE RIG'S HOPPER IS EMPTY"
    if cut:
        text += f" ({cut} TO VANECROFT)"
    if result.left:
        text += f" - HOLD FULL, {result.left} LEFT IN THE HOPPER"
    if result.packed:
        text += " - FIELD WORKED OUT: RIG PACKED INTO THE HOLD"
    return text


def rig_event_text(event) -> tuple[str, str]:  # type: ignore[no-untyped-def]
    """The notice for a rig scheduler event (``sim.rigs.RigsSold`` / ``RigMoved``): ``(text, tone)``, tone
    ``good`` or ``warning``."""
    from starbound_remastered.sim.rigs import RigsSold

    if isinstance(event, RigsSold):
        return f"MINING RIGS: {event.units} ORE SOLD AT THE DEPOTS · +{event.credits:,} CR", "good"
    if event.stopped:
        return f"RIG IN {event.field_name.upper()}: FIELD WORKED OUT - PACK IT UP FOR ANOTHER FIELD", "warning"
    return f"RIG IN {event.field_name.upper()}: ROCK SPENT - THE TUG MOVED IT TO A FRESH ROCK", "good"


def run_rig_schedule(scene: Any) -> None:
    """Run the mining rigs' scheduler (``RigLog.update``) for a flight scene and announce what the hauler and the
    tugs did."""
    world = scene.world
    world.rigs.update(world)
    for event in world.rigs.take_events():
        text, tone = rig_event_text(event)
        scene.notify(text, PALETTE["gold"] if tone == "good" else UI["warning"])
        if tone == "good":
            scene.sfx("chime")


def run_milestones(scene: Any) -> None:
    """Pay for the milestones a flight has reached, and announce them."""
    new = scene.world.milestones.check(scene.world)
    if not new:
        return
    if len(new) > 3:  # an older save, all at once
        scene.notify(f"{len(new)} MILESTONES REACHED  +{sum(m.credits for m in new):,} CR - SEE THE JOURNAL", PALETTE["gold"])
    else:
        for m in new:
            paint = f" · NEW PAINT: {PAINTS[m.paint].name.upper()}" if m.paint else ""
            scene.notify(f"MILESTONE: {m.name.upper()}  +{m.credits:,} CR{paint}", PALETTE["gold"])
    scene.sfx("fanfare", 0.8)


def key_name(app: Any, action: str, default: str = "?") -> str:
    names = app.input_map.keys_for_action(action) if app.input_map else []
    return display_key_name(names[0]) if names else default


class FadeScene(Scene):
    """Fades the flight view to black (docking) or in from black (undocking), then runs ``on_done``."""

    overlay = True

    def __init__(self, app, gameplay, fade_out: bool, on_done, caption: str = "") -> None:  # type: ignore[no-untyped-def]
        super().__init__(app)
        self.gameplay = gameplay
        self.fade_out = fade_out
        self.on_done = on_done
        self.caption = caption
        self.time = 0.0
        self.finished = False

    def update(self, dt: float) -> None:
        self.time += dt
        if self.time >= FADE_SECONDS and not self.finished:
            self.finished = True
            self.on_done()

    @property
    def progress(self) -> float:
        p = min(1.0, self.time / FADE_SECONDS)
        return p if self.fade_out else 1 - p

    def render(self, frame: Any, alpha: float) -> None:
        # The flight scene below has drawn itself (this is an overlay); darken it in post.
        p = self.progress
        frame.window.fade = max(frame.window.fade, p)
        c = frame.ui
        c.dim(int(150 * p))  # the HUD is on the interface layer, which post-processing does not fade
        if self.caption:
            a = int(255 * min(1.0, self.time / 0.25))
            c.text(self.caption, (c.width // 2, c.height // 2 + c.px(40)), 30, UI["title"], "display",
                   align="center", valign="middle", alpha=a)
            w = c.text_size(self.caption, 30, "display")[0]
            bar = pygame.Rect(c.width // 2 - w // 2, c.height // 2 + c.px(72), round(w * min(1.0, p)), c.px(3))
            c.fill_rect(bar, UI["highlight"], a)


def start_docking(app, gameplay, station_id: str) -> bool:  # type: ignore[no-untyped-def]
    """Begin the docking sequence at ``station_id``. Returns ``False`` if the station is not loaded."""
    found = gameplay.world.find_station(station_id)
    if found is None:
        return False
    system, station = found
    gameplay.world.ship.vel.update(station.velocity(gameplay.world.elapsed))
    if gameplay.world.story_running:
        gameplay.world.story.notify(gameplay.world, "docked", station.id)
        gameplay.world.sidequests.notify(gameplay.world, "docked", station.id)

    def open_station() -> None:
        app.scenes.replace(StationScene(app, gameplay, system, station))

    gameplay.autosave(quiet=True)
    app.scenes.push(FadeScene(app, gameplay, True, open_station, f"DOCKING AT {station.name.upper()}"))
    app.audio.play("dock")
    return True


class StationScene(Scene):
    close_button = True
    close_label = "UNDOCK"
    ui_sounds = True
    music = "station"

    def __init__(self, app, gameplay, system, station) -> None:  # type: ignore[no-untyped-def]
        super().__init__(app)
        self.gameplay = gameplay
        self.flight = gameplay
        self.world = gameplay.world
        self.system = system
        self.station = station
        self.visit = StationVisit(self.world, system, station)
        self.depot = station.kind == "mining_depot"
        self.tab_labels = DEPOT_TAB_LABELS if self.depot else TAB_LABELS
        self.tab = 0
        self.index = [0] * len(TABS)
        self.scroll = [0] * len(TABS)
        if self.depot:
            self.world.rigs.update(self.world)
        self.message = ""
        self.message_color: Color = UI["text"]
        self.message_timer = 0.0
        self.confirm_abandon: Mission | None = None
        self.held_for = 0.0
        self.repeat_timer = 0.0
        self.leaving = False
        self.time = 0.0
        self.preview_paint = ""  # the paint shop's
        self._board_cache: tuple[tuple[int, int], list[Mission]] | None = None
        self._side_cache: tuple[tuple[int, int], list] | None = None
        economy = self.world.economy
        self.region = economy.region_name(economy.cell_of(system.galactic))
        self._hangar: Any = None
        self._tab_rects: list[pygame.Rect] = []
        self._row_rects: list[tuple[int, pygame.Rect]] = []
        self._list_rect: pygame.Rect | None = None

    # Rows ------------------------------------------------------------------------------------------
    def rows(self, tab: int | None = None) -> list[tuple]:
        tab = self.tab if tab is None else tab
        visit = self.visit
        if tab == 0:
            return ([("service", s) for s in ("fuel", "repair", "oxygen", "energy")]
                    + [("data",), ("inventory",), ("paint",), ("undock",)])
        if tab == 1:
            return [("sell_all",)] + [("market", i) for i in visit.market_items()]
        if tab == 2:
            ids = list(visit.shop_items())
            ids += [i for i, _ in sorted(self.world.ship.cargo.items.items())
                    if item(i).category == "equipment" and i not in ids]
            return [("equipment", i) for i in ids]
        if tab == RIGS_TAB and self.depot:
            return [("rig_buy",)] + [("rig", r) for r in self.world.rigs.rigs]
        if tab == 3:
            return [("upgrade", track.id) for track in UPGRADE_TRACKS]
        if tab == SIDE_TAB:
            return ([("side_active", q) for q in self.world.sidequests.active]
                    + [("side_offer", q) for q in self.side_offers()])
        active = [("active", m) for m in self.world.missions.active]
        return active + [("offer", m) for m in self.board()]

    def board(self) -> list[Mission]:
        """The station's board, cached until the period rolls over or a mission is taken."""
        key = (board_epoch(self.world.elapsed), len(self.world.missions.taken))
        if self._board_cache is None or self._board_cache[0] != key:
            self._board_cache = (key, self.visit.board())
        return self._board_cache[1]

    def side_offers(self) -> list:
        """The contacts' side quests here, cached until the period rolls over or one is taken."""
        from starbound_remastered.sim.sidequests import OFFER_PERIOD

        log = self.world.sidequests
        key = (int(self.world.elapsed // OFFER_PERIOD), len(log.taken))
        if self._side_cache is None or self._side_cache[0] != key:
            self._side_cache = (key, log.offers_at(self.world, self.system, self.station))
        return self._side_cache[1]

    def selected(self) -> tuple | None:
        rows = self.rows()
        i = self.index[self.tab]
        return rows[i] if 0 <= i < len(rows) else None

    def flash(self, text: str, color: Color | None = None) -> None:
        if color in (UI["danger"], UI["warning"]):
            self.app.audio.play("ui_error")
        elif color == UI["good"]:
            self.app.audio.play("coin")
        self.message = text
        self.message_color = color or UI["text"]
        self.message_timer = MESSAGE_SECONDS

    def _clamp(self) -> None:
        count = len(self.rows())
        t = self.tab
        self.index[t] = max(0, min(self.index[t], count - 1))
        if self.index[t] < self.scroll[t]:
            self.scroll[t] = self.index[t]
        elif self.index[t] >= self.scroll[t] + VISIBLE_ROWS:
            self.scroll[t] = self.index[t] - VISIBLE_ROWS + 1
        self.scroll[t] = max(0, min(self.scroll[t], max(0, count - VISIBLE_ROWS)))

    # Input ------------------------------------------------------------------------------------------
    def handle_action(self, action: str) -> None:
        if self.leaving:
            return
        if action == "ui_back":
            self.undock()
            return
        if action == "inventory":
            self.open_inventory()
            return
        if action in ("ui_up", "ui_down", "ui_left", "ui_right", "ui_confirm"):
            self.confirm_abandon = None
        if action == "ui_up":
            self.index[self.tab] -= 1
        elif action == "ui_down":
            self.index[self.tab] += 1
        elif action == "ui_left":
            self.tab = (self.tab - 1) % len(self.tab_labels)
        elif action == "ui_right":
            self.tab = (self.tab + 1) % len(self.tab_labels)
        elif action == "ui_confirm":
            self.primary()
            self.held_for = 0.0
        elif action == "ui_drop":
            self.secondary()
            self.held_for = 0.0
        self._clamp()

    def select_tab(self, tab: int) -> None:
        if tab != self.tab:
            self.app.audio.play("ui_move")
        self.tab, self.confirm_abandon = tab, None
        self._clamp()

    def handle_mouse(self, event: pygame.event.Event) -> bool:
        if self.leaving:
            return False
        if event.type == pygame.MOUSEMOTION:
            for i, rect in self._row_rects:
                if rect.collidepoint(event.pos):
                    if i != self.index[self.tab]:
                        self.index[self.tab] = i
                        self.confirm_abandon = None
                    return True
            return False
        if event.type == pygame.MOUSEBUTTONDOWN and event.button in (1, 3):
            for t, rect in enumerate(self._tab_rects):
                if rect.collidepoint(event.pos):
                    self.select_tab(t)
                    return True
            for i, rect in self._row_rects:
                if rect.collidepoint(event.pos):
                    if i != self.index[self.tab]:
                        self.confirm_abandon = None
                    self.index[self.tab] = i
                    if event.button == 1:
                        self.app.audio.play("ui_select")
                        self.primary()
                    else:
                        self.secondary()
                    return True
            return False
        if event.type == pygame.MOUSEWHEEL and self._list_rect is not None:
            if self._list_rect.collidepoint(pointer.pos()):
                t, count = self.tab, len(self.rows())
                self.scroll[t] = max(0, min(self.scroll[t] - event.y, max(0, count - VISIBLE_ROWS)))
                self.index[t] = max(self.scroll[t], min(self.index[t], self.scroll[t] + VISIBLE_ROWS - 1))
                return True
        return False

    def update(self, dt: float) -> None:
        self.time += dt
        if self.message_timer > 0:
            self.message_timer = max(0.0, self.message_timer - dt)
        # Holding buy/sell on the market repeats it.
        held = self.app.input.held_actions() if self.app.input else frozenset()
        repeat = "ui_confirm" in held or "ui_drop" in held
        if repeat and self.tab == 1:
            self.held_for += dt
            if self.held_for >= REPEAT_DELAY:
                self.repeat_timer += dt
                while self.repeat_timer >= REPEAT_INTERVAL:
                    self.repeat_timer -= REPEAT_INTERVAL
                    if "ui_confirm" in held:
                        self.primary(quiet_errors=True)
                    else:
                        self.secondary(quiet_errors=True)
        else:
            self.held_for = 0.0
            self.repeat_timer = 0.0

    def primary(self, quiet_errors: bool = False) -> None:
        row = self.selected()
        if row is None:
            return
        visit = self.visit
        try:
            kind = row[0]
            if kind == "service":
                units, cost = visit.purchase(row[1])
                self.flash(f"{SERVICE_NAMES[row[1]]}: +{units:.0f} FOR {cost} CR", UI["good"])
            elif kind == "data":
                self.flash(f"EXPLORATION DATA SOLD FOR {visit.sell_data()} CR", UI["good"])
            elif kind == "inventory":
                self.open_inventory()
            elif kind == "paint":
                from starbound_remastered.scenes.paint import PaintScene

                self.app.scenes.push(PaintScene(self.app, self))
            elif kind == "undock":
                self.undock()
            elif kind == "sell_all":
                self.flash(f"SOLD ALL RESOURCES FOR {visit.sell_all_resources()} CR", UI["good"])
            elif kind in ("market", "equipment"):
                cost = visit.buy(row[1], 1)
                self.flash(f"BOUGHT 1 {item(row[1]).name.upper()} FOR {cost} CR", UI["good"])
            elif kind == "upgrade":
                tier = visit.buy_upgrade(row[1])
                track = upgrade(row[1])
                self.flash(f"{track.name.upper()} UPGRADED TO {track.tiers[tier].name.upper()}", UI["good"])
            elif kind == "offer":
                visit.accept(row[1])
                self.flash(f"ACCEPTED: {row[1].title}", UI["good"])
            elif kind == "active":
                reward = visit.turn_in(row[1])
                self.flash(f"MISSION COMPLETE: +{reward} CR", UI["good"])
            elif kind == "side_offer":
                try:
                    self.world.sidequests.accept(self.world, row[1])
                except ValueError as error:
                    raise TradeError(str(error)) from error
                self.flash(f"SIDE QUEST ACCEPTED: {row[1].title.upper()}", UI["good"])
            elif kind == "side_active":
                self.flash("NEXT: " + (row[1].objective(self.world) or "UNDOCK TO BEGIN").upper(), UI["accent"])
            elif kind == "rig_buy":
                price = visit.buy_rig()
                self.flash(f"BOUGHT A MINING RIG FOR {price:,} CR - ANCHOR IT TO A ROCK IN A BELT FIELD", UI["good"])
            elif kind == "rig":
                from starbound_remastered.content.company import RIG_SCHEDULE_LABELS

                rig = row[1]
                schedule = "hold" if rig.schedule == "sell" else "sell"
                self.world.rigs.set_schedule(self.world, rig, schedule)
                self.flash(f"RIG IN {rig.field_name.upper()}: {RIG_SCHEDULE_LABELS[schedule].upper()}", UI["good"])
        except TradeError as error:
            if not quiet_errors or self.message_timer < MESSAGE_SECONDS - 0.5:
                self.flash(str(error), UI["danger"])
            self.held_for = -1e9  # stop repeating after a refusal
        self._clamp()

    def secondary(self, quiet_errors: bool = False) -> None:
        row = self.selected()
        if row is None:
            return
        try:
            if row[0] == "rig_buy":
                earned = self.visit.sell_rig()
                self.flash(f"SOLD A PACKED RIG BACK FOR {earned:,} CR", UI["good"])
            elif row[0] in ("market", "equipment"):
                earned = self.visit.sell(row[1], 1)
                self.flash(f"SOLD 1 {item(row[1]).name.upper()} FOR {earned} CR", UI["good"])
            elif row[0] == "active":
                mission = row[1]
                if self.confirm_abandon is not mission:
                    self.confirm_abandon = mission
                    self.flash(f"PRESS {self._key('ui_drop')} AGAIN TO ABANDON THIS MISSION", UI["warning"])
                    return
                self.world.abandon_mission(mission)
                self.confirm_abandon = None
                self.flash("MISSION ABANDONED", UI["warning"])
            elif row[0] == "side_active":
                quest = row[1]
                if self.confirm_abandon is not quest:
                    self.confirm_abandon = quest
                    self.flash(f"PRESS {self._key('ui_drop')} AGAIN TO ABANDON THIS SIDE QUEST", UI["warning"])
                    return
                self.world.sidequests.abandon(self.world, quest)
                self.confirm_abandon = None
                self.flash("SIDE QUEST ABANDONED", UI["warning"])
        except TradeError as error:
            if not quiet_errors:
                self.flash(str(error), UI["danger"])
            self.held_for = -1e9
        self._clamp()

    def open_inventory(self) -> None:
        from starbound_remastered.scenes.inventory import InventoryScene

        self.app.scenes.push(InventoryScene(self.app, self.world, self.gameplay))

    def undock(self) -> None:
        if self.leaving:
            return
        self.leaving = True
        self.world.place_beside_station(self.system, self.station)
        self.gameplay.snap_camera()
        app = self.app
        app.scenes.replace(FadeScene(app, self.gameplay, False, app.scenes.pop))
        app.audio.play("undock")

    def close(self) -> None:
        self.undock()

    def _key(self, action: str) -> str:
        return key_name(self.app, action)

    # Rendering ------------------------------------------------------------------------------------
    def _hangar_view(self) -> Any:
        if self._hangar is None:
            from starbound_remastered.gfx.hangar import HangarView

            info = self.system.star.info
            parent = getattr(self.station, "parent", None)
            profile = getattr(parent, "profile", None)
            planet = (profile, parent.seed) if profile is not None and parent is not None else None
            self._hangar = HangarView(self.station.kind, self.station.seed, (info.color, info.glow), planet)
        return self._hangar

    def layout(self, c: Canvas) -> tuple[pygame.Rect, pygame.Rect]:
        """The list panel (left) and the details panel (right); the ship shows between them."""
        top = c.px(TOP)
        height = c.px(HEADER_ROW + 28) + VISIBLE_ROWS * c.px(ROW_PITCH)
        height = min(height, c.height - top - c.px(110))
        lw = min(c.px(LIST_WIDTH), c.width // 2)
        iw = min(c.px(INFO_WIDTH), c.width // 4)
        return (pygame.Rect(c.px(MARGIN), top, lw, height),
                pygame.Rect(c.width - c.px(MARGIN) - iw, top, iw, height))

    def render(self, frame: Any, alpha: float) -> None:
        c = frame.ui
        body, info = self.layout(c)
        if frame.r is not None:
            gap = ((body.right + info.left) / 2) / max(1, c.width) * 2 - 1  # where the ship shows, in NDC
            frame.r.ship_paint = self.preview_paint or self.world.milestones.paint
            self._hangar_view().draw(frame.r, self.time + 30.0, frame.window.render_size, gap)
        if self.time < FADE_IN_SECONDS:
            frame.window.fade = max(frame.window.fade, 1 - ease_out(self.time / FADE_IN_SECONDS))
        if self.app.scenes.top is not self:
            # An overlay (the inventory) is open: it owns the interface; keep only the hangar and the name.
            self._row_rects, self._tab_rects = [], []
            return
        # Soft vignettes so the panels and header read over the bright hangar.
        c.gradient_v(pygame.Rect(0, 0, c.width, c.px(300)), (2, 4, 10), 235, 0)
        c.gradient_v(pygame.Rect(0, c.height - c.px(160), c.width, c.px(160)), (2, 4, 10), 0, 200)
        c.gradient_h(pygame.Rect(0, 0, body.right + c.px(80), c.height), (2, 4, 10), 120, 0)
        c.gradient_h(pygame.Rect(info.x - c.px(80), 0, c.width - info.x + c.px(80), c.height), (2, 4, 10), 0, 110)
        self._draw_header(c)
        self._draw_tabs(c)
        self._clamp()
        self._draw_list(c, body)
        self._draw_info(c, info)
        self._draw_footer(c)

    def _draw_header(self, c: Canvas) -> None:
        x, y = c.px(MARGIN), c.px(40)
        c.text(self.station.name, (x, y), 46, UI["text_bright"], "display", shadow=True)
        kind = STATION_LABELS.get(self.station.kind, "")
        c.text(f"{kind}  ·  {self.system.name} system  ·  {self.region.title()}", (x + c.px(2), y + c.px(60)), 18,
               UI["text"], "medium", shadow=True)
        owner = self.visit.owner
        if owner is not None:
            label = self.world.diplomacy.label(owner.id)
            change = (self.visit.sell_factor - 1) * 100
            prices = f"   prices {change:+.0f}%" if round(change) else ""
            c.text(f"{owner.name} · {label.title()}{prices}", (x + c.px(2), y + c.px(88)), 16,
                   PALETTE[owner.color], "medium", shadow=True)
        else:
            c.text("Independent station", (x + c.px(2), y + c.px(88)), 16, UI["text_dim"], "medium", shadow=True)
        # Right: credits, hold, missions.
        rx = c.width - c.px(MARGIN)
        c.text("CREDITS", (rx, y + c.px(4)), 13, UI["text_dim"], "bold", align="right")
        c.text(f"{self.world.credits:,}", (rx, y + c.px(22)), 40, UI["highlight"], "display", align="right",
               shadow=True)
        cargo = self.world.ship.cargo
        bar = pygame.Rect(rx - c.px(220), y + c.px(96), c.px(220), c.px(6))
        c.text(f"Hold {cargo.mass:.1f} / {cargo.capacity:.0f} t", (rx, y + c.px(74)), 15, UI["text"], align="right",
               shadow=True)
        c.bar(bar, cargo.fill, UI["danger"] if cargo.free_mass < 1 else UI["good"])
        c.text(f"Missions {len(self.world.missions.active)} / {MAX_ACTIVE}", (rx, y + c.px(110)), 15,
               UI["text"], align="right", shadow=True)

    def _draw_tabs(self, c: Canvas) -> None:
        x, y = c.px(MARGIN), c.px(TOP - 56)
        self._tab_rects = []
        for i, name in enumerate(self.tab_labels):
            w = c.text_size(name, 19, "display")[0] + c.px(40)
            rect = pygame.Rect(x, y, w, c.px(42))
            active = i == self.tab
            if active:
                c.fill_rect(rect, UI["panel_light"], 235, radius=8)
                pygame.draw.rect(c.surface, UI["highlight"], rect, max(1, c.px(2)), border_radius=c.px(8))
            else:
                c.fill_rect(rect, UI["panel"], 170, radius=8)
            c.text(name, rect.center, 19, UI["text_bright"] if active else UI["text_dim"], "display",
                   align="center", valign="middle")
            self._tab_rects.append(rect)
            x += w + c.px(8)

    def _draw_list(self, c: Canvas, body: pygame.Rect) -> None:
        c.panel(body, alpha=200, glow=True)
        self._list_rect = body
        rows = self.rows()
        t = self.tab
        pad = c.px(22)
        top = body.y + c.px(18)
        self._row_rects = []
        if t in (1, 2):  # column headings for the price lists
            for text, x in self._columns(body):
                c.text(text, (x, top + c.px(6)), 13, UI["text_dim"], "bold", align="right")
            top += c.px(HEADER_ROW)
        if not rows:
            c.text("Nothing here", (body.centerx, body.y + body.height // 3), 20, UI["text_dim"], "medium",
                   align="center")
        pitch = c.px(ROW_PITCH)
        visible = rows[self.scroll[t]:self.scroll[t] + VISIBLE_ROWS]
        for r, row in enumerate(visible):
            i = self.scroll[t] + r
            rect = pygame.Rect(body.x + c.px(10), top + r * pitch, body.width - c.px(20), pitch - c.px(4))
            if rect.bottom > body.bottom - c.px(6):
                break
            selected = i == self.index[t]
            if selected:
                c.gradient_h(rect, UI["highlight"], 70, 10)
                pygame.draw.rect(c.surface, UI["highlight"], (rect.x, rect.y, c.px(4), rect.height))
            self._row_rects.append((i, rect))
            self._draw_row(c, row, rect, pad, selected)
        count = len(rows)
        if count > VISIBLE_ROWS:
            track = pygame.Rect(body.right - c.px(8), top, c.px(4), VISIBLE_ROWS * pitch)
            c.fill_rect(track, (255, 255, 255), 30, radius=2)
            frac = VISIBLE_ROWS / count
            c.fill_rect(pygame.Rect(track.x, track.y + round(track.height * self.scroll[t] / count), track.width,
                                    max(c.px(20), round(track.height * frac))), UI["highlight"], 200, radius=2)

    def _columns(self, body: pygame.Rect) -> list[tuple[str, int]]:
        w = body.width
        return [("BUY", body.x + round(w * 0.56)), ("SELL", body.x + round(w * 0.68)),
                ("STOCK", body.x + round(w * 0.80)), ("HAVE", body.right - round(w * 0.035))]

    def _draw_row(self, c: Canvas, row: tuple, rect: pygame.Rect, pad: int, selected: bool) -> None:
        color = UI["text_bright"] if selected else UI["text"]
        kind = row[0]
        x, cy = rect.x + pad, rect.centery
        right = rect.right - c.px(14)
        size = 19
        if kind == "service":
            q = self.visit.quote(row[1])
            c.text(SERVICE_LABELS[row[1]], (x, cy), size, color, "medium", valign="middle")
            gauge = getattr(self.world.systems, "hull" if row[1] == "repair" else row[1])
            c.bar(pygame.Rect(rect.x + round(rect.width * 0.36), cy - c.px(4), round(rect.width * 0.22), c.px(8)),
                  gauge.fraction, UI["good"])
            text = "Full" if q.units < 0.5 else f"{q.units:.0f} for {q.full_cost:,} CR"
            c.text(text, (right, cy), 17, UI["text_dim"] if q.units < 0.5 else UI["accent"], "medium",
                   align="right", valign="middle")
        elif kind == "data":
            value = self.visit.data_value()
            c.text("Sell exploration data", (x, cy), size, color, "medium", valign="middle")
            c.text(f"+{value:,} CR" if value else "Nothing new", (right, cy), 17,
                   UI["good"] if value else UI["text_dim"], "medium", align="right", valign="middle")
        elif kind == "inventory":
            c.text("Inventory and refit", (x, cy), size, color, "medium", valign="middle")
            c.key_cap(self._key("inventory"), (right, cy - c.px(12)), 13, align="right")
        elif kind == "paint":
            c.text("Paint shop", (x, cy), size, color, "medium", valign="middle")
            c.text(PAINTS[self.world.milestones.paint].name, (right, cy), 17, UI["text_dim"], "medium", align="right",
                   valign="middle")
        elif kind == "undock":
            c.text("Undock", (x, cy), size, color, "medium", valign="middle")
            c.key_cap(self._key("ui_back"), (right, cy - c.px(12)), 13, align="right")
        elif kind == "sell_all":
            value = sum(self.visit.buy_price(i) * n for i, n in self.world.ship.cargo.items.items()
                        if item(i).category == "resource" and self.visit.trades(i))
            c.text("Sell all resources", (x, cy), size, color, "medium", valign="middle")
            c.text(f"+{value:,} CR", (right, cy), 17, UI["good"] if value else UI["text_dim"], "medium",
                   align="right", valign="middle")
        elif kind in ("market", "equipment"):
            definition = item(row[1])
            self._swatch(c, (x + c.px(6), cy), definition)
            cols = self._columns(self._list_rect or rect)
            c.text(definition.name, (x + c.px(24), cy), size, color, "medium", valign="middle",
                   max_width=cols[0][1] - x - c.px(110))
            stock = self.visit.stock(row[1])
            sold_here = kind == "market" or row[1] in self.visit.shop_items()
            have = self.world.ship.cargo.units(row[1])
            buy = f"{self.visit.sell_price(row[1]):,}" if sold_here else "–"
            c.text(buy, (cols[0][1], cy), 18, UI["accent"], "medium", align="right", valign="middle")
            c.text(f"{self.visit.buy_price(row[1]):,}", (cols[1][1], cy), 18, UI["good"], "medium", align="right",
                   valign="middle")
            c.text(f"{stock if sold_here else '–'}", (cols[2][1], cy), 18, UI["text_dim"], "medium", align="right",
                   valign="middle")
            c.text(f"{have}", (cols[3][1], cy), 18, UI["text"] if have else UI["text_dim"], "medium", align="right",
                   valign="middle")
            if kind == "market":
                self._draw_trend(c, cols[0][1] - c.px(78), cy, self.visit.price_trend(row[1]))
        elif kind == "upgrade":
            track = upgrade(row[1])
            current = self.world.upgrades.tier(row[1])
            nxt, reason = self.visit.upgrade_status(row[1])
            c.text(track.name, (x, cy), size, color, "medium", valign="middle")
            px0 = rect.x + round(rect.width * 0.33)
            pip = c.px(12)
            for i in range(1, MAX_TIER):  # tier pips
                filled = i <= current
                r = pygame.Rect(px0 + (i - 1) * (pip + c.px(5)), cy - pip // 2, pip, pip)
                if filled:
                    c.fill_rect(r, UI["good"], radius=3)
                else:
                    pygame.draw.rect(c.surface, UI["border_dark"], r, max(1, c.px(2)), border_radius=c.px(3))
            c.text(track.tiers[current].name, (px0 + (MAX_TIER - 1) * (pip + c.px(5)) + c.px(10), cy), 16,
                   UI["text_dim"], valign="middle", max_width=round(rect.width * 0.26))
            if nxt is None:
                c.text("Max", (right, cy), 17, UI["text_dim"], "medium", align="right", valign="middle")
            else:
                tier = track.tiers[nxt]
                ok = not reason
                c.text(f"{tier.credits:,} CR", (right, cy), 17, UI["accent"] if ok else UI["text_dim"], "medium",
                       align="right", valign="middle")
        elif kind in ("active", "offer"):
            mission: Mission = row[1]
            ready = kind == "active" and self.visit.can_turn_in(mission)
            tag = "READY" if ready else "ACTIVE" if kind == "active" else "OFFER"
            tag_color = UI["good"] if ready else UI["accent"] if kind == "active" else UI["text_dim"]
            tw = c.text_size(tag, 12, "bold")[0] + c.px(16)
            chip = pygame.Rect(x, cy - c.px(11), tw, c.px(22))
            c.fill_rect(chip, tag_color, 40, radius=11)
            c.text(tag, chip.center, 12, tag_color, "bold", align="center", valign="middle")
            c.text(mission.title, (x + c.px(92), cy), 18, color, "medium", valign="middle",
                   max_width=right - x - c.px(92) - c.px(110))
            c.text(f"{mission.reward:,} CR", (right, cy), 17, UI["highlight"], "medium", align="right",
                   valign="middle")
        elif kind == "rig_buy":
            from starbound_remastered.content.company import RIG_ITEM, RIG_PRICE

            c.text("Buy a Vanecroft mining rig", (x, cy), size, color, "medium", valign="middle")
            have = self.world.ship.cargo.units(RIG_ITEM)
            c.text(f"{have} packed in the hold", (rect.x + round(rect.width * 0.52), cy), 16,
                   UI["text"] if have else UI["text_dim"], valign="middle")
            c.text(f"{round(RIG_PRICE * self.visit.sell_factor):,} CR", (right, cy), 17, UI["accent"], "medium",
                   align="right", valign="middle")
        elif kind == "rig":
            rig = row[1]
            status = rig.status(self.world.mining)
            tag_color = UI["good"] if status in ("CUTTING", "AUTO-SELLING", "MOVING ROCK") else UI["warning"]
            tw = c.text_size(status, 12, "bold")[0] + c.px(16)
            chip = pygame.Rect(x, cy - c.px(11), tw, c.px(22))
            c.fill_rect(chip, tag_color, 40, radius=11)
            c.text(status, chip.center, 12, tag_color, "bold", align="center", valign="middle")
            c.text(rig.field_name, (x + tw + c.px(14), cy), 18, color, "medium", valign="middle",
                   max_width=round(rect.width * 0.45))
            if rig.schedule == "sell":
                c.text(f"+{rig.earned:,} CR earned", (right, cy), 17, UI["good"] if rig.earned else UI["text_dim"],
                       "medium", align="right", valign="middle")
            else:
                c.text(f"{rig.held} ore waiting", (right, cy), 17, UI["highlight"] if rig.held else UI["text_dim"],
                       "medium", align="right", valign="middle")
        elif kind in ("side_active", "side_offer"):
            quest = row[1]
            tag = "ACTIVE" if kind == "side_active" else "CONTACT"
            tag_color = PALETTE["teal"] if kind == "side_active" else UI["text_dim"]
            tw = c.text_size(tag, 12, "bold")[0] + c.px(16)
            chip = pygame.Rect(x, cy - c.px(11), tw, c.px(22))
            c.fill_rect(chip, tag_color, 40, radius=11)
            c.text(tag, chip.center, 12, tag_color, "bold", align="center", valign="middle")
            c.text(quest.title, (x + c.px(100), cy), 18, color, "medium", valign="middle",
                   max_width=right - x - c.px(100) - c.px(110))
            c.text(f"{quest.reward:,} CR", (right, cy), 17, UI["highlight"], "medium", align="right",
                   valign="middle")

    @staticmethod
    def _swatch(c: Canvas, centre: tuple[int, int], definition: Any) -> None:
        color = PALETTE.get(definition.color, UI["text"])
        s = c.px(7)
        if definition.category == "equipment":
            r = pygame.Rect(centre[0] - s, centre[1] - s, s * 2, s * 2)
            pygame.draw.rect(c.surface, color, r, max(1, c.px(2)), border_radius=c.px(3))
            c.fill_rect(r.inflate(-s, -s), color, radius=1)
        else:
            c.diamond(centre, s, color)

    @staticmethod
    def _draw_trend(c: Canvas, x: int, cy: int, trend: float) -> None:
        """A small triangle: up and red when dear, down and green when cheap, nothing near normal."""
        s = c.px(6)
        if trend >= TREND_HIGH:
            c.polygon([(x - s, cy + s * 0.7), (x + s, cy + s * 0.7), (x, cy - s * 0.9)], UI["danger"])
        elif trend <= TREND_LOW:
            c.polygon([(x - s, cy - s * 0.7), (x + s, cy - s * 0.7), (x, cy + s * 0.9)], UI["good"])

    def news(self) -> list[str]:
        events = self.world.economy.events_near(self.system.galactic, self.world.elapsed)
        return [e.headline for e in events[:NEWS_ITEMS]]

    def info_lines(self) -> list[tuple[str, Color, str]]:
        """The details panel for the selected row: (text, colour, style) where style is title/body/small."""
        row = self.selected()
        if row is None:
            return []
        kind = row[0]
        lines: list[tuple[str, Color, str]] = []
        if kind == "service":
            q = self.visit.quote(row[1])
            lines = [(SERVICE_LABELS[row[1]], UI["title"], "title"),
                     (f"Price {q.unit_price:g} CR per unit", UI["text"], "body"),
                     (f"Needed {q.units:.0f} units", UI["text"], "body"),
                     (f"You can afford {q.affordable_units:.0f}", UI["text_dim"], "body")]
            if row[1] == "fuel":
                lines.append(("Includes the reserve tank", UI["text_dim"], "small"))
        elif kind in ("market", "equipment"):
            definition = item(row[1])
            lines = [(definition.name, UI["title"], "title")]
            if kind == "market":
                trend = self.visit.price_trend(row[1])
                color = UI["danger"] if trend >= TREND_HIGH else UI["good"] if trend <= TREND_LOW else UI["text"]
                lines.append((f"Price {trend * 100:.0f}% of normal", color, "body"))
            lines.append((definition.description, UI["text"], "body"))
            lines += [(s, UI["accent"], "small") for s in definition.stat_lines()]
            lines.append((f"{definition.mass:.1f} t per unit", UI["text_dim"], "small"))
        elif kind in ("active", "offer"):
            mission = row[1]
            lines = [(mission.title, UI["title"], "title"), (mission.description, UI["text"], "body"),
                     (f"Reward {mission.reward:,} CR", UI["highlight"], "body")]
            if kind == "active":
                if self.visit.can_turn_in(mission):
                    lines.append((f"Ready: press {self._key('ui_confirm')} to turn in", UI["good"], "body"))
                else:
                    lines.append(("Next: " + mission.objective, UI["text_dim"], "small"))
        elif kind in ("side_active", "side_offer"):
            quest = row[1]
            definition = quest.definition
            giver = definition.giver
            lines = [(definition.title, UI["title"], "title"),
                     (f"{giver.name}", PALETTE.get(giver.color, UI["accent"]), "body"),
                     (definition.summary, UI["text"], "body"),
                     (f"Reward {quest.reward:,} CR", UI["highlight"], "body"),
                     (f"Turn in at {quest.giver_name}", UI["text_dim"], "small")]
            if kind == "side_active":
                lines.append(("Next: " + (quest.objective(self.world) or "undock to begin"), PALETTE["teal"], "small"))
            else:
                reason = self.world.sidequests.can_accept()
                lines.append((reason.capitalize() if reason else
                              f"Press {self._key('ui_confirm')} to accept. Its story begins when you undock.",
                              UI["warning"] if reason else UI["text_dim"], "small"))
        elif kind == "upgrade":
            track = upgrade(row[1])
            current = self.world.upgrades.tier(row[1])
            nxt, reason = self.visit.upgrade_status(row[1])
            lines = [(track.name, UI["title"], "title"), (track.description, UI["text"], "body"),
                     (f"Fitted: {track.tiers[current].name}", UI["text_dim"], "body")]
            lines += [(line, UI["text_dim"], "small") for line in describe_tier(row[1], current)]
            if nxt is not None:
                tier = track.tiers[nxt]
                lines.append((f"Next: {tier.name}", UI["title"], "body"))
                lines += [(line, UI["accent"], "small") for line in describe_tier(row[1], nxt)]
                credits_ok = self.world.credits >= tier.credits
                lines.append((f"{tier.credits:,} CR", UI["good"] if credits_ok else UI["danger"], "body"))
                for resource_id, units in tier.materials:
                    have = self.world.ship.cargo.units(resource_id)
                    lines.append((f"{item(resource_id).name} {have}/{units}",
                                  UI["good"] if have >= units else UI["danger"], "small"))
                if reason:
                    lines.append((reason, UI["warning"], "small"))
            else:
                lines.append(("Fully upgraded", UI["good"], "body"))
        elif kind == "sell_all":
            lines = [("Sell all resources", UI["title"], "title"),
                     ("Sells every resource this station buys.", UI["text"], "body"),
                     ("Equipment and mission cargo are kept.", UI["text_dim"], "small")]
        elif kind == "data":
            journal = self.world.journal
            unsold = [e for e in journal.entries.values() if not e.sold]
            lines = [("Exploration data", UI["title"], "title"),
                     (f"{len(unsold)} new discoveries", UI["text"], "body"),
                     (f"Worth {self.visit.data_value():,} CR here", UI["good"], "body")]
            if self.visit.research:
                lines.append(("Research stations pay +25%", UI["accent"], "small"))
            lines.append((f"Sold so far: {journal.data_sold:,} CR", UI["text_dim"], "small"))
        elif kind == "rig_buy":
            from starbound_remastered.content import company as co

            have = len(self.world.rigs.rigs)
            lines = [(co.RIG_NAME, UI["title"], "title"),
                     (item(co.RIG_ITEM).description, UI["text"], "body"),
                     (f"Cuts {co.RIG_RATE:.0f} units an hour of game time, nonstop: the company's hauler sells "
                      f"the ore here every hour and pays you, and its tug moves the rig to a fresh rock when one "
                      f"is spent", UI["accent"], "small"),
                     (f"Royalty {co.RIG_ROYALTY:.0%} of the ore · {item(co.RIG_ITEM).mass:.0f} t packed",
                      UI["accent"], "small"),
                     (f"Anchored: {have} of {co.RIG_MAX} allowed", UI["text_dim"], "small"),
                     (f"{self._key('ui_confirm')} buys one; {self._key('ui_drop')} sells a packed one back",
                      UI["text_dim"], "small")]
        elif kind == "rig":
            from starbound_remastered.content.company import RIG_CAPACITY

            rig = row[1]
            mining = self.world.mining
            where = "Sol" if rig.place == "sol" else "Epsilon Eridani" if rig.place == "epsilon-eridani" else \
                f"Sector {sector_label(rig.gx, rig.gy, self.world.galaxy_index)}"
            from starbound_remastered.content.company import RIG_SCHEDULE_LABELS

            lines = [(rig.field_name, UI["title"], "title"),
                     (f"{where} · on a {rig.composition.definition.name.lower()} rock", UI["text"], "body"),
                     (f"Schedule: {RIG_SCHEDULE_LABELS[rig.schedule]}", UI["good"], "body"),
                     (f"Earned {rig.earned:,} CR · hopper {rig.held}/{RIG_CAPACITY}", UI["highlight"], "body"),
                     (f"Rock {rig.remaining(mining)} of {rig.total} units left · {rig.cut} cut so far · "
                      f"moved {rig.moves} times", UI["text_dim"], "small")]
            lines += [(f"{item(r).name} {n}", UI["accent"], "small")
                      for r, n in sorted(rig.hopper.items(), key=lambda kv: -kv[1])[:5]]
            lines.append((f"{self._key('ui_confirm')} switches between auto-sell and hold for pickup; "
                          "fly to the rig and press the interact key to collect", UI["text_dim"], "small"))
        elif kind == "inventory":
            lines = [("Inventory", UI["title"], "title"),
                     ("Fit, remove and manage your equipment and cargo.", UI["text"], "body")]
        elif kind == "paint":
            lines = [("Paint shop", UI["title"], "title"),
                     ("Repaint your ship. Milestones in the journal unlock more colours.", UI["text"], "body")]
        elif kind == "undock":
            lines = [("Undock", UI["title"], "title"), ("Leave the station.", UI["text"], "body")]
        return lines

    def _draw_info(self, c: Canvas, info: pygame.Rect) -> None:
        c.panel(info, alpha=200, accent=UI["accent"] if self.tab == 1 else None)
        x, y = info.x + c.px(26), info.y + c.px(26)
        width = info.width - c.px(52)
        news_top = info.bottom
        if self.tab == 1:  # market news at the foot of the panel
            news = self.news()
            lines = [line for headline in news for line in c.wrap(headline.capitalize(), width, 15)][:8]
            h = c.px(22) * max(1, len(lines))
            news_top = info.bottom - c.px(26) - h - c.px(30)
            c.line((x, news_top - c.px(12)), (info.right - c.px(26), news_top - c.px(12)), UI["border_dark"])
            c.text("MARKET NEWS", (x, news_top), 13, UI["text_dim"], "bold")
            yy = news_top + c.px(26)
            for line in lines or ["Markets are quiet"]:
                c.text(line, (x, yy), 15, UI["warning"] if lines else UI["text_dim"])
                yy += c.px(22)
        styles = {"title": (24, "display", 32), "body": (17, "body", 25), "small": (15, "body", 22)}
        for text, color, style in self.info_lines():
            size, weight, step = styles[style]
            for line in c.wrap(text, width, size, weight):
                if y + c.px(step) > news_top - c.px(20):
                    return
                c.text(line, (x, y), size, color, weight)
                y += c.px(step)
            y += c.px(6 if style != "title" else 4)

    def _draw_footer(self, c: Canvas) -> None:
        if self.message_timer > 0:
            a = int(255 * min(1.0, self.message_timer / 0.4))
            tw, th = c.text_size(self.message, 19, "display")
            r = pygame.Rect(c.width // 2 - tw // 2 - c.px(26), c.height - c.px(128), tw + c.px(52), th + c.px(20))
            c.fill_rect(r, UI["panel"], min(225, a), radius=10)
            pygame.draw.rect(c.surface, self.message_color, (r.x, r.y, c.px(4), r.height))
            c.text(self.message, r.center, 19, self.message_color, "display", align="center", valign="middle",
                   alpha=a)
        k = self._key
        if self.depot and self.tab == RIGS_TAB:
            footer_hint(c, [("←→", "tabs"), (k("ui_confirm"), "buy a rig"), (k("ui_drop"), "sell a packed rig"),
                            (k("inventory"), "inventory"), (k("ui_back"), "undock")])
            return
        hints = {0: [(k("ui_confirm"), "buy service")],
                 1: [(k("ui_confirm"), "buy"), (k("ui_drop"), "sell (hold to repeat)")],
                 2: [(k("ui_confirm"), "buy"), (k("ui_drop"), "sell")],
                 3: [(k("ui_confirm"), "fit next tier")],
                 4: [(k("ui_confirm"), "accept / turn in"), (k("ui_drop"), "abandon")],
                 5: [(k("ui_confirm"), "accept"), (k("ui_drop"), "abandon")]}[self.tab]
        footer_hint(c, [("←→", "tabs")] + hints + [(k("inventory"), "inventory"), (k("ui_back"), "undock")])


# Sol's and ε Eridani's depots (the miner update) ---------------------------------------------------------------------
def start_six_axis_docking(app, scene, depot) -> None:  # type: ignore[no-untyped-def]
    """Dock at a Vanecroft depot beside one of Sol's (or ε Eridani's) asteroid fields."""
    session = scene.world.sol

    def open_station() -> None:
        app.scenes.replace(SixAxisDepotScene(app, scene, depot))

    _, _, vel = session.depot_here
    session.ship.vel = tuple(vel)
    scene.autosave(quiet=True)
    app.scenes.push(FadeScene(app, scene, True, open_station, f"DOCKING AT {depot.name.upper()}"))
    app.audio.play("dock")


class SixAxisDepotScene(StationScene):
    """A Vanecroft depot in six-axis space: the depot's screen; undocking leaves the ship beside it."""

    def __init__(self, app, gameplay, depot) -> None:  # type: ignore[no-untyped-def]
        from starbound_remastered.sim.station import six_axis_depot

        session = gameplay.world.sol
        system, station = six_axis_depot(session.system, depot.field_id)
        super().__init__(app, gameplay, system, station)
        self.visit.owner = None  # no civilisation's space: the company's own prices
        self.region = "the main belt" if session.system == "sol" else f"{system.name}'s belts"

    def undock(self) -> None:
        if self.leaving:
            return
        self.leaving = True
        self.world.sol.place_beside_depot()
        app = self.app
        app.scenes.replace(FadeScene(app, self.gameplay, False, app.scenes.pop))
        app.audio.play("undock")
