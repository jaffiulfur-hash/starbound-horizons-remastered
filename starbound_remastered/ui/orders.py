"""Mouse flight: point-and-click orders over the 3D view.

* **Left click** an object to select it; the *Selected item* panel (top right) shows its range and the
  orders that apply, as buttons.
* **Double click** empty space to fly in that direction; double click an object to approach it
  (an asteroid: to mine it).
* **Right click** opens a menu of orders for what is under the cursor (in empty space: fly here, stop).
* **Drag** with the left button to turn the camera around the ship; the **wheel** zooms.

Orders go to :class:`~starbound_remastered.sim.autopilot.Autopilot`, which flies the ship with the same
controls as the keys. Any flight key takes manual control back.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import pygame

from starbound_remastered.content.asteroids import ASTEROID_CLASSES
from starbound_remastered.gfx.camera import FrameView
from starbound_remastered.sim.autopilot import ORDER_LABELS, Order, TargetRef, default_distance, orders_for, resolve
from starbound_remastered.sim.mining import composition_for
from starbound_remastered.sim.universe.planets import equilibrium_temperature
from starbound_remastered.sim.universe.starsystem import Station, contents_of
from starbound_remastered.ui.canvas import Canvas, pulse
from starbound_remastered.ui.theme import PALETTE, UI, Color
from starbound_remastered.core import pointer

CLICK_SLOP = 6           # pixels a press may move and still count as a click
DOUBLE_CLICK_MS = 380
PICK_REACH = 3200.0      # m: rocks further than this from the ship are not picked
POI_PICK_REACH = 5.0e7   # m: points of interest (as far as the HUD names them)
HOVER_INTERVAL = 0.08    # seconds between hover picks
MIN_PICK_PX = 14


@dataclass
class Pick:
    ref: TargetRef
    screen: tuple[float, float]
    radius_px: float
    depth: float
    color: Color
    detail: str = ""


@dataclass
class Menu:
    pos: tuple[int, int]
    target: TargetRef | None
    plane: tuple[float, float] | None
    items: list[str]
    rects: list[pygame.Rect]


def _rock_name(seed: int, radius: float, temperature: float | None, fragment: bool = False) -> tuple[str, Color]:
    comp = composition_for(seed, radius, temperature)
    definition = ASTEROID_CLASSES[comp.asteroid_class]
    return f"{definition.name} {'fragment' if fragment else 'asteroid'}", PALETTE[definition.tint]


class MouseFlight:
    """Selection, picking, the order menu and the Selected item panel for one flight scene."""

    def __init__(self, scene: Any) -> None:
        self.scene = scene
        self.selected: TargetRef | None = None
        self.selected_color: Color = UI["highlight"]
        self.hover: Pick | None = None
        self.menu: Menu | None = None
        self._press: tuple[int, tuple[int, int]] | None = None
        self._dragged = False
        self._last_click: tuple[int, tuple[int, int]] | None = None
        self._hover_time = -1.0
        self._mouse = (0, 0)
        self._buttons: list[tuple[pygame.Rect, str]] = []
        self._panel: pygame.Rect | None = None
        self._names: dict[str, tuple[str, Color]] = {}
        self._alpha = 1.0  # the last frame's interpolation (picking matches what was drawn)

    # Picking ------------------------------------------------------------------------------------------------
    def candidates(self, view: FrameView):  # type: ignore[no-untyped-def]
        """``(ref, x, y, radius, color, detail)`` for everything that can be clicked near the ship."""
        world = self.scene.world
        ship = world.ship.pos
        t = world.render_time(self._alpha)  # where things are drawn (they move ~200 m a physics step)
        destroyed = world.mining.destroyed
        reach2 = PICK_REACH * PICK_REACH
        net = getattr(self.scene.app, "net", None)
        if net is not None:
            for pilot in net.pilots.values():
                yield (TargetRef("pilot", str(pilot.id), pilot.name), pilot.x, pilot.y, 11.0,
                       UI["good"] if pilot.fleet else UI["highlight"], "fleet pilot" if pilot.fleet else "pilot")
        for enemy in world.combat.enemies:
            color = UI["danger"] if enemy.hostile else PALETTE.get(enemy.color, UI["text"])
            yield (TargetRef("enemy", enemy.id, enemy.cls.name), enemy.pos.x, enemy.pos.y, enemy.cls.radius, color,
                   "hostile" if enemy.hostile else "patrol")
        for fragment in world.mining.fragments:
            if fragment.id in destroyed or (fragment.pos - ship).length_squared() > reach2:
                continue
            definition = ASTEROID_CLASSES[fragment.composition.asteroid_class]
            yield (TargetRef("rock", fragment.id, f"{definition.name} fragment"), fragment.pos.x, fragment.pos.y,
                   fragment.radius, PALETTE[definition.tint], "fragment")
        for sector in world.nearby_sectors():
            for system in sector.systems:
                yield (TargetRef("star", system.id, system.name), system.pos.x, system.pos.y, system.star.radius,
                       UI["title"], f"class {system.star.star_class} star")
            for rock in sector.asteroids:
                if rock.id in destroyed or (rock.pos - ship).length_squared() > reach2:
                    continue
                name, color = self._name(rock.id, rock.seed, rock.radius, None)
                yield TargetRef("rock", rock.id, name), rock.pos.x, rock.pos.y, rock.radius, color, "asteroid"
            for poi in sector.pois:
                if (poi.pos - ship).length_squared() <= POI_PICK_REACH * POI_PICK_REACH:
                    yield (TargetRef("poi", poi.id, poi.name), poi.pos.x, poi.pos.y, min(poi.radius, 60.0),
                           UI["highlight"], poi.label)
            for system in sector.systems:
                contents = contents_of(system)
                d = ship.distance_to(system.pos)
                if d > contents.extent + PICK_REACH:
                    continue
                for belt in contents.belts:
                    if not belt.inner - PICK_REACH <= d <= belt.outer + PICK_REACH:
                        continue
                    temp = equilibrium_temperature(system.star.star_class, (belt.inner + belt.outer) / 2)
                    for rock in belt.rocks:
                        if rock.id in destroyed:
                            continue
                        if abs(rock.orbit.radius - d) > PICK_REACH:
                            continue
                        pos = rock.position(system.pos, t)
                        if (pos - ship).length_squared() > reach2:
                            continue
                        name, color = self._name(rock.id, rock.seed, rock.radius, round(temp))
                        yield TargetRef("rock", rock.id, name), pos.x, pos.y, rock.radius, color, "belt asteroid"
                for body in contents.solid_bodies():
                    pos = body.position(system.pos, t)
                    if isinstance(body, Station):
                        yield (TargetRef("body", body.id, body.name, station=True), pos.x, pos.y, body.radius,
                               UI["highlight"], body.label)
                    else:
                        profile = getattr(body, "profile", None)
                        landable = bool(profile is not None and profile.landable)
                        yield (TargetRef("body", body.id, body.name, landable=landable), pos.x, pos.y, body.radius,
                               UI["text_bright"], profile.type_label if profile is not None else "")

    def _name(self, rid: str, seed: int, radius: float, temperature: float | None) -> tuple[str, Color]:
        found = self._names.get(rid)
        if found is None:
            found = _rock_name(seed, radius, temperature)
            if len(self._names) > 4000:
                self._names.clear()
            self._names[rid] = found
        return found

    def pick(self, view: FrameView, sx: float, sy: float) -> Pick | None:
        """The object under a screen point (the nearest to the camera if several overlap)."""
        best: tuple[tuple[int, float], Pick] | None = None
        min_px = MIN_PICK_PX * max(0.75, view.size[1] / 1080)
        for ref, x, y, radius, color, detail in self.candidates(view):
            s = view.project_world(x, y)
            if s is None:
                continue
            rad = max(min_px, radius * view.pixels_per_unit(view.rel(x, y)))
            if (s[0] - sx) ** 2 + (s[1] - sy) ** 2 > rad * rad:
                continue
            # Areas (asteroid fields, nebulae...) only when nothing solid is under the cursor; otherwise
            # the object nearest the camera.
            rank = (1 if ref.kind == "poi" else 0, s[2])
            if best is None or rank < best[0]:
                best = (rank, Pick(ref, (s[0], s[1]), rad, s[2], color, detail))
        return best[1] if best is not None else None

    # Orders --------------------------------------------------------------------------------------------------
    def shift(self, shift) -> None:  # type: ignore[no-untyped-def]
        """The world's floating origin moved: an open menu's point in space moves with it."""
        menu = self.menu
        if menu is not None and menu.plane is not None:
            self.menu = replace(menu, plane=(menu.plane[0] - shift.x, menu.plane[1] - shift.y))

    def give(self, kind: str, target: TargetRef | None, plane: tuple[float, float] | None = None) -> None:
        scene = self.scene
        world = scene.world
        if kind == "align":
            if plane is None:
                return
            direction = pygame.math.Vector2(plane[0] - world.ship.pos.x, plane[1] - world.ship.pos.y)
            if direction.length_squared() < 1e-6:
                return
            scene.autopilot.command(Order("align", direction=direction), world)
            scene.set_destination(plane)
        elif kind == "warp" and target is None:
            if plane is None:
                return
            scene.autopilot.command(Order("warp", point=pygame.math.Vector2(plane), name="deep space"), world)
            scene.set_destination(plane)
        elif kind == "invite":
            net = getattr(scene.app, "net", None)
            if net is not None and target is not None:
                net.say(f"/invite {target.name}")
        elif kind == "stop":
            scene.autopilot.command(Order("stop"), world)
            scene.set_destination(None)
        else:
            if target is None:
                return
            if kind == "mine" and not world.laser.installed:
                scene.notify("NO MINING LASER FITTED", UI["warning"])
                scene.sfx("ui_error")
                return
            scene.autopilot.command(Order(kind, target, distance=default_distance(kind)), world)
            scene.set_destination(None)
            self.select(target)
        scene.sfx("ui_select")

    def select(self, ref: TargetRef | None, color: Color | None = None) -> None:
        self.selected = ref
        if color is not None:
            self.selected_color = color

    # Events --------------------------------------------------------------------------------------------------
    def handle_mouse(self, event: Any, view: FrameView | None) -> bool:
        if view is None:
            return False
        if event.type == pygame.MOUSEMOTION:
            self._mouse = event.pos
            if self._press is not None and self._press[0] == 1:
                start = self._press[1]
                if self._dragged or math.dist(event.pos, start) > CLICK_SLOP:
                    self._dragged = True
                    rel = getattr(event, "rel", (0, 0))
                    self.scene.camera.drag(rel[0], rel[1])
            return True
        if event.type == pygame.MOUSEBUTTONDOWN and event.button in (1, 3):
            self._mouse = event.pos
            if self.menu is not None:
                for rect, kind in zip(self.menu.rects, self.menu.items):
                    if rect.collidepoint(event.pos) and event.button == 1:
                        menu = self.menu
                        self.menu = None
                        self.give(kind, menu.target, menu.plane)
                        self._press = None
                        return True
                self.menu = None
                if event.button == 1:
                    self._press = None
                    return True
            if event.button == 1:
                for rect, kind in self._buttons:
                    if rect.collidepoint(event.pos):
                        self.give(kind, self.selected)
                        self._press = None
                        return True
            self._press = (event.button, event.pos)
            self._dragged = False
            return True
        if event.type == pygame.MOUSEBUTTONUP and event.button in (1, 3):
            press, self._press = self._press, None
            if press is None or press[0] != event.button:
                return True
            if self._dragged:
                self._dragged = False
                return True
            if event.button == 3:
                self.open_menu(view, event.pos)
            else:
                self.click(view, event.pos)
            return True
        return False

    def click(self, view: FrameView, pos: tuple[int, int]) -> None:
        now = pygame.time.get_ticks()
        double = (self._last_click is not None and now - self._last_click[0] <= DOUBLE_CLICK_MS
                  and math.dist(pos, self._last_click[1]) <= CLICK_SLOP * 2)
        self._last_click = None if double else (now, pos)
        hit = self.pick(view, *pos)
        if double:
            if hit is not None:
                self.give("mine" if hit.ref.kind == "rock" else "approach", hit.ref)
            else:
                self.give("align", None, view.screen_to_plane(*pos) or self._fallback_plane(view, pos))
            return
        if hit is not None:
            self.select(hit.ref, hit.color)
            self.scene.sfx("ui_move")
        else:
            self.select(None)

    def _fallback_plane(self, view: FrameView, pos: tuple[int, int]) -> tuple[float, float]:
        """Above the horizon: the ray's direction flattened onto the plane."""
        d = view.ray(*pos)
        flat = math.hypot(d[0], d[2]) or 1.0
        ship = self.scene.world.ship.pos
        return (ship.x + d[0] / flat * 2000.0, ship.y + d[2] / flat * 2000.0)

    def open_menu(self, view: FrameView, pos: tuple[int, int]) -> None:
        hit = self.pick(view, *pos)
        target = hit.ref if hit is not None else None
        if hit is not None:
            self.select(hit.ref, hit.color)
        plane = None if target is not None else (view.screen_to_plane(*pos) or self._fallback_plane(view, pos))
        items = orders_for(target, self.scene.world,
                           pygame.math.Vector2(plane) if plane is not None else None)
        self.menu = Menu(pos, target, plane, items, [])
        self.scene.sfx("ui_move")

    def close(self) -> None:
        self.menu = None
        self._press = None
        self._dragged = False

    # Drawing -------------------------------------------------------------------------------------------------
    def update_hover(self, view: FrameView, time: float) -> None:
        if time - self._hover_time < HOVER_INTERVAL and time >= self._hover_time:
            return
        self._hover_time = time
        if self.menu is not None or self._dragged:
            self.hover = None
            return
        mx, my = self._mouse
        if not (0 <= mx < view.size[0] and 0 <= my < view.size[1]):
            self.hover = None
            return
        self.hover = self.pick(view, mx, my)

    def draw(self, c: Canvas, view: FrameView, alpha: float) -> None:
        self._alpha = alpha
        scene = self.scene
        world = scene.world
        self.update_hover(view, scene.time)
        time = scene.time
        # Hover: thin ring and a name under the cursor.
        hover = self.hover
        if hover is not None and (self.selected is None or hover.ref.id != self.selected.id):
            r = hover.radius_px * 1.15
            if r < 2.0 * max(view.size):
                c.circle(hover.screen, r, hover.color, width=max(1, c.px(1)))
                label = (hover.screen[0], hover.screen[1] - r - c.px(22))
            else:
                # The camera is inside (or against) something that fills the view, such as a field or a cloud
                # seen from within: no ring the size of the sky (pygame cannot draw it either), the name at the
                # cursor.
                label = (self._mouse[0], self._mouse[1] - c.px(30))
            c.text(hover.ref.name, label, 14, hover.color, "medium", align="center", shadow=True)
        # Selection: corner brackets that tick slowly round.
        sel = self.selected
        track = resolve(world, sel, world.render_time(alpha)) if sel is not None else None
        if sel is not None and track is None:
            self.selected = None
            sel = None
        if sel is not None and track is not None:
            s = view.project_world(track.pos.x, track.pos.y)
            if s is not None:
                rad = max(c.px(18), track.radius * view.pixels_per_unit(view.rel(track.pos.x, track.pos.y)) * 1.25)
                color = self.selected_color
                for k in range(4):
                    a = time * 0.8 + k * math.pi / 2
                    c.arc(s[:2], rad, a, a + 0.7, color, 2)
        # The autopilot's goal: a dashed line from the ship towards it.
        self._order_line(c, view, alpha)
        self._selected_panel(c)
        self._status(c)
        if self.menu is not None:
            self._menu(c)

    def _order_line(self, c: Canvas, view: FrameView, alpha: float) -> None:
        scene = self.scene
        world = scene.world
        order = scene.autopilot.order
        if order is None:
            return
        ship, _ = world.ship.interpolated(alpha)
        a = view.project_world(ship.x, ship.y)
        goal = None
        if order.target is not None:
            track = resolve(world, order.target, world.render_time(alpha))
            if track is not None:
                goal = (track.pos.x, track.pos.y)
        elif scene.destination is not None:
            goal = scene.destination
        if a is None or goal is None:
            return
        b = view.project_world(*goal)
        if b is None:
            return
        color = UI["accent"] if order.kind == "mine" else UI["highlight"]
        length = math.dist(a[:2], b[:2])
        if length < 1:
            return
        steps = int(length // c.px(14))
        dx, dy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
        dash = c.px(7)
        offset = (scene.time * c.px(40)) % c.px(14)
        for i in range(steps):
            d0 = i * c.px(14) + offset
            if d0 + dash > length:
                break
            c.line((a[0] + dx * d0, a[1] + dy * d0), (a[0] + dx * (d0 + dash), a[1] + dy * (d0 + dash)), color, 2)
        if order.target is None:
            c.diamond(b[:2], c.px(8), color, width=max(1, c.px(2)))

    def _selected_panel(self, c: Canvas) -> None:
        self._buttons = []
        self._panel = None
        sel = self.selected
        world = self.scene.world
        if sel is None:
            return
        track = resolve(world, sel)
        if track is None:
            return
        ship = world.ship
        w, h = c.px(380), c.px(112)
        rect = pygame.Rect(c.width - c.px(28) - w, c.px(28), w, h)
        c.panel(rect, alpha=175, accent=self.selected_color)
        self._panel = rect
        if hasattr(self.scene, "_hud") and self.scene._hud is not None:
            self.scene._hud._blocks.append(rect)
        x, y = rect.x + c.px(18), rect.y + c.px(12)
        c.text(sel.name.upper(), (x, y), 18, self.selected_color, "display", max_width=w - c.px(140))
        surface = max(0.0, ship.pos.distance_to(track.pos) - track.radius - ship.spec.radius)
        closing = (ship.vel - track.vel).dot((track.pos - ship.pos).normalize()) if surface > 0 else 0.0
        c.text(f"{surface:,.0f} m", (rect.right - c.px(18), y), 18, UI["text_bright"], "display", align="right")
        c.text(f"{'closing' if closing >= 0 else 'opening'} {abs(closing):.0f} m/s", (rect.right - c.px(18), y + c.px(24)),
               13, UI["text_dim"], "condensed", align="right")
        detail = {"rock": "Asteroid · minable", "enemy": "Ship", "poi": "Point of interest",
                  "star": "Star · keep your distance", "pilot": "Pilot · another player"}.get(sel.kind, "")
        if sel.kind == "body":
            detail = "Station · dockable" if sel.station else "World · landable" if sel.landable else "World"
        c.text(detail, (x, y + c.px(26)), 13, UI["text_dim"], "body")
        bx, by = x, rect.bottom - c.px(42)
        mouse = pointer.pos() if pygame.display.get_init() else (-1, -1)
        for kind in orders_for(sel, world):
            label = ORDER_LABELS[kind]
            tw = c.text_size(label, 13, "medium")[0] + c.px(18)
            if bx + tw > rect.right - c.px(12):
                break
            button = pygame.Rect(bx, by, tw, c.px(28))
            active = self.scene.autopilot.order is not None and self.scene.autopilot.order.kind == kind \
                and self.scene.autopilot.order.target is not None and self.scene.autopilot.order.target.id == sel.id
            over = button.collidepoint(mouse)
            c.fill_rect(button, UI["accent"] if active else (255, 255, 255), alpha=110 if active else 46 if over else 22,
                        radius=c.px(6))
            c.text(label, button.center, 13, UI["text_bright"] if active or over else UI["text"], "medium",
                   align="center", valign="middle")
            self._buttons.append((button, kind))
            bx += tw + c.px(6)

    def _status(self, c: Canvas) -> None:
        ap = self.scene.autopilot
        if not ap.active or not ap.status:
            return
        y = c.height - c.px(28) - c.px(250) - c.px(36)
        if self.scene.world.mining_target is not None:
            y -= c.px(134)  # above the mining target panel
        a = int(170 + 85 * pulse(self.scene.time, 1.2))
        color = UI["accent"] if ap.order is not None and ap.order.kind == "mine" else UI["highlight"]
        c.text(f"AUTOPILOT ·  {ap.status}", (c.px(32), y), 16, color, "display", shadow=True, alpha=a)

    def _menu(self, c: Canvas) -> None:
        menu = self.menu
        assert menu is not None
        title = menu.target.name if menu.target is not None else "Space"
        labels = []
        for kind in menu.items:
            label = ORDER_LABELS[kind]
            if kind in ("orbit", "keep_range"):
                label += f"  ({default_distance(kind):.0f} m)"
            labels.append(label)
        w = max([c.text_size(title, 15, "display")[0]] + [c.text_size(l, 15, "medium")[0] for l in labels]) + c.px(40)
        row = c.px(30)
        h = c.px(40) + row * len(labels)
        x = max(c.px(8), min(menu.pos[0] + c.px(4), c.width - w - c.px(8)))
        y = max(c.px(8), min(menu.pos[1] + c.px(4), c.height - h - c.px(8)))
        rect = pygame.Rect(x, y, w, h)
        c.panel(rect, alpha=215, accent=UI["highlight"], radius=8)
        c.text(title.upper(), (x + c.px(16), y + c.px(10)), 15, UI["title"], "display")
        mouse = pointer.pos() if pygame.display.get_init() else (-1, -1)
        menu.rects = []
        for i, label in enumerate(labels):
            item = pygame.Rect(x + c.px(6), y + c.px(36) + i * row, w - c.px(12), row - c.px(2))
            if item.collidepoint(mouse):
                c.fill_rect(item, UI["highlight"], alpha=60, radius=c.px(5))
            c.text(label, (item.x + c.px(10), item.centery), 15, UI["text_bright"], "medium", valign="middle")
            menu.rects.append(item)
