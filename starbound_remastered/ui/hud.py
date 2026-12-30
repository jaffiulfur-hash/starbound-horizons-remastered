"""The flight HUD: ship status, location, scan readout, notices, prompts, and markers on 3D objects.

Everything the original HUD showed is here, re-laid out for a high-resolution chase view:

* bottom left: speed, drive state and the five ship systems (fuel, power, hull, shield, oxygen)
* bottom right: cargo, mining laser, cannon, credits
* top left: galaxy, sector, territory, current system
* right: survey scan of the nearest world
* centre: notices, hostiles warning, the landing/docking prompt, the jump drive, controls hint
* in the scene: names on nearby stars, worlds and stations; brackets on the mining target and on
  enemies; markers or edge arrows for home, the route, missions, hostiles, the nearest star and the nearest
  asteroid field and Vanecroft depot (amber)
"""

from __future__ import annotations

import math
from typing import Any

import pygame

from starbound_remastered.content.asteroids import ASTEROID_CLASSES
from starbound_remastered.content.biomes import BIOMES, HAZARDS
from starbound_remastered.content.company import AMBER
from starbound_remastered.content.resources import resource
from starbound_remastered.content.upgrades import upgrade
from starbound_remastered.core.input import display_key_name
from starbound_remastered.core.units import AU, distance as fmt_distance
from starbound_remastered.gfx.camera import FrameView
from starbound_remastered.sim import mining_sites
from starbound_remastered.sim.missions import RESCUE_SECONDS
from starbound_remastered.sim.scale import mass_label
from starbound_remastered.sim.survival import STAR_HEAT_INSOLATION
from starbound_remastered.sim.universe.starsystem import Station
from starbound_remastered.ui.canvas import Canvas, pulse
from starbound_remastered.ui.theme import PALETTE, UI, Color

LABEL_RANGE = 5.0e7               # m: points of interest are named within 50,000 km
STAR_LABEL_RANGE = 9.0e16         # m: stars within about one sector (ten light-years)
BODY_LABEL_RANGE = 0.5 * AU       # m: planets, moons and stations


def key_for(app: Any, action: str) -> str:
    names = app.input_map.keys_for_action(action) if app.input_map else []
    return display_key_name(names[0]) if names else "?"


class FlightHud:
    def __init__(self, scene: Any) -> None:
        self.scene = scene
        self._labels: list[pygame.Rect] = []
        self._blocks: list[pygame.Rect] = []

    # Entry ------------------------------------------------------------------------------------------------
    def draw(self, c: Canvas, view: FrameView, alpha: float, top: bool = True) -> None:
        scene = self.scene
        world = scene.world
        self._labels = []
        self._blocks = []
        self._world_labels(c, view, alpha)
        self._targets(c, view, alpha)
        self._markers(c, view, alpha)
        if not top:
            return  # a menu is open over the flight: only the scene markers stay
        self._status(c)
        self._loadout(c)
        if getattr(scene, "scanner", False):
            self._particle_scanner(c)
        self._location(c)
        self._scan(c)
        top = self._story(c)
        self._sidequests(c, top)
        self._centre(c, view, alpha)
        if world.systems.lost:
            return

    # Panels -----------------------------------------------------------------------------------------------
    def _story(self, c: Canvas) -> int:
        """The story objective, top right: the chapter and what to do next. Returns the y below it."""
        world = self.scene.world
        story = world.story
        m = c.px(28)
        if not story.enabled or story.finished or not story.started:
            return m
        text = story.objective(world)
        if not text:
            return m
        chapter = story.current
        m = c.px(28)
        w = c.px(400)
        lines = c.wrap(text, w - c.px(36), 16, "medium")[:3]
        h = c.px(46) + len(lines) * c.px(21)
        rect = pygame.Rect(c.width - m - w, m, w, h)
        c.panel(rect, alpha=165, accent=PALETTE["gold"])
        self._blocks.append(rect)
        x = rect.x + c.px(18)
        c.text(f"CHAPTER {chapter.number} · {chapter.title.upper()}", (x, rect.y + c.px(12)), 13, PALETTE["gold"],
               "condensed")
        for i, line in enumerate(lines):
            c.text(line, (x, rect.y + c.px(34) + i * c.px(21)), 16, UI["text_bright"], "medium")
        return rect.bottom + c.px(10)

    def _sidequests(self, c: Canvas, top: int) -> None:
        """Side quest objectives, under the story's: one small panel each."""
        world = self.scene.world
        m, w = c.px(28), c.px(400)
        y = top
        for quest, text in world.sidequests.objectives(world):
            lines = c.wrap(text, w - c.px(36), 15, "medium")[:2]
            h = c.px(40) + len(lines) * c.px(20)
            rect = pygame.Rect(c.width - m - w, y, w, h)
            c.panel(rect, alpha=150, accent=PALETTE["teal"])
            self._blocks.append(rect)
            x = rect.x + c.px(18)
            c.text(f"SIDE QUEST · {quest.title.upper()}", (x, rect.y + c.px(10)), 12, PALETTE["teal"], "condensed",
                   max_width=w - c.px(36))
            for i, line in enumerate(lines):
                c.text(line, (x, rect.y + c.px(30) + i * c.px(20)), 15, UI["text_bright"], "medium")
            y = rect.bottom + c.px(8)
        hail = world.sidequests.hail
        if hail is not None:
            from starbound_remastered.scenes.station import key_name

            rect = pygame.Rect(c.width - m - w, y, w, c.px(44))
            blink = int(self.scene.time * 2.5) % 2 == 0 if hasattr(self.scene, "time") else True
            c.panel(rect, alpha=170, accent=PALETTE["teal"])
            self._blocks.append(rect)
            c.circle((rect.x + c.px(20), rect.centery), c.px(5), UI["danger"] if blink else UI["text_dim"])
            c.text(f"HAIL: {hail.definition.giver.name.upper()}  ·  {key_name(self.scene.app, 'hail', 'H')} TO ANSWER",
                   (rect.x + c.px(36), rect.centery), 14, UI["text_bright"], "condensed", valign="middle",
                   max_width=w - c.px(50))

    def _status(self, c: Canvas) -> None:
        world = self.scene.world
        ship = world.ship
        systems = world.systems
        m = c.px(28)
        w, h = c.px(420), c.px(250)
        rect = pygame.Rect(m, c.height - m - h, w, h)
        c.panel(rect, alpha=170)
        self._blocks.append(rect)
        # Speed: relative to the local frame (a station or world nearby), effective in cruise.
        from starbound_remastered.ui import units

        x, y = rect.x + c.px(24), rect.y + c.px(18)
        drive = world.cruise
        if drive.folded:
            number, unit = units.speed_parts(drive.speed)
        else:
            number, unit = units.speed_parts(ship.rel_speed)
        c.text(number, (x, y), 52, UI["text_bright"], "display")
        sw = c.text_size(number, 52, "display")[0]
        frame = f"REL {ship.frame_name.upper()}" if ship.frame_name and not drive.folded else ""
        c.text(unit, (x + sw + c.px(8), y + c.px(30)), 16, UI["text_dim"], "medium")
        if frame:
            c.text(frame, (x + sw + c.px(8), y + c.px(10)), 11, UI["text_dim"], "condensed",
                   max_width=rect.right - x - sw - c.px(150))
        state = "BRAKING" if ship.braking else "REVERSE" if ship.reversing else "THRUST" if ship.thrusting else "DRIFT"
        if world.warp.in_warp:
            state = "WARP"
        elif world.warp.active or drive.state == "spool":
            state = "SPOOLING"
        elif drive.folded:
            state = "CRUISE" if drive.state == "cruise" else "DROPPING"
        c.text(state, (rect.right - c.px(24), y + c.px(6)), 18, UI["accent"] if state != "DRIFT" else UI["text_dim"],
               "display", align="right")
        if drive.folded:
            detail = f"γ {drive.gamma:0.2f} · SET {drive.throttle:0.2f} c"
        else:
            detail = f"HDG {ship.heading_degrees:05.1f}° · {units.accel(ship.accel.length())}"
        c.text(detail, (rect.right - c.px(24), y + c.px(32)), 15, UI["text_dim"], "condensed", align="right")
        assist = ("FA ORBIT" if ship.orbit_keeping else "FA ON") if ship.assist else "FA OFF"
        c.text(assist, (rect.right - c.px(24), y + c.px(50)), 12, UI["good"] if ship.assist else UI["warning"],
               "bold", align="right")
        if drive.folded:
            frac = drive.beta
        else:
            frac = ship.rel_speed / ship.spec.max_speed
        c.bar(pygame.Rect(x, y + c.px(64), w - c.px(120), c.px(6)), min(1.0, frac),
              PALETTE["sky"] if world.warp.active or drive.active else UI["highlight"])
        # Systems.
        alerts = dict(systems.alerts())
        blink = int(self.scene.time * 4) % 2 == 0
        rows = (("fuel", "FUEL", systems.fuel, UI["highlight"]), ("energy", "POWER", systems.energy, PALETTE["lime"]),
                ("hull", "HULL", systems.hull, UI["good"]), ("shield", "SHIELD", systems.shield, UI["shield"]),
                ("oxygen", "O₂", systems.oxygen, PALETTE["ice"]))
        ry = y + c.px(86)
        for i, (key, label, gauge, color) in enumerate(rows):
            yy = ry + i * c.px(26)
            level = alerts.get(key, "")
            alarm = level in ("critical", "empty") or (level == "low" and blink)
            bar_color = UI["danger"] if level in ("critical", "empty") else UI["warning"] if level else color
            c.text(label, (x, yy), 16, UI["danger"] if alarm and blink else UI["text"], "medium")
            c.bar(pygame.Rect(x + c.px(76), yy + c.px(6), w - c.px(170), c.px(9)), gauge.fraction, bar_color)
            c.text(f"{gauge.value:3.0f}", (rect.right - c.px(24), yy), 16, UI["text_dim"], "medium", align="right")
        status = ""
        if world.insolation > STAR_HEAT_INSOLATION:
            status = "HULL HEATING — MOVE AWAY!" if blink else ""
        elif systems.repairing:
            status = f"REPAIRING {systems.repair_timer:.1f}s"
        elif world.scooping:
            status = "SCOOPING FUEL"
        elif systems.reserve_fuel <= 0 and not systems.fuel.empty:
            status = "ON RESERVE FUEL"
        if status:
            c.text(status, (rect.centerx, rect.y - c.px(26)), 18, UI["accent"], "display", align="center",
                   shadow=True)

    def _particle_scanner(self, c: Canvas) -> None:
        """The particle scanner's legend and readout (above the loadout): every kind the star sends out,
        colour-coded as drawn, with its flux at the ship."""
        from starbound_remastered.gfx import starfx
        from starbound_remastered.sim import stellar
        from starbound_remastered.ui import units

        world = self.scene.world
        got = stellar.reading(world)
        m = c.px(28)
        w, h = c.px(360), c.px(300)
        rect = pygame.Rect(c.width - m - w, c.height - m - c.px(168) - c.px(12) - h, w, h)
        c.panel(rect, alpha=180, accent=PALETTE["lime"])
        self._blocks.append(rect)
        x, y = rect.x + c.px(20), rect.y + c.px(14)
        c.text("PARTICLE SCANNER", (x, y), 14, UI["text_bright"], "bold")
        if got is None:
            c.text("NO STAR IN RANGE", (x, y + c.px(26)), 13, UI["text_dim"], "condensed")
            return
        system, f = got
        c.text(f"{system.name.upper()} · CLASS {system.star.star_class} · {system.star.temperature:,} K",
               (rect.right - c.px(20), y + c.px(2)), 11, UI["text_dim"], "condensed", align="right",
               max_width=w - c.px(170))

        def swatch(kind: int) -> tuple[int, int, int]:
            r, g, b = starfx.SCANNER_COLORS[kind]
            return (int(255 * r ** (1 / 2.2)), int(255 * g ** (1 / 2.2)), int(255 * b ** (1 / 2.2)))

        rows = (
            (starfx.P_PHOTON, "Photons", f"{units.sci(f.photons)} /cm²s", f"{f.light_w:,.0f} W/m²"),
            (starfx.P_NEUTRINO, "Neutrinos", f"{units.sci(f.neutrinos)} /cm²s", "pass through"),
            (starfx.P_PROTON, "Wind protons", f"{units.sci(f.wind_protons)} /cm²s",
             f"{f.wind_kms:,.0f} km/s" if f.wind_kms else "no wind"),
            (starfx.P_ELECTRON, "Wind electrons", f"{units.sci(f.wind_electrons)} /cm²s", f"{f.wind_density:0.2g} /cm³"),
            (starfx.P_ION, "Alphas, heavy ions", f"{units.sci(f.wind_ions)} /cm²s", ""),
            (starfx.P_SEP_PROTON, "SEP protons", f"{units.sci(f.sep_protons)} pfu", ">10 MeV"),
            (starfx.P_SEP_ELECTRON, "SEP electrons", f"{units.sci(f.sep_electrons)} /cm²s·sr", ">2 MeV"),
            (starfx.P_SEP_ION, "SEP heavy ions", f"{units.sci(f.sep_ions)} /cm²s·sr", ""),
        )
        yy = y + c.px(30)
        for kind, label, value, extra in rows:
            c.circle((x + c.px(5), yy + c.px(8)), c.px(5), swatch(kind))
            c.text(label, (x + c.px(18), yy), 13, UI["text"], "medium")
            c.text(value, (rect.right - c.px(20), yy), 13, UI["text_bright"], "condensed", align="right")
            if extra:
                c.text(extra, (x + c.px(18), yy + c.px(15)), 10, UI["text_dim"], "condensed")
            yy += c.px(29)
        storm = f.sep_protons >= 10.0
        flare = f"FLARE {f.flare} IN PROGRESS" if f.flare else "QUIET"
        if storm:
            flare = f"RADIATION STORM S{1 + min(4, int(math.log10(max(f.sep_protons, 10.0))) - 1)}" + \
                (f" · FLARE {f.flare}" if f.flare else "")
        c.text(flare, (x, rect.bottom - c.px(22)), 12, UI["danger"] if storm else UI["warning"] if f.flare
               else UI["good"], "bold")

    def _loadout(self, c: Canvas) -> None:
        world = self.scene.world
        ship = world.ship
        m = c.px(28)
        w, h = c.px(360), c.px(168)
        rect = pygame.Rect(c.width - m - w, c.height - m - h, w, h)
        c.panel(rect, alpha=170)
        self._blocks.append(rect)
        x, y = rect.x + c.px(22), rect.y + c.px(18)
        c.text(f"{world.credits:,} CR", (rect.right - c.px(22), y - c.px(2)), 22, UI["title"], "display",
               align="right")
        c.text("LOADOUT", (x, y + c.px(2)), 14, UI["text_dim"], "bold")
        cargo = ship.cargo
        rows = []
        rows.append(("CARGO", cargo.fill, UI["danger"] if cargo.free_mass < 1.0 else UI["good"],
                     f"{cargo.mass:.0f}/{cargo.capacity:.0f} t"))
        laser = world.laser
        state = "NONE" if not laser.installed else "LOCKED" if laser.overheated else \
            "FIRING" if laser.firing else "READY"
        rows.append(("LASER", laser.heat / 100.0, UI["danger"] if laser.overheated or laser.heat > 75 else UI["warning"],
                     state))
        cannon = world.cannon
        if cannon.installed:
            ready = 1.0 - cannon.timer / cannon.cooldown if cannon.cooldown > 0 else 1.0
            name = upgrade("weapons").tiers[world.upgrades.tier("weapons")].name.upper()
            rows.append(("CANNON", ready, UI["accent"], name))
        else:
            rows.append(("CANNON", 0.0, UI["text_dim"], "NONE"))
        for i, (label, frac, color, value) in enumerate(rows):
            yy = y + c.px(38) + i * c.px(36)
            c.text(label, (x, yy), 16, UI["text"], "medium")
            c.text(value, (rect.right - c.px(22), yy), 15, UI["text_dim"], "condensed", align="right")
            c.bar(pygame.Rect(x, yy + c.px(22), w - c.px(44), c.px(5)), frac, color)

    def _location(self, c: Canvas) -> None:
        world = self.scene.world
        x, y = c.px(32), c.px(28)
        c.text(world.galaxy.name.upper(), (x, y), 26, UI["highlight"], "display", shadow=True)
        c.text(f"Sector {world.current_sector.label()}   ·   seed {self.scene.seed}", (x, y + c.px(36)), 16,
               UI["text_dim"], "body", shadow=True)
        territory = world.territory
        if territory is not None:
            c.text(f"{territory.name} — {world.diplomacy.label(territory.id)}", (x, y + c.px(60)), 17,
                   PALETTE[territory.color], "medium", shadow=True)
        else:
            c.text("Unclaimed space", (x, y + c.px(60)), 17, UI["text_dim"], "medium", shadow=True)
        current = world.current_system()
        if current is not None:
            contents = world.system_contents(current)
            n_p, n_s = len(contents.planets), len(contents.stations)
            c.text(f"{current.name.upper()} SYSTEM", (x, y + c.px(92)), 20, UI["title"], "display", shadow=True)
            c.text(f"{n_p} planet{'s' if n_p != 1 else ''} · {n_s} station{'s' if n_s != 1 else ''}",
                   (x, y + c.px(120)), 15, UI["text_dim"], "body", shadow=True)
        self._blocks.append(pygame.Rect(0, 0, c.px(480), c.px(170)))

    def _scan(self, c: Canvas) -> None:
        reading = self.scene.scan_reading
        if reading is None:
            return
        p = reading.profile
        w = c.px(380)
        lines: list[tuple[str, Color, float, str]] = [
            (reading.name.upper(), UI["title"], 20, "display"),
            (f"{reading.kind.capitalize()} · {p.type_label}", UI["highlight"], 16, "medium"),
            (f"{p.temperature_c:+d} °C    {p.gravity:.2f} g", UI["text"], 15, "body"),
            (f"Radius {reading.radius / 1000:,.0f} km    {mass_label(reading.mass)}", UI["text"], 15, "body"),
        ]
        atm = p.atmosphere
        lines.append((f"Atmosphere: {atm.label}" + ("" if atm.kind in ("none", "dense") else f" ({atm.pressure:.2f} atm)"),
                      UI["text"], 15, "body"))
        biomes = ", ".join(f"{BIOMES[b.biome].name} {round(b.coverage * 100)}%" for b in p.biomes)
        lines.append((biomes, UI["text_dim"], 14, "condensed"))
        res = ", ".join(resource(d.resource).name for d in p.deposits)
        lines.append((f"Resources: {res}" if res else "No resources detected", UI["good"], 14, "condensed"))
        if p.hazards:
            worst = p.hazards[0]
            more = f"  (+{len(p.hazards) - 1} more)" if len(p.hazards) > 1 else ""
            lines.append((f"Hazard: {HAZARDS[worst.kind].name} {round(worst.severity * 100)}%{more}",
                          UI["danger"] if worst.severity >= 0.66 else UI["warning"], 15, "medium"))
        else:
            lines.append(("No hazards detected", UI["good"], 15, "medium"))
        surface = "Solid surface" if p.landable else "No solid surface"
        if p.habitability > 0:
            surface += f" · habitability {round(p.habitability * 100)}%"
        lines.append((surface, UI["text"] if p.landable else UI["warning"], 15, "body"))
        line_h = c.px(26)
        h = c.px(28) + line_h * len(lines)
        rect = pygame.Rect(c.width - c.px(28) - w, c.px(150), w, h)
        c.panel(rect, alpha=165, accent=UI["title"])
        self._blocks.append(rect)
        for i, (text, color, size, weight) in enumerate(lines):
            c.text(text, (rect.x + c.px(20), rect.y + c.px(16) + i * line_h), size, color, weight,
                   max_width=w - c.px(36))

    def _centre(self, c: Canvas, view: FrameView, alpha: float) -> None:
        scene = self.scene
        world = scene.world
        app = scene.app
        mid = c.width // 2
        # Notices, newest first.
        y = c.px(40)
        hostiles = len(world.combat.hostiles)
        if hostiles:
            a = int(140 + 115 * pulse(scene.time, 1.5))
            c.text(f"⚠  HOSTILES: {hostiles}", (mid, y), 24, UI["danger"], "display", align="center", shadow=True,
                   alpha=a)
            y += c.px(40)
        for i, n in enumerate(reversed(scene.notices)):
            fade = min(1.0, n.time_left / 0.6, (n.total - n.time_left) / 0.15 + 0.2)
            size = 22 if i == 0 else 17
            r = c.text(n.text, (mid, y), size, n.color, "display" if i == 0 else "medium", align="center",
                       shadow=True, alpha=int(255 * max(0.0, min(1.0, fade))))
            y = r.bottom + c.px(6)
        if world.stranded():
            c.text(f"STRANDED — {key_for(app, 'interact')}: CALL A RESCUE TUG", (mid, y + c.px(10)), 20,
                   UI["danger"], "display", align="center", shadow=True)
        # Bottom centre: prompt, jump drive, ore feed, hint.
        base = c.height - c.px(70)
        landing = scene._landing
        if landing.reason and landing.target_id:
            text = landing.reason.replace("E:", f"{key_for(app, 'interact')}:", 1) if landing.allowed else landing.reason
            c.text(text, (mid, base - c.px(80)), 22, UI["good"] if landing.allowed else UI["warning"], "display",
                   align="center", shadow=True)
        rig_kind, rig_text = getattr(scene, "_rig_hint", ("", ""))
        if rig_text and not (landing.reason and landing.target_id):
            c.text(f"{key_for(app, 'interact')}: {rig_text}" if rig_kind else rig_text, (mid, base - c.px(80)), 20,
                   PALETTE["gold"] if rig_kind else UI["warning"], "display", align="center", shadow=True)
        self._jump(c, mid, base - c.px(130))
        self._warp(c, mid, base - c.px(190))
        for i, line in enumerate(scene.feed):
            c.text(f"+{line.count} {resource(line.resource).name}", (mid + c.px(90), c.height // 2 - c.px(30) - i * c.px(24)),
                   17, line.color, "medium", shadow=True)
        if scene.time < 14.0:
            k = lambda a: key_for(app, a)  # noqa: E731
            if getattr(scene, "mouse_mode", False):
                parts = [("Click", "select"), ("Double-click", "fly / mine"), ("Right-click", "orders"),
                         ("Drag", "camera"), ("Wheel", "zoom"), (f"{k('thrust')}{k('rotate_left')}{k('reverse')}"
                                                                 f"{k('rotate_right')}", "manual")]
            else:
                parts = [(f"{k('thrust')}/{k('reverse')}", "thrust"),
                         (f"{k('rotate_left')}/{k('rotate_right')}", "turn"), (k("brake"), "brake"), (k("mine"), "mine")]
            if world.cannon.installed:
                parts.append((k("fire"), "fire"))
            parts += [(k("interact"), "land / dock"), (k("map"), "map"), (k("mining_site"), "mining site"),
                      (k("inventory"), "cargo")]
            if getattr(scene, "multiplayer", False):
                parts.append((k("chat"), "chat"))
            parts.append((k("pause"), "pause"))
            self._hint_row(c, parts, c.height - c.px(36))
        if world.mining_target is not None:
            self._target_panel(c)

    def _hint_row(self, c: Canvas, parts: list[tuple[str, str]], y: int) -> None:
        widths = []
        for key, label in parts:
            kw = c.text_size(key, 14, "bold")[0] + c.px(14)
            lw = c.text_size(label, 14, "body")[0]
            widths.append(kw + c.px(6) + lw + c.px(22))
        x = c.width // 2 - sum(widths) // 2
        alpha = 255 if self.scene.time < 12 else int(255 * max(0.0, (14 - self.scene.time) / 2))
        for (key, label), w in zip(parts, widths):
            r = c.key_cap(key, (x, y), 14)
            c.text(label, (r.right + c.px(6), r.centery), 14, UI["text"], "body", valign="middle", alpha=alpha)
            x += w

    def _warp(self, c: Canvas, mid: int, y: int) -> None:
        drive = self.scene.world.warp
        if not drive.active:
            return
        w = c.px(420)
        if drive.in_warp:
            title = f"WARP · {drive.name.upper()}"
            sub = f"{drive.speed:,.0f} m/s   ·   {fmt_distance(drive.remaining)} to go"
            frac = drive.progress
        else:
            title = "WARP DRIVE SPOOLING"
            sub = f"bubble forming · {drive.name}"
            frac = drive.spool
        c.text(title, (mid, y - c.px(30)), 20, PALETTE["sky"], "display", align="center", shadow=True)
        c.bar(pygame.Rect(mid - w // 2, y, w, c.px(6)), frac, PALETTE["sky"])
        c.text(sub, (mid, y + c.px(12)), 14, UI["text_dim"], "medium", align="center", shadow=True)

    def _jump(self, c: Canvas, mid: int, y: int) -> None:
        world = self.scene.world
        if world.jump_charge is not None and world.jump_leg is not None:
            done = min(1.0, world.jump_charge / world.jump_charge_needed)
            leg = world.jump_leg
            story = leg.kind == "story"
            title = (f"STORY JUMP TO {leg.waypoint.upper()} — {leg.sectors:.1f} SECTORS" if story else
                     f"JUMP DRIVE CHARGING — {leg.sectors:.1f} SECTORS")
            color = PALETTE["gold"] if story else UI["highlight"]
            c.text(title, (mid, y - c.px(30)), 20, color, "display", align="center", shadow=True)
            c.bar(pygame.Rect(mid - c.px(200), y, c.px(400), c.px(8)), done, color)
            return
        self._story_jump_hint(c, mid, y + c.px(26))
        if not world.nav.route:
            return
        leg, reason = self.scene.jump_status()
        if leg is None:
            return
        if reason:
            c.text(reason, (mid, y), 17, UI["text_dim"], "medium", align="center", shadow=True)
        else:
            c.text(f"{key_for(self.scene.app, 'jump')}: JUMP {leg.sectors:.1f} SECTORS ({leg.fuel:.0f} FUEL)", (mid, y),
                   20, UI["good"], "display", align="center", shadow=True)

    def _story_jump_hint(self, c: Canvas, mid: int, y: int) -> None:
        """Offer the story jump while there is an objective elsewhere to jump to."""
        world = self.scene.world
        if world.warp.active or world.cruise.active:
            return
        leg, reason = world.story_jump_status()
        if leg is None or reason:
            return
        found = world.story_objective()
        what = found[0] if found is not None else "STORY"
        c.text(f"{key_for(self.scene.app, 'story_jump')}: {what} JUMP TO {leg.waypoint.upper()} · "
               f"{leg.sectors:.1f} SECTORS ({leg.fuel:.0f} FUEL)", (mid, y), 16, PALETTE["gold"], "medium",
               align="center", shadow=True)

    def _target_panel(self, c: Canvas) -> None:
        world = self.scene.world
        target = world.mining_target
        comp = target.composition
        definition = ASTEROID_CLASSES[comp.asteroid_class]
        remaining = world.mining.remaining(target.id, comp)
        names = ", ".join(resource(r).name for r in comp.main_resources())
        w, h = c.px(360), c.px(118)
        rect = pygame.Rect(c.px(28), c.height - c.px(28) - c.px(250) - c.px(16) - h, w, h)
        c.panel(rect, alpha=170, accent=PALETTE[definition.tint])
        x, y = rect.x + c.px(20), rect.y + c.px(14)
        c.text(f"{definition.name} {'fragment' if target.kind == 'fragment' else 'asteroid'}", (x, y), 18,
               PALETTE[definition.tint], "display")
        c.text(f"Ore {remaining}/{comp.total}   ·   range {fmt_distance(target.distance)}", (x, y + c.px(30)), 15,
               UI["text"])
        c.text(names, (x, y + c.px(54)), 14, UI["text_dim"], "condensed", max_width=w - c.px(40))
        c.bar(pygame.Rect(x, y + c.px(80), w - c.px(40), c.px(5)), remaining / max(1, comp.total), UI["accent"])

    # In-scene markers -------------------------------------------------------------------------------------
    def _place(self, rect: pygame.Rect) -> pygame.Rect | None:
        for _ in range(8):
            if not any(rect.colliderect(o) for o in self._labels + self._blocks):
                self._labels.append(rect)
                return rect
            rect = rect.move(0, rect.height + 2)
        return None

    def _label(self, c: Canvas, x: float, y: float, title: str, sub: str, color: Color, distance: float | None) -> None:
        tw = max(c.text_size(title, 16, "display")[0], c.text_size(sub, 13, "body")[0]) + c.px(12)
        rect = pygame.Rect(round(x - tw / 2), round(y), tw, c.px(40))
        spot = self._place(rect)
        if spot is None:
            return
        c.text(title, (spot.centerx, spot.y), 16, color, "display", align="center", shadow=True)
        detail = f"{sub} · {fmt_distance(distance)}" if distance is not None and sub else sub
        c.text(detail, (spot.centerx, spot.y + c.px(20)), 13, UI["text_dim"], "body", align="center", shadow=True)

    def _world_labels(self, c: Canvas, view: FrameView, alpha: float) -> None:
        world = self.scene.world
        ship = world.ship.pos
        sim_t = world.render_time(alpha)
        sectors = world.nearby_sectors()
        for sector in sectors:
            for system in sector.systems:
                d = ship.distance_to(system.pos)
                s = view.project_world(system.pos.x, system.pos.y, system.star.radius * 1.3)
                if d - system.star.radius < STAR_LABEL_RANGE and s is not None \
                        and 0 <= s[0] <= c.width and 0 <= s[1] <= c.height:
                    self._label(c, s[0], s[1] - c.px(46), system.name.upper(), f"Class {system.star.star_class} "
                                f"{system.star.info.label.lower()}", UI["title"], d)
                contents = world.system_contents(system)
                if d - contents.extent > BODY_LABEL_RANGE:
                    continue
                for body in contents.solid_bodies():
                    pos = body.position(system.pos, sim_t)
                    bd = ship.distance_to(pos)
                    if bd - body.radius > BODY_LABEL_RANGE:
                        continue
                    s = view.project_world(pos.x, pos.y, body.radius * 1.15)
                    if s is None or not (0 <= s[0] <= c.width and 0 <= s[1] <= c.height):
                        continue
                    if isinstance(body, Station):
                        self._label(c, s[0], s[1] - c.px(46), body.name, body.label, UI["highlight"], bd)
                    else:
                        profile = getattr(body, "profile", None)
                        sub = profile.type_label if profile is not None else ""
                        self._label(c, s[0], s[1] - c.px(46), body.name, sub, UI["text_bright"], bd)
            for poi in sector.pois:
                d = ship.distance_to(poi.pos)
                if d - poi.radius > LABEL_RANGE:
                    continue
                s = view.project_world(poi.pos.x, poi.pos.y, min(poi.radius, 60) + 6)
                if s is None or not (0 <= s[0] <= c.width and 0 <= s[1] <= c.height):
                    continue
                self._label(c, s[0], s[1] - c.px(46), poi.name.upper(), poi.label, UI["highlight"], d)

    def _targets(self, c: Canvas, view: FrameView, alpha: float) -> None:
        world = self.scene.world
        target = world.mining_target
        dt = world.step_dt
        if target is not None:
            centre = target.pos - target.vel * dt * (1 - alpha)
            s = view.project_world(centre.x, centre.y)
            if s is not None:
                rad = max(c.px(16), target.radius * view.pixels_per_unit(view.rel(centre.x, centre.y)) * 1.2)
                color = PALETTE[ASTEROID_CLASSES[target.composition.asteroid_class].tint]
                rect = pygame.Rect(round(s[0] - rad), round(s[1] - rad), round(rad * 2), round(rad * 2))
                c.brackets(rect, color, 12, 2)
                remaining = world.mining.remaining(target.id, target.composition)
                c.bar(pygame.Rect(rect.x, rect.bottom + c.px(6), rect.width, c.px(4)),
                      remaining / max(1, target.composition.total), UI["accent"])
        for enemy in world.combat.enemies:
            pos = enemy.prev_pos.lerp(enemy.pos, alpha)
            s = view.project_world(pos.x, pos.y)
            if s is None or not (0 <= s[0] <= c.width and 0 <= s[1] <= c.height):
                continue
            rad = max(c.px(18), enemy.cls.radius * view.pixels_per_unit(view.rel(pos.x, pos.y)) * 1.6)
            color = UI["danger"] if enemy.hostile else PALETTE.get(enemy.color, UI["text"])
            rect = pygame.Rect(round(s[0] - rad), round(s[1] - rad), round(rad * 2), round(rad * 2))
            c.brackets(rect, color, 10, 2)
            if enemy.hull < enemy.max_hull or enemy.shield < enemy.max_shield:
                bw = max(c.px(60), rect.width)
                bar = pygame.Rect(round(s[0] - bw / 2), rect.y - c.px(12), bw, c.px(4))
                c.bar(bar, enemy.hull / enemy.max_hull, UI["danger"])
                if enemy.max_shield > 0:
                    c.bar(bar.move(0, -c.px(6)), enemy.shield / enemy.max_shield, UI["shield"])
            c.text(enemy.cls.name, (s[0], rect.bottom + c.px(4)), 13, color, "medium", align="center", shadow=True)
        # The traffic at stations: who it is and what it is doing.
        for craft in world.traffic.ships:
            pos = craft.prev_pos.lerp(craft.pos, alpha)
            s = view.project_world(pos.x, pos.y)
            if s is None or not (0 <= s[0] <= c.width and 0 <= s[1] <= c.height):
                continue
            cls = craft.call.cls
            rad = max(c.px(16), cls.radius * view.pixels_per_unit(view.rel(pos.x, pos.y)) * 1.4)
            rect = pygame.Rect(round(s[0] - rad), round(s[1] - rad), round(rad * 2), round(rad * 2))
            c.brackets(rect, UI["text_dim"], 8, 1)
            c.text(f"{cls.name} {craft.call.name}", (s[0], rect.bottom + c.px(4)), 13, UI["text"], "medium",
                   align="center", shadow=True)
            c.text(craft.status.capitalize(), (s[0], rect.bottom + c.px(21)), 13, UI["text_dim"], "condensed",
                   align="center", shadow=True)
        # Rescue wrecks.
        for mission in world.missions.active:
            if mission.kind != "rescue" or mission.target_pos is None or mission.progress >= RESCUE_SECONDS:
                continue
            here = world.local(pygame.math.Vector2(mission.target_pos))  # missions keep galactic places
            s = view.project_world(here.x, here.y, 14)
            if s is None or not (0 <= s[0] <= c.width and 0 <= s[1] <= c.height):
                continue
            c.text(f"DISTRESS: {mission.target_name}", (s[0], s[1] - c.px(26)), 15, UI["danger"], "display",
                   align="center", shadow=True)
            if mission.progress > 0:
                c.arc((s[0], s[1]), c.px(28), 0, mission.progress / RESCUE_SECONDS * 2 * math.pi, UI["good"], 3)

    def _markers(self, c: Canvas, view: FrameView, alpha: float) -> None:
        world = self.scene.world
        ship = world.ship.pos
        if world.home is not None:
            self._pointer(c, view, world.home_pos, f"HOME · {fmt_distance(world.distance_to_home())}", UI["good"])
        nearest = world.nearest_system()
        nav_target = world.nav.route[0].system_id if world.nav.route else ""
        if nearest is not None and (world.home is None or nearest[0].id != world.home.id) \
                and nearest[0].id != nav_target:
            system, distance = nearest
            self._pointer(c, view, system.pos, f"{system.name.upper()} · {fmt_distance(distance)}", UI["accent"])
        for enemy in world.combat.enemies:
            if enemy.hostile:
                self._pointer(c, view, enemy.pos, f"{enemy.cls.name} · {fmt_distance(ship.distance_to(enemy.pos))}",
                              UI["danger"], offscreen_only=True)
        # Markers on orbiting bodies use the interpolated time the scene is drawn at: at real scale a station
        # moves about 200 m per physics step, and evaluating it at the last step makes its marker jump about
        # whenever the display's refresh rate differs from the simulation's.
        sim_t = world.render_time(alpha)
        for mission in world.missions.active:
            target = world.mission_target_position(mission, sim_t)
            if target is not None:
                returning = mission.kind == "supply" or (mission.kind == "rescue" and mission.progress >= RESCUE_SECONDS)
                name = mission.giver_name if returning else mission.target_name
                self._pointer(c, view, target, f"{mission.kind.upper()}: {name} · {fmt_distance(ship.distance_to(target))}",
                              PALETTE["orchid"])
        for quest in world.sidequests.active:
            target = quest.target_position(world, sim_t)
            step = quest.current_step
            if target is not None and step is not None:
                name = quest.target_name(step.target, world)
                self._pointer(c, view, target, f"SIDE: {name.upper()} · {fmt_distance(ship.distance_to(target))}",
                              PALETTE["teal"])
        story = world.story
        story_target = story.target_position(world, sim_t) if story.enabled else None
        if story_target is not None:
            step = story.current_step
            name = story.target_name(step.target, world) if step is not None else ""
            self._pointer(c, view, story_target, f"STORY: {name.upper()} · {fmt_distance(ship.distance_to(story_target))}",
                          PALETTE["gold"])
        route = world.nav.route
        if route and not (story_target is not None and story.current_step is not None
                          and story.waypoint(story.current_step.target) is not None
                          and story.waypoint(story.current_step.target).id == route[0].id):
            target = world.waypoint_position(route[0], sim_t)
            if target is not None:
                self._pointer(c, view, target, f"NAV: {route[0].name} · {fmt_distance(ship.distance_to(target))}",
                              UI["highlight"])
        # The mining sites (the easier rules, 1.9.0): the nearest asteroid field and Vanecroft depot of the loaded
        # systems, marked on screen or at its edge, so a belt is easy to find at real scale (the 3 key sets the course).
        route_id = route[0].id if route else ""
        sites = getattr(self.scene, "mining_sites", [])
        field, depot = mining_sites.nearest(sites, "field"), mining_sites.nearest(sites, "depot")
        if field is not None and depot is not None and field.system_name == depot.system_name \
                and abs(field.distance - depot.distance) < 0.02 * field.distance:
            field = None  # a far belt: field and depot in one place, so one marker for both
            merged = f"MINE: {depot.system_name.upper()} BELT + VANECROFT DEPOT"
        else:
            merged = ""
        for site in (field, depot):
            if site is None or site.waypoint is None or site.waypoint.id == route_id:
                continue
            target = world.waypoint_position(site.waypoint, sim_t)
            if target is not None:
                tag = merged if site is depot and merged else (
                    f"MINE: {site.name.upper()}" if site.kind == "field" else f"VANECROFT: {site.name.upper()}")
                d = ship.distance_to(target)
                # A depot near enough for its world label (above) needs only the edge arrow when off screen.
                self._pointer(c, view, target, f"{tag} · {fmt_distance(d)}", AMBER,
                              offscreen_only=site.kind == "depot" and d < BODY_LABEL_RANGE)
        # A rig in the hold (1.9.1): the nearest free rock that can take it, until the anchor prompt shows.
        rock = getattr(self.scene, "rig_rock", None)
        if rock is not None:
            from starbound_remastered.content.company import RIG_REACH

            _, system, _, _, r = rock
            pos = r.position(system.pos, sim_t)
            gap = ship.distance_to(pos) - r.radius
            if gap > RIG_REACH:
                self._pointer(c, view, pos, f"RIG: ANCHOR HERE · {fmt_distance(gap)}", PALETTE["gold"])

    def _pointer(self, c: Canvas, view: FrameView, target: Any, label: str, color: Color,
                 offscreen_only: bool = False) -> None:
        """A diamond on the object when it is on screen; otherwise an arrow at the screen edge."""
        s = view.project_world(target.x, target.y)
        w, h = c.width, c.height
        margin = c.px(70)
        if s is not None and margin <= s[0] <= w - margin and margin <= s[1] <= h - margin:
            if offscreen_only:
                return
            c.diamond((s[0], s[1]), c.px(7), color, width=max(1, c.px(2)))
            c.text(label, (s[0], s[1] + c.px(12)), 13, color, "medium", align="center", shadow=True)
            return
        dx, dy, _ = view.screen_direction(target.x, target.y)
        cx, cy = w / 2, h / 2
        reach = min((w / 2 - margin) / max(abs(dx), 1e-6), (h / 2 - margin) / max(abs(dy), 1e-6))
        px, py = cx + dx * reach, cy + dy * reach
        c.chevron((px, py), (dx, dy), c.px(12), color)
        tw = c.text_size(label, 13, "medium")[0]
        lx = max(c.px(8), min(w - tw - c.px(8), px - tw / 2 - dx * (tw / 2 + c.px(26))))
        ly = max(c.px(8), min(h - c.px(24), py - dy * c.px(30) - c.px(9)))
        rect = pygame.Rect(round(lx), round(ly), tw, c.px(18))
        if any(rect.colliderect(b) for b in self._blocks):
            return
        c.text(label, (lx, ly), 13, color, "medium", shadow=True)
