"""Flight in the real Solar System: six degrees of freedom around the Sun, the planets and the Moon.

The rules are ``sim.sol.session.SolSession`` (held by the world as ``world.sol``); this scene feeds it the
pilot's controls each fixed step, turns its events into notices and sounds, and draws it with
``gfx.solar`` and ``ui.solhud``. The galaxy's flight scene (``scenes.flight.FlightScene``) is swapped in
when the ship jumps home, and back when it jumps to Sol (:func:`flight_scene_for`).

Controls (all rebindable; the Sol actions share keys with galaxy-only ones such as mining):

* throttle on the thrust and reverse keys; yaw on the turn keys, pitch and roll on their own;
  RCS translation up, down, left and right; brake (flight assist kills motion relative to what is near)
* left mouse drag: a virtual stick for pitch and yaw; right drag: look around; wheel: zoom;
  a click on a body's marker targets it
* the map, warp to the target, the jump drive (home), flight assist, the hold modes (prograde,
  retrograde, normal, radial, target), the time warp and the camera views
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

import pygame

from starbound_remastered.core.saves import AUTOSAVE, AUTOSAVE_INTERVAL, SaveError
from starbound_remastered.core.scene import Scene
from starbound_remastered.gfx.camera6 import MODE_NAMES, ChaseCamera6
from starbound_remastered.sim.sol.bodies import BY_ID
from starbound_remastered.sim.sol.flight import HOLD_MODES, Controls6
from starbound_remastered.sim.sol.landing import SAFE_TOUCHDOWN
from starbound_remastered.sim.sol.session import (
    WARP_LEVELS,
    JumpOut,
    SolEvent,
    Touchdown,
    WarpDropped,
)
from starbound_remastered.sim.survival import (
    HullDamaged,
    Refined,
    RepairFinished,
    ReserveTapped,
    ShipLost,
    SystemWarning,
)
from starbound_remastered.sim.sol import belts
from starbound_remastered.ui.theme import PALETTE, UI, Color

log = logging.getLogger(__name__)

NOTICE_SECONDS = 3.5
JUMP_FLASH = 0.8
#: Keys that, in planetfall, leave for the galaxy's plane and go to its flight scene (``galaxy_drive``).
GALAXY_DRIVE_ACTIONS = ("warp", "jump", "map", "mining_site")
STICK_RADIUS = 160.0  # pixels (at 1080 lines) of mouse travel for a full stick deflection
CLICK_SLOP = 6.0  # pixels: a press that moves less is a click
HOLD_NAMES = {"stability": "STABILITY", "prograde": "PROGRADE", "retrograde": "RETROGRADE", "normal": "NORMAL",
              "antinormal": "ANTI-NORMAL", "radial-out": "RADIAL OUT", "radial-in": "RADIAL IN",
              "target": "TARGET", "anti-target": "ANTI-TARGET"}
KIND_COLOURS = {"info": "text_bright", "good": "good", "warning": "warning", "danger": "danger"}
SYSTEM_NAMES = {"fuel": "FUEL", "energy": "POWER", "hull": "HULL", "shield": "SHIELDS", "oxygen": "OXYGEN"}


@dataclass
class Notice:
    text: str
    color: Color
    time_left: float = NOTICE_SECONDS
    duration: float = NOTICE_SECONDS


def _field(degrees: float) -> str:
    """A field of view: degrees, arcminutes or arcseconds."""
    if degrees >= 1.0:
        return f"{degrees:.1f}°"
    if degrees * 60.0 >= 1.0:
        return f"{degrees * 60.0:.1f}'"
    return f'{degrees * 3600.0:.0f}"'


def telescope_view(aim, fov_degrees: float, size: tuple[int, int]):  # type: ignore[no-untyped-def]
    """The telescope's view from the ship (at the origin) along ``aim`` (ecliptic), ecliptic north up."""
    from starbound_remastered.gfx import mathx
    from starbound_remastered.gfx.camera import NEAR, FrameView, depth_far
    from starbound_remastered.gfx.camera6 import render

    f = render(aim)
    up = (0.0, 1.0, 0.0)
    if abs(f[1]) > 0.999:
        up = (1.0, 0.0, 0.0)
    view = mathx.look_at((0.0, 0.0, 0.0), (f[0] * 100.0, f[1] * 100.0, f[2] * 100.0), up)
    fov = math.radians(fov_degrees)
    far = depth_far()
    proj = mathx.perspective(fov, size[0] / max(1, size[1]), NEAR, far)
    return FrameView((0.0, 0.0), (0.0, 0.0, 0.0), view, proj, mathx.mul(proj, view),
                     (view[0], view[4], view[8]), (view[1], view[5], view[9]), (-view[2], -view[6], -view[10]),
                     size, fov, NEAR, far)


def flight_scene_for(app, world) -> Scene:  # type: ignore[no-untyped-def]
    """The flight scene for a world: Sol's when it is in Sol, the galaxy's otherwise."""
    if getattr(world, "sol", None) is not None:
        return SolFlightScene(app, world)
    from starbound_remastered.scenes.flight import FlightScene

    return FlightScene(app, world.seed, world)


class SolFlightScene(Scene):
    photo = None  # photo mode (``scenes.photo``) while it is open: its camera is used and the HUD is left out

    def __init__(self, app, world) -> None:  # type: ignore[no-untyped-def]
        super().__init__(app)
        if world.sol is None:
            raise ValueError("SolFlightScene needs a world in Sol (world.enter_sol())")
        self.world = world
        self.seed = world.seed
        cfg = app.config.display
        self.camera = ChaseCamera6(fov_degrees=cfg.fov, shake_enabled=cfg.camera_shake)
        self.time = 0.0
        self.autosave_timer = 0.0
        self.notices: list[Notice] = []
        self.hull_flash = 0.0
        self._ore_feed: dict[str, int] = {}  # ore mined since the last notice (resource id -> units)
        self._ore_feed_timer = 0.0
        self.jump_flash = JUMP_FLASH
        self.warp_level = 0.0
        self.multiplayer = False
        self.chat = None
        self.view = None
        self._solview: Any = None
        self._hud: Any = None
        self._charge_channel: Any = None
        self._stick = (0.0, 0.0)
        self._stick_anchor: tuple[int, int] | None = None
        self._click_from: tuple[int, int] | None = None
        self._look_from: tuple[int, int] | None = None
        self._left = False
        self.cockpit = False
        self._trip_phase = ""
        self._handed_over = False
        self._galaxy_scene: Any = None  # the galaxy's flight scene, once handed over
        self._rig_timer = 0.0
        # Sound (SHR-019): the astronaut's exertion (0-1, for the breathing), the hull's structural load
        # (0-1, for its creaks) and whether the ship is on approach to a surface (for the music).
        self.exertion = 0.0
        self.hull_load = 0.0
        self.approaching = False
        from starbound_remastered.gfx.astronaut import EvaCamera

        from starbound_remastered.ui.transmission import TransmissionPanel

        self.transmissions = TransmissionPanel(app.audio)  # the Lunar Frontier's cast
        self.eva_camera = EvaCamera()
        self.eva_camera.fov_degrees = cfg.fov
        from starbound_remastered.sim.telescope import Telescope

        self.telescope = Telescope()
        self._catalogue: Any = None
        self._catalogue_pick = -1
        self._sky_builder: Any = None  # the home galaxy's sky in planetfall (``gfx.astrosky``)
        if not self.session.target:
            self.session.target = "earth" if "earth" in self.session.snapshot.bodies else \
                self.session.star_system.bodies[0]

    @property
    def session(self):  # type: ignore[no-untyped-def]
        return self.world.sol

    #: Music moves slowly between space, approach and surface.
    music_crossfade = 8.0

    @property
    def music(self) -> str | None:
        """Space; "approach" near a solid body's surface (within two of its radii, left beyond three, or
        with the radar altimeter reading); "surface" landed or on foot."""
        session = self.session
        if session is None:
            return "space"
        if session.eva is not None or session.landed is not None:
            return "surface"
        if session.trip is not None or session.voyage is not None:
            return "space"
        return "approach" if self.approaching else "space"

    def _follow_sound_state(self, dt: float) -> None:
        """The slow-moving state the sound follows: exertion on foot, structural load, the approach."""
        from starbound_remastered.sim.sol.bodies import BY_ID
        from starbound_remastered.sim.sol.eva import LOPE_SPEED

        session = self.session
        eva = session.eva
        if eva is not None:
            speed = math.sqrt(sum(v * v for v in eva.vel))
            effort = min(1.0, speed / LOPE_SPEED) * (1.0 if eva.grounded else 0.6)
            # Exertion builds over half a minute of loping and takes a minute to settle.
            tau = 30.0 if effort > self.exertion else 60.0
            self.exertion += (effort - self.exertion) * (1.0 - math.exp(-dt / tau))
        else:
            self.exertion *= math.exp(-dt / 60.0)
        ship = session.ship
        load = min(1.0, abs(ship.main_level) * 0.7 + sum(abs(x) for x in ship.torque_levels) * 0.25)
        self.hull_load += (load - self.hull_load) * (1.0 - math.exp(-dt / 0.4))
        body = BY_ID.get(session.surface_body)
        if body is None or not body.solid:
            self.approaching = False
        elif self.approaching:
            self.approaching = session.altitude < 3.0 * body.radius
        else:
            self.approaching = session.altitude < 2.0 * body.radius

    # Notices ------------------------------------------------------------------------------------------------
    def notify(self, text: str, color: Color | None = None) -> None:
        self.notices = [n for n in self.notices if n.text != text][-2:]
        self.notices.append(Notice(text, color or UI["text_bright"]))

    def sfx(self, name: str, volume: float = 1.0, pos=None) -> None:  # type: ignore[no-untyped-def]
        self.app.audio.play(name, volume, 0.0)

    # Scene hooks --------------------------------------------------------------------------------------------
    def on_focus_lost(self) -> None:
        if self.app.pause_on_focus_loss:
            self.pause()

    def on_pause(self) -> None:
        self._stick, self._stick_anchor, self._click_from, self._look_from = (0.0, 0.0), None, None, None

    def on_resume(self) -> None:
        self._to_galaxy_if_left()

    def pause(self) -> None:
        from starbound_remastered.scenes.pause import PauseScene

        self.app.scenes.push(PauseScene(self.app, self))

    def on_background(self, top: bool) -> None:
        if top:
            self.pause()
        self.on_quit()

    def on_quit(self) -> None:
        self.autosave(quiet=True)

    # Saving ---------------------------------------------------------------------------------------------------
    def autosave(self, quiet: bool = False) -> bool:
        self.autosave_timer = 0.0
        if self.world.save_blocker():
            return False
        try:
            self.app.saves.save(AUTOSAVE, self.world)
        except SaveError as error:
            log.warning("Autosave failed: %s", error)
            if not quiet:
                self.notify(f"AUTOSAVE FAILED: {str(error).upper()[:40]}", UI["danger"])
            return False
        return True

    def save_to_server(self, quiet: bool = True) -> bool:
        return False  # Sol is single-player: there is no server to save to

    # Input --------------------------------------------------------------------------------------------------------
    def handle_action(self, action: str) -> None:
        world = self.world
        session = self.session
        if session is None:
            return
        if action == "telescope" and session.eva is None:
            if session.galaxy:  # its catalogue and sky are the Milky Way's
                self._refuse("THE TELESCOPE IS SET UP FOR THE MILKY WAY'S SKY")
                return
            self.toggle_telescope()
            return
        if self.telescope.active and self._telescope_action(action):
            return
        if session.galaxy and action in GALAXY_DRIVE_ACTIONS:
            self.galaxy_drive(action)
            return
        if action == "photo":
            self.open_photo()
        elif action == "pause":
            self.pause()
        elif action == "map":
            self.open_map()
        elif action == "journal":
            from starbound_remastered.scenes.journal import JournalScene

            self.app.scenes.push(JournalScene(self.app, self))
        elif action == "inventory":
            from starbound_remastered.scenes.inventory import InventoryScene

            self.app.scenes.push(InventoryScene(self.app, world, self))
        elif action == "sol_dock":
            self.depot_action()
        elif action == "frontier":
            self.open_frontier()
        elif action == "mining_site" and session.eva is None:
            self.target_mining_site()
        elif action == "warp":
            self._refuse(session.engage_warp(world))
        elif action == "jump":
            # With a destination picked on the star chart: the interstellar drive; else the jump home.
            if session.destination and session.destination != session.system:
                self._refuse(session.start_voyage(world))
            else:
                self._refuse(session.start_jump(world))
        elif action == "flight_assist":
            ship = session.ship
            ship.assist = not ship.assist
            self.notify("FLIGHT ASSIST ON" if ship.assist else "FLIGHT ASSIST OFF - NEWTONIAN",
                        UI["good"] if ship.assist else UI["warning"])
            self.sfx("ui_select")
        elif action == "hold_mode":
            self.cycle_hold()
        elif action == "target_next" and session.eva is None:  # on foot its key is the helmet lamp's
            target = session.cycle_target()
            self.notify(f"TARGET: {BY_ID[target].name.upper()}", UI["accent"])
            self.sfx("ui_select")
        elif action in ("time_warp_up", "time_warp_down"):
            self.change_warp(1 if action == "time_warp_up" else -1)
        elif action == "camera_view" and session.eva is not None:
            cam = self.eva_camera
            cam.helmet = not cam.helmet
            cam.yaw = 0.0
            cam.pitch = 0.0 if cam.helmet else -0.25
            self.notify("HELMET VIEW" if cam.helmet else "SUIT CAMERA", UI["text_dim"])
        elif action == "camera_view":
            mode = self.camera.cycle()
            self.cockpit = mode == "cockpit"
            self.notify(MODE_NAMES[mode], UI["text_dim"])
        elif action == "landing_gear" and session.eva is None:
            self._refuse(session.toggle_gear())
            self.sfx("ui_select")
        elif action == "eva":
            if session.eva is not None:
                self._refuse(session.board(world))
                if session.eva is None:
                    self.sfx("hatch")
            else:
                reason = session.start_eva(world)
                self._refuse(reason)
                if not reason:
                    self.sfx("hatch")
                    self.eva_camera.yaw, self.eva_camera.pitch = math.pi * 0.8, -0.2
        elif action == "autoland" and session.eva is None:
            # The autoland: from orbit to standing on the ground below (or off again).
            reason = session.toggle_autoland(world)
            self._refuse(reason)
            if not reason:
                self.sfx("ui_select")
        elif action == "interact" and session.eva is not None:
            ship = session.ship_on_ground()
            exp = session.eva.expedition
            survey = exp.survey(session.eva.pos) if exp is not None and not (
                ship is not None and session.eva.near_hatch(*ship)) else None
            work = "" if ship is not None and session.eva.near_hatch(*ship) else world.frontier.interact(session)
            if ship is not None and session.eva.near_hatch(*ship):
                self._refuse(session.board(world))
                if session.eva is None:
                    self.sfx("hatch")
            elif work:
                self._frontier_work(work)
            elif survey is not None:
                from starbound_remastered.sim.planet import planetfall

                planetfall.record_surveys(world, session)
                self.notify(survey.text, UI["good"] if survey.kind == "good" else UI["text_dim"])
                self.sfx("discovery" if survey.kind == "good" else "ui_select")
            else:
                for event in session.eva.take_sample():
                    self._event(event)  # type: ignore[arg-type]
                    if event.kind == "good":
                        self.sfx("sample")
        elif action == "flashlight" and session.eva is not None:
            reason = session.eva.toggle_lamp()
            self._refuse(reason)
            if not reason:
                self.notify("HELMET LAMP ON" if session.eva.lamp else "HELMET LAMP OFF", UI["text_dim"])
                self.sfx("ui_select")
        elif action == "repair":
            speed, _, _ = session.surface_speed()
            refused = world.systems.start_repair(world.ship.cargo, 0.0 if session.landed is not None else speed)
            if refused is not None:
                self.notify(refused.reason, UI["warning"])
            else:
                self.notify("FIELD REPAIR STARTED - HOLD STEADY", UI["good"])

    # The Lunar Frontier -----------------------------------------------------------------------------------------
    def _frontier_work(self, kind: str) -> None:
        """What the interact key started on foot (``Frontier.interact``)."""
        if kind in ("drive", "leave"):
            self.sfx("hatch", 0.5)
            self.notify("ROVER: HOLD THE LOPE KEY FOR FULL SPEED" if kind == "drive" else "OFF THE ROVER",
                        UI["text_bright"])
        elif kind in ("work", "build"):
            self.sfx("repair")
        elif kind == "base":
            self.sfx("hatch")
            self.notify("SUIT REFILLED", UI["good"])
            self.open_frontier("base")

    def open_frontier(self, page: str = "") -> None:
        from starbound_remastered.scenes.frontier import FrontierScene

        session = self.session
        if session.galaxy or session.system != "sol":
            self._refuse("THE LUNAR FRONTIER IS IN SOL")
            return
        self.app.scenes.push(FrontierScene(self.app, self, page))

    def set_course(self, site_id: str) -> str:
        """Fly to a site of the Lunar Frontier, or to the Earth or Moon's orbit; why not, or ``""``."""
        from starbound_remastered.content.frontier import SITES
        from starbound_remastered.sim.sol import frontier

        session = self.session
        if site_id in SITES:
            reason = session.engage_site(self.world, frontier.pad(site_id), SITES[site_id].name)
        elif session.trip is not None:
            reason = "DRIVE ENGAGED"
        elif session.eva is not None:
            reason = "BOARD THE SHIP FIRST"
        else:
            before, session.target = session.target, site_id
            session.lift_clear()
            reason = session.engage_warp(self.world)
            if reason:
                session.target = before
        if not reason:
            self.sfx("ui_select")
        return reason

    def _frontier_step(self, dt: float) -> None:
        """Say what the programme has to say; after the last mission's words, the ending."""
        frontier = self.world.frontier
        for script in frontier.scripts:
            self.transmissions.push(script)
        frontier.scripts.clear()
        self.transmissions.update(dt)
        if frontier.finished and not frontier.ending_seen and not self.transmissions.active \
                and self.session is not None and self.session.trip is None and self.view is not None:
            from starbound_remastered.scenes.frontier import FrontierEndingScene

            frontier.ending_seen = True
            self.app.scenes.push(FrontierEndingScene(self.app, self))

    # The telescope -------------------------------------------------------------------------------------------------
    def catalogue(self):  # type: ignore[no-untyped-def]
        if self._catalogue is None:
            from starbound_remastered.sim import catalogue

            try:
                self._catalogue = catalogue.bundled()
            except catalogue.CatalogueError:
                log.exception("The star catalogue could not be read: the telescope identifies no catalogue stars")
                self._catalogue = False
        return self._catalogue or None

    def toggle_telescope(self) -> None:
        from starbound_remastered.sim.sol.flight import qrotate

        tel = self.telescope
        tel.active = not tel.active
        if tel.active:
            tel.point_at(qrotate(self.session.ship.q, (1.0, 0.0, 0.0)))
            self.notify("TELESCOPE - SIMULATED IMAGES", UI["accent"])
        else:
            self.notify("TELESCOPE STOWED", UI["text"])
        self.sfx("ui_select")

    def catalogue_entries(self) -> list[tuple[str, str]]:
        """(key, name) for the telescope's catalogue: the deep sky, the star systems, this system's bodies."""
        from starbound_remastered.sim import dso
        from starbound_remastered.sim.sol import systems

        session = self.session
        out = [(o.id, o.name) for o in dso.CATALOGUE]
        out += [(sys.bodies[0], sys.name) for sys in systems.SYSTEMS.values()
                if sys.id != session.system and sys.kind != "galaxy"]
        out += [(k, BY_ID[k].name) for k in session.snapshot.bodies]
        return out

    def _telescope_action(self, action: str) -> bool:
        tel = self.telescope
        if action in ("time_warp_up", "time_warp_down"):
            tel.zoom(1 if action == "time_warp_up" else -1)
            self.notify(f"MAGNIFICATION {tel.magnification:,}x · FIELD {_field(tel.fov_degrees)}", UI["accent"])
        elif action in ("roll_right", "roll_left"):
            tel.expose(1 if action == "roll_right" else -1)
            self.notify(f"LONG EXPOSURE x{tel.exposure:,} (SIMULATED)" if tel.exposure > 1 else "EXPOSURE: THE EYE'S",
                        UI["accent"])
        elif action == "hold_mode":
            name = tel.track()
            self.notify(f"TRACKING {name.upper()}" if name else "TRACKING OFF", UI["good"] if name else UI["text"])
        elif action == "target_next":
            entries = self.catalogue_entries()
            self._catalogue_pick = (self._catalogue_pick + 1) % len(entries)
            key, name = entries[self._catalogue_pick]
            d = tel.direction_of(self.session, self.catalogue(), key)
            if d is not None:
                tel.point_at(d)
                tel.tracking = key
                self.notify(f"SLEWED TO {name.upper()}", UI["accent"])
        elif action == "camera_view":
            self.capture_telescope()
        elif action in ("pause", "ui_back"):
            self.toggle_telescope()
        else:
            return action in ("warp", "landing_gear", "eva", "flight_assist", "strafe_up", "strafe_down")
        return True

    def capture_telescope(self) -> None:
        """Save the telescope's view (with its SIMULATED label) as a PNG in the user data folder."""
        import time as _time

        from starbound_remastered.core.paths import user_data_dir

        window = self.app.window
        if window is None:
            self.notify("NO DISPLAY TO CAPTURE", UI["warning"])
            return
        tel = self.telescope
        folder = user_data_dir() / "telescope"
        folder.mkdir(parents=True, exist_ok=True)
        name = tel.identified.name if tel.identified is not None else "field"
        safe = "".join(ch if ch.isalnum() else "-" for ch in name.lower()).strip("-") or "field"
        path = folder / f"{_time.strftime('%Y%m%d-%H%M%S')}-{safe}.png"
        window.capture_next = path
        tel.captures += 1
        self.notify(f"IMAGE SAVED: {path.name}", UI["good"])
        self.sfx("chime")

    def depot_action(self) -> None:
        """The dock key in an asteroid field: dock at the Vanecroft depot, or anchor or collect a mining rig."""
        from starbound_remastered.scenes.station import rig_collection_text, start_six_axis_docking
        from starbound_remastered.sim.rigs import RigError

        world, session = self.world, self.session
        depot, reason = session.dock_status()
        if depot is not None and session.can_dock():
            start_six_axis_docking(self.app, self, depot)
            return
        kind, target, text = session.rig_interaction(world)
        if kind:
            try:
                if kind == "anchor":
                    rig = session.anchor_rig(world, target)
                    self.notify(f"MINING RIG ANCHORED IN {rig.field_name.upper()} - IT CUTS ORE ON ITS OWN",
                                PALETTE["gold"])
                    self.sfx("dock")
                else:
                    result = world.rigs.collect(world, target)
                    self.notify(rig_collection_text(result), UI["good"] if result.taken or result.packed
                                else UI["warning"])
                    self.sfx("ore" if result.taken else "chime")
            except RigError as error:
                self._refuse(str(error))
            return
        if text:
            self._refuse(text)
        elif reason:
            self._refuse(reason)
        elif depot is not None:
            self._refuse(f"FLY WITHIN {belts.DEPOT_DOCK_REACH:.0f} M OF {depot.name.upper()} TO DOCK")
        else:
            self._refuse("NO DEPOT OR RIG HERE - WARP TO AN ASTEROID FIELD (M)")

    def _refuse(self, reason: str) -> None:
        if reason:
            self.notify(reason, UI["warning"])
            self.sfx("ui_error")

    def cycle_hold(self) -> None:
        ship = self.session.ship
        # Hover is offered only where it works (over solid ground, near it).
        modes = HOLD_MODES if self.session.hover_available() else tuple(m for m in HOLD_MODES if m != "hover")
        i = modes.index(ship.hold) if ship.hold in modes else 0
        ship.hold = modes[(i + 1) % len(modes)]
        if not ship.assist:
            ship.assist = True
            self.notify("FLIGHT ASSIST ON", UI["good"])
        self.notify(f"HOLD: {HOLD_NAMES.get(ship.hold, ship.hold.upper())}", UI["accent"])
        self.sfx("ui_select")

    def change_warp(self, step: int) -> None:
        session = self.session
        reason = session.set_warp(session.warp_index + step)
        if reason:
            self._refuse(reason)
            return
        self.notify(f"TIME WARP {session.warp:,}x" if session.warp > 1 else "TIME WARP OFF", UI["accent"])
        self.sfx("ui_select")

    def open_photo(self) -> None:
        from starbound_remastered.scenes.photo import PhotoScene

        session = self.session
        if session is None or self.view is None:
            return
        if self.telescope.active:
            self._refuse("PUT THE TELESCOPE AWAY FIRST")
            return
        outside = session.eva is not None  # then round whoever is walking, a few metres ahead of the camera
        self.app.scenes.push(PhotoScene(self.app, self, pivot=None if outside else (0.0, 0.0, 0.0),
                                        above=outside or session.landed is not None))

    def open_map(self) -> None:
        from starbound_remastered.scenes.solmap import SolMapScene

        self.app.scenes.push(SolMapScene(self.app, self))

    def handle_mouse(self, event) -> bool:  # type: ignore[no-untyped-def]
        scale = max(1.0, self.view_size[1] / 1080.0)
        session = self.session
        if session is not None and session.eva is not None:
            return self._eva_mouse(event)
        if event.type == pygame.MOUSEWHEEL:
            self.camera.zoom_by(0.9 if event.y > 0 else 1.1)
            return True
        if event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:
                self._stick_anchor = event.pos
                self._click_from = event.pos
                return True
            if event.button == 3:
                self._look_from = event.pos
                return True
        elif event.type == pygame.MOUSEMOTION:
            if self._look_from is not None:
                dx, dy = event.pos[0] - self._look_from[0], event.pos[1] - self._look_from[1]
                self._look_from = event.pos
                self.camera.drag(dx, dy)
                return True
            if self._stick_anchor is not None:
                dx = (event.pos[0] - self._stick_anchor[0]) / (STICK_RADIUS * scale)
                dy = (event.pos[1] - self._stick_anchor[1]) / (STICK_RADIUS * scale)
                n = math.hypot(dx, dy)
                if n > 1.0:
                    dx, dy = dx / n, dy / n
                self._stick = (dx, dy)
                if self._click_from is not None and math.dist(event.pos, self._click_from) > CLICK_SLOP:
                    self._click_from = None
                return True
        elif event.type == pygame.MOUSEBUTTONUP:
            if event.button == 1:
                if self._click_from is not None:
                    self.click_target(event.pos)
                self._stick, self._stick_anchor, self._click_from = (0.0, 0.0), None, None
                return True
            if event.button == 3:
                self._look_from = None
                return True
        return False

    def _eva_mouse(self, event) -> bool:  # type: ignore[no-untyped-def]
        """On foot: any drag turns the view, the wheel sets the camera's distance."""
        cam = self.eva_camera
        if event.type == pygame.MOUSEWHEEL:
            cam.zoom_by(0.9 if event.y > 0 else 1.1)
            return True
        if event.type == pygame.MOUSEBUTTONDOWN and event.button in (1, 3):
            self._look_from = event.pos
            return True
        if event.type == pygame.MOUSEMOTION and self._look_from is not None:
            cam.drag(event.pos[0] - self._look_from[0], event.pos[1] - self._look_from[1])
            self._look_from = event.pos
            return True
        if event.type == pygame.MOUSEBUTTONUP and event.button in (1, 3):
            self._look_from = None
            return True
        return False

    def read_eva_controls(self):  # type: ignore[no-untyped-def]
        from starbound_remastered.sim.sol.eva import EvaControls

        held = self.app.input.held_actions() if self.app.input else frozenset()

        def axis(plus: str, minus: str) -> float:
            return (1.0 if plus in held else 0.0) - (1.0 if minus in held else 0.0)

        return EvaControls(forward=axis("thrust", "reverse"), strafe=axis("strafe_left", "strafe_right"),
                           turn=axis("rotate_left", "rotate_right"), lope="sprint" in held, jump="leap" in held)

    def click_target(self, pos: tuple[int, int]) -> None:
        """Target the body whose marker is nearest a click (within reach)."""
        hud = self._hud
        if hud is None:
            return
        best = None
        for body_id, (x, y) in hud.marker_positions.items():
            d = math.dist(pos, (x, y))
            if d < 40.0 * max(1.0, self.view_size[1] / 1080.0) and (best is None or d < best[0]):
                best = (d, body_id)
        if best is not None:
            self.session.target = best[1]
            self.notify(f"TARGET: {BY_ID[best[1]].name.upper()}", UI["accent"])
            self.sfx("ui_select")

    def read_controls(self) -> Controls6:
        held = self.app.input.held_actions() if self.app.input else frozenset()

        def axis(plus: str, minus: str) -> float:
            return (1.0 if plus in held else 0.0) - (1.0 if minus in held else 0.0)

        sx, sy = self._stick
        yaw = max(-1.0, min(1.0, axis("rotate_right", "rotate_left") + sx))
        pitch = max(-1.0, min(1.0, axis("pitch_up", "pitch_down") - sy))
        if self.telescope.active:
            # The stick slews the telescope; the ship holds its attitude.
            self._telescope_slew = (yaw, max(-1.0, min(1.0, pitch + axis("thrust", "reverse"))))
            return Controls6()
        return Controls6(throttle=axis("thrust", "reverse"), roll=axis("roll_right", "roll_left"), pitch=pitch,
                         yaw=yaw, strafe=(0.0, axis("strafe_left", "strafe_right"), axis("strafe_up", "strafe_down")),
                         brake="brake" in held, mine="sol_mine" in held)

    # Stepping ------------------------------------------------------------------------------------------------------
    def update(self, dt: float) -> None:
        if self._to_galaxy_if_left():
            return
        self.time += dt
        session = self.session
        outside = session.eva is not None
        self._telescope_slew = (0.0, 0.0)
        events = session.step(self.world, self.read_controls(), dt, self.read_eva_controls() if outside else None)
        tel = self.telescope
        if tel.active:
            if outside:
                tel.active = False
            else:
                tel.slew(*self._telescope_slew, dt)
                tel.step(session, self.world, self.catalogue(), dt)
        self.camera.follow(session.ship.q, dt, self._look_from is not None)
        self._follow_sound_state(dt)
        self._rig_timer += dt
        if self._rig_timer >= 5.0:  # the mining rigs' scheduler, as in the galaxy (``FlightScene.rig_schedule``)
            self._rig_timer = 0.0
            self.rig_schedule()
        if self._solview is not None:
            self._solview.moon.step(session, events, dt)
            if session.eva is not None:
                for _ in self._solview.moon.astronaut.footfalls:
                    self.sfx("suit_step", 0.45)  # no air: the step is felt through the suit
        trip = session.trip
        phase = trip.phase if trip is not None else ""
        if phase == "travel" and self._trip_phase != "travel":
            self.sfx("jump")  # the drive engages
            self.camera.add_shake(2.5)
            self.jump_flash = JUMP_FLASH * 0.45
        self._trip_phase = phase
        target_warp = 1.0 if trip is not None and trip.phase == "travel" else 0.3 if trip is not None and trip.phase == "spool" else 0.0
        self.warp_level += (target_warp - self.warp_level) * (1.0 - math.exp(-4.0 * dt))
        for event in events:
            if event.text.endswith((" COMPLETE", " MATERIALS", " CR")) and " COMPLETE  +" in event.text:
                self.sfx("fanfare", 0.8)
            elif event.text.startswith(("NEXT: ", "HERITAGE SITE")):
                self.sfx("chime")
            self._event(event)
            if self.session is None:
                return
        self._frontier_step(dt)
        self._mining_effects(session, dt)
        self._survival_effects()
        self.hull_flash = max(0.0, self.hull_flash - dt)
        self.jump_flash = max(0.0, self.jump_flash - dt)
        self.autosave_timer += dt
        if self.autosave_timer >= AUTOSAVE_INTERVAL and not self.world.save_blocker():
            self.autosave(quiet=True)
        for n in self.notices:
            n.time_left -= dt
        self.notices = [n for n in self.notices if n.time_left > 0]

    def _mining_effects(self, session, dt: float) -> None:  # type: ignore[no-untyped-def]
        """Sounds and notices for the mining laser (``SolSession.mining_events``); the ore taken is summed into
        one notice a second and a half rather than one per unit."""
        from starbound_remastered.content.resources import resource
        from starbound_remastered.sim.mining import AsteroidDepleted, CargoFull, LaserOverheated, OreExtracted

        for event in session.mining_events:
            match event:
                case OreExtracted(resource=rid, stored=True):
                    self.sfx("ore", 0.7)
                    self._ore_feed[rid] = self._ore_feed.get(rid, 0) + 1
                case CargoFull():
                    self.sfx("ui_error")
                    self.notify("CARGO HOLD FULL - ORE LOST", UI["danger"])
                case LaserOverheated():
                    self.sfx("warning")
                    self.notify("MINING LASER OVERHEATED", UI["warning"])
                case AsteroidDepleted(radius=radius):
                    self.sfx("crumble")
                    self.camera.add_shake(min(3.0, radius / 15.0))
                    self.notify("ASTEROID MINED OUT", UI["accent"])
        self._ore_feed_timer += dt
        if self._ore_feed and self._ore_feed_timer >= 1.5:
            parts = [f"{n} {resource(rid).name.upper()}" for rid, n in sorted(self._ore_feed.items(), key=lambda x: -x[1])]
            self.notify("MINED " + ", ".join(parts), UI["good"])
            self._ore_feed = {}
            self._ore_feed_timer = 0.0
        elif not self._ore_feed:
            self._ore_feed_timer = 0.0

    def _event(self, event: SolEvent) -> None:
        from starbound_remastered.sim.sol.eva import EvaLanded, Recalled, SuitAlarm
        from starbound_remastered.sim.sol.session import Callout, GroundContact

        if isinstance(event, SuitAlarm):
            self.sfx("suit_alarm")
        elif isinstance(event, Recalled):
            self.sfx("lost")
        elif isinstance(event, EvaLanded) and event.impact > 0.6:
            self.sfx("suit_step", min(1.0, 0.5 + event.impact * 0.2))
            self.sfx("suit_move", 0.6)
        elif isinstance(event, Callout):
            self.sfx("blip", 0.5)
        elif isinstance(event, GroundContact) and event.speed > 0.4:
            self.sfx("bump", min(1.0, 0.15 + event.speed / 12.0))
        if not event.text:
            return
        colour = UI[KIND_COLOURS.get(event.kind, "text_bright")]
        if isinstance(event, JumpOut):
            self._stop_charge_sound()
            self.sfx("jump")
            self.jump_out()
            return
        if isinstance(event, Touchdown):
            if event.speed > SAFE_TOUCHDOWN:
                self.sfx("bump", min(1.0, 0.3 + event.speed / 40.0))
                self.camera.add_shake(min(5.0, event.speed / 6.0))
            else:
                self.sfx("bump", 0.25)
                self.camera.add_shake(0.4)
        if isinstance(event, WarpDropped) and event.text.startswith("DROPPED OUT"):
            self.sfx("evade")
            self.camera.add_shake(1.5)
            self.jump_flash = JUMP_FLASH * 0.3
        elif isinstance(event, WarpDropped):
            self.sfx("chime")
        if event.text.startswith("JUMP DRIVE CHARGING"):
            self._charge_channel = self.app.audio.play("jump_charge")
        elif event.text.startswith("JUMP CANCELLED"):
            self._stop_charge_sound()
        elif event.text.startswith("WARP:"):
            self.sfx("ui_select")
        self.notify(event.text, colour)

    def _stop_charge_sound(self) -> None:
        if self._charge_channel is not None:
            self._charge_channel.fadeout(150)
            self._charge_channel = None

    def _survival_effects(self) -> None:
        for event in self.world.survival_events:
            match event:
                case SystemWarning(system=system, level=level):
                    self.sfx("warning")
                    text = SYSTEM_NAMES[system] + {"soon": " RUNNING OUT", "low": " LOW", "critical": " CRITICAL",
                                                   "empty": " EMPTY"}[level]
                    self.notify(f"WARNING: {text}", UI["danger"] if level in ("critical", "empty") else UI["warning"])
                case HullDamaged(amount=amount, source=source):
                    self.sfx("hull_hit" if amount > 0 else "shield_hit")
                    if amount > 0:
                        self.hull_flash = 0.45
                        if source in ("collision", "pressure"):
                            self.camera.add_shake(min(5.0, amount / 4))
                case ReserveTapped(amount=amount):
                    self.sfx("warning")
                    self.notify(f"MAIN TANK DRY - RESERVE TANK OPENED (+{amount:.0f})", UI["warning"])
                case Refined(product=product, amount=amount):
                    self.sfx("refine")
                    self.notify(f"REFINERY: +{amount:.0f} {product.upper()}", UI["accent"])
                case RepairFinished(amount=amount):
                    self.sfx("repair")
                    self.notify(f"FIELD REPAIR COMPLETE (+{amount:.0f} HULL)", UI["good"])
                case ShipLost(cause=cause):
                    self.sfx("lost")
                    self.open_rescue(cause)
        self.world.survival_events = []

    def open_rescue(self, cause: str) -> None:
        from starbound_remastered.scenes.rescue import RescueScene

        self.app.scenes.push(RescueScene(self.app, self, cause))

    # Leaving Sol --------------------------------------------------------------------------------------------------
    def jump_out(self) -> None:
        """The jump home finished: back to the galaxy where the ship jumped from."""
        self.world.leave_sol()
        self.notify("INTERGALACTIC JUMP COMPLETE - BACK IN THE GALAXY", UI["highlight"])
        self._to_galaxy_if_left(flash=True)

    def rig_schedule(self) -> None:
        """Run the mining rigs' scheduler and announce what the hauler and tugs did."""
        from starbound_remastered.scenes.station import run_milestones, run_rig_schedule

        run_rig_schedule(self)
        run_milestones(self)

    def target_mining_site(self) -> None:
        """The mining-site key (3): target the nearest asteroid field (pressed again, the next), with its Vanecroft
        depot beside it. The warp drive drops out on the depot's side, within docking reach."""
        from starbound_remastered.core.units import distance as fmt_distance
        from starbound_remastered.content.company import AMBER
        from starbound_remastered.sim import mining_sites
        from starbound_remastered.ui.hud import key_for

        session = self.session
        sites = mining_sites.sol_sites(session)
        if not sites:
            self._refuse("NO ASTEROID BELT IN THIS SYSTEM - THE MAIN BELT IS IN SOL, TWO MORE AT EPSILON ERIDANI")
            return
        i = mining_sites.next_after(sites, session.target)
        site = sites[i]
        session.target = site.body_id
        self.notify(f"TARGET {i + 1}/{len(sites)}: {site.name.upper()} + VANECROFT DEPOT · "
                    f"{fmt_distance(site.distance)} · {key_for(self.app, 'warp')} WARPS, "
                    f"{key_for(self.app, 'sol_dock')} DOCKS", AMBER)
        self.sfx("ui_select")

    def galaxy_drive(self, action: str) -> None:
        """Planetfall, the warp, jump or map key: the galaxy's drives work from low over the world (the easier
        rules, 1.9.0: no climb out above 360 km first). The ship goes back into the galaxy's plane where it is
        and the galaxy's flight takes the key."""
        world, session = self.world, self.session
        if session.landed is not None:
            self._refuse("LIFT OFF FIRST")
            return
        if session.eva is not None:
            self._refuse("CLIMB ABOARD FIRST")
            return
        pf = world.planetfall
        name = pf.world_name.upper() if pf is not None else "THE WORLD"  # type: ignore[attr-defined]
        world.leave_planetfall(hold=True)
        self.notify(f"LEFT {name}'S SKY FOR THE GALAXY'S PLANE", UI["good"])
        if self._to_galaxy_if_left() and self._galaxy_scene is not None:
            self._galaxy_scene.handle_action(action)

    def _to_galaxy_if_left(self, flash: bool = False) -> bool:
        """When the world has left Sol (the jump home, or a tow after the ship was lost), hand over to the
        galaxy's flight scene. Returns whether it did."""
        if self.world.sol is not None:
            return False
        if self._handed_over:
            return True
        self._handed_over = True
        from starbound_remastered.scenes.flight import FlightScene

        flight = FlightScene(self.app, self.world.seed, self.world)
        self._galaxy_scene = flight
        for n in self.notices:
            flight.notify(n.text, n.color)
        if flash:
            flight.jump_flash = JUMP_FLASH
        flight.autosave(quiet=True)
        self.app.scenes.reset(flight)
        return True

    # Sound -----------------------------------------------------------------------------------------------------------
    def sound_frame(self, audio) -> None:  # type: ignore[no-untyped-def]
        world = self.world
        session = self.session
        if session is None or world.systems.lost:
            return
        # Space carries no sound (SHR-019): everything here reaches the ear through the hull or the suit.
        audio.radio = True  # comms come through the ship's speakers or the suit's headset
        if session.eva is not None:
            # In the suit: the fan, the breathing (harder after exertion), the suit's alarms (events).
            hard = max(0.0, min(1.0, (self.exertion - 0.25) / 0.5))
            audio.loop("suit_fan", 0.5)
            if hard < 1.0:
                audio.loop("breath", 0.55 * (1.0 - hard))
            if hard > 0.0:
                audio.loop("breath_hard", 0.75 * hard)
            if any(level in ("critical", "empty") for _, level in world.systems.alerts()):
                audio.loop("alarm", 0.25)  # the ship's alarm, relayed faintly over the radio
            return
        ship = session.ship
        rcs = sum(abs(x) for x in ship.rcs_levels) + sum(abs(x) for x in ship.torque_levels) * 0.5
        # The main engine as vibration through the structure; the thrusters as valve pops and gas bursts.
        if abs(ship.main_level) > 0.02:
            audio.loop("engine", min(1.0, 0.35 + abs(ship.main_level) * 0.65))
        if rcs > 0.02:
            audio.loop("rcs", min(1.0, 0.3 + rcs * 0.5))
        if self.hull_load > 0.05:
            audio.loop("creak", min(1.0, 0.15 + self.hull_load * 0.7))
        audio.loop("hum", 0.45)  # electrical systems
        audio.loop("lifesupport", 0.2 if world.systems.recycler_down else 0.35)  # fans only, no recycler
        if session.scooping:
            audio.loop("scoop", 0.8)
        if any(level in ("critical", "empty") for _, level in world.systems.alerts()):
            audio.loop("alarm", 0.6)

    # Drawing -----------------------------------------------------------------------------------------------------------
    def render(self, frame, alpha: float) -> None:  # type: ignore[no-untyped-def]
        session = self.session
        if session is None:
            return
        from starbound_remastered.core.config import detail
        from starbound_remastered.gfx import mathx, solar, warpfx
        from starbound_remastered.sim.sky import ADAPT_MAX
        from starbound_remastered.ui.solhud import SolHud

        cfg = self.app.config.display
        frame.window.letterbox = bool(getattr(cfg, "letterbox", False)) and self.telescope is not None \
            and not self.telescope.active
        self.camera.set_viewport(frame.size)
        self.camera.fov_degrees = cfg.fov + 18.0 * self.warp_level
        self.camera.shake_enabled = cfg.camera_shake
        from starbound_remastered.gfx.lunar import Caster
        from starbound_remastered.gfx.moonview import MoonView, body_frame

        t, ship_pos, q, places = session.render_state(alpha)
        eva = session.eva
        tel = self.telescope
        if tel.active and eva is None:
            view = telescope_view(tel.aim, tel.fov_degrees, frame.size)
        elif eva is not None:
            rot, frame_body = body_frame(eva.body, places, t, ship_pos)
            self.eva_camera.fov_degrees = cfg.fov
            view = self.eva_camera.frame(eva, alpha, frame_body, rot, frame.size)
        else:
            view = self.camera.frame(q, alpha, frame.size)
        if self.photo is not None:
            view = self.photo.view(view, alpha)
        self.view = view
        r = frame.r
        if r is not None:
            r.ship_paint = self.world.milestones.paint
            if self._solview is None:
                self._solview = solar.SolView(r)
            sv = self._solview
            # The ship is lit by the star giving it the most light (``session.star``); the eye adapts to all
            # the starlight there, so a fainter companion's share sets how bright that light looks.
            star = solar.BY_ID[session.star] if session.star in places else None
            star_p = places[session.star][0] if star is not None else (0.0, 0.0, 0.0)
            sun = (star_p[0] - ship_pos[0], star_p[1] - ship_pos[1], star_p[2] - ship_pos[2])
            dist = math.sqrt(sun[0] ** 2 + sun[1] ** 2 + sun[2] ** 2) or 1.0
            light_dir = solar._r((sun[0] / dist, sun[1] / dist, sun[2] / dist))
            own = 0.0
            if star is not None:
                total = sum(solar.BY_ID[k].luminosity / max(math.dist(p, ship_pos) ** 2, 1.0)
                            for k, (p, _) in places.items() if solar.BY_ID[k].luminous)
                own = star.luminosity / max(dist * dist, 1.0) / max(total, 1e-30)
            insolation = max(session.insolation, MoonView.lamp_level(session))
            plan = sv.plan(view, places, ship_pos, insolation)
            teff = star.temperature if star is not None else solar.SOLAR_TEFF
            moon = sv.moon.prepare(view, places, t, ship_pos, q, session, sv.exposure, solar._sun_colour(), solar.E_1AU)
            r.begin(view, self.time, (light_dir, solar.sunlight(session.sunlit, teff, own)),
                    ground=moon.ground_ambient if moon is not None else None)
            parts = sv.moon.astronaut_parts(session, alpha, places, t, ship_pos)
            if moon is not None:
                ship_model = solar.ship_matrix((0.0, 0.0, 0.0), q)
                casters = [Caster(r.player_ship(), ship_model)]
                casters += [Caster(m, mx) for m, mx in solar.gear_parts(r, session, ship_model)]
                from starbound_remastered.gfx import humanoid

                casters += [Caster(r.model_mesh(("human", n), lambda n=n: humanoid.build_part(n)), mx) for n, mx in parts]
                casters += [Caster(mesh, mx) for _, mesh, mx, _, _ in sv.moon.frontier_props(self.world, session, alpha)]
                sv.moon.shadows(view, casters)
            if session.galaxy:
                self._galaxy_sky(r, view)  # planetfall: the home galaxy's sky (the render spaces are one)
            else:
                r.sol_sky(view, system_id=session.system, observer_pc=session.observer_pc(alpha),
                          beta=0.0 if tel.active else warpfx.sky_beta(self.warp_level),
                          vdir=mathx.normalize(solar.ship_matrix((0.0, 0.0, 0.0), q)[:3]),
                          deep_sky_saturation=1.0 if tel.active and tel.exposure > 1 else None,
                          deep_sky_gain=float(tel.exposure) if tel.active else 1.0)
            frame.window.adapt_range = warpfx.adaptation(self.warp_level, ADAPT_MAX)
            if sv.holes is not None and sv.holes.disk_drawn:
                from starbound_remastered.gfx.blackhole import DISK_ADAPT_MIN, DISK_ADAPT_MIN_CAMERA

                frame.window.adapt_range = (DISK_ADAPT_MIN_CAMERA if tel.active else DISK_ADAPT_MIN, ADAPT_MAX)
            sv.draw_points(view, plan, places, ship_pos)
            sv.draw_bodies(view, plan, places, t, ship_pos, session=session)
            if moon is not None:
                sv.moon.draw_frontier(session, self.time)
            sv.draw_field(self, view, places, ship_pos, t)
            if not tel.active:
                ship_model = sv.draw_ship(self, view, q, alpha)
                sv.draw_laser(self, ship_model)
                warpfx.draw_sol(r, self, view, ship_model, detail(cfg, "effects"))
            if parts:
                lamp = sv.moon._eva_pose[0] if sv.moon._eva_pose else None
                solar.draw_astronaut(r, parts, self.eva_camera.helmet, bool(eva and eva.lamp), lamp)
            r.finish()
        if self.photo is not None:
            return
        if self._hud is None:
            self._hud = SolHud(self)
        top = self.app.scenes.top is self
        if tel.active and eva is None:
            from starbound_remastered.ui.telescopehud import draw_telescope

            if top:
                draw_telescope(frame.ui, self, view)
        else:
            self._hud.draw(frame.ui, view, alpha, top=top)
            if top:
                self.transmissions.draw(frame.ui)
        if self.jump_flash > 0:
            k = self.jump_flash / JUMP_FLASH
            frame.window.flash = (3.0 * k * k, 3.2 * k * k, 3.6 * k * k)
        if self.hull_flash > 0:
            frame.window.flash = tuple(max(a, b) for a, b in zip(frame.window.flash, (0.25 * self.hull_flash, 0.0, 0.0)))

    def _galaxy_sky(self, r, view) -> None:  # type: ignore[no-untyped-def]
        """The home galaxy's backdrop around a planetfall: its stars and its band (the system's own star is drawn
        by the six-axis view)."""
        from starbound_remastered.core.config import detail
        from starbound_remastered.gfx.space import NEBULAE

        world = self.world
        spec = None
        if r.astronomical:
            from starbound_remastered.gfx.astrosky import SkyBuilder
            from starbound_remastered.sim import sky

            if self._sky_builder is None:
                self._sky_builder = SkyBuilder()
            g = world.galactic(world.ship.pos)
            xy = (g.x, g.y)
            pf = world.planetfall
            exclude = {pf.host_id} if pf is not None else set()
            quality = detail(self.app.config.display, "star_density")
            spec = self._sky_builder.want(sky.galaxy_sky_key(world.galaxy, xy, quality),
                                          lambda: sky.galaxy_sky(world.galaxy, xy, quality, exclude=exclude))
        if spec is not None:
            r.astro_sky(view, spec)
        else:
            r.sky(view, world.seed, NEBULAE[world.seed % len(NEBULAE)], 1.0)

    def diagnostics(self) -> list[str]:
        session = self.session
        if session is None:
            return []
        sv = self._solview
        return [f"sol t {session.t:.0f}  ref {session.reference}  alt {session.altitude / 1000:,.1f} km  "
                f"warp {session.warp}x  substeps {session.substeps}",
                f"discs {','.join(sv.drawn) if sv else '-'}  points {len(sv.pointed) if sv else 0}"]


__all__ = ["SolFlightScene", "flight_scene_for", "WARP_LEVELS"]
