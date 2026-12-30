"""Flight: piloting the ship through the streamed galaxy, seen from the hovering chase camera.

The rules are the original game's (``sim.world.SpaceWorld``): this scene feeds it controls each
fixed step and turns its events into notices, sounds, particles and camera shake, exactly as the
original flight scene did. Drawing is new: ``gfx.space`` draws the 3D world, ``ui.hud`` the HUD.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

from pygame.math import Vector2

from starbound_remastered.content.company import AMBER
from starbound_remastered.content.resources import resource
from starbound_remastered.core.saves import AUTOSAVE, AUTOSAVE_INTERVAL, SaveError
from starbound_remastered.core.scene import Scene
from starbound_remastered.gfx.camera import HoverCamera
from starbound_remastered.sim import mining_sites
from starbound_remastered.sim.autopilot import Autopilot
from starbound_remastered.sim.traffic import CivilianShot
from starbound_remastered.sim.combat import (
    EncounterStarted,
    EnemyDestroyed,
    EnemyEscaped,
    EnemyFired,
    EnemyHit,
    Evaded,
    LootCollected,
    PatrolProvoked,
)
from starbound_remastered.sim.landing import LandingCheck, check_landing
from starbound_remastered.sim.mining import AsteroidDepleted, CargoFull, LaserOverheated, OreExtracted
from starbound_remastered.sim.rigs import RigError
from starbound_remastered.sim.navigation import JumpCancelled, JumpCompleted, JumpStarted, WaypointReached
from starbound_remastered.sim.ship import ShipControls
from starbound_remastered.sim.survival import (
    HullDamaged,
    Refined,
    RepairFinished,
    ReserveTapped,
    ShipLost,
    SystemWarning,
)
from starbound_remastered.sim.upgrades import BoltHit, RockShattered, WeaponFired
from starbound_remastered.sim.world import (
    AmbushSprung,
    CrewRescued,
    FirstContact,
    MiningObjection,
    MissionCompleted,
    PlanetfallBegan,
    RescueBlocked,
    SpaceWorld,
    TerritoryEntered,
    WorldReading,
)
from starbound_remastered.ui.theme import PALETTE, UI, Color, lerp_color

log = logging.getLogger(__name__)

#: Sound in vacuum (SHR-019): what the cockpit plays for an effect that happens outside the ship (its sensor
#: tone and level); effects not listed make no sound at all out there.
VACUUM_SENSOR: dict[str, tuple[str, float]] = {
    "enemy_shoot": ("sensor", 0.7), "bolt_hit": ("sensor", 0.5), "shield_hit": ("sensor", 0.5),
    "explosion": ("sensor_big", 1.0), "shatter": ("sensor_big", 0.6), "crumble": ("sensor_big", 0.5),
}
HEARING_RANGE = 1200.0
JUMP_FLASH = 0.8
NOTICE_SECONDS = 3.5
FEED_LINES = 4
HINT_SECONDS = 14.0
SYSTEM_NAMES = {"fuel": "FUEL", "energy": "POWER", "hull": "HULL", "shield": "SHIELDS", "oxygen": "OXYGEN"}
MAX_BANK = 0.55


#: Seconds of flight between runs of the mining rigs' scheduler (the hauler's sales, the tugs).
RIG_SERVICE_SECONDS = 5.0


@dataclass
class Spark:
    pos: Vector2
    vel: Vector2
    life: float
    max_life: float
    color: Color | None = None
    height: float = 0.0
    vheight: float = 0.0


@dataclass
class OreParticle:
    pos: Vector2
    vel: Vector2
    color: Color
    life: float = 2.0


@dataclass
class FeedLine:
    resource: str
    count: int
    color: Color
    time_left: float = 2.5


@dataclass
class Notice:
    text: str
    color: Color
    time_left: float = NOTICE_SECONDS
    total: float = NOTICE_SECONDS


class FlightScene(Scene):
    photo = None  # photo mode (``scenes.photo``) while it is open: its camera is used and the HUD is left out

    def __init__(self, app, seed: int, world: SpaceWorld | None = None) -> None:  # type: ignore[no-untyped-def]
        super().__init__(app)
        self.seed = seed if world is None else world.seed
        self.world = world if world is not None else SpaceWorld(seed=seed)
        cfg = app.config.display
        self.camera = HoverCamera(fov_degrees=cfg.fov, shake_enabled=cfg.camera_shake)
        ship = self.world.ship
        # Origin shifts from building or restoring the world (a relocated legacy save rebases) are already in
        # the ship's position the camera snaps to: applying them again would throw the camera away.
        self.world.origin_shifts.clear()
        self.world.refresh_frame()
        self.camera.snap_to(ship.pos.x, ship.pos.y, ship.angle)
        self.autosave_timer = 0.0
        self.time = 0.0
        self.flame_tick = 0
        self.sparks: list[Spark] = []
        self.ore_particles: list[OreParticle] = []
        self.feed: list[FeedLine] = []
        self.notices: list[Notice] = []
        self.shield_flash = 0.0
        self.hull_flash = 0.0
        self.jump_flash = 0.0
        self.bank = 0.0
        self.prev_bank = 0.0
        self.thrust_level = 0.0
        self._evade_pressed = False
        self._charge_channel = None
        self._jump_status: tuple = (None, "")
        self._jump_status_step = -1
        self._landing = LandingCheck(False, "")
        self._interact_kind = "none"
        self._rig_hint: tuple[str, str] = ("", "")  # the interact key by a rig or a rock: (kind, text)
        # The loaded systems' fields and depots, nearest first (the HUD's markers; refreshed twice a second).
        self.mining_sites: list = mining_sites.galaxy_sites(self.world, charted=False)
        self.rig_rock = None  # with a rig in the hold: the nearest free rock it could take (the HUD's marker)
        self._rig_timer = 0.0
        self.scan_reading: WorldReading | None = None
        self.view = None  # the last FrameView drawn (HUD projection)
        self._space_view = None
        self._hud = None
        # Mouse flight (EVE-style orders): the autopilot flies, the mouse layer picks and gives orders.
        self.autopilot = Autopilot()
        self.warp_level = 0.0  # 0..1: how strongly the warp effects show (eased)
        self.scanner = False  # particle scanner overlay (neutrinos and the rest, colour-coded)
        self.destination: tuple[float, float] | None = None  # "fly here" marker
        from starbound_remastered.ui.orders import MouseFlight

        self.mouse = MouseFlight(self)
        self.camera.set_orbit(self.mouse_mode)
        # Multiplayer: a flight started from a server only ever saves to that server (never the local slots).
        self.multiplayer = app.net is not None
        # Planetfall (``sim.planet.planetfall``) flies the descent in six axes on this machine; a shared galaxy's
        # server keeps every ship in the plane, so multiplayer lands the classic way (the surface scenes).
        self.world.planetfall_allowed = not self.multiplayer
        self.chat = None  # ui.chat.ChatBox while connected
        self._net_bind()
        # The story campaign is single-player: a shared galaxy has no one story to tell.
        from starbound_remastered.ui.transmission import TransmissionPanel

        self.transmissions = TransmissionPanel(app.audio)
        if self.multiplayer:
            self.world.story_running = False
        self.world.sol_allowed = not self.multiplayer  # Sol is single-player (its clock is the player's own)
        if self.multiplayer and self.world.sol is not None:
            self.world.leave_sol()
        if self.world.migration_note:  # an old save, carried over to the real-scale galaxy
            note = self.world.migration_note.upper()
            self.notices.append(Notice(note, UI["warning"], 14.0, 14.0))  # long: give it time to be read
            self.world.migration_note = ""

    # Notices --------------------------------------------------------------------------------------------
    def notify(self, text: str, color: Color | None = None) -> None:
        """A short message under the HUD; up to three stack, the newest on top."""
        self.notices = [n for n in self.notices if n.text != text][-2:]
        self.notices.append(Notice(text, color or UI["text_bright"]))

    @property
    def _notice(self):  # type: ignore[no-untyped-def]
        """The newest notice as ``(text, colour, seconds left)`` (the original's single notice)."""
        if not self.notices:
            return None
        n = self.notices[-1]
        return (n.text, n.color, n.time_left)

    @property
    def mouse_mode(self) -> bool:
        return getattr(self.app.config.gameplay, "flight_controls", "mouse") == "mouse"

    def set_destination(self, point: tuple[float, float] | None) -> None:
        self.destination = point

    def sfx(self, name: str, volume: float = 1.0, pos=None) -> None:  # type: ignore[no-untyped-def]
        """Play an effect; with a world ``pos`` it is panned to where it happens, as the camera sees it.

        With realistic sound in space (``AudioConfig.vacuum``, SHR-019) an effect at a ``pos`` outside the
        ship happens in vacuum and is not heard: the cockpit sonifies what its sensors see instead (a soft
        tick for shots and hits, a low alert for a breakup). Effects on the ship itself have no ``pos`` and
        reach the pilot through the hull."""
        audio = self.app.audio
        pan = self._pan(pos) if pos is not None else 0.0
        if pos is not None and getattr(self.app.config.audio, "vacuum", "realistic") == "realistic":
            tone = VACUUM_SENSOR.get(name)
            if tone is not None:
                audio.play(tone[0], volume * tone[1], pan)
            return
        audio.play(name, volume, pan)

    def _pan(self, pos) -> float:  # type: ignore[no-untyped-def]
        offset = Vector2(pos) - self.world.ship.pos
        distance = offset.length()
        if distance < 1e-6:
            return 0.0
        camera = self.camera
        yaw = camera.orbit_yaw if camera.orbit else camera.yaw
        side = (offset.x * -math.sin(yaw) + offset.y * math.cos(yaw)) / distance  # +1: to the camera's right
        return side * min(1.0, distance / 120.0) * 0.85  # close sounds stay central

    def _distance_volume(self, pos) -> float:  # type: ignore[no-untyped-def]
        return max(0.15, min(1.0, 1.0 - self.world.ship.pos.distance_to(pos) / HEARING_RANGE))

    # Scene hooks ----------------------------------------------------------------------------------------
    def on_pause(self) -> None:
        """Another scene opened on top: drop any half-made click or open order menu."""
        self.mouse.close()

    def on_focus_lost(self) -> None:
        if self.app.pause_on_focus_loss:
            self.pause()

    def pause(self) -> None:
        from starbound_remastered.scenes.pause import PauseScene

        self.app.scenes.push(PauseScene(self.app, self))

    # Multiplayer ----------------------------------------------------------------------------------------------
    def _net_bind(self) -> None:
        net = self.app.net
        if net is None:
            return
        if self.chat is None or self.chat.session is not net:
            from starbound_remastered.ui.chat import ChatBox

            self.chat = ChatBox(net)
        net.state_source = self.net_state

    def net_state(self) -> dict | None:
        """This ship's state for the server (``None`` while there is nothing sensible to send)."""
        from starbound_remastered.core.saves import describe_location
        from starbound_remastered.net.session import ship_state
        from starbound_remastered.scenes.station import StationScene

        stack = self.app.scenes.stack
        if self not in stack:
            return None
        docked = any(isinstance(s, StationScene) for s in stack)
        return ship_state(self.world, landed=self.landed(), docked=docked, bank=self.bank,
                          place=describe_location(self.world))

    def _net_effects(self) -> None:
        net = self.app.net
        if not self.multiplayer:
            return
        if net is None or net.closed:
            reason = (net.error if net is not None else "") or "disconnected"
            self.app.disconnect()
            self.multiplayer_lost(reason)
            return
        self._net_bind()
        from starbound_remastered.net.session import world_locator

        net.locate = world_locator(self.world)  # other pilots in this world's local frame
        for event in net.drain_events():
            if event.kind == "chat":
                continue  # the chat box shows it
            color = {"error": UI["danger"], "warning": UI["warning"], "invite": UI["good"]}.get(event.kind)
            self.notify(event.text.upper()[:70], color)
            if event.kind == "invite":
                self.sfx("ui_select")
        # The autopilot can fly to, orbit and keep range on other pilots.
        from starbound_remastered.sim.autopilot import Track

        self.world.pilots = {str(p.id): Track(Vector2(p.x, p.y), Vector2(p.vx, p.vy), 11.0)
                             for p in net.pilots.values()}

    def multiplayer_lost(self, reason: str) -> None:
        """The server went away: this flight can't be saved anywhere now, so offer to reconnect."""
        from starbound_remastered.scenes.multiplayer import ConnectionLostScene

        self.chat = None
        self.world.pilots = {}
        log.warning("Multiplayer connection lost: %s", reason)
        if not isinstance(self.app.scenes.top, ConnectionLostScene):
            self.app.scenes.push(ConnectionLostScene(self.app, reason))

    def handle_event(self, event) -> bool:  # type: ignore[no-untyped-def]
        if self.chat is not None and self.chat.open:
            return self.chat.handle_event(event, self.app.stats.frames)
        return False

    def open_chat(self, prefix: str = "") -> None:
        net = self.app.net
        if net is None or not net.online or self.chat is None:
            return
        self.mouse.close()
        self.chat.start(self.app.stats.frames, prefix)

    def handle_action(self, action: str) -> None:
        world = self.world
        if action == "chat":
            self.open_chat()
            return
        if action == "photo":
            self.open_photo()
            return
        if action == "pause" and self.mouse.menu is not None:
            self.mouse.close()
        elif action == "pause":
            self.pause()
        elif action == "interact":
            self.try_land()
        elif action == "inventory":
            self.open_inventory()
        elif action == "mine" and not world.laser.installed:
            self.notify("NO MINING LASER FITTED", UI["warning"])
            self.sfx("ui_error")
        elif action == "mine" and not world.systems.can_fire_laser:
            self.notify("NOT ENOUGH POWER FOR THE LASER", UI["warning"])
            self.sfx("ui_error")
        elif action == "evade":
            self._evade_pressed = True
        elif action == "journal":
            self.open_journal()
        elif action == "map":
            self.open_map()
        elif action == "jump":
            if world.jump_charge is not None:
                world.pending_nav_events += world.cancel_jump()
            else:
                reason = world.start_jump()
                if reason:
                    self.notify(reason, UI["warning"])
                    self.sfx("ui_error")
        elif action == "story_jump":
            if world.jump_charge is not None and world.jump_leg is not None and world.jump_leg.kind == "story":
                world.pending_nav_events += world.cancel_jump("STORY JUMP CANCELLED")
            elif world.jump_charge is None:
                reason = world.start_story_jump()
                if reason:
                    self.notify(reason, UI["warning"])
                    self.sfx("ui_error")
        elif action == "warp":
            self.warp_to_selection()
        elif action == "mining_site":
            self.course_to_mining_site()
        elif action == "cruise":
            self.toggle_cruise()
        elif action == "flight_assist":
            world.ship.assist = not world.ship.assist
            self.notify("FLIGHT ASSIST ON" if world.ship.assist else "FLIGHT ASSIST OFF - NEWTONIAN",
                        UI["good"] if world.ship.assist else UI["warning"])
            self.sfx("ui_select")
        elif action == "scanner":
            self.scanner = not self.scanner
            self.notify("PARTICLE SCANNER ON" if self.scanner else "PARTICLE SCANNER OFF", UI["text_dim"])
            self.sfx("ui_select")
        elif action == "hail":
            if world.sidequests.hail is not None:
                self.answer_hail()
            else:
                self.open_comms()
        elif action == "fire" and not world.cannon.installed:
            self.notify("NO WEAPON FITTED - BUY A PULSE CANNON AT A STATION", UI["warning"])
        elif action == "fire" and world.systems.energy.value < world.cannon.energy:
            self.notify("NOT ENOUGH POWER FOR THE CANNON", UI["warning"])
        elif action == "repair":
            refused = world.start_repair()
            if refused is not None:
                self.notify(refused.reason, UI["warning"])
            else:
                self.notify("FIELD REPAIR STARTED - HOLD STEADY", UI["good"])

    def handle_mouse(self, event) -> bool:  # type: ignore[no-untyped-def]
        import pygame

        if event.type == pygame.MOUSEWHEEL:
            self.camera.zoom_by(0.9 if event.y > 0 else 1.1)
            return True
        if self.mouse_mode:
            return self.mouse.handle_mouse(event, self.view)
        return False

    def open_photo(self) -> None:
        from starbound_remastered.scenes.photo import PhotoScene

        def follow(view: Any, alpha: float) -> tuple[float, float, float]:
            pos, _ = self.world.ship.interpolated(alpha)
            return view.rel(pos.x, pos.y)

        if self.view is not None:
            self.app.scenes.push(PhotoScene(self.app, self, (0.0, 1.0, 0.0), (0.0, 0.0, 0.0), follow=follow))

    def open_map(self) -> None:
        from starbound_remastered.scenes.navmap import NavMapScene

        self.app.scenes.push(NavMapScene(self.app, self))

    def open_journal(self) -> None:
        from starbound_remastered.scenes.journal import JournalScene

        self.app.scenes.push(JournalScene(self.app, self))

    def open_inventory(self) -> None:
        from starbound_remastered.scenes.inventory import InventoryScene

        self.app.scenes.push(InventoryScene(self.app, self.world, self))

    def open_rescue(self, cause: str) -> None:
        from starbound_remastered.scenes.rescue import RescueScene

        self.app.scenes.push(RescueScene(self.app, self, cause))

    def open_comms(self, first_contact=None) -> None:  # type: ignore[no-untyped-def]
        from starbound_remastered.scenes.comms import CommsScene

        world = self.world
        if first_contact is not None:
            self.app.scenes.push(CommsScene(self.app, self, "first_contact", first_contact))
        elif world.territory is not None and world.territory.id in world.diplomacy.contacted:
            self.app.scenes.push(CommsScene(self.app, self, "talk", world.territory))
        elif world.territory is not None and world.pending_contact == world.territory.id:
            self.app.scenes.push(CommsScene(self.app, self, "first_contact", world.territory))
        elif world.diplomacy.contacted:
            self.app.scenes.push(CommsScene(self.app, self, "contacts"))
        else:
            self.notify("NO CIVILISATIONS CONTACTED YET - NOBODY TO HAIL", UI["text_dim"])

    def try_land(self) -> bool:
        """Dock or land if in position; otherwise explain why not."""
        world = self.world
        if world.stranded():
            self.open_rescue("stranded")
            return False
        action, target = world.interaction_target()
        if action == "dock":
            if not target.allowed:
                self.notify(target.reason or "CANNOT DOCK", UI["warning"])
                return False
            from starbound_remastered.scenes.station import start_docking

            return start_docking(self.app, self, target.station_id)
        if self.rig_action():
            return False
        check = check_landing(world)
        if world.planetfall_allowed:
            # Landing is planetfall now: fly below 300 km over the world and the descent goes on in six axes.
            reading = world.nearest_world()
            if reading is not None and reading.profile is not None and reading.profile.landable:
                self.notify(f"DESCEND BELOW 300 KM FOR PLANETFALL ON {reading.name.upper()}"
                            f" ({reading.distance / 1000:,.0f} KM)", UI["text_dim"])
            else:
                self.notify(check.reason or "NOTHING TO LAND ON", UI["warning"])
            return False
        if not check.allowed:
            self.notify(check.reason or "NOTHING TO LAND ON", UI["warning"])
            return False
        reading = world.find_world(check.target_id)
        if reading is None:
            return False
        world.ship.vel.update(reading.velocity)
        from starbound_remastered.scenes.surface import LandingScene

        self.app.scenes.push(LandingScene(self.app, self, reading, check.region))
        return True

    def rig_action(self) -> bool:
        """The interact key by a mining rig or a rock to anchor one to: do it. ``False`` when there's none."""
        from starbound_remastered.scenes.station import rig_collection_text

        world = self.world
        kind, target, text = world.rig_interaction()
        if not kind:
            if text:
                self.notify(text, UI["warning"])
                self.sfx("ui_error")
                return True
            return False
        try:
            if kind == "anchor":
                rig = world.anchor_rig(target)
                self.notify(f"MINING RIG ANCHORED IN {rig.field_name.upper()} - IT CUTS "
                            f"{rig.composition.definition.name.upper()} ON ITS OWN", PALETTE["gold"])
                self.sfx("dock")
            else:
                result = world.rigs.collect(world, target)
                self.notify(rig_collection_text(result), UI["good"] if result.taken or result.packed
                            else UI["warning"])
                self.sfx("ore" if result.taken else "chime")
        except RigError as error:
            self.notify(str(error), UI["warning"])
            self.sfx("ui_error")
        return True

    # Simulation -------------------------------------------------------------------------------------------
    def read_controls(self) -> ShipControls:
        held = self.app.input.held_actions() if self.app.input else frozenset()
        return ShipControls(thrust="thrust" in held, reverse="reverse" in held, rotate_left="rotate_left" in held,
                            rotate_right="rotate_right" in held, brake="brake" in held, mine="mine" in held,
                            fire="fire" in held, evade=self._take_evade())

    def _take_evade(self) -> bool:
        pressed, self._evade_pressed = self._evade_pressed, False
        return pressed

    def pilot(self, manual: ShipControls, dt: float) -> ShipControls:
        """Manual controls merged with the autopilot's. A flight key cancels the current order."""
        ap = self.autopilot
        if ap.active and not self.world.warp.active and (manual.thrust or manual.reverse or manual.rotate_left or manual.rotate_right
                          or manual.brake):
            ap.cancel()
            self.destination = None
            self.notify("MANUAL CONTROL", UI["text_dim"])
        if not ap.active:
            return manual
        if self.world.systems.lost or self.world.jump_charge is not None:
            ap.cancel()
            return manual
        auto = ap.step(self.world, dt)
        return ShipControls(thrust=auto.thrust, reverse=False, rotate_left=auto.rotate_left,
                            rotate_right=auto.rotate_right, brake=auto.brake, mine=manual.mine or auto.mine,
                            fire=manual.fire or auto.fire, evade=manual.evade)

    def _warp_effects(self) -> None:
        from starbound_remastered.sim.warp import WarpCancelled, WarpCompleted, WarpEngaged, WarpStarted

        events, self.world.warp_events = self.world.warp_events, []
        for event in events:
            match event:
                case WarpStarted(name=name, distance=distance):
                    self._charge_channel = self.app.audio.play("jump_charge")
                    self.notify(f"WARP DRIVE ENGAGED - {name.upper()} {distance:,.0f} m", UI["highlight"])
                case WarpEngaged():
                    self._stop_charge_sound()
                    self.sfx("jump")
                    self.camera.add_shake(2.5)
                    self.jump_flash = JUMP_FLASH * 0.45
                case WarpCompleted(name=name):
                    self.sfx("evade")
                    self.camera.add_shake(1.5)
                    self.jump_flash = JUMP_FLASH * 0.3
                    if not self.autopilot.active:
                        self.notify(f"DROPPED OUT OF WARP AT {name.upper()}", UI["good"])
                case WarpCancelled(reason=reason):
                    self._stop_charge_sound()
                    self.notify(reason, UI["warning"])

    def toggle_cruise(self) -> None:
        """The cruise key: engage the cruise drive in open space, or drop out of it."""
        from starbound_remastered.sim import cruise

        world = self.world
        if world.cruise.active:
            cruise.drop(world, "")
            return
        reason = cruise.engage(world)
        if reason:
            self.notify(reason, UI["warning"])
            self.sfx("ui_error")
            return
        self.autopilot.cancel()
        self.destination = None
        self._charge_channel = self.app.audio.play("jump_charge")
        self.notify("CRUISE DRIVE SPOOLING", UI["highlight"])

    def _cruise_effects(self) -> None:
        from starbound_remastered.sim.cruise import CruiseDropped, CruiseEngaged

        events, self.world.cruise_events = self.world.cruise_events, []
        for event in events:
            match event:
                case CruiseEngaged():
                    self._stop_charge_sound()
                    self.sfx("jump")
                    self.camera.add_shake(1.5)
                    self.notify("CRUISE - THRUST TO RAISE SPEED, REVERSE TO LOWER", UI["highlight"])
                case CruiseDropped(reason=reason):
                    self._stop_charge_sound()
                    self.sfx("evade")
                    self.camera.add_shake(1.0)
                    self.notify(f"DROPPED OUT OF CRUISE - {reason}" if reason else "DROPPED OUT OF CRUISE",
                                UI["warning"] if reason else UI["good"])

    def rig_schedule(self) -> None:
        """Run the mining rigs' scheduler (``RigLog.update``) and announce what the hauler and tugs did."""
        from starbound_remastered.scenes.station import run_milestones, run_rig_schedule

        run_rig_schedule(self)
        run_milestones(self)

    def course_to_mining_site(self) -> None:
        """The mining-site key (3): set the course to the nearest asteroid field or Vanecroft depot (pressed again,
        the next), so belts are easy to find at real scale. A site in a far system is reached by jump, then warp."""
        from starbound_remastered.core.units import distance as fmt_distance
        from starbound_remastered.ui.hud import key_for

        world = self.world
        rock = self.rig_rock
        if rock is not None and not (self.autopilot.active and self.autopilot.order.target is not None
                                     and self.autopilot.order.target.id == rock[4].id):
            # A rig in the hold: fly to the nearest rock that can take it first (again: the mining sites).
            from starbound_remastered.sim.autopilot import Order, TargetRef

            self.autopilot.command(Order("approach", TargetRef("rock", rock[4].id, "rock for the rig")), world)
            self.notify(f"AUTOPILOT: TO THE NEAREST ROCK FOR YOUR RIG · {fmt_distance(rock[0])} · "
                        f"{key_for(self.app, 'interact')} ANCHORS IT THERE", AMBER)
            self.sfx("ui_select")
            return
        sites = mining_sites.galaxy_sites(world)
        if not sites:
            self.notify("NO ASTEROID BELTS CHARTED NEARBY - EXPLORE TO CHART MORE", UI["warning"])
            self.sfx("ui_error")
            return
        current = world.nav.route[0].id if world.nav.route and not world.sol_course else ""
        i = mining_sites.next_after(sites, current)
        site = sites[i]
        assert site.waypoint is not None
        world.sol_course = False
        world.nav.set_destination(site.waypoint)
        plan = world.route_plan()
        jump = bool(plan.legs) and plan.legs[0].kind == "jump"
        how = (f"{key_for(self.app, 'jump')} JUMPS, THEN {key_for(self.app, 'warp')} WARPS" if jump
               else f"{key_for(self.app, 'warp')} WARPS THERE")
        self.notify(f"COURSE {i + 1}/{len(sites)}: {site.name.upper()} ({site.label}, {site.system_name.upper()}) "
                    f"· {fmt_distance(site.distance)} · {how}", AMBER)
        self.sfx("ui_select")

    def warp_to_selection(self) -> None:
        """The warp key: warp to the selected object, or else to the next route waypoint."""
        from starbound_remastered.sim.autopilot import Order
        from starbound_remastered.sim.warp import WARP_MIN

        world = self.world
        if world.warp.active:
            self.notify("ALREADY IN WARP", UI["text_dim"])
            return
        target = self.mouse.selected if self.mouse_mode else None
        if target is not None:
            self.autopilot.command(Order("warp", target), world)
            return
        route = world.nav.route
        point = world.waypoint_position(route[0]) if route else None
        if point is not None and world.ship.pos.distance_to(point) >= WARP_MIN:
            ref = self._waypoint_target(route[0])
            if ref is not None:
                # A station, world or point of interest: warp to the object itself, which drops out a safe
                # gap from its surface, matched to its motion. Warping to its centre as a bare point dropped
                # the ship inside the planet at orbital speed (the story's targets head the route).
                self.autopilot.command(Order("warp", ref), world)
            else:
                self.autopilot.command(Order("warp", point=point, name=route[0].name), world)
            self.set_destination((point.x, point.y))
            return
        self.notify("NOTHING TO WARP TO - SELECT A TARGET OR PLOT A ROUTE", UI["warning"])
        self.sfx("ui_error")

    def _order_effects(self) -> None:
        for event in self.autopilot.take_events():
            if event.kind == "done":
                self.destination = None
                if event.text:
                    self.notify(event.text, UI["good"] if event.good else UI["warning"])
            elif event.kind in ("dock", "land"):
                self.destination = None
                self.try_land()

    def _waypoint_target(self, waypoint):  # type: ignore[no-untyped-def]
        """The autopilot target for a station, world or point-of-interest waypoint in the loaded area."""
        from starbound_remastered.sim.autopilot import TargetRef

        world = self.world
        if waypoint.kind == "station" and world.find_station(waypoint.id) is not None:
            return TargetRef("body", waypoint.id, waypoint.name, station=True)
        if waypoint.kind == "world":
            reading = world.find_world(waypoint.id)
            if reading is not None and reading.kind != "rogue planet":
                return TargetRef("body", waypoint.id, waypoint.name, landable=reading.profile.landable)
            if reading is not None:
                return TargetRef("poi", waypoint.id, waypoint.name)
        if waypoint.kind == "poi" and world.find_poi(waypoint.id) is not None:
            return TargetRef("poi", waypoint.id, waypoint.name)
        if waypoint.kind == "field" and world.find_field(waypoint.id) is not None:
            return TargetRef("field", waypoint.id, waypoint.name)
        return None

    def snap_camera(self) -> None:
        """Put the camera on the ship at once (after a jump, a tow or leaving a station). Pending origin shifts
        are applied first: the ship's position already includes them, and draining them on the next update
        would move the snapped camera a second time (after a rescue tow, by the whole tow distance)."""
        self._follow_origin()
        self.world.refresh_frame()  # the ship may have been moved to another body's frame
        ship = self.world.ship
        self.camera.snap_to(ship.pos.x, ship.pos.y, ship.angle)

    def _follow_origin(self) -> None:
        """The world's floating origin moved (``SpaceWorld.rebase``): shift everything the scene keeps in
        local coordinates by the same amount, so nothing on screen jumps."""
        shifts, self.world.origin_shifts = self.world.origin_shifts, []
        for shift in shifts:
            self.camera.shift(shift.x, shift.y)
            for item in (*self.sparks, *self.ore_particles):
                item.pos -= shift
            if self.destination is not None:
                self.destination = (self.destination[0] - shift.x, self.destination[1] - shift.y)
            self.autopilot.shift(shift)
            self.mouse.shift(shift)
            net = self.app.net
            if self.multiplayer and net is not None:
                net.shift(shift.x, shift.y)
            if self.view is not None:  # the last frame's view, until the next one is drawn (mouse picking)
                from dataclasses import replace

                self.view = replace(self.view, origin=(self.view.origin[0] - shift.x, self.view.origin[1] - shift.y))
            if self._space_view is not None:
                self._space_view.shift(shift.x, shift.y)

    def update(self, dt: float) -> None:
        self.time += dt
        self.flame_tick += 1
        self._net_effects()
        self.camera.set_orbit(self.mouse_mode)
        if not self.mouse_mode and self.autopilot.active and self.autopilot.order.kind != "warp":
            self.autopilot.cancel()
        controls = self.pilot(self.read_controls(), dt)
        events = self.world.step(controls, dt)
        self._follow_origin()
        self._order_effects()
        self._warp_effects()
        self._cruise_effects()
        ship = self.world.ship
        warp = self.world.warp
        self.warp_level += ((1.0 if warp.in_warp else 0.35 * warp.spool if warp.active else 0.0) - self.warp_level) \
            * (1.0 - math.exp(-(5.0 if warp.active else 2.5) * dt))
        carry = ship.frame_vel * dt
        self.camera.follow(ship.pos.x, ship.pos.y, ship.angle, min(ship.rel_speed, ship.spec.max_speed), dt,
                           rigid=warp.in_warp or self.world.cruise.folded, carry=(carry.x, carry.y))
        turn = (1.0 if controls.rotate_right else 0.0) - (1.0 if controls.rotate_left else 0.0)
        self.prev_bank = self.bank
        self.bank += (turn * MAX_BANK - self.bank) * (1.0 - math.exp(-6.0 * dt))
        target_thrust = 1.0 if ship.thrusting else 0.35 if ship.reversing or ship.braking else 0.0
        self.thrust_level += (target_thrust - self.thrust_level) * (1.0 - math.exp(-10.0 * dt))
        # Moved before this step's new ones are added: at orbital speed one step's head start is hundreds of metres.
        for spark in self.sparks:
            spark.pos += spark.vel * dt
            spark.height += spark.vheight * dt
            spark.life -= dt
        self.sparks = [s for s in self.sparks if s.life > 0]
        for event in events:
            self.sfx("bump", min(1.0, 0.3 + event.impact_speed / 80.0))
            self.camera.add_shake(min(4.0, event.impact_speed / 30.0))
            count = 6 + int(event.impact_speed / 15)
            for i in range(count):
                angle = (i / count) * 2 * math.pi + self.time
                speed = 20 + (i * 37 % 40)
                velocity = Vector2(math.cos(angle), math.sin(angle)) * speed + ship.frame_vel
                self.sparks.append(Spark(Vector2(event.position), velocity, 0.5, 0.5, None, 0.0, (i % 5 - 2) * 8.0))
        self._mining_effects(dt)
        self._weapon_effects()
        self._civ_effects()
        self._combat_effects()
        self._survival_effects()
        del self.sparks[:-400]
        self.shield_flash = max(0.0, self.shield_flash - dt)
        self.hull_flash = max(0.0, self.hull_flash - dt)
        self.jump_flash = max(0.0, self.jump_flash - dt)
        self.autosave_timer += dt
        if self.autosave_timer >= AUTOSAVE_INTERVAL and not self.world.save_blocker():
            self.autosave()
        for n in self.notices:
            n.time_left -= dt
        self.notices = [n for n in self.notices if n.time_left > 0]
        if self.flame_tick % 6 == 0:
            action, target = self.world.interaction_target()
            self._interact_kind = action
            if action == "dock":
                self._landing = LandingCheck(target.allowed, target.reason, target.station_id, target.station_name)
            else:
                self._landing = target
            kind, _, text = self.world.rig_interaction() if action != "dock" else ("", None, "")
            self._rig_hint = (kind, text)
            self.scan_reading = self.world.nearest_world()
        if self.flame_tick % 30 == 1:  # from the first frame, then twice a second
            self.mining_sites = mining_sites.galaxy_sites(self.world, charted=False)
            from starbound_remastered.content.company import RIG_ITEM

            self.rig_rock = self.world.nearest_rig_rock(free=True) \
                if self.world.ship.cargo.units(RIG_ITEM) > 0 else None
        self._rig_timer += dt
        if self._rig_timer >= RIG_SERVICE_SECONDS:
            self._rig_timer = 0.0
            self.rig_schedule()
        self._mission_effects()
        self._nav_effects()
        self._story_effects(dt)
        self._sidequest_effects()

    def interpolated_bank(self, alpha: float) -> float:
        return self.prev_bank + (self.bank - self.prev_bank) * alpha

    def jump_status(self) -> tuple:
        if self._jump_status_step < 0 or self.world.steps - self._jump_status_step >= 10:
            self._jump_status = self.world.jump_status()
            self._jump_status_step = self.world.steps
        return self._jump_status

    # Saving ---------------------------------------------------------------------------------------------------
    def landed(self) -> bool:
        from starbound_remastered.scenes.surface import LandingScene, SurfaceScene, TakeoffScene

        return any(isinstance(s, (LandingScene, SurfaceScene, TakeoffScene)) for s in self.app.scenes.stack)

    def on_background(self, top: bool) -> None:
        if top:
            self.pause()
        self.on_quit()

    def on_quit(self) -> None:
        if not self.landed():
            self.autosave(quiet=True)

    def autosave(self, quiet: bool = False) -> bool:
        self.autosave_timer = 0.0
        if self.world.save_blocker():
            return False
        if self.multiplayer:
            return self.save_to_server(quiet)
        try:
            self.app.saves.save(AUTOSAVE, self.world)
        except SaveError as error:
            log.warning("Autosave failed: %s", error)
            if not quiet:
                self.notify(f"AUTOSAVE FAILED: {str(error).upper()[:40]}", UI["danger"])
            return False
        return True

    def save_to_server(self, quiet: bool = True) -> bool:
        from starbound_remastered.sim.snapshot import capture_world

        net = self.app.net
        if net is None or not net.online:
            return False  # never into the local slots: those hold the single-player flights
        sent = net.upload_save(capture_world(self.world))
        if not sent and not quiet:
            self.notify("SAVE FAILED: NOT CONNECTED", UI["danger"])
        return sent

    # Sound -------------------------------------------------------------------------------------------------------
    @property
    def music(self) -> str | None:
        return "combat" if self.world.combat.hostiles else "space"

    def _stop_charge_sound(self) -> None:
        if self._charge_channel is not None:
            self._charge_channel.fadeout(150)
            self._charge_channel = None

    def sound_frame(self, audio) -> None:  # type: ignore[no-untyped-def]
        world = self.world
        systems = world.systems
        if systems.lost:
            return
        audio.radio = True  # hails and comms arrive over the radio
        ship = world.ship
        engine = 1.0 if ship.thrusting else 0.6 if ship.reversing else 0.35 if ship.braking else 0.0
        if engine:
            audio.loop("engine", engine)
        audio.loop("hum", 0.5)
        if world.laser.firing:
            audio.loop("laser")
        if world.scooping:
            audio.loop("scoop", 0.8)
        if any(level in ("critical", "empty") for _, level in systems.alerts()):
            audio.loop("alarm", 0.6)

    # Effects (as in the original flight scene) ------------------------------------------------------------
    def _burst(self, pos, count: int, speed: float, life: float, colors: tuple, lift: float = 25.0) -> None:  # type: ignore[no-untyped-def]
        carry = self.world.ship.frame_vel  # debris stays with what it came from, not behind in its orbit
        for i in range(count):
            a = i / count * 2 * math.pi + self.time
            s = speed * (0.5 + ((i * 37) % 50) / 50)
            self.sparks.append(Spark(Vector2(pos), Vector2(math.cos(a), math.sin(a)) * s + carry, life, life,
                                     colors[i % len(colors)], 0.0, ((i * 53) % 21 - 10) / 10 * lift))

    def _combat_effects(self) -> None:
        world = self.world
        for event in world.traffic_events:
            if isinstance(event, CivilianShot):
                self.sfx("shield_hit", self._distance_volume(event.pos), event.pos)
                if event.changes:  # the first hit on this ship
                    self.sfx("warning")
                    civ = world.civs.by_id[event.civ_id]
                    self.notify(f"YOU FIRED ON THE {event.class_name.upper()} {event.ship.upper()} - STANDING LOST WITH "
                                f"THE {civ.species.upper()}", UI["danger"])
        for event in world.combat_events:
            match event:
                case EncounterStarted(names=names, hostile=hostile):
                    self.sfx("warning")
                    counts: dict[str, int] = {}
                    for name in names:
                        counts[name] = counts.get(name, 0) + 1
                    text = ", ".join(f"{n.upper()}{f' x{c}' if c > 1 else ''}" for n, c in counts.items())
                    if hostile:
                        self.notify(f"HOSTILE CONTACT: {text}", UI["danger"])
                    else:
                        self.notify(f"PATROL PASSING: {text}", UI["text_dim"])
                case EnemyFired(pos=pos):
                    self.sfx("enemy_shoot", self._distance_volume(pos), pos)
                    self.sparks.append(Spark(Vector2(pos), Vector2(world.ship.frame_vel), 0.12, 0.12, PALETTE["orange"]))
                case EnemyHit(pos=pos, shield=shield):
                    self.sfx("shield_hit" if shield else "bolt_hit", self._distance_volume(pos), pos)
                    self._burst(pos, 8, 60, 0.35, (PALETTE["sky"],) if shield else (None,))
                case EnemyDestroyed(name=name, pos=pos, bounty=bounty, reputation=changes):
                    self.sfx("explosion", self._distance_volume(pos), pos)
                    self.camera.add_shake(5.0)
                    self._burst(pos, 60, 90, 1.2, (PALETTE["orange"], PALETTE["pale_yellow"], None), lift=50)
                    text = f"{name.upper()} DESTROYED" + (f" - BOUNTY +{bounty} CR" if bounty else "")
                    lost = [c for c, d in changes.items() if d < 0]
                    self.notify(text + (" - STANDING LOST" if lost else ""), UI["danger"] if lost else UI["good"])
                case EnemyEscaped(name=name):
                    self.notify(f"{name.upper()} ESCAPED", UI["text_dim"])
                case PatrolProvoked(civ_id=civ_id):
                    self.sfx("warning")
                    civ = world.civs.by_id[civ_id]
                    self.notify(f"YOU FIRED ON A {civ.species} PATROL - THEY ARE HOSTILE", UI["danger"])
                case LootCollected(items=items, lost=lost):
                    self.sfx("pickup")
                    for item_id, units in items.items():
                        color = lerp_color(PALETTE[resource(item_id).color], PALETTE["white"], 0.3)
                        self.feed.append(FeedLine(item_id, units, color))
                    self.feed = self.feed[-FEED_LINES:]
                    self.notify("SALVAGE RECOVERED" + (" - HOLD FULL, SOME LOST" if lost else ""),
                                UI["warning"] if lost else UI["good"])
                case Evaded(direction=direction):
                    self.sfx("evade")
                    ship = world.ship
                    for i in range(10):
                        self.sparks.append(Spark(ship.pos - direction * (4 + i * 2),
                                                 ship.frame_vel - direction * 40, 0.4, 0.4, PALETTE["cyan"]))

    def _civ_effects(self) -> None:
        world = self.world
        for event in world.civ_events:
            match event:
                case TerritoryEntered(civ=civ, previous=previous):
                    if civ is None:
                        self.notify(f"LEAVING {previous.name} SPACE" if previous else "UNCLAIMED SPACE",
                                    UI["text_dim"])
                    else:
                        label = world.diplomacy.label(civ.id)
                        self.notify(f"ENTERING {civ.name} SPACE - {label}", PALETTE[civ.color])
                case FirstContact(civ=civ):
                    self.sfx("hail")
                    self.open_comms(civ)
                case MiningObjection(civ=civ):
                    self.sfx("warning")
                    self.notify(f"THE {civ.species} OBJECT TO MINING IN THEIR SPACE", UI["warning"])

    def _nav_effects(self) -> None:
        for event in self.world.nav_events:
            match event:
                case JumpStarted():
                    self._charge_channel = self.app.audio.play("jump_charge")
                case JumpCancelled(reason=reason):
                    self._stop_charge_sound()
                    self.notify(reason, UI["warning"])
                case JumpCompleted(leg=leg) if leg.kind == "intergalactic":
                    self._stop_charge_sound()
                    self.sfx("jump")
                    self.enter_sol()
                    return
                case PlanetfallBegan(world_id=world_id, world_name=name):
                    self.enter_planetfall(world_id, name)
                    return
                case JumpCompleted(leg=leg):
                    self.autosave()
                    self.sfx("jump")
                    self.snap_camera()
                    self.autopilot.cancel()
                    self.mouse.select(None)
                    self.destination = None
                    self.jump_flash = JUMP_FLASH
                    if leg.kind == "story":
                        self.notify(f"ARRIVED AT {leg.waypoint.upper()} - {leg.sectors:.1f} SECTORS "
                                    f"(-{leg.fuel:.0f} FUEL)", PALETTE["gold"])
                    else:
                        self.notify(f"JUMPED {leg.sectors:.1f} SECTORS (-{leg.fuel:.0f} FUEL)", UI["highlight"])
                case WaypointReached(waypoint=waypoint, last=last):
                    self.sfx("chime")
                    word = "DESTINATION" if last else "WAYPOINT"
                    self.notify(f"{word} REACHED: {waypoint.name.upper()}", UI["good"])

    def enter_planetfall(self, world_id: str, name: str) -> None:
        """Below planetfall height (``world.enter_planetfall`` has run): fly on down in six axes. A landing
        ordered of the autopilot carries on as the autoland."""
        from starbound_remastered.scenes.solflight import SolFlightScene

        session = self.world.sol
        if session is None:
            return
        ap = self.autopilot
        landing = ap.active and ap.order is not None and ap.order.kind == "land" and \
            ap.order.target is not None and ap.order.target.id == world_id
        ap.cancel()
        self.destination = None
        sol = SolFlightScene(self.app, self.world)
        sol.multiplayer = self.multiplayer
        sol.notify(f"PLANETFALL - {name.upper()}", UI["highlight"])
        if landing:
            reason = session.toggle_autoland(self.world)  # type: ignore[attr-defined]
            if reason:
                sol.notify(reason, UI["warning"])
        else:
            from starbound_remastered.ui.hud import key_for

            sol.notify(f"{key_for(self.app, 'autoland')}: AUTOLAND  ·  {key_for(self.app, 'warp')} / "
                       f"{key_for(self.app, 'jump')}: THE GALAXY'S DRIVES, FROM RIGHT HERE", UI["text_dim"])
        self.app.scenes.reset(sol)

    def enter_sol(self) -> None:
        """The intergalactic jump arrived (``world.enter_sol`` has run): fly on in Sol's own scene."""
        from starbound_remastered.scenes.solflight import JUMP_FLASH as SOL_FLASH, SolFlightScene

        if self.world.sol is None:
            return
        sol = SolFlightScene(self.app, self.world)
        sol.jump_flash = SOL_FLASH
        sol.notify("INTERGALACTIC JUMP COMPLETE - SOL, MILKY WAY", UI["highlight"])
        sol.notify(f"{self.world.sol.date} - EARTH AHEAD", UI["text"])
        sol.autosave(quiet=True)
        self.app.scenes.reset(sol)

    def _story_effects(self, dt: float) -> None:
        from starbound_remastered.sim import story

        for event in self.world.story.drain():
            match event:
                case story.Transmission(script=script):
                    self.transmissions.push(script)
                case story.CutsceneStarted(cutscene=cutscene, target=target):
                    self.play_cutscene(cutscene, target)
                case story.ObjectiveChanged(text=text):
                    self.sfx("chime", 0.7)
                    self.notify(f"OBJECTIVE: {text.upper()}", PALETTE["gold"])
                case story.ChapterCompleted(number=number, title=title, reward=reward):
                    self.sfx("fanfare")
                    self.notify(f"CHAPTER {number} COMPLETE: {title.upper()}  +{reward} CR", PALETTE["gold"])
                case story.StoryNotice(text=text):
                    self.sfx("warning", 0.8)
                    self.notify(text, UI["warning"])
        self.transmissions.update(dt)

    def _sidequest_effects(self) -> None:
        from starbound_remastered.sim import sidequests, story

        log = self.world.sidequests
        for event in log.drain():
            match event:
                case story.Transmission(script=script):
                    self.transmissions.push(script)
                case story.CutsceneStarted(cutscene=cutscene, target=target):
                    self.play_cutscene(cutscene, target)
                case story.ObjectiveChanged(text=text):
                    self.sfx("chime", 0.6)
                    self.notify(f"SIDE QUEST: {text.upper()}", PALETTE["teal"])
                case story.StoryNotice(text=text):
                    self.sfx("warning", 0.8)
                    self.notify(text, UI["warning"])
                case sidequests.SideQuestCompleted(title=title, reward=reward):
                    self.sfx("fanfare", 0.8)
                    self.notify(f"SIDE QUEST COMPLETE: {title.upper()}  +{reward} CR", PALETTE["teal"])
                case sidequests.HailIncoming(caller=caller):
                    self.sfx("hail")
                    from starbound_remastered.scenes.station import key_name

                    self.notify(f"INCOMING HAIL: {caller.upper()} - PRESS {key_name(self.app, 'hail', 'H')} TO ANSWER",
                                PALETTE["teal"])
                case sidequests.HailEnded(caller=caller):
                    self.notify(f"{caller.upper()} ENDED THE CALL", UI["text_dim"])

    def answer_hail(self) -> None:
        from starbound_remastered.scenes.hail import HailScene

        self.mouse.close()
        self.app.scenes.push(HailScene(self.app, self))

    def play_cutscene(self, cutscene: str, target=None) -> None:  # type: ignore[no-untyped-def]
        from starbound_remastered.scenes.cutscene import CutsceneScene

        self.mouse.close()
        self.app.scenes.push(CutsceneScene(self.app, self, cutscene, target))

    def cutscene_finished(self, cut) -> None:  # type: ignore[no-untyped-def]
        if cut.finale:
            self.notify("THE MERIDIAN SIGNAL: CAMPAIGN COMPLETE", PALETTE["gold"])
            self.notify("THE GALAXY IS YOURS. FLY ON, PILOT.", UI["text_bright"])
        if not self.world.save_blocker():
            self.autosave(quiet=True)

    def _mission_effects(self) -> None:
        for event in self.world.mission_events:
            match event:
                case MissionCompleted(mission=mission, reward=reward):
                    self.sfx("fanfare")
                    self.notify(f"{mission.title}: COMPLETE +{reward} CR", UI["good"])
                case CrewRescued(mission=mission):
                    self.sfx("chime")
                    self.notify(f"{mission.quantity} CREW ABOARD - TAKE THEM TO {mission.giver_name.upper()}",
                                UI["good"])
                case RescueBlocked():
                    self.sfx("ui_error")
                    self.notify("NO ROOM IN THE HOLD FOR THE CREW - MAKE SPACE", UI["danger"])
                case AmbushSprung():
                    self.sfx("warning")
                    self.notify("IT'S A TRAP - RAIDERS AT THE BEACON!", UI["danger"])
        found = self.world.discovery_events
        if found:
            self.sfx("discovery")
        if len(found) == 1:
            entry = found[0]
            label = {"system": "SYSTEM CHARTED", "world": "WORLD SCANNED", "poi": "DISCOVERED",
                     "structure": "SITE SURVEYED", "civilisation": "PEOPLE MET"}[entry.category]
            self.notify(f"{label}: {entry.name.upper()} (+{entry.value} CR DATA)", UI["accent"])
        elif found:
            names = ", ".join(e.name.upper() for e in found)
            if len(names) > 48:
                names = names[:46] + ".."
            self.notify(f"DISCOVERED {names} (+{sum(e.value for e in found)} CR DATA)", UI["accent"])

    def _survival_effects(self) -> None:
        for event in self.world.survival_events:
            match event:
                case SystemWarning(system=system, level=level):
                    self.sfx("warning")
                    text = SYSTEM_NAMES[system] + {"soon": " RUNNING OUT", "low": " LOW", "critical": " CRITICAL",
                                                   "empty": " EMPTY"}[level]
                    self.notify(f"WARNING: {text}", UI["danger"] if level in ("critical", "empty") else UI["warning"])
                case HullDamaged(amount=amount, absorbed=absorbed, source=source):
                    self.sfx("hull_hit" if amount > 0 else "shield_hit")
                    if absorbed > 0:
                        self.shield_flash = 0.35
                    if amount > 0 and source in ("collision", "weapon"):
                        self.hull_flash = 0.45
                        self.camera.add_shake(min(5.0, amount / 4))
                case ReserveTapped(amount=amount):
                    self.sfx("warning")
                    self.notify(f"MAIN TANK DRY - RESERVE TANK OPENED (+{amount:.0f})", UI["warning"])
                case Refined(item_id=item_id, product=product, amount=amount):
                    self.sfx("refine")
                    self.notify(f"REFINERY: 1 {resource(item_id).name.upper()} -> +{amount:.0f} {product.upper()}",
                                UI["accent"])
                case RepairFinished(amount=amount):
                    self.sfx("repair")
                    self.notify(f"FIELD REPAIR COMPLETE (+{amount:.0f} HULL)", UI["good"])
                case ShipLost(cause=cause):
                    self.sfx("lost")
                    self.open_rescue(cause)

    def _mining_effects(self, dt: float) -> None:
        world = self.world
        ship = world.ship
        for p in self.ore_particles:
            to_ship = ship.pos - p.pos
            d = to_ship.length()
            if d < 6 or p.life <= 0:
                p.life = 0
                continue
            p.vel += to_ship / d * 900 * dt
            p.vel *= math.exp(-3.0 * dt)
            p.vel += ship.vel * (1 - math.exp(-3.0 * dt))
            p.pos += p.vel * dt
            p.life -= dt
        self.ore_particles = [p for p in self.ore_particles if p.life > 0][-160:]
        target = world.mining_target
        if world.laser.firing and target is not None:
            hit = world.beam_end()
            # Cutting debris sprays back off the face towards the ship, in a cone, not all round the rock.
            back = world.ship.pos - hit
            base = math.atan2(back.y, back.x)
            for k in range(2):
                angle = base + math.sin(self.time * 13.0 + k * 2.9) * 0.9
                speed = 30 + 25 * abs(math.sin(self.time * 7.1 + k))
                self.sparks.append(Spark(Vector2(hit), Vector2(math.cos(angle), math.sin(angle)) * speed + target.vel,
                                         0.4, 0.4, None, 0.0, (k - 0.5) * 30))
        for event in world.mining_events:
            match event:
                case OreExtracted(resource=rid, stored=stored, position=pos):
                    self.sfx("ore")
                    color = lerp_color(PALETTE[resource(rid).color], PALETTE["white"], 0.3)
                    angle = self.time * 7.3 + len(self.ore_particles)
                    velocity = Vector2(math.cos(angle), math.sin(angle)) * 40 + ship.vel
                    self.ore_particles.append(OreParticle(Vector2(pos), velocity, color, 2.0 if stored else 0.6))
                    if stored:
                        line = next((f for f in self.feed if f.resource == rid), None)
                        if line is None:
                            self.feed.append(FeedLine(rid, 1, color))
                            self.feed = self.feed[-FEED_LINES:]
                        else:
                            line.count += 1
                            line.time_left = 2.5
                case CargoFull():
                    self.sfx("ui_error")
                    self.notify("CARGO HOLD FULL - ORE LOST", UI["danger"])
                case LaserOverheated():
                    self.sfx("warning")
                    self.notify("MINING LASER OVERHEATED", UI["warning"])
                case AsteroidDepleted(position=pos, radius=radius, fragments=pieces):
                    self.sfx("crumble", self._distance_volume(pos), pos)
                    self.camera.add_shake(min(4.0, radius / 5))
                    self._burst(pos, int(12 + radius * 2), 50, 1.0, (PALETTE["silver"], PALETTE["slate"], None))
                    self.notify("ASTEROID BROKE APART" if pieces else "ASTEROID DEPLETED", UI["accent"])
        for line in self.feed:
            line.time_left -= dt
        self.feed = [f for f in self.feed if f.time_left > 0]

    def _weapon_effects(self) -> None:
        for event in self.world.weapon_events:
            match event:
                case WeaponFired(pos=pos):
                    self.sfx("shoot")
                    self.sparks.append(Spark(Vector2(pos), Vector2(self.world.ship.vel), 0.12, 0.12,
                                             PALETTE["orchid"]))
                case BoltHit(pos=pos):
                    self.sfx("bolt_hit", self._distance_volume(pos), pos)
                    self._burst(pos, 8, 55, 0.35, (PALETTE["nebula_pink"], None))
                case RockShattered(pos=pos, radius=radius, pieces=pieces):
                    self.sfx("shatter", self._distance_volume(pos), pos)
                    self.camera.add_shake(min(5.0, radius / 4))
                    self._burst(pos, int(14 + radius * 2), 60, 0.9, (PALETTE["silver"], None))
                    self.notify("ROCK SHATTERED" if pieces else "ROCK DESTROYED", UI["accent"])

    # Drawing ---------------------------------------------------------------------------------------------------
    def render(self, frame, alpha: float) -> None:  # type: ignore[no-untyped-def]
        from starbound_remastered.gfx.space import SpaceView
        from starbound_remastered.ui.hud import FlightHud

        frame.window.letterbox = bool(getattr(self.app.config.display, "letterbox", False))
        self.camera.set_viewport(frame.size)
        self.camera.fov_degrees = self.app.config.display.fov + 22.0 * self.warp_level
        self.camera.shake_enabled = self.app.config.display.camera_shake
        view = self.camera.frame(alpha, frame.size)
        if self.photo is not None:
            view = self.photo.view(view, alpha)
        self.view = view
        if frame.r is not None:
            frame.r.ship_paint = self.world.milestones.paint
            if self._space_view is None:
                self._space_view = SpaceView()
            self._space_view.draw(frame.r, self, view, alpha)
        if self.photo is not None:
            return
        if self._hud is None:
            self._hud = FlightHud(self)
        top = self.app.scenes.top is self
        self._hud.draw(frame.ui, view, alpha, top=top)
        if top:
            self.transmissions.draw(frame.ui)
        if self.mouse_mode and top and not self.world.systems.lost:
            self.mouse.draw(frame.ui, view, alpha)
        net = self.app.net
        if net is not None and self.multiplayer:
            from starbound_remastered.gfx import pilots

            pilots.labels(frame.ui, self, view, net)
            if self.chat is not None and (top or self.chat.open):
                self.chat.draw(frame.ui, net.clock(), self.time)
        if self.jump_flash > 0:
            t = self.jump_flash / JUMP_FLASH
            frame.window.flash = (3.0 * t * t, 3.2 * t * t, 3.6 * t * t)
        if self.hull_flash > 0:
            frame.window.flash = tuple(max(a, b) for a, b in zip(frame.window.flash, (0.25 * self.hull_flash, 0.0, 0.0)))

    def diagnostics(self) -> list[str]:
        ship = self.world.ship
        return [f"pos {ship.pos.x:.0f},{ship.pos.y:.0f}  speed {ship.speed:.1f}  heading {ship.heading_degrees:.0f}",
                f"sparks {len(self.sparks)}  zoom {self.camera.zoom:.2f}"]
