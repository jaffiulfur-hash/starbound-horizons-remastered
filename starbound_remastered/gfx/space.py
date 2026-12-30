"""Drawing open space in 3D: stars, worlds, stations, asteroids, points of interest, ships, effects.

Reads the original rules' world (``SpaceWorld``) and the flight scene's presentation state (sparks,
flashes, bank); never changes either. Everything is placed on the game plane (y = 0) except effects
and space dust, which use height for depth.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from pygame.math import Vector2

from starbound_remastered.core.config import detail
from starbound_remastered.content.asteroids import ASTEROID_CLASSES
from starbound_remastered.core.rng import rng_for, unit_float
from starbound_remastered.gfx import mathx, meshes, pilots, warpfx
from starbound_remastered.gfx.camera import FrameView
from starbound_remastered.sim import stellar, traffic
from starbound_remastered.sim.sky import ADAPT_MAX
from starbound_remastered.gfx.renderer import Renderer
from starbound_remastered.sim.mining import composition_for
from starbound_remastered.sim.missions import RESCUE_SECONDS
from starbound_remastered.sim.universe.planets import equilibrium_temperature, rogue_planet_profile
from starbound_remastered.sim.universe.starsystem import Station, rotation_angle
from starbound_remastered.ui.theme import PALETTE, lerp_color, linear

DUST_CELL = 260.0
DUST_PER_CELL = 10
DUST_DIM_FROM = 400.0  # m/s relative to the local frame: the dust starts dimming
DUST_DIM_TO = 3000.0  # ... down to DUST_DIM_FLOOR by this speed, and stays there
DUST_DIM_FLOOR = 0.4
DUST_TAIL_MAX = 25.0  # metres: the longest a mote's speed tail gets below about 1.5 km/s
DUST_FRAME = 1 / 60  # s: above that, a tail is one frame's travel (the streaks join up from frame to frame)
DUST_TAIL_FAST_MAX = 160.0  # metres: the longest tail at all (about 9.6 km/s)


def dust_look(speed: float) -> tuple[float, float]:
    """(brightness, tail seconds) of the space dust at ``speed`` m/s relative to the local frame.

    The dust is the one thing near the ship that shows it moving. In 1.5.1 it faded out by 1.5 km/s: past
    that, nothing on screen moved but the HUD speed, and the ship seemed frozen. It now stays at every speed.
    Its tails are 0.05 s of travel, at most 25 m. Faster, they are one frame's travel, so each mote's streak
    meets the next frame's instead of strobing; they dim with speed instead of covering the screen."""
    dim = min(1.0, max(0.0, (speed - DUST_DIM_FROM) / (DUST_DIM_TO - DUST_DIM_FROM)))
    brightness = 1.0 - (1.0 - DUST_DIM_FLOOR) * dim
    if speed <= 0.0:
        return brightness, 0.05
    tail = max(min(0.05, DUST_TAIL_MAX / speed), DUST_FRAME)
    return brightness, min(tail, DUST_TAIL_FAST_MAX / speed)
DEAD_ZONE_WRECKS = 7  # silenced ships around each of the dead zone's places (chapters 26-39)
LIGHT_HEIGHT = 0.45  # stars light objects a little from above, so their tops read


def star_light(system: Any) -> tuple[float, float, float]:
    col = PALETTE[system.star.info.color]
    return linear(lerp_color(col, PALETTE["white"], 0.6), 3.2)


def rock_tint(seed: int, radius: float, temperature: float | None) -> tuple[float, float, float]:
    comp = composition_for(seed, radius, temperature)
    tint = PALETTE[ASTEROID_CLASSES[comp.asteroid_class].tint]
    base = (118, 110, 104)
    shade = 0.75 + 0.5 * unit_float(seed, 0x5A)
    mixed = lerp_color(base, tint, 0.38)
    return linear(tuple(min(255, int(c * shade)) for c in mixed))  # type: ignore[arg-type]


#: The backdrop's nebula colours, by the world's seed (``Renderer.sky``).
NEBULAE = (("violet", "teal"), ("indigo", "nebula_pink"), ("teal_dark", "violet"), ("maroon", "indigo"))


class SpaceView:
    def __init__(self) -> None:
        self._bastion = self._silent_wreck = ""
        self._silent: set = set()
        self._zone: list = []
        self._rogue_profiles: dict[int, Any] = {}
        self._dust: dict[tuple[int, int], np.ndarray] = {}  # per cell: (x, y, height, size) rows
        # The dust drifts with the local frame (the station, planet or star the ship moves with), so it shows
        # speed relative to that, not the tens of km/s everything near it orbits at. ``_drift`` is where the
        # dust's own grid sits in local coordinates, advanced each simulation step.
        self._drift = Vector2()
        self._drift_time: float | None = None
        self._rock_tints: dict[tuple[int, int], tuple[float, float, float]] = {}
        # Mining-beam presentation state: charge at the lens, fade-out after firing stops.
        self._beam_time = 0.0
        self._beam_charge = 0.0
        self._beam_power = 0.0
        self._beam_length = 0.0
        self._beam_hit = False
        # The astronomical style's sky, rebuilt off the frame as the ship travels (``gfx.astrosky``).
        self._sky_builder: Any = None

    def galaxy_sky(self, world: Any, quality: str, nearby: list, exclude_ids: set | None = None) -> Any:
        """The sky spec for where the ship is (``None`` if none could be built: the caller falls back)."""
        from starbound_remastered.gfx.astrosky import SkyBuilder
        from starbound_remastered.sim import sky

        if self._sky_builder is None:
            self._sky_builder = SkyBuilder()
        g = world.galactic(world.ship.pos)
        xy = (g.x, g.y)
        galaxy = world.galaxy
        exclude = {s.id for s in nearby} if exclude_ids is None else set(exclude_ids)  # drawn by the 3D scene
        return self._sky_builder.want(sky.galaxy_sky_key(galaxy, xy, quality),
                                      lambda: sky.galaxy_sky(galaxy, xy, quality, exclude=exclude))

    # Lights -----------------------------------------------------------------------------------------------
    def _lights(self, world: Any, systems: list) -> list[tuple[float, float, float, tuple]]:
        return [(s.pos.x, s.pos.y, world.system_contents(s).extent * 1.5, star_light(s)) for s in systems]

    @staticmethod
    def _light_at(lights: list, x: float, y: float) -> tuple[tuple, tuple]:
        best = None
        for sx, sy, reach, color in lights:
            d2 = (sx - x) ** 2 + (sy - y) ** 2
            if d2 < reach * reach and (best is None or d2 < best[0]):
                best = (d2, sx, sy, reach, color)
        if best is None:
            return mathx.normalize((-0.35, 0.8, -0.45)), (1.3, 1.4, 1.7)
        d2, sx, sy, reach, color = best  # its own reach: another star's can be 0 (one with no planets)
        d = math.sqrt(d2) or 1.0
        fade = max(0.35, min(1.0, 1.6 - 1.6 * d / reach))  # full inside the system, dimming past its edge
        return (mathx.normalize(((sx - x) / d, LIGHT_HEIGHT, (sy - y) / d)),
                (color[0] * fade, color[1] * fade, color[2] * fade))

    def shift(self, dx: float, dy: float) -> None:
        """The world's floating origin moved: keep the dust where it was."""
        self._drift -= Vector2(dx, dy)

    # Frame --------------------------------------------------------------------------------------------------
    def update_beam(self, time: float, firing: bool, length: float, hit: bool) -> None:
        """Advance the mining beam's presentation: a short charge at the lens, then the beam fades in;
        after firing stops the beam fades out over about a fifth of a second."""
        dt = max(0.0, min(0.1, time - self._beam_time))
        self._beam_time = time
        if firing:
            self._beam_charge = min(1.0, self._beam_charge + dt / 0.18)
            if self._beam_charge >= 1.0:
                self._beam_power = min(1.0, self._beam_power + dt / 0.08)
            self._beam_length, self._beam_hit = length, hit
        else:
            self._beam_charge = max(0.0, self._beam_charge - dt / 0.12)
            self._beam_power = max(0.0, self._beam_power - dt / 0.22)

    def draw(self, r: Renderer, scene: Any, view: FrameView, alpha: float) -> None:
        world = scene.world
        cfg = scene.app.config.display
        quality = detail(cfg, "effects")
        sectors = world.nearby_sectors()
        systems = [s for sec in sectors for s in sec.systems]
        pois = [p for s in sectors for p in s.pois]
        lights = self._lights(world, systems)
        ship = world.ship
        sp, _ = ship.interpolated(alpha)
        light, lcol = self._light_at(lights, sp.x, sp.y)
        r.begin(view, scene.time, (light, lcol))
        nebula = NEBULAE
        drive = world.cruise
        heading = ship.heading
        beta = drive.beta if drive.folded else 0.0
        vdir = (heading.x, 0.0, heading.y)
        if not drive.folded and (warped := warpfx.sky_beta(scene.warp_level)) > 1e-3:
            beta = warped
        spec = self.galaxy_sky(world, detail(cfg, "star_density"), systems) if r.astronomical else None
        if spec is not None:
            r.astro_sky(view, spec, beta, vdir)
            window = getattr(getattr(scene, "app", None), "window", None)
            if window is not None:
                window.adapt_range = warpfx.adaptation(scene.warp_level, ADAPT_MAX)  # the eye opens to the dark between the stars
        else:
            r.sky(view, world.seed, nebula[world.seed % len(nebula)], 1.0, beta=beta, vdir=vdir)
        rel = view.rel
        visible = view.in_view
        sim_t = world.render_time(alpha)
        time = scene.time
        self._story_places(world)

        # Stars (emissive) and their systems: the Sun's detail by class, their flares, and the particles they
        # send out (faint; every kind on the particle scanner).
        scanner = bool(getattr(scene, "scanner", False))
        for system in systems:
            star = system.star
            p, radius = view.place(rel(system.pos.x, system.pos.y), star.radius)
            flare, flare_light = stellar.brightest_flare(star, system.seed, sim_t)
            if visible(p, radius * 4.5):
                r.star(p, radius, star.info.color, star.info.glow, system.seed, star_class=star.star_class,
                       temperature=star.temperature, sim_time=sim_t, flare=(flare, flare_light))
            scale = radius / star.radius
            if visible(p, radius + stellar.HELIO_REACH_M * scale):
                latest = stellar.latest_flare(star, system.seed, sim_t)
                root = stellar.flare_longitude(star, latest, latest.start) if latest is not None else 0.0
                r.heliosphere(p, radius, star.star_class, sim_t, scanner=scanner, flare=latest,
                              flare_root=root, light_color=stellar.blackbody_rgb(star.temperature), scale=scale)

        destroyed = world.mining.destroyed
        rigged = {rig.rock_id for rig in world.rigs.rigs if rig.place == "galaxy"}
        for system in systems:
            contents = world.system_contents(system)
            centre = rel(system.pos.x, system.pos.y)
            if not visible(centre, contents.extent + 200):
                continue
            star_pos = system.pos
            for belt in contents.belts:
                temp = equilibrium_temperature(system.star.star_class, belt.inner)
                for rock in belt.rocks:
                    if rock.id in destroyed:
                        continue
                    pos = rock.position(star_pos, sim_t)
                    p = rel(pos.x, pos.y)
                    if not visible(p, rock.radius * 1.5):
                        continue
                    self._rock(r, p, rock.radius, rock.seed, rock.rotation_at(sim_t), temp)
                    if rock.id in rigged:
                        r.set_light(*self._light_at(lights, pos.x, pos.y))
                        self._rig(r, p, rock.radius, rock.seed, time)
            settled = contents.outpost_worlds()
            for body in contents.solid_bodies():
                pos = body.position(star_pos, sim_t)
                p = rel(pos.x, pos.y)
                if isinstance(body, Station):
                    if not visible(p, body.radius * 1.3):
                        continue
                    r.set_light(*self._light_at(lights, pos.x, pos.y))
                    self._station(r, body, p, time)
                    continue
                p, radius = view.place(p, body.radius)
                reach = radius * (2.4 if getattr(getattr(body, "profile", None), "has_rings", False) else 1.3)
                if not visible(p, reach):
                    continue
                r.set_light(*self._light_at(lights, pos.x, pos.y))
                profile = getattr(body, "profile", None)
                if profile is not None:
                    # A real day: hours for planets, a month for tidally locked moons (sim time, so it pauses).
                    r.planet(profile, body.seed, radius, p, rotation_angle(body, sim_t), 0.25 + (body.seed % 5) * 0.06,
                             lights=body.id in settled)
            # (The old map drew faint orbit lines near the ship. At real scale an orbit is hundreds of millions
            # of kilometres round and passes the ship as a straight line no wider than a float's error out
            # there, so orbits are shown on the system map instead.)
        r.set_light(light, lcol)

        # Free asteroids and fragments.
        for sector in sectors:
            for rock in sector.asteroids:
                if rock.id in destroyed:
                    continue
                p = rel(rock.pos.x, rock.pos.y)
                if visible(p, rock.radius * 1.5):
                    self._rock(r, p, rock.radius, rock.seed, rock.rotation_at(world.elapsed), None)
        dt = world.step_dt
        for f in world.mining.fragments:
            pos = f.pos - f.vel * dt * (1 - alpha)
            p = rel(pos.x, pos.y)
            if visible(p, f.radius * 1.5):
                self._rock(r, p, f.radius, f.seed, f.rotation_at(world.elapsed), None)

        # Points of interest.
        for poi in pois:
            p = rel(poi.pos.x, poi.pos.y)
            if poi.kind == "rogue_planet":  # a world: scaled space past the far plane, like the planets
                p, radius = view.place(p, poi.radius)
                if visible(p, radius * 1.3):
                    r.set_light(*self._light_at(lights, poi.pos.x, poi.pos.y))
                    self._poi(r, poi, p, time, light, radius)
                continue
            reach = poi.radius * (10 if poi.kind == "comet" else 2) + 40
            if not visible(p, reach):
                continue
            l, lc = self._light_at(lights, poi.pos.x, poi.pos.y)
            r.set_light(l, lc)
            self._poi(r, poi, p, time, l)
        r.set_light(light, lcol)
        self._dead_zone(r, world, rel, visible, time)

        # Rescue wrecks.
        for mission in world.missions.active:
            if mission.kind != "rescue" or mission.target_pos is None or mission.progress >= RESCUE_SECONDS:
                continue
            here = world.local(Vector2(mission.target_pos))  # galactic
            p = rel(here.x, here.y)
            if not visible(p, 30):
                continue
            seed = sum(map(ord, mission.id)) & 0xFFFF
            mesh = r.model_mesh(("derelict", seed), lambda s=seed: meshes.derelict(s), dynamic=True)
            r.model(mesh, mathx.model(*p, yaw=seed * 0.01 + time * 0.03, roll=-0.3 + 0.1 * math.sin(time * 0.3)),
                    wear=0.8)
            if int(time * 2) % 2 == 0:
                r.glow((p[0], p[1] + 9, p[2]), 6.0, linear("red"), 3.0)

        # Combat.
        combat = world.combat
        pod_mesh = r.model_mesh("pod", meshes.cargo_pod)
        for pod in combat.loot:
            p = rel(pod.pos.x, pod.pos.y, 1.0 + math.sin(time * 2 + pod.pos.x) * 0.6)
            if not visible(p, 6):
                continue
            r.model(pod_mesh, mathx.model(*p, yaw=time * 1.5, roll=0.5, size=1.2), wear=0.1)
            r.glow(p, 6.0, linear("gold"), 0.8 + 0.6 * math.sin(time * 5))
        for enemy in combat.enemies:
            pos = enemy.prev_pos.lerp(enemy.pos, alpha)
            p = rel(pos.x, pos.y)
            if not visible(p, 30):
                continue
            angle = enemy.prev_angle + ((enemy.angle - enemy.prev_angle + math.pi) % (2 * math.pi) - math.pi) * alpha
            mesh = r.model_mesh(("hostile", enemy.cls.id, enemy.color),
                                lambda e=enemy: meshes.hostile_ship(e.cls.id, PALETTE.get(e.color)))
            # Plating: the silent fleet the Quiet has taken, an alien civilisation's patrol, or the usual.
            panels = (meshes.PANELS["quiet"] if enemy.id in self._silent else
                      meshes.PANELS["alien"] if getattr(enemy, "civ_id", "") else None)
            scale = enemy.cls.radius / 6.0
            model = mathx.model(*p, yaw=mathx.heading_to_yaw(angle), size=scale)
            hit = 1.0 if enemy.since_hit < 0.12 else 0.0
            glow_c = linear((255, 110, 60)) if enemy.hostile else linear((120, 200, 255))
            silent = enemy.id in self._silent  # drained of colour; engines barely lit
            r.model(mesh, model, tint=(0.5, 0.55, 0.64) if silent else (1.0, 1.0, 1.0), emissive=glow_c,
                    emissive_gain=(0.6 if silent else 1.0) * (3.0 if enemy.thrusting else 1.2), wear=0.35,
                    flash=hit * 0.6, flash_color=linear("sky") if enemy.shield > 0 else linear("orange"),
                    panels=panels)
            if enemy.thrusting:
                hx, hz = math.cos(angle), math.sin(angle)
                for i in range(4):
                    d = (7.0 + i * 2.6) * scale
                    r.glow((p[0] - hx * d, p[1], p[2] - hz * d), (3.0 - i * 0.5) * scale, glow_c, 2.4 - i * 0.5)
            if enemy.since_hit < 0.2 and enemy.shield > 0:
                r.shockwave(p, enemy.cls.radius + 5, linear("sky"), 2.0 * (1 - enemy.since_hit / 0.2))
        # The traffic at stations (``sim.traffic``).
        for craft in world.traffic.ships:
            pos = craft.prev_pos.lerp(craft.pos, alpha)
            p = rel(pos.x, pos.y)
            cls = craft.call.cls
            scale = cls.radius / 6.0
            if craft.flash > 0:  # dropping out of cruise, or engaging it
                r.glow(p, cls.radius * (2.0 + 4.0 * craft.flash), linear("sky"), 5.0 * craft.flash)
            if not visible(p, cls.radius * 2.0):
                continue
            angle = craft.prev_angle + ((craft.angle - craft.prev_angle + math.pi) % (2 * math.pi) - math.pi) * alpha
            paint = traffic.livery(craft.call)
            mesh = r.model_mesh(("traffic", cls.id, paint % len(meshes.TRAFFIC_LIVERIES)),
                                lambda k=cls.id, n=paint: meshes.traffic_ship(k, n))
            r.set_light(*self._light_at(lights, pos.x, pos.y))
            hit = 1.0 if craft.since_hit < 0.12 else 0.0
            glow_c = linear((255, 190, 120))
            r.model(mesh, mathx.model(*p, yaw=mathx.heading_to_yaw(angle), size=scale), emissive=glow_c,
                    emissive_gain=3.0 if craft.thrusting else 0.25, wear=0.4, flash=hit * 0.6,
                    flash_color=linear("sky"))
            if craft.thrusting:
                hx, hz = math.cos(angle), math.sin(angle)
                for i in range(3):
                    d = (9.5 + i * 2.6) * scale
                    r.glow((p[0] - hx * d, p[1], p[2] - hz * d), (2.6 - i * 0.6) * scale, glow_c, 2.0 - i * 0.5)
            if craft.since_hit < 0.25:
                r.shockwave(p, cls.radius + 5, linear("sky"), 2.0 * (1 - craft.since_hit / 0.25))
        for bolt in combat.bolts:
            pos = bolt.pos - bolt.vel * dt * (1 - alpha)
            tail = pos - bolt.vel * 0.03
            a, b = rel(tail.x, tail.y, 0.4), rel(pos.x, pos.y, 0.4)
            r.beam(a, b, 2.6, linear("red"), 3.0)
            r.beam(a, b, 0.9, linear("pale_yellow"), 4.0)
        for bolt in world.bolts:
            pos = bolt.pos - bolt.vel * dt * (1 - alpha)
            tail = pos - bolt.vel * 0.03
            a, b = rel(tail.x, tail.y, 0.4), rel(pos.x, pos.y, 0.4)
            r.beam(a, b, 2.6, linear("orchid"), 3.0)
            r.beam(a, b, 0.9, linear("white"), 4.0)

        self._player(r, scene, view, alpha, light)
        warpfx.draw(r, scene, view, alpha, quality)
        pilots.draw(r, scene, view, alpha)  # other players (multiplayer)
        self._effects(r, scene, view, alpha)
        if quality != "low":
            self._space_dust(r, view, scene, quality, alpha)
        r.finish()

    # Story places ------------------------------------------------------------------------------------------
    def _story_places(self, world: Any) -> None:
        """Which bodies and ships the story has made special this frame: the Ninefold Bastion (patchwork
        plating), the silent wreck Sable finds (Quiet-touched), and the silent fleet's ships."""
        st = world.story
        targets = st.targets if st.chapter >= 10 else {}
        self._bastion = targets.get("bastion", {}).get("id", "")
        self._silent_wreck = targets.get("drift", {}).get("id", "")
        step = st.current_step if st.started else None
        # (st.chapter counts finished chapters: 14 is chapter 15, where Sable finds the silent wreck.)
        quiet = step is not None and step.target in ("drift", "hollow", "heart") and st.chapter >= 14
        self._silent = set(st.wave_ids) if quiet else set()
        # The dead zone: from the chapter the Quiet retreats into it (27, index 26) through the finale.
        self._zone = [targets[role] for role in ("hollow", "heart")
                      if role in targets and 26 <= st.chapter < 40]

    def _dead_zone(self, r: Renderer, world: Any, rel: Any, visible: Any, time: float) -> None:
        """Ships the Quiet has silenced, drifting dark around the dead zone and its heart."""
        for place in self._zone:
            seed = sum(map(ord, place["id"])) & 0xFFFF
            rng = rng_for(seed, 0x51E7)
            for i in range(DEAD_ZONE_WRECKS):
                a = rng.uniform(0, 2 * math.pi)
                d = rng.uniform(120, 260) if i == 0 else rng.uniform(220, 1500)  # one near the middle
                here = world.local(Vector2(place["x"], place["y"]))  # story places are galactic
                x, y = here.x + math.cos(a) * d, here.y + math.sin(a) * d
                p = rel(x, y, rng.uniform(-30, 30))
                size = rng.uniform(1.4, 3.2)
                if not visible(p, 14 * size):
                    continue
                wseed = (seed * 31 + i) & 0xFFFF
                mesh = r.model_mesh(("derelict", wseed), lambda s=wseed: meshes.derelict(s), dynamic=True)
                spin = rng.uniform(-0.03, 0.03)
                r.model(mesh, mathx.model(*p, yaw=rng.uniform(0, 6.3) + time * spin, roll=rng.uniform(-0.8, 0.8),
                                          size=size), tint=(0.62, 0.66, 0.74), wear=0.6,
                        panels=meshes.PANELS["quiet"])

    # Pieces -------------------------------------------------------------------------------------------------
    def _rock(self, r: Renderer, p: tuple, radius: float, seed: int, rotation: float, temperature: float | None) -> None:
        key = (seed, int(temperature or -1))
        tint = self._rock_tints.get(key)
        if tint is None:
            tint = rock_tint(seed, radius, temperature)
            if len(self._rock_tints) > 8192:
                self._rock_tints.clear()
            self._rock_tints[key] = tint
        r.rock(p, radius, -rotation, (seed >> 5) % 628 / 100.0, seed, tint)

    def _rig(self, r: Renderer, p: tuple, radius: float, seed: int, time: float) -> None:
        """A player's mining rig standing on top of its rock, its beacon blinking."""
        mesh = r.model_mesh("mining_rig", meshes.mining_rig)
        size = max(3.0, radius * 0.9)
        top = (p[0], p[1] + radius * 0.82, p[2])
        amber = linear(meshes.STATION_TRIMS["mining_depot"])
        r.model(mesh, mathx.model(*top, yaw=(seed % 628) / 100.0, size=size), emissive=amber, emissive_gain=2.0,
                wear=0.3)
        if int(time * 1.5 + seed % 7) % 2 == 0:
            r.glow((top[0], top[1] + size * 0.66, top[2]), size * 0.12, amber, 3.0)

    def _station(self, r: Renderer, body: Any, p: tuple, time: float) -> None:
        mesh = r.model_mesh(("station", body.kind), lambda k=body.kind: meshes.station(k))
        depot = body.kind == "mining_depot"
        yaw = time * (0.02 if depot else 0.12) + (body.seed % 100) * 0.06
        size = body.radius * 1.15
        trim = linear(meshes.STATION_TRIMS.get(body.kind, (120, 200, 220)))
        bastion = body.id == self._bastion  # pieced together from nine colony ships
        r.model(mesh, mathx.model(*p, yaw=yaw, size=size), emissive=trim, emissive_gain=2.5,
                wear=0.45 if bastion else 0.2, panels=meshes.PANELS["bastion"] if bastion else None)
        for i in range(2):
            if (int(time * 1.2) + i) % 2 == 0:
                a = yaw + i * math.pi
                q = (p[0] + math.cos(a) * size * 0.9, p[1] + size * 0.1, p[2] - math.sin(a) * size * 0.9)
                r.glow(q, size * 0.08, linear("white"), 3.0)
        r.glow((p[0], p[1] + size * 0.42, p[2]), size * 0.06, trim, 2.0 + math.sin(time * 4))

    def _poi(self, r: Renderer, poi: Any, p: tuple, time: float, light_dir: tuple,
             radius: float | None = None) -> None:
        kind = poi.kind
        if kind == "rogue_planet":
            profile = self._rogue_profiles.get(poi.seed)
            if profile is None:
                profile = rogue_planet_profile(poi.seed, poi.radius)
                self._rogue_profiles[poi.seed] = profile
            r.planet(profile, poi.seed, poi.radius if radius is None else radius, p, time * 0.02)
        elif kind == "derelict":
            mesh = r.model_mesh(("derelict", poi.seed), lambda s=poi.seed: meshes.derelict(s), dynamic=True)
            size = poi.radius / 10.0
            silent = poi.id == self._silent_wreck  # the wreck the Quiet silenced (chapter 15)
            r.model(mesh, mathx.model(*p, yaw=(poi.seed % 360) * 0.0174 + time * 0.04, roll=0.3, size=size),
                    wear=0.9, tint=(0.62, 0.66, 0.74) if silent else (1.0, 1.0, 1.0),
                    panels=meshes.PANELS["quiet"] if silent else None)
            if int(time * 0.7 + poi.seed) % 3 == 0:
                q = (p[0] + math.sin(poi.seed) * poi.radius * 0.5, p[1] + 2, p[2])
                r.glow(q, 2.5, linear("orange"), 3.0 * unit_float(int(time * 20), poi.seed))
        elif kind == "signal":
            mesh = r.model_mesh("beacon", meshes.beacon)
            r.model(mesh, mathx.model(*p, yaw=time * 0.6, size=1.4), emissive=linear("lime"),
                    emissive_gain=3.0 if int(time * 2) % 2 == 0 else 0.6)
            phase = (time * 0.8) % 1.0
            r.shockwave((p[0], p[1] + 4.5, p[2]), 4 + phase * 40, linear("lime"), 1.2 * (1 - phase))
        elif kind == "comet":
            rng = rng_for(poi.seed, 0xC0E7)
            a = rng.uniform(0, 2 * math.pi)
            dx, dz = math.cos(a), math.sin(a)
            mesh = r.model_mesh(("comet", poi.seed % 4), lambda s=poi.seed: meshes.asteroid(s, 2))
            r.model(mesh, mathx.model(*p, yaw=time * 0.2, size=poi.radius), tint=(0.9, 1.0, 1.1),
                    emissive=linear("ice"), emissive_gain=0.0, wear=0.1)
            r.glow(p, poi.radius * 2.5, linear("ice"), 1.6)
            tail = poi.radius * 10
            steps = 18
            for i in range(1, steps):
                t = i / steps
                q = (p[0] + dx * tail * t, p[1] + math.sin(t * 3 + time) * 2, p[2] + dz * tail * t)
                r.glow(q, poi.radius * (1.2 + t * 2.5), linear(lerp_color(PALETTE["ice"], PALETTE["teal"], t)),
                       1.2 * (1 - t))
        elif kind == "anomaly":
            for i in range(3):
                phase = (time * 0.5 + i / 3 + (poi.seed % 100) / 100) % 1.0
                r.shockwave(p, poi.radius * (0.3 + phase), linear("orchid"), 2.0 * (1 - phase))
            r.glow(p, poi.radius * 0.6, linear("nebula_pink"), 3.0)
            r.glow(p, poi.radius * 1.8, linear("violet"), 0.8 + 0.3 * math.sin(time * 2))
            for i in range(10):
                a = time * (0.8 + i * 0.07) + i * 0.63
                rr = poi.radius * (0.4 + 0.5 * unit_float(i, poi.seed))
                r.glow((p[0] + math.cos(a) * rr, p[1] + math.sin(a * 1.3) * rr * 0.3, p[2] + math.sin(a) * rr), 1.6,
                       linear("ice"), 2.0)
        elif kind == "nebula_pocket":
            rng = rng_for(poi.seed, 0x6A5)
            pair = rng.choice((("teal", "violet"), ("amber", "crimson"), ("lime", "teal"), ("orchid", "indigo")))
            r.gas_cloud(p, poi.radius * 1.4, linear(pair[0], 0.5), linear(pair[1], 0.5), poi.seed, 1.0)
        # asteroid_field: its rocks are drawn with the sector's asteroids.

    def _player(self, r: Renderer, scene: Any, view: FrameView, alpha: float, light: tuple) -> None:
        world = scene.world
        ship = world.ship
        if world.systems.lost:
            return
        pos, angle = ship.interpolated(alpha)
        p = view.rel(pos.x, pos.y)
        bank = scene.interpolated_bank(alpha)
        model = mathx.model(*p, yaw=mathx.heading_to_yaw(angle), roll=bank)
        thrust = scene.thrust_level
        flash = 0.0
        if scene.hull_flash > 0:
            flash = scene.hull_flash * 1.5
        r.model(r.player_ship(), model, emissive=linear((110, 210, 255)),
                emissive_gain=0.35 + thrust * 2.2, wear=0.12, flash=flash, flash_color=linear("red"))
        # Engine plumes from the nozzle bells, in model space -> world (they follow the bank).
        hx, hz = math.cos(angle), math.sin(angle)
        flick = 0.85 + 0.15 * math.sin(scene.time * 53.0)
        core, outer = linear((170, 230, 255)), linear((70, 120, 255))
        nozzles = [(n, 1.0) for n in meshes.NOZZLES] + [(meshes.CORE_NOZZLE, 0.7)]
        for (nx, ny, nz), size in nozzles:
            base = mathx.transform(model, (nx, ny, nz))[:3]
            r.glow(base, 1.6 * size, core, 0.5 + 2.0 * thrust)  # idle glow in the bell
        if ship.thrusting or thrust > 0.05:
            length = (6.0 + 11.0 * thrust) * flick
            for (nx, ny, nz), size in nozzles:
                base = mathx.transform(model, (nx, ny, nz))[:3]
                tip = mathx.transform(model, (nx - length * size, ny, nz))[:3]
                mid = mathx.transform(model, (nx - length * size * 0.45, ny, nz))[:3]
                r.beam(base, tip, 2.8 * size, outer, 1.2 * thrust, taper=True)
                r.beam(base, mid, 1.4 * size, core, 3.0 * thrust, taper=True)
                r.glow(base, 2.4 * size * flick, core, 2.2 * thrust)
                # Shock diamonds along the core at full burn.
                if thrust > 0.6:
                    for k in (0.22, 0.4, 0.58):
                        d = mathx.transform(model, (nx - length * size * k, ny, nz))[:3]
                        r.glow(d, 0.9 * size, core, (thrust - 0.6) * 4.0 * (1.0 - k))
        # Reaction control: short puffs from the nose and tail ports while turning.
        bank = scene.interpolated_bank(alpha)
        rcs = max(0.0, min(1.0, (abs(bank) - 0.12) / 0.35))
        if rcs > 0:
            ports = (1, 2) if bank > 0 else (0, 3)
            for i in ports:
                (px, py, pz), (dx, dy, dz) = meshes.RCS_PORTS[i]
                puff = 0.7 + 0.3 * math.sin(scene.time * 71.0 + i * 1.7)
                a0 = mathx.transform(model, (px, py, pz))[:3]
                a1 = mathx.transform(model, (px + dx * 2.2 * puff, py + dy * 2.2 * puff, pz + dz * 2.2 * puff))[:3]
                r.beam(a0, a1, 0.9, linear("ice", 0.8), 1.4 * rcs * puff, taper=True)
                r.glow(a0, 0.6, linear("white"), 1.5 * rcs)
        # Navigation lights: steady-blinking port and starboard lamps, double-flash fin strobes.
        blink = (scene.time % 1.2) < 0.85
        strobe_t = scene.time % 1.6
        strobe = strobe_t < 0.06 or 0.18 < strobe_t < 0.24
        for name, (q, colour) in meshes.NAV_LIGHTS.items():
            on = strobe if name.startswith("fin") else blink
            if on:
                w = mathx.transform(model, q)[:3]
                r.glow(w, 1.1 if name.startswith("fin") else 0.9, linear(colour), 4.0 if name.startswith("fin") else 3.0)
        if ship.reversing:
            for z in (2.5, -2.5):
                q = mathx.transform(model, (8.5, 0.2, z))[:3]
                r.glow(q, 1.6 * flick, linear("pale_yellow"), 2.0)
        if ship.braking:
            for z in (5.0, -5.0):
                q = mathx.transform(model, (0.0, 0.5, z))[:3]
                r.glow(q, 1.4 * flick, linear("cyan"), 1.8)
        if scene.shield_flash > 0:
            r.shockwave(p, 14.0, linear("sky"), 3.0 * scene.shield_flash / 0.35)
            r.glow(p, 15.0, linear("ice"), 0.4 * scene.shield_flash / 0.35)
        # Mining laser: from the chin turret's lens to where the rules' beam ends (it starts at the hull's edge).
        # The rules only say whether it fires; the charge-up and the fade after it stops are presentation.
        target = world.mining_target
        firing = world.laser.firing
        length = ship.spec.radius + (target.distance if target is not None else world.laser.range)
        self.update_beam(scene.time, firing, length, target is not None)
        if self._beam_power > 0.0 or self._beam_charge > 0.0:
            start = mathx.transform(model, meshes.MINING_EMITTER)[:3]
            # While fading, the far end also pulls back towards the lens instead of the whole beam just dimming.
            length = self._beam_length * (1.0 if firing else 0.35 + 0.65 * self._beam_power)
            end = (p[0] + hx * length, p[1], p[2] + hz * length)
            r.mining_beam(start, end, self._beam_power, self._beam_charge if firing else 0.0,
                          self._beam_hit and (firing or self._beam_power > 0.6), scene.time,
                          linear("teal"), linear("orange"), linear("maroon"))
        # Jump drive charging: a growing halo.
        if world.jump_charge is not None:
            t = min(1.0, world.jump_charge / world.jump_charge_needed)
            r.shockwave(p, 20 - 12 * t, linear("cyan"), 1.5 + 3 * t)
            for i in range(12):
                a = scene.time * 3 + i * math.pi / 6
                rr = 26 * (1 - t) + 6
                r.glow((p[0] + math.cos(a) * rr, p[1] + math.sin(a * 2) * 3, p[2] + math.sin(a) * rr), 1.5,
                       linear("ice"), 2.0 * t + 0.4)

    def _effects(self, r: Renderer, scene: Any, view: FrameView, alpha: float) -> None:
        rel = view.rel
        hot, warm, cool = linear("pale_yellow"), linear("amber"), linear("rust")
        back = scene.world.step_dt * (1.0 - alpha)  # drawn at the interpolated time, like everything else
        for spark in scene.sparks:
            t = spark.life / spark.max_life
            if spark.color is not None and t > 0.25:
                c = linear(spark.color)
            else:
                c = hot if t > 0.6 else warm if t > 0.3 else cool
            p = rel(spark.pos.x - spark.vel.x * back, spark.pos.y - spark.vel.y * back, spark.height)
            r.glow(p, 1.2 + 1.3 * t, c, 3.0 * t + 0.3)
        for part in scene.ore_particles:
            r.glow(rel(part.pos.x - part.vel.x * back, part.pos.y - part.vel.y * back, 0.6), 1.3, linear(part.color), 2.5)

    def _space_dust(self, r: Renderer, view: FrameView, scene: Any, quality: str, alpha: float = 1.0) -> None:
        """Motes fixed in space around the camera: they stream past and show speed and depth."""
        world = scene.world
        ship = world.ship
        frame_vel = ship.frame_vel
        if self._drift_time is None or abs(world.elapsed - self._drift_time) > 1.0:
            self._drift_time = world.elapsed  # first frame, or after a jump or a load: start afresh
        self._drift += frame_vel * (world.elapsed - self._drift_time)
        self._drift_time = world.elapsed
        drift = self._drift + frame_vel * (world.render_time(alpha) - world.elapsed)
        ox, oy = view.origin[0] - drift.x, view.origin[1] - drift.y  # the camera in the dust's grid
        cx, cy = math.floor(ox / DUST_CELL), math.floor(oy / DUST_CELL)
        span = 2 if quality == "medium" else 3
        vel = ship.rel_vel
        speed = ship.rel_speed
        streak = min(1.0, speed / 200.0)
        fade, tail_k = dust_look(speed)
        tint = linear("slate", 0.9)
        cells = []
        for gx in range(cx - span, cx + span + 1):
            for gy in range(cy - span, cy + span + 1):
                motes = self._dust.get((gx, gy))
                if motes is None:
                    rng = rng_for(0xD057, gx * 73856093 ^ gy * 19349663)
                    motes = np.array([(gx * DUST_CELL + rng.uniform(0, DUST_CELL),
                                       gy * DUST_CELL + rng.uniform(0, DUST_CELL),
                                       rng.uniform(-60, 70), rng.uniform(0.25, 0.6)) for _ in range(DUST_PER_CELL)])
                    if len(self._dust) > 4096:
                        self._dust.clear()
                    self._dust[(gx, gy)] = motes
                cells.append(motes)
        motes = np.concatenate(cells)
        p = np.empty((len(motes), 3))
        p[:, 0] = motes[:, 0] - ox
        p[:, 1] = motes[:, 2]
        p[:, 2] = motes[:, 1] - oy
        if streak > 0.15:
            tail = p.copy()
            tail[:, 0] -= vel.x * tail_k
            tail[:, 2] -= vel.y * tail_k
            r.beams(p, tail, motes[:, 3], tint, 0.5 * streak * fade)
        else:
            for (x, h, y), s in zip(p.tolist(), motes[:, 3].tolist()):
                r.glow((x, h, y), s, tint, 0.6)
