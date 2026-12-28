"""A body's surface in a six-axis frame - the Moon's, or a galaxy world's in planetfall (``sim.planet``):
when to show the terrain instead of the disc, its light (the star, earthshine on the Moon, the air's sky on
a world that has one, the ship's landing lights and the helmet lamp), its shadow casters, rocks, footprints
and dust, a galaxy world's deposits, structures and vents, and the astronaut. ``gfx.solar.SolView`` calls
it; ``scenes.solflight`` steps its effects. One body's terrain is kept at a time: the one nearest the ship.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from starbound_remastered.core.config import detail
from starbound_remastered.gfx import depth, mathx
from starbound_remastered.gfx.astronaut import AstronautView
from starbound_remastered.gfx.camera import FrameView
from starbound_remastered.gfx.dust import Dust
from starbound_remastered.gfx.lunar import (
    IMPOSTOR_DROP,
    TERRAIN_PX,
    Caster,
    Lamp,
    LunarTerrain,
    body_rotation,
    footprint_instances,
)
from starbound_remastered.sim.sol import ephemeris, terrain
from starbound_remastered.sim.sol.bodies import BY_ID
from starbound_remastered.sim.sol.flight import qrotate
from starbound_remastered.sim.sol.landing import PAD_DEPTH

AU = 1.495978707e11
EARTH_ALBEDO = 0.367  # geometric
EARTH_TINT = (0.82, 0.93, 1.12)
#: Landing lights: intensity (irradiance at 1 m, in solar constants), cone (outer, inner, degrees), where
#: (body frame, FLU) and which way they point.
LANDING_LIGHT = 1.2
LANDING_CONE = (38.0, 24.0)
LANDING_LIGHTS = (((7.2, 2.4, -1.7), (0.42, 0.0, -0.91)), ((7.2, -2.4, -1.7), (0.42, 0.0, -0.91)))
HELMET_LAMP = 0.004
HELMET_CONE = (32.0, 18.0)
ROCK_COLOR = (0.15, 0.145, 0.14)
DUST_COLOR = (0.55, 0.52, 0.48)
#: Lava's radiance as a share of the 1 AU sunlight's level (it glows by itself, day or night).
LAVA_RADIANCE = 0.03
FEATURE_RANGE = 900.0  # m: deposits, structures and vents looked up within this of the eye
DEPOSIT_DRAW = 300.0  # m: a deposit's crystals (under half a metre) drawn within this; past it they are specks
FEATURE_ALTITUDE = 3000.0  # m: and only this low
PROP_RANGE = 9000.0  # m: the Lunar Frontier's props looked up within this of the eye
PROP_SHADOW = 600.0  # m: a prop casts its shadow within this of the eye
PROP_ALTITUDE = 6000.0  # m: and only this low
#: The rover's headlights, and the flood light over the base's habitat: intensity, cone (outer, inner, degrees).
HEADLIGHT = 0.05
HEADLIGHT_CONE = (34.0, 14.0)
FLOOD_LIGHT = 1.6
FLOOD_CONE = (74.0, 40.0)
FLOOD_HEIGHT = 16.0  # m
STRUCTURE_TILE = 4.0  # m per footprint tile of a structure (``content.structures``)


def _r(v) -> tuple[float, float, float]:  # type: ignore[no-untyped-def]
    return (float(v[0]), float(v[2]), -float(v[1]))


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-30)


@dataclass
class MoonFrame:
    rot: np.ndarray  # body -> render
    centre: np.ndarray  # the Moon's centre, render, from the frame origin
    frame_body: np.ndarray  # the frame origin (the ship) in the body frame
    eye_body: np.ndarray
    altitude: float  # the eye above the ground
    light: dict[str, Any]
    lamps: list[Lamp] = field(default_factory=list)
    complete: bool = False
    ground_ambient: tuple[float, float, float] = (0.0, 0.0, 0.0)


class MoonView:
    def __init__(self, renderer: Any) -> None:
        self.r = renderer
        self.terrain: LunarTerrain | None = None
        self.dust = Dust()
        self.astronaut = AstronautView()
        self.frame: MoonFrame | None = None
        self._eva_pose: tuple | None = None
        self.body = "moon"  # the body whose terrain is kept (the nearest with one)
        self._props: list = []  # this frame's Lunar Frontier props (``frontier_props``)
        self._props_at: tuple | None = None  # when and where they were looked up, and what stood there
        # Where the features were looked up, then (``_look_up_features``): items, kinds, ground points, axes, reach.
        self._features: tuple = (None, (), None, None, None, None)

    def release(self) -> None:
        if self.terrain is not None:
            self.terrain.release()
            self.terrain = None

    @staticmethod
    def pick(places: dict, ship_pos) -> str:  # type: ignore[no-untyped-def]
        """The body with terrain whose surface is nearest the ship, or ``""``."""
        best, best_d = "", math.inf
        for k, (p, _) in places.items():
            surf = terrain.surface_for(k)
            if surf is None:
                continue
            d = math.dist(p, ship_pos) - surf.radius
            if d < best_d:
                best, best_d = k, d
        return best

    @property
    def surface(self):  # type: ignore[no-untyped-def]
        return terrain.surface_for(self.body)

    # Per frame -------------------------------------------------------------------------------------------------
    @staticmethod
    def lamp_level(session: Any) -> float:
        """The light the eye adapts to from the lamps (solar constants), for the exposure at night."""
        level = 0.0
        inst = session.instruments
        if session.gear_level > 0.3 and inst is not None and terrain.surface_for(inst.body) is not None:
            radar = session.instruments.radar
            if radar is not None and radar < 300.0:
                # A quarter weight: the eye adapts partly to the pool of light, and the earthshine-lit ground
                # beyond it stays readable.
                level = 0.25 * LANDING_LIGHT / max(15.0, radar + 10.0) ** 2
        return level

    def prepare(self, view: FrameView, places: dict, t: float, ship_pos, q, session: Any, exposure: float,
                sun_rgb: tuple[float, float, float], e_1au: float) -> MoonFrame | None:
        """Decide whether the terrain shows this frame and work out its light. ``None``: draw the disc."""
        body = self.pick(places, ship_pos)
        if not body:
            self.frame = None  # in a star system with no terrain
            return None
        if body != self.body:
            self.release()  # another body's ground: its own chunks
            self.dust.clear()
            self.body = body
            self._features = (None, (), None, None, None, None)
        surf = terrain.surface_for(body)
        b = BY_ID[body]
        pos = places[body][0]
        axes = ephemeris.orientation(b, t)
        rot = body_rotation(axes)
        rel_e = np.array([ship_pos[0] - pos[0], ship_pos[1] - pos[1], ship_pos[2] - pos[2]])
        frame_body = np.asarray(axes, dtype=np.float64) @ rel_e
        eye_body = frame_body + rot.T @ np.asarray(view.eye, dtype=np.float64)
        dist = float(np.linalg.norm(eye_body))
        px_per_rad = view.size[1] * 0.5 / math.tan(view.fov / 2)
        rpx = math.asin(min(1.0, b.radius / dist)) * px_per_rad
        ctx = self.r.ctx
        if rpx < TERRAIN_PX or not depth.reversed_z(ctx) or dist > 5.0e7:
            self.frame = None
            return None
        if self.terrain is None:
            self.terrain = LunarTerrain(self.r, surface=surf)
        quality = detail(self.r.config, "terrain_detail")
        lt = self.terrain
        lt.view_distance = detail(self.r.config, "view_distance")
        lt.select(eye_body, px_per_rad, quality)
        alt_r = dist - b.radius
        ground_r = b.radius
        if alt_r < 3.0e4:
            ground_r = surf.radius + session.ground.cache_for(body).height(
                tuple(eye_body / dist), terrain.detail_for(max(alt_r, 1.0), surf.finest), "camera")
        altitude = max(0.0, dist - ground_r)
        if body != "moon":
            return self._prepare_world(view, places, t, q, session, exposure, e_1au, b, surf, pos, axes, rot,
                                       frame_body, eye_body, altitude, lt)
        sun_d = math.sqrt(pos[0] ** 2 + pos[1] ** 2 + pos[2] ** 2)
        sun_dir = _r((-pos[0] / sun_d, -pos[1] / sun_d, -pos[2] / sun_d))
        irr = e_1au * (AU / sun_d) ** 2 * exposure
        ep = places["earth"][0]
        to_e = np.array([ep[0] - pos[0], ep[1] - pos[1], ep[2] - pos[2]])
        d_e = float(np.linalg.norm(to_e))
        e_sun = np.array([-ep[0], -ep[1], -ep[2]])
        cos_a = float(e_sun @ (-to_e)) / (float(np.linalg.norm(e_sun)) * d_e)
        alpha = math.acos(max(-1.0, min(1.0, cos_a)))
        from starbound_remastered.gfx.solar import phase_function

        e_irr = (e_1au * (AU / float(np.linalg.norm(e_sun))) ** 2 * EARTH_ALBEDO * phase_function(alpha)
                 * (BY_ID["earth"].radius / d_e) ** 2 * exposure)
        light = {"sun_dir": sun_dir, "sun": tuple(c * irr for c in sun_rgb),
                 "earth_dir": _r(to_e / d_e), "earth": tuple(c * e_irr * k for c, k in zip(sun_rgb, EARTH_TINT)),
                 "albedo": b.geometric_albedo, "tint": (1.04, 1.0, 0.94)}
        lamps = [*self._frontier_lamps(session, rot, frame_body, e_1au * exposure),
                 *self._lamps(q, session, exposure, e_1au)]
        # What the ground under the eye throws back up onto the ship and the suit (their only light at night).
        up = _unit(eye_body)
        up_r = rot @ up
        cos_sun = max(0.0, float(np.dot(up_r, sun_dir)))
        cos_earth = max(0.0, float(np.dot(up_r, light["earth_dir"])))
        # The landing lights' pool of light, seen from the eye: a fill that fades with the distance to the ship.
        to_ship = float(np.linalg.norm(np.asarray(view.eye)))
        lamp_ground = sum(LANDING_LIGHT * e_1au * exposure * 0.5 / (to_ship + PAD_DEPTH + 8.0) ** 2
                          for lamp in lamps if lamp.color[0] > HELMET_LAMP * e_1au * exposure * 2)
        k = b.geometric_albedo * 0.5
        amb = tuple(k * (light["sun"][i] * cos_sun * min(1.0, session.sunlit + 0.0) + light["earth"][i] * cos_earth
                         + lamp_ground * (1.0, 0.94, 0.84)[i]) for i in range(3))
        self.frame = MoonFrame(rot, -(rot @ frame_body), frame_body, eye_body, altitude, light, lamps, lt.complete,
                               amb)  # type: ignore[arg-type]
        return self.frame

    def _frontier_lamps(self, session: Any, rot: np.ndarray, frame_body: np.ndarray, gain: float) -> list[Lamp]:
        """The rover's headlights and the base's flood light on the ground."""
        lamps: list[Lamp] = []
        eva = session.eva

        def lamp(p: np.ndarray, d: np.ndarray, cone: tuple[float, float], power: float) -> None:
            at, way = rot @ (p - frame_body), rot @ _unit(d)
            outer, inner = (math.cos(math.radians(a)) for a in cone)
            colour = tuple(c * power * gain for c in (1.0, 0.93, 0.8))
            lamps.append(Lamp(tuple(float(v) for v in at), tuple(float(v) for v in way), outer, inner,  # type: ignore[arg-type]
                              colour))  # type: ignore[arg-type]

        if eva is not None and eva.body == "moon" and eva.rover is not None:
            p, h = np.asarray(eva.rover.pos), np.asarray(eva.rover.heading)
            up = _unit(p)
            lamp(p + up * 1.1 + h * 1.4, h * 0.95 - up * 0.22, HEADLIGHT_CONE, HEADLIGHT)
        for kind, p, _ in self._props_at[2] if self._props_at is not None else ():
            if kind == "habitat":
                at = np.asarray(p)
                lamp(at + _unit(at) * FLOOD_HEIGHT, -at, FLOOD_CONE, FLOOD_LIGHT)
        return lamps

    def _lamps(self, q, session: Any, exposure: float, e_1au: float) -> list[Lamp]:  # type: ignore[no-untyped-def]
        lamps: list[Lamp] = []
        if session.gear_level > 0.3:
            outer, inner = (math.cos(math.radians(a)) for a in LANDING_CONE)
            col = tuple(c * LANDING_LIGHT * e_1au * exposure for c in (1.0, 0.94, 0.84))
            for p, d in LANDING_LIGHTS:
                lamps.append(Lamp(_r(qrotate(q, p)), _r(qrotate(q, mathx.normalize(d))), outer, inner, col))  # type: ignore[arg-type]
        eva = session.eva
        if eva is not None and eva.lamp and not eva.driving and self._eva_pose is not None:
            lamp_pos, heading_r, up_r = self._eva_pose
            d = mathx.normalize(tuple(heading_r[i] * 0.93 - up_r[i] * 0.36 for i in range(3)))  # type: ignore[arg-type]
            outer, inner = (math.cos(math.radians(a)) for a in HELMET_CONE)
            col = tuple(c * HELMET_LAMP * e_1au * exposure for c in (1.0, 0.97, 0.9))
            lamps.append(Lamp(lamp_pos, d, outer, inner, col))  # type: ignore[arg-type]
        return lamps

    def _prepare_world(self, view: FrameView, places: dict, t: float, q, session: Any, exposure: float,  # type: ignore[no-untyped-def]
                       e_1au: float, b, surf, pos, axes, rot, frame_body, eye_body, altitude: float,
                       lt: LunarTerrain) -> MoonFrame:
        """A galaxy world's light: its star through its air, the sky's fill, the lamps."""
        from starbound_remastered.core.units import SOLAR_LUMINOSITY
        from starbound_remastered.gfx.solar import star_colour

        star, star_pos = None, (0.0, 0.0, 0.0)
        best = -1.0
        for k, (p, _) in places.items():
            s = BY_ID[k]
            if s.luminosity > 0:
                e = s.luminosity / max(math.dist(p, pos) ** 2, 1.0)
                if e > best:
                    star, star_pos, best = s, p, e
        if star is not None:
            to_s = np.array([star_pos[0] - pos[0], star_pos[1] - pos[1], star_pos[2] - pos[2]])
            d_s = float(np.linalg.norm(to_s))
            sun_dir = _r(to_s / d_s)
            irr = e_1au * star.luminosity / SOLAR_LUMINOSITY * (AU / d_s) ** 2 * exposure
            colour = star_colour(star.temperature)
        else:  # a rogue planet: starlight alone
            sun_dir, irr, colour = (0.0, 1.0, 0.0), 0.0, (1.0, 1.0, 1.0)
        sun = tuple(c * irr for c in colour)
        centre = -(rot @ frame_body)
        up_r = rot @ _unit(eye_body)
        cos_sun = float(np.dot(up_r, sun_dir))
        air = b.atmosphere
        light: dict[str, Any] = {"sun_dir": sun_dir, "sun": sun, "earth_dir": (0.0, 1.0, 0.0), "earth": (0.0, 0.0, 0.0),
                                 "albedo": 1.0, "tint": (1.0, 1.0, 1.0), "u_centre": tuple(float(x) for x in centre),
                                 "u_radius": float(surf.radius), "u_time": float(t % 1.0e4),
                                 "u_glow": LAVA_RADIANCE * e_1au * exposure}
        sky = (0.0, 0.0, 0.0)
        if air is not None and (max(air.rayleigh) > 0 or air.mie > 0):
            tau = [air.rayleigh[i] * air.scale_height + 1.1 * air.mie * air.mie_height for i in range(3)]
            day = max(0.0, min(1.0, (cos_sun + 0.1) / 0.6))
            sky = tuple(sun[i] * (1.0 - math.exp(-tau[i])) * 0.5 * day for i in range(3))
            light.update({"u_air": 1, "u_beta_r": tuple(air.rayleigh), "u_beta_m": air.mie,
                          "u_mie_col": tuple(air.mie_color), "u_h_r": air.scale_height, "u_h_m": air.mie_height,
                          "u_mie_g": air.mie_g})
        else:
            light["u_air"] = 0
        light["u_sky"] = sky
        lamps = self._lamps(q, session, exposure, e_1au)
        k = 0.15
        amb = tuple(k * (sun[i] * max(0.0, cos_sun) * min(1.0, session.sunlit) + sky[i] * 2.0) for i in range(3))
        self.frame = MoonFrame(rot, centre, frame_body, eye_body, altitude, light, lamps, lt.complete, amb)  # type: ignore[arg-type]
        return self.frame

    def shadows(self, view: FrameView, casters: list[Caster]) -> None:
        f = self.frame
        if f is None or self.terrain is None:
            return
        self.terrain.render_shadows(view, f.centre, f.rot, f.light["sun_dir"], f.altitude,
                                    detail(self.r.config, "shadow_quality"),
                                    casters)

    def draw(self, view: FrameView, session: Any, draw_disc) -> None:  # type: ignore[no-untyped-def]
        """The terrain (and, while it streams in, the disc lowered beneath it), rocks, footprints and dust."""
        f = self.frame
        lt = self.terrain
        if f is None or lt is None:
            return
        surf = self.surface
        planet = self.body != "moon"
        # The disc stands in for missing terrain, lowered beneath it; a world with air always draws it, for
        # its sky (the disc's own scattering, from inside the air).
        air = BY_ID[self.body].atmosphere if planet else None
        if not f.complete or (air is not None and f.light.get("u_air")):
            draw_disc(-(max(IMPOSTOR_DROP, -surf.lowest + 500.0) if planet else IMPOSTOR_DROP))
        from starbound_remastered.gfx.lunar import FOOTPRINT_RANGE, FOOTPRINT_RANGES

        reach = FOOTPRINT_RANGES.get(detail(self.r.config, "view_distance"), FOOTPRINT_RANGE)
        mine = [p for p in session.footprints if p.body == self.body]
        prints = footprint_instances(mine, f.frame_body, f.rot, f.eye_body, reach)
        lt.draw(view, f.centre, f.rot, f.light, f.lamps, prints)
        r = self.r
        # Rocks are lit as meshes (the star and the fill light): at night they are darkened to the ground's level.
        k = 0.08 + 0.92 * min(1.0, session.sunlit * 4.0)
        base = ROCK_COLOR if not planet else tuple(c * 0.55 for c in surf.colors[min(1, len(surf.colors) - 1)])
        rock_color = (base[0] * k, base[1] * k, base[2] * k)
        for direction, radius, seed, height in lt.rocks(f.eye_body, f.altitude):
            d = np.asarray(direction)
            p = d * (surf.radius + height - radius * 0.35) - f.frame_body
            pr = f.rot @ p
            r.rock((float(pr[0]), float(pr[1]), float(pr[2])), radius, (seed % 628) * 0.01, (seed % 37) * 0.02, seed,
                   rock_color)
        if planet and f.altitude < FEATURE_ALTITUDE:
            self._draw_features(f, session, surf)
        if len(self.dust) and self.dust.body == self.body:
            a, b, w, fade = self.dust.streaks(f.frame_body, f.rot)
            lit = 0.3 + 0.7 * min(1.0, session.sunlit)
            colour = DUST_COLOR if not planet else tuple(min(1.0, c * 1.6) for c in surf.colors[0])
            r.beams(a, b, w, colour, fade * lit * 0.9)

    # The Lunar Frontier -----------------------------------------------------------------------------------------
    def frontier_props(self, world: Any, session: Any, alpha: float = 1.0) -> list:  # type: ignore[no-untyped-def]
        """What stands on the Moon near the eye, and the rover: (kind, mesh, matrix, axes, point) in render space.
        Asked for once a frame, before the shadows; ``draw_frontier`` draws them."""
        f = self.frame
        self._props = []
        if f is None or self.body != "moon" or session.system != "sol" or f.altitude > PROP_ALTITUDE:
            return self._props
        from starbound_remastered.gfx.frontiermeshes import BUILDERS

        now = session.t
        if self._props_at is None or abs(now - self._props_at[0]) > 0.5 \
                or float(np.linalg.norm(self._props_at[1] - f.eye_body)) > 500.0:
            eye = tuple(float(v) for v in f.eye_body)
            self._props_at = (now, f.eye_body.copy(), world.frontier.props(eye, PROP_RANGE))
        standing = [(kind, p, None, turn) for kind, p, turn in self._props_at[2]]
        eva = session.eva
        if eva is not None and eva.body == "moon" and eva.rover is not None:
            if eva.driving:
                p, h = eva.interpolated(alpha)
            else:
                p, h = eva.rover.pos, eva.rover.heading
            # Parked, it has a ground patch of its own: the walker's would be rebuilt every frame for the two.
            n = eva.surface().normal(p, "eva" if eva.driving else "rover")
            standing.append(("rover", p, (n, h), 0.0))
        for kind, p, pose, turn in standing:
            if pose is None:
                axes = _axes(p, turn, 1.0)
            else:
                up = _unit(np.asarray(pose[0], dtype=np.float64))
                x = np.asarray(pose[1], dtype=np.float64)
                x = _unit(x - up * float(x @ up))
                axes = np.stack([x, up, np.cross(x, up)], axis=1)
            at = f.rot @ (np.asarray(p, dtype=np.float64) - f.frame_body)
            axes = f.rot @ axes
            mesh = self.r.model_mesh(("frontier", kind), BUILDERS[kind])
            self._props.append((kind, mesh, _matrix(axes, at), axes, at))
        return self._props

    def prop_casters(self, view: Any) -> list[Caster]:
        """The props near enough for their shadows to be seen."""
        eye = np.asarray(view.eye)
        return [Caster(mesh, m) for _, mesh, m, _, at in self._props if float(np.linalg.norm(at - eye)) < PROP_SHADOW]

    def draw_frontier(self, session: Any, time: float) -> None:
        """The props of ``frontier_props``, their lamps glowing."""
        from starbound_remastered.gfx.frontiermeshes import LIGHTS, LIT, WARM

        r = self.r
        dark = 1.0 - min(1.0, session.sunlit * 1.5) * 0.7
        for kind, mesh, matrix, axes, at in self._props:
            r.model(mesh, matrix, emissive=LIT.get(kind, WARM), emissive_gain=0.7 + 1.1 * dark,
                    wear=0.22 if kind in ("rover", "wreck") else 0.1)
            for p, size, colour, strength, blink in LIGHTS.get(kind, ()):
                if blink and (time / blink) % 1.0 > 0.35:
                    continue
                g = at + axes @ np.asarray(p)
                r.glow((float(g[0]), float(g[1]), float(g[2])), size, colour, strength * dark)

    # A galaxy world's finds -------------------------------------------------------------------------------------
    def _draw_features(self, f: MoonFrame, session: Any, surf) -> None:  # type: ignore[no-untyped-def]
        """Deposits (crystals in the resource's colour), structures and erupting vents near the eye. Where they
        stand (body-fixed) is worked out once per lookup; each frame turns them all into render space at once."""
        from starbound_remastered.content.resources import RESOURCES
        from starbound_remastered.content.structures import STRUCTURES
        from starbound_remastered.gfx import meshes
        from starbound_remastered.ui.theme import PALETTE, linear

        r = self.r
        at = self._features[0]
        if at is None or float(np.linalg.norm(np.asarray(at) - f.eye_body)) > FEATURE_RANGE * 0.25:
            self._features = (f.eye_body.copy(), *self._look_up_features(surf, _unit(f.eye_body)))
        _, items, kinds, ground, basis, reach = self._features
        if not items:
            return
        rel = ground - f.frame_body
        near = np.einsum("ij,ij->i", rel, rel) <= reach * reach
        if not near.any():
            return
        region = getattr(session, "region", None)
        taken = region.collected if region is not None else set()
        surveyed = region.discovered if region is not None else set()
        exp = getattr(session.eva, "expedition", None) if session.eva is not None else None
        lit = 0.25 + 0.75 * min(1.0, session.sunlit * 3.0)
        idx = np.nonzero(near)[0]
        rot = f.rot
        pr = rel[idx] @ rot.T  # render positions
        axes = np.einsum("ij,njk->nik", rot, basis[idx])  # columns: the mesh's x, y (up), z in render space
        for n, k in enumerate(idx):
            item, kind = items[k], kinds[k]
            p = pr[n]
            a = axes[n]
            if kind == 0:
                if item.id in taken:
                    continue
                res = RESOURCES.get(item.resource)
                tint = PALETTE.get(res.color, (200, 200, 220)) if res is not None else (200, 200, 220)
                mesh = r.model_mesh(("crystal", item.seed % 7, tint), lambda s=item.seed, c=tint: meshes.crystal(s, c))
                r.model(mesh, _matrix(a, p), emissive=linear(tint), emissive_gain=0.5 + 0.6 * (1.0 - lit))
            elif kind == 1:
                sdef = STRUCTURES[item.kind]
                w, hgt = sdef.size[0] * STRUCTURE_TILE, sdef.size[1] * STRUCTURE_TILE
                mesh = r.model_mesh(("structure", item.kind, item.seed % 5),
                                    lambda k=sdef.name, s=item.seed, a=w, b=hgt: meshes.structure(k, a, b, s))
                glow = 0.2 if item.id in surveyed else 1.4
                r.model(mesh, _matrix(a, p), emissive=linear((120, 230, 255)), emissive_gain=glow, wear=0.45)
            else:
                active = exp.vent_active(item) if exp is not None else False
                base = (float(p[0]), float(p[1]), float(p[2]))
                r.glow(base, 1.2, linear((255, 140, 60)), 0.6 + (2.5 if active else 0.0))
                if active:
                    up = a[:, 1]
                    tip = tuple(float(p[i] + up[i] * 14.0) for i in range(3))
                    r.beam(base, tip, 2.2, linear((235, 220, 200)), 0.9, taper=True)

    @staticmethod
    def _look_up_features(surf, eye_dir: np.ndarray) -> tuple:  # type: ignore[no-untyped-def]
        """The deposits, structures and vents around ``eye_dir``: each one's kind (0 deposit, 1 structure,
        2 vent), ground point and scaled, turned axes (body-fixed), and how near the eye must be to draw it."""
        from starbound_remastered.content.structures import STRUCTURES

        d = tuple(float(x) for x in eye_dir)
        deps = list(surf.deposits_near(d, FEATURE_RANGE))
        sites = [x for x in surf.structures_near(d, FEATURE_RANGE * 3.0) if x.kind in STRUCTURES]
        vents = list(surf.vents_near(d, FEATURE_RANGE))
        items = (*deps, *sites, *vents)
        if not items:
            return (), np.zeros(0, np.int8), np.zeros((0, 3)), np.zeros((0, 3, 3)), np.zeros(0)
        kinds = np.array([0] * len(deps) + [1] * len(sites) + [2] * len(vents), np.int8)
        dirs = np.array([x.direction for x in items], np.float64).reshape(-1, 3)
        h = surf.heights(dirs, 0.5)
        if surf.has_sea:
            h = np.maximum(h, 0.0)  # on the water's surface
        ground = dirs * (surf.radius + h)[:, None]
        basis = np.empty((len(items), 3, 3))
        reach = np.empty(len(items))
        for n, (item, kind) in enumerate(zip(items, kinds)):
            yaw = (item.seed % 628) * 0.01
            scale = 0.22 + 0.05 * item.amount if kind == 0 else 1.0
            basis[n] = _axes(dirs[n], yaw, scale)
            reach[n] = (DEPOSIT_DRAW, FEATURE_RANGE * 3.0, FEATURE_RANGE)[int(kind)]
        return items, kinds, ground, basis, reach

    # Effects (fixed step) ---------------------------------------------------------------------------------------
    def step(self, session: Any, events: list, dt: float) -> None:
        """Raise dust for this step's engines, boots and touchdowns, move it, and pose the astronaut."""
        from starbound_remastered.sim.sol.eva import EvaLanded, Footstep
        from starbound_remastered.sim.sol.session import GroundContact

        body = self.body
        b = BY_ID.get(body)
        if b is None:
            return
        g = b.gm / b.radius ** 2
        surf = terrain.surface_for(body)
        # Dust on dry, airless or thin-aired ground (it lingers in thick air, which this model doesn't follow).
        air = b.atmosphere
        dusty = surf is not None and (air is None or air.surface_bar < 0.05)
        self.dust.set_level(detail(self.r.config, "effects"))
        self.dust.step(dt, g)
        eva = session.eva
        for e in events:
            if isinstance(e, Footstep) and eva is not None and eva.body == body and dusty:
                self.dust.step_kick(body, np.asarray(e.pos), np.asarray(eva.heading), e.speed, g)
            elif isinstance(e, EvaLanded) and eva is not None and eva.body == body:
                if dusty:
                    self.dust.landing(body, np.asarray(e.pos), e.impact, g)
                self.astronaut.landed(e.impact)
            elif isinstance(e, GroundContact) and e.speed > 0.3 and dusty:
                here = ship_on_moon(session, body)
                if here is not None:
                    axes, ship_body = here
                    at = ship_body + np.asarray(axes) @ np.asarray(e.point)
                    self.dust.landing(body, at, e.speed, g, ship=True)
        if eva is not None:
            self.astronaut.step(eva, dt)
        inst = session.instruments
        if inst is None or inst.body != body or inst.radar is None or session.landed is not None or not dusty:
            return
        ship = session.ship
        rcs_up = max(0.0, ship.rcs_levels[2])
        main = max(0.0, ship.main_level)
        # The main engine blows backwards (-X); it reaches the ground when the nose is pitched up.
        here = ship_on_moon(session, body)
        if here is None:
            return
        axes, ship_body = here
        up_body = _unit(ship_body)
        ground_point = up_body * (surf.radius + session.ground.cache_for(body).height(
            tuple(up_body), terrain.detail_for(max(inst.radar, 1.0), surf.finest), "dust"))
        back = np.asarray(axes) @ np.asarray(qrotate(ship.q, (-1.0, 0.0, 0.0)))
        main_down = max(0.0, -float(back @ up_body))
        thrust = min(1.0, rcs_up * 3.0 + main * main_down + 0.15 * sum(abs(x) for x in ship.rcs_levels[:2]))
        self.dust.plume(body, ground_point, inst.radar, thrust, dt, g)

    def astronaut_parts(self, session: Any, alpha: float, places: dict, t: float, ship_pos) -> list:  # type: ignore[no-untyped-def]
        """The suit's parts in render space (and remember where the lamp is)."""
        eva = session.eva
        if eva is None:
            self._eva_pose = None
            return []
        rot, frame_body = body_frame(eva.body, places, t, ship_pos)
        parts, head, lamp = self.astronaut.pose(eva, alpha, frame_body, rot)
        _, h = eva.interpolated(alpha)
        heading_r = tuple(float(x) for x in rot @ np.asarray(h))
        up_r = tuple(float(x) for x in rot @ _unit(np.asarray(eva.pos)))
        self._eva_pose = (lamp, heading_r, up_r)
        return parts


def body_frame(body_id: str, places: dict, t: float, ship_pos) -> tuple[np.ndarray, np.ndarray]:  # type: ignore[no-untyped-def]
    """A body's rotation (body-fixed -> render) and the frame origin (the ship) in its body-fixed frame."""
    b = BY_ID[body_id]
    pos = places[body_id][0]
    axes = np.asarray(ephemeris.orientation(b, t), dtype=np.float64)
    rel = np.array([ship_pos[0] - pos[0], ship_pos[1] - pos[1], ship_pos[2] - pos[2]])
    return body_rotation(axes), axes @ rel


def _axes(up, yaw: float, scale: float) -> np.ndarray:  # type: ignore[no-untyped-def]
    """A standing mesh's axes (columns x, y along ``up``, z), turned by ``yaw`` about ``up`` and scaled."""
    u = _unit(np.asarray(up, dtype=np.float64))
    helper = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
    x = _unit(np.cross(helper, u))
    z = np.cross(x, u)
    c, s = math.cos(yaw), math.sin(yaw)
    x, z = x * c + z * s, z * c - x * s
    return np.stack([x, u, z], axis=1) * scale


def _matrix(axes: np.ndarray, p) -> mathx.Mat4:  # type: ignore[no-untyped-def]
    """Column-major model matrix from axes (columns) and a position."""
    a = axes
    return (float(a[0, 0]), float(a[1, 0]), float(a[2, 0]), 0.0, float(a[0, 1]), float(a[1, 1]), float(a[2, 1]), 0.0,
            float(a[0, 2]), float(a[1, 2]), float(a[2, 2]), 0.0, float(p[0]), float(p[1]), float(p[2]), 1.0)


def ship_on_moon(session: Any, body: str = "moon") -> tuple[np.ndarray, np.ndarray] | None:
    """A body's axes (the Moon's by default) and the ship's body-fixed position, at the session's current step."""
    snap = session.snapshot.bodies.get(body)
    if snap is None:
        return None
    axes = np.asarray(snap.axes, dtype=np.float64)
    p = session.ship.pos
    rel = np.array([p[0] - snap.pos[0], p[1] - snap.pos[1], p[2] - snap.pos[2]])
    return axes, axes @ rel


__all__ = ["MoonView", "MoonFrame", "body_frame", "ship_on_moon"]
