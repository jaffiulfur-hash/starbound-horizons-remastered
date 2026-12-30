"""Draws the real Solar System around a 6DOF ship (``sim.sol``): the Sun, the planets, the Moon and Pluto
at their true sizes and places, and the ship itself.

**Floating origin.** The frame's origin is the ship's interpolated position. Every body is placed relative
to it in float64 (``SolSession.render_state``) and only then narrowed to float32, so the ship's hull is
exact to the millimetre whether it is in low Earth orbit or beyond Pluto.

**Bodies** are ray-traced impostors (``gfx.solshaders``): a scissored full-screen pass per visible body,
far to near, writing true depth. A body smaller than a few pixels is a point of light from its apparent
magnitude (drawn with the sky's star sprites, so Venus and Jupiter rank among the stars as they do on
Earth) that hands over to the disc as it grows. The Sun is ``Renderer.star`` at its real radius.

**Exposure.** The scene's sunlight is shown as the eye would adapt to it: irradiance is divided by its
value at the ship (``exposure``), so the ship and what is near it read as well lit from Mercury to Pluto,
while bodies elsewhere keep their true inverse-square brightness relative to the ship's surroundings.

**Without reversed-Z** (a standard depth buffer with a finite far plane) bodies farther than
``SCALED_START`` of the far plane are drawn in scaled space: moved in along their direction and shrunk by
the same factor, which looks identical from the eye.
"""

from __future__ import annotations

import logging
import math
import threading
import zlib
from array import array
from dataclasses import dataclass
from typing import Any

import moderngl
import numpy as np

from starbound_remastered.core.config import detail
from starbound_remastered.core.units import AU, PARSEC, SOLAR_LUMINOSITY, SOLAR_RADIUS, SOLAR_TEFF
from starbound_remastered.gfx import depth, mathx, meshes, shaders, solshaders
from starbound_remastered.gfx.camera import SCALED_START, FrameView
from starbound_remastered.gfx.renderer import NOISE3D_UNIT, Renderer, set_uniform
from starbound_remastered.gfx.solmaps import WORLDS, SolAtlas
from starbound_remastered.sim import astro, sky, stellar
from starbound_remastered.sim.sol import ephemeris, geography
from starbound_remastered.sim.sol.system import shadow_casters
from starbound_remastered.sim.sol.bodies import BY_ID, Body
from starbound_remastered.sim.sol.flight import Quat, qrotate
from starbound_remastered.ui.theme import linear

log = logging.getLogger(__name__)

#: Irradiance at 1 AU in the renderer's sunlit units (a white surface facing the Sun shows E/π).
E_1AU = 3.2
#: The eye's adaptation range: exposure follows the ship's sunlight between these (solar constants).
ADAPT_RANGE = (0.0005, 20.0)
#: Discs fade in over this radius range (pixels); points fade out over it.
DISC_FADE = (1.2, 3.5)
#: Earth's land and climate map by quality (equirectangular width).
EARTH_MAP = {"low": 1024, "medium": 2048, "high": 2048, "ultra": 2048}  # the shader adds the finer coast
RING_UNIT = 11  # texture units clear of the renderer's (``gfx.renderer``: 2-3, 5-10, 16-17)
EARTH_UNIT = 12
GALAXY_UNITS = (18, 19, 20)  # a galaxy world's baked maps: albedo, gradient, clouds
#: Night-side city lights' radiance (sunlit units).
CITY_LIGHTS = 0.05
#: Aurora and lightning, likewise (brighter than life: the eye's exposure is set for the sunlit side).
AURORA = {"earth": 0.035, "jupiter": 0.006, "saturn": 0.004}
LIGHTNING = {"earth": 0.5, "jupiter": 0.25}

#: The shader's material of each body: rock, Earth, and (from their baked maps) the other planets.
MATERIALS = {"moon": 0, "mercury": 0, "earth": 1, "venus": 2, "mars": 3, "jupiter": 4, "saturn": 4,
             "uranus": 5, "neptune": 5, "pluto": 6}
#: Surface colour as a tint of luminance about 1 (the geometric albedo sets the level).
TINTS = {"moon": (1.04, 1.0, 0.94), "mercury": (1.06, 1.0, 0.9), "venus": (1.06, 1.0, 0.85),
         "earth": (0.9, 1.0, 1.25), "mars": (1.55, 0.9, 0.55), "jupiter": (1.1, 1.0, 0.85),
         "saturn": (1.12, 1.0, 0.78), "uranus": (0.75, 1.05, 1.1), "neptune": (0.55, 0.85, 1.9),
         "pluto": (1.2, 0.97, 0.78), "eris": (1.0, 1.0, 1.02), "haumea": (1.0, 1.0, 1.04),
         "makemake": (1.18, 1.0, 0.84), "gonggong": (1.45, 0.95, 0.7), "quaoar": (1.3, 0.98, 0.78),
         "orcus": (1.0, 1.0, 1.0), "sedna": (1.6, 0.92, 0.62), "arrokoth": (1.5, 0.95, 0.68)}
#: Venus is drawn from its cloud tops, which are the visible disc.
CLOUD_TOPS = {"venus": 70_000.0}

#: The giants' blue scattering above their clouds as the eye sees it: their own haze hides most of it.
LIMB_HAZE = {"gas giant": 0.25, "ice giant": 0.35, "venus": 0.3}


def _r(v) -> tuple[float, float, float]:  # type: ignore[no-untyped-def]
    """Ecliptic -> render space."""
    return (v[0], v[2], -v[1])


def _e(v) -> tuple[float, float, float]:  # type: ignore[no-untyped-def]
    """Render -> ecliptic."""
    return (v[0], -v[2], v[1])


def _dot(a, b) -> float:  # type: ignore[no-untyped-def]
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _len(a) -> float:  # type: ignore[no-untyped-def]
    return math.sqrt(_dot(a, a))


def phase_function(alpha: float) -> float:
    """A Lambert sphere's brightness at phase angle ``alpha`` relative to full phase."""
    alpha = max(0.0, min(math.pi, alpha))
    return (math.sin(alpha) + (math.pi - alpha) * math.cos(alpha)) / math.pi


def apparent_magnitude(b: Body, sun_dist: float, observer_dist: float, alpha: float) -> float:
    """V magnitude from V(1,0), distances in metres and the phase angle."""
    p = max(phase_function(alpha), 1e-6)
    return b.v10 + 5.0 * math.log10(max(sun_dist / AU * observer_dist / AU, 1e-30)) - 2.5 * math.log10(p)


def exposure_for(insolation: float) -> float:
    """The factor scene sunlight is multiplied by: 1 / the ship's sunlight (solar constants), within the
    eye's range. Eclipses do not change it (the eye takes minutes to adapt)."""
    return 1.0 / max(ADAPT_RANGE[0], min(ADAPT_RANGE[1], insolation))


def _upright(p: tuple[float, float, float], up: tuple[float, float, float], size: float,
             spin: float = 0.0) -> mathx.Mat4:
    """A model matrix standing a mesh (up +Y) on ``p`` along ``up`` (render space, unit), turned ``spin`` about it."""
    ref = (1.0, 0.0, 0.0) if abs(up[0]) < 0.9 else (0.0, 0.0, 1.0)
    x = (up[1] * ref[2] - up[2] * ref[1], up[2] * ref[0] - up[0] * ref[2], up[0] * ref[1] - up[1] * ref[0])
    n = math.sqrt(sum(a * a for a in x))
    x = (x[0] / n, x[1] / n, x[2] / n)
    z = (x[1] * up[2] - x[2] * up[1], x[2] * up[0] - x[0] * up[2], x[0] * up[1] - x[1] * up[0])
    c, s = math.cos(spin), math.sin(spin)
    x, z = (tuple(c * a + s * b for a, b in zip(x, z)), tuple(-s * a + c * b for a, b in zip(x, z)))
    return (x[0] * size, x[1] * size, x[2] * size, 0.0, up[0] * size, up[1] * size, up[2] * size, 0.0,
            z[0] * size, z[1] * size, z[2] * size, 0.0, p[0], p[1], p[2], 1.0)


def ship_matrix(p: tuple[float, float, float], q: Quat) -> mathx.Mat4:
    """The ship mesh's model matrix (mesh: nose +X, up +Y, starboard +Z) for orientation ``q`` (FLU)."""
    f = _r(qrotate(q, (1.0, 0.0, 0.0)))
    left = _r(qrotate(q, (0.0, 1.0, 0.0)))
    u = _r(qrotate(q, (0.0, 0.0, 1.0)))
    return (f[0], f[1], f[2], 0.0, u[0], u[1], u[2], 0.0, -left[0], -left[1], -left[2], 0.0,
            p[0], p[1], p[2], 1.0)


@dataclass
class BodyDraw:
    """One body this frame, relative to the eye."""

    body: Body
    rel: tuple[float, float, float]  # render, from the frame origin (the ship)
    dist: float  # from the eye
    radius_px: float
    bound: float  # m, the outermost thing drawn (air, rings)
    scale: float  # scaled-space factor (1 with reversed-Z)


class SolView:
    def __init__(self, renderer: Renderer) -> None:
        self.r = renderer
        ctx = renderer.ctx
        self.ctx = ctx
        self.atmo_steps = solshaders.ATMO_STEPS_BY_LEVEL.get(detail(renderer.config, "atmosphere"),
                                                             solshaders.ATMO_STEPS)
        self.prog = ctx.program(vertex_shader=solshaders.BODY_VS, fragment_shader=solshaders.body_fs(self.atmo_steps))
        quad = array("f", (-1, -1, 1, -1, -1, 1, 1, 1))
        self.quad = ctx.buffer(quad.tobytes())
        self.vao = ctx.vertex_array(self.prog, [(self.quad, "2f", "in_pos")])
        self.points_prog = ctx.program(vertex_shader=shaders.ASTRO_STARS_VS, fragment_shader=shaders.ASTRO_STARS_FS)
        self.points_vbo = ctx.buffer(reserve=len(BY_ID) * 24, dynamic=True)
        self.points_vao = ctx.vertex_array(self.points_prog, [(self.points_vbo, "3f 3f", "in_dir", "in_flux")])
        self._rings: dict[str, moderngl.Texture] = {}
        self.maps = SolAtlas(ctx, renderer.bakery, detail(renderer.config, "texture_quality"))
        self._earth: moderngl.Texture | None = None
        self._earth_width = 0
        self._earth_job: threading.Thread | None = None
        self._earth_data: np.ndarray | None = None
        self._blank = ctx.texture((1, 1), 4, bytes((0, 0, 0, 0)))
        self.exposure = 1.0
        self.drawn: list[str] = []  # bodies drawn as discs last frame (tests, diagnostics)
        self.pointed: list[str] = []
        self.feature_cache = {k: geography.feature_vectors(k) for k in geography.FEATURES}
        from starbound_remastered.gfx.moonview import MoonView

        self.moon = MoonView(renderer)
        self.terrain_drawn = False
        self._lights: list[tuple[Body, tuple[float, float, float]]] = []
        self.holes = None  # gfx.blackhole.BlackHoleView, made at the first black hole
        self._rock_tints: dict[int, tuple[float, float, float]] = {}  # asteroid-field rocks, by seed
        self.pulsar_beams = True  # draw pulsars' (invisible) beams as a labelled overlay

    def release(self) -> None:
        self.r.bakery.cancel(lambda key: isinstance(key, tuple) and key[0] == "sol")
        self.maps.release()
        self.moon.release()
        if self.holes is not None:
            self.holes.release()
        for obj in (self.vao, self.quad, self.prog, self.points_vao, self.points_vbo, self.points_prog, self._blank):
            obj.release()
        for tex in self._rings.values():
            tex.release()
        self._rings = {}
        if self._earth is not None:
            self._earth.release()
            self._earth = None

    # Textures ---------------------------------------------------------------------------------------------
    def _ring_texture(self, b: Body) -> moderngl.Texture:
        tex = self._rings.get(b.id)
        if tex is None:
            rings = b.rings
            assert rings is not None
            n = 4096
            lo, hi = rings.inner, rings.outer
            radii = lo + (np.arange(n) + 0.5) / n * (hi - lo)
            data = np.zeros((n, 2), dtype=np.float32)
            for inner, outer, tau, bright in rings.bands:
                inside = (radii >= inner) & (radii < outer)
                data[inside, 0] = tau / 4.0
                data[inside, 1] = bright
                # Narrow rings thinner than a texel keep their optical depth as a share of it.
                if not inside.any():
                    k = min(n - 1, int((inner - lo) / (hi - lo) * n))
                    share = (outer - inner) / ((hi - lo) / n)
                    data[k, 0] = max(data[k, 0], tau / 4.0 * share)
                    data[k, 1] = max(data[k, 1], bright)
            # Fine structure: ringlets at every width, strongest in the dense rings (the B ring is nothing else).
            rng = np.random.default_rng(0x5A7)
            x = np.arange(n) / n
            ripple = np.zeros(n)
            for waves, size in ((24, 0.10), (70, 0.16), (190, 0.18), (520, 0.16), (1400, 0.12)):
                knots = rng.standard_normal(waves + 2)
                ripple += size * np.interp(x * waves, np.arange(waves + 2), knots)
            data[:, 0] *= np.clip(1.0 + ripple, 0.3, 1.8).astype(np.float32)
            data[:, 1] *= np.clip(1.0 + 0.7 * ripple, 0.45, 1.5).astype(np.float32)
            tex = self.ctx.texture((n, 1), 2, data.tobytes(), dtype="f4")
            tex.build_mipmaps()
            tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
            tex.repeat_x = tex.repeat_y = False
            self._rings[b.id] = tex
        return tex

    def earth_texture(self, wait: bool = False) -> moderngl.Texture | None:
        """Earth's map, built on a worker thread at first use (about a second at the larger sizes); None until
        ready unless ``wait``."""
        width = EARTH_MAP.get(detail(self.r.config, "texture_quality"), 2048)
        if self._earth is not None and self._earth_width == width:
            return self._earth
        if self._earth_data is None and self._earth_job is None:
            def build() -> None:
                self._earth_data = geography.earth_maps(width)

            self._earth_job = threading.Thread(target=build, name="earth-map", daemon=True)
            self._earth_job.start()
        if wait and self._earth_job is not None:
            self._earth_job.join()
        data = self._earth_data
        if data is None:
            return self._earth
        if data.shape[1] != width:
            self._earth_data = None
            self._earth_job = None
            return self._earth
        if self._earth is not None:
            self._earth.release()
        tex = self.ctx.texture((data.shape[1], data.shape[0]), 4, np.ascontiguousarray(data).tobytes())
        tex.repeat_x = True
        tex.repeat_y = False
        tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        tex.anisotropy = 8.0
        tex.build_mipmaps()
        self._earth = tex
        self._earth_width = width
        self._earth_data = None
        self._earth_job = None
        return tex

    # Frame ------------------------------------------------------------------------------------------------
    def plan(self, view: FrameView, places: dict, ship_pos, insolation: float) -> list[BodyDraw]:  # type: ignore[no-untyped-def]
        """Every body of the system the ship is in (``places``) relative to the eye, far to near."""
        self.exposure = exposure_for(insolation)
        px_per_rad = view.size[1] * 0.5 / math.tan(view.fov / 2)
        far = view.far
        out = []
        self._lights = [(BY_ID[k], places[k][0]) for k in places if BY_ID[k].luminous]
        for k in places:
            b = BY_ID[k]
            pos = places[k][0]
            rel = _r((pos[0] - ship_pos[0], pos[1] - ship_pos[1], pos[2] - ship_pos[2]))
            d = (rel[0] - view.eye[0], rel[1] - view.eye[1], rel[2] - view.eye[2])
            dist = _len(d)
            radius = b.radius + CLOUD_TOPS.get(b.id, 0.0)
            rpx = math.asin(min(1.0, radius / max(dist, radius))) * px_per_rad
            bound = radius
            if b.atmosphere is not None and _has_air(b):
                bound = max(bound, b.radius + CLOUD_TOPS.get(b.id, 0.0) + b.atmosphere.top)
            if b.rings is not None:
                bound = max(bound, b.rings.outer)
            scale = 1.0
            if math.isfinite(far) and dist + bound > far * SCALED_START:
                scale = far * SCALED_START / (dist + bound)
            out.append(BodyDraw(b, rel, dist, rpx, bound, scale))
        out.sort(key=lambda d: -d.dist)
        return out

    def draw_points(self, view: FrameView, plan: list[BodyDraw], places: dict, ship_pos) -> None:  # type: ignore[no-untyped-def]
        """Bodies too small to show a disc, as stars of their apparent magnitude (call after the sky)."""
        data = array("f")
        self.pointed = []
        for d in plan:
            b = d.body
            if d.radius_px >= DISC_FADE[1] or b.kind == "black hole":
                continue
            pos = places[b.id][0]
            to_body = (pos[0] - ship_pos[0], pos[1] - ship_pos[1], pos[2] - ship_pos[2])
            dist = _len(to_body)
            if dist <= 0:
                continue
            fade = 1.0 - _smooth(DISC_FADE[0], DISC_FADE[1], d.radius_px)
            if b.stellar:
                # A star too small to show its disc (a white dwarf, a neutron star): its absolute magnitude.
                if b.id == "sun" or b.abs_mag >= 30.0:
                    if b.id != "sun":
                        continue
                    mag = 4.83 + 5.0 * math.log10(max(dist, 1.0) / PARSEC * 0.1)
                else:
                    mag = b.abs_mag + 5.0 * math.log10(max(dist, 1.0) / PARSEC * 0.1)
                tint = stellar.blackbody_rgb(b.temperature) if b.temperature > 0 else (1.0, 1.0, 1.0)
                lum = 0.2126 * tint[0] + 0.7152 * tint[1] + 0.0722 * tint[2]
                tint = tuple(c / max(lum, 1e-6) for c in tint)
                f = astro.flux(mag) * (1.0 if b.id != "sun" else fade)
                data.extend((d.rel[0] - view.eye[0], d.rel[1] - view.eye[1], d.rel[2] - view.eye[2],
                             tint[0] * f, tint[1] * f, tint[2] * f))
                self.pointed.append(b.id)
                continue
            star, star_pos = self.illuminator(pos)
            if star is None:
                continue
            to_star = (pos[0] - star_pos[0], pos[1] - star_pos[1], pos[2] - star_pos[2])
            sun_dist = _len(to_star)
            if sun_dist <= 0:
                continue
            cos_a = -_dot(to_star, to_body) / (sun_dist * dist)
            alpha = math.acos(max(-1.0, min(1.0, cos_a)))
            # V(1,0) is for the Sun's light: another star's differs by its V luminosity.
            mag = apparent_magnitude(b, sun_dist, dist, alpha) + (star.abs_mag - 4.83 if star.id != "sun" else 0.0)
            tint = TINTS.get(b.id, (1.0, 1.0, 1.0))
            f = astro.flux(mag) * fade
            data.extend((d.rel[0] - view.eye[0], d.rel[1] - view.eye[1], d.rel[2] - view.eye[2],
                         tint[0] * f, tint[1] * f, tint[2] * f))
            self.pointed.append(b.id)
        if not data:
            return
        self.points_vbo.write(data.tobytes())
        ctx = self.ctx
        p = self.points_prog
        rot = list(view.view)
        rot[12] = rot[13] = rot[14] = 0.0
        set_uniform(p, "u_vp_rot", mathx.to_bytes(depth.gpu(ctx, mathx.mul(view.proj, tuple(rot)))))
        set_uniform(p, "u_beta", 0.0)
        set_uniform(p, "u_vdir", (1.0, 0.0, 0.0))
        px = 2.6 * max(1.0, view.size[1] / 1080.0)
        scale = sky.star_flux_scale(px)
        set_uniform(p, "u_flux_scale", scale)
        set_uniform(p, "u_px", px)
        set_uniform(p, "u_spread_ref", scale * float(astro.flux(3.0)))
        set_uniform(p, "u_energy_cap", scale * float(astro.flux(sky.BRIGHTEST_DRAWN)))
        ctx.disable(moderngl.DEPTH_TEST)
        ctx.enable(moderngl.PROGRAM_POINT_SIZE | moderngl.BLEND)
        ctx.blend_func = moderngl.ONE, moderngl.ONE
        self.points_vao.render(moderngl.POINTS, vertices=len(data) // 6)
        ctx.disable(moderngl.BLEND)
        ctx.enable(moderngl.DEPTH_TEST)
        self.r.draw_calls += 1

    def illuminator(self, pos) -> tuple[Body | None, tuple[float, float, float]]:  # type: ignore[no-untyped-def]
        """The star giving the most light at ``pos`` this frame (``plan`` lists them), and where it is.
        Bodies are lit by that one star; a binary's fainter star adds no light of its own to them."""
        best, best_pos, best_e = None, (0.0, 0.0, 0.0), -1.0
        for b, p in self._lights:
            r2 = (pos[0] - p[0]) ** 2 + (pos[1] - p[1]) ** 2 + (pos[2] - p[2]) ** 2
            e = b.luminosity / max(r2, 1.0)
            if e > best_e:
                best, best_pos, best_e = b, p, e
        return best, best_pos

    def _follow_atmosphere_setting(self) -> None:
        """Rebuild the body shader when the atmospheric-scattering setting changes its sample count."""
        steps = solshaders.ATMO_STEPS_BY_LEVEL.get(detail(self.r.config, "atmosphere"), solshaders.ATMO_STEPS)
        if steps == self.atmo_steps:
            return
        prog = self.ctx.program(vertex_shader=solshaders.BODY_VS, fragment_shader=solshaders.body_fs(steps))
        self.vao.release()
        self.prog.release()
        self.prog = prog
        self.vao = self.ctx.vertex_array(self.prog, [(self.quad, "2f", "in_pos")])
        self.atmo_steps = steps

    def draw_bodies(self, view: FrameView, plan: list[BodyDraw], places: dict, t: float, ship_pos,  # type: ignore[no-untyped-def]
                    flare: Any = None, session: Any = None) -> None:
        """The stars and every body with a disc, far to near (the Moon as terrain up close, when
        ``MoonView.prepare`` chose it this frame; black holes as the lensing pass, ``gfx.blackhole``)."""
        self._follow_atmosphere_setting()
        self.maps.quality = detail(self.r.config, "texture_quality")
        self.drawn = []
        self.terrain_drawn = False
        for d in plan:
            if d.body.kind == "black hole":
                continue  # after the rest: it bends the light of what is behind it
            if d.body.stellar:
                if d.body.kind == "neutron star":
                    if self.pulsar_beams:
                        self._pulsar(view, d, t)
                    continue  # the star itself is a point (``draw_points``)
                if d.radius_px < 0.25:
                    continue  # a point (``draw_points``)
                self._sun(view, d, t, flare if d.body.id == "sun" else None)
                self.drawn.append(d.body.id)
            elif d.body.id == self.moon.body and session is not None and self.moon.frame is not None:
                self.moon.draw(view, session, lambda drop, d=d: self._body(view, d, places, t, ship_pos, drop))
                self.drawn.append(d.body.id)
                self.terrain_drawn = True
            elif d.radius_px >= DISC_FADE[0]:
                if self._body(view, d, places, t, ship_pos):
                    self.drawn.append(d.body.id)
        holes = [d for d in plan if d.body.kind == "black hole"]
        if holes:
            self._black_holes(view, holes, t)

    def _black_holes(self, view: FrameView, holes: list[BodyDraw], t: float) -> None:
        from starbound_remastered.gfx.blackhole import ACCRETING, BlackHoleView, disk_normal

        if self.holes is None:
            self.holes = BlackHoleView(self.r)
        items = []
        for d in holes:
            disk = disk_normal(ephemeris.orientation(d.body, t)) if d.body.id in ACCRETING else None
            items.append((d.body, d.rel, disk))
        sky_cube = self.r.astro.front if self.r.astro is not None else None
        self.holes.draw(view, items, sky_cube)
        self.drawn.extend(self.holes.drawn)

    def _pulsar(self, view: FrameView, d: BodyDraw, t: float) -> None:
        """A pulsar's two beams along its magnetic axis, swept round by its spin. They are radio and gamma
        rays, invisible to the eye: an overlay, which the HUD labels as one (``pulsar_beams``)."""
        b = d.body
        axes = ephemeris.orientation(b, t)
        a = math.radians(PULSAR_MAGNETIC_INCLINATION)
        m = tuple(math.cos(a) * axes[2][i] + math.sin(a) * axes[0][i] for i in range(3))
        mr = _r(m)
        s = d.scale
        c = (view.eye[0] + (d.rel[0] - view.eye[0]) * s, view.eye[1] + (d.rel[1] - view.eye[1]) * s,
             view.eye[2] + (d.rel[2] - view.eye[2]) * s)
        length = d.dist * s * 0.35
        width = length * 0.04
        colour = linear((150, 200, 255))
        for sign in (1.0, -1.0):
            tip = (c[0] + mr[0] * length * sign, c[1] + mr[1] * length * sign, c[2] + mr[2] * length * sign)
            self.r.beam(c, tip, width, colour, 0.6, taper=True)
        self.drawn.append(b.id)

    def _sun(self, view: FrameView, d: BodyDraw, t: float, flare: Any) -> None:
        s = d.scale
        p = (view.eye[0] + (d.rel[0] - view.eye[0]) * s, view.eye[1] + (d.rel[1] - view.eye[1]) * s,
             view.eye[2] + (d.rel[2] - view.eye[2]) * s)
        b = d.body
        if b.id == "sun":
            self.r.star(p, SOLAR_RADIUS * s, "pale_yellow", "amber", 1, star_class="G", temperature=SOLAR_TEFF,
                        sim_time=t % 1.0e7, flare=flare)
            return
        cls = b.star_class if b.star_class in stellar.ACTIVITY else ("giant" if b.kind == "giant" else "G")
        if b.kind == "supergiant":
            cls = "supergiant"
        glow = "amber" if b.temperature < 4500 else "pale_yellow" if b.temperature < 7000 else "ice"
        self.r.star(p, b.radius * s, "white", glow, zlib.crc32(b.id.encode()) % 97, star_class=cls,
                    temperature=b.temperature, sim_time=t % 1.0e7)

    def _body(self, view: FrameView, d: BodyDraw, places: dict, t: float, ship_pos,  # type: ignore[no-untyped-def]
              surface_offset: float = 0.0) -> bool:
        b = d.body
        ctx = self.ctx
        scissor = self._scissor(view, d)
        if scissor is None:
            return False
        axes = ephemeris.orientation(b, t)  # rows: body x, y, z in the ecliptic
        top = CLOUD_TOPS.get(b.id, 0.0)
        a = b.radius + top
        c = b.polar_radius + top
        radii = (a, a, c)
        pos = places[b.id][0]
        # Eye - centre in float64, in the body frame, then scaled to the unit sphere.
        eye_e = _e(view.eye)
        rel_e = (ship_pos[0] + eye_e[0] - pos[0], ship_pos[1] + eye_e[1] - pos[1], ship_pos[2] + eye_e[2] - pos[2])
        o_body = tuple(_dot(axes[i], rel_e) for i in range(3))
        o_scaled = (o_body[0] / a, o_body[1] / a, o_body[2] / c)
        # Render -> body: body_i = axes_i · ecliptic = axes_i · (r.x, -r.z, r.y).
        m = [(row[0], row[2], -row[1]) for row in axes]  # each row acts on render vectors
        to_body = (m[0][0], m[1][0], m[2][0], m[0][1], m[1][1], m[2][1], m[0][2], m[1][2], m[2][2])  # column-major
        star, star_pos = self.illuminator(pos)
        sun_e = (star_pos[0] - pos[0], star_pos[1] - pos[1], star_pos[2] - pos[2])
        sun_dist = max(_len(sun_e), 1.0)
        sun_body = tuple(_dot(axes[i], sun_e) / sun_dist for i in range(3))
        sun_color = star_colour(star.temperature if star is not None else SOLAR_TEFF)
        lum = star.luminosity / SOLAR_LUMINOSITY if star is not None else 0.0
        irradiance = E_1AU * lum * (AU / sun_dist) ** 2 * self.exposure
        star_radius = star.radius if star is not None else SOLAR_RADIUS
        p = self.prog
        aspect = view.size[0] / max(1, view.size[1])
        tan = math.tan(view.fov / 2)
        uniforms: dict[str, Any] = {
            "u_vp": mathx.to_bytes(depth.gpu(ctx, view.view_proj)), "u_eye": view.eye, "u_right": view.right,
            "u_up": view.up, "u_forward": view.forward, "u_tan": (tan * aspect, tan),
            "u_reversed": 1 if depth.reversed_z(ctx) else 0, "u_depth_scale": d.scale,
            "u_to_body": array("f", to_body).tobytes(), "u_o": o_scaled, "u_radii": radii,
            "u_sun_dir": sun_body, "u_sun_ang": math.asin(min(1.0, star_radius / sun_dist)),
            "u_sun": tuple(ch * irradiance for ch in sun_color),
            "u_material": MATERIALS.get(b.material, 0), "u_albedo": b.geometric_albedo,
            "u_tint": TINTS.get(b.id, (1.0, 1.0, 1.0)), "u_time": float(t % 1.0e6),
            "u_px": view.size[1] * 0.5 / tan,
            "u_opacity": _smooth(DISC_FADE[0], DISC_FADE[1], d.radius_px), "u_surface_offset": surface_offset,
            "u_city": CITY_LIGHTS * self.exposure, "u_maps": 0, "u_glights": 0.0,
            "u_polar_light": AURORA.get(b.id, 0.0) * self.exposure ** 0.5,
            "u_flash": LIGHTNING.get(b.id, 0.0) * self.exposure ** 0.5,
        }
        air = b.atmosphere
        if air is not None and _has_air(b):
            uniforms.update({"u_has_air": 1, "u_air_top": (a + air.top) / a, "u_rayleigh": tuple(k * LIMB_HAZE.get(b.id, LIMB_HAZE.get(b.kind, 1.0)) for k in air.rayleigh),
                             "u_mie": air.mie, "u_mie_color": air.mie_color, "u_h_r": air.scale_height,
                             "u_h_m": air.mie_height, "u_mie_g": air.mie_g})
        else:
            uniforms["u_has_air"] = 0
        rings = b.rings
        if rings is not None:
            self._ring_texture(b).use(RING_UNIT)
            uniforms.update({"u_has_rings": 1, "u_ring_span": (rings.inner, rings.outer), "u_ring_tex": RING_UNIT,
                             "u_ring_color": rings.color,
                             "u_ring_blur": d.dist * tan * 2.0 / view.size[1]})
        else:
            uniforms["u_has_rings"] = 0
        feats = self.feature_cache.get(b.id, [])[:solshaders.MAX_FEATURES]
        uniforms["u_features"] = len(feats)
        if feats:
            fa = array("f")
            fb = array("f")
            for x, y, z, cr, k, kind in feats:
                fa.extend((x, y, z, cr))
                fb.extend((k, kind))
            fa.extend([0.0] * (4 * (solshaders.MAX_FEATURES - len(feats))))
            fb.extend([0.0] * (2 * (solshaders.MAX_FEATURES - len(feats))))
            uniforms["u_feat_a"] = fa.tobytes()
            uniforms["u_feat_b"] = fb.tobytes()
        earth = self.earth_texture() if b.id == "earth" else None
        (earth or self._blank).use(EARTH_UNIT)
        uniforms["u_earth"] = EARTH_UNIT
        if b.material in ("galaxy", "galaxy-gas"):
            uniforms.update(self._galaxy_maps(b, d))
        elif b.id in WORLDS:
            maps = self.maps.world(b.id, d.radius_px)
            maps.albedo.use(GALAXY_UNITS[0])
            maps.grad.use(GALAXY_UNITS[1])
            self._blank.use(GALAXY_UNITS[2])
            uniforms.update({"u_maps": 1, "u_gsize": float(maps.size), "u_gmap": GALAXY_UNITS[0],
                             "u_ggrad": GALAXY_UNITS[1], "u_gcloud": GALAXY_UNITS[2]})
        else:
            for unit in GALAXY_UNITS:
                self._blank.use(unit)
            uniforms.update({"u_gmap": GALAXY_UNITS[0], "u_ggrad": GALAXY_UNITS[1], "u_gcloud": GALAXY_UNITS[2]})
        occ = array("f")
        count = 0
        # Eclipses: every body of its family whose shadow touches this one now (``sim.sol.system``).
        for other in shadow_casters(b.id, places, star_pos, star_radius, solshaders.MAX_OCCLUDERS):
            op = places[other][0]
            orel = (op[0] - pos[0], op[1] - pos[1], op[2] - pos[2])
            occ.extend((*(_dot(axes[i], orel) for i in range(3)), BY_ID[other].radius))
            count += 1
        occ.extend([0.0] * (4 * (solshaders.MAX_OCCLUDERS - count)))
        uniforms["u_occluders"] = count
        uniforms["u_occ"] = occ.tobytes()
        uniforms["u_noise3d"] = NOISE3D_UNIT
        for name, value in uniforms.items():
            set_uniform(p, name, value)
        reversed_z = depth.reversed_z(ctx)
        ctx.enable(moderngl.BLEND | moderngl.DEPTH_TEST)
        ctx.disable(moderngl.CULL_FACE)
        ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
        ctx.depth_func = ">=" if reversed_z else "<="
        ctx.scissor = scissor
        self.vao.render(moderngl.TRIANGLE_STRIP, vertices=4)
        ctx.scissor = None
        ctx.depth_func = ">" if reversed_z else "<"
        ctx.disable(moderngl.BLEND)
        ctx.enable(moderngl.CULL_FACE)
        self.r.draw_calls += 1
        return True

    def _galaxy_maps(self, b: Body, d: BodyDraw) -> dict[str, Any]:
        """A galaxy world's maps from the renderer's atlas (the galaxy view's bakes), bound for the disc."""
        from starbound_remastered.sim.planet import system as gsys
        from starbound_remastered.sim.planet.params import planet_params

        mover = gsys.movers(b.id)
        profile = getattr(getattr(mover, "body", None), "profile", None) if mover is not None else None
        if profile is None:
            return {"u_material": 0}
        params = planet_params(profile, mover.seed)  # type: ignore[union-attr]
        maps = self.r.planet_maps.get(params, mover.seed, params["atmo_strength"] <= 0.0, d.radius_px)  # type: ignore[union-attr]
        maps.albedo.use(GALAXY_UNITS[0])
        maps.grad.use(GALAXY_UNITS[1])
        (maps.clouds or self._blank).use(GALAXY_UNITS[2])
        return {"u_material": 7, "u_gmap": GALAXY_UNITS[0], "u_ggrad": GALAXY_UNITS[1], "u_gcloud": GALAXY_UNITS[2],
                "u_gsize": float(maps.size), "u_gclouds": 1 if maps.clouds is not None else 0,
                "u_glava": 0.03 * E_1AU * self.exposure, "u_albedo": 1.0, "u_tint": (1.0, 1.0, 1.0),
                "u_glights": CITY_LIGHTS * self.exposure if mover.lights else 0.0,  # type: ignore[union-attr]
                "u_glights_seed": float(mover.seed % 1000)}  # type: ignore[union-attr]

    def _scissor(self, view: FrameView, d: BodyDraw) -> tuple[int, int, int, int] | None:
        """The screen rectangle a body (with its air and rings) can cover, or None when off screen."""
        w, h = view.size
        rel = (d.rel[0] - view.eye[0], d.rel[1] - view.eye[1], d.rel[2] - view.eye[2])
        dist = d.dist
        if dist <= d.bound * 1.05:
            return (0, 0, w, h)
        ang = math.asin(min(1.0, d.bound / dist))
        z = _dot(rel, view.forward)
        cos_off = z / dist
        half_diag = math.atan(math.tan(view.fov / 2) * math.hypot(w / max(1, h), 1.0))
        if math.acos(max(-1.0, min(1.0, cos_off))) > half_diag + ang:
            return None
        if cos_off < 0.2 or ang > 0.6:
            return (0, 0, w, h)
        tan = math.tan(view.fov / 2)
        x = _dot(rel, view.right) / z / tan * h * 0.5 + w * 0.5
        y = _dot(rel, view.up) / z / tan * h * 0.5 + h * 0.5
        rad = math.tan(ang) / tan * h * 0.5 / (cos_off * cos_off) + 3.0
        x0, y0 = max(0, int(x - rad)), max(0, int(y - rad))
        x1, y1 = min(w, int(x + rad) + 1), min(h, int(y + rad) + 1)
        if x1 <= x0 or y1 <= y0:
            return None
        return (x0, y0, x1 - x0, y1 - y0)

    # The ship ---------------------------------------------------------------------------------------------
    def draw_field(self, scene: Any, view: FrameView, places: dict, ship_pos, t: float) -> None:  # type: ignore[no-untyped-def]
        """The asteroid field the ship is near (``SolSession.rock_field``): its live rocks, tumbling, each
        coloured by its make-up like the galaxy's (``gfx.space.rock_tint``)."""
        session = scene.world.sol
        fs = session.rock_field
        if fs is None or fs.field_id not in places:
            return
        from starbound_remastered.gfx.space import rock_tint
        from starbound_remastered.sim.sol.belts import YIELD_RADIUS_MAX

        c = places[fs.field_id][0]
        base = _r((c[0] - ship_pos[0], c[1] - ship_pos[1], c[2] - ship_pos[2]))
        rocks = fs.rocks
        tints = self._rock_tints
        far = view.far if math.isfinite(view.far) else math.inf
        for i in fs.index.tolist():
            o = rocks.offsets[i]
            p = (base[0] + float(o[0]), base[1] + float(o[2]), base[2] - float(o[1]))
            radius = float(rocks.radii[i])
            if (p[0] - view.eye[0]) ** 2 + (p[1] - view.eye[1]) ** 2 + (p[2] - view.eye[2]) ** 2 > far * far:
                continue
            seed = rocks.seeds[i]
            tint = tints.get(seed)
            if tint is None:
                tint = tints[seed] = rock_tint(seed, min(radius, YIELD_RADIUS_MAX), rocks.temperature)
            self.r.rock(p, radius, float(rocks.tilt[i] + rocks.spin[i] * t), float(rocks.tilt[i]) * 0.7, seed, tint)
        self._draw_company(scene, fs, base, t)

    def _draw_company(self, scene: Any, fs: Any, base: tuple, t: float) -> None:  # type: ignore[no-untyped-def]
        """The miner update: the Vanecroft depot beside the field, and the player's rigs on its rocks."""
        from starbound_remastered.sim.sol import belts

        r = self.r
        amber = linear(meshes.STATION_TRIMS["mining_depot"])
        depot = belts.depot_for(fs.field_id)
        o = depot.offset
        p = (base[0] + o[0], base[1] + o[2], base[2] - o[1])
        size = belts.DEPOT_RADIUS / 0.6
        spin = (depot.seed % 628) / 100.0 + t * 0.004
        r.model(r.model_mesh(("station", "mining_depot"), lambda: meshes.station("mining_depot")),
                _upright(p, (0.0, 1.0, 0.0), size, spin), emissive=amber, emissive_gain=2.5, wear=0.4)
        if int(scene.time * 1.2) % 2 == 0:
            r.glow((p[0], p[1] + size * 1.02, p[2]), size * 0.05, amber, 3.0)
        index = belts.rock_index(fs.field_id)
        rocks = fs.rocks
        session = scene.world.sol
        for rig in scene.world.rigs.rigs:
            if rig.place != session.system or rig.field_id != fs.field_id:
                continue
            i = index.get(rig.rock_id)
            if i is None:
                continue
            ro = rocks.offsets[i]
            radius = float(rocks.radii[i])
            h = rig.rock_seed
            up = _r((math.cos(h % 628 / 100.0), math.sin(h % 628 / 100.0), 0.6))
            n = math.sqrt(sum(a * a for a in up))
            up = (up[0] / n, up[1] / n, up[2] / n)
            centre = (base[0] + float(ro[0]), base[1] + float(ro[2]), base[2] - float(ro[1]))
            foot = (centre[0] + up[0] * radius * 0.85, centre[1] + up[1] * radius * 0.85, centre[2] + up[2] * radius * 0.85)
            rig_size = max(6.0, radius * 0.8)
            r.model(r.model_mesh("mining_rig", meshes.mining_rig), _upright(foot, up, rig_size, h % 100 / 16.0),
                    emissive=amber, emissive_gain=2.0, wear=0.3)
            if int(scene.time * 1.5 + h % 7) % 2 == 0:
                q = (foot[0] + up[0] * rig_size * 0.66, foot[1] + up[1] * rig_size * 0.66, foot[2] + up[2] * rig_size * 0.66)
                r.glow(q, rig_size * 0.12, amber, 3.0)

    def draw_laser(self, scene: Any, model: mathx.Mat4) -> None:
        """The mining laser from the chin turret to the rock it cuts (or its full reach)."""
        session = scene.world.sol
        laser = scene.world.laser
        if not laser.firing or session.laser_end is None:
            return
        from starbound_remastered.sim.sol.session import LASER_NOSE

        origin, _ = session.laser_origin()
        length = math.dist(origin, session.laser_end)
        start = mathx.transform(model, meshes.MINING_EMITTER)[:3]
        end = mathx.transform(model, (LASER_NOSE + length, 0.0, 0.0))[:3]
        self.r.mining_beam(start, end, 1.0, 0.0, session.laser_rock >= 0, scene.time, linear("teal"), linear("orange"),
                           linear("maroon"))

    def draw_ship(self, scene: Any, view: FrameView, q: Quat, alpha: float) -> mathx.Mat4:
        """The player's ship at the origin, its engines, thrusters and lights."""
        r = self.r
        session = scene.world.sol
        ship = session.ship
        model = ship_matrix((0.0, 0.0, 0.0), q)
        main = max(0.0, ship.main_level)
        flash = scene.hull_flash * 1.5 if getattr(scene, "hull_flash", 0.0) > 0 else 0.0
        if not getattr(scene, "cockpit", False) or session.eva is not None:
            r.model(r.player_ship(), model, emissive=linear((110, 210, 255)),
                    emissive_gain=0.35 + main * 2.2, wear=0.12, flash=flash, flash_color=linear("red"))
        if session.gear_level > 0.0:
            for mesh, matrix in gear_parts(r, session, model):
                r.model(mesh, matrix, wear=0.25)
        time = scene.time
        flick = 0.85 + 0.15 * math.sin(time * 53.0)
        core, outer = linear((170, 230, 255)), linear((70, 120, 255))
        nozzles = [(n, 1.0) for n in meshes.NOZZLES] + [(meshes.CORE_NOZZLE, 0.7)]
        for (nx, ny, nz), size in nozzles:
            base = mathx.transform(model, (nx, ny, nz))[:3]
            r.glow(base, 1.6 * size, core, 0.5 + 2.0 * main)
        if main > 0.02:
            length = (6.0 + 11.0 * main) * flick
            for (nx, ny, nz), size in nozzles:
                base = mathx.transform(model, (nx, ny, nz))[:3]
                tip = mathx.transform(model, (nx - length * size, ny, nz))[:3]
                mid = mathx.transform(model, (nx - length * size * 0.45, ny, nz))[:3]
                r.beam(base, tip, 2.8 * size, outer, 1.2 * main, taper=True)
                r.beam(base, mid, 1.4 * size, core, 3.0 * main, taper=True)
                r.glow(base, 2.4 * size * flick, core, 2.2 * main)
        # Reverse thrusters (nose) when the main level is negative.
        if ship.main_level < -0.02:
            back = -ship.main_level
            for z in (2.5, -2.5):
                a0 = mathx.transform(model, (8.5, 0.2, z))[:3]
                a1 = mathx.transform(model, (8.5 + 4.0 * back * flick, 0.2, z))[:3]
                r.beam(a0, a1, 1.2, linear("ice", 0.8), 1.6 * back, taper=True)
                r.glow(a0, 1.4 * flick, linear("pale_yellow"), 1.8 * back)
        # Reaction control: translation and attitude puffs from the four ports, along their outward axes.
        fwd, left, up = ship.rcs_levels
        roll, pitch, yaw = ship.torque_levels
        ports = meshes.RCS_PORTS
        # Ports 0/2 face starboard (+Z mesh = right), 1/3 port. Left translation fires the starboard ports;
        # a yaw to the left fires the nose's starboard port and the tail's port one.
        fire = [0.0, 0.0, 0.0, 0.0]
        fire[0] += max(0.0, left) + max(0.0, yaw)
        fire[2] += max(0.0, left) + max(0.0, -yaw)
        fire[1] += max(0.0, -left) + max(0.0, -yaw)
        fire[3] += max(0.0, -left) + max(0.0, yaw)
        vertical = abs(up) + abs(pitch) + abs(roll) + abs(fwd) * 0.5
        for i, ((px, py, pz), (dx, dy, dz)) in enumerate(ports):
            level = min(1.0, fire[i] + vertical * 0.5)
            if level <= 0.03:
                continue
            puff = 0.7 + 0.3 * math.sin(time * 71.0 + i * 1.7)
            if fire[i] < 0.03:
                # Vertical and roll firings: the same ports, puffing up or down.
                sgn = -1.0 if (up + (pitch if i < 2 else -pitch) + (roll if i % 2 == 0 else -roll)) > 0 else 1.0
                dx, dy, dz = 0.0, sgn, 0.0
            a0 = mathx.transform(model, (px, py, pz))[:3]
            a1 = mathx.transform(model, (px + dx * 2.2 * puff, py + dy * 2.2 * puff, pz + dz * 2.2 * puff))[:3]
            r.beam(a0, a1, 0.9, linear("ice", 0.8), 1.4 * level * puff, taper=True)
            r.glow(a0, 0.6, linear("white"), 1.5 * level)
        blink = (time % 1.2) < 0.85
        strobe_t = time % 1.6
        strobe = strobe_t < 0.06 or 0.18 < strobe_t < 0.24
        for name, (pos, colour) in meshes.NAV_LIGHTS.items():
            on = strobe if name.startswith("fin") else blink
            if on:
                w = mathx.transform(model, pos)[:3]
                # Small lamps: from close by (on foot beside the ship) they stay points, not suns.
                near = min(1.0, max(0.15, math.dist(w, view.eye) / 40.0))
                r.glow(w, (1.1 if name.startswith("fin") else 0.9) * near, linear(colour),
                       (4.0 if name.startswith("fin") else 3.0) * (0.4 + 0.6 * near))
        if session.jump_charge is not None:
            from starbound_remastered.sim.sol.session import JUMP_CHARGE

            k = min(1.0, session.jump_charge / JUMP_CHARGE)
            r.shockwave((0.0, 0.0, 0.0), 20 - 12 * k, linear("cyan"), 1.5 + 3 * k)
            for i in range(12):
                a = time * 3 + i * math.pi / 6
                rr = 26 * (1 - k) + 6
                r.glow((math.cos(a) * rr, math.sin(a * 2) * 3, math.sin(a) * rr), 1.5, linear("ice"), 2.0 * k + 0.4)
        return model


GEAR_STRUT = 0.17  # m, strut radius
GEAR_PAD = (0.6, 0.14)  # pad radius and thickness


def _leg_mesh() -> meshes.MeshData:
    return meshes.cylinder(GEAR_STRUT, 1.0, 10, linear((150, 155, 160)), meshes.DARK_METAL)


def _pad_mesh() -> meshes.MeshData:
    return meshes.cylinder(GEAR_PAD[0], GEAR_PAD[1], 16, linear((175, 170, 160)), meshes.DARK_METAL, r2=GEAR_PAD[0] * 0.8)


def gear_parts(r: Renderer, session: Any, model: mathx.Mat4) -> list[tuple[Any, mathx.Mat4]]:
    """The landing legs at their deployment and strut compression, for drawing and shadows: a telescoping
    strut from each attachment to its pad, and the pad."""
    from starbound_remastered.sim.sol.landing import GEAR, body_to_mesh, pad_offsets

    level = session.gear_level
    if level <= 0.0:
        return []
    comp = session.contact.compression if session.contact is not None else (0.0, 0.0, 0.0, 0.0)
    leg = r.model_mesh("gear-leg", _leg_mesh)
    pad = r.model_mesh("gear-pad", _pad_mesh)
    attach = {name: a for name, a, _ in GEAR}
    out = []
    for i, (name, pad_body) in enumerate(pad_offsets(level)):
        squeeze = comp[i] if i < len(comp) else 0.0
        pb = (pad_body[0], pad_body[1], pad_body[2] + squeeze)
        a = body_to_mesh(attach[name])
        p = body_to_mesh(pb)
        d = (p[0] - a[0], p[1] - a[1], p[2] - a[2])
        length = math.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2)
        if length < 0.05:
            continue
        x = (d[0] / length, d[1] / length, d[2] / length)
        helper = (0.0, 0.0, 1.0) if abs(x[2]) < 0.9 else (1.0, 0.0, 0.0)
        y = mathx.normalize(mathx.cross(helper, x))
        z = mathx.cross(x, y)
        m_leg = (d[0], d[1], d[2], 0.0, y[0], y[1], y[2], 0.0, z[0], z[1], z[2], 0.0, a[0], a[1], a[2], 1.0)
        out.append((leg, mathx.mul(model, m_leg)))
        # The pad: its axis along the ship's up (mesh +Y), resting on the pad point.
        m_pad = (0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, p[0], p[1] - 0.02, p[2], 1.0)
        out.append((pad, mathx.mul(model, m_pad)))
    return out


def draw_astronaut(r: Renderer, parts: list, helmet_view: bool, lamp_on: bool, lamp_pos) -> None:  # type: ignore[no-untyped-def]
    """The suit (``gfx.astronaut``): its parts, the visor lamp's glow. From inside the helmet the head and
    helmet are left out."""
    from starbound_remastered.gfx import humanoid

    for name, matrix in parts:
        if helmet_view and name in ("head", "neck"):
            continue
        mesh = r.model_mesh(("human", name), lambda n=name: humanoid.build_part(n))
        r.model(mesh, matrix, emissive=linear((255, 170, 60)), emissive_gain=1.6 if lamp_on else 0.4, wear=0.12)
    if lamp_on and lamp_pos is not None and not helmet_view:
        r.glow(lamp_pos, 0.3, linear("pale_yellow"), 2.5)


#: The angle between the Vela pulsar's magnetic and spin axes, from its radio polarisation (~70°; Johnston et
#: al. 2005 give the spin axis, Radhakrishnan & Cooke the magnetic geometry).
PULSAR_MAGNETIC_INCLINATION = 70.0


def _has_air(b: Body) -> bool:
    air = b.atmosphere
    return air is not None and (max(air.rayleigh) > 0.0 or air.mie > 0.0) and air.scale_height > 1.0


def _smooth(e0: float, e1: float, x: float) -> float:
    k = max(0.0, min(1.0, (x - e0) / (e1 - e0)))
    return k * k * (3.0 - 2.0 * k)


_STAR_RGB: dict[int, tuple[float, float, float]] = {}


def star_colour(temperature: float) -> tuple[float, float, float]:
    """A star's light colour (its blackbody's), normalised to luminance 1."""
    key = int(round(temperature / 25.0))
    c = _STAR_RGB.get(key)
    if c is None:
        rgb = stellar.blackbody_rgb(max(1000.0, key * 25.0))
        lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
        c = _STAR_RGB[key] = (rgb[0] / lum, rgb[1] / lum, rgb[2] / lum)
    return c


def _sun_colour() -> tuple[float, float, float]:
    """Sunlight's colour, normalised to luminance 1."""
    return star_colour(SOLAR_TEFF)


def sunlight(sunlit: float, temperature: float = SOLAR_TEFF, level: float = 1.0) -> tuple[float, float, float]:
    """The light on the ship (renderer units), after exposure: the 1 AU level times the visible share of
    the star's disc (``level``: the starlight's share of the 1 AU sunlight the exposure was set for)."""
    c = star_colour(temperature)
    k = E_1AU * sunlit * level
    return (c[0] * k, c[1] * k, c[2] * k)
