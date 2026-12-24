"""The 3D flight renderer: reads the original simulation's state and draws it with ModernGL.

It never changes the simulation. One call per frame (:meth:`SpaceRenderer.draw_flight`) draws:

1. backdrop: direction-only nebula and starfield (they turn with the camera but never move with it)
2. opaque, depth-tested: stars, planets and moons (with the original planet art), stations, asteroids
   (instanced), the player's ship and hostiles (voxel rebuilds of their sprites), derelicts, beacons,
   salvage pods
3. blended, depth-tested without depth writes: orbit lines, planetary rings, gas clouds
4. additive: engine flames, the mining beam, cannon bolts, sparks, ore, coronas, beacon lights, dust

Camera-relative rendering: the galaxy spans hundreds of thousands of units, which 32-bit floats on the
GPU cannot place precisely, so every position is made relative to the camera focus on the CPU
(Python floats are 64-bit) before it is uploaded.
"""

from __future__ import annotations

import logging
import math
import struct
from array import array
from collections import OrderedDict
from typing import Any, Callable

import moderngl
import pygame

from starbound_horizons.core.rng import rng_for
from starbound_horizons.render.palette import PALETTE, lerp_color
from starbound_horizons.render.planet_art import _RIM_COLORS, make_world_textures
from starbound_horizons.render.sprites import (
    make_beacon_sprite,
    make_derelict_sprite,
    make_gas_pocket_sprite,
    make_hostile_sprite,
    make_ship_sprite,
)
from starbound_horizons.sim.missions import RESCUE_SECONDS
from starbound_horizons.sim.universe.planets import rogue_planet_profile
from starbound_horizons.sim.universe.starsystem import Station

from remastered import mathx
from remastered.camera3d import FrameView
from remastered.gfx import meshes, shaders
from remastered.settings import RemasterSettings

log = logging.getLogger(__name__)

ROCK_VARIANTS = 8
MAX_FX_QUADS = 16384
STAR_COUNT = 2600
DUST_CELL = 420.0
TEXTURE_BUDGET_PER_FRAME = 2  # new planet textures generated per frame (the rest wait a frame)
SHIP_RIM = (0.10, 0.26, 0.30)  # a cool rim keeps ships readable against bright scenery
DEFAULT_LIGHT = mathx.normalize((-0.6, 0.75, -0.6))  # the sprites' upper-left light, in deep space


def c3(name_or_rgb: Any, factor: float = 1.0) -> tuple[float, float, float]:
    rgb = PALETTE[name_or_rgb] if isinstance(name_or_rgb, str) else name_or_rgb
    return (rgb[0] / 255 * factor, rgb[1] / 255 * factor, rgb[2] / 255 * factor)


def set_uniform(prog: moderngl.Program, name: str, value: Any) -> None:
    """Set a uniform if the compiled program kept it (drivers drop unused ones)."""
    member = prog.get(name, None)
    if member is None:
        return
    if isinstance(value, (bytes, bytearray)):
        member.write(value)
    else:
        member.value = value


class LRU(OrderedDict):
    def __init__(self, limit: int, on_evict: Callable[[Any], None] | None = None) -> None:
        super().__init__()
        self.limit = limit
        self.on_evict = on_evict

    def fetch(self, key: Any, build: Callable[[], Any]) -> Any:
        if key in self:
            self.move_to_end(key)
            return self[key]
        value = build()
        self[key] = value
        while len(self) > self.limit:
            _, old = self.popitem(last=False)
            if self.on_evict is not None:
                self.on_evict(old)
        return value


class GpuMesh:
    """An indexed mesh on the GPU with a VAO for one program."""

    def __init__(self, ctx: moderngl.Context, prog: moderngl.Program, data: meshes.MeshData) -> None:
        self.vbo = ctx.buffer(array("f", data.vertices).tobytes())
        self.ibo = ctx.buffer(array("I", data.indices).tobytes())
        self.vao = ctx.vertex_array(prog, [vertex_layout(prog, self.vbo)], index_buffer=self.ibo,
                                    index_element_size=4)
        self.count = len(data.indices)

    def render(self) -> None:
        self.vao.render(moderngl.TRIANGLES, vertices=self.count)

    def release(self) -> None:
        self.vao.release()
        self.vbo.release()
        self.ibo.release()


def vertex_layout(prog: moderngl.Program, vbo: moderngl.Buffer) -> tuple:
    """``position normal colour`` layout, padding over attributes the program does not use."""
    fmt, names = [], []
    for name in meshes.LIT_ATTRS:
        if prog.get(name, None) is not None:
            fmt.append("3f")
            names.append(name)
        else:
            fmt.append("12x")
    return (vbo, " ".join(fmt), *names)


def surface_texture(ctx: moderngl.Context, surface: pygame.Surface, smooth: bool) -> moderngl.Texture:
    """Upload a pygame surface; texture row 0 is the image's top row (shaders sample with v down)."""
    data = pygame.image.tobytes(surface, "RGBA")
    tex = ctx.texture(surface.get_size(), 4, data)
    f = moderngl.LINEAR if smooth else moderngl.NEAREST
    tex.filter = (f, f)
    tex.repeat_x = tex.repeat_y = False
    return tex


class FxBatch:
    """Camera-facing additive quads, rebuilt every frame and drawn in one call."""

    def __init__(self, view: FrameView) -> None:
        self.data = array("f")
        self.right = view.right
        self.up = view.up
        self.eye = view.eye
        self.quads = 0

    def glow(self, p: tuple[float, float, float], size: float, color: tuple[float, float, float],
             alpha: float = 1.0, shape: float = 0.0) -> None:
        if self.quads >= MAX_FX_QUADS:
            return
        rx, ry, rz = self.right[0] * size, self.right[1] * size, self.right[2] * size
        ux, uy, uz = self.up[0] * size, self.up[1] * size, self.up[2] * size
        x, y, z = p
        r, g, b = color
        self.data.extend((x - rx - ux, y - ry - uy, z - rz - uz, 0.0, 0.0, r, g, b, alpha, shape,
                          x + rx - ux, y + ry - uy, z + rz - uz, 1.0, 0.0, r, g, b, alpha, shape,
                          x + rx + ux, y + ry + uy, z + rz + uz, 1.0, 1.0, r, g, b, alpha, shape,
                          x - rx + ux, y - ry + uy, z - rz + uz, 0.0, 1.0, r, g, b, alpha, shape))
        self.quads += 1

    def beam(self, a: tuple[float, float, float], b: tuple[float, float, float], width: float,
             color: tuple[float, float, float], alpha: float = 1.0) -> None:
        if self.quads >= MAX_FX_QUADS:
            return
        d = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
        mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2)
        to_eye = (self.eye[0] - mid[0], self.eye[1] - mid[1], self.eye[2] - mid[2])
        side = mathx.normalize(mathx.cross(d, to_eye))
        if side == (0.0, 0.0, 0.0):
            return
        sx, sy, sz = side[0] * width, side[1] * width, side[2] * width
        r, g, bl = color
        self.data.extend((a[0] - sx, a[1] - sy, a[2] - sz, 0.0, 0.0, r, g, bl, alpha, 1.0,
                          b[0] - sx, b[1] - sy, b[2] - sz, 1.0, 0.0, r, g, bl, alpha, 1.0,
                          b[0] + sx, b[1] + sy, b[2] + sz, 1.0, 1.0, r, g, bl, alpha, 1.0,
                          a[0] + sx, a[1] + sy, a[2] + sz, 0.0, 1.0, r, g, bl, alpha, 1.0))
        self.quads += 1


class SpaceRenderer:
    """Owns every GPU resource of the 3D view. Recreated whenever the GL context is."""

    def __init__(self, ctx: moderngl.Context, settings: RemasterSettings) -> None:
        self.ctx = ctx
        self.settings = settings
        self.draw_calls = 0
        self.triangles = 0
        self.time = 0.0
        self._released = False
        self.lit = ctx.program(vertex_shader=shaders.LIT_VS, fragment_shader=shaders.LIT_FS)
        self.rock_prog = ctx.program(vertex_shader=shaders.ROCK_VS, fragment_shader=shaders.ROCK_FS)
        self.planet_prog = ctx.program(vertex_shader=shaders.LIT_VS, fragment_shader=shaders.PLANET_FS)
        self.star_prog = ctx.program(vertex_shader=shaders.LIT_VS, fragment_shader=shaders.STAR_FS)
        self.sprite_prog = ctx.program(vertex_shader=shaders.SPRITE_VS, fragment_shader=shaders.SPRITE_FS)
        self.fx_prog = ctx.program(vertex_shader=shaders.FX_VS, fragment_shader=shaders.FX_FS)
        self.ring_prog = ctx.program(vertex_shader=shaders.RING_VS, fragment_shader=shaders.RING_FS)
        self.sky_prog = ctx.program(vertex_shader=shaders.SKY_VS, fragment_shader=shaders.SKY_FS)
        self.nebula_prog = ctx.program(vertex_shader=shaders.FULLSCREEN_VS, fragment_shader=shaders.NEBULA_FS)
        self.programs = [self.lit, self.rock_prog, self.planet_prog, self.star_prog, self.sprite_prog,
                         self.fx_prog, self.ring_prog, self.sky_prog, self.nebula_prog]

        self.sphere = GpuMesh(ctx, self.lit, meshes.uv_sphere(40, 20))
        self.planet_sphere = GpuMesh(ctx, self.planet_prog, meshes.uv_sphere(48, 24))
        self.star_sphere = GpuMesh(ctx, self.star_prog, meshes.uv_sphere(40, 20))
        self.cube = GpuMesh(ctx, self.lit, meshes.cube_mesh())
        self.station_meshes: dict[str, GpuMesh] = {}
        self.voxels: LRU = LRU(96, on_evict=lambda m: m.release())
        self.textures: LRU = LRU(192, on_evict=lambda t: [x.release() for x in t if x is not None])
        self.sprite_textures: LRU = LRU(96, on_evict=lambda t: t[0].release())
        self.tones: dict[tuple[int, int], tuple[float, float, float]] = {}
        self.flat_colors: dict[tuple[int, int], tuple[float, float, float]] = {}

        # Rocks: one mesh per variant, instanced.
        self.rock_vbos = []
        self.rock_inst = ctx.buffer(reserve=4 * 12 * 4096, dynamic=True)
        for v in range(ROCK_VARIANTS):
            data = meshes.rock_mesh(v)
            vbo = ctx.buffer(array("f", data.vertices).tobytes())
            ibo = ctx.buffer(array("I", data.indices).tobytes())
            vao = ctx.vertex_array(self.rock_prog, [
                (vbo, "3f 12x 3f", "in_pos", "in_color"),
                (self.rock_inst, "3f 1f 1f 1f 3f 3f/i", "i_offset", "i_scale", "i_yaw", "i_tilt", "i_color",
                 "i_light"),
            ], index_buffer=ibo, index_element_size=4)
            self.rock_vbos.append((vbo, ibo, vao, len(data.indices)))

        # Effects: a dynamic vertex buffer and a fixed quad index pattern.
        self.fx_vbo = ctx.buffer(reserve=MAX_FX_QUADS * 4 * 10 * 4, dynamic=True)
        quad_idx = array("I")
        for q in range(MAX_FX_QUADS):
            b = q * 4
            quad_idx.extend((b, b + 1, b + 2, b, b + 2, b + 3))
        self.fx_ibo = ctx.buffer(quad_idx.tobytes())
        self.fx_vao = ctx.vertex_array(self.fx_prog, [(self.fx_vbo, "3f 2f 4f 1f", "in_pos", "in_uv", "in_color",
                                                        "in_shape")], index_buffer=self.fx_ibo,
                                       index_element_size=4)

        # Sprites on quads (gas clouds).
        self.sprite_vbo = ctx.buffer(reserve=4 * 5 * 4, dynamic=True)
        self.sprite_ibo = ctx.buffer(array("I", (0, 1, 2, 0, 2, 3)).tobytes())
        self.sprite_vao = ctx.vertex_array(self.sprite_prog, [(self.sprite_vbo, "3f 2f", "in_pos", "in_uv")],
                                           index_buffer=self.sprite_ibo, index_element_size=4)

        # Rings (orbits, planetary rings, effects).
        self.ring_vbo = ctx.buffer(array("f", meshes.ring_strip(160)).tobytes())
        self.ring_vao = ctx.vertex_array(self.ring_prog, [(self.ring_vbo, "2f", "in_angle_side")])
        self.ring_vertices = 161 * 2

        # Starfield.
        stars = array("f")
        rng = rng_for(0x5EED5, 1)
        tints = [c3("white"), c3("silver"), c3("ice"), c3("pale_yellow"), c3("sky"), c3("gold")]
        for d in meshes.fibonacci_directions(STAR_COUNT):
            bright = rng.random() ** 2.2
            tint = tints[rng.randrange(len(tints))]
            k = 0.25 + 0.75 * bright
            stars.extend((*d, tint[0] * k, tint[1] * k, tint[2] * k, 1.0 + 2.2 * bright))
        self.star_vbo = ctx.buffer(stars.tobytes())
        self.star_vao = ctx.vertex_array(self.sky_prog, [(self.star_vbo, "3f 3f 1f", "in_dir", "in_color", "in_size")])
        self.nebula_vao = ctx.vertex_array(self.nebula_prog, [])
        self.ship_mesh: GpuMesh | None = None
        self._dust: dict[tuple[int, int], list[tuple[float, float, float, float]]] = {}
        self._pending_rings: list[tuple] = []
        self._texture_budget = TEXTURE_BUDGET_PER_FRAME
        self.extras: list[Any] = []  # helpers sharing this context (the surface painter); released with it
        self._surface_painter: Any = None

    # Lifetime ------------------------------------------------------------------------------------------
    def release(self) -> None:
        if self._released:
            return
        self._released = True
        for extra in self.extras:
            extra.release()
        self.extras = []
        for cache in (self.voxels, self.textures, self.sprite_textures):
            while cache:
                _, value = cache.popitem(last=False)
                cache.on_evict(value)  # type: ignore[misc]
        for m in [self.sphere, self.planet_sphere, self.star_sphere, self.cube, *self.station_meshes.values()]:
            m.release()
        if self.ship_mesh is not None:
            self.ship_mesh.release()
        for vbo, ibo, vao, _ in self.rock_vbos:
            vao.release()
            vbo.release()
            ibo.release()
        for obj in (self.rock_inst, self.fx_vao, self.fx_vbo, self.fx_ibo, self.sprite_vao, self.sprite_vbo,
                    self.sprite_ibo, self.ring_vao, self.ring_vbo, self.star_vao, self.star_vbo, self.nebula_vao,
                    *self.programs):
            obj.release()

    @property
    def surface_painter(self) -> Any:
        if self._surface_painter is None:
            from remastered.gfx.surface_view import SurfacePainter

            self._surface_painter = SurfacePainter(self)
        return self._surface_painter

    # Helpers ---------------------------------------------------------------------------------------------
    def _common(self, prog: moderngl.Program, view: FrameView) -> None:
        set_uniform(prog, "u_vp", mathx.to_bytes(view.view_proj))
        set_uniform(prog, "u_eye", view.eye)

    def _lit_draw(self, prog: moderngl.Program, mesh: GpuMesh, model: mathx.Mat4, light: tuple, light_color: tuple,
                  rim: tuple = (0.0, 0.0, 0.0), emissive: tuple = (0.0, 0.0, 0.0), ambient: tuple = (0.16, 0.16, 0.22),
                  flat: bool = False) -> None:
        set_uniform(prog, "u_model", mathx.to_bytes(model))
        set_uniform(prog, "u_light", light)
        set_uniform(prog, "u_light_color", light_color)
        set_uniform(prog, "u_ambient", ambient)
        set_uniform(prog, "u_rim", rim)
        set_uniform(prog, "u_emissive", emissive)
        set_uniform(prog, "u_flat", 1 if flat else 0)
        mesh.render()
        self.draw_calls += 1
        self.triangles += mesh.count // 3

    def _ring(self, model: mathx.Mat4, radius: float, half_width: float, color: tuple, alpha: float) -> None:
        prog = self.ring_prog
        set_uniform(prog, "u_model", mathx.to_bytes(model))
        set_uniform(prog, "u_radius", radius)
        set_uniform(prog, "u_half_width", half_width)
        set_uniform(prog, "u_color", (*color, alpha))
        self.ring_vao.render(moderngl.TRIANGLE_STRIP, vertices=self.ring_vertices)
        self.draw_calls += 1

    def voxel(self, key: Any, sprite: Callable[[], pygame.Surface], **kwargs: Any) -> GpuMesh:
        def build() -> GpuMesh:
            return GpuMesh(self.ctx, self.lit, meshes.voxel_mesh(meshes.pixels_from_surface(sprite()), **kwargs))

        return self.voxels.fetch(key, build)

    def ship(self) -> GpuMesh:
        if self.ship_mesh is None:
            canopy = {PALETTE["teal"], PALETTE["ice"]}
            data = meshes.voxel_mesh(meshes.pixels_from_surface(make_ship_sprite()), base=0.6, rise=0.7,
                                     max_height=3.0, raised=lambda c: 0.8 if c in canopy else 0.0)
            self.ship_mesh = GpuMesh(self.ctx, self.lit, data)
        return self.ship_mesh

    def station(self, kind: str) -> GpuMesh:
        if kind not in self.station_meshes:
            self.station_meshes[kind] = GpuMesh(self.ctx, self.lit, meshes.station_mesh(kind))
        return self.station_meshes[kind]

    def world_texture(self, profile: Any, seed: int, radius: int) -> tuple | None:
        key = (seed, radius)
        if key in self.textures:
            self.textures.move_to_end(key)
            return self.textures[key]
        if self._texture_budget <= 0:
            return None
        self._texture_budget -= 1
        texture, emissive = make_world_textures(profile, seed, radius)
        smooth = self.settings.texture_filter == "smooth"
        entry = (surface_texture(self.ctx, texture, smooth),
                 surface_texture(self.ctx, emissive, smooth) if emissive is not None else None)
        try:
            avg = pygame.transform.average_color(texture, None, True)
        except (TypeError, ValueError, pygame.error):
            avg = (128, 128, 128)
        self.flat_colors[key] = c3(tuple(avg[:3]))
        return self.textures.fetch(key, lambda: entry)

    def sprite_texture(self, key: Any, build: Callable[[], pygame.Surface]) -> tuple[moderngl.Texture, int, int]:
        def make() -> tuple[moderngl.Texture, int, int]:
            surf = build()
            return surface_texture(self.ctx, surf, True), surf.get_width(), surf.get_height()

        return self.sprite_textures.fetch(key, make)

    def rock_color(self, seed: int, radius: int) -> tuple[float, float, float]:
        key = (seed, radius)
        if key not in self.tones:
            tones = meshes.asteroid_tones(seed, radius)
            mid = lerp_color(tones[1], tones[2], 0.6)
            self.tones[key] = c3(mid, 1.25)
            if len(self.tones) > 8192:
                self.tones.clear()
        return self.tones[key]

    # The frame -------------------------------------------------------------------------------------------
    def draw_flight(self, scene: Any, view: FrameView, alpha: float, target_size: tuple[int, int]) -> None:
        """Draw the flight scene into the bound framebuffer (cleared here)."""
        ctx = self.ctx
        self.draw_calls = 0
        self.triangles = 0
        self._texture_budget = TEXTURE_BUDGET_PER_FRAME
        self._pending_rings = []
        world = scene.world
        camera = scene.camera
        self.time = scene.time
        ox, oy = view.origin
        quality = scene.app.config.display.quality

        def rel(x: float, y: float, h: float = 0.0) -> tuple[float, float, float]:
            return (x - ox, h, y - oy)

        bg = c3("void")
        ctx.clear(bg[0], bg[1], bg[2], 1.0, depth=1.0)
        ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE | moderngl.BLEND)

        # 1. Backdrop -------------------------------------------------------------------------------------
        aspect = target_size[0] / max(1, target_size[1])
        t = math.tan(camera.fov / 2)
        if self.settings.nebula and quality != "low":
            fwd = (-view.view[2], -view.view[6], -view.view[10])
            p = self.nebula_prog
            set_uniform(p, "u_right", view.right)
            set_uniform(p, "u_up", view.up)
            set_uniform(p, "u_forward", fwd)
            set_uniform(p, "u_tan", (t * aspect, t))
            set_uniform(p, "u_seed", float(world.seed % 1000) * 0.137)
            self.nebula_vao.render(moderngl.TRIANGLES, vertices=3)
            self.draw_calls += 1
        rot_only = list(view.view)
        rot_only[12] = rot_only[13] = rot_only[14] = 0.0
        set_uniform(self.sky_prog, "u_vp_rot", mathx.to_bytes(mathx.mul(view.proj, tuple(rot_only))))
        set_uniform(self.sky_prog, "u_point_scale", max(1.0, target_size[1] / 720.0))
        ctx.enable(moderngl.PROGRAM_POINT_SIZE | moderngl.BLEND)
        ctx.blend_func = moderngl.ONE, moderngl.ONE
        self.star_vao.render(moderngl.POINTS, vertices=STAR_COUNT if quality != "low" else STAR_COUNT // 2)
        self.draw_calls += 1
        ctx.disable(moderngl.BLEND)

        # 2. Opaque ----------------------------------------------------------------------------------------
        ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        sectors = world.nearby_sectors()
        systems = [s for sec in sectors for s in sec.systems]
        pois = [p for s in sectors for p in s.pois]
        sim_t = world.render_time(alpha)
        fx = FxBatch(view)
        lights = self._light_sources(world, systems)

        def light_at(x: float, y: float) -> tuple[tuple, tuple]:
            best = None
            for sx, sy, reach, color in lights:
                d2 = (sx - x) ** 2 + (sy - y) ** 2
                if d2 < reach * reach and (best is None or d2 < best[0]):
                    best = (d2, sx, sy, color)
            if best is None:
                return DEFAULT_LIGHT, (0.92, 0.94, 1.0)
            _, sx, sy, color = best
            d = math.sqrt(best[0]) or 1.0
            return mathx.normalize(((sx - x) / d * 0.85, 0.55, (sy - y) / d * 0.85)), color

        visible = camera.is_visible
        for prog in (self.lit, self.planet_prog, self.star_prog, self.rock_prog):
            self._common(prog, view)
        set_uniform(self.star_prog, "u_time", self.time)

        # Stars.
        for system in systems:
            star = system.star
            if not visible(system.pos.x, system.pos.y, star.radius * 2.2, alpha):
                continue
            info = star.info
            p = rel(system.pos.x, system.pos.y)
            set_uniform(self.star_prog, "u_core", c3(info.color))
            set_uniform(self.star_prog, "u_glow", c3(info.glow))
            set_uniform(self.star_prog, "u_model", mathx.to_bytes(mathx.model(*p, size=star.radius)))
            self.star_sphere.render()
            self.draw_calls += 1
            fx.glow(p, star.radius * 2.6, c3(info.glow), 0.55)
            fx.glow(p, star.radius * 1.7, c3(info.color), 0.35)

        # Planets, moons, stations, belts.
        rocks: list[list[float]] = [[] for _ in range(ROCK_VARIANTS)]
        destroyed = world.mining.destroyed

        def add_rock(x: float, y: float, radius: float, seed: int, rotation: float) -> None:
            light, _ = light_at(x, y)
            col = self.rock_color(seed, int(radius))
            p = rel(x, y)
            rocks[seed % ROCK_VARIANTS].extend((p[0], p[1], p[2], radius, -rotation,
                                                (seed >> 7) % 628 / 100.0, *col, *light))

        for system in systems:
            contents = world.system_contents(system)
            if not visible(system.pos.x, system.pos.y, contents.extent + 40, alpha):
                continue
            star_pos = system.pos
            for belt in contents.belts:
                for rock in belt.rocks:
                    pos = rock.position(star_pos, sim_t)
                    if rock.id in destroyed or not visible(pos.x, pos.y, rock.radius + 2, alpha):
                        continue
                    add_rock(pos.x, pos.y, rock.radius, rock.seed, rock.rotation_at(sim_t))
            for body in contents.solid_bodies():
                pos = body.position(star_pos, sim_t)
                if not visible(pos.x, pos.y, body.radius + 4, alpha):
                    continue
                light, lcol = light_at(pos.x, pos.y)
                p = rel(pos.x, pos.y)
                if isinstance(body, Station):
                    model = mathx.model(*p, yaw=self.time * 0.25 + (body.seed % 100) * 0.06, size=body.radius * 1.15)
                    self._lit_draw(self.lit, self.station(body.kind), model, light, lcol, rim=(0.05, 0.12, 0.14))
                    frame = int(self.time * 1.5) % 2
                    for i, side in enumerate((1.0, -1.0)):
                        lit_now = (frame + i) % 2 == 0
                        if lit_now:
                            yaw = self.time * 0.25 + (body.seed % 100) * 0.06
                            lx = math.cos(yaw) * body.radius * 0.95 * side
                            lz = -math.sin(yaw) * body.radius * 0.95 * side
                            fx.glow((p[0] + lx, 1.5, p[2] + lz), 2.6, c3("white"), 0.9)
                    fx.glow((p[0], body.radius * 0.55, p[2]), 1.8, c3(meshes.STATION_TRIMS.get(body.kind, "teal")),
                            0.6 + 0.4 * math.sin(self.time * 4))
                else:
                    profile = getattr(body, "profile", None)
                    if profile is not None:
                        self._draw_world(profile, body.seed, body.radius, p, light, lcol)

        # Free-floating asteroids and fragments.
        for sector in sectors:
            for rock in sector.asteroids:
                if rock.id in destroyed or not visible(rock.pos.x, rock.pos.y, rock.radius + 2, alpha):
                    continue
                add_rock(rock.pos.x, rock.pos.y, rock.radius, rock.seed, rock.rotation_at(world.elapsed))
        dt = world.step_dt
        for f in world.mining.fragments:
            pos = f.pos - f.vel * dt * (1 - alpha)
            if visible(pos.x, pos.y, f.radius + 2, alpha):
                add_rock(pos.x, pos.y, f.radius, f.seed, f.rotation_at(world.elapsed))
        self._draw_rocks(rocks)

        # Points of interest with bodies.
        for poi in pois:
            kind = poi.kind
            reach = poi.radius * (9 if kind == "comet" else 1) + 24
            if not visible(poi.pos.x, poi.pos.y, reach, alpha):
                continue
            p = rel(poi.pos.x, poi.pos.y)
            light, lcol = light_at(poi.pos.x, poi.pos.y)
            if kind == "rogue_planet":
                self._draw_world(rogue_planet_profile(poi.seed, poi.radius), poi.seed, poi.radius, p, light, lcol)
            elif kind == "derelict":
                mesh = self.voxel(("derelict", poi.seed), lambda: make_derelict_sprite(poi.seed), max_height=3.0)
                model = mathx.model(*p, yaw=(poi.seed % 360) * 0.0174 + self.time * 0.05, roll=0.25)
                self._lit_draw(self.lit, mesh, model, light, lcol, rim=(0.06, 0.06, 0.08))
            elif kind == "signal":
                mesh = self.voxel(("beacon",), lambda: make_beacon_sprite(0), max_height=2.0)
                self._lit_draw(self.lit, mesh, mathx.model(*p, yaw=self.time * 0.8), light, lcol)
                if int(self.time * 2) % 2 == 0:
                    fx.glow((p[0], 3.0, p[2]), 4.0, c3("lime"), 0.9)
            elif kind == "comet":
                self._draw_comet(poi, p, light, lcol, fx)
            elif kind == "anomaly":
                self._anomaly_fx(poi, p, fx)

        # Rescue wrecks with a distress light.
        for mission in world.missions.active:
            if mission.kind != "rescue" or mission.target_pos is None or mission.progress >= RESCUE_SECONDS:
                continue
            x, y = mission.target_pos
            if not visible(x, y, 20, alpha):
                continue
            seed = sum(map(ord, mission.id)) & 0xFFFF
            p = rel(x, y)
            light, lcol = light_at(x, y)
            mesh = self.voxel(("derelict", seed), lambda: make_derelict_sprite(seed), max_height=3.0)
            self._lit_draw(self.lit, mesh, mathx.model(*p, yaw=seed * 0.01, roll=-0.3), light, lcol)
            if int(self.time * 2) % 2 == 0:
                fx.glow((p[0], 8.0, p[2]), 5.0, c3("red"), 1.0)

        # Combat: hostiles, salvage, bolts.
        combat = world.combat
        for pod in combat.loot:
            if not visible(pod.pos.x, pod.pos.y, 6, alpha):
                continue
            p = rel(pod.pos.x, pod.pos.y, 1.0)
            blink = int(self.time * 4) % 2 == 0
            light, lcol = light_at(pod.pos.x, pod.pos.y)
            self._lit_draw(self.lit, self.cube, mathx.model(*p, yaw=self.time * 2.0, size=4.5, roll=0.6), light, lcol,
                           emissive=c3("gold" if blink else "amber", 0.45))
            fx.glow((p[0], p[1] + 2, p[2]), 5.0, c3("gold"), 0.35 if blink else 0.15)
        for enemy in combat.enemies:
            pos = enemy.prev_pos.lerp(enemy.pos, alpha)
            if not visible(pos.x, pos.y, 20, alpha):
                continue
            angle = enemy.prev_angle + ((enemy.angle - enemy.prev_angle + math.pi) % (2 * math.pi) - math.pi) * alpha
            p = rel(pos.x, pos.y)
            light, lcol = light_at(pos.x, pos.y)
            mesh = self.voxel(("hostile", enemy.cls.id, enemy.color),
                              lambda: make_hostile_sprite(enemy.cls.id, enemy.color), max_height=3.0)
            self._lit_draw(self.lit, mesh, mathx.model(*p, yaw=mathx.heading_to_yaw(angle)), light, lcol,
                           rim=(0.30, 0.08, 0.06) if enemy.hostile else SHIP_RIM)
            heading = (math.cos(angle), math.sin(angle))
            if enemy.thrusting:
                self._flame(fx, p, heading, enemy.cls.radius + 3)
            if enemy.since_hit < 0.15 and enemy.shield > 0:
                self._ring(mathx.translate(*p), enemy.cls.radius + 5, 0.8, c3("sky"), 0.9)
        for bolt in combat.bolts:
            pos = bolt.pos - bolt.vel * dt * (1 - alpha)
            tail = pos - bolt.vel * 0.025
            a, b = rel(tail.x, tail.y, 0.5), rel(pos.x, pos.y, 0.5)
            fx.beam(a, b, 2.4, c3("red"), 1.0)
            fx.beam(a, b, 0.9, c3("pale_yellow"), 1.0)
        for bolt in world.bolts:
            pos = bolt.pos - bolt.vel * dt * (1 - alpha)
            tail = pos - bolt.vel * 0.025
            a, b = rel(tail.x, tail.y, 0.5), rel(pos.x, pos.y, 0.5)
            fx.beam(a, b, 2.4, c3("orchid"), 1.0)
            fx.beam(a, b, 0.9, c3("white"), 1.0)

        # The player's ship.
        self._draw_player(scene, alpha, rel, light_at, fx)

        # 3. Blended (no depth writes) ------------------------------------------------------------------------
        ctx.disable(moderngl.CULL_FACE)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        fbo = ctx.fbo
        fbo.depth_mask = False
        set_uniform(self.ring_prog, "u_vp", mathx.to_bytes(view.view_proj))
        self._draw_orbits(world, systems, camera, alpha, rel)
        for poi in pois:
            if poi.kind == "nebula_pocket" and visible(poi.pos.x, poi.pos.y, poi.radius + 24, alpha):
                self._draw_gas(poi, rel(poi.pos.x, poi.pos.y, -18.0), view)
        for ring in self._pending_rings:
            self._ring(*ring)
        self._pending_rings = []

        # 4. Additive effects --------------------------------------------------------------------------------
        self._sparks(scene, alpha, rel, fx)
        if self.settings.space_dust:
            self._space_dust(view, fx, quality)
        if fx.quads:
            ctx.blend_func = moderngl.ONE, moderngl.ONE
            set_uniform(self.fx_prog, "u_vp", mathx.to_bytes(view.view_proj))
            self.fx_vbo.write(fx.data.tobytes())
            self.fx_vao.render(moderngl.TRIANGLES, vertices=fx.quads * 6)
            self.draw_calls += 1
        fbo.depth_mask = True
        ctx.disable(moderngl.BLEND | moderngl.DEPTH_TEST)

    # Pieces ----------------------------------------------------------------------------------------------
    def _light_sources(self, world: Any, systems: list) -> list[tuple[float, float, float, tuple]]:
        out = []
        for system in systems:
            contents = world.system_contents(system)
            out.append((system.pos.x, system.pos.y, contents.extent + 1600.0, lights_color(system)))
        return out

    def _draw_world(self, profile: Any, seed: int, radius: float, p: tuple, light: tuple, lcol: tuple) -> None:
        prog = self.planet_prog
        r = int(radius)
        tex = self.world_texture(profile, seed, r)
        if tex is not None:
            tex[0].use(location=0)
            set_uniform(prog, "u_tex", 0)
            set_uniform(prog, "u_has_tex", 1)
            if tex[1] is not None:
                tex[1].use(location=1)
                set_uniform(prog, "u_emit", 1)
                set_uniform(prog, "u_has_emit", 1)
            else:
                set_uniform(prog, "u_has_emit", 0)
        else:
            set_uniform(prog, "u_has_tex", 0)
            set_uniform(prog, "u_has_emit", 0)
        set_uniform(prog, "u_flat_color", self.flat_colors.get((seed, r), c3("slate")))
        set_uniform(prog, "u_model_inv_rot", mathx.to_bytes(mathx.IDENTITY))
        rim_name = _RIM_COLORS.get(profile.atmosphere.kind)
        rim = c3(rim_name, 0.55) if rim_name else (0.03, 0.04, 0.06)
        self._lit_draw(prog, self.planet_sphere, mathx.model(*p, size=radius), light, lcol, rim=rim,
                       ambient=(0.10, 0.10, 0.15))
        if profile.has_rings:
            rng = rng_for(seed, 0x2146)
            colors = rng.choice(((PALETTE["sand"], PALETTE["clay"]), (PALETTE["silver"], PALETTE["slate"]),
                                 (PALETTE["ice"], PALETTE["sky"])))
            tilt = mathx.mul(mathx.translate(*p), mathx.rotate_x(0.45 + (seed % 7) * 0.03))
            for i, s in enumerate((1.75, 1.6, 1.45)):
                self._pending_rings.append((tilt, radius * s, 1.4, c3(colors[i % 2]), 0.8))

    def _draw_rocks(self, rocks: list[list[float]]) -> None:
        for v, inst in enumerate(rocks):
            if not inst:
                continue
            count = len(inst) // 12
            data = array("f", inst).tobytes()
            if len(data) > self.rock_inst.size:
                self.rock_inst.orphan(len(data) * 2)
            self.rock_inst.write(data)
            vbo, ibo, vao, n = self.rock_vbos[v]
            set_uniform(self.rock_prog, "u_light_color", (0.95, 0.92, 0.88))
            set_uniform(self.rock_prog, "u_ambient", (0.14, 0.14, 0.20))
            set_uniform(self.rock_prog, "u_rim", (0.05, 0.05, 0.07))
            set_uniform(self.rock_prog, "u_emissive", (0.0, 0.0, 0.0))
            vao.render(moderngl.TRIANGLES, vertices=n, instances=count)
            self.draw_calls += 1
            self.triangles += n // 3 * count

    def _draw_player(self, scene: Any, alpha: float, rel: Callable, light_at: Callable, fx: FxBatch) -> None:
        world = scene.world
        ship = world.ship
        pos, angle = ship.interpolated(alpha)
        p = rel(pos.x, pos.y)
        light, lcol = light_at(pos.x, pos.y)
        bank = getattr(scene, "bank", 0.0)
        model = mathx.model(*p, yaw=mathx.heading_to_yaw(angle), roll=bank)
        self._lit_draw(self.lit, self.ship(), model, light, lcol, rim=SHIP_RIM)
        heading = (math.cos(angle), math.sin(angle))
        if ship.thrusting:
            self._flame(fx, p, heading, 8.5)
        elif ship.reversing:
            side = (-heading[1], heading[0])
            for s in (1, -1):
                q = (p[0] + heading[0] * 6 + side[0] * 4 * s, 0.5, p[2] + heading[1] * 6 + side[1] * 4 * s)
                fx.glow(q, 2.0 + (scene.flame_tick // 3) % 2, c3("pale_yellow"), 0.8)
        if scene.shield_flash > 0:
            self._pending_rings.append((mathx.translate(*p), 11.5, 0.9, c3("sky"), min(1.0, scene.shield_flash * 4)))
            fx.glow(p, 13.0, c3("ice"), 0.25)
        if scene.hull_flash > 0 and int(scene.hull_flash * 20) % 2 == 0:
            self._pending_rings.append((mathx.translate(*p), 9.0, 0.8, c3("red"), 1.0))
        if ship.braking and int(scene.time * 10) % 2 == 0:
            self._pending_rings.append((mathx.translate(*p), 10.0, 0.6, c3("teal"), 0.9))
        # Mining beam.
        target = world.mining_target
        if world.laser.firing:
            start = (p[0] + heading[0] * ship.spec.radius, 0.3, p[2] + heading[1] * ship.spec.radius)
            length = target.distance if target is not None else world.laser.range
            end = (start[0] + heading[0] * length, 0.3, start[2] + heading[1] * length)
            flicker = int(scene.time * 30) % 3
            fx.beam(start, end, 2.6 if flicker else 2.0, c3("teal"), 1.0)
            fx.beam(start, end, 0.9, c3("white" if flicker == 1 else "ice"), 1.0)
            if target is not None:
                fx.glow(end, 3.5 + flicker % 2, c3("pale_yellow"), 1.0)

    def _flame(self, fx: FxBatch, p: tuple, heading: tuple, back: float) -> None:
        flick = 0.85 + 0.15 * math.sin(self.time * 47.0)
        cols = (c3("pale_yellow"), c3("amber"), c3("orange"), c3("crimson"))
        for i in range(4):
            d = back + i * 2.2 * flick
            q = (p[0] - heading[0] * d, 0.0, p[2] - heading[1] * d)
            fx.glow(q, (3.2 - i * 0.55) * flick, cols[i], 0.9 - i * 0.15)

    def _draw_comet(self, poi: Any, p: tuple, light: tuple, lcol: tuple, fx: FxBatch) -> None:
        rng = rng_for(poi.seed, 0xC0E7)
        tail = poi.radius * 9
        angle = rng.uniform(0, 2 * math.pi)
        dx, dz = math.cos(angle), math.sin(angle)
        self._lit_draw(self.lit, self.sphere, mathx.model(*p, size=poi.radius), light, lcol,
                       emissive=c3("ice", 0.25), rim=c3("ice", 0.5))
        step = max(2.0, poi.radius / 2)
        i = step
        while i < tail:
            t = i / tail
            col = c3(lerp_color(PALETTE["ice"], PALETTE["teal_dark"], t))
            width = max(1.0, poi.radius * (1.0 - t) * 0.9 + 1)
            fx.glow((p[0] + dx * i, 0.0, p[2] + dz * i), width * 1.6, col, 0.55 * (1 - t) + 0.05)
            i += step

    def _anomaly_fx(self, poi: Any, p: tuple, fx: FxBatch) -> None:
        phase = (self.time * 0.6 + (poi.seed % 100) / 100) % 1.0
        colors = (c3("orchid"), c3("violet"), c3("indigo"))
        for i in range(3):
            t = (phase + i / 3) % 1.0
            r = max(1.0, poi.radius * t)
            self._pending_rings.append((mathx.translate(*p), r, 0.8, colors[min(2, int(t * 3))], 1.0 - t * 0.6))
        fx.glow(p, 5.0, c3("nebula_pink"), 1.0)
        fx.glow((p[0], 6.0, p[2]), 3.0, c3("orchid"), 0.6 + 0.4 * math.sin(self.time * 3))

    def _draw_orbits(self, world: Any, systems: list, camera: Any, alpha: float, rel: Callable) -> None:
        cam_x, cam_y = camera.view_center(alpha)
        reach = camera.width * 1.5
        for system in systems:
            contents = world.system_contents(system)
            d = math.hypot(cam_x - system.pos.x, cam_y - system.pos.y)
            p = rel(system.pos.x, system.pos.y)
            m = mathx.translate(*p)
            rings = [(pl.orbit.radius, c3("midnight", 1.5)) for pl in contents.planets]
            rings += [(st.orbit.radius, c3("teal_dark", 1.4)) for st in contents.stations if st.parent is None]
            for radius, color in rings:
                if abs(d - radius) <= reach:
                    self._ring(m, radius, 0.7, color, 0.85)

    def _draw_gas(self, poi: Any, p: tuple, view: FrameView) -> None:
        radius = int(poi.radius)
        tex, w, h = self.sprite_texture(("gas", poi.seed), lambda: make_gas_pocket_sprite(poi.seed, radius))
        hw, hh = w / 2, h / 2
        x, y, z = p
        quad = array("f", (x - hw, y, z - hh, 0.0, 0.0, x + hw, y, z - hh, 1.0, 0.0,
                           x + hw, y, z + hh, 1.0, 1.0, x - hw, y, z + hh, 0.0, 1.0))
        self.sprite_vbo.write(quad.tobytes())
        tex.use(location=0)
        set_uniform(self.sprite_prog, "u_tex", 0)
        set_uniform(self.sprite_prog, "u_vp", mathx.to_bytes(view.view_proj))
        set_uniform(self.sprite_prog, "u_alpha", 0.9)
        self.sprite_vao.render(moderngl.TRIANGLES, vertices=6)
        self.draw_calls += 1

    def _sparks(self, scene: Any, alpha: float, rel: Callable, fx: FxBatch) -> None:
        for spark in scene.sparks:
            t = spark.life / spark.max_life
            color = spark.color if spark.color is not None and t > 0.3 else \
                PALETTE["pale_yellow"] if t > 0.6 else PALETTE["amber"] if t > 0.3 else PALETTE["rust"]
            fx.glow(rel(spark.pos.x, spark.pos.y, 0.5), 1.8, c3(color), 1.0)
        for part in scene.ore_particles:
            fx.glow(rel(part.pos.x, part.pos.y, 0.5), 1.6, c3(part.color), 1.0)

    def _space_dust(self, view: FrameView, fx: FxBatch, quality: str) -> None:
        """Motes fixed in world space below the plane: parallax that shows speed and depth."""
        ox, oy = view.origin
        cx, cy = math.floor(ox / DUST_CELL), math.floor(oy / DUST_CELL)
        span = 1 if quality == "low" else 2
        tint = c3("slate")
        for gx in range(cx - span, cx + span + 1):
            for gy in range(cy - span, cy + span + 1):
                motes = self._dust.get((gx, gy))
                if motes is None:
                    rng = rng_for(0xD057, gx * 73856093 ^ gy * 19349663)
                    motes = [(rng.uniform(0, DUST_CELL), rng.uniform(0, DUST_CELL), -rng.uniform(30, 260),
                              rng.uniform(0.6, 1.4)) for _ in range(8)]
                    if len(self._dust) > 2048:
                        self._dust.clear()
                    self._dust[(gx, gy)] = motes
                for mx, my, h, s in motes:
                    fx.glow((gx * DUST_CELL + mx - ox, h, gy * DUST_CELL + my - oy), s, tint, 0.45)


def lights_color(system: Any) -> tuple[float, float, float]:
    """Star light: the star's colour, mostly white."""
    col = PALETTE[system.star.info.color]
    return c3(lerp_color(col, PALETTE["white"], 0.55))


def pack_rock_instance(offset: tuple, scale: float, yaw: float, tilt: float, color: tuple, light: tuple) -> bytes:
    return struct.pack("12f", *offset, scale, yaw, tilt, *color, *light)


class TitleBackdrop:
    """The title screen's 3D scene: a ringed gas giant from the game's own generator, the ship circling it."""

    SEED = 11  # generate_profile(11, 60, "large", "G", 900): a banded, ringed gas giant

    def __init__(self) -> None:
        from starbound_horizons.sim.universe.planets import generate_profile

        self.profile = generate_profile(self.SEED, 60.0, "large", "G", 900.0)

    def view(self, t: float, size: tuple[int, int]) -> FrameView:
        a = 0.9 + t * 0.03
        eye = (math.cos(a) * 250.0, 95.0, math.sin(a) * 250.0)
        target = (0.0, -10.0, 0.0)
        view = mathx.look_at(eye, target, (0.0, 1.0, 0.0))
        proj = mathx.perspective(math.radians(45), size[0] / max(1, size[1]), 2.0, 20000.0)
        return FrameView((0.0, 0.0), eye, view, proj, mathx.mul(proj, view), 0.0,
                         (view[0], view[4], view[8]), (view[1], view[5], view[9]))

    def draw(self, r: SpaceRenderer, t: float, size: tuple[int, int]) -> None:
        ctx = r.ctx
        r.draw_calls = 0
        r.triangles = 0
        r._texture_budget = TEXTURE_BUDGET_PER_FRAME
        r._pending_rings = []
        r.time = t
        view = self.view(t, size)
        bg = c3("void")
        ctx.clear(bg[0], bg[1], bg[2], 1.0, depth=1.0)
        ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE | moderngl.BLEND)
        aspect = size[0] / max(1, size[1])
        tn = math.tan(math.radians(45) / 2)
        p = r.nebula_prog
        set_uniform(p, "u_right", view.right)
        set_uniform(p, "u_up", view.up)
        set_uniform(p, "u_forward", (-view.view[2], -view.view[6], -view.view[10]))
        set_uniform(p, "u_tan", (tn * aspect, tn))
        set_uniform(p, "u_seed", 3.7)
        r.nebula_vao.render(moderngl.TRIANGLES, vertices=3)
        rot_only = list(view.view)
        rot_only[12] = rot_only[13] = rot_only[14] = 0.0
        set_uniform(r.sky_prog, "u_vp_rot", mathx.to_bytes(mathx.mul(view.proj, tuple(rot_only))))
        set_uniform(r.sky_prog, "u_point_scale", max(1.0, size[1] / 720.0))
        ctx.enable(moderngl.PROGRAM_POINT_SIZE | moderngl.BLEND)
        ctx.blend_func = moderngl.ONE, moderngl.ONE
        r.star_vao.render(moderngl.POINTS, vertices=STAR_COUNT)
        ctx.disable(moderngl.BLEND)
        ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        for prog in (r.lit, r.planet_prog):
            r._common(prog, view)
        light = mathx.normalize((-0.8, 0.35, 0.45))
        lcol = (1.0, 0.95, 0.85)
        r._draw_world(self.profile, self.SEED, 60.0, (0.0, 0.0, 0.0), light, lcol)
        fx = FxBatch(view)
        a = t * 0.35
        orbit = 118.0
        px, pz = math.cos(a) * orbit, math.sin(a) * orbit
        heading = a + math.pi / 2  # flying along the orbit (counter-clockwise seen from above)
        hx, hz = math.cos(heading), math.sin(heading)
        ship_pos = (px, 14.0 + math.sin(t * 0.8) * 3.0, pz)
        model = mathx.model(*ship_pos, yaw=mathx.heading_to_yaw(heading), size=2.2, roll=0.35)
        r._lit_draw(r.lit, r.ship(), model, light, lcol, rim=SHIP_RIM)
        for i in range(4):
            d = (8.5 + i * 2.2) * 2.2
            fx.glow((ship_pos[0] - hx * d, ship_pos[1], ship_pos[2] - hz * d), (3.2 - i * 0.55) * 2.2,
                    (c3("pale_yellow"), c3("amber"), c3("orange"), c3("crimson"))[i], 0.9 - i * 0.15)
        ctx.disable(moderngl.CULL_FACE)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        ctx.fbo.depth_mask = False
        set_uniform(r.ring_prog, "u_vp", mathx.to_bytes(view.view_proj))
        for ring in r._pending_rings:
            r._ring(*ring)
        if fx.quads:
            ctx.blend_func = moderngl.ONE, moderngl.ONE
            set_uniform(r.fx_prog, "u_vp", mathx.to_bytes(view.view_proj))
            r.fx_vbo.write(fx.data.tobytes())
            r.fx_vao.render(moderngl.TRIANGLES, vertices=fx.quads * 6)
        ctx.fbo.depth_mask = True
        ctx.disable(moderngl.BLEND | moderngl.DEPTH_TEST)
