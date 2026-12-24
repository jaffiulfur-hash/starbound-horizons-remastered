"""Drawing a planet surface and the landing descent in 3D (GPU side).

The surface scene owns the CPU work (chunk meshes and chunk textures from the original renderer);
:class:`SurfacePainter` uploads them on first use and draws:

* the terrain relief, textured with the original tile art and lit by the sun
* the landed ship (the voxel model) on its pad, with a contact shadow
* upright cut-out sprites for the explorer, structures and sample deposits (the original pixel art)
* vent plumes and storm streaks as additive effects
"""

from __future__ import annotations

import math
from array import array
from typing import Any

import moderngl

from starbound_horizons.content.biomes import BIOMES
from starbound_horizons.core.rng import unit_float
from starbound_horizons.render.palette import PALETTE
from starbound_horizons.render.surface_art import make_explorer_sprite, make_node_sprite, make_structure_sprite
from starbound_horizons.sim.surface.tiles import TILE_SIZE

from remastered import mathx
from remastered.camera3d import FrameView
from remastered.gfx import shaders
from remastered.gfx.renderer import (
    LRU,
    SHIP_RIM,
    STAR_COUNT,
    FxBatch,
    SpaceRenderer,
    c3,
    set_uniform,
    surface_texture,
)
from remastered.gfx.terrain import CHUNK_UNITS, TERRAIN_FORMAT, height_at

SUN = mathx.normalize((-0.55, 0.85, -0.45))  # from the upper left, like the original sprites
UPLOADS_PER_FRAME = 3


class GpuChunk:
    def __init__(self, ctx: moderngl.Context, prog: moderngl.Program, verts: list[float], idx: list[int],
                 texture: moderngl.Texture) -> None:
        self.vbo = ctx.buffer(array("f", verts).tobytes())
        self.ibo = ctx.buffer(array("I", idx).tobytes())
        self.vao = ctx.vertex_array(prog, [(self.vbo, TERRAIN_FORMAT, "in_pos", "in_normal", "in_uv")],
                                    index_buffer=self.ibo, index_element_size=4)
        self.count = len(idx)
        self.texture = texture

    def release(self) -> None:
        for obj in (self.vao, self.vbo, self.ibo, self.texture):
            obj.release()


class SurfacePainter:
    def __init__(self, renderer: SpaceRenderer) -> None:
        self.r = renderer
        ctx = renderer.ctx
        self.terrain_prog = ctx.program(vertex_shader=shaders.TERRAIN_VS, fragment_shader=shaders.TERRAIN_FS)
        self.cutout_prog = ctx.program(vertex_shader=shaders.SPRITE_VS, fragment_shader=shaders.CUTOUT_FS)
        self.quad_vbo = ctx.buffer(reserve=4 * 5 * 4, dynamic=True)
        self.quad_ibo = ctx.buffer(array("I", (0, 1, 2, 0, 2, 3)).tobytes())
        self.quad_vao = ctx.vertex_array(self.cutout_prog, [(self.quad_vbo, "3f 2f", "in_pos", "in_uv")],
                                         index_buffer=self.quad_ibo, index_element_size=4)
        self.chunks: LRU = LRU(40, on_evict=lambda c: c.release())
        self.sprites: LRU = LRU(64, on_evict=lambda t: t[0].release())
        renderer.extras.append(self)

    def release(self) -> None:
        for cache in (self.chunks, self.sprites):
            while cache:
                _, value = cache.popitem(last=False)
                cache.on_evict(value)  # type: ignore[misc]
        for obj in (self.quad_vao, self.quad_vbo, self.quad_ibo, self.terrain_prog, self.cutout_prog):
            obj.release()

    # Pieces ------------------------------------------------------------------------------------------
    def sprite(self, key: Any, build) -> tuple[moderngl.Texture, int, int]:  # type: ignore[no-untyped-def]
        def make():  # type: ignore[no-untyped-def]
            surf = build()
            return surface_texture(self.r.ctx, surf, False), surf.get_width(), surf.get_height()

        return self.sprites.fetch(key, make)

    def upright(self, view: FrameView, key: Any, build, foot: tuple[float, float, float],  # type: ignore[no-untyped-def]
                scale: float = 1.0, light: float = 1.0) -> None:
        """An upright sprite standing on ``foot``, turned to face the camera about the vertical axis."""
        tex, w, h = self.sprite(key, build)
        rx, rz = view.right[0], view.right[2]
        length = math.hypot(rx, rz) or 1.0
        rx, rz = rx / length * w * scale / 2, rz / length * w * scale / 2
        x, y, z = foot
        top = y + h * scale
        quad = array("f", (x - rx, y, z - rz, 0.0, 1.0, x + rx, y, z + rz, 1.0, 1.0,
                           x + rx, top, z + rz, 1.0, 0.0, x - rx, top, z - rz, 0.0, 0.0))
        self.quad_vbo.write(quad.tobytes())
        tex.use(location=0)
        set_uniform(self.cutout_prog, "u_tex", 0)
        set_uniform(self.cutout_prog, "u_alpha", 1.0)
        set_uniform(self.cutout_prog, "u_light", light)
        self.quad_vao.render(moderngl.TRIANGLES, vertices=6)
        self.r.draw_calls += 1

    def _backdrop(self, view: FrameView, size: tuple[int, int], fov: float, sky: tuple[float, float, float]) -> None:
        ctx = self.r.ctx
        ctx.clear(*sky, 1.0, depth=1.0)
        ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE | moderngl.BLEND)

    # The surface frame --------------------------------------------------------------------------------
    def draw_surface(self, scene: Any, view: FrameView, alpha: float, size: tuple[int, int]) -> None:
        r = self.r
        ctx = r.ctx
        r.draw_calls = 0
        r.triangles = 0
        r._pending_rings = []
        r.time = scene.time
        smap = scene.map
        ox, oy = view.origin
        base = PALETTE[BIOMES[smap.biome_ids[0]].colors[0]]
        sky = c3(base, 0.25)
        self._backdrop(view, size, scene.camera.fov, sky)
        ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)

        # Terrain chunks around the camera (uploads are budgeted; the scene pre-builds the CPU data).
        prog = self.terrain_prog
        set_uniform(prog, "u_vp", mathx.to_bytes(view.view_proj))
        set_uniform(prog, "u_sun", SUN)
        set_uniform(prog, "u_sun_color", (0.62, 0.60, 0.56))
        set_uniform(prog, "u_ambient", 0.5)
        set_uniform(prog, "u_tex", 0)
        uploads = UPLOADS_PER_FRAME
        reach = scene.camera.width * 1.4
        for (cx, cy) in scene.chunk_keys():
            ccx, ccy = (cx + 0.5) * CHUNK_UNITS, (cy + 0.5) * CHUNK_UNITS
            if abs(ccx - ox) > reach or abs(ccy - oy) > reach:
                continue
            key = (smap.region_id, cx, cy)
            chunk = self.chunks.get(key)
            if chunk is None:
                if uploads <= 0:
                    continue
                data = scene.chunk_data(cx, cy)
                if data is None:
                    continue
                uploads -= 1
                verts, idx, surf = data
                chunk = self.chunks.fetch(key, lambda: GpuChunk(ctx, prog, verts, idx,
                                                                surface_texture(ctx, surf, False)))
            else:
                self.chunks.move_to_end(key)
            chunk.texture.use(location=0)
            set_uniform(prog, "u_offset", (-ox, 0.0, -oy))
            chunk.vao.render(moderngl.TRIANGLES, vertices=chunk.count)
            r.draw_calls += 1
            r.triangles += chunk.count // 3

        def rel(x: float, y: float, h: float = 0.0) -> tuple[float, float, float]:
            return (x - ox, h, y - oy)

        # The landed ship on its pad.
        for p in (r.lit,):
            r._common(p, view)
        ship = scene.session.ship_pos
        ground = height_at(smap, ship.x, ship.y)
        model = mathx.model(*rel(ship.x, ship.y, ground + 3.4), yaw=mathx.heading_to_yaw(-math.pi / 2), size=1.2)
        r._lit_draw(r.lit, r.ship(), model, SUN, (0.95, 0.93, 0.88), rim=SHIP_RIM, ambient=(0.35, 0.35, 0.4))

        # Upright sprites: the original pixel art, standing in the relief.
        ctx.disable(moderngl.CULL_FACE)
        set_uniform(self.cutout_prog, "u_vp", mathx.to_bytes(view.view_proj))
        cam_reach = scene.camera.width
        for s in smap.structures:
            cx_, cy_ = s.centre_px()
            if abs(cx_ - ox) > cam_reach or abs(cy_ - oy) > cam_reach:
                continue
            g = height_at(smap, cx_, cy_)
            self.upright(view, ("structure", s.kind, s.w, s.h), lambda s=s: make_structure_sprite(s.kind, s.w, s.h),
                         rel(cx_, (s.y + s.h) * TILE_SIZE - 2, g))
        for node in scene.session.remaining_nodes():
            px, py = node.centre_px()
            if abs(px - ox) > cam_reach or abs(py - oy) > cam_reach:
                continue
            self.upright(view, ("node", node.resource), lambda n=node: make_node_sprite(n.resource),
                         rel(px, py, height_at(smap, px, py)))
        ex = scene.session.explorer
        ipos = ex.prev_pos + (ex.pos - ex.prev_pos) * alpha
        facing = ("right" if ex.facing.x > 0 else "left") if abs(ex.facing.x) > abs(ex.facing.y) else \
            ("down" if ex.facing.y > 0 else "up")
        frame = (scene.walk_tick // 8) % 2 if ex.moving else 0
        foot_h = height_at(smap, ipos.x, ipos.y)
        self.upright(view, ("explorer", facing, frame), lambda: make_explorer_sprite(facing, frame),
                     rel(ipos.x, ipos.y + 3, foot_h))

        # Shadows (blended) and effects (additive).
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        ctx.fbo.depth_mask = False
        set_uniform(r.ring_prog, "u_vp", mathx.to_bytes(view.view_proj))
        r._ring(mathx.translate(*rel(ipos.x, ipos.y + 3, foot_h + 0.15)), 1.6, 1.6, c3("void"), 0.45)
        r._ring(mathx.translate(*rel(ship.x, ship.y, ground + 0.15)), 4.5, 4.5, c3("void"), 0.4)
        fx = FxBatch(view)
        for index, (vx, vy) in enumerate(smap.vents):
            px, py = (vx + 0.5) * TILE_SIZE, (vy + 0.5) * TILE_SIZE
            if abs(px - ox) > cam_reach or abs(py - oy) > cam_reach:
                continue
            g = height_at(smap, px, py)
            if scene.session.vent_active(index):
                for k in range(10):
                    rise = (k * 3 + scene.time * 26) % 28
                    q = rel(px + math.sin(k * 2.1 + scene.time * 9) * 2.5, py, g + rise)
                    fx.glow(q, 3.2 - rise * 0.07, c3("orange" if k % 2 else "gold"), 0.9 - rise / 40)
            else:
                fx.glow(rel(px, py, g + 0.8), 1.6, c3("rust"), 0.6)
        for node in scene.session.remaining_nodes():
            if (int(scene.time * 2) + node.x) % 4 == 0:
                px, py = node.centre_px()
                fx.glow(rel(px + 2, py, height_at(smap, px, py) + 5), 1.4, c3("white"), 1.0)
        if scene.session.storm_active and scene.session.wind.length_squared() >= 1:
            wind = scene.session.wind
            d = wind.normalize()
            colour = c3(BIOMES[smap.biome_ids[0]].colors[1])
            span = scene.camera.width
            for i in range(90):
                x = ox - span / 2 + (unit_float(i, 0x31) * span + wind.x * scene.time * 8) % span
                y = oy - span / 2 + (unit_float(i, 0x32) * span + wind.y * scene.time * 8) % span
                h = 2 + unit_float(i, 0x33) * 30
                a = rel(x, y, h)
                fx.beam(a, (a[0] - d.x * 7, h, a[2] - d.y * 7), 0.5, colour, 0.8)
        if fx.quads:
            ctx.blend_func = moderngl.ONE, moderngl.ONE
            set_uniform(r.fx_prog, "u_vp", mathx.to_bytes(view.view_proj))
            r.fx_vbo.write(fx.data.tobytes())
            r.fx_vao.render(moderngl.TRIANGLES, vertices=fx.quads * 6)
            r.draw_calls += 1
        ctx.fbo.depth_mask = True
        ctx.disable(moderngl.BLEND | moderngl.DEPTH_TEST)

    # The landing descent ---------------------------------------------------------------------------------
    def draw_descent(self, reading: Any, progress: float, size: tuple[int, int]) -> None:
        """Falling towards the world: the planet (original art, lit) swells until it fills the view."""
        r = self.r
        ctx = r.ctx
        r.draw_calls = 0
        r._texture_budget = 1
        radius = float(reading.radius)
        p = max(0.0, min(1.0, progress))
        height = radius * (6.0 - 4.85 * (p ** 0.7))  # from 6 radii out to just above the clouds
        eye = (0.0, height, radius * 0.9 * (1.0 - p))
        fov = math.radians(50)
        view_m = mathx.look_at(eye, (0.0, 0.0, -radius * 0.35 * p), (0.0, 0.0, -1.0))
        proj = mathx.perspective(fov, size[0] / max(1, size[1]), max(0.5, radius * 0.02), radius * 400)
        view = FrameView((0.0, 0.0), eye, view_m, proj, mathx.mul(proj, view_m), 0.0,
                         (view_m[0], view_m[4], view_m[8]), (view_m[1], view_m[5], view_m[9]))
        bg = c3("void")
        ctx.clear(*bg, 1.0, depth=1.0)
        ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE | moderngl.BLEND)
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
        r._draw_world(reading.profile, reading.seed, radius, (0.0, 0.0, 0.0), SUN, (1.0, 0.97, 0.92))
        ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
