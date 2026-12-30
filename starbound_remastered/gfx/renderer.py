"""The 3D renderer: programs, cached models and the drawing primitives every scene uses.

Scenes call these between ``GLWindow.begin_frame`` and ``end_frame``; the frame is already bound.
Typical use::

    r.begin(view, light)          # camera, key light, ambient
    r.sky(view, seed)             # backdrop
    r.model("ship", matrix, ...)  # lit meshes
    r.planet(profile, ...)        # procedural worlds
    r.glow(p, size, color)        # additive effects, batched; flushed by r.finish()
    r.finish()
"""

from __future__ import annotations

import logging
import math
import random
from array import array
from collections import OrderedDict
from collections.abc import Callable, Iterator
from typing import Any

import moderngl
import numpy as np

from starbound_remastered.core import gpu
from starbound_remastered.core.config import detail
from starbound_remastered.core.rng import rng_for
from starbound_remastered.gfx import depth, mathx, meshes, raytrace, shaders, starfx, texpack
from starbound_remastered.gfx.bake import Bakery
from starbound_remastered.gfx.planetmaps import PlanetAtlas
from starbound_remastered.gfx.camera import FrameView
from starbound_remastered.sim.planet import rings
from starbound_remastered.sim.planet.params import ATMO_COLORS, CLOUDS, PLANET_KINDS, planet_params  # noqa: F401
from starbound_remastered.ui.theme import PALETTE, lerp_color, linear

log = logging.getLogger(__name__)

STAR_COUNT = 5000
ROCK_VARIANTS = 10
FX_CAPACITY = 12000  # quads per flush
DEEP_SPACE_LIGHT = (mathx.normalize((-0.4, 0.75, -0.5)), (0.55, 0.6, 0.75))


NOISE_UNIT = 6  # texture unit of the shared tiling noise (5 is the sky cubemap)
NOISE3D_UNIT = 7  # tiling 3D value noise for planets, stars, gas clouds and ring discs
PLANET_UNITS = (8, 9, 10)  # baked planet maps: albedo, relief gradient, clouds
DETAIL_UNITS = (2, 3)  # the texture pack's close-up layers: albedo + height, normal (rebound every frame)
GLOBE_UNITS = (16, 17)  # its planet layers (GL 3.3 guarantees 48 combined units; 16 per shader stage)


OUTPOST_LIGHTS = 0.9  # radiance of a world's outposts at night in the galaxy view (the star's light is about 3)
RING_OPACITY = 0.85  # of a procedural giant's densest ring, seen face on (drawn, and in the shadow it casts)
QUALITY_DETAIL = {"low": 0.0, "medium": 0.4, "high": 0.75, "ultra": 1.0}  # fine shading detail by quality

# Stylised realism: per program, how far diffuse light wraps past the terminator and how strong the cool
# silhouette rim is. Planets stay close to physical (their atmosphere shell already draws a limb).
STYLE = {"mesh": (0.18, 1.0), "rock": (0.32, 1.0), "planet": (0.06, 0.12), "terrain": (0.2, 0.0)}
PAINT = 1.0                      # 0 turns the painterly nudges off (tonal bands, warm terminator, coloured shade)
RIM_BASE = (0.30, 0.46, 0.80)    # the rim's own cool colour, blended with the ambient sky's hue
RIM_LEVEL = 0.11                 # its brightness (linear)
# Sky reflections on metal and gloss, by quality (one blurred cubemap fetch per pixel).
ENV_REFLECT = {"low": 0.0, "medium": 0.6, "high": 0.85, "ultra": 1.0}
ROCK_BUMP = {"low": 0.0, "medium": 0.7, "high": 1.0, "ultra": 1.0}
SPACE_SKY = (0.020, 0.024, 0.04)       # ambient in deep space before any sky has been baked
SPACE_GROUND = (0.006, 0.006, 0.01)


def rim_color(sky: tuple[float, float, float]) -> tuple[float, float, float]:
    """The silhouette rim: a cool blue pulled towards the hue (not the brightness) of the ambient sky."""
    m = max(max(sky), 1e-6)
    hue = tuple(c / m for c in sky)
    mixed = tuple(0.55 * b + 0.45 * h * 0.8 for b, h in zip(RIM_BASE, hue))
    # Under a bright sky (planet surfaces) the rim brightens with it, or it would vanish in the fill light.
    level = RIM_LEVEL + 1.2 * max(0.0, m - 0.05)
    return tuple(c * level for c in mixed)  # type: ignore[return-value]


def set_uniform(prog: moderngl.Program, name: str, value: Any) -> None:
    try:
        member = prog[name]
    except KeyError:
        return
    if isinstance(value, bytes):
        member.write(value)  # type: ignore[union-attr]
    else:
        member.value = value  # type: ignore[union-attr]


def mat3_bytes(m: mathx.Mat4) -> bytes:
    return array("f", (m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10])).tobytes()


def rock_matrix(x: float, y: float, z: float, size: float, yaw: float, tilt: float) -> mathx.Mat4:
    """The placement ``shaders.ROCK_VS`` gives a rock, as a matrix."""
    cy, sy, ct, st = math.cos(yaw) * size, math.sin(yaw) * size, math.cos(tilt), math.sin(tilt)
    return (cy, 0.0, -sy, 0.0, sy * st, ct * size, cy * st, 0.0, sy * ct, -st * size, cy * ct, 0.0, x, y, z, 1.0)


class LRU(OrderedDict):
    def __init__(self, limit: int, on_evict: Callable[[Any], None]) -> None:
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
            self.on_evict(old)
        return value

    def release_all(self) -> None:
        while self:
            _, old = self.popitem(last=False)
            self.on_evict(old)


class DetailTextures:
    """One array of the texture pack's detail layers: the close-up layers (``texpack.CLOSE_LAYERS``: hull
    plating and asteroid rock, on ``DETAIL_UNITS``) or the planet layers (``texpack.GLOBE_LAYERS``, on
    ``GLOBE_UNITS``). A pair of compressed arrays streamed in the background once the pack is found, then
    bound every frame. Without a pack (or switched off) the shaders keep their own procedural detail."""

    def __init__(self, bakery: Bakery, names: tuple[str, ...] | None = None, units: tuple[int, int] = DETAIL_UNITS,
                 size_for: Any = None, key: str = "texpack-detail") -> None:
        from starbound_remastered.gfx import texpack

        self.names = names or texpack.CLOSE_LAYERS
        self.units = units
        self.size_for = size_for or texpack.detail_size
        self.key = key
        self.bakery = bakery
        self.arrays: tuple[Any, Any] | None = None
        self.size = 0
        self.loading = 0  # size being loaded
        self.failed = False

    def bind(self, config: Any) -> bool:
        from starbound_remastered.gfx import texpack

        pack = texpack.active(config) if not self.failed else None
        sets = pack.sets_for(self.names) if pack is not None else None
        if sets is None:
            self.release()
            return False
        size = min(self.size_for(detail(config, "texture_quality"), self.bakery.integrated,
                                 self.bakery.vram_mb), *(sf.size for sf in sets))
        if size != (self.loading or self.size):
            self.bakery.cancel(lambda key: key == self.key)
            self.loading = size
            self.bakery.add(self.key, self._load(sets, size))
        if self.arrays is None:
            return False
        self.arrays[0].use(self.units[0])
        self.arrays[1].use(self.units[1])
        return True

    def _load(self, sets: list[Any], size: int) -> Iterator[float]:
        from starbound_remastered.gfx import gltex, texpack

        arrays: list[Any] = []

        def ready(level: int) -> None:
            now = texpack.level_size(size, level)
            if self.arrays is None or self.arrays[0] is not arrays[0]:
                if now < self.size and level:
                    return  # the size in use is still the sharper one
                self._drop()
                self.arrays = (arrays[0], arrays[1])
            self.size = now

        complete = False
        try:
            levels = texpack.mip_levels(size)
            for _ in range(2):
                arrays.append(gltex.CompressedArray(size, len(sets), levels, 8.0))
            yield from texpack.stream((arrays[0], arrays[1]), sets, size, ready)
            complete = True
            log.info("Texture pack %s layers loaded at %d px", self.key.removeprefix("texpack-"), size)
        except Exception as error:  # noqa: BLE001 - the pack is an extra
            log.warning("Texture pack detail layers unavailable: %s", error)
            self.failed = True
        finally:
            self.loading = 0
            if not complete:  # failed, or cancelled for another size
                if self.arrays is not None and arrays and self.arrays[0] is arrays[0]:
                    self.arrays, self.size = None, 0
                for a in arrays:
                    a.release()

    def _drop(self) -> None:
        if self.arrays is not None:
            for a in self.arrays:
                a.release()
            self.arrays = None
            self.size = 0

    def release(self) -> None:
        self.bakery.cancel(lambda key: key == self.key)
        self._drop()


class GpuMesh:
    """A 12-float-per-vertex mesh bound to one or more programs."""

    def __init__(self, ctx: moderngl.Context, data: meshes.MeshData, programs: dict[str, moderngl.Program]) -> None:
        self.vbo = ctx.buffer(data.vertices.tobytes())
        self.ibo = ctx.buffer(data.indices.tobytes())
        self.count = len(data.indices)
        self.panels = float(getattr(data, "panels", 0.0))
        self.vaos: dict[str, moderngl.VertexArray] = {}
        for name, prog in programs.items():
            self.vaos[name] = ctx.vertex_array(prog, [(self.vbo, *layout(prog))], index_buffer=self.ibo,
                                               index_element_size=4)

    def geometry(self) -> tuple[bytes, bytes]:
        """The vertices and indices (for ray tracing, which keeps its own copy)."""
        return self.vbo.read(), self.ibo.read()

    def render(self, program: str = "mesh") -> None:
        self.vaos[program].render(moderngl.TRIANGLES, vertices=self.count)

    def release(self) -> None:
        for vao in self.vaos.values():
            vao.release()
        self.vbo.release()
        self.ibo.release()


def layout(prog: moderngl.Program) -> tuple:
    """Vertex format for a 12-float vertex, skipping attributes the program doesn't use."""
    names = ("in_pos", "in_normal", "in_color", "in_mat")
    parts, used = [], []
    for name in names:
        if name in prog:
            parts.append("3f")
            used.append(name)
        else:
            parts.append("12x")
    return (" ".join(parts), *used)


SKY_FACE = {"low": 512, "medium": 1024, "high": 1024, "ultra": 1536}  # baked sky cubemap face size
#: The cinematic style's sky: a finer bake, and the
#: real sky's diffuse light (in the Solar System) and deep-sky objects brought out like a long exposure.
CINEMATIC_SKY_FACE = {"low": 1024, "medium": 1536, "high": 2048, "ultra": 3072}
R11F_G11F_B10F = 0x8C3A  # the sky cube's format: half the memory of 16-bit floats
CINEMATIC_REAL_SKY_GAIN = 2.5
CINEMATIC_DEEP_SKY_GAIN = 12.0


def _unit(rng: random.Random) -> tuple[float, float, float]:
    return meshes._norm((rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1)))


def _perp(v: tuple[float, float, float], rng: random.Random) -> tuple[float, float, float]:
    other = _unit(rng)
    c = meshes._cross(v, other)
    return meshes._norm(c)


def sky_layout(seed: int, dramatic: bool = False) -> dict[str, Any]:
    """Where the galaxy band, nebulae, far galaxies and the nebulae's young stars sit in a seed's sky.
    ``dramatic`` (the cinematic style): our own sky's look in a long exposure, a bright band with small nebulae
    along it, placed where the cameras look."""
    rng = random.Random(seed * 7919 + 0x5C1E5)
    pole = _unit(rng)
    centre = _perp(pole, rng)
    real = random.Random(seed * 31337 + 0xD7A3A)
    if dramatic:
        # The cameras look along the flight plane and a little down: a band leaning 15 to 32 degrees from it, its
        # core on the low side, crosses the view on most headings.
        lean, turn, off = math.radians(real.uniform(15, 32)), real.uniform(-math.pi, math.pi), real.gauss(0.0, 0.3)
        low = (math.cos(turn) * math.cos(lean), -math.sin(lean), math.sin(turn) * math.cos(lean))
        pole = (math.cos(turn) * math.sin(lean), math.cos(lean), math.sin(turn) * math.sin(lean))
        across = meshes._cross(pole, low)
        centre = meshes._norm(tuple(a * math.cos(off) + b * math.sin(off) for a, b in zip(low, across)))
    side = meshes._cross(pole, centre)
    nebulae = []
    hot = []

    def towards(lon: float, lat: float) -> tuple[float, float, float]:
        return meshes._norm(tuple(centre[k] * math.cos(lon) * math.cos(lat) + side[k] * math.sin(lon) * math.cos(lat)
                                  + pole[k] * math.sin(lat) for k in range(3)))  # type: ignore[arg-type]

    # Emission nebulae are star-forming regions: near the galactic plane.
    for i in range(rng.choice((2, 3, 3, 4))):
        d = towards(rng.uniform(-math.pi, math.pi), rng.gauss(0.0, 0.12))
        radius = rng.uniform(0.18, 0.42) if i else rng.uniform(0.35, 0.6)
        nebulae.append((d, radius, (rng.random(), rng.uniform(0.2, 1.0), rng.uniform(0.3, 1.0), rng.uniform(0, 40))))
        for _ in range(rng.randint(1, 3)):
            off = _perp(d, rng)
            spread = rng.uniform(0, radius * 0.4)
            hot.append((meshes._norm(tuple(d[k] + off[k] * spread for k in range(3))),  # type: ignore[arg-type]
                        rng.uniform(0.004, 0.012)))
    if dramatic:
        # Strung along the band, most of them towards the centre, as from Earth (the Lagoon, the Eagle, Carina) but
        # larger, and one great one off the plane that fills a good part of the view (Orion's).
        nebulae, hot = [], []
        for i in range(real.randint(6, shaders.SKY_NEBULAE)):
            if i:
                d = towards(real.gauss(0.0, 1.1), real.gauss(0.0, 0.09))
                radius = real.uniform(0.04, 0.13)
            else:
                d = towards(real.choice((-1, 1)) * real.uniform(1.3, 2.3), real.choice((-1, 1)) * real.uniform(0.2, 0.35))
                radius = real.uniform(0.38, 0.5)
            nebulae.append((d, radius, (real.uniform(0.35, 1.0), real.uniform(0.2, 0.8), real.uniform(0.3, 1.0),
                                        real.uniform(0, 40))))
            hot.append((d, real.uniform(0.002, 0.004)))
    galaxies = []
    wanted = rng.randint(3, shaders.SKY_GALAXIES)
    for _ in range(64):
        if len(galaxies) >= wanted:
            break
        d = _unit(rng)
        if abs(sum(d[k] * pole[k] for k in range(3))) < 0.35:
            continue  # the band hides what lies behind it
        galaxies.append((d, rng.uniform(0.012, 0.03), (rng.uniform(0, math.pi), rng.uniform(0.25, 0.95),
                                                       rng.uniform(0.5, 1.2), 1.0 if rng.random() < 0.6 else 0.0)))
    if dramatic:  # and one near neighbour, as large as Andromeda would be from a few times closer
        galaxies.insert(0, (towards(real.uniform(-1.2, 1.2), real.choice((-1, 1)) * real.uniform(0.45, 0.6)), real.uniform(0.09, 0.13),
                            (real.uniform(0, math.pi), real.uniform(0.35, 0.7), 1.3, 1.0)))
    return {"pole": pole, "centre": centre, "nebulae": nebulae[:shaders.SKY_NEBULAE],
            "galaxies": galaxies[:shaders.SKY_GALAXIES], "hot": hot[:shaders.SKY_HOT_STARS],
            "band": rng.uniform(0.8, 1.25)}


def sky_stars(seed: int, layout: dict[str, Any], count: int) -> array:
    """Point-sprite stars for a seed's sky: concentrated towards the galaxy band, with a steep magnitude
    distribution (many faint, few bright) and colours from cool orange to hot blue-white. The nebulae's
    young stars come first."""
    rng = random.Random(seed * 104729 + 0x57A5)
    pole, centre = layout["pole"], layout["centre"]
    side = meshes._cross(pole, centre)
    out = array("f")
    for d, halo in layout["hot"]:
        out.extend((*d, 0.75 * 9.0, 0.85 * 9.0, 1.0 * 9.0, 3.2))
    while len(out) < count * 7:
        if rng.random() < 0.55:
            lon = rng.uniform(-math.pi, math.pi)
            lat = rng.gauss(0.0, 0.16 + 0.12 * math.exp(-lon * lon))
            d = meshes._norm(tuple(centre[k] * math.cos(lon) * math.cos(lat) + side[k] * math.sin(lon) * math.cos(lat)
                                   + pole[k] * math.sin(lat) for k in range(3)))  # type: ignore[arg-type]
        else:
            d = _unit(rng)
        # Counts grow steeply towards faint magnitudes, as in a real sky: most stars are near the limit.
        mag = 6.5 * rng.random() ** 0.3  # 0 = brightest
        lum = 10 ** (-0.4 * mag) * 6.0 + 0.04
        t = rng.betavariate(2.2, 2.0)
        if t < 0.5:
            col = tuple(a + (b - a) * t * 2 for a, b in zip((1.0, 0.58, 0.32), (1.0, 0.92, 0.82)))
        else:
            col = tuple(a + (b - a) * (t - 0.5) * 2 for a, b in zip((1.0, 0.92, 0.82), (0.66, 0.78, 1.0)))
        size = 1.25 + min(2.4, lum * 0.45)
        out.extend((*d, col[0] * lum, col[1] * lum, col[2] * lum, size))
    return out[:count * 7]


class Renderer:
    #: The live renderer (weak), so background work such as a landing zone's ground bake can start before
    #: anything is drawn with it.
    current: Any = None

    def __init__(self, ctx: moderngl.Context, config: Any) -> None:
        import weakref

        Renderer.current = weakref.ref(self)
        self.ctx = ctx
        self.config = config
        self.time = 0.0
        self.draw_calls = 0
        self.triangles = 0
        self.ship_paint = "survey"
        prog = ctx.program
        self.mesh_prog = prog(vertex_shader=shaders.MESH_VS, fragment_shader=shaders.MESH_FS)
        self.rock_prog = prog(vertex_shader=shaders.ROCK_VS, fragment_shader=shaders.ROCK_FS)
        self.planet_prog = prog(vertex_shader=shaders.PLANET_VS, fragment_shader=shaders.PLANET_FS)
        self.atmo_prog = prog(vertex_shader=shaders.PLANET_VS, fragment_shader=shaders.ATMO_FS)
        self.star_prog = prog(vertex_shader=shaders.PLANET_VS, fragment_shader=starfx.STAR_FS)
        self.halo_prog = prog(vertex_shader=starfx.HALO_VS, fragment_shader=starfx.HALO_FS)
        self.particle_prog = prog(vertex_shader=starfx.PARTICLE_VS, fragment_shader=starfx.PARTICLE_FS)
        self.sky_prog = prog(vertex_shader=shaders.SKY_VS, fragment_shader=shaders.SKY_FS)
        self.stars_prog = prog(vertex_shader=shaders.STARS_VS, fragment_shader=shaders.STARS_FS)
        self.fx_prog = prog(vertex_shader=shaders.FX_VS, fragment_shader=shaders.FX_FS)
        self.gas_prog = prog(vertex_shader=shaders.FX_VS, fragment_shader=shaders.GAS_FS)
        self.ring_prog = prog(vertex_shader=shaders.RING_VS, fragment_shader=shaders.RING_FS)
        self.disc_prog = prog(vertex_shader=shaders.RING_VS, fragment_shader=shaders.DISC_FS)
        self.terrain_prog = prog(vertex_shader=shaders.TERRAIN_VS, fragment_shader=shaders.TERRAIN_FS)
        self.lit_programs = (self.mesh_prog, self.rock_prog, self.planet_prog, self.terrain_prog)

        self.models: dict[Any, GpuMesh] = {}
        self.dynamic_models = LRU(48, self._drop_mesh)
        sphere = meshes.uv_sphere(48, 96)
        self.sphere = GpuMesh(ctx, sphere, {"planet": self.planet_prog, "atmo": self.atmo_prog,
                                            "star": self.star_prog, "mesh": self.mesh_prog})
        self.raytracer: raytrace.RayTracer | None = None
        self._raytrace_failed = False
        self._raytrace_share = True  # False once sharing memory with OpenGL failed while playing
        self._tracing = False  # this frame's models are queued, to be traced and drawn by finish()
        self._model_queue: list[tuple] = []
        self._light = DEEP_SPACE_LIGHT
        self._ambient = (SPACE_SKY, SPACE_GROUND)
        self.trace_shadows = True  # for this frame: False where the light isn't outside (see begin)
        for p in (self.mesh_prog, self.rock_prog):
            set_uniform(p, "u_rt", 0.0)
            set_uniform(p, "u_rt_light", raytrace.UNITS[0])
            set_uniform(p, "u_rt_reflect", raytrace.UNITS[1])
        self.rocks = []
        for v in range(ROCK_VARIANTS):
            data = meshes.asteroid(1000 + v * 7919, detail=3)
            vbo = ctx.buffer(data.vertices.tobytes())
            ibo = ctx.buffer(data.indices.tobytes())
            self.rocks.append((vbo, ibo, len(data.indices)))
        self.rock_inst = ctx.buffer(reserve=4 * 11 * 512, dynamic=True)
        self.rock_vaos = [ctx.vertex_array(self.rock_prog, [(vbo, "3f 3f 24x", "in_pos", "in_normal"),
                                                            (self.rock_inst, "3f 4f 3f 4x/i", "i_offset", "i_rot",
                                                             "i_color")],
                                           index_buffer=ibo, index_element_size=4)
                          for vbo, ibo, _ in self.rocks]
        self._rock_batches: list[list[float]] = [[] for _ in range(ROCK_VARIANTS)]

        # Background stars: fixed directions with colours and sizes.
        rng = random.Random(0x57A5)
        stars = array("f")
        for i in range(STAR_COUNT):
            d = meshes._norm((rng.gauss(0, 1), rng.gauss(0, 1) * 0.75, rng.gauss(0, 1)))
            temp = rng.random()
            col = (1.0, 0.72, 0.5) if temp < 0.2 else (0.7, 0.82, 1.0) if temp > 0.75 else (1.0, 0.96, 0.9)
            b = rng.random() ** 6 * 6.0 + 0.15
            size = 1.4 + rng.random() ** 8 * 3.5
            stars.extend((*d, col[0] * b, col[1] * b, col[2] * b, size))
        self.star_vbo = ctx.buffer(stars.tobytes())
        self.star_vao = ctx.vertex_array(self.stars_prog, [(self.star_vbo, "3f 4f", "in_dir", "in_color")])
        self.sky_vao = ctx.vertex_array(self.sky_prog, [])
        self.sky_cube_prog = prog(vertex_shader=shaders.SKY_VS, fragment_shader=shaders.SKY_CUBE_FS)
        self.sky_cube_vao = ctx.vertex_array(self.sky_cube_prog, [])
        self.sky_cube: moderngl.TextureCube | None = None
        # Tiling value noise for terrain detail: random bytes, smoothed by bilinear filtering and mipmaps.
        noise_rng = random.Random(0x7E55)
        self.noise_tex = ctx.texture((256, 256), 1, bytes(noise_rng.getrandbits(8) for _ in range(256 * 256)))
        self.noise_tex.repeat_x = self.noise_tex.repeat_y = True
        self.noise_tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        self.noise_tex.build_mipmaps()
        # Tiling 3D value noise for the per-frame procedural shaders (``shaders.NOISE_TEX``). Linear filtering
        # without mipmaps: the shader bends the sample point to get smoothstep interpolation, as hashing did.
        n = shaders.NOISE3D_SIZE
        self.noise3d = ctx.texture3d((n, n, n), 1, random.Random(0x3D5E).randbytes(n * n * n))
        self.noise3d.repeat_x = self.noise3d.repeat_y = self.noise3d.repeat_z = True
        self.noise3d.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.noise3d_programs = (self.planet_prog, self.star_prog, self.gas_prog, self.disc_prog, self.halo_prog)
        self._sky_key: tuple | None = None
        # The astronomical style's sky (``gfx.astrosky``), made on first use; the Solar System's is built here.
        self.astro: Any = None
        self.dso: Any = None  # gfx.dsoview.DeepSkyView, made at the first real sky
        self._sol_builder: Any = None
        # Deep-space ambient: follows the colours of the last baked nebula sky.
        self.space_ambient = (SPACE_SKY, SPACE_GROUND)
        #: Stars drawn this frame on screen, for the light shafts: (u, v, radius in heights, radius in px).
        #: Emptied by the window at the start of each frame.
        self.lights: list[tuple[float, float, float, float]] = []
        self.style_programs = {"mesh": self.mesh_prog, "rock": self.rock_prog, "planet": self.planet_prog,
                               "terrain": self.terrain_prog}

        self.fx_vbo = ctx.buffer(reserve=FX_CAPACITY * 6 * 9 * 4, dynamic=True)
        self.fx_vao = ctx.vertex_array(self.fx_prog, [(self.fx_vbo, "3f 2f 4f", "in_pos", "in_uv", "in_color")])
        self.halo_vbo = ctx.buffer(reserve=6 * 9 * 4, dynamic=True)
        self.halo_vao = ctx.vertex_array(self.halo_prog, [(self.halo_vbo, "3f 2f 16x", "in_pos", "in_uv")])
        corners = array("f", (-1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1))
        self.particle_corners = ctx.buffer(corners.tobytes())
        self._particle_level = detail(self.config, "effects")
        instances = particle_instances(self._particle_level)
        self.particle_inst = ctx.buffer(instances.tobytes())
        self.particle_count = len(instances) // 5
        self.particle_vao = ctx.vertex_array(self.particle_prog, [
            (self.particle_corners, "2f", "in_corner"), (self.particle_inst, "4f 1f/i", "in_seed", "in_kind")])
        self.gas_vbo = ctx.buffer(reserve=6 * 9 * 4, dynamic=True)
        self.gas_vao = ctx.vertex_array(self.gas_prog, [(self.gas_vbo, "3f 2f 4f", "in_pos", "in_uv", "in_color")])
        self._fx = array("f")
        self._fx_count = 0
        # Soft glows (big blurry puffs such as the galaxy cloud) go to a half-resolution buffer without MSAA:
        # additive blending into the 4x MSAA HDR target was the cost, and they have no edges to antialias.
        self._soft = array("f")
        self._soft_count = 0
        self.soft_prog = prog(vertex_shader=shaders.FULLSCREEN_VS, fragment_shader=shaders.SOFT_COMPOSITE_FS)
        self.soft_vao = ctx.vertex_array(self.soft_prog, [])
        from starbound_remastered.gfx.warpfx import WARP_FS

        self.warp_prog = prog(vertex_shader=shaders.FULLSCREEN_FAR_VS, fragment_shader=WARP_FS)
        self.warp_vao = ctx.vertex_array(self.warp_prog, [])
        self.soft_tex: moderngl.Texture | None = None
        self.cloud_prog = prog(vertex_shader=shaders.CLOUD_VS, fragment_shader=shaders.FX_FS)
        self.cloud_corners = ctx.buffer(array("f", (-1, -1, 1, -1, -1, 1, 1, 1)).tobytes())
        self._clouds: dict[Any, tuple[int, moderngl.Buffer, moderngl.VertexArray]] = {}
        self._cloud_draws: list[tuple[moderngl.VertexArray, int, tuple, float, float]] = []
        self.soft_fbo: moderngl.Framebuffer | None = None

        ring = array("f")
        n = 256
        for i in range(n + 1):
            ring.extend((i / n, -1.0, i / n, 1.0))
        self.ring_vbo = ctx.buffer(ring.tobytes())
        self.ring_vao = ctx.vertex_array(self.ring_prog, [(self.ring_vbo, "2f", "in_pos")])
        self.disc_vao = ctx.vertex_array(self.disc_prog, [(self.ring_vbo, "2f", "in_pos")])
        self.ring_vertices = (n + 1) * 2
        self._deferred: list[Callable[[], None]] = []
        self.view: FrameView | None = None
        self.extras: list[Any] = []
        # Baked textures: planet maps now, surface materials through the terrain painter.
        self.gpu = gpu.current(ctx)
        self.bakery = Bakery(ctx, self.gpu.vram_mb)
        self.planet_maps = PlanetAtlas(ctx, self.bakery, detail(config, "texture_quality"))
        self.detail = DetailTextures(self.bakery)
        self.globe = DetailTextures(self.bakery, texpack.GLOBE_LAYERS, GLOBE_UNITS, texpack.globe_size, "texpack-globe")
        for name, unit in zip(("u_albedo_map", "u_grad_map", "u_cloud_map"), PLANET_UNITS):
            set_uniform(self.planet_prog, name, unit)

    # Lifetime ------------------------------------------------------------------------------------------
    def _drop_mesh(self, mesh: GpuMesh) -> None:
        if self.raytracer is not None:
            self.raytracer.forget(mesh)
        mesh.release()

    def release(self) -> None:
        self._stop_raytracing()
        for extra in self.extras:
            extra.release()
        self.extras = []
        self.bakery.release()
        self.planet_maps.release()
        self.detail.release()
        self.globe.release()
        for m in self.models.values():
            m.release()
        self.models = {}
        self.dynamic_models.release_all()
        self.noise_tex.release()
        self.noise3d.release()
        for _, vbo, vao in self._clouds.values():
            vao.release()
            vbo.release()
        self._clouds = {}
        self.cloud_corners.release()
        if self.soft_fbo is not None:
            self.soft_fbo.release()
            self.soft_tex.release()  # type: ignore[union-attr]
            self.soft_fbo = self.soft_tex = None
        if self.sky_cube is not None:
            self.sky_cube.release()
            self.sky_cube = None
            self._sky_key = None
        if self.astro is not None:
            self.astro.release()
            self.astro = None
        if self.dso is not None:
            self.dso.release()
            self.dso = None
        if self._sol_builder is not None:
            self._sol_builder.close()
            self._sol_builder = None
        self.sphere.release()
        for vao in self.rock_vaos:
            vao.release()
        for vbo, ibo, _ in self.rocks:
            vbo.release()
            ibo.release()
        for obj in (self.rock_inst, self.star_vao, self.star_vbo, self.sky_vao, self.fx_vao, self.fx_vbo,
                    self.gas_vao, self.gas_vbo, self.ring_vao, self.disc_vao, self.ring_vbo):
            obj.release()
        self.warp_vao.release()
        self.warp_prog.release()
        for p in (self.mesh_prog, self.rock_prog, self.planet_prog, self.atmo_prog, self.star_prog, self.sky_prog,
                  self.stars_prog, self.fx_prog, self.gas_prog, self.ring_prog, self.disc_prog, self.terrain_prog):
            p.release()
        for obj in (self.halo_vao, self.halo_vbo, self.particle_vao, self.particle_inst, self.particle_corners,
                    self.halo_prog, self.particle_prog):
            obj.release()

    def model_mesh(self, key: Any, build: Callable[[], meshes.MeshData], dynamic: bool = False) -> GpuMesh:
        if not dynamic:
            mesh = self.models.get(key)
            if mesh is None:
                mesh = GpuMesh(self.ctx, build(), {"mesh": self.mesh_prog})
                self.models[key] = mesh
            return mesh
        return self.dynamic_models.fetch(key, lambda: GpuMesh(self.ctx, build(), {"mesh": self.mesh_prog}))

    def player_ship(self) -> GpuMesh:
        """The player's ship in its paint (``ship_paint``: the scenes of a flight set it)."""
        paint = self.ship_paint
        return self.model_mesh(("ship", paint), lambda: meshes.player_ship(paint=paint))

    # Frame ------------------------------------------------------------------------------------------------
    def begin(self, view: FrameView, time: float, light: tuple | None = None,
              sky: tuple[float, float, float] | None = None,
              ground: tuple[float, float, float] | None = None) -> None:
        """Start a frame. ``sky``/``ground`` are the hemisphere ambient; left out, deep space's own
        (tinted by the nebula sky last baked)."""
        if sky is None:
            sky = self.space_ambient[0]
        if ground is None:
            ground = self.space_ambient[1]
        self._draw_queue()  # normally empty: finish() drew it
        self._tracing = self._raytracing_on()
        self._ambient = (sky, ground)
        self.trace_shadows = True
        self.view = view
        self.planet_maps.quality = detail(self.config, "texture_quality")
        self.time = time
        self.draw_calls = 0
        self.triangles = 0
        vp = mathx.to_bytes(depth.gpu(self.ctx, view.view_proj))
        for p in (self.mesh_prog, self.rock_prog, self.planet_prog, self.atmo_prog, self.star_prog, self.fx_prog,
                  self.gas_prog, self.ring_prog, self.disc_prog, self.terrain_prog, self.halo_prog,
                  self.particle_prog):
            set_uniform(p, "u_vp", vp)
            set_uniform(p, "u_eye", view.eye)
        for p in self.lit_programs:
            set_uniform(p, "u_sky_color", sky)
            set_uniform(p, "u_ground_color", ground)
        self.set_light(*(light or DEEP_SPACE_LIGHT))
        self.noise_tex.use(NOISE_UNIT)
        for p in (self.mesh_prog, self.terrain_prog):
            set_uniform(p, "u_noise", NOISE_UNIT)
        set_uniform(self.mesh_prog, "u_detail", QUALITY_DETAIL.get(self.config.quality, 0.7))
        rim = rim_color(sky)
        for name, prog in self.style_programs.items():
            wrap, rim_gain = STYLE[name]
            set_uniform(prog, "u_wrap", wrap)
            set_uniform(prog, "u_paint", PAINT)
            set_uniform(prog, "u_rim_color", tuple(c * rim_gain for c in rim))
        set_uniform(self.rock_prog, "u_bump", ROCK_BUMP.get(self.config.quality, 1.0))
        set_uniform(self.mesh_prog, "u_env_cube", 5)
        set_uniform(self.mesh_prog, "u_env", 0.0)  # until this frame's sky is drawn
        hd = 1.0 if self.detail.bind(self.config) else 0.0
        for p in (self.mesh_prog, self.rock_prog):
            set_uniform(p, "u_hd", hd)
            set_uniform(p, "u_detail_lh", DETAIL_UNITS[0])
            set_uniform(p, "u_detail_n", DETAIL_UNITS[1])
        set_uniform(self.planet_prog, "u_hd", 1.0 if self.globe.bind(self.config) else 0.0)
        set_uniform(self.planet_prog, "u_detail_lh", GLOBE_UNITS[0])
        set_uniform(self.planet_prog, "u_detail_n", GLOBE_UNITS[1])
        self.noise3d.use(NOISE3D_UNIT)
        for p in self.noise3d_programs:
            set_uniform(p, "u_noise3d", NOISE3D_UNIT)
        self.ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        self.ctx.disable(moderngl.BLEND)

    def set_light(self, direction: tuple[float, float, float], color: tuple[float, float, float]) -> None:
        self._light = (direction, color)
        for p in (*self.lit_programs, self.atmo_prog, self.disc_prog):
            set_uniform(p, "u_light_dir", direction)
            set_uniform(p, "u_light_color", color)

    def finish(self) -> None:
        """Draw everything deferred (transparent and additive passes), in order."""
        ctx = self.ctx
        traced = self._tracing and self._trace()
        self._draw_queue()
        self._tracing = False
        ctx.disable(moderngl.CULL_FACE)
        ctx.enable(moderngl.BLEND | moderngl.DEPTH_TEST)
        fbo = ctx.fbo
        fbo.depth_mask = False
        for draw in self._deferred:
            draw()
        self._deferred = []
        self.flush_rocks()
        if traced:
            self._set_traced(0.0)
        self._flush_fx()
        fbo.depth_mask = True
        self._flush_soft()
        ctx.disable(moderngl.BLEND | moderngl.DEPTH_TEST | moderngl.CULL_FACE)

    # Ray tracing ------------------------------------------------------------------------------------------
    def _raytracing_on(self) -> bool:
        if not getattr(self.config, "ray_tracing", False):
            if self.raytracer is not None:
                self._stop_raytracing()
            if self._raytrace_failed:  # switching it on again tries again
                self._raytrace_failed, raytrace.unavailable = False, ""
            return False
        if self.raytracer is None and not self._raytrace_failed:
            self.raytracer = raytrace.create(self.ctx.extensions, self._raytrace_share)
            self._raytrace_failed = self.raytracer is None
        return self.raytracer is not None

    def _stop_raytracing(self) -> None:
        if self.raytracer is not None:
            tracer, self.raytracer = self.raytracer, None
            tracer.release()

    def _set_traced(self, value: float) -> None:
        for p in (self.mesh_prog, self.rock_prog):
            set_uniform(p, "u_rt", value)

    def _trace(self) -> bool:
        """Trace the queued models and rocks. Any failure turns ray tracing off, not the game."""
        x, y, w, h = self.ctx.viewport
        if self.view is None or self.raytracer is None or (x, y) != (0, 0):
            return False
        items = [raytrace.Instance(mesh, mesh.geometry, matrix, tint, True,
                                   tuple(c * gain for c in emissive), *light)
                 for light, (mesh, matrix, tint, emissive, gain, *_) in self._model_queue]
        for v, inst in enumerate(self._rock_batches):
            for i in range(0, len(inst), 10):
                px, py, pz, size, yaw, tilt, _, *color = inst[i:i + 10]
                items.append(raytrace.Instance(("rock", v), lambda v=v: self._rock_geometry(v),
                                               rock_matrix(px, py, pz, size, yaw, tilt), tuple(color), False,
                                               (0.0, 0.0, 0.0), *self._light))
        if not items:
            return False
        try:
            self.raytracer.trace(self.view, (w, h), items, *self._ambient, self.trace_shadows)
        except Exception as error:  # noqa: BLE001 - driver errors of every kind
            log.exception("Ray tracing stopped")
            if getattr(self.raytracer, "share", False):
                self._raytrace_share = False  # start again next frame, copying
            else:
                raytrace.unavailable = f"it stopped working ({type(error).__name__})"
                self._raytrace_failed = True
            try:
                self._stop_raytracing()
            except Exception:  # noqa: BLE001
                log.exception("Ray tracing did not shut down cleanly")
            return False
        self._set_traced(1.0)
        return True

    def _rock_geometry(self, variant: int) -> tuple[bytes, bytes]:
        vbo, ibo, _ = self.rocks[variant]
        return vbo.read(), ibo.read()

    def _draw_queue(self) -> None:
        if not self._model_queue:
            return
        queue, self._model_queue = self._model_queue, []
        self.ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        self.ctx.disable(moderngl.BLEND)
        after = current = self._light
        for light, args in queue:
            if light != current:
                self.set_light(*light)
                current = light
            self._draw_model(*args)
        if current != after:
            self.set_light(*after)

    def glow_cloud(self, key: Any, puffs: Any, focus: tuple[float, float], radius: float, gain: float) -> None:
        """A large static set of soft glows, kept on the GPU under ``key``.

        ``puffs`` is a sequence of objects with x, h, z, size, color (linear rgb) and density; it may grow
        (the buffer is rebuilt when its length changes). Puffs fade out towards ``radius`` around ``focus``
        (x, z). Drawn with the soft glows at half resolution."""
        entry = self._clouds.get(key)
        if entry is None or entry[0] != len(puffs):
            if entry is not None:
                entry[2].release()
                entry[1].release()
            data = array("f")
            for p in puffs:
                data.extend((p.x, p.h, p.z, p.size, p.color[0], p.color[1], p.color[2], p.density))
            if not data:
                return
            vbo = self.ctx.buffer(data.tobytes())
            vao = self.ctx.vertex_array(self.cloud_prog, [(self.cloud_corners, "2f", "in_corner"),
                                                          (vbo, "4f 4f/i", "i_pos_size", "i_color_density")])
            entry = (len(puffs), vbo, vao)
            self._clouds[key] = entry
            while len(self._clouds) > 4:
                old_key = next(iter(self._clouds))
                _, old_vbo, old_vao = self._clouds.pop(old_key)
                old_vao.release()
                old_vbo.release()
        self._cloud_draws.append((entry[2], entry[0], focus, radius, gain))

    def _flush_soft(self) -> None:
        if (not self._soft_count and not self._cloud_draws) or self.view is None:
            self._cloud_draws = []
            self._soft = array("f")
            self._soft_count = 0
            return
        ctx = self.ctx
        scene_fbo = ctx.fbo
        w, h = scene_fbo.viewport[2], scene_fbo.viewport[3]
        size = (max(1, w // 2), max(1, h // 2))
        if self.soft_tex is None or self.soft_tex.size != size:
            if self.soft_fbo is not None:
                self.soft_fbo.release()
                self.soft_tex.release()  # type: ignore[union-attr]
            self.soft_tex = ctx.texture(size, 4, dtype="f2")
            self.soft_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self.soft_fbo = ctx.framebuffer(color_attachments=[self.soft_tex])
        assert self.soft_fbo is not None and self.soft_tex is not None
        self.soft_fbo.use()
        self.soft_fbo.clear(0.0, 0.0, 0.0, 0.0)
        ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.ONE, moderngl.ONE
        view = self.view
        if self._cloud_draws:
            p = self.cloud_prog
            set_uniform(p, "u_vp", mathx.to_bytes(depth.gpu(ctx, view.view_proj)))
            set_uniform(p, "u_right", view.right)
            set_uniform(p, "u_up", view.up)
            for vao, count, focus, radius, gain in self._cloud_draws:
                set_uniform(p, "u_focus", focus)  # same space as the puff positions
                set_uniform(p, "u_radius", radius)
                set_uniform(p, "u_gain", gain)
                vao.render(moderngl.TRIANGLE_STRIP, vertices=4, instances=count)
            self._cloud_draws = []
        if self._soft_count:
            raw = self._soft.tobytes()
            if len(raw) > self.fx_vbo.size:
                self.fx_vbo.orphan(len(raw))
            self.fx_vbo.write(raw)
            self.fx_vao.render(moderngl.TRIANGLES, vertices=self._soft_count * 6)
        scene_fbo.use()
        self.soft_tex.use(4)
        set_uniform(self.soft_prog, "u_src", 4)
        self.soft_vao.render(moderngl.TRIANGLES, vertices=3)
        self.draw_calls += 2
        self._soft = array("f")
        self._soft_count = 0

    # Backdrop -----------------------------------------------------------------------------------------------
    def sky(self, view: FrameView, seed: int, nebula: tuple[str, str] = ("violet", "teal"), strength: float = 1.0,
            stars: float = 1.0, beta: float = 0.0, vdir: tuple[float, float, float] = (1.0, 0.0, 0.0)) -> None:
        """The backdrop. ``beta`` and ``vdir``: the cruise drive's speed (fraction of c) and direction of travel,
        for relativistic aberration and Doppler shift (``shaders.RELATIVITY``)."""
        ctx = self.ctx
        for prog_ in (self.sky_cube_prog, self.stars_prog):
            set_uniform(prog_, "u_beta", float(beta))
            set_uniform(prog_, "u_vdir", vdir)
        ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        key = (seed, tuple(nebula), round(strength, 3), detail(self.config, "star_density"), not self.astronomical)
        if key != self._sky_key:
            self._bake_sky(seed, nebula, strength)
            self._sky_key = key
        p = self.sky_cube_prog
        aspect = view.size[0] / max(1, view.size[1])
        t = math.tan(view.fov / 2)
        set_uniform(p, "u_right", view.right)
        set_uniform(p, "u_up", view.up)
        set_uniform(p, "u_forward", view.forward)
        set_uniform(p, "u_tan", (t * aspect, t))
        set_uniform(p, "u_sky", 5)
        set_uniform(p, "u_sky_gain", 1.0)
        assert self.sky_cube is not None
        self.sky_cube.use(5)
        self.sky_cube_vao.render(moderngl.TRIANGLES, vertices=3)
        self.set_env(ENV_REFLECT.get(self.config.quality, 0.8))
        if stars > 0:
            rot = list(view.view)
            rot[12] = rot[13] = rot[14] = 0.0
            set_uniform(self.stars_prog, "u_vp_rot", mathx.to_bytes(depth.gpu(ctx, mathx.mul(view.proj, tuple(rot)))))
            set_uniform(self.stars_prog, "u_point_scale", max(1.0, view.size[1] / 1080.0) * stars)
            ctx.enable(moderngl.PROGRAM_POINT_SIZE | moderngl.BLEND)
            ctx.blend_func = moderngl.ONE, moderngl.ONE
            count = STAR_COUNT if detail(self.config, "star_density") != "low" else STAR_COUNT // 2
            self.star_vao.render(moderngl.POINTS, vertices=count)
            ctx.disable(moderngl.BLEND)
        self.draw_calls += 2
        ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)

    @property
    def astronomical(self) -> bool:
        """The astronomical visual style is chosen (the cinematic one otherwise)."""
        return getattr(self.config, "visual_style", "cinematic") == "astronomical"

    def astro_sky(self, view: FrameView, spec: Any, beta: float = 0.0,
                  vdir: tuple[float, float, float] = (1.0, 0.0, 0.0), stars: bool = True) -> None:
        """The astronomical style's backdrop: ``spec`` (``sim.sky.SkySpec``) is baked when new (one cube face a
        frame once a sky is showing) and drawn with its stars."""
        from starbound_remastered.gfx.astrosky import AstroSky

        ctx = self.ctx
        if self.astro is None:
            self.astro = AstroSky(ctx, self.config)
        astro = self.astro
        astro.set(spec)
        astro.step()
        ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        p = self.sky_cube_prog
        set_uniform(p, "u_beta", float(beta))
        set_uniform(p, "u_vdir", vdir)
        aspect = view.size[0] / max(1, view.size[1])
        t = math.tan(view.fov / 2)
        set_uniform(p, "u_right", view.right)
        set_uniform(p, "u_up", view.up)
        set_uniform(p, "u_forward", view.forward)
        set_uniform(p, "u_tan", (t * aspect, t))
        set_uniform(p, "u_sky", 5)
        set_uniform(p, "u_sky_gain", 1.0 if self.astronomical else CINEMATIC_REAL_SKY_GAIN)
        astro.front.use(5)
        self.sky_cube_vao.render(moderngl.TRIANGLES, vertices=3)
        # Meshes reflect this sky: dark, as space is.
        set_uniform(self.mesh_prog, "u_env", ENV_REFLECT.get(self.config.quality, 0.8))
        if stars:
            astro.draw_stars(view, beta, vdir)
        self.space_ambient = (SPACE_SKY, SPACE_GROUND)
        self.draw_calls += 2
        ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)

    def sol_sky(self, view: FrameView, beta: float = 0.0, vdir: tuple[float, float, float] = (1.0, 0.0, 0.0),
                system_id: str = "sol", observer_pc: tuple[float, float, float] = (0.0, 0.0, 0.0),
                deep_sky_saturation: float | None = None, deep_sky_gain: float = 1.0) -> None:
        """The real sky seen from the Solar System, or from another star system of the Milky Way
        (``observer_pc``: parsecs from the Sun, equatorial). The sky is rebuilt on a worker thread when the
        observer moves a thousandth of a parsec (206 AU), or arrives in another system."""
        from starbound_remastered.gfx.astrosky import SkyBuilder
        from starbound_remastered.sim import sky

        if self._sol_builder is None:
            self._sol_builder = SkyBuilder()
        quality = detail(self.config, "star_density")
        obs = tuple(round(float(c), 3) for c in observer_pc)
        spec = self._sol_builder.want(("sol", system_id, obs, sky.STAR_LIMIT.get(quality, 8.5)),
                                      lambda: sky.sol_sky(quality, obs, system_id))
        if spec is None:
            self.sky(view, 17, ("indigo", "violet"), 1.0, beta=beta, vdir=vdir)
            return
        self.astro_sky(view, spec, beta, vdir)
        if beta <= 1e-4:
            if not self.astronomical:  # the cinematic style: the deep sky as in a long exposure, in full colour
                deep_sky_gain *= CINEMATIC_DEEP_SKY_GAIN
                deep_sky_saturation = 1.0 if deep_sky_saturation is None else deep_sky_saturation
            self.deep_sky(view, observer_pc, gain=deep_sky_gain, saturation=deep_sky_saturation)

    def deep_sky(self, view: FrameView, observer_pc: tuple[float, float, float] = (0.0, 0.0, 0.0),
                 gain: float = 1.0, saturation: float | None = None) -> None:
        """The deep-sky objects (``sim.dso``) at their real surface brightness (``gain``: an exposure)."""
        from starbound_remastered.gfx.dsoview import DeepSkyView

        if self.dso is None:
            self.dso = DeepSkyView(self.ctx)
        self.dso.draw(view, observer_pc, gain, saturation)
        self.draw_calls += len(self.dso.drawn)

    def _follow_effects_setting(self) -> None:
        """Rebuild the particle instances when the volumetric-effects setting changes their number."""
        level = detail(self.config, "effects")
        if level == self._particle_level:
            return
        instances = particle_instances(level)
        self.particle_vao.release()
        self.particle_inst.release()
        self.particle_inst = self.ctx.buffer(instances.tobytes())
        self.particle_count = len(instances) // 5
        self.particle_vao = self.ctx.vertex_array(self.particle_prog, [
            (self.particle_corners, "2f", "in_corner"), (self.particle_inst, "4f 1f/i", "in_seed", "in_kind")])
        self._particle_level = level

    def set_env(self, amount: float) -> None:
        """How much of the baked sky (bound since ``sky()``) lit meshes reflect: 0 indoors or under a sky
        of its own, where the space nebula would be the wrong thing to see."""
        if self.sky_cube is None:
            amount = 0.0
        set_uniform(self.mesh_prog, "u_env", amount)

    # Cube faces as (forward, right, up) so that d = forward + right*u + up*v matches GL's face layout.
    _CUBE_FACES = (((1, 0, 0), (0, 0, -1), (0, -1, 0)), ((-1, 0, 0), (0, 0, 1), (0, -1, 0)),
                   ((0, 1, 0), (1, 0, 0), (0, 0, 1)), ((0, -1, 0), (1, 0, 0), (0, 0, -1)),
                   ((0, 0, 1), (1, 0, 0), (0, -1, 0)), ((0, 0, -1), (-1, 0, 0), (0, -1, 0)))

    def _bake_sky(self, seed: int, nebula: tuple[str, str], strength: float) -> None:
        """Render the procedural nebula into a cubemap once: the per-pixel noise is too costly per frame."""
        ctx = self.ctx
        dramatic = not self.astronomical
        size = (CINEMATIC_SKY_FACE if dramatic else SKY_FACE).get(detail(self.config, "star_density"), 1024)
        previous = ctx.fbo
        if self.sky_cube is None or self.sky_cube.size != (size, size):
            if self.sky_cube is not None:
                self.sky_cube.release()
            self.sky_cube = ctx.texture_cube((size, size), 3, dtype="f2", internal_format=R11F_G11F_B10F)
        face_tex = ctx.texture((size, size), 3, dtype="f2")
        fbo = ctx.framebuffer(color_attachments=[face_tex])
        fbo.use()
        copy = ctx.buffer(reserve=size * size * 6)  # by way of a buffer the pixels never leave the card
        p = self.sky_prog
        quality = detail(self.config, "star_density")
        layout = sky_layout(seed, dramatic)
        set_uniform(p, "u_real", 1.0 if dramatic else 0.0)
        set_uniform(p, "u_tan", (1.0, 1.0))
        set_uniform(p, "u_seed", float(seed % 997) * 0.37)
        set_uniform(p, "u_gal_pole", layout["pole"])
        set_uniform(p, "u_gal_centre", layout["centre"])
        set_uniform(p, "u_band", layout["band"])
        set_uniform(p, "u_detail", 0 if quality == "low" else 1)
        set_uniform(p, "u_texel", (math.pi / 2) / size)

        def vec4s(rows: list, n: int) -> bytes:
            flat = array("f")
            for row in rows[:n]:
                flat.extend(row)
            flat.extend([0.0] * (4 * n - len(flat)))
            return flat.tobytes()

        set_uniform(p, "u_neb", vec4s([(*d, r) for d, r, _ in layout["nebulae"]], shaders.SKY_NEBULAE))
        set_uniform(p, "u_neb_mix", vec4s([m for _, _, m in layout["nebulae"]], shaders.SKY_NEBULAE))
        set_uniform(p, "u_gal", vec4s([(*d, r) for d, r, _ in layout["galaxies"]], shaders.SKY_GALAXIES))
        set_uniform(p, "u_gal_shape", vec4s([sh for _, _, sh in layout["galaxies"]], shaders.SKY_GALAXIES))
        set_uniform(p, "u_hot", vec4s([(*d, r) for d, r in layout["hot"]], shaders.SKY_HOT_STARS))
        self.noise3d.use(NOISE3D_UNIT)
        set_uniform(p, "u_noise3d", NOISE3D_UNIT)
        # The point stars follow this sky's galaxy.
        self.star_vbo.write(sky_stars(seed, layout, STAR_COUNT).tobytes())
        set_uniform(p, "u_neb_a", linear(nebula[0], 0.09))
        set_uniform(p, "u_neb_b", linear(nebula[1], 0.06))
        set_uniform(p, "u_neb_strength", (strength if self.config.quality != "low" else strength * 0.6))
        for face, (forward, right, up) in enumerate(self._CUBE_FACES):
            set_uniform(p, "u_forward", forward)
            set_uniform(p, "u_right", right)
            set_uniform(p, "u_up", up)
            self.sky_vao.render(moderngl.TRIANGLES, vertices=3)
            fbo.read_into(copy, components=3, dtype="f2")
            self.sky_cube.write(face, copy)
        copy.release()
        fbo.release()
        face_tex.release()
        previous.use()
        # Mipmaps for blurred reflections; the backdrop itself samples level 0 (its derivatives are tiny).
        self.sky_cube.build_mipmaps()
        self.sky_cube.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        a, b = linear(nebula[0], 1.0), linear(nebula[1], 1.0)
        k = min(1.0, strength) * (0.25 if dramatic else 1.0)  # little of the hint colours in that sky
        self.space_ambient = (tuple(s + 0.018 * k * c for s, c in zip(SPACE_SKY, a)),  # type: ignore[assignment]
                              tuple(g + 0.010 * k * c for g, c in zip(SPACE_GROUND, b)))
        self.draw_calls += 6

    # Meshes -------------------------------------------------------------------------------------------------
    def model(self, mesh: GpuMesh, matrix: mathx.Mat4, tint: tuple[float, float, float] = (1.0, 1.0, 1.0),
              emissive: tuple[float, float, float] = (0.0, 0.0, 0.0), emissive_gain: float = 0.0, wear: float = 0.15,
              flash: float = 0.0, flash_color: tuple[float, float, float] = (1.0, 0.3, 0.2),
              panels: float | None = None) -> None:
        """Draw a mesh. ``panels`` overrides the mesh's hull plating (``meshes.PANELS``): the same station
        model as the Ninefold Bastion, say."""
        args = (mesh, matrix, tint, emissive, emissive_gain, wear, flash, flash_color,
                mesh.panels if panels is None else panels)
        if self._tracing:
            self._model_queue.append((self._light, args))
        else:
            self._draw_model(*args)

    def _draw_model(self, mesh: GpuMesh, matrix: mathx.Mat4, tint: tuple, emissive: tuple, emissive_gain: float,
                    wear: float, flash: float, flash_color: tuple, panels: float) -> None:
        p = self.mesh_prog
        set_uniform(p, "u_model", mathx.to_bytes(matrix))
        set_uniform(p, "u_tint", tint)
        set_uniform(p, "u_emissive_color", emissive)
        set_uniform(p, "u_emissive_gain", emissive_gain)
        set_uniform(p, "u_wear", wear)
        set_uniform(p, "u_flash", flash)
        set_uniform(p, "u_flash_color", flash_color)
        set_uniform(p, "u_panels", panels)
        mesh.render("mesh")
        self.draw_calls += 1
        self.triangles += mesh.count // 3

    def rock(self, p: tuple[float, float, float], radius: float, yaw: float, tilt: float, seed: int,
             color: tuple[float, float, float]) -> None:
        self._rock_batches[seed % ROCK_VARIANTS].extend((p[0], p[1], p[2], radius, yaw, tilt, (seed % 97) * 0.13,
                                                          *color))

    def flush_rocks(self) -> None:
        ctx = self.ctx
        ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        ctx.disable(moderngl.BLEND)
        ctx.fbo.depth_mask = True
        for v, inst in enumerate(self._rock_batches):
            if not inst:
                continue
            count = len(inst) // 10
            data = array("f")
            for i in range(count):
                data.extend(inst[i * 10:i * 10 + 10])
                data.append(0.0)
            raw = data.tobytes()
            if len(raw) > self.rock_inst.size:
                self.rock_inst.orphan(len(raw) * 2)
            self.rock_inst.write(raw)
            self.rock_vaos[v].render(moderngl.TRIANGLES, vertices=self.rocks[v][2], instances=count)
            self.draw_calls += 1
            self.triangles += self.rocks[v][2] // 3 * count
            inst.clear()

    # Worlds -------------------------------------------------------------------------------------------------
    def planet(self, profile: Any, seed: int, radius: float, p: tuple[float, float, float], spin: float = 0.0,
               tilt: float = 0.3, lights: bool = False) -> None:
        """A procedural world. ``lights``: it has outposts, whose lights show on its night side."""
        params = planet_params(profile, seed)
        if self.config.quality == "low" and params["clouds"] > 0:
            params = {**params, "clouds": params["clouds"] * 0.7}
        prog = self.planet_prog
        model = mathx.model(*p, size=radius)
        set_uniform(prog, "u_model", mathx.to_bytes(model))
        # A real obliquity: the pole tilted by ``tilt`` from the plane's normal and fixed in space, the world
        # turning about it (the 6DOF view turns it the same way: ``sim.planet.system``).
        spin_m = mathx.mul(mathx.rotate_y(spin), mathx.rotate_x(tilt))
        set_uniform(prog, "u_spin", mat3_bytes(spin_m))
        set_uniform(prog, "u_kind", params["kind"])
        set_uniform(prog, "u_seed", params["seed"])
        set_uniform(prog, "u_time", self.time)
        set_uniform(prog, "u_atmo", params["atmo"])
        maps = self.planet_maps.get(params, seed, params["atmo_strength"] <= 0.0, self._px_radius(p, radius))
        maps.albedo.use(PLANET_UNITS[0])
        maps.grad.use(PLANET_UNITS[1])
        if maps.clouds is not None:
            maps.clouds.use(PLANET_UNITS[2])
        set_uniform(prog, "u_map_size", float(maps.size))
        set_uniform(prog, "u_clouds", 1.0 if maps.clouds is not None else 0.0)
        set_uniform(prog, "u_flat", params["colors"][0])
        set_uniform(prog, "u_lights", OUTPOST_LIGHTS if lights else 0.0)
        set_uniform(prog, "u_lights_seed", float(seed % 1000))
        ringed = bool(getattr(profile, "has_rings", False))
        # Rings lie in the equator: the plane whose normal is the pole (``u_spin`` turns it to map +y).
        ring_model = mathx.mul(mathx.translate(*p), mathx.rotate_x(-tilt))
        ring_normal = (ring_model[4], ring_model[5], ring_model[6])
        inner, outer = rings.span(radius)
        set_uniform(prog, "u_ring_span", (inner, outer) if ringed else (0.0, 0.0))
        if ringed:
            set_uniform(prog, "u_ring_normal", ring_normal)
            set_uniform(prog, "u_ring_centre", p)
            set_uniform(prog, "u_ring_opacity", RING_OPACITY)
            set_uniform(prog, "u_ring_seed", float(seed % 100))
        self.sphere.render("planet")
        self.draw_calls += 1
        self.triangles += self.sphere.count // 3
        if params["atmo_strength"] > 0:
            atmo_model = mathx.model(*p, size=radius * shaders.ATMO_SHELL)
            color, density = params["atmo"], params["atmo_strength"]
            light, light_color = self._light

            def draw_atmo() -> None:
                ctx = self.ctx
                ctx.enable(moderngl.CULL_FACE | moderngl.BLEND)
                ctx.blend_func = moderngl.ONE, moderngl.ONE
                a = self.atmo_prog
                set_uniform(a, "u_model", mathx.to_bytes(atmo_model))
                set_uniform(a, "u_spin", mat3_bytes(mathx.IDENTITY))
                set_uniform(a, "u_atmo", color)
                set_uniform(a, "u_density", density)
                set_uniform(a, "u_centre", p)
                set_uniform(a, "u_planet_radius", radius)
                # The light the planet was drawn in: this runs after the frame's last ``set_light``.
                set_uniform(a, "u_light_dir", light)
                set_uniform(a, "u_light_color", light_color)
                self.sphere.render("atmo")
                ctx.disable(moderngl.CULL_FACE)
                self.draw_calls += 1

            self._deferred.append(draw_atmo)
        if ringed:
            pair = rings.palette(seed)
            self.planet_ring(ring_model, inner, outer, linear(pair[0]), linear(pair[1]), seed,
                             centre=p, planet_radius=radius, normal=ring_normal)

    def _px_radius(self, p: tuple[float, float, float], radius: float) -> float:
        """Radius in pixels a sphere is drawn at (very large when the camera is at or inside it)."""
        view = self.view
        if view is None:
            return 0.0
        e = view.eye
        dist = math.sqrt((p[0] - e[0]) ** 2 + (p[1] - e[1]) ** 2 + (p[2] - e[2]) ** 2)
        if dist <= radius * 1.001:
            return 1e6
        ang = math.asin(min(1.0, radius / dist))
        return math.tan(ang) * (view.size[1] / 2) / math.tan(view.fov / 2)

    def planet_ring(self, model: mathx.Mat4, inner: float, outer: float, c0: tuple, c1: tuple, seed: int, *,
                    centre: tuple[float, float, float] = (0.0, 0.0, 0.0), planet_radius: float = 0.0,
                    normal: tuple[float, float, float] = (0.0, 1.0, 0.0)) -> None:
        """A procedural ring system in the plane ``model`` puts at y = 0. With ``planet_radius`` the planet at
        ``centre`` casts its shadow across it; ``normal`` is the plane's, to tell the lit side from the other."""
        light, light_color = self._light

        def draw() -> None:
            ctx = self.ctx
            ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
            p = self.disc_prog
            set_uniform(p, "u_model", mathx.to_bytes(model))
            set_uniform(p, "u_radius", (inner + outer) / 2)
            set_uniform(p, "u_half_width", (outer - inner) / 2)
            set_uniform(p, "u_color", (*c0, RING_OPACITY))
            set_uniform(p, "u_color2", c1)
            set_uniform(p, "u_centre", centre)
            set_uniform(p, "u_planet_radius", planet_radius)
            set_uniform(p, "u_normal", normal)
            # The light the planet was drawn in: this runs after the frame's last ``set_light``.
            set_uniform(p, "u_light_dir", light)
            set_uniform(p, "u_light_color", light_color)
            set_uniform(p, "u_seed", float(seed % 100))
            self.disc_vao.render(moderngl.TRIANGLE_STRIP, vertices=self.ring_vertices)
            self.draw_calls += 1

        self._deferred.insert(0, draw)

    def star(self, p: tuple[float, float, float], radius: float, core: str, glow: str, seed: int, *,
             star_class: str = "G", temperature: float | None = None, sim_time: float | None = None,
             flare: tuple[Any, float] | None = None) -> None:
        """A star with the Sun's detail, scaled by its class (``gfx.starfx``, ``sim.stellar``): photosphere,
        chromosphere, prominences, corona, and the flare ``(Flare, light)`` shining now. ``core``/``glow`` are
        palette names kept for the bloom halo; the disc's colour is the blackbody colour of ``temperature``.
        ``sim_time`` (game seconds) drives rotation, spots and flares, so every view of a star agrees."""
        from starbound_remastered.sim import stellar

        act = stellar.ACTIVITY.get(star_class, stellar.ACTIVITY["G"])
        temp = float(temperature if temperature is not None else 5772.0)
        color = stellar.blackbody_rgb(temp)
        t = self.time if sim_time is None else sim_time
        prog = self.star_prog
        set_uniform(prog, "u_model", mathx.to_bytes(mathx.model(*p, size=radius)))
        set_uniform(prog, "u_spin", mat3_bytes(mathx.IDENTITY))
        set_uniform(prog, "u_color", color)
        set_uniform(prog, "u_time", float(t % 100000.0))
        set_uniform(prog, "u_seed", float(seed % 100))
        set_uniform(prog, "u_rot", float(act.rotation * t))
        set_uniform(prog, "u_diff", act.differential)
        set_uniform(prog, "u_omega", act.rotation)
        # Granules stay a few pixels across: finer cells than the screen shows would shimmer.
        view = self.view
        scale = act.granule_scale
        px = 4.0
        if view is not None:
            dist = max(1.0, math.dist(view.eye, p))
            px = radius / dist / math.tan(view.fov / 2) * view.size[1] * 0.5
            scale = min(scale, max(6.0, px / 3.5))
            # Where the light shafts come from (the cinematic style): the star on screen, (u, v) with v up.
            sp = view.project(p)
            if sp is not None:
                w, h = view.size
                self.lights.append((sp[0] / w, 1.0 - sp[1] / h, max(px, 1.0) / h, px))
        # Close up the disc sits where the tone curve still shows its detail; far off it is a blazing point.
        near = min(1.0, max(0.0, (px - 10.0) / 70.0))
        set_uniform(prog, "u_bright", 6.0 + (1.05 - 6.0) * near)
        set_uniform(prog, "u_gran", (act.granulation, scale))
        set_uniform(prog, "u_spots", (float(min(act.spots, starfx.MAX_SPOTS)), act.spot_size))
        set_uniform(prog, "u_faculae", act.faculae)
        set_uniform(prog, "u_limb", act.limb)
        set_uniform(prog, "u_limb2", act.limb2)
        fdir, flight, fage = (1.0, 0.0, 0.0), 0.0, 0.0
        if flare is not None and flare[0] is not None and flare[1] > 0:
            f, flight = flare
            lon = stellar.flare_longitude(star_class, f, t)
            fdir = (math.cos(f.lat) * math.cos(lon), math.sin(f.lat), math.cos(f.lat) * math.sin(lon))
            fage = (t - f.start) / f.duration if f.kind in ("M", "X") else 0.0
        set_uniform(prog, "u_flare", (*fdir, flight))
        self.sphere.render("star")
        self.draw_calls += 1
        c = linear(lerp_color(PALETTE[core], PALETTE["white"], 0.3))
        # The glows are billboards: from inside one it would cover the whole view, wherever the star is (a
        # supergiant's reach is an AU), so they fade out as the eye comes within them.
        eye_d = math.dist(view.eye, p) if view is not None else math.inf
        inner = _smoothstep(radius * 3.2, radius * 4.8, eye_d)
        outer = _smoothstep(radius * 7.0, radius * 10.5, eye_d)
        if inner > 0.0:
            self.glow(p, radius * 3.2, c, (1.6 - 1.42 * near) * (1.0 + 0.6 * flight) * inner)
        # Scattered light: faint, and fainter close up: space around a star is dark.
        if outer > 0.0:
            self.glow(p, radius * 7.0, linear(glow), 0.12 * (1.0 - 0.75 * near) * outer)
        if view is None:
            return
        extent = 4.5 if act.corona > 0.5 else 3.0
        # The corona's billboard, like the glows, would fill the view from inside its reach.
        reach = _smoothstep(radius * extent, radius * extent * 1.5, eye_d)
        if reach <= 0.0:
            return
        right, up = view.right, view.up
        quad = _billboard(p, radius * extent, right, up, (0.0, 0.0, 0.0, 0.0))
        # The star's pole (world y) as seen in the view plane: (along right, along up).
        axis = (right[1], up[1]) if abs(right[1]) + abs(up[1]) > 1e-3 else (0.0, 1.0)
        fview = (sum(a * b for a, b in zip(fdir, right)), sum(a * b for a, b in zip(fdir, up)))
        uniforms = {
            "u_extent": extent, "u_time": float(t % 100000.0), "u_seed": float(seed % 100), "u_axis": axis,
            "u_corona": act.corona,
            "u_chromo": 1.0 if act.prominences > 0 else 0.25 if act.granulation > 0 else 0.0,
            "u_proms": float(min(act.prominences, starfx.MAX_PROMS)),
            "u_flare": (fview[0], fview[1], flight, min(fage, 3.0)), "u_color": tuple(x * reach for x in color),
        }

        def draw() -> None:
            ctx = self.ctx
            ctx.blend_func = moderngl.ONE, moderngl.ONE
            self.halo_vbo.write(quad.tobytes())
            h = self.halo_prog
            for name, value in uniforms.items():
                set_uniform(h, name, value)
            self.halo_vao.render(moderngl.TRIANGLES, vertices=6)
            self.draw_calls += 1

        self._deferred.insert(0, draw)

    def heliosphere(self, p: tuple[float, float, float], radius: float, star_class: str, sim_time: float,
                    scanner: bool = False, flare: Any = None, flare_root: float = 0.0,
                    light_color: tuple[float, float, float] = (1.0, 0.95, 0.85), scale: float = 1.0) -> None:
        """The particles a star sends out (``starfx.PARTICLE_VS``): faint wind, light and flare particles;
        with ``scanner`` every kind, neutrinos included, colour-coded. ``flare`` is the latest
        ``stellar.Flare`` (or None) and ``flare_root`` its site's world longitude when it went off."""
        from starbound_remastered.sim import stellar

        act = stellar.ACTIVITY.get(star_class, stellar.ACTIVITY["G"])
        view = self.view
        if view is None:
            return
        # The shader works in drawn units (``stellar.VIS_UNIT`` metres each); ``scale`` shrinks the whole
        # heliosphere with its star when that is drawn in scaled space (``FrameView.place``).
        unit = stellar.VIS_UNIT * scale
        slow = stellar.WIND_SPEED_VIS / unit * act.wind_kms / 400.0
        fast = stellar.WIND_SPEED_VIS / unit * act.fast_wind_kms / 400.0
        # The fastest winds (O, B) are slowed on screen so their streams stay readable.
        if slow > 60.0:
            fast, slow = fast * 60.0 / slow, 60.0
        density = min(1.0, 0.35 + 0.25 * math.log10(1.0 + act.wind_density)) if act.wind_kms > 0 else 0.0
        fstart, fstrength = -1e6, 0.0
        if flare is not None:
            fstart = float(flare.start % 100000.0)
            fstrength = {"C": 0.35, "M": 0.7, "X": 1.0}[flare.kind] * (0.4 + 0.6 * flare.strength)
        plasma = (0.55, 0.65, 1.0)
        visible = [tuple(c * 0.022 for c in plasma), tuple(c * 0.016 for c in plasma),
                   tuple(c * 0.022 for c in plasma), (0.45, 0.4, 0.6), (0.34, 0.45, 0.68), (0.52, 0.4, 0.45),
                   tuple(c * 0.05 for c in light_color), (0.0, 0.0, 0.0)]
        uniforms = {
            "u_centre": p, "u_radius": radius / unit, "u_unit": unit,  # (both already scaled with the star)
            "u_time": float(sim_time % 100000.0),
            "u_reach": stellar.HELIO_REACH, "u_wind": (slow, fast), "u_rot": act.rotation,
            "u_light": stellar.LIGHT_SPEED_VIS / unit,
            "u_flare": (fstart, flare_root, fstrength, stellar.SEP_SPEED_VIS / unit),
            "u_scanner": 1.0 if scanner else 0.0, "u_density": density,
            "u_neutrinos": act.neutrinos, "u_cam_right": view.right,
        }
        colors = array("f", [v for k in range(8) for v in starfx.SCANNER_COLORS[k]]).tobytes()
        vis = array("f", [v for c in visible for v in c]).tobytes()

        self._follow_effects_setting()

        def draw() -> None:
            ctx = self.ctx
            ctx.blend_func = moderngl.ONE, moderngl.ONE
            pr = self.particle_prog
            for name, value in uniforms.items():
                set_uniform(pr, name, value)
            set_uniform(pr, "u_colors", colors)
            set_uniform(pr, "u_visible", vis)
            self.particle_vao.render(moderngl.TRIANGLES, vertices=6, instances=self.particle_count)
            self.draw_calls += 1

        self._deferred.append(draw)

    # Transparent and additive ---------------------------------------------------------------------------------
    def ring(self, model: mathx.Mat4, radius: float, half_width: float, color: tuple[float, float, float],
             alpha: float) -> None:
        def draw() -> None:
            ctx = self.ctx
            ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
            p = self.ring_prog
            set_uniform(p, "u_model", mathx.to_bytes(model))
            set_uniform(p, "u_radius", radius)
            set_uniform(p, "u_half_width", half_width)
            set_uniform(p, "u_color", (*color, alpha))
            self.ring_vao.render(moderngl.TRIANGLE_STRIP, vertices=self.ring_vertices)
            self.draw_calls += 1

        self._deferred.append(draw)

    def gas_cloud(self, p: tuple[float, float, float], radius: float, c0: tuple, c1: tuple, seed: int,
                  intensity: float = 1.0) -> None:
        view = self.view
        assert view is not None
        r, u = view.right, view.up
        quad = _billboard(p, radius, r, u, (intensity, intensity, intensity, 0.0))

        def draw() -> None:
            ctx = self.ctx
            ctx.blend_func = moderngl.ONE, moderngl.ONE
            self.gas_vbo.write(quad.tobytes())
            g = self.gas_prog
            set_uniform(g, "u_c0", c0)
            set_uniform(g, "u_c1", c1)
            set_uniform(g, "u_seed", float(seed % 100) * 0.7)
            set_uniform(g, "u_time", self.time)
            self.gas_vao.render(moderngl.TRIANGLES, vertices=6)
            self.draw_calls += 1

        self._deferred.append(draw)

    def glow(self, p: tuple[float, float, float], size: float, color: tuple[float, float, float],
             intensity: float = 1.0, soft: bool = False) -> None:
        """A camera-facing glow. ``soft`` ones are drawn at half resolution and ignore depth: use it for
        large, overlapping, blurry puffs (nebula and galaxy clouds), where it is several times cheaper."""
        view = self.view
        if view is None:
            return
        if soft:
            self._soft.extend(_billboard(p, size, view.right, view.up, (color[0] * intensity, color[1] * intensity,
                                                                        color[2] * intensity, 0.0)))
            self._soft_count += 1
            return
        self._fx.extend(_billboard(p, size, view.right, view.up, (color[0] * intensity, color[1] * intensity,
                                                                 color[2] * intensity, 0.0)))
        self._fx_count += 1
        if self._fx_count >= FX_CAPACITY:
            self._flush_fx()

    def beam(self, a: tuple[float, float, float], b: tuple[float, float, float], width: float,
             color: tuple[float, float, float], intensity: float = 1.0, taper: bool = False,
             shape: float | None = None) -> None:
        """A glowing segment, widened across the view direction."""
        view = self.view
        if view is None:
            return
        d = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
        mid = ((a[0] + b[0]) / 2 - view.eye[0], (a[1] + b[1]) / 2 - view.eye[1], (a[2] + b[2]) / 2 - view.eye[2])
        side = meshes._cross(d, mid)
        side = meshes._norm(side)
        hw = width / 2
        sx, sy, sz = side[0] * hw, side[1] * hw, side[2] * hw
        # Extend the ends a little so the rounded caps fit.
        length = math.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2) or 1.0
        e = hw / length
        a2 = (a[0] - d[0] * e, a[1] - d[1] * e, a[2] - d[2] * e)
        b2 = (b[0] + d[0] * e, b[1] + d[1] * e, b[2] + d[2] * e)
        if shape is None:
            shape = 3.0 if taper else 1.0
        c = (color[0] * intensity, color[1] * intensity, color[2] * intensity, shape)
        corners = ((a2[0] - sx, a2[1] - sy, a2[2] - sz, 0.0, 0.0), (b2[0] - sx, b2[1] - sy, b2[2] - sz, 1.0, 0.0),
                   (b2[0] + sx, b2[1] + sy, b2[2] + sz, 1.0, 1.0), (a2[0] + sx, a2[1] + sy, a2[2] + sz, 0.0, 1.0))
        for i in (0, 1, 2, 0, 2, 3):
            self._fx.extend((*corners[i], *c))
        self._fx_count += 1
        if self._fx_count >= FX_CAPACITY:
            self._flush_fx()

    def beams(self, a: "np.ndarray", b: "np.ndarray", width: "np.ndarray | float",
              color: tuple[float, float, float], intensity: "np.ndarray | float" = 1.0, shape: float = 1.0) -> None:
        """Many :meth:`beam` segments at once: ``a`` and ``b`` are (N, 3) arrays. The same quads, built with
        numpy (a few hundred dust streaks cost milliseconds one call at a time)."""
        view = self.view
        n = len(a)
        if view is None or n == 0:
            return
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        d = b - a
        mid = (a + b) * 0.5 - np.asarray(view.eye, dtype=np.float64)
        side = np.cross(d, mid)
        norm = np.linalg.norm(side, axis=1, keepdims=True)
        side = np.divide(side, norm, out=np.zeros_like(side), where=norm > 1e-12)
        hw = (np.broadcast_to(np.asarray(width, dtype=np.float64), (n,)) * 0.5)[:, None]
        side *= hw
        length = np.linalg.norm(d, axis=1, keepdims=True)
        length[length == 0] = 1.0
        e = hw / length
        a2 = a - d * e
        b2 = b + d * e
        inten = np.broadcast_to(np.asarray(intensity, dtype=np.float64), (n,))
        verts = np.empty((n, 6, 9), dtype=np.float32)
        corners = (a2 - side, b2 - side, b2 + side, a2 + side)
        uvs = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
        for k, i in enumerate((0, 1, 2, 0, 2, 3)):
            verts[:, k, 0:3] = corners[i]
            verts[:, k, 3:5] = uvs[i]
        verts[:, :, 5] = (color[0] * inten)[:, None]
        verts[:, :, 6] = (color[1] * inten)[:, None]
        verts[:, :, 7] = (color[2] * inten)[:, None]
        verts[:, :, 8] = shape
        self._fx.frombytes(verts.tobytes())
        self._fx_count += n
        if self._fx_count >= FX_CAPACITY:
            self._flush_fx()

    def mining_beam(self, a: tuple[float, float, float], b: tuple[float, float, float], power: float,
                    charge: float, hit: bool, time: float, sheath: tuple[float, float, float],
                    heat: tuple[float, float, float], molten: tuple[float, float, float]) -> None:
        """The animated mining laser from the turret lens ``a`` to ``b``.

        ``power`` (0..1) fades the whole beam in and out, ``charge`` (0..1) is the build-up at the lens
        before it fires, and ``hit`` draws the molten spot and sparks where the beam meets rock.
        """
        if power <= 0.002 and charge <= 0.002:
            return
        flicker = 0.9 + 0.06 * math.sin(time * 53.0) + 0.04 * math.sin(time * 137.0)
        # Lens: a contracting ring and a brightening point while charging, a hot flare once firing.
        build = charge * (1.0 - power)  # the charge effects hand over to the beam's own lens flare
        if build > 0.0:
            self.shockwave(a, 1.2 + 5.0 * (1.0 - charge), sheath, 2.5 * build)
            self.glow(a, 0.6 + 1.2 * charge, (1.0, 1.0, 1.0), (1.0 + 4.0 * charge * charge) * (1.0 - power))
        if power <= 0.002:
            return
        length = math.dist(a, b)
        if length < 0.5:
            return
        shape = 4.0 + min(0.999, length / 1000.0)
        self.beam(a, b, 0.8 + 1.3 * power, sheath, 1.5 * power * flicker, shape=shape)
        self.glow(a, 0.8 * flicker, (1.0, 1.0, 1.0), 2.2 * power)
        self.glow(a, 3.0, sheath, 0.6 * power)
        if not hit:
            # Into empty space: the beam simply thins away at the end of its range.
            self.glow(b, 2.0, sheath, 0.6 * power)
            return
        boil = 0.8 + 0.2 * math.sin(time * 31.0) * math.sin(time * 11.3)
        # The spot sits on the rock's surface and the glows are depth tested: bring each one towards the
        # camera by about its own size, or the rock cuts its middle out and leaves only a crescent.
        eye = self.view.eye if self.view is not None else a
        te = (eye[0] - b[0], eye[1] - b[1], eye[2] - b[2])
        tl = math.sqrt(te[0] ** 2 + te[1] ** 2 + te[2] ** 2) or 1.0
        te = (te[0] / tl, te[1] / tl, te[2] / tl)

        def spot(size: float, colour: tuple[float, float, float], gain: float) -> None:
            k = min(size * 0.7, tl * 0.5)
            self.glow((b[0] + te[0] * k, b[1] + te[1] * k, b[2] + te[2] * k), size, colour, gain)

        spot(1.6 * boil, (1.0, 0.97, 0.9), 6.0 * power)   # white-hot contact
        spot(3.4 * boil, heat, 2.6 * power)               # molten rock
        spot(8.0, molten, 0.5 * power * boil)             # glowing heat around it
        spot(14.0, sheath, 0.08 * power)
        # Sparks and droplets thrown off the spot, each on its own short, repeating arc.
        to_a = ((a[0] - b[0]) / length, (a[1] - b[1]) / length, (a[2] - b[2]) / length)
        for i in range(7):
            ph = (time * (1.7 + 0.23 * i) + i * 0.618) % 1.0
            ang = i * 2.39996 + math.floor(time * (1.7 + 0.23 * i) + i * 0.618) * 1.3
            spread = (math.cos(ang), 0.6 * math.sin(ang * 1.7), math.sin(ang))
            out = 7.0 * ph
            pos = (b[0] + (to_a[0] * 0.8 + spread[0]) * out, b[1] + (to_a[1] * 0.8 + spread[1]) * out,
                   b[2] + (to_a[2] * 0.8 + spread[2]) * out)
            fade = (1.0 - ph) ** 2
            self.glow(pos, 0.5 + 0.4 * fade, heat if i % 3 else (1.0, 0.9, 0.7), 5.0 * fade * power)

    def warp_tunnel(self, p: tuple[float, float, float], axis: tuple[float, float, float], level: float, spool: float,
                    flow: float, entry: tuple[float, float, float], leave: tuple[float, float, float],
                    quality: int) -> None:
        """The warp drive's tunnel, bubble and rings (``warpfx``) round a ship at ``p`` going along ``axis``. The ship
        and what is nearer hide it; worlds and stars behind the ship don't."""
        view = self.view
        if view is None:
            return
        eye = tuple(view.eye[i] - p[i] for i in range(3))
        side = mathx.normalize(mathx.cross(axis, (0.0, 1.0, 0.0) if abs(axis[1]) < 0.95 else (1.0, 0.0, 0.0)))
        over = mathx.cross(side, axis)
        # The depth of a plane just past the ship.
        away = math.sqrt(sum(c * c for c in eye)) + 14.0
        at = mathx.transform(depth.gpu(self.ctx, view.view_proj), tuple(view.eye[i] + view.forward[i] * away for i in range(3)))
        plane = at[2] / at[3]
        t = math.tan(view.fov / 2)

        def draw() -> None:
            ctx = self.ctx
            ctx.blend_func = moderngl.ONE, moderngl.ONE
            g = self.warp_prog
            for name, value in (("u_right", view.right), ("u_up", view.up), ("u_forward", view.forward),
                                ("u_tan", (t * view.size[0] / max(1, view.size[1]), t)), ("u_eye", eye),
                                ("u_axis", axis), ("u_side", side), ("u_over", over), ("u_level", level),
                                ("u_spool", spool), ("u_flow", flow), ("u_time", self.time % 1000.0),
                                ("u_entry", entry), ("u_exit", leave), ("u_detail", quality), ("u_depth", plane)):
                set_uniform(g, name, value)
            self.warp_vao.render(moderngl.TRIANGLES, vertices=3)
            self.draw_calls += 1

        self._deferred.append(draw)

    def shockwave(self, p: tuple[float, float, float], size: float, color: tuple[float, float, float],
                  intensity: float = 1.0) -> None:
        view = self.view
        if view is None:
            return
        self._fx.extend(_billboard(p, size, view.right, view.up, (color[0] * intensity, color[1] * intensity,
                                                                 color[2] * intensity, 2.0)))
        self._fx_count += 1

    def _flush_fx(self) -> None:
        if not self._fx_count:
            return
        ctx = self.ctx
        ctx.enable(moderngl.BLEND | moderngl.DEPTH_TEST)
        ctx.blend_func = moderngl.ONE, moderngl.ONE
        ctx.fbo.depth_mask = False
        set_uniform(self.fx_prog, "u_time", self.time)
        raw = self._fx.tobytes()
        if len(raw) > self.fx_vbo.size:
            self.fx_vbo.orphan(len(raw))
        self.fx_vbo.write(raw)
        self.fx_vao.render(moderngl.TRIANGLES, vertices=self._fx_count * 6)
        self.draw_calls += 1
        self._fx = array("f")
        self._fx_count = 0


#: Particles per star by kind (``starfx.P_*``): wind protons, electrons, ions; SEP protons, electrons, ions;
#: photons; neutrinos.
PARTICLES = (900, 700, 220, 260, 220, 90, 380, 480)


def particle_instances(quality: str) -> array:
    """Per-particle seeds and kinds, made once: the shader moves them as functions of time."""
    rng = random.Random(0x5EED)
    share = 0.5 if quality == "low" else 1.0
    data = array("f")
    for kind, count in enumerate(PARTICLES):
        for _ in range(max(1, int(count * share))):
            data.extend((rng.random(), rng.random(), rng.random(), rng.random(), float(kind)))
    return data


def _billboard(p: tuple[float, float, float], size: float, right: tuple, up: tuple, color: tuple) -> array:
    rx, ry, rz = right[0] * size, right[1] * size, right[2] * size
    ux, uy, uz = up[0] * size, up[1] * size, up[2] * size
    x, y, z = p
    c = color
    v0 = (x - rx - ux, y - ry - uy, z - rz - uz, 0.0, 0.0, *c)
    v1 = (x + rx - ux, y + ry - uy, z + rz - uz, 1.0, 0.0, *c)
    v2 = (x + rx + ux, y + ry + uy, z + rz + uz, 1.0, 1.0, *c)
    v3 = (x - rx + ux, y - ry + uy, z - rz + uz, 0.0, 1.0, *c)
    return array("f", (*v0, *v1, *v2, *v0, *v2, *v3))


def _smoothstep(e0: float, e1: float, x: float) -> float:
    k = max(0.0, min(1.0, (x - e0) / (e1 - e0)))
    return k * k * (3.0 - 2.0 * k)
