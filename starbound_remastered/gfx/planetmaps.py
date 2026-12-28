"""Baked planet maps: octahedral textures of each world's surface, relief and clouds.

Every world is baked once into three octahedral maps (see ``bake.OCTA``), at a resolution that follows
its size on screen, up to 4096 texels on high quality:

* ``albedo`` RGBA8: surface colour (stored as its square root, so dark ground keeps its precision) and
  roughness in alpha;
* ``grad`` RGBA8: the height field's gradient along the sphere, so the runtime normal is
  ``normalize(n - grad)`` (the smooth base sphere stays exact), and the lava glow mask in alpha;
* ``clouds`` R8 at half resolution: cloud cover, drawn drifting over the surface with its own shadows.

A small map is baked on the spot the first time a world is drawn; sharper ones replace it in the
background (``Bakery``) when the world grows on screen. Maps are kept in an LRU within a memory budget
per quality level.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import moderngl

from starbound_remastered.gfx import bake

MIN_SIZE = 256
BUDGET_MB = {"low": 256, "medium": 384, "high": 768, "ultra": 1280}
# Relief strength of the normal map per planet kind (rocky, desert, oceanic, volcanic, frozen, gaseous).
RELIEF = (0.03, 0.022, 0.025, 0.04, 0.018, 0.0)

PLANET_BAKE_FS = """
#version 330 core
""" + bake.BAKE_NOISE + bake.OCTA + """
uniform float u_size;
uniform int u_kind;          // 0 rocky, 1 desert, 2 oceanic, 3 volcanic, 4 frozen, 5 gaseous
uniform vec3 u_c0;
uniform vec3 u_c1;
uniform vec3 u_c2;
uniform vec3 u_c3;
uniform float u_seed;
uniform float u_water;
uniform float u_airless;
uniform int u_octaves;
layout(location = 0) out vec4 o_albedo;  // sqrt(albedo), roughness
layout(location = 1) out vec2 o_height;  // height, glow

// Craters: a bowl with a raised rim and a bright skirt. Returns (height, brightness). Every cell's
// crater is summed with a falloff that ends inside the 3x3x3 search (feature points outside it are at
// least one cell away), so no crater is cut off along a cell boundary.
vec2 craters(vec3 p, float density) {
    vec3 fl = floor(p);
    ivec3 i = ivec3(fl);
    vec3 f = p - fl;
    vec2 acc = vec2(0.0);
    for (int z = -1; z <= 1; z++)
    for (int y = -1; y <= 1; y++)
    for (int x = -1; x <= 1; x++) {
        ivec3 c = i + ivec3(x, y, z);
        float id = h1(c + ivec3(91, 17, 53));
        if (id > density) continue;
        float r = 0.16 + 0.2 * fract(id * 7.13);
        float q = length(vec3(x, y, z) + h3(c) - f) / r;
        if (q > 2.5) continue;
        float bowl = -(1.0 - q * q) * step(q, 1.0);
        float rim = exp(-pow((q - 1.0) / 0.22, 2.0)) * 0.55;
        float skirt = exp(-max(q - 1.0, 0.0) * 3.0) * step(1.0, q) * smoothstep(2.5, 1.6, q);
        acc += vec2(bowl + rim, 0.12 * skirt + 0.08 * rim - 0.06 * step(q, 1.0));
    }
    return acc;
}

// Volcanic cones with a caldera on top, summed like the craters. Returns (height, caldera mask).
vec2 cones(vec3 p, float density) {
    vec3 fl = floor(p);
    ivec3 i = ivec3(fl);
    vec3 f = p - fl;
    vec2 acc = vec2(0.0);
    for (int z = -1; z <= 1; z++)
    for (int y = -1; y <= 1; y++)
    for (int x = -1; x <= 1; x++) {
        ivec3 c = i + ivec3(x, y, z);
        if (h1(c + ivec3(13, 71, 29)) > density) continue;
        float q = length(vec3(x, y, z) + h3(c) - f);
        if (q > 0.45) continue;
        float cone = pow(1.0 - q / 0.45, 2.0);
        float caldera = smoothstep(0.08, 0.04, q);
        acc += vec2(cone * 0.25 - caldera * 0.12, caldera);
    }
    return acc;
}

// Rotate p about the unit axis k by angle a.
vec3 rot(vec3 p, vec3 k, float a) {
    return p * cos(a) + cross(k, p) * sin(a) + k * dot(k, p) * (1.0 - cos(a));
}

// Swirl a direction around the storms near it. Every storm contributes with a smooth falloff, so there are
// no seams where the nearest one changes; only a quarter of the cells hold a storm.
vec3 storms(vec3 q, float scale, float strength, float size) {
    vec3 vc = q * scale + u_seed;
    vec3 fl = floor(vc);
    for (int z = -1; z <= 1; z++)
    for (int y = -1; y <= 1; y++)
    for (int x = -1; x <= 1; x++) {
        ivec3 cell = ivec3(fl) + ivec3(x, y, z);
        vec3 h = h3(cell);
        if (h1(cell + ivec3(7, 3, 11)) > 0.25) continue;
        vec3 c = fl + vec3(x, y, z) + h;
        float dd = dot(c - vc, c - vc) / (size * size);
        float a = strength * exp(-dd) * (h.x > 0.5 ? 1.0 : -1.0);
        q = rot(q, normalize((c - u_seed) / scale), a);
    }
    return q;
}

vec3 gas(vec3 d) {
    vec3 q = storms(d, 3.0, 3.2, 0.22);
    q = storms(q, 9.0, 2.0, 0.18);
    // Zonal flow: noise stretched along the bands.
    vec3 s = vec3(q.x * 1.6, q.y * 11.0, q.z * 1.6) + u_seed;
    float flow = fbm3(s, u_octaves - 1);
    float fine = fbm3(vec3(q.x * 6.0, q.y * 40.0, q.z * 6.0) + u_seed * 1.3, u_octaves - 2);
    float lat = q.y + (flow - 0.5) * 0.12 + (fine - 0.5) * 0.025;
    float band = sin(lat * 16.0 + u_seed) * 0.5 + 0.5;
    float band2 = sin(lat * 37.0 + u_seed * 2.0) * 0.5 + 0.5;
    vec3 col = mix(mix(u_c0, u_c1, smoothstep(0.15, 0.85, band)), mix(u_c2, u_c3, band2), 0.3 + 0.35 * flow);
    col *= 0.9 + 0.2 * fine;
    // One great storm, an oval at a seeded latitude, with its own slow swirl.
    float slat = -0.35 + 0.7 * fract(u_seed * 0.37);
    float slon = u_seed * 1.7;
    vec2 e = vec2(atan(d.z, d.x) - slon, (d.y - slat) * 3.2);
    e.x = mod(e.x + 3.14159, 6.28318) - 3.14159;
    float r = length(e * vec2(1.0, 1.4));
    float spot = smoothstep(0.3, 0.12, r);
    float rings = 0.5 + 0.5 * sin(r * 40.0 - flow * 6.0);
    col = mix(col, u_c3 * mix(1.05, 1.35, rings), spot * (0.6 + 0.4 * flow));
    return col;
}

void main() {
    vec3 d = octa_decode(gl_FragCoord.xy / u_size);
    vec3 sp = d * 2.2 + vec3(u_seed);
    if (u_kind == 5) {
        o_albedo = vec4(sqrt(max(gas(d), 0.0)), 0.95);
        o_height = vec2(0.0);
        return;
    }
    // Continents: domain-warped fbm; mountains: ridged noise on the high ground.
    vec3 warp = vec3(fbm3(sp * 0.9 + 7.1, 4), fbm3(sp * 0.9 + 3.3, 4), fbm3(sp * 0.9 + 1.9, 4)) - 0.5;
    float cont = fbm3(sp + warp * 0.9, 5);
    float detail = fbm3(sp * 6.0, max(u_octaves - 2, 3));
    float t = clamp(cont * 1.25 - 0.1 + (detail - 0.5) * 0.12, 0.0, 1.0);
    float mount = ridged3(sp * 2.4 + warp, u_octaves) * smoothstep(0.42, 0.7, t);
    float h = t + mount * 0.35 + (detail - 0.5) * 0.08;
    vec3 albedo = mix(u_c0, u_c1, smoothstep(0.35, 0.65, t));
    albedo = mix(albedo, u_c2, smoothstep(0.62, 0.85, t) * 0.8);
    albedo = mix(albedo, mix(u_c2, vec3(0.32, 0.31, 0.3), 0.45), smoothstep(0.15, 0.5, mount) * 0.6);
    albedo *= 0.85 + 0.3 * detail;
    float rough = 0.85;
    float glow = 0.0;

    if (u_kind == 0 || u_kind == 4) {
        // Craters everywhere on airless worlds, worn down to faint rings under air.
        float k = u_airless > 0.5 ? 1.0 : 0.3;
        vec2 c1 = craters(sp * 2.5, 0.35);
        vec2 c2 = craters(sp * 9.0 + 11.0, 0.5);
        vec2 c3 = craters(sp * 31.0 + 5.0, 0.6);
        h += k * (c1.x * 0.12 + c2.x * 0.05 + c3.x * 0.018);
        albedo *= 1.0 + k * (c1.y + c2.y + c3.y * 0.5);
    }
    if (u_kind == 1) {
        // Dune seas in the lowlands, terraced mesas on the high ground.
        // One prevailing wind per world. The bend stays gentler than the crest spacing, so the crest
        // field has no extrema: dunes curve and fork but never close into rings.
        vec3 axis = normalize(vec3(cos(u_seed * 2.1), 0.25, sin(u_seed * 2.1)));
        float phase = dot(sp, axis) * 30.0 + (fbm3(sp * 3.0, 4) - 0.5) * 5.0;
        float dune = 1.0 - abs(sin(phase));
        dune *= smoothstep(0.35, 0.55, fbm3(sp * 2.0 + 13.0, 4));  // dune fields between flat pans
        float lowland = smoothstep(0.55, 0.35, t);
        h += dune * dune * 0.03 * lowland;
        albedo *= 1.0 + (dune - 0.5) * 0.08 * lowland;
        float terr = smoothstep(0.55, 0.72, t);
        float hs = h * 6.0;
        float plateau = (floor(hs) + smoothstep(0.55, 1.0, fract(hs))) / 6.0;
        h = mix(h, plateau, terr * 0.7);
        albedo = mix(albedo, mix(u_c1, u_c2, 0.5 + 0.5 * sin(h * 70.0)), terr * 0.25);
    }
    if (u_kind == 3) {
        // Basalt and ash, lava rivers along noise contours, lava lakes in the basins, cones.
        albedo = mix(albedo * 0.45, vec3(0.03, 0.028, 0.026), 0.5);
        float river = smoothstep(0.018, 0.0, abs(fbm3(sp * 2.5, u_octaves - 1) - 0.5)) * smoothstep(0.6, 0.4, t);
        float vein = smoothstep(0.008, 0.0, abs(fbm3(sp * 9.0 + 3.0, u_octaves - 2) - 0.5)) * 0.45;
        float lake = smoothstep(0.24, 0.19, t);
        vec2 cn = cones(sp * 1.6 + 21.0, 0.45);
        float caldera = min(cn.y, 1.0);
        h += cn.x;
        glow = max(max(river, vein), max(lake, caldera));
        h -= glow * 0.05;
        albedo = mix(albedo, vec3(0.25, 0.06, 0.02), glow);
        rough = mix(0.9, 0.6, glow);
    }
    if (u_kind == 4) {
        // Ice sheets cut by crevasses; rock pokes through on the heights.
        float crev = smoothstep(0.012, 0.0, abs(fbm3(sp * 5.0 + 9.0, u_octaves - 1) - 0.5))
                   * smoothstep(0.45, 0.6, fbm3(sp * 1.5 + 2.0, 3));
        albedo = mix(albedo, vec3(0.62, 0.72, 0.8), 0.35);
        albedo = mix(albedo, vec3(0.25, 0.4, 0.52), crev * 0.5);
        h -= crev * 0.04;
        rough = 0.45;
    }
    if (u_water > 0.0 && t < u_water) {
        float depth = (u_water - t) / max(u_water, 1e-3);
        albedo = mix(u_c3 * 1.25, u_c3 * 0.4, smoothstep(0.0, 0.5, depth));
        albedo = mix(albedo, vec3(0.55, 0.75, 0.7) * u_c3 * 2.0, smoothstep(0.08, 0.0, depth) * 0.6);
        h = u_water;  // flat sea: the gradient vanishes, so glints stay smooth
        rough = 0.12;
    } else if (u_water > 0.0) {
        float beach = smoothstep(0.03, 0.0, t - u_water);
        albedo = mix(albedo, vec3(0.62, 0.55, 0.4), beach * 0.6);
    }
    float polar = smoothstep(0.78, 0.9, abs(d.y) + (detail - 0.5) * 0.15);
    if (u_kind != 3) {
        albedo = mix(albedo, vec3(0.85, 0.9, 0.95), polar * (u_kind == 4 ? 0.3 : 0.8));
        rough = mix(rough, 0.5, polar);
    }
    o_albedo = vec4(sqrt(max(albedo, 0.0)), rough);
    o_height = vec2(h, glow);
}
"""

PLANET_GRAD_FS = """
#version 330 core
""" + bake.OCTA + """
uniform sampler2D u_height;
uniform float u_size;
uniform float u_relief;
out vec4 o_grad;
float hgt(vec3 d) { return textureLod(u_height, octa_encode(normalize(d)), 0.0).r; }
void main() {
    vec2 uv = gl_FragCoord.xy / u_size;
    vec3 d = octa_decode(uv);
    vec3 a = abs(d.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 t1 = normalize(cross(a, d));
    vec3 t2 = cross(d, t1);
    float eps = 1.5 / (u_size * 0.32);  // about 1.5 texels, in radians
    float dx = hgt(d + t1 * eps) - hgt(d - t1 * eps);
    float dy = hgt(d + t2 * eps) - hgt(d - t2 * eps);
    vec3 g = (t1 * dx + t2 * dy) / (2.0 * eps) * u_relief;
    float len = length(g);
    if (len > 1.0) g /= len;
    o_grad = vec4(g * 0.5 + 0.5, texelFetch(u_height, ivec2(gl_FragCoord.xy), 0).g);
}
"""

PLANET_CLOUD_FS = """
#version 330 core
""" + bake.BAKE_NOISE + bake.OCTA + """
uniform float u_size;
uniform float u_seed;
uniform float u_clouds;
uniform int u_octaves;
out float o_cloud;
void main() {
    vec3 d = octa_decode(gl_FragCoord.xy / u_size);
    // Weather systems: swirl the direction about a few cyclone centres (each spinning about its own
    // axis, fading smoothly), then read warped fbm there.
    vec3 q = d;
    vec3 vc = d * 2.0 + u_seed;
    vec3 fl = floor(vc);
    for (int z = -1; z <= 1; z++)
    for (int y = -1; y <= 1; y++)
    for (int x = -1; x <= 1; x++) {
        ivec3 cell = ivec3(fl) + ivec3(x, y, z);
        if (h1(cell + ivec3(5, 9, 2)) > 0.3) continue;
        vec3 c = fl + vec3(x, y, z) + h3(cell);
        float a = 2.2 * exp(-dot(c - vc, c - vc) / 0.09) * (c.y > u_seed ? 1.0 : -1.0);
        vec3 k = normalize((c - u_seed) / 2.0);
        q = q * cos(a) + cross(k, q) * sin(a) + k * dot(k, q) * (1.0 - cos(a));
    }
    vec3 cp = q * 3.0 + vec3(u_seed * 1.7, 0.0, 0.0);
    // fbm averages about 0.48, so the threshold sits above it: cover grows with u_clouds without the
    // whole disc turning white (dense worlds still get heavy cover).
    float lo = 0.78 - u_clouds * 0.38;
    float n = fbm3(cp + fbm3(cp * 2.0, 3), u_octaves);
    float wisps = fbm3(vec3(cp.x * 3.0, cp.y * 9.0, cp.z * 3.0), max(u_octaves - 2, 3));
    o_cloud = smoothstep(lo, lo + 0.16, n + (wisps - 0.5) * 0.08);
}
"""


@dataclass
class PlanetMaps:
    size: int
    albedo: Any
    grad: Any
    clouds: Any | None
    bytes: int

    def release(self) -> None:
        for tex in (self.albedo, self.grad, self.clouds):
            if tex is not None:
                tex.release()


def map_key(params: dict[str, Any], seed: int, airless: bool) -> tuple:
    return (seed, params["kind"], tuple(tuple(round(c, 4) for c in col) for col in params["colors"]),
            round(params["water"], 3), round(params["clouds"], 3), round(params["seed"], 3), airless)


def wanted_size(px_radius: float, quality: str, integrated: bool = False) -> int:
    """Map side for a world ``px_radius`` pixels in radius: about one texel per pixel across the disc."""
    want = max(MIN_SIZE, 2.0 * px_radius)
    size = MIN_SIZE
    while size < want and size < bake.max_size(quality, integrated):
        size *= 2
    return size


def octaves_for(size: int) -> int:
    """Noise octaves that still add detail at this map size (finest cells about two texels)."""
    return max(5, min(11, int(round(math.log2(size))) - 2))


def maps_bytes(size: int, clouds: bool) -> int:
    level = size * size * 4 * 2
    if clouds:
        level += (size // 2) ** 2
    return level * 4 // 3  # mipmaps


class PlanetAtlas:
    """Per-renderer cache of baked planet maps."""

    def __init__(self, ctx: moderngl.Context, bakery: bake.Bakery, quality: str, programs: bool = True) -> None:
        self.ctx = ctx
        self.bakery = bakery
        self.quality = quality
        self.entries: OrderedDict[tuple, PlanetMaps] = OrderedDict()
        self.bake_prog = self.grad_prog = self.cloud_prog = None
        self.vaos: dict[Any, Any] = {}
        if programs:  # (``gfx.solmaps`` brings its own)
            self.bake_prog = ctx.program(vertex_shader=bake.BAKE_VS, fragment_shader=PLANET_BAKE_FS)
            self.grad_prog = ctx.program(vertex_shader=bake.BAKE_VS, fragment_shader=PLANET_GRAD_FS)
            self.cloud_prog = ctx.program(vertex_shader=bake.BAKE_VS, fragment_shader=PLANET_CLOUD_FS)
            self.vaos = {p: ctx.vertex_array(p, []) for p in (self.bake_prog, self.grad_prog, self.cloud_prog)}
        self.baked = 0

    @property
    def budget(self) -> int:
        return BUDGET_MB.get(self.quality, 768) * 1024 * 1024

    def used_bytes(self) -> int:
        return sum(e.bytes for e in self.entries.values())

    def get(self, params: dict[str, Any], seed: int, airless: bool, px_radius: float) -> PlanetMaps:
        """The best maps baked so far for this world (baking a small set now if there are none), and a
        sharper bake queued when the world is drawn larger than its maps can show."""
        key = map_key(params, seed, airless)
        entry = self.entries.get(key)
        want = wanted_size(px_radius, self.quality, self.bakery.integrated)
        if entry is None:
            entry = self._install(key, self.bakery_run(params, airless, MIN_SIZE))
        else:
            self.entries.move_to_end(key)
        if want > entry.size:
            # One step at a time (each tier doubles): never jump straight to a 4K bake from a blur.
            size = min(want, entry.size * 4)
            job_key = ("planet", key)
            if not self.bakery.busy(job_key):
                self.bakery.add(job_key, self._upgrade(key, params, airless, size))
        return entry

    def bakery_run(self, params: dict[str, Any], airless: bool, size: int) -> PlanetMaps:
        holder: list[PlanetMaps] = []
        self.bakery.run_now(self._bake(params, airless, size, holder))
        return holder[0]

    def _upgrade(self, key: tuple, params: dict[str, Any], airless: bool, size: int) -> Iterator[float]:
        holder: list[PlanetMaps] = []
        yield from self._bake(params, airless, size, holder)
        old = self.entries.get(key)
        if old is not None and old.size >= size:
            holder[0].release()
            return
        self._install(key, holder[0])

    def _install(self, key: tuple, maps: PlanetMaps) -> PlanetMaps:
        old = self.entries.pop(key, None)
        if old is not None:
            old.release()
        self.entries[key] = maps
        # Evict the least recently drawn worlds beyond the budget (never the one just installed).
        while self.used_bytes() > self.budget and len(self.entries) > 1:
            _, victim = self.entries.popitem(last=False)
            victim.release()
        return maps

    def _bake(self, params: dict[str, Any], airless: bool, size: int, out: list) -> Iterator[float]:
        from starbound_remastered.gfx.renderer import set_uniform

        ctx = self.ctx
        has_clouds = params["clouds"] > 0.0 and params["kind"] != 5
        albedo = ctx.texture((size, size), 4)
        height = ctx.texture((size, size), 2, dtype="f4")  # f2 steps (~0.001) show as contour lines
        grad = ctx.texture((size, size), 4)
        height.filter = (moderngl.LINEAR, moderngl.LINEAR)
        height.repeat_x = height.repeat_y = False
        fbo = ctx.framebuffer(color_attachments=[albedo, height])
        try:
            ctx.disable(moderngl.BLEND | moderngl.DEPTH_TEST | moderngl.CULL_FACE)
            p = self.bake_prog
            octaves = octaves_for(size)
            set_uniform(p, "u_size", float(size))
            set_uniform(p, "u_kind", int(params["kind"]))
            for i in range(4):
                set_uniform(p, f"u_c{i}", params["colors"][i])
            set_uniform(p, "u_seed", float(params["seed"]))
            set_uniform(p, "u_water", float(params["water"]))
            set_uniform(p, "u_airless", 1.0 if airless else 0.0)
            set_uniform(p, "u_octaves", octaves)
            for vp in bake.tiles(size):
                fbo.use()
                ctx.viewport = vp
                self.vaos[p].render(moderngl.TRIANGLES, vertices=3)
                yield vp[2] * vp[3] * (3.0 + 0.4 * octaves)
            gfbo = ctx.framebuffer(color_attachments=[grad])
            try:
                g = self.grad_prog
                height.use(15)
                set_uniform(g, "u_height", 15)
                set_uniform(g, "u_size", float(size))
                set_uniform(g, "u_relief", RELIEF[int(params["kind"])])
                for vp in bake.tiles(size):
                    gfbo.use()
                    ctx.viewport = vp
                    self.vaos[g].render(moderngl.TRIANGLES, vertices=3)
                    yield vp[2] * vp[3] * 0.6
            finally:
                gfbo.release()
            clouds = None
            if has_clouds:
                csize = max(MIN_SIZE // 2, size // 2)
                clouds = ctx.texture((csize, csize), 1)
                cfbo = ctx.framebuffer(color_attachments=[clouds])
                try:
                    c = self.cloud_prog
                    set_uniform(c, "u_size", float(csize))
                    set_uniform(c, "u_seed", float(params["seed"]))
                    set_uniform(c, "u_clouds", float(params["clouds"]))
                    set_uniform(c, "u_octaves", octaves_for(csize))
                    for vp in bake.tiles(csize):
                        cfbo.use()
                        ctx.viewport = vp
                        self.vaos[c].render(moderngl.TRIANGLES, vertices=3)
                        yield vp[2] * vp[3] * 4.0
                finally:
                    cfbo.release()
            for tex in (albedo, grad, clouds):
                if tex is None:
                    continue
                tex.repeat_x = tex.repeat_y = False
                tex.build_mipmaps()
                tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
                tex.anisotropy = 8.0
            self.baked += 1
            out.append(PlanetMaps(size, albedo, grad, clouds, maps_bytes(size, has_clouds)))
            albedo = grad = None  # handed over
        finally:
            fbo.release()
            height.release()
            if not out:
                for tex in (albedo, grad):
                    if tex is not None:
                        tex.release()
        yield 0.0

    def release(self) -> None:
        for entry in self.entries.values():
            entry.release()
        self.entries.clear()
        for vao in self.vaos.values():
            vao.release()
        for p in (self.bake_prog, self.grad_prog, self.cloud_prog):
            if p is not None:
                p.release()
