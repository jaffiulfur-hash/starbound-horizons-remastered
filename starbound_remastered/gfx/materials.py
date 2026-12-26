"""Baked surface materials: tileable ground textures for landing zones.

Each material is generated on the GPU as a seamless square covering ``SPAN`` world units (8 tiles), up
to 4096 texels on high quality, and stored as one layer of a texture array:

    R = albedo (luminance, 0.5 = the tile's own colour)   G = height
    B, A = normal x/y (tangent space, 0.5 = flat)

The terrain shader tints a material with the tile colour (so every biome keeps its palette), blends
neighbouring tiles' materials by height across noisy borders, and lays rock over steep slopes with a
triplanar projection. Only the materials a zone uses are baked, small first and then at full size in
the background (``Bakery``).
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import moderngl

from starbound_remastered.gfx import bake, gltex, texpack
from starbound_remastered.sim.surface.tiles import Tile

log = logging.getLogger(__name__)

SPAN = 64.0  # world units covered by one material texture
FIRST_SIZE = 128


@dataclass(frozen=True)
class Material:
    name: str
    lo: tuple[float, float, float]   # colour multiplier at albedo 0 (around the tile colour)
    hi: tuple[float, float, float]   # and at albedo 1
    rough: tuple[float, float]       # roughness at height 0 and 1
    depth: float                     # relief depth in world units (normal map strength)


MATERIALS: tuple[Material, ...] = (
    Material("regolith", (0.55, 0.53, 0.52), (1.45, 1.42, 1.38), (0.95, 0.85), 0.10),
    Material("rock", (0.45, 0.45, 0.47), (1.5, 1.47, 1.42), (0.9, 0.75), 0.22),
    Material("sand", (0.7, 0.66, 0.6), (1.3, 1.28, 1.22), (0.95, 0.9), 0.05),
    Material("snow", (0.78, 0.82, 0.9), (1.18, 1.18, 1.2), (0.7, 0.55), 0.06),
    Material("ice", (0.7, 0.8, 0.9), (1.25, 1.25, 1.25), (0.12, 0.35), 0.03),
    Material("grass", (0.45, 0.5, 0.38), (1.4, 1.5, 1.25), (0.95, 0.85), 0.07),
    Material("crust", (0.55, 0.52, 0.5), (1.35, 1.32, 1.28), (0.9, 0.8), 0.06),
    Material("crystal", (0.6, 0.6, 0.7), (1.5, 1.5, 1.6), (0.25, 0.15), 0.12),
    Material("basalt", (0.5, 0.48, 0.48), (1.55, 1.5, 1.45), (0.9, 0.7), 0.12),
    Material("metal", (0.6, 0.62, 0.66), (1.35, 1.35, 1.38), (0.6, 0.4), 0.04),
)
INDEX = {m.name: i for i, m in enumerate(MATERIALS)}
MAX_LAYERS = len(MATERIALS)
ROCK = INDEX["rock"]

# Ground (and alternate ground) material per planet type.
_GROUND = {"rocky": ("regolith", "crust"), "desert": ("sand", "crust"), "oceanic": ("grass", "regolith"),
           "volcanic": ("basalt", "regolith"), "frozen": ("snow", "rock"), "gaseous": ("regolith", "rock")}
# Biomes whose ground reads differently from the rest of their planet type.
_BIOME_GROUND = {"salt_flats": ("crust", "crystal"), "red_canyons": ("sand", "rock"),
                 "archipelago": ("sand", "grass"), "reef_shallows": ("sand", "crust"),
                 "deep_ocean": ("sand", "regolith"), "tundra_coast": ("snow", "regolith"),
                 "ash_plains": ("regolith", "basalt"), "mesa_canyons": ("crust", "rock"),
                 "regolith_basins": ("regolith", "regolith")}
_TILE = {Tile.ROCK: "rock", Tile.BOUNDARY: "rock", Tile.DEEP_WATER: "sand", Tile.SHALLOW_WATER: "sand",
         Tile.LAVA: "basalt", Tile.ICE: "ice", Tile.VEGETATION: "grass", Tile.CRYSTAL: "crystal",
         Tile.VENT: "basalt", Tile.DUNE: "sand", Tile.CRATER: "basalt", Tile.PAD: "metal"}


def tile_material(tile: int, biome: Any) -> int:
    """Material index for a tile of a biome (``BiomeDef``)."""
    name = _TILE.get(Tile(tile))
    if name is None:
        ground, alt = _BIOME_GROUND.get(biome.id) or _GROUND.get(biome.planet_type, ("regolith", "rock"))
        name = alt if tile == Tile.GROUND_ALT else ground
    if name == "basalt" and tile == Tile.CRATER and biome.planet_type != "volcanic":
        name = "regolith"  # impact craters are bare ground, not lava rock
    return INDEX[name]


MATERIAL_BAKE_FS = """
#version 330 core
""" + bake.BAKE_NOISE + """
uniform float u_size;
uniform int u_mat;
uniform int u_seed;
uniform float u_micro;  // texel-scale grain for the offline 8K bakes of the texture pack (0 in the game)
out vec2 o_lh;  // albedo, height

float crack_line(vec4 v, float width) { return smoothstep(width, 0.0, v.y - v.x); }
// A warp at about the cell size of a P-cell cellular pattern, so its edges bend instead of running straight.
vec2 cell_warp(vec2 uv, int P, int z) {
    return (vec2(pfbm2(uv, P, 3, z), pfbm2(uv, P, 3, z + 1)) - 0.5) * (0.45 / float(P));
}

void main() {
    vec2 uv = gl_FragCoord.xy / u_size;
    int z = u_seed * 977;
    vec2 nb;
    float L = 0.5, h = 0.5;
    float grain = pfbm2(uv, 1024, 2, z + 1);
    if (u_mat == 0) {            // regolith: dusty ground, pebbles, small craters
        float base = pfbm2(uv, 16, 7, z + 2);
        vec4 pv = voro2(uv, 256, z + 3, nb);
        float pebble = smoothstep(0.42, 0.22, pv.x) * step(pv.z, 0.4);
        vec4 cv = voro2(uv, 32, z + 4, nb);
        float q = cv.x / 0.3;
        float crater = step(cv.z, 0.15) * (-(1.0 - q * q) * step(q, 1.0) + 0.5 * exp(-pow((q - 1.0) / 0.25, 2.0)));
        h = 0.35 * base + 0.3 * pebble * (0.6 + 0.4 * pv.z) + 0.12 * grain + 0.15 * crater + 0.2;
        L = 0.48 + 0.3 * (base - 0.5) + 0.18 * pebble * (pv.z - 0.2) + 0.1 * (grain - 0.5) - 0.06 * step(q, 1.0) * step(cv.z, 0.15);
    } else if (u_mat == 1) {     // rock: strata and blocky fractures, warped so nothing runs straight
        float warp = pfbm2(uv, 8, 4, z + 5);
        vec2 w = vec2(pfbm2(uv, 4, 5, z + 41), pfbm2(uv, 4, 5, z + 42)) - 0.5;
        float strata = sin(uv.y * 6.28318 * 32.0 + (warp - 0.5) * 16.0 + w.x * 20.0)
                     * smoothstep(0.3, 0.6, pfbm2(uv, 6, 4, z + 43));  // bedding shows in places, not everywhere
        vec4 bv = voro2(uv + w * 0.06 + cell_warp(uv, 48, z + 70), 24, z + 7, nb);
        float crack = crack_line(bv, 0.04 + 0.05 * pfbm2(uv, 48, 3, z + 44));
        vec4 fv = voro2(uv + w * 0.03, 96, z + 8, nb);
        float fine = crack_line(fv, 0.04) * step(0.45, pfbm2(uv, 16, 3, z + 45));
        float rough = pfbm2(uv, 32, 6, z + 9);
        h = 0.55 + 0.18 * bv.z + 0.25 * (rough - 0.5) + 0.06 * strata - 0.45 * crack - 0.15 * fine;
        L = 0.45 + 0.1 * strata + 0.12 * (bv.z - 0.5) + 0.15 * (rough - 0.5) - 0.3 * crack - 0.1 * fine;
    } else if (u_mat == 2) {     // sand: wind ripples bending around
        float warp = pfbm2(uv, 8, 4, z + 10);
        float warp2 = pfbm2(uv, 4, 5, z + 46);
        // Two ripple trains the wind laid down at different times, wavelengths wandering, crossing in places.
        float phase = uv.x * 6.28318 * 96.0 + uv.y * 6.28318 * 24.0 + (warp - 0.5) * 30.0 + (warp2 - 0.5) * 60.0;
        float phase2 = uv.x * 6.28318 * 32.0 - uv.y * 6.28318 * 80.0 + (warp2 - 0.5) * 50.0;
        float r1 = pow(0.5 + 0.5 * sin(phase + 0.6 * sin(phase)), 1.4);
        float r2 = pow(0.5 + 0.5 * sin(phase2 + 0.6 * sin(phase2)), 1.6);
        float mixr = smoothstep(0.4, 0.65, pfbm2(uv, 4, 5, z + 47));
        float r = mix(r1, r2, mixr) * (0.55 + 0.45 * pfbm2(uv, 16, 4, z + 48));
        float swell = pfbm2(uv, 4, 4, z + 11);
        // Coarse grains and small pebbles left in the troughs.
        vec4 pv = voro2(uv, 300, z + 49, nb);
        float pebble = step(pv.z, 0.06) * smoothstep(0.35, 0.15, pv.x) * (1.0 - r);
        h = 0.45 * r + 0.35 * swell + 0.1 * grain + 0.05 + 0.15 * pebble;
        L = 0.5 + 0.07 * (r - 0.5) + 0.12 * (grain - 0.5) + 0.12 * (swell - 0.5) - 0.1 * pebble;
    } else if (u_mat == 3) {     // snow: soft drifts, wind-carved ridges, sparkle
        float drift = pfbm2(uv, 8, 6, z + 12);
        float warp = pfbm2(uv, 16, 3, z + 13);
        float warp2 = pfbm2(uv, 4, 4, z + 50);
        float sast = 1.0 - abs(sin(uv.x * 6.28318 * 40.0 + uv.y * 6.28318 * 6.0 + (warp - 0.5) * 14.0 + (warp2 - 0.5) * 30.0));
        sast = pow(sast, 3.0) * smoothstep(0.35, 0.6, pfbm2(uv, 8, 3, z + 14));
        // A wind crust, cracked into faint plates where it's thin.
        vec4 cv = voro2(uv + (vec2(warp, warp2) - 0.5) * 0.04, 40, z + 51, nb);
        float crust = crack_line(cv, 0.025) * smoothstep(0.5, 0.65, pfbm2(uv, 6, 4, z + 52));
        drift -= 0.12 * crust;
        float sparkle = step(0.985, h1(ivec3(ivec2(gl_FragCoord.xy), z + 15)));
        h = 0.6 * drift + 0.25 * sast + 0.05 * grain + 0.1;
        L = 0.72 + 0.12 * (drift - 0.5) + 0.25 * sparkle + 0.04 * (grain - 0.5);
    } else if (u_mat == 4) {     // ice: glassy sheet, white fractures, trapped bubbles
        float body = pfbm2(uv, 8, 5, z + 16);
        vec4 cv = voro2(uv + cell_warp(uv, 24, z + 60), 12, z + 17, nb);
        vec4 fv = voro2(uv + cell_warp(uv, 96, z + 62), 48, z + 18, nb);
        float crack = crack_line(cv, 0.03) + 0.5 * crack_line(fv, 0.02);
        float bubbles = smoothstep(0.2, 0.1, voro2(uv, 512, z + 19, nb).x) * 0.5;
        h = 0.55 + 0.12 * (body - 0.5) - 0.2 * crack;
        L = 0.45 + 0.12 * (body - 0.5) + 0.35 * min(crack, 1.0) + 0.1 * bubbles;
    } else if (u_mat == 5) {     // grass: clumps of blades, bare and dry patches
        vec4 cv = voro2(uv, 192, z + 20, nb);
        float clump = smoothstep(0.75, 0.1, cv.x);
        float blades = pfbm2(uv, 1024, 3, z + 21);
        float dry = 0.6 * smoothstep(0.42, 0.75, pfbm2(uv, 8, 5, z + 22));
        float patchy = pfbm2(uv, 32, 4, z + 23);
        h = 0.45 * clump + 0.35 * blades + 0.15 * patchy;
        L = 0.3 + 0.35 * blades * (0.5 + 0.5 * clump) + 0.2 * dry + 0.1 * (cv.z - 0.5);
    } else if (u_mat == 6) {     // crust: dried plates curled up at the cracks
        vec2 w = vec2(pfbm2(uv, 4, 5, z + 53), pfbm2(uv, 4, 5, z + 54)) - 0.5;
        vec4 pv = voro2(uv + w * 0.05 + cell_warp(uv, 40, z + 64), 20, z + 24, nb);
        float edge = pv.y - pv.x;
        float crack = smoothstep(0.06, 0.015, edge);
        float curl = smoothstep(0.25, 0.06, edge);
        vec4 sv = voro2(uv + w * 0.03 + cell_warp(uv, 160, z + 66), 80, z + 25, nb);
        float small = smoothstep(0.04, 0.0, sv.y - sv.x) * 0.5;
        h = 0.6 + 0.15 * curl - 0.55 * crack - 0.15 * small + 0.08 * (grain - 0.5);
        L = 0.58 + 0.12 * (pv.z - 0.5) - 0.35 * crack - 0.1 * small + 0.08 * (grain - 0.5);
    } else if (u_mat == 7) {     // crystal: clusters of faceted points, big ones standing out of fine ones
        vec2 w = vec2(pfbm2(uv, 4, 4, z + 55), pfbm2(uv, 4, 4, z + 56)) - 0.5;
        vec4 cv = voro2(uv + w * 0.04, 40, z + 26, nb);
        vec4 bv = voro2(uv + w * 0.08, 12, z + 57, nb);
        float edge = cv.y - cv.x;
        float big = step(bv.z, 0.3) * smoothstep(0.55, 0.0, bv.x);
        h = mix(0.75 - cv.x * 1.0 + 0.15 * cv.z, 1.0 - bv.x * 1.2, big * 0.8);
        L = 0.5 + 0.25 * cv.z + 0.25 * smoothstep(0.05, 0.0, edge) + 0.15 * big * (bv.z * 3.0)
          + 0.2 * big * smoothstep(0.04, 0.0, bv.y - bv.x) + 0.1 * (grain - 0.5);
    } else if (u_mat == 8) {     // basalt: porous, columnar joints
        float base = pfbm2(uv, 16, 6, z + 27);
        vec4 pv = voro2(uv, 320, z + 28, nb);
        float pit = smoothstep(0.3, 0.08, pv.x) * step(pv.z, 0.5);
        vec2 w = vec2(pfbm2(uv, 4, 4, z + 58), pfbm2(uv, 4, 4, z + 59)) - 0.5;
        vec4 jv = voro2(uv + w * 0.03 + cell_warp(uv, 48, z + 68) * 0.6, 24, z + 29, nb);
        float joint = crack_line(jv, 0.05);
        h = 0.55 + 0.25 * (base - 0.5) - 0.3 * pit - 0.4 * joint + 0.08 * jv.z;
        L = 0.42 + 0.15 * (base - 0.5) - 0.15 * pit - 0.2 * joint + 0.08 * (jv.z - 0.5);
    } else {                     // metal: the landing pad's deck: tread plate, grating, plain plates, wear
        vec2 g = uv * vec2(8.0, 16.0);
        float row = floor(g.y);
        g.x += 0.5 * mod(row, 2.0);                       // staggered rows, like real decking
        vec2 f = fract(g);
        ivec2 cell = ivec2(int(floor(g.x)) & 7, int(row) & 15);
        vec3 id = h3(ivec3(cell, z + 30));
        float e = min(min(f.x, 1.0 - f.x) * 0.5, min(f.y, 1.0 - f.y));
        float seam = 1.0 - smoothstep(0.0, 0.02, e);
        float scuff = pfbm2(uv, 64, 4, z + 31);
        float streak = pn2xy(vec2(uv.x * 2048.0, uv.y * 64.0), ivec2(2048, 64), z + 32);
        h = 0.6 + 0.04 * (scuff - 0.5);
        L = 0.5 + 0.14 * (id.x - 0.5) + 0.12 * (scuff - 0.5) + 0.05 * (streak - 0.5);
        vec2 pp = vec2(f.x * 2.0, f.y);                   // plate space, square
        if (id.y < 0.45) {        // tread plate: raised diamonds in a herringbone
            vec2 t = pp * 14.0;
            vec2 tf = fract(t) - 0.5;
            bool flip = mod(floor(t.x) + floor(t.y), 2.0) > 0.5;
            vec2 r = flip ? vec2(tf.x + tf.y, tf.x - tf.y) : vec2(tf.x - tf.y, tf.x + tf.y);
            float lug = smoothstep(0.1, 0.05, abs(r.x) * 0.35 + abs(r.y) * 1.2 - 0.25);
            h += 0.12 * lug;
            L += 0.08 * lug * (0.5 + scuff);              // worn bright on top
        } else if (id.y < 0.6) {  // grating: deep slots for drainage and exhaust
            float slot = smoothstep(0.32, 0.38, abs(fract(pp.x * 10.0) - 0.5)) ;
            float frame = step(0.08, min(min(pp.x, 2.0 - pp.x), min(f.y, 1.0 - f.y)));
            float open = frame * (1.0 - slot);
            h -= 0.45 * open;
            L -= 0.32 * open;
        }
        // Bolts in each corner and a tie-down ring now and then.
        vec2 c = abs(pp - vec2(1.0, 0.5)) - vec2(0.9, 0.42);
        float bolt = smoothstep(0.035, 0.022, length(c));
        h += 0.18 * bolt - 0.45 * seam;
        L += 0.12 * bolt - 0.2 * seam;
        if (id.z < 0.08) {
            float d = abs(length(pp - vec2(1.0, 0.5)) - 0.14);
            float ring = smoothstep(0.03, 0.015, d);
            h += 0.14 * ring;
            L += 0.1 * ring;
        }
        // Oil stains and scorch from engines.
        float stain = smoothstep(0.6, 0.75, pfbm2(uv, 8, 6, z + 33));
        L -= 0.16 * stain;
    }
    if (u_micro > 0.0) {
        // Finer than the game's own bakes resolve: grit and pores at a few texels (at 4K about 2 cm).
        float m = pfbm2(uv, max(256, int(u_size) / 4), 2, z + 40);
        float k = u_mat == 9 ? 0.4 : (u_mat == 4 ? 0.3 : 1.0);  // deck plate and ice stay smoother
        h += u_micro * k * 0.05 * (m - 0.5);
        L += u_micro * k * 0.06 * (m - 0.5);
    }
    o_lh = vec2(clamp(L, 0.0, 1.0), clamp(h, 0.0, 1.0));
}
"""

MATERIAL_NORMAL_FS = """
#version 330 core
uniform sampler2D u_lh;
uniform float u_size;
uniform float u_slope;   // relief depth x texels per world unit
out vec4 o_mat;
float hgt(ivec2 p) {
    int n = int(u_size);
    return texelFetch(u_lh, ivec2((p.x + n) % n, (p.y + n) % n), 0).g;  // wrap: the material tiles
}
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    vec2 lh = texelFetch(u_lh, p, 0).rg;
    float dx = (hgt(p + ivec2(1, 0)) - hgt(p - ivec2(1, 0))) * 0.5 * u_slope;
    float dy = (hgt(p + ivec2(0, 1)) - hgt(p - ivec2(0, 1))) * 0.5 * u_slope;
    vec3 n = normalize(vec3(-dx, -dy, 1.0));
    o_mat = vec4(lh.x, lh.y, n.x * 0.5 + 0.5, n.y * 0.5 + 0.5);
}
"""


def anisotropy(quality: str, integrated: bool) -> float:
    """Anisotropic filtering for the ground materials: off on low, 4x on integrated GPUs, else 8x."""
    if quality == "low":
        return 1.0
    return 4.0 if integrated else 8.0


class MaterialSet:
    """The baked materials of one landing zone: a texture array plus the layer of each material."""

    def __init__(self, bank: MaterialBank, materials: list[int], seed: int) -> None:
        self.bank = bank
        self.materials = materials
        self.layer = {m: i for i, m in enumerate(materials)}
        self.seed = seed
        self.array: Any = None
        self.size = 0
        self.bytes = 0
        #: The texture pack's maps once loaded: (albedo+height, normal) compressed arrays, used instead of
        #: ``array``; and the zone's offset into them (the pack has one texture per material, so each zone
        #: starts somewhere else in it).
        self.pack: tuple[Any, Any] | None = None
        self._aniso: float | None = None
        self.shift = ((seed * 0.6180339887) % 1.0, (seed * 0.7548776662) % 1.0)
        self._install(bank.run_now(self._bake(FIRST_SIZE)))
        pack = bank.pack
        if pack is not None and all(MATERIALS[m].name in pack.ground for m in materials):
            sets = [pack.ground[MATERIALS[m].name] for m in materials]
            size = min(texpack.ground_size(bank.quality, bank.bakery.integrated, bank.bakery.vram_mb), *(sf.size for sf in sets))
        else:
            size = 0
        if size >= bake.max_size(bank.quality, bank.bakery.integrated):  # never coarser than a bake
            bank.bakery.add(("materials", id(self)), self._load_pack(sets, size))
        else:
            target = bake.max_size(bank.quality, bank.bakery.integrated)
            if target > self.size:
                bank.bakery.add(("materials", id(self)), self._upgrade(target))

    def _load_pack(self, sets: list[Any], size: int) -> Iterator[float]:
        """Stream the pack's maps in (a few MB a frame); on any failure, bake as without a pack."""
        arrays: list[Any] = []
        try:
            levels = texpack.mip_levels(size)
            aniso = anisotropy(self.bank.aniso_quality, self.bank.bakery.integrated)
            for _ in range(2):
                arrays.append(gltex.CompressedArray(size, len(sets), levels, aniso))

            def ready(level: int) -> None:
                self.pack = (arrays[0], arrays[1])
                self.size = texpack.level_size(size, level)
                self.bytes = arrays[0].bytes + arrays[1].bytes

            yield from texpack.stream((arrays[0], arrays[1]), sets, size, ready)
            arrays = []  # the set owns them now
        except Exception as error:  # noqa: BLE001 - the pack is an extra: fall back to baking
            log.warning("Texture pack ground materials unavailable (%s): baking them instead", error)
            self.pack, self.size = None, self.baked_size
            target = bake.max_size(self.bank.quality, self.bank.bakery.integrated)
            if self.array is not None and target > self.size:
                yield from self._upgrade(target)
        finally:
            if arrays:  # failed, or released while loading
                self.pack = None
            for a in arrays:
                a.release()

    def _install(self, result: tuple[Any, int]) -> None:
        array, size = result
        if self.array is not None:
            self.array.release()
        self.array, self.size = array, size
        self.baked_size = size
        self.bytes = size * size * 4 * len(self.materials) * 4 // 3

    def _upgrade(self, target: int) -> Iterator[float]:
        size = self.size
        while size < target:
            size = min(target, size * 4)
            holder: list[Any] = []
            yield from self._bake(size, holder)
            if self.array is None:  # released while baking
                holder[0][0].release()
                return
            self._install(holder[0])

    def _bake(self, size: int, out: list | None = None) -> Iterator[float]:
        from starbound_remastered.gfx.renderer import set_uniform

        bank = self.bank
        ctx = bank.ctx
        layers = len(self.materials)
        array = ctx.texture_array((size, size, layers), 4)
        lh = ctx.texture((size, size), 2, dtype="f4")
        final = ctx.texture((size, size), 4)
        pbo = ctx.buffer(reserve=size * size * 4)
        fbo1 = ctx.framebuffer(color_attachments=[lh])
        fbo2 = ctx.framebuffer(color_attachments=[final])
        done = False
        try:
            ctx.disable(moderngl.BLEND | moderngl.DEPTH_TEST | moderngl.CULL_FACE)
            for layer, m in enumerate(self.materials):
                p = bank.bake_prog
                set_uniform(p, "u_size", float(size))
                set_uniform(p, "u_mat", m)
                set_uniform(p, "u_seed", self.seed % 997)
                for vp in bake.tiles(size):
                    fbo1.use()
                    ctx.viewport = vp
                    bank.vaos[p].render(moderngl.TRIANGLES, vertices=3)
                    yield vp[2] * vp[3] * 8.0
                q = bank.normal_prog
                lh.use(15)
                set_uniform(q, "u_lh", 15)
                set_uniform(q, "u_size", float(size))
                set_uniform(q, "u_slope", MATERIALS[m].depth * size / SPAN)
                for vp in bake.tiles(size):
                    fbo2.use()
                    ctx.viewport = vp
                    bank.vaos[q].render(moderngl.TRIANGLES, vertices=3)
                    yield vp[2] * vp[3] * 0.5
                fbo2.read_into(pbo, components=4)
                array.write(pbo, viewport=(0, 0, layer, size, size, 1))
                yield size * size * 0.25
            array.build_mipmaps()
            array.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
            array.anisotropy = anisotropy(bank.aniso_quality, bank.bakery.integrated)
            array.repeat_x = array.repeat_y = True
            done = True
            result = (array, size)
            if out is not None:
                out.append(result)
            else:
                bank.last_result = result
        finally:
            for obj in (fbo1, fbo2, lh, final, pbo):
                obj.release()
            if not done:
                array.release()

    def release(self) -> None:
        self.bank.bakery.cancel(lambda key: key == ("materials", id(self)))
        if self.array is not None:
            self.array.release()
            self.array = None
        if self.pack is not None:
            for a in self.pack:
                a.release()
            self.pack = None



class MaterialBank:
    """Bake programs and the material sets of recent landing zones (owned by the terrain painter)."""

    def __init__(self, ctx: moderngl.Context, bakery: bake.Bakery, quality: str) -> None:
        self.ctx = ctx
        self.bakery = bakery
        self.quality = quality
        self.aniso_quality = quality  # the anisotropic filtering's own level (``DisplayConfig.anisotropy``)
        self.bake_prog = ctx.program(vertex_shader=bake.BAKE_VS, fragment_shader=MATERIAL_BAKE_FS)
        self.normal_prog = ctx.program(vertex_shader=bake.BAKE_VS, fragment_shader=MATERIAL_NORMAL_FS)
        self.vaos = {p: ctx.vertex_array(p, []) for p in (self.bake_prog, self.normal_prog)}
        self.sets: dict[Any, MaterialSet] = {}
        self.last_result: Any = None
        self.pack: texpack.Pack | None = None  # set by the terrain painter from the settings

    def run_now(self, job: Iterator[float]) -> Any:
        self.last_result = None
        self.bakery.run_now(job)
        return self.last_result

    def for_zone(self, key: Any, materials: list[int], seed: int) -> MaterialSet:
        mset = self.sets.get(key)
        if mset is None or mset.materials != materials:
            if mset is not None:
                mset.release()
            # One zone at a time: a landing replaces the previous zone's materials.
            for other in self.sets.values():
                other.release()
            self.sets = {}
            mset = MaterialSet(self, materials, seed)
            self.sets[key] = mset
        return mset

    def release(self) -> None:
        for mset in self.sets.values():
            mset.release()
        self.sets = {}
        for vao in self.vaos.values():
            vao.release()
        self.bake_prog.release()
        self.normal_prog.release()
