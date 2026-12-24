"""Generates the high-resolution texture pack (``gfx/texpack.py``) offline, on the GPU.

    python -m starbound_remastered.gfx.packgen OUT_DIR [--ground-size 4096] [--detail-size 8192] [--globe-size 4096]
                                                       [--only NAME...]

Everything is procedural, from the game's own generators, so the pack carries no third-party art:

* **Ground materials:** ``materials.MATERIAL_BAKE_FS``, the shader the game bakes landing zones with,
  run at 4096 px with an extra octave of texel-scale grit (``u_micro``).
* **Detail layers:** ``DETAIL_BAKE_FS`` below: hull plating for ships and stations (panels split at
  random, bevels, seams, rivet rows, vents, hatches, greeble plates, scratches, grime), asteroid rock
  (fractured, and pitted with craters), close-orbit surface detail for five kinds of planet, and
  globe-scale detail for all six kinds seen from space (basins and rays, canyon systems, mountain chains,
  shield volcanoes, ice lineae, gas-giant band turbulence).

Then three passes the game can't afford while it runs:

* **ambient occlusion** from the height field: 12 directions, 10 steps each out to 1/32 of the texture,
  the horizon angle in each (about 240 texture reads a texel);
* **edge wear:** convex edges lighter, creases darker, from the height field's curvature at two scales;
* **normals** from a full-precision Sobel filter over the 32-bit height field (wrapped, so it tiles).

The maps are read back at 32-bit precision, box-filtered into mip levels and block-compressed. Sets that
already exist are skipped unless ``--force``. Ten 4K materials, eight 8K close-up layers (hull plating of
six kinds, two of rock) and eleven 4K planet layers take about 10-15 minutes and 2.3 GB of disk.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import moderngl
import numpy as np

from starbound_remastered.gfx import bake, materials, texpack

log = logging.getLogger(__name__)

GENERATOR_VERSION = 2  # 2 (1.3): new hull layers, reworked looks, 8K close-up / 4K ground
TILE = 1024  # draw tiles: keeps every draw short (GPU watchdogs) at 8K
SEED = 17

# Relief per detail layer: surface height (0-1) in texture widths. Normal strength follows from it.
DETAIL_RELIEF = {"hull_ship": 0.0016, "hull_station": 0.0018, "rock_stone": 0.006, "rock_pitted": 0.006,
                 "hull_derelict": 0.0026, "hull_alien": 0.0022, "hull_bastion": 0.002, "hull_quiet": 0.0018,
                 "planet_rocky": 0.004, "planet_desert": 0.003, "planet_oceanic": 0.004, "planet_volcanic": 0.004,
                 "planet_frozen": 0.003, "orbit_rocky": 0.003, "orbit_desert": 0.003, "orbit_oceanic": 0.004,
                 "orbit_volcanic": 0.003, "orbit_frozen": 0.002, "orbit_gaseous": 0.001}
# How strongly the baked occlusion and edge wear show in the albedo.
DETAIL_AO = {"hull_ship": 0.5, "hull_station": 0.55, "hull_derelict": 0.65, "hull_alien": 0.55, "hull_bastion": 0.6,
             "hull_quiet": 0.45}

DETAIL_BAKE_FS = """
#version 330 core
""" + bake.BAKE_NOISE + """
uniform float u_size;
uniform int u_layer;
uniform int u_seed;
out vec2 o_lh;

// Periodic fbm over P.x by P.y cells (stretched along one axis: streaks and bands).
float pfbm2xy(vec2 uv, ivec2 P, int octaves, int z) {
    float a = 0.5, s = 0.0;
    for (int i = 0; i < 10; i++) {
        if (i >= octaves) break;
        s += a * pn2xy(uv * vec2(P), P, z + i * 131);
        P *= 2;
        a *= 0.5;
    }
    return s;
}
float crack_line(vec4 v, float width) { return smoothstep(width, 0.0, v.y - v.x); }
float crater(vec4 cv, float radius, float chance) {
    float q = cv.x / radius;
    return step(cv.z, chance) * (-(1.0 - q * q) * step(q, 1.0) + 0.55 * exp(-pow((q - 1.0) / 0.22, 2.0)));
}
float box_dist(vec2 p, vec2 lo, vec2 hi) { return min(min(p.x - lo.x, hi.x - p.x), min(p.y - lo.y, hi.y - p.y)); }
float rbox(vec2 p, vec2 c, vec2 half_, float r) {  // signed distance to a rounded box (negative inside)
    vec2 q = abs(p - c) - half_ + r;
    return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - r;
}

// Hull plating: P x P cells, each a whole panel or split in two or four; bevels, seams, rivets, vents,
// hatches, greeble plates, scratches and grime. ``ribbed`` adds the station's ribs and pipe runs.
void hull(vec2 uv, int P, int z, bool station, out float L, out float h) {
    vec2 g = uv * float(P);
    ivec2 cell = wrap2(ivec2(floor(g)), ivec2(P));
    vec2 f = fract(g);
    float s = h1(ivec3(cell, z));
    vec2 lo = vec2(0.0), hi = vec2(1.0);
    int sub = 0;
    if (s > 0.35 && s <= 0.6) { if (f.x < 0.5) hi.x = 0.5; else { lo.x = 0.5; sub = 1; } }
    else if (s > 0.6 && s <= 0.85) { if (f.y < 0.5) hi.y = 0.5; else { lo.y = 0.5; sub = 2; } }
    else if (s > 0.85) {
        if (f.x < 0.5) hi.x = 0.5; else { lo.x = 0.5; sub += 1; }
        if (f.y < 0.5) hi.y = 0.5; else { lo.y = 0.5; sub += 2; }
    }
    vec3 id = h3(ivec3(cell * 4 + sub, z + 1));
    float e = box_dist(f, lo, hi);
    float seam = 1.0 - smoothstep(0.004, 0.011, e);
    float bevel = smoothstep(0.011, 0.04, e);
    h = 0.62 + (id.x - 0.5) * 0.06 - 0.18 * (1.0 - bevel) - 0.3 * seam;
    L = 0.5 + (id.y - 0.5) * 0.18 - 0.22 * seam;
    // Brushed grain, along x or y panel by panel: plates were cut from different sheets.
    float brush = id.x > 0.5 ? pn2xy(vec2(uv.x * 16.0, uv.y * 4096.0), ivec2(16, 4096), z + 8)
                             : pn2xy(vec2(uv.x * 4096.0, uv.y * 16.0), ivec2(4096, 16), z + 9);
    L += 0.035 * (brush - 0.5);
    vec2 c = (lo + hi) * 0.5, half_ = (hi - lo) * 0.5;
    // Rivets in rows just inside the edges.
    vec2 rp = (f - lo) / 0.06;
    vec2 rq = fract(rp) - 0.5;
    float ring = smoothstep(0.03, 0.05, e) * (1.0 - smoothstep(0.05, 0.07, e));
    float rivet = ring * smoothstep(0.32, 0.18, length(rq));
    h += 0.07 * rivet * sqrt(max(0.0, 1.0 - dot(rq, rq) * 9.0));
    L += 0.12 * rivet;
    float kind = id.z;
    if (kind < 0.12) {           // vent: a grille of recessed slots
        float inside = -rbox(f, c, half_ - 0.1, 0.03);
        float slots = smoothstep(0.35, 0.5, abs(fract((f.y - lo.y) * 28.0) - 0.5) * 2.0);
        float in_ = smoothstep(0.0, 0.008, inside);
        h -= in_ * (0.12 + 0.12 * slots);
        L -= in_ * (0.18 + 0.15 * slots);
    } else if (kind < 0.2) {     // hatch: a rounded recessed outline and a handle
        float d = rbox(f, c, half_ * 0.7, 0.06);
        float groove = 1.0 - smoothstep(0.004, 0.01, abs(d));
        h -= 0.16 * groove;
        L -= 0.2 * groove;
        float handle = 1.0 - smoothstep(0.0, 0.006, rbox(f, c + vec2(0.0, half_.y * 0.35), vec2(half_.x * 0.25, 0.012), 0.01));
        h += 0.08 * handle;
        L += 0.08 * handle;
    } else if (kind < 0.34) {    // greeble plate: a smaller raised plate
        vec2 gc = c + (id.xy - 0.5) * half_ * 0.5;
        float d = rbox(f, gc, half_ * vec2(0.35 + 0.2 * id.y, 0.3 + 0.2 * id.x), 0.02);
        float plate = 1.0 - smoothstep(0.0, 0.01, d);
        h += 0.08 * plate;
        L += 0.05 * plate * (id.x - 0.3);
        h -= 0.05 * (1.0 - smoothstep(0.002, 0.006, abs(d)));
    }
    if (station) {
        if (kind > 0.6 && kind < 0.85) {   // ribbed panels
            float rib = 0.5 + 0.5 * cos((f.x - lo.x) * 6.28318 * 10.0);
            h += 0.07 * rib * bevel;
            L += 0.05 * (rib - 0.5) * bevel;
        }
        // Pipe runs across the whole sheet, every fourth row of cells.
        // Two pipes side by side, held by clamps, with a shadow on the plating beneath.
        float py = fract(uv.y * float(P) / 4.0 + 0.37);
        float clampx = smoothstep(0.03, 0.015, abs(fract(uv.x * float(P) / 2.0) - 0.5));
        for (int k = 0; k < 2; k++) {
            float r = k == 0 ? 0.04 : 0.025;
            float c0 = k == 0 ? 0.5 : 0.565;
            float q = (py - c0) / r;
            float pipe = 1.0 - smoothstep(0.85, 1.0, abs(q));
            float profile = sqrt(max(0.0, 1.0 - q * q));
            float joint = smoothstep(0.02, 0.0, abs(fract(uv.x * float(P) / 2.0 + 0.13 * float(k)) - 0.5) - 0.47);
            h = mix(h, 0.8 + 0.14 * profile * (r / 0.04) + 0.03 * joint, pipe);
            L = mix(L, 0.3 + 0.32 * profile - 0.08 * joint, pipe);
            L -= 0.12 * (1.0 - pipe) * smoothstep(2.2, 1.0, abs(q)) * step(0.0, c0 - py);  // shadow below
        }
        float band = 1.0 - smoothstep(0.075, 0.085, abs(py - 0.53));
        h = mix(h, 0.97, clampx * band);
        L = mix(L, 0.42, clampx * band);
    }
    // Scratches: thin streaks along two directions, mostly on panel faces.
    float s1 = pn2xy(vec2(uv.x * 2048.0, uv.y * 24.0), ivec2(2048, 24), z + 3);
    float s2 = pn2xy(vec2(uv.y * 2048.0, uv.x * 24.0), ivec2(2048, 24), z + 4);
    float mask = smoothstep(0.55, 0.75, pfbm2(uv, 8, 4, z + 5));
    float scratch = max(smoothstep(0.9, 0.97, s1), smoothstep(0.92, 0.98, s2)) * mask * bevel;
    L += 0.16 * scratch;
    h -= 0.015 * scratch;
    // Grime: faint blotches, gathering along the seams and running down from them in streaks.
    float grime = pfbm2(uv, 16, 6, z + 6);
    float runoff = pfbm2xy(uv, ivec2(P * 6, 2), 4, z + 10) * smoothstep(0.35, 0.7, pfbm2(uv, 8, 3, z + 11));
    L -= 0.05 * smoothstep(0.5, 0.8, grime) + 0.1 * (1.0 - bevel) * grime + 0.09 * smoothstep(0.45, 0.75, runoff);
    // Paint worn through to bright metal where hands, tools and grit catch the panel edges.
    float chip = smoothstep(0.62, 0.7, pfbm2(uv, 64, 5, z + 12)) * (1.0 - smoothstep(0.02, 0.09, e));
    L += 0.2 * chip * (1.0 - seam);
    h -= 0.012 * chip;
    L += 0.03 * (pfbm2(uv, 512, 2, z + 7) - 0.5);
}

// The derelict: hull plating burned in great scorched swathes, paint blistered at the burn's edge, torn open
// to the ribs in places, and pitted by years of micrometeoroids.
void derelict_hull(vec2 uv, int z, out float L, out float h) {
    hull(uv, 12, z, false, L, h);
    vec2 w = vec2(pfbm2(uv, 4, 5, z + 200), pfbm2(uv, 4, 5, z + 201)) - 0.5;
    float burn = smoothstep(0.38, 0.66, pfbm2(uv + w * 0.15, 3, 7, z + 202));
    float edge = smoothstep(0.15, 0.5, burn) * (1.0 - smoothstep(0.5, 0.9, burn));
    vec2 nb;
    vec4 bv = voro2(uv, 220, z + 203, nb);
    float blister = edge * step(bv.z, 0.6) * smoothstep(0.42, 0.1, bv.x);
    L = L * mix(1.0, 0.28, burn) + 0.06 * blister;
    h += 0.05 * blister - 0.02 * burn;
    // Heat-warped plates: a slow wobble in the height where it burned hottest.
    h += 0.05 * burn * (pfbm2(uv, 24, 3, z + 204) - 0.5);
    // Tears: ragged holes down to the frame, the ribs showing through.
    vec4 tv = voro2(uv + w * 0.3, 3, z + 205, nb);
    float size = 0.08 + 0.2 * fract(tv.z * 7.31);                     // holes of every size
    float ragged = size * (0.55 + 0.9 * pfbm2(uv, 24, 5, z + 206));    // torn, not punched
    float torn = step(tv.z, 0.35);
    float hole = torn * smoothstep(ragged + 0.006, ragged - 0.006, tv.x);
    float lip = torn * smoothstep(ragged + 0.05, ragged, tv.x) * (1.0 - hole);
    // Frame members behind the hole: a few, bent, at the angle the ship was built along.
    vec2 rp = uv + w * 0.02;
    float rib = smoothstep(0.08, 0.03, abs(fract(rp.x * 24.0) - 0.5)) * step(0.4, pn2(uv * 48.0, 48, z + 208))
              + smoothstep(0.05, 0.02, abs(fract(rp.y * 8.0) - 0.5));
    rib = min(rib, 1.0) * smoothstep(0.0, 0.5, tv.x / max(ragged, 1e-3));   // lit near the edge, dark deep in
    h = mix(h, 0.04 + 0.34 * rib, hole);
    L = mix(L, 0.04 + 0.28 * rib, hole);
    h += 0.07 * lip;      // the plating curls outward at the tear
    L = mix(L, L * 0.5 + 0.03, lip);
    // Micrometeoroid pits everywhere.
    vec4 mv = voro2(uv, 640, z + 207, nb);
    float pit = step(mv.z, 0.25) * smoothstep(0.3, 0.12, mv.x);
    h -= 0.04 * pit;
    L -= 0.08 * pit;
}

// Alien plating: overlapping chitin scales grown over a crystalline lattice, fed by raised glassy veins.
void alien_hull(vec2 uv, int z, out float L, out float h) {
    vec2 w = vec2(pfbm2(uv, 4, 4, z + 210), pfbm2(uv, 4, 4, z + 211)) - 0.5;
    vec2 q = (uv + w * 0.06) * vec2(12.0, 16.0);
    float row = floor(q.y);
    q.x += 0.5 * mod(row, 2.0);
    vec2 f = fract(q) - vec2(0.5, 0.0);
    ivec2 cell = ivec2(int(floor(q.x)) % 12, int(row) % 16);
    float id = h1(ivec3(cell, z + 212));
    float r = length(f * vec2(1.0, 1.4) - vec2(0.0, 0.2));
    float scale = smoothstep(0.62, 0.5, r);           // the scale's rounded lower edge
    float rise = clamp(f.y, 0.0, 1.0);               // each scale tucks under the next row up
    // Growth lines across each scale, like the rings of a shell.
    float growth = 0.5 + 0.5 * sin(r * 6.28318 * 9.0 + 3.0 * pfbm2(uv, 64, 2, z + 218));
    h = 0.35 + 0.35 * scale * (0.4 + 0.6 * rise) + 0.05 * (id - 0.5) + 0.015 * growth * scale;
    L = 0.45 + 0.1 * scale * rise + 0.12 * (id - 0.5) - 0.1 * (1.0 - scale) + 0.04 * growth * scale;
    float ridge = smoothstep(0.03, 0.0, abs(f.x)) * scale * 0.5;  // a keel down each scale
    h += 0.04 * ridge;
    L += 0.05 * ridge;
    // Crystal: faceted outcrops where the lattice shows through the shell.
    vec2 nb;
    vec4 cv = voro2(uv + w * 0.05, 48, z + 213, nb);
    float crystal = smoothstep(0.6, 0.66, pfbm2(uv + w * 0.1, 6, 5, z + 214));
    float facet = 0.85 - cv.x * 1.2 + 0.2 * cv.z;
    h = mix(h, max(h, facet), crystal);
    L = mix(L, 0.45 + 0.3 * cv.z + 0.2 * smoothstep(0.05, 0.0, cv.y - cv.x), crystal);
    // Veins: branching raised channels, glassy and bright.
    float v1 = 1.0 - abs(pfbm2(uv + w * 0.2, 5, 6, z + 215) * 2.0 - 1.0);
    float v2 = 1.0 - abs(pfbm2(uv + w * 0.3, 14, 5, z + 216) * 2.0 - 1.0);
    float vein = max(pow(v1, 40.0), 0.5 * pow(v2, 60.0));
    h += 0.1 * vein;
    L += 0.18 * vein;
    // Pores.
    vec4 pv = voro2(uv, 300, z + 217, nb);
    float pore = step(pv.z, 0.3) * smoothstep(0.22, 0.08, pv.x) * (1.0 - crystal);
    h -= 0.05 * pore;
    L -= 0.12 * pore;
}

// The Ninefold Bastion: a station pieced together from nine colony ships. Regions of different plating,
// each its own tone and panel size, joined by heavy weld beads, with riveted patch plates over old damage.
void bastion_hull(vec2 uv, int z, out float L, out float h) {
    vec2 w = vec2(pfbm2(uv, 4, 4, z + 220), pfbm2(uv, 4, 4, z + 221)) - 0.5;
    vec2 nb;
    vec4 rv = voro2(uv + w * 0.06, 4, z + 222, nb);
    int region = int(rv.z * 9.0);                         // which of the nine ships this came from
    int sizes[4] = int[4](8, 12, 16, 20);
    hull(uv, sizes[region % 4], z + region * 37, region % 3 == 0, L, h);
    L = 0.5 + (L - 0.5) * 0.9 + 0.2 * (fract(rv.z * 9.0 * 0.618) - 0.5);
    // Weld beads where the hulls meet: raised, rippled, darkened by heat on either side.
    float d = rv.y - rv.x;
    float bead = smoothstep(0.035, 0.015, d);
    float ripple = 0.5 + 0.5 * sin((uv.x + uv.y) * 6.28318 * 900.0 + 6.0 * pfbm2(uv, 64, 2, z + 223));
    float heat = smoothstep(0.12, 0.03, d) * (1.0 - bead);
    h = mix(h, 0.82 + 0.06 * ripple, bead);
    L = mix(L, 0.46 + 0.1 * ripple, bead) - 0.14 * heat;
    // Patch plates over old damage, riveted around their edges.
    vec2 g = uv * 10.0;
    ivec2 cell = wrap2(ivec2(floor(g)), ivec2(10));
    vec3 id = h3(ivec3(cell, z + 224));
    if (id.z < 0.35) {
        vec2 f = fract(g);
        vec2 c = 0.25 + 0.5 * id.xy;
        vec2 half_ = vec2(0.12 + 0.1 * id.y, 0.1 + 0.1 * id.x);
        float pd = rbox(f, c, half_, 0.01);
        float plate = 1.0 - smoothstep(0.0, 0.004, pd);
        h = mix(h, 0.78 + 0.02 * id.x, plate);
        L = mix(L, 0.42 + 0.2 * id.y, plate);
        vec2 rq = fract((f - c) / 0.035) - 0.5;
        float rim = smoothstep(-0.02, -0.012, pd) * (1.0 - smoothstep(-0.008, 0.0, pd));
        float rivet = rim * smoothstep(0.35, 0.2, length(rq));
        h += 0.05 * rivet;
        L += 0.1 * rivet;
    }
}

// Quiet-touched plating: the hull under a pale crystalline film that drinks the light, spreading in fine
// branching veins; seams and rivets drowned where it grows thickest.
void quiet_hull(vec2 uv, int z, out float L, out float h) {
    hull(uv, 12, z, false, L, h);
    vec2 w = vec2(pfbm2(uv, 4, 5, z + 230), pfbm2(uv, 4, 5, z + 231)) - 0.5;
    float grow = pfbm2(uv + w * 0.2, 4, 7, z + 232);
    float cover = smoothstep(0.5, 0.6, grow);
    vec2 nb;
    vec4 fv = voro2(uv + w * 0.02, 90, z + 233, nb);
    vec4 fv2 = voro2(uv + w * 0.02, 360, z + 236, nb);
    // Plates of crystal, each tilted its own way, ridged where they meet; thicker toward the middle.
    float facets = 0.5 * fv.z + 0.25 * fv2.z - 0.5 * smoothstep(0.04, 0.0, fv.y - fv.x) - 0.2 * smoothstep(0.04, 0.0, fv2.y - fv2.x);
    float film = 0.64 + 0.1 * facets + 0.12 * smoothstep(0.55, 0.8, grow);
    h = mix(h, max(h, film), cover);
    L = mix(L * 0.82, 0.44 + 0.14 * facets, cover);
    // The growth front: a frosted rim, brighter, just ahead of the film.
    float front = smoothstep(0.44, 0.5, grow) * (1.0 - cover);
    L += 0.12 * front * step(0.5, fv2.z);
    h += 0.02 * front;
    // The veins run ahead of the film, branching finer as they go.
    float vein = 0.0;
    for (int k = 0; k < 3; k++) {
        float n = abs(pfbm2(uv + w * (0.25 + 0.1 * float(k)), 6 << k, 5, z + 234 + k * 7) * 2.0 - 1.0);
        vein = max(vein, smoothstep(0.02 / float(k + 1), 0.0, n) * (1.0 - 0.25 * float(k)));
    }
    vein *= smoothstep(0.0, 0.4, 1.0 - cover);
    h += 0.04 * vein;
    L += 0.2 * vein;
}

void main() {
    vec2 uv = gl_FragCoord.xy / u_size;
    int z = u_seed * 1009 + u_layer * 7919;
    vec2 nb;
    float L = 0.5, h = 0.5;
    float grain = pfbm2(uv, 1024, 2, z + 90);
    if (u_layer == 0) {
        hull(uv, 16, z, false, L, h);
    } else if (u_layer == 1) {
        hull(uv, 8, z, true, L, h);
    } else if (u_layer == 2) {   // stone: fractured, layered, chipped (warped, so cracks wander)
        float base = pfbm2(uv, 4, 8, z + 10);
        vec2 w = vec2(pfbm2(uv, 4, 5, z + 14), pfbm2(uv, 4, 5, z + 15)) - 0.5;
        vec2 w2 = vec2(pfbm2(uv, 16, 4, z + 16), pfbm2(uv, 16, 4, z + 17)) - 0.5;
        vec4 big = voro2(uv + w * 0.12 + w2 * 0.02, 6, z + 11, nb);
        vec4 mid = voro2(uv + w * 0.05 + w2 * 0.015, 24, z + 12, nb);
        vec4 pits = voro2(uv + w2 * 0.004, 160, z + 13, nb);
        float crack = crack_line(big, 0.03 + 0.04 * pfbm2(uv, 32, 3, z + 18)) + 0.35 * crack_line(mid, 0.03);
        float pit = smoothstep(0.3, 0.1, pits.x) * step(pits.z, 0.35 * smoothstep(0.3, 0.7, pfbm2(uv, 8, 4, z + 19)));
        h = 0.5 + 0.35 * (base - 0.5) + 0.15 * big.z + 0.08 * mid.z - 0.35 * min(crack, 1.0) - 0.15 * pit + 0.06 * (grain - 0.5);
        L = 0.5 + 0.25 * (base - 0.5) + 0.12 * (big.z - 0.5) - 0.2 * min(crack, 1.0) - 0.1 * pit + 0.1 * (grain - 0.5);
    } else if (u_layer == 3) {   // pitted: impact craters at every scale, porous
        float base = pfbm2(uv, 4, 8, z + 20);
        float cr = 0.55 * crater(voro2(uv, 5, z + 21, nb), 0.35, 0.6) + 0.35 * crater(voro2(uv, 16, z + 22, nb), 0.33, 0.5)
                 + 0.2 * crater(voro2(uv, 48, z + 23, nb), 0.3, 0.45) + 0.1 * crater(voro2(uv, 160, z + 24, nb), 0.3, 0.4);
        vec4 pores = voro2(uv, 320, z + 25, nb);
        float pore = smoothstep(0.3, 0.12, pores.x) * step(pores.z, 0.5);
        h = 0.55 + 0.3 * (base - 0.5) + 0.3 * cr - 0.12 * pore + 0.05 * (grain - 0.5);
        L = 0.5 + 0.2 * (base - 0.5) + 0.12 * cr - 0.12 * pore + 0.08 * (grain - 0.5);
    } else if (u_layer == 4) {   // rocky world: craters over ridged highlands
        float warp = pfbm2(uv, 4, 4, z + 30);
        float ridge = 1.0 - abs(pfbm2(uv + (warp - 0.5) * 0.08, 8, 7, z + 31) * 2.0 - 1.0);
        float cr = 0.5 * crater(voro2(uv, 6, z + 32, nb), 0.32, 0.5) + 0.3 * crater(voro2(uv, 18, z + 33, nb), 0.3, 0.45)
                 + 0.15 * crater(voro2(uv, 56, z + 34, nb), 0.28, 0.4) + 0.08 * crater(voro2(uv, 180, z + 35, nb), 0.28, 0.35);
        h = 0.35 + 0.35 * ridge * ridge + 0.3 * cr + 0.04 * (grain - 0.5);
        L = 0.5 + 0.18 * (ridge - 0.5) + 0.1 * cr + 0.06 * (grain - 0.5);
    } else if (u_layer == 5) {   // desert world: dune seas around terraced mesas
        float warp = pfbm2(uv, 4, 5, z + 40);
        float warp2 = pfbm2(uv, 8, 4, z + 43);
        float phase = uv.x * 6.28318 * 40.0 + uv.y * 6.28318 * 8.0 + (warp - 0.5) * 30.0 + (warp2 - 0.5) * 8.0;
        float phase2 = uv.x * 6.28318 * 28.0 - uv.y * 6.28318 * 16.0 + (warp - 0.5) * 26.0 + (warp2 - 0.5) * 20.0;
        float d1 = pow(0.5 + 0.5 * sin(phase + 0.7 * sin(phase)), 1.6);
        float d2 = pow(0.5 + 0.5 * sin(phase2 + 0.7 * sin(phase2)), 1.8);
        float cross_ = smoothstep(0.45, 0.55, pfbm2(uv, 3, 4, z + 44));  // where the wind turns, the dunes do
        float dune = mix(d1, d2, cross_) * (0.6 + 0.4 * pfbm2(uv, 8, 4, z + 41));
        float m = pfbm2(uv, 4, 7, z + 42);
        float mesa = smoothstep(0.56, 0.6, m);
        float terraces = floor(m * 14.0) / 14.0;
        h = mix(0.25 + 0.3 * dune, 0.6 + 0.4 * terraces, mesa) + 0.03 * (grain - 0.5);
        L = mix(0.55 + 0.08 * (dune - 0.5), 0.45 + 0.15 * fract(m * 14.0), mesa) + 0.05 * (grain - 0.5);
    } else if (u_layer == 6) {   // living world: eroded ranges, valleys, patches of growth
        vec2 w = vec2(pfbm2(uv, 4, 5, z + 50), pfbm2(uv, 4, 5, z + 51)) - 0.5;
        float ridge = 1.0 - abs(pfbm2(uv + w * 0.1, 6, 8, z + 52) * 2.0 - 1.0);
        ridge = pow(ridge, 2.2);
        float valley = smoothstep(0.25, 0.05, ridge);
        float growth = smoothstep(0.45, 0.6, pfbm2(uv, 16, 5, z + 53)) * (1.0 - smoothstep(0.4, 0.7, ridge));
        h = 0.2 + 0.75 * ridge + 0.05 * (grain - 0.5);
        L = 0.55 + 0.15 * (ridge - 0.4) - 0.25 * growth - 0.1 * valley + 0.05 * (grain - 0.5);
    } else if (u_layer == 7) {   // volcanic world: lobed flows, cones with craters, ash
        vec2 w = vec2(pfbm2(uv, 4, 5, z + 60), pfbm2(uv, 4, 5, z + 61)) - 0.5;
        float flow = pfbm2(uv + w * 0.2, 6, 7, z + 62);
        float lobes = smoothstep(0.48, 0.52, fract(flow * 6.0));
        vec4 cv = voro2(uv, 10, z + 63, nb);
        float cone = step(cv.z, 0.25) * pow(max(0.0, 1.0 - cv.x / 0.45), 2.0);
        float vent = step(cv.z, 0.25) * smoothstep(0.08, 0.05, cv.x);           // a shallow crater, not a hole
        float rim = step(cv.z, 0.25) * smoothstep(0.03, 0.0, abs(cv.x - 0.085));
        float ash = pfbm2(uv, 32, 5, z + 64);
        h = 0.35 + 0.2 * flow + 0.06 * lobes + 0.5 * cone - 0.12 * vent + 0.05 * rim + 0.04 * (grain - 0.5);
        L = 0.35 + 0.12 * (flow - 0.5) - 0.08 * lobes + 0.15 * smoothstep(0.55, 0.75, ash) - 0.07 * vent + 0.06 * rim
          + 0.05 * (grain - 0.5);
    } else if (u_layer == 8) {   // frozen world: ice plates, pressure ridges, crevasses, drifts
        vec2 w = vec2(pfbm2(uv, 4, 5, z + 73), pfbm2(uv, 4, 5, z + 74)) - 0.5;
        vec2 w2 = vec2(pfbm2(uv, 24, 3, z + 75), pfbm2(uv, 24, 3, z + 76)) - 0.5;
        vec4 pv = voro2(uv + w * 0.1 + w2 * 0.012, 12, z + 70, nb);
        float edge = pv.y - pv.x;
        float ridge = smoothstep(0.12, 0.0, edge) * (0.6 + 0.4 * pv.z) * (0.5 + 0.5 * pfbm2(uv, 16, 3, z + 77));
        vec4 cv = voro2(uv + w * 0.06 + w2 * 0.01, 48, z + 71, nb);
        float crevasse = crack_line(cv, 0.03) * step(0.4, pv.z);
        float drift = pfbm2(uv, 8, 6, z + 72);
        h = 0.5 + 0.06 * (pv.z - 0.5) + 0.3 * ridge - 0.3 * crevasse + 0.12 * (drift - 0.5) + 0.03 * (grain - 0.5);
        L = 0.62 + 0.08 * (pv.z - 0.5) + 0.12 * ridge - 0.35 * crevasse + 0.06 * (drift - 0.5) + 0.04 * (grain - 0.5);
    } else if (u_layer == 9) {   // airless world from orbit: impact basins, saturated crater fields, rays, maria
        float mare = smoothstep(0.5, 0.6, pfbm2(uv, 3, 6, z + 100));
        float cr = 0.6 * crater(voro2(uv, 4, z + 101, nb), 0.3, 0.55) + 0.4 * crater(voro2(uv, 12, z + 102, nb), 0.3, 0.5)
                 + 0.25 * crater(voro2(uv, 36, z + 103, nb), 0.28, 0.5) + 0.12 * crater(voro2(uv, 110, z + 104, nb), 0.28, 0.45)
                 + 0.06 * crater(voro2(uv, 330, z + 105, nb), 0.3, 0.4);
        // Rays: bright streaks from a few young craters, fading before the cell's edge.
        vec4 rv = voro2(uv, 3, z + 106, nb);
        float ang = atan(nb.y, nb.x) / 6.28318 + 0.5;
        float streak = pn2xy(vec2(ang * 160.0, rv.z * 7.0), ivec2(160, 7), z + 107) * pn2xy(vec2(ang * 24.0, rv.z * 5.0), ivec2(24, 5), z + 109);
        float rays = step(rv.z, 0.3) * smoothstep(0.4, 0.75, streak) * smoothstep(0.7, 0.1, rv.x)
                   * smoothstep(0.06, 0.14, rv.x) * smoothstep(0.0, 0.3, rv.y - rv.x)
                   * (0.4 + 0.6 * pfbm2(uv, 24, 4, z + 110 + 9));  // broken up, not drawn with a ruler
        float base = pfbm2(uv, 4, 8, z + 108);
        h = 0.5 + 0.25 * (base - 0.5) + 0.3 * cr * (1.0 - 0.6 * mare) - 0.06 * mare + 0.03 * (grain - 0.5);
        L = 0.56 + 0.15 * (base - 0.5) + 0.1 * cr - 0.24 * mare + 0.14 * rays + 0.05 * (grain - 0.5);
    } else if (u_layer == 10) {  // desert world from orbit: canyon systems, dry river beds, wind streaks, dune seas
        vec2 w = vec2(pfbm2(uv, 4, 5, z + 110), pfbm2(uv, 4, 5, z + 111)) - 0.5;
        float plateau = pfbm2(uv + w * 0.1, 3, 7, z + 112);
        float v = abs(pfbm2(uv + w * 0.15, 6, 7, z + 113) * 2.0 - 1.0);
        float canyon = smoothstep(0.06, 0.0, v) * smoothstep(0.45, 0.6, pfbm2(uv, 3, 4, z + 114));
        float bed = smoothstep(0.025, 0.0, abs(pfbm2(uv + w * 0.2, 12, 6, z + 115) * 2.0 - 1.0)) * (1.0 - canyon);
        float streaks = pfbm2xy(uv + w * 0.1, ivec2(24, 96), 5, z + 116);
        float phase = uv.x * 6.28318 * 12.0 + uv.y * 6.28318 * 180.0 + (w.x + w.y) * 40.0;
        float sea = smoothstep(0.55, 0.65, pfbm2(uv, 4, 5, z + 117)) * smoothstep(0.55, 0.45, plateau);
        float dune = (0.5 + 0.5 * sin(phase)) * sea;
        float mesa = smoothstep(0.58, 0.62, plateau);
        h = 0.45 + 0.25 * mesa + 0.15 * (plateau - 0.5) - 0.4 * canyon - 0.06 * bed + 0.04 * dune + 0.03 * (grain - 0.5);
        L = 0.52 + 0.07 * (streaks - 0.5) * (1.0 - mesa) - 0.1 * mesa + 0.12 * (fract(plateau * 14.0) - 0.5) * mesa - 0.2 * canyon + 0.1 * bed
          + 0.1 * sea + 0.05 * (dune - 0.5) + 0.05 * (grain - 0.5);
    } else if (u_layer == 11) {  // living world from orbit: mountain chains, drainage, forests and plains
        vec2 w = vec2(pfbm2(uv, 3, 5, z + 120), pfbm2(uv, 3, 5, z + 121)) - 0.5;
        float ridge = pow(1.0 - abs(pfbm2(uv + w * 0.12, 5, 8, z + 122) * 2.0 - 1.0), 2.5);
        float spurs = pow(1.0 - abs(pfbm2(uv + w * 0.2, 20, 6, z + 123) * 2.0 - 1.0), 3.0) * smoothstep(0.1, 0.5, ridge);
        ridge *= smoothstep(0.35, 0.55, pfbm2(uv, 2, 4, z + 126));  // ranges, not a uniform crumple
        float river = smoothstep(0.02, 0.0, abs(pfbm2(uv + w * 0.25, 8, 6, z + 124) * 2.0 - 1.0)) * smoothstep(0.4, 0.1, ridge);
        float forest = smoothstep(0.45, 0.6, pfbm2(uv, 6, 7, z + 125)) * smoothstep(0.6, 0.2, ridge);
        h = 0.25 + 0.6 * ridge + 0.15 * spurs - 0.05 * river + 0.03 * (grain - 0.5);
        L = 0.55 + 0.3 * (ridge - 0.3) + 0.1 * spurs - 0.18 * forest - 0.08 * river + 0.05 * (grain - 0.5);
    } else if (u_layer == 12) {  // volcanic world from orbit: shield volcanoes, lobate flows, fissures, ash fans
        vec2 w = vec2(pfbm2(uv, 4, 5, z + 130), pfbm2(uv, 4, 5, z + 131)) - 0.5;
        vec4 sv = voro2(uv, 4, z + 132, nb);
        float shield = step(sv.z, 0.4) * pow(max(0.0, 1.0 - sv.x / 0.6), 1.5);
        float caldera = step(sv.z, 0.4) * smoothstep(0.09, 0.06, sv.x) * 0.5;  // a shallow pit, not a hole
        float flow = pfbm2(uv + w * 0.25, 5, 8, z + 133);
        float lobes = smoothstep(0.35, 0.6, fract(flow * 5.0 + sv.x * 2.0)) * smoothstep(0.4, 0.7, pfbm2(uv, 8, 5, z + 137));
        float fissure = crack_line(voro2(uv + w * 0.05, 9, z + 134, nb), 0.03) * smoothstep(0.5, 0.65, pfbm2(uv, 3, 4, z + 135));
        float ash = mix(pfbm2(uv + w * 0.3, 8, 5, z + 136), pfbm2xy(uv + w * 0.2, ivec2(8, 24), 4, z + 138), 0.4);
        h = 0.35 + 0.45 * shield - 0.3 * caldera + 0.12 * flow + 0.04 * lobes - 0.15 * fissure + 0.03 * (grain - 0.5);
        L = 0.42 + 0.16 * (flow - 0.5) - 0.08 * lobes + 0.18 * shield - 0.25 * caldera - 0.2 * fissure
          - 0.1 * smoothstep(0.5, 0.75, ash) + 0.05 * (grain - 0.5);
    } else if (u_layer == 13) {  // frozen world from orbit: crossing lineae with double ridges, chaos terrain
        h = 0.5 + 0.1 * (pfbm2(uv, 4, 7, z + 140) - 0.5);
        L = 0.62;
        for (int k = 0; k < 4; k++) {
            float v = abs(pfbm2(uv, 2 + k * 2, 4, z + 141 + k * 17) - 0.5);
            float width = 0.004 + 0.002 * float(k == 0);
            float band = smoothstep(width * 2.5, width * 1.5, v);
            float trough = smoothstep(width * 0.6, 0.0, v);
            float ridges = band * (1.0 - smoothstep(width * 0.6, width * 1.2, abs(v - width)));
            float strength = 1.0 - 0.18 * float(k);
            h += strength * (0.12 * ridges - 0.08 * trough);
            L -= strength * (0.2 * band - 0.06 * ridges);
        }
        vec4 cv = voro2(uv, 40, z + 150, nb);
        float chaos = smoothstep(0.55, 0.65, pfbm2(uv, 3, 5, z + 151));
        float block = smoothstep(0.0, 0.08, cv.y - cv.x);
        h += chaos * (0.15 * (cv.z - 0.5) * block - 0.1 * (1.0 - block));
        L += chaos * (-0.12 + 0.08 * cv.z) * block - chaos * 0.2 * (1.0 - block);
        L += 0.04 * (grain - 0.5);
    } else if (u_layer == 15) {
        derelict_hull(uv, z, L, h);
    } else if (u_layer == 16) {
        alien_hull(uv, z, L, h);
    } else if (u_layer == 17) {
        bastion_hull(uv, z, L, h);
    } else if (u_layer == 18) {
        quiet_hull(uv, z, L, h);
    } else {                     // gas giant: band turbulence, vortices, white ovals (u: longitude, v: latitude)
        vec4 big = voro2(uv, 6, z + 160, nb);
        float r = length(nb);
        float a = (2.5 + 4.0 * fract(big.z * 13.7)) * exp(-r * r / (0.03 + 0.06 * fract(big.z * 7.1))) * (big.z > 0.35 ? 1.0 : -1.0) * step(big.z, 0.7);
        vec2 q = vec2(cos(a) * nb.x - sin(a) * nb.y, sin(a) * nb.x + cos(a) * nb.y);
        vec2 sw = uv + (nb - q) / 6.0;
        vec4 small = voro2(sw, 24, z + 161, nb);
        float r2 = length(nb);
        float a2 = 3.0 * exp(-r2 * r2 / 0.05) * (small.z > 0.5 ? 1.0 : -1.0) * step(small.z, 0.5);
        q = vec2(cos(a2) * nb.x - sin(a2) * nb.y, sin(a2) * nb.x + cos(a2) * nb.y);
        sw += (nb - q) / 24.0;
        float bands = pfbm2xy(sw, ivec2(4, 24), 8, z + 162);
        float fine = pfbm2xy(sw, ivec2(16, 192), 5, z + 163);
        float oval = step(big.z, 0.06) * smoothstep(0.3, 0.12, r) * (0.7 + 0.3 * fine);
        h = 0.5 + 0.2 * (bands - 0.5) + 0.05 * (fine - 0.5);
        L = 0.5 + 0.45 * (bands - 0.5) + 0.14 * (fine - 0.5) + 0.3 * oval;
    }
    bool close = u_layer < 4 || u_layer >= 15;
    if (close && u_size >= 4096.0) {
        // At 8K a texel is a couple of millimetres on a hull: grit, pores and paint texture, at a few texels.
        int P = int(u_size) / 4;
        float m = pfbm2(uv, P, 2, z + 300);
        h += 0.012 * (m - 0.5);
        L += 0.025 * (m - 0.5);
    }
    o_lh = vec2(clamp(L, 0.0, 1.0), clamp(h, 0.0, 1.0));
}
"""

# Offline passes on the baked height and albedo (all wrap: the sets tile).
FINISH_FS = """
#version 330 core
uniform sampler2D u_lh;      // RG32F: albedo, height
uniform float u_size;
uniform float u_relief;      // height in texture widths
uniform float u_ao;          // how much occlusion and wear show
out vec2 o_lh;
float H(ivec2 p) { int n = int(u_size); return texelFetch(u_lh, (p + n * 64) % n, 0).g; }
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    vec2 lh = texelFetch(u_lh, p, 0).rg;
    float h0 = lh.y;
    float k = u_relief * u_size;  // height in texels
    // Horizon-based ambient occlusion.
    float radius = u_size / 32.0;
    float occl = 0.0;
    const int DIRS = 12, STEPS = 10;
    for (int d = 0; d < DIRS; d++) {
        float a = (float(d) + 0.5) * 6.28318 / float(DIRS);
        vec2 dir = vec2(cos(a), sin(a));
        float best = 0.0;
        for (int s = 1; s <= STEPS; s++) {
            float dist = pow(radius, float(s) / float(STEPS));
            float rise = (H(p + ivec2(round(dir * dist))) - h0) * k;
            best = max(best, rise / dist);
        }
        occl += best / sqrt(1.0 + best * best);  // sin of the horizon angle
    }
    float ao = 1.0 - occl / float(DIRS);
    // Curvature at two scales: convex edges catch wear, creases collect dirt.
    float c1 = (H(p + ivec2(2, 0)) + H(p - ivec2(2, 0)) + H(p + ivec2(0, 2)) + H(p - ivec2(0, 2)) - 4.0 * h0) * k / 4.0;
    float c2 = (H(p + ivec2(8, 0)) + H(p - ivec2(8, 0)) + H(p + ivec2(0, 8)) + H(p - ivec2(0, 8)) - 4.0 * h0) * k / 64.0;
    float curv = clamp((c1 + c2) * 0.5, -1.0, 1.0);
    float L = lh.x * mix(1.0, ao, u_ao) * (1.0 + u_ao * 0.25 * clamp(-curv * 3.0, -1.0, 1.0));
    o_lh = vec2(clamp(L, 0.0, 1.0), h0);
}
"""

SOBEL_FS = """
#version 330 core
uniform sampler2D u_lh;
uniform float u_size;
uniform float u_slope;       // relief x size: height steps per texel -> slope
out vec2 o_n;
float H(ivec2 p) { int n = int(u_size); return texelFetch(u_lh, (p + n * 64) % n, 0).g; }
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    float tl = H(p + ivec2(-1, 1)), t = H(p + ivec2(0, 1)), tr = H(p + ivec2(1, 1));
    float l = H(p + ivec2(-1, 0)), r = H(p + ivec2(1, 0));
    float bl = H(p + ivec2(-1, -1)), b = H(p + ivec2(0, -1)), br = H(p + ivec2(1, -1));
    float dx = ((tr + 2.0 * r + br) - (tl + 2.0 * l + bl)) / 8.0 * u_slope;
    float dy = ((tl + 2.0 * t + tr) - (bl + 2.0 * b + br)) / 8.0 * u_slope;
    vec3 n = normalize(vec3(-dx, -dy, 1.0));
    o_n = n.xy * 0.5 + 0.5;
}
"""


class Generator:
    def __init__(self, ctx: moderngl.Context | None = None) -> None:
        self.ctx = ctx or moderngl.create_standalone_context(require=330)
        c = self.ctx
        self.ground = c.program(vertex_shader=bake.BAKE_VS, fragment_shader=materials.MATERIAL_BAKE_FS)
        self.detail = c.program(vertex_shader=bake.BAKE_VS, fragment_shader=DETAIL_BAKE_FS)
        self.finish = c.program(vertex_shader=bake.BAKE_VS, fragment_shader=FINISH_FS)
        self.sobel = c.program(vertex_shader=bake.BAKE_VS, fragment_shader=SOBEL_FS)
        self.vaos = {p: c.vertex_array(p, []) for p in (self.ground, self.detail, self.finish, self.sobel)}

    def _draw(self, prog, fbo, size: int) -> None:  # type: ignore[no-untyped-def]
        fbo.use()
        for vp in bake.tiles(size, TILE):
            self.ctx.viewport = vp
            self.vaos[prog].render(moderngl.TRIANGLES, vertices=3)
            self.ctx.finish()  # one tile at a time: no long-running submissions

    @staticmethod
    def _set(prog, **values) -> None:  # type: ignore[no-untyped-def]
        for name, value in values.items():
            if name in prog:
                prog[name].value = value

    def make(self, prog, size: int, relief: float, ao: float, **uniforms) -> dict:  # type: ignore[no-untyped-def]
        """Bake a set at ``size``: the generator, the finishing pass, normals. Returns float maps."""
        c = self.ctx
        previous = c.fbo  # given back afterwards: these framebuffers are released
        c.disable(moderngl.BLEND | moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        raw = c.texture((size, size), 2, dtype="f4")
        fin = c.texture((size, size), 2, dtype="f4")
        nrm = c.texture((size, size), 2, dtype="f4")
        fbos = [c.framebuffer(color_attachments=[t]) for t in (raw, fin, nrm)]
        try:
            self._set(prog, u_size=float(size), **uniforms)
            self._draw(prog, fbos[0], size)
            raw.use(0)
            self._set(self.finish, u_lh=0, u_size=float(size), u_relief=relief, u_ao=ao)
            self._draw(self.finish, fbos[1], size)
            fin.use(0)
            self._set(self.sobel, u_lh=0, u_size=float(size), u_slope=relief * size)
            self._draw(self.sobel, fbos[2], size)
            lh = np.frombuffer(fin.read(), np.float32).reshape(size, size, 2)
            L, H = lh[..., 0].copy(), lh[..., 1].copy()
            del lh
            n = np.frombuffer(nrm.read(), np.float32).reshape(size, size, 2)
            nx, ny = n[..., 0].copy(), n[..., 1].copy()
            del n
        finally:
            for obj in (*fbos, raw, fin, nrm):
                obj.release()
            if previous is not None:
                previous.use()
            else:
                c.fbo = None
        return {"lh": (L, H), "n": (nx, ny)}

    def ground_set(self, name: str, size: int) -> dict:
        index = materials.INDEX[name]
        m = materials.MATERIALS[index]
        return self.make(self.ground, size, m.depth / materials.SPAN, 0.45, u_mat=index, u_seed=SEED, u_micro=1.0)

    def detail_set(self, name: str, size: int) -> dict:
        return self.make(self.detail, size, DETAIL_RELIEF[name], DETAIL_AO.get(name, 0.4),
                         u_layer=texpack.DETAIL_INDEX[name], u_seed=SEED)


def generate(out: Path, ground_size: int = texpack.GROUND_SIZE, detail_size: int = texpack.DETAIL_SIZE,
             only: list[str] | None = None, force: bool = False, globe_size: int = texpack.GLOBE_SIZE) -> dict:
    """Write the pack into ``out`` (resumable: finished sets are kept). Returns the manifest."""
    out.mkdir(parents=True, exist_ok=True)
    gen = Generator()
    log.info("Generating on %s", gen.ctx.info["GL_RENDERER"])
    manifest = {"version": texpack.PACK_VERSION, "generator": GENERATOR_VERSION,
                "ground_size": ground_size, "detail_size": detail_size, "globe_size": globe_size,
                "ground": {}, "detail": {}}
    jobs = [("ground", m.name, ground_size) for m in materials.MATERIALS] + \
        [("detail", name, detail_size) for name in texpack.CLOSE_LAYERS] + \
        [("detail", name, globe_size) for name in texpack.GLOBE_LAYERS]
    for group, name, size in jobs:
        rel = f"{group}/{name}.sbtx"
        manifest[group][name] = rel
        path = out / rel
        if only and name not in only:
            continue
        if path.exists() and not force:
            try:
                done = texpack.SetFile.open(path)
                if done.size == size and done.meta.get("generator") == GENERATOR_VERSION:
                    continue
            except (OSError, ValueError):
                pass
        t = time.perf_counter()
        maps = gen.ground_set(name, size) if group == "ground" else gen.detail_set(name, size)
        t_bake = time.perf_counter() - t
        written = texpack.write_set(path, maps, {"name": name, "group": group, "generator": GENERATOR_VERSION})
        del maps
        log.info("%-7s %-16s %5d px  baked %.1f s, compressed %.1f s, %.0f MB", group, name, size, t_bake,
                 time.perf_counter() - t - t_bake, written / 1e6)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    (out / "README").write_text(
        "Starbound Horizons Remastered: high-resolution texture pack.\n\n"
        "Generated by the game's own code (starbound_remastered/gfx/packgen.py); no third-party art.\n"
        "Format: see starbound_remastered/gfx/texpack.py. Licence: the same as the game (MIT/Expat).\n")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--ground-size", type=int, default=texpack.GROUND_SIZE)
    parser.add_argument("--detail-size", type=int, default=texpack.DETAIL_SIZE, help="close-up layers")
    parser.add_argument("--globe-size", type=int, default=texpack.GLOBE_SIZE, help="planet layers")
    parser.add_argument("--only", nargs="*", help="set names to (re)make")
    parser.add_argument("--force", action="store_true", help="remake sets that already exist")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    generate(args.out, args.ground_size, args.detail_size, args.only, args.force, args.globe_size)
    return 0


if __name__ == "__main__":
    sys.exit(main())
