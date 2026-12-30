"""The Moon up close: the streamed cube-sphere terrain of ``sim.sol.terrain``, lit and shadowed.

**Level of detail.** Each face of the cube sphere is a quadtree of chunks of 64 × 64 quads
(``terrain.build_chunk``), from 42 km between vertices at the root to 0.65 m at level 16, the collision
model's own resolution (so the ground the ship stands on is the ground drawn under it). Every frame the
tree is walked from the six roots: a node is split while its vertex spacing would cover more than
``SPLIT_PX`` pixels at its nearest point, and skipped when it is below the horizon (the Moon's lowest
radius hides it). Selection ignores the view direction, so turning the camera never makes terrain pop;
chunks outside the view are culled only when drawn. Where the children of a split node are not built yet
the node itself is drawn; neighbouring chunks of different levels are sealed by skirts.

**Streaming.** Chunks are built in worker processes (``concurrent.futures``, spawn), coarse levels and
near chunks first, and uploaded a few per frame, so the main thread never waits: the approach from orbit
to the ground is seamless. Built chunks are kept (least recently used out first) up to ``MAX_CHUNKS``.
Until the six roots are in, the Moon is drawn as before (the impostor disc of ``gfx.solar``).

**Light.** The same law as the disc (a Lommel-Seeliger and Lambert mix, the Moon's flat full disc) with
the opposition surge, earthshine from the Earth's sunlit side, and up to ``MAX_LAMPS`` spotlights (the
ship's landing lights, the helmet lamp) falling off with the square of the distance. Sunlight is shadowed
by ``CASCADES`` cascaded shadow maps fitted around the eye (terrain, the ship and the astronaut cast);
regolith detail (fine bumps and grain, from the tiling noise texture in the body's own frame) is added
near the eye. There is no air: no haze, the sky stays black, and shadows are black but for earthshine and
the lamps.

**Footprints** are multiplicative decals (compacted regolith is darker), drawn over the terrain.
"""

from __future__ import annotations

import logging
import math
import multiprocessing
import os
from collections import OrderedDict
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any

import moderngl
import numpy as np

from starbound_remastered.gfx import depth, mathx
from starbound_remastered.gfx.camera import FrameView
from starbound_remastered.gfx.renderer import NOISE3D_UNIT, Renderer, set_uniform
from starbound_remastered.sim.sol import terrain
from starbound_remastered.sim.sol.terrain_jobs import _init_worker, chunk_indices, pack_chunk, pack_rocks

log = logging.getLogger(__name__)

MAX_LEVEL = 16
N = terrain.CHUNK_QUADS
#: Split while a node's vertex spacing would cover more than this many pixels (at 1080 lines; scaled with the
#: viewport's height, so the triangle count doesn't grow with the resolution).
SPLIT_PX = {"low": 18.0, "medium": 13.0, "high": 10.0, "ultra": 7.0}
MAX_CHUNKS = 1200
#: Chunks kept built, by the view-distance setting (``DisplayConfig.view_distance``): more keeps the far
#: ground of a long flight over the surface instead of rebuilding it on the way back.
MAX_CHUNKS_BY_DISTANCE = {"low": 600, "medium": 900, "high": MAX_CHUNKS, "ultra": 2000}
#: Footprints drawn up to this far, by the view-distance setting.
FOOTPRINT_RANGES = {"low": 120.0, "medium": 170.0, "high": 220.0, "ultra": 400.0}
UPLOADS_PER_FRAME = 6
IN_FLIGHT = 10
LOWEST = terrain.MOON_RADIUS - 9500.0  # m: below the deepest basin floor
HIGHEST = terrain.MOON_RADIUS + 11000.0
#: Switch from the disc to the terrain above this radius on screen (pixels).
TERRAIN_PX = 80.0
MAX_LAMPS = 4
CASCADES = {"low": (1, 1024), "medium": (2, 1536), "high": (3, 2048), "ultra": (3, 4096)}
CASCADE_RATIO = 9.0
SHADOW_REACH = 6.0e4  # m towards the Sun that casters are looked for (long shadows at a low Sun)
SHADOW_UNIT = 13  # texture units 13-15 (clear of the renderer's and gfx.solar's)
FOOTPRINT_RANGE = 220.0  # m
#: The impostor's surface is lowered by this much while it stands in for missing terrain, so any terrain
#: drawn hides it.
IMPOSTOR_DROP = 9500.0


TERRAIN_VS = """
#version 330 core
uniform mat4 u_vp;
uniform mat3 u_rot;
uniform vec3 u_origin;
uniform vec3 u_detail_origin;
in vec3 in_pos;
in vec3 in_normal;
in vec3 in_tone;
out vec3 v_pos;
out vec3 v_normal;
out vec3 v_tone;
out vec3 v_detail;
void main() {
    vec3 w = u_rot * in_pos + u_origin;
    v_pos = w;
    v_normal = u_rot * in_normal;
    v_tone = in_tone;
    v_detail = in_pos + u_detail_origin;
    gl_Position = u_vp * vec4(w, 1.0);
}
"""

TERRAIN_FS = """
#version 330 core
const float PI = 3.14159265;
uniform vec3 u_eye;
uniform vec3 u_sun_dir;
uniform vec3 u_sun;
uniform vec3 u_earth_dir;
uniform vec3 u_earth;
uniform float u_albedo;
uniform vec3 u_tint;
uniform float u_px;
uniform mat3 u_rot;
uniform sampler3D u_noise3d;
uniform int u_lamps;
uniform vec4 u_lamp_pos[__LAMPS__];
uniform vec4 u_lamp_dir[__LAMPS__];
uniform vec3 u_lamp_col[__LAMPS__];
uniform int u_cascades;
uniform mat4 u_shadow_vp[3];
uniform vec4 u_cascade[3];  // radius, texel size (m), -, -
uniform sampler2DShadow u_shadow0;
uniform sampler2DShadow u_shadow1;
uniform sampler2DShadow u_shadow2;
uniform int u_clip01;
in vec3 v_pos;
in vec3 v_normal;
in vec3 v_tone;
in vec3 v_detail;
out vec4 f_color;

float brdf(float ci, float ce) {
    ci = max(ci, 0.0);
    float ls = ci / (ci + ce + 1e-4);
    return mix(ls * 0.5, ci / PI, 0.25) * 1.15;
}

float noise(vec3 p) { return texture(u_noise3d, p).r; }

// One octave of the tiling noise with features 1/f metres across (period 64/f, which divides 1024): its
// value and the gradient of a height field noise / f (bumps as tall as they are wide, before weighting).
vec4 octave(vec3 p, float f) {
    float e = 0.35 / 64.0;
    vec3 q = p * f / 64.0;
    float c = noise(q);
    vec3 g = vec3(noise(q + vec3(e, 0, 0)), noise(q + vec3(0, e, 0)), noise(q + vec3(0, 0, e))) - c;
    return vec4(c, g / e / 64.0);
}

float shadow_at(int k, vec3 p) {
    vec4 c = u_shadow_vp[k] * vec4(p, 1.0);
    vec3 s = c.xyz / c.w;
    vec2 uv = s.xy * 0.5 + 0.5;
    float z = u_clip01 == 1 ? s.z : s.z * 0.5 + 0.5;
    if (uv.x < 0.01 || uv.y < 0.01 || uv.x > 0.99 || uv.y > 0.99 || z > 1.0 || z < 0.0) return -1.0;
    // Four filtered taps on a rotated grid, 1.2 texels apart (each tap is itself a 2 x 2 comparison):
    // soft edges instead of the texel staircase.
    float t = 0.6 * u_cascade[k].y / u_cascade[k].x;  // 1.2 texels in uv (the map spans 2 radii)
    vec2 o1 = vec2(0.38, 0.92) * t, o2 = vec2(0.92, -0.38) * t;
    float sum = 0.0;
    if (k == 0) {
        sum = texture(u_shadow0, vec3(uv + o1, z)) + texture(u_shadow0, vec3(uv - o1, z))
            + texture(u_shadow0, vec3(uv + o2, z)) + texture(u_shadow0, vec3(uv - o2, z));
    } else if (k == 1) {
        sum = texture(u_shadow1, vec3(uv + o1, z)) + texture(u_shadow1, vec3(uv - o1, z))
            + texture(u_shadow1, vec3(uv + o2, z)) + texture(u_shadow1, vec3(uv - o2, z));
    } else {
        sum = texture(u_shadow2, vec3(uv + o1, z)) + texture(u_shadow2, vec3(uv - o1, z))
            + texture(u_shadow2, vec3(uv + o2, z)) + texture(u_shadow2, vec3(uv - o2, z));
    }
    return sum * 0.25;
}

float sun_shadow(vec3 n) {
    for (int k = 0; k < 3; k++) {
        if (k >= u_cascades) break;
        vec3 p = v_pos + n * u_cascade[k].y * 1.5 + u_sun_dir * u_cascade[k].y;
        float s = shadow_at(k, p);
        if (s >= 0.0) return s;
    }
    return 1.0;
}

void main() {
    vec3 n = normalize(v_normal);
    vec3 to_eye = u_eye - v_pos;
    float dist = length(to_eye);
    vec3 V = to_eye / max(dist, 1e-6);
    float footprint = dist / u_px;  // metres per pixel
    // Regolith: bumps and grain at metre and decimetre scales, fading out as they shrink below a pixel.
    float a_detail = 1.0;
    vec3 grad = vec3(0.0);
    float k1 = 1.0 - smoothstep(0.08, 0.5, footprint);
    if (k1 > 0.0) {
        vec4 o1 = octave(v_detail, 0.5);
        vec4 o2 = octave(v_detail, 2.0);
        vec4 o3 = octave(v_detail, 8.0);
        float k2 = 1.0 - smoothstep(0.02, 0.12, footprint);
        float k3 = 1.0 - smoothstep(0.006, 0.03, footprint);
        grad = (o1.yzw * 0.35 + o2.yzw * 0.25 * k2 + o3.yzw * 0.12 * k3) * k1;
        a_detail = 1.0 + ((o1.x - 0.5) * 0.12 + (o2.x - 0.5) * 0.16 * k2 + (o3.x - 0.5) * 0.2 * k3) * k1;
        grad = u_rot * grad;
        n = normalize(n - (grad - n * dot(grad, n)));
    }
    vec3 albedo = u_tint * u_albedo * v_tone.x * a_detail;
    // Fresh ejecta is bluer-white, mare basalt a little blue, highlands warm.
    albedo *= mix(vec3(1.03, 1.0, 0.95), vec3(0.96, 0.99, 1.06), clamp(v_tone.z, 0.0, 1.0));
    albedo *= mix(vec3(1.0), vec3(0.98, 1.0, 1.05), clamp(v_tone.y, 0.0, 1.0));
    float ce = max(dot(n, V), 1e-3);
    float ci = dot(n, u_sun_dir);
    float g = acos(clamp(dot(u_sun_dir, V), -1.0, 1.0));
    float surge = 1.0 + 0.4 * exp(-g / 0.07);
    float lit = ci > 0.0 && dot(normalize(v_normal), u_sun_dir) > -0.05 ? sun_shadow(normalize(v_normal)) : 0.0;
    vec3 c = albedo * u_sun * lit * brdf(ci, ce) * surge;
    c += albedo * u_earth * brdf(dot(n, u_earth_dir), ce);
    for (int i = 0; i < __LAMPS__; i++) {
        if (i >= u_lamps) break;
        vec3 d = v_pos - u_lamp_pos[i].xyz;
        float r2 = max(dot(d, d), 0.04);
        vec3 l = -d * inversesqrt(r2);
        float cone = smoothstep(u_lamp_pos[i].w, u_lamp_dir[i].w, dot(-l, u_lamp_dir[i].xyz));
        c += albedo * u_lamp_col[i] * cone / r2 * brdf(dot(n, l), ce) * PI;
    }
    f_color = vec4(c, 1.0);
}
"""

# A galaxy world's ground (``sim.planet.surface``): the colours and materials of its maps, lit by its star
# through its air. Single scattering for the haze along the view (exponential Rayleigh and Mie layers, their
# mean density between the eye's height and the ground's, analytic), the light reaching the ground reddened
# by the air towards the star (plane-parallel), the sky's fill light from above, a GGX glint on water and ice
# (Schlick Fresnel), wind ripples on the sea, lava glowing by itself. Shadows and lamps as on the Moon.
PLANET_TERRAIN_VS = """
#version 330 core
uniform mat4 u_vp;
uniform mat3 u_rot;
uniform vec3 u_origin;
uniform vec3 u_detail_origin;
in vec3 in_pos;
in vec3 in_normal;
in vec3 in_color;
in vec4 in_mat;
out vec3 v_pos;
out vec3 v_normal;
out vec3 v_color;
out vec4 v_mat;
out vec3 v_detail;
void main() {
    vec3 w = u_rot * in_pos + u_origin;
    v_pos = w;
    v_normal = u_rot * in_normal;
    v_color = in_color;
    v_mat = in_mat;
    v_detail = in_pos + u_detail_origin;
    gl_Position = u_vp * vec4(w, 1.0);
}
"""

PLANET_TERRAIN_FS = """
#version 330 core
const float PI = 3.14159265;
uniform vec3 u_eye;
uniform vec3 u_sun_dir;
uniform vec3 u_sun;            // the star's irradiance at the top of the air (after exposure)
uniform vec3 u_sky;            // the sky's irradiance on level ground (after exposure)
uniform float u_px;
uniform mat3 u_rot;
uniform sampler3D u_noise3d;
uniform vec3 u_centre;         // the body's centre, render, from the frame origin
uniform float u_radius;        // its datum radius (sea level)
uniform float u_time;
uniform float u_glow;          // lava's radiance (after exposure)
uniform int u_air;
uniform vec3 u_beta_r;         // 1/m at the datum
uniform float u_beta_m;
uniform vec3 u_mie_col;
uniform float u_h_r, u_h_m, u_mie_g;
uniform int u_lamps;
uniform vec4 u_lamp_pos[__LAMPS__];
uniform vec4 u_lamp_dir[__LAMPS__];
uniform vec3 u_lamp_col[__LAMPS__];
uniform int u_cascades;
uniform mat4 u_shadow_vp[3];
uniform vec4 u_cascade[3];
uniform sampler2DShadow u_shadow0;
uniform sampler2DShadow u_shadow1;
uniform sampler2DShadow u_shadow2;
uniform int u_clip01;
in vec3 v_pos;
in vec3 v_normal;
in vec3 v_color;
in vec4 v_mat;   // roughness, glow, ice, water depth (m)
in vec3 v_detail;
out vec4 f_color;

float noise(vec3 p) { return texture(u_noise3d, p).r; }

vec4 octave(vec3 p, float f) {
    float e = 0.35 / 64.0;
    vec3 q = p * f / 64.0;
    float c = noise(q);
    vec3 g = vec3(noise(q + vec3(e, 0, 0)), noise(q + vec3(0, e, 0)), noise(q + vec3(0, 0, e))) - c;
    return vec4(c, g / e / 64.0);
}

float shadow_at(int k, vec3 p) {
    vec4 c = u_shadow_vp[k] * vec4(p, 1.0);
    vec3 s = c.xyz / c.w;
    vec2 uv = s.xy * 0.5 + 0.5;
    float z = u_clip01 == 1 ? s.z : s.z * 0.5 + 0.5;
    if (uv.x < 0.01 || uv.y < 0.01 || uv.x > 0.99 || uv.y > 0.99 || z > 1.0 || z < 0.0) return -1.0;
    float t = 0.6 * u_cascade[k].y / u_cascade[k].x;
    vec2 o1 = vec2(0.38, 0.92) * t, o2 = vec2(0.92, -0.38) * t;
    float sum = 0.0;
    if (k == 0) {
        sum = texture(u_shadow0, vec3(uv + o1, z)) + texture(u_shadow0, vec3(uv - o1, z))
            + texture(u_shadow0, vec3(uv + o2, z)) + texture(u_shadow0, vec3(uv - o2, z));
    } else if (k == 1) {
        sum = texture(u_shadow1, vec3(uv + o1, z)) + texture(u_shadow1, vec3(uv - o1, z))
            + texture(u_shadow1, vec3(uv + o2, z)) + texture(u_shadow1, vec3(uv - o2, z));
    } else {
        sum = texture(u_shadow2, vec3(uv + o1, z)) + texture(u_shadow2, vec3(uv - o1, z))
            + texture(u_shadow2, vec3(uv + o2, z)) + texture(u_shadow2, vec3(uv - o2, z));
    }
    return sum * 0.25;
}

float sun_shadow(vec3 n) {
    for (int k = 0; k < 3; k++) {
        if (k >= u_cascades) break;
        vec3 p = v_pos + n * u_cascade[k].y * 1.5 + u_sun_dir * u_cascade[k].y;
        float s = shadow_at(k, p);
        if (s >= 0.0) return s;
    }
    return 1.0;
}

// Mean of exp(-h / H) along a straight path from height h0 to h1.
float mean_density(float h0, float h1, float H) {
    float d = h1 - h0;
    float a = exp(-max(h0, 0.0) / H);
    if (abs(d) < 1.0) return a;
    return clamp(H * (a - exp(-max(h1, 0.0) / H)) / d, 0.0, 1.0);
}

// The star's light after the air above height h towards it (plane-parallel, grazing clamped).
vec3 sun_through(float h, float mu) {
    if (u_air == 0) return vec3(1.0);
    float m = 1.0 / max(mu + 0.15 * pow(max(0.0, 1.0 - mu), 6.0), 0.035);
    vec3 tau = u_beta_r * u_h_r * exp(-max(h, 0.0) / u_h_r) + vec3(1.1 * u_beta_m * u_h_m * exp(-max(h, 0.0) / u_h_m));
    return exp(-tau * min(m, 40.0));
}

float ggx(float nh, float a) {
    float a2 = a * a;
    float d = nh * nh * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d);
}

void main() {
    vec3 n0 = normalize(v_normal);
    vec3 to_eye = u_eye - v_pos;
    float dist = length(to_eye);
    vec3 V = to_eye / max(dist, 1e-6);
    float footprint = dist / u_px;
    vec3 rel = v_pos - u_centre;
    float rr = length(rel);
    vec3 up = rel / rr;
    float h = rr - u_radius;
    float rough = clamp(v_mat.x, 0.02, 1.0);
    float glow = v_mat.y;
    float ice = clamp(v_mat.z, 0.0, 1.0);
    float water = clamp(v_mat.w / 2.0, 0.0, 1.0);   // a couple of metres: open water
    vec3 albedo = v_color;
    vec3 n = n0;
    // Close up: grain and bumps on land (none on open water), ripples on the sea.
    float k1 = 1.0 - smoothstep(0.08, 0.6, footprint);
    if (k1 > 0.0) {
        vec4 o1 = octave(v_detail, 0.5);
        vec4 o2 = octave(v_detail, 2.0);
        vec4 o3 = octave(v_detail, 8.0);
        float k2 = 1.0 - smoothstep(0.02, 0.14, footprint);
        float k3 = 1.0 - smoothstep(0.006, 0.035, footprint);
        float land = 1.0 - water;
        vec3 grad = (o1.yzw * 0.35 + o2.yzw * 0.25 * k2 + o3.yzw * 0.12 * k3) * k1 * land * (0.4 + 0.6 * rough);
        albedo *= 1.0 + ((o1.x - 0.5) * 0.14 + (o2.x - 0.5) * 0.16 * k2 + (o3.x - 0.5) * 0.18 * k3) * k1 * land;
        grad = u_rot * grad;
        n = normalize(n - (grad - n * dot(grad, n)));
    }
    if (water > 0.0) {
        vec3 wp = v_detail * 0.25 + vec3(u_time * 0.08, 0.0, u_time * 0.05);
        vec4 w1 = octave(wp, 1.0);
        vec4 w2 = octave(wp * 3.1 + 7.0, 1.0);
        vec3 g = u_rot * (w1.yzw * 0.05 + w2.yzw * 0.02) * (1.0 - smoothstep(0.3, 4.0, footprint));
        n = normalize(mix(n, normalize(up - (g - up * dot(g, up))), water));
        rough = mix(rough, 0.06, water);
    }
    rough = mix(rough, 0.22, ice * (1.0 - water));
    float ci = dot(n, u_sun_dir);
    float ce = max(dot(n, V), 1e-3);
    vec3 sun = u_sun * sun_through(h, dot(up, u_sun_dir));
    float lit = ci > 0.0 && dot(n0, u_sun_dir) > -0.05 ? sun_shadow(n0) : 0.0;
    vec3 H = normalize(u_sun_dir + V);
    float F0 = mix(0.04, 0.02, water);
    float F = F0 + (1.0 - F0) * pow(1.0 - max(dot(H, V), 0.0), 5.0);
    float a = rough * rough;
    float G = 1.0 / (mix(max(ci, 0.0), 1.0, a * 0.5) * mix(ce, 1.0, a * 0.5));
    float spec = ggx(max(dot(n, H), 0.0), a) * F * G * 0.25;
    vec3 c = sun * lit * max(ci, 0.0) * (albedo / PI * (1.0 - F) + spec);
    // The sky above: its fill, more on what faces up; the sea and ice reflect it.
    float sky_k = 0.55 + 0.45 * dot(n, up);
    vec3 sky_ref = u_sky * (0.04 + 0.96 * pow(1.0 - ce, 5.0)) * (water + ice * 0.3);
    c += albedo * u_sky * sky_k / PI + sky_ref / PI;
    for (int i = 0; i < __LAMPS__; i++) {
        if (i >= u_lamps) break;
        vec3 d = v_pos - u_lamp_pos[i].xyz;
        float r2 = max(dot(d, d), 0.04);
        vec3 l = -d * inversesqrt(r2);
        float cone = smoothstep(u_lamp_pos[i].w, u_lamp_dir[i].w, dot(-l, u_lamp_dir[i].xyz));
        c += albedo * u_lamp_col[i] * cone / r2 * max(dot(n, l), 0.0);
    }
    if (glow > 0.0) {
        float pulse = 0.75 + 0.25 * sin(u_time * 0.9 + noise(v_detail / 64.0) * 30.0);
        c += vec3(4.0, 1.1, 0.25) * glow * pulse * u_glow;
    }
    // The air between the ground and the eye.
    if (u_air == 1) {
        float he = length(u_eye - u_centre) - u_radius;
        float dr = mean_density(h, he, u_h_r);
        float dm = mean_density(h, he, u_h_m);
        vec3 tau = (u_beta_r * dr + vec3(1.1 * u_beta_m * dm)) * dist;
        vec3 T = exp(-tau);
        float mu = dot(-V, u_sun_dir);
        float pr = 3.0 / (16.0 * PI) * (1.0 + mu * mu);
        float g = u_mie_g;
        float pm = 3.0 / (8.0 * PI) * (1.0 - g * g) * (1.0 + mu * mu) / ((2.0 + g * g) * pow(1.0 + g * g - 2.0 * g * mu, 1.5));
        vec3 sr = u_beta_r * dr, sm = u_beta_m * dm * u_mie_col;
        vec3 st = max(sr + vec3(1.1 * u_beta_m * dm), vec3(1e-12));
        vec3 mid_up = normalize(rel + to_eye * 0.5);
        float day = smoothstep(-0.12, 0.08, dot(mid_up, u_sun_dir));
        vec3 sun_mid = u_sun * sun_through(0.5 * (h + he), dot(mid_up, u_sun_dir)) * day;
        vec3 inscatter = (sun_mid * (sr * pr + sm * pm) + u_sky * (sr + sm) * 0.08) / st * (1.0 - T);
        c = c * T + inscatter;
    }
    f_color = vec4(c, 1.0);
}
"""

SHADOW_VS = """
#version 330 core
uniform mat4 u_light_vp;
uniform mat3 u_rot;
uniform vec3 u_origin;
in vec3 in_pos;
void main() { gl_Position = u_light_vp * vec4(u_rot * in_pos + u_origin, 1.0); }
"""

SHADOW_MESH_VS = """
#version 330 core
uniform mat4 u_light_vp;
uniform mat4 u_model;
in vec3 in_pos;
void main() { gl_Position = u_light_vp * (u_model * vec4(in_pos, 1.0)); }
"""

SHADOW_FS = """
#version 330 core
void main() {}
"""

DECAL_VS = """
#version 330 core
uniform mat4 u_vp;
in vec2 in_corner;
in vec3 in_centre;
in vec3 in_along;
in vec3 in_across;
in float in_side;
out vec2 v_uv;
void main() {
    v_uv = in_corner;
    vec3 p = in_centre + in_along * in_corner.y * 0.17 + in_across * in_corner.x * 0.07 * in_side;
    gl_Position = u_vp * vec4(p, 1.0);
}
"""

DECAL_FS = """
#version 330 core
in vec2 v_uv;
out vec4 f_color;
void main() {
    // A boot print: sole and heel, cleats across it; compacted regolith reflects less.
    vec2 q = v_uv;
    float sole = 1.0 - smoothstep(0.82, 1.0, length(vec2(q.x * 1.05, (q.y - 0.15) * 0.95)));
    float heel = 1.0 - smoothstep(0.8, 1.0, length(vec2(q.x * 1.15, (q.y + 0.62) * 2.6)));
    float mask = max(sole * step(-0.35, q.y), heel);
    float cleat = 0.5 + 0.5 * cos(q.y * 30.0);
    float dark = mask * (0.2 + 0.1 * cleat);
    if (dark <= 0.002) discard;
    f_color = vec4(vec3(1.0 - dark), 1.0);
}
"""


@dataclass
class GpuChunk:
    key: tuple[int, int, int, int]
    centre: np.ndarray  # body-fixed, float64
    radius: float
    min_h: float
    max_h: float
    spacing: float
    vbo: moderngl.Buffer
    vao: moderngl.VertexArray
    shadow_vao: moderngl.VertexArray
    used: int = 0
    b: tuple = ()  # bounding sphere as floats (x, y, z, radius, min_h, max_h), for selection
    detail: bytes = b""  # the centre modulo 1024 m (the regolith detail's origin), as the uniform's bytes

    def __post_init__(self) -> None:
        c = self.centre
        self.b = (float(c[0]), float(c[1]), float(c[2]), self.radius, self.min_h, self.max_h)
        self.detail = np.mod(c, 1024.0).astype("f4").tobytes()

    def release(self) -> None:
        self.vao.release()
        self.shadow_vao.release()
        self.vbo.release()


@dataclass
class Lamp:
    pos: tuple[float, float, float]  # render, from the frame origin
    direction: tuple[float, float, float]
    cos_outer: float
    cos_inner: float
    color: tuple[float, float, float]  # intensity: irradiance at 1 m, in solar constants, coloured


@dataclass
class Caster:
    """A mesh that casts a shadow on the ground (the ship, the astronaut's parts)."""

    mesh: Any  # renderer.GpuMesh
    matrix: mathx.Mat4


def _children(key: tuple[int, int, int, int]) -> list[tuple[int, int, int, int]]:
    f, lv, i, j = key
    return [(f, lv + 1, 2 * i + di, 2 * j + dj) for di in (0, 1) for dj in (0, 1)]


def _parent(key: tuple[int, int, int, int]) -> tuple[int, int, int, int] | None:
    f, lv, i, j = key
    return None if lv == 0 else (f, lv - 1, i // 2, j // 2)


class LunarTerrain:
    """Streams, lights and draws the Moon's terrain (see the module doc)."""

    def __init__(self, renderer: Renderer, synchronous: bool | None = None, workers: int | None = None,
                 surface: Any = None) -> None:
        self.r = renderer
        ctx = renderer.ctx
        self.ctx = ctx
        # The body's terrain (``sim.sol.terrain.Surface``): the Moon's, or a galaxy world's (``sim.planet``).
        self.surface = surface if surface is not None else terrain.MOON
        self.planet = self.surface.key != "moon"
        self._job_surface = self.surface if self.planet else None  # the Moon's jobs need no surface sent
        self.R = float(self.surface.radius)
        self.lowest = self.R + float(self.surface.lowest)
        self.highest = self.R + float(self.surface.highest)
        self.max_level = int(self.surface.max_level)
        self.view_distance = "high"  # DisplayConfig.view_distance, set each frame by gfx.moonview
        if synchronous is None:
            synchronous = os.environ.get("SBH_TERRAIN_SYNC", "") not in ("", "0")
        self.synchronous = synchronous
        self.workers = workers or max(1, min(4, (os.cpu_count() or 2) - 2))
        self._pool: ProcessPoolExecutor | None = None
        if self.planet:
            self.prog = ctx.program(vertex_shader=PLANET_TERRAIN_VS,
                                    fragment_shader=PLANET_TERRAIN_FS.replace("__LAMPS__", str(MAX_LAMPS)))
        else:
            self.prog = ctx.program(vertex_shader=TERRAIN_VS,
                                    fragment_shader=TERRAIN_FS.replace("__LAMPS__", str(MAX_LAMPS)))
        self.shadow_prog = ctx.program(vertex_shader=SHADOW_VS, fragment_shader=SHADOW_FS)
        self.shadow_mesh_prog = ctx.program(vertex_shader=SHADOW_MESH_VS, fragment_shader=SHADOW_FS)
        self.decal_prog = ctx.program(vertex_shader=DECAL_VS, fragment_shader=DECAL_FS)
        self.ibo = ctx.buffer(chunk_indices().tobytes())
        self.index_count = len(chunk_indices())
        corners = np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype="f4")
        self.decal_quad = ctx.buffer(corners.tobytes())
        self.decal_vbo = ctx.buffer(reserve=4 * 10 * 1000, dynamic=True)
        self.decal_vao = ctx.vertex_array(self.decal_prog, [(self.decal_quad, "2f", "in_corner"),
                                                            (self.decal_vbo, "3f 3f 3f 1f/i", "in_centre", "in_along",
                                                             "in_across", "in_side")])
        self.chunks: OrderedDict[tuple, GpuChunk] = OrderedDict()
        self.pending: dict[tuple, Future] = {}
        self._ready: list[tuple] = []  # built synchronously or harvested, waiting for upload
        self._hrange: dict[tuple, tuple[float, float]] = {}
        self._bounds: dict[tuple, tuple[np.ndarray, float]] = {}
        self._shadow_tex: list[moderngl.Texture] = []
        self._shadow_fbo: list[moderngl.Framebuffer] = []
        self._shadow_size = 0
        self._mesh_vaos: dict[int, moderngl.VertexArray] = {}
        self.frame = 0
        self.select_ms = 0.0  # smoothed cost of select() (selection, streaming, uploads)
        self._sel_cache: tuple | None = None
        self._horizon: dict[tuple, tuple] = {}  # per node: (occluder, radius, |centre|, its angular reach)
        self._placed_cache: tuple | None = None
        self.selected: list[tuple] = []
        self.complete = False
        self.drawn = 0
        self.shadow_vps: list[tuple] = []
        self._rocks: list[tuple] = []
        self._rock_key: tuple | None = None
        self._rock_job: Future | None = None

    # Lifetime -----------------------------------------------------------------------------------------------
    def release(self) -> None:
        for c in self.chunks.values():
            c.release()
        self.chunks.clear()
        for obj in (*self._shadow_fbo, *self._shadow_tex, *self._mesh_vaos.values(), self.decal_vao, self.decal_vbo,
                    self.decal_quad, self.ibo, self.prog, self.shadow_prog, self.shadow_mesh_prog, self.decal_prog):
            obj.release()
        self._shadow_fbo, self._shadow_tex, self._mesh_vaos = [], [], {}
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None

    def _executor(self) -> ProcessPoolExecutor:
        if self._pool is None:
            self._pool = ProcessPoolExecutor(max_workers=self.workers, mp_context=multiprocessing.get_context("spawn"),
                                             initializer=_init_worker)
        return self._pool

    # Selection -------------------------------------------------------------------------------------------------
    def _height_range(self, key: tuple) -> tuple[float, float]:
        k: tuple | None = key
        while k is not None:
            c = self.chunks.get(k)
            if c is not None:
                return c.min_h, c.max_h
            hr = self._hrange.get(k)
            if hr is not None:
                return hr
            k = _parent(k)
        return self.lowest - self.R, self.highest - self.R

    def bounds(self, key: tuple) -> tuple[float, float, float, float]:
        """A node's bounding sphere (centre x, y, z, radius; body-fixed): the chunk's own once built, else
        from its face coordinates and the height range of its nearest built ancestor."""
        c = self.chunks.get(key)
        if c is not None:
            return c.b
        hmin, hmax = self._height_range(key)
        hit = self._bounds.get(key)
        if hit is not None and hit[4] == hmin and hit[5] == hmax:
            return hit  # type: ignore[return-value]
        face, level, i, j = key
        size = 2.0 / (2 ** level)
        k = np.array([0.0, 0.5, 1.0])
        u = -1.0 + size * (i + k)
        v = -1.0 + size * (j + k)
        U, V = np.meshgrid(u, v, indexing="ij")
        dirs = terrain.cube_dirs(face, U, V).reshape(-1, 3)
        mid = dirs[4] * (self.R + 0.5 * (hmin + hmax))
        pts = np.concatenate([dirs * (self.R + hmin), dirs * (self.R + hmax)])
        rb = float(np.linalg.norm(pts - mid, axis=-1).max()) * 1.08 + 1.0
        if len(self._bounds) > 40000:
            self._bounds.clear()
        out = (float(mid[0]), float(mid[1]), float(mid[2]), rb, hmin, hmax)
        self._bounds[key] = out  # type: ignore[assignment]
        return out  # type: ignore[return-value]

    def _occluder(self, eye: np.ndarray, eye_r: float) -> float:
        """The radius of a sphere that lies under all the ground between the eye and its horizon: the lowest
        point of the level-3 chunks (340 km across on the Moon) around the point under the eye, or the body's
        lowest anywhere when they aren't all built (or near a face's edge)."""
        if eye_r > self.R + 1.0e5:
            return self.lowest
        face, u, v = terrain.dir_to_face(tuple(eye / eye_r))
        n = 8
        ci, cj = int((u + 1.0) * 0.5 * n), int((v + 1.0) * 0.5 * n)
        low = None
        for i in range(ci - 1, ci + 2):
            for j in range(cj - 1, cj + 2):
                if not (0 <= i < n and 0 <= j < n):
                    return self.lowest
                c = self.chunks.get((face, 3, i, j))
                if c is None:
                    return self.lowest
                low = c.min_h if low is None else min(low, c.min_h)
        return self.R + (low or 0.0) - 50.0

    def _visible(self, key: tuple, eye: tuple[float, float, float], eye_r: float, occluder: float | None = None) -> bool:
        """Above the horizon of a sphere under all the ground near the eye (``occluder``), seen from ``eye``
        (body-fixed): the angle between the eye and the node, less the node's own angular radius, within
        the eye's horizon angle plus the node's."""
        if occluder is None:
            occluder = self.lowest
        if eye_r <= occluder:
            return True
        b = self.bounds(key)
        cx, cy, cz, rb = b[0], b[1], b[2], b[3]
        hit = self._horizon.get(key)
        if hit is None or hit[0] != occluder or hit[1] != rb:
            cr = math.sqrt(cx * cx + cy * cy + cz * cz)
            reach = math.asin(min(1.0, rb / cr)) + math.acos(min(1.0, occluder / (cr + rb)))
            hit = (occluder, rb, cr, reach)
            if len(self._horizon) > 40000:
                self._horizon.clear()
            self._horizon[key] = hit
        limit = hit[3] + math.acos(occluder / eye_r)
        if limit >= math.pi:
            return True
        return (eye[0] * cx + eye[1] * cy + eye[2] * cz) / (eye_r * hit[2]) > math.cos(limit)

    def select(self, eye: np.ndarray, px_per_rad: float, quality: str) -> list[tuple]:
        """The chunks to draw for an eye (body-fixed, m), requesting the ones still missing."""
        import time

        t0 = time.perf_counter()
        self.frame += 1
        ex, ey, ez = (float(x) for x in eye)
        e = (ex, ey, ez)
        eye_r = math.sqrt(ex * ex + ey * ey + ez * ez)
        split_px = SPLIT_PX.get(quality, SPLIT_PX["high"]) * max(0.5, px_per_rad / 771.0)
        occluder = self._occluder(np.asarray(e), eye_r)
        chunks = self.chunks
        out: list[tuple] = []
        wants: list[tuple[int, float, tuple]] = []
        bounds = self.bounds
        spacing0 = self.surface.chunk_spacing(0)
        max_level = self.max_level

        def distance(key: tuple, k: float) -> float:
            b = bounds(key)
            dx, dy, dz = ex - b[0], ey - b[1], ez - b[2]
            return math.sqrt(dx * dx + dy * dy + dz * dz) - k * b[3]

        def want(key: tuple, dist: float) -> None:
            if key not in chunks and key not in self.pending:
                wants.append((key[1], dist, key))

        def visit(key: tuple) -> bool:
            dist = max(distance(key, 0.5), 1e-3)
            level = key[1]
            if level < max_level and spacing0 / (1 << level) * px_per_rad / dist > split_px:
                kids = [k for k in _children(key) if self._visible(k, e, eye_r, occluder)]
                if all(k in chunks for k in kids):
                    for k in kids:
                        visit(k)
                    return True
                for k in kids:
                    want(k, max(distance(k, 1.0), 0.0))
            if key in chunks:
                out.append(key)
                return True
            want(key, dist)
            return False

        complete = True
        for face in range(6):
            if not visit((face, 0, 0, 0)):
                complete = False
        self.complete = complete
        self.selected = out
        frame = self.frame
        for key in out:
            k: tuple | None = key
            while k is not None:
                c = chunks.get(k)
                if c is None or c.used == frame:
                    break
                c.used = frame
                chunks.move_to_end(k)
                k = _parent(k)
        wants.sort()
        self._request([w[2] for w in wants])
        self._harvest()
        self.select_ms = self.select_ms * 0.9 + (time.perf_counter() - t0) * 100.0
        return out

    def _request(self, keys: list[tuple]) -> None:
        if self.synchronous:
            # (Tests and screenshots: every chunk asked for is built now, so each frame refines a whole level.)
            for key in keys[:64]:
                self._ready.append(pack_chunk(key, self._job_surface))
            return
        room = IN_FLIGHT - len(self.pending)
        for key in keys[:max(0, room)]:
            self.pending[key] = self._executor().submit(pack_chunk, key, self._job_surface)

    def _harvest(self) -> None:
        for key, fut in list(self.pending.items()):
            if fut.done():
                del self.pending[key]
                try:
                    self._ready.append(fut.result())
                except Exception:  # noqa: BLE001 - a worker that died: build this one here
                    log.warning("Terrain worker failed on chunk %s; building it on the main thread", key, exc_info=True)
                    self._ready.append(pack_chunk(key, self._job_surface))
        self._ready.sort(key=lambda item: item[0][1])
        budget = len(self._ready) if self.synchronous else UPLOADS_PER_FRAME
        for item in self._ready[:budget]:
            self._upload(item)
        self._ready = self._ready[budget:]
        while len(self.chunks) > MAX_CHUNKS_BY_DISTANCE.get(self.view_distance, MAX_CHUNKS):
            key, c = next(iter(self.chunks.items()))
            if c.used >= self.frame - 1:
                break
            self.chunks.popitem(last=False)
            c.release()

    def _upload(self, item: tuple) -> None:
        key, centre, radius, min_h, max_h, spacing, data = item
        if key in self.chunks:
            return
        ctx = self.ctx
        vbo = ctx.buffer(data)
        if self.planet:
            vao = ctx.vertex_array(self.prog, [(vbo, "3f 3f 3f 4f", "in_pos", "in_normal", "in_color", "in_mat")],
                                   index_buffer=self.ibo, index_element_size=4)
            svao = ctx.vertex_array(self.shadow_prog, [(vbo, "3f 40x", "in_pos")], index_buffer=self.ibo,
                                    index_element_size=4)
        else:
            vao = ctx.vertex_array(self.prog, [(vbo, "3f 3f 3f", "in_pos", "in_normal", "in_tone")],
                                   index_buffer=self.ibo, index_element_size=4)
            svao = ctx.vertex_array(self.shadow_prog, [(vbo, "3f 24x", "in_pos")], index_buffer=self.ibo,
                                    index_element_size=4)
        self.chunks[key] = GpuChunk(key, np.asarray(centre, dtype=np.float64), radius, min_h, max_h, spacing, vbo, vao,
                                    svao, self.frame)
        self._hrange[key] = (min_h, max_h)

    def settle(self, eye: np.ndarray, px_per_rad: float, quality: str, limit: int = 4000) -> None:
        """Build until the selection for ``eye`` is complete and at full detail (tests, screenshots)."""
        for _ in range(limit):
            before = (tuple(self.selected), len(self.chunks))
            self.select(eye, px_per_rad, quality)
            for fut in list(self.pending.values()):
                fut.result()
            self._harvest()
            while self._ready:
                self._harvest()
            if self.complete and not self.pending and (tuple(self.selected), len(self.chunks)) == before:
                return

    # Rocks ---------------------------------------------------------------------------------------------------------
    def rocks(self, eye: np.ndarray, altitude: float) -> list[tuple]:
        """Rocks around the eye (direction, radius, seed, ground height), fetched in the background."""
        if altitude > 400.0:
            return []
        reach = 60.0 + altitude * 1.5
        min_rock = 0.12 + altitude * 0.004
        d = eye / np.linalg.norm(eye)
        cell = reach * 0.25 / self.R
        key = (round(float(d[0]) / cell), round(float(d[1]) / cell), round(float(d[2]) / cell), round(reach / 20.0))
        if key != self._rock_key and self._rock_job is None:
            args = ((float(d[0]), float(d[1]), float(d[2])), reach * 1.3, min_rock, self._job_surface)
            if self.synchronous:
                self._rocks = pack_rocks(*args)
                self._rock_key = key
            else:
                self._rock_job = self._executor().submit(pack_rocks, *args)
                self._rock_job_key = key
        if self._rock_job is not None and self._rock_job.done():
            try:
                self._rocks = self._rock_job.result()
            except Exception:  # noqa: BLE001 - the ground is still drawn; only its loose rocks are missing
                log.warning("Rock worker failed; this stretch of ground has no rocks", exc_info=True)
                self._rocks = []
            self._rock_key = self._rock_job_key
            self._rock_job = None
        return self._rocks

    # Shadows -------------------------------------------------------------------------------------------------------
    def _ensure_shadow_maps(self, count: int, size: int) -> None:
        if len(self._shadow_tex) == count and self._shadow_size == size:
            return
        for obj in (*self._shadow_fbo, *self._shadow_tex):
            obj.release()
        self._shadow_tex, self._shadow_fbo = [], []
        for _ in range(count):
            tex = self.ctx.depth_texture((size, size))
            tex.compare_func = "<="
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            tex.repeat_x = tex.repeat_y = False
            self._shadow_tex.append(tex)
            self._shadow_fbo.append(self.ctx.framebuffer(depth_attachment=tex))
        self._shadow_size = size

    def _mesh_vao(self, mesh: Any) -> moderngl.VertexArray:
        vao = self._mesh_vaos.get(id(mesh))
        if vao is None:
            vao = self.ctx.vertex_array(self.shadow_mesh_prog, [(mesh.vbo, "3f 36x", "in_pos")], index_buffer=mesh.ibo,
                                        index_element_size=4)
            self._mesh_vaos[id(mesh)] = vao
        return vao

    def render_shadows(self, view: FrameView, frame_origin: np.ndarray, rot: np.ndarray, sun_dir: tuple,
                       altitude: float, quality: str, casters: list[Caster]) -> None:
        """The cascades for this frame (call before the main pass: it binds its own framebuffers).
        ``frame_origin`` is the Moon's centre seen from the frame origin (render), ``rot`` body → render."""
        count, size = CASCADES.get(quality, CASCADES["high"])
        self._ensure_shadow_maps(count, size)
        ctx = self.ctx
        previous, viewport, scissor = ctx.fbo, ctx.viewport, ctx.scissor
        ctx.scissor = None
        L = np.asarray(sun_dir, dtype=np.float64)
        L /= np.linalg.norm(L)
        helper = np.array([0.0, 1.0, 0.0]) if abs(L[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        xl = np.cross(helper, L)
        xl /= np.linalg.norm(xl)
        yl = np.cross(L, xl)
        eye = np.asarray(view.eye, dtype=np.float64)
        fwd = np.asarray(view.forward, dtype=np.float64)
        base = max(25.0, altitude * 1.2)
        clip01 = depth.reversed_z(ctx)
        self.shadow_vps = []
        self.shadow_radii = []
        chunks, origins, radii, origin_bytes = self._placed(frame_origin, rot)
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.CULL_FACE | moderngl.BLEND)
        for k in range(count):
            radius = min(base * CASCADE_RATIO ** k, 4.0e5)
            centre = eye + fwd * radius * 0.45
            texel = 2.0 * radius / size
            cx, cy, cz = float(centre @ xl), float(centre @ yl), float(centre @ L)
            cx, cy = math.floor(cx / texel) * texel, math.floor(cy / texel) * texel
            reach = SHADOW_REACH + radius
            near, far = -reach, radius * 1.5
            # Light space: x along xl, y along yl, looking down -L; depth 0 at cz + reach.
            m = np.zeros((4, 4))
            m[0, :3] = xl / radius
            m[0, 3] = -cx / radius
            m[1, :3] = yl / radius
            m[1, 3] = -cy / radius
            span = far - near
            if clip01:
                m[2, :3] = -L / span
                m[2, 3] = (cz + reach) / span
            else:
                m[2, :3] = -2.0 * L / span
                m[2, 3] = 2.0 * (cz + reach) / span - 1.0
            m[3, 3] = 1.0
            vp = tuple(float(x) for x in m.T.ravel())
            self.shadow_vps.append(vp)
            self.shadow_radii.append((radius, texel))
            fbo = self._shadow_fbo[k]
            fbo.use()
            ctx.depth_func = "<"
            fbo.clear(depth=1.0)
            set_uniform(self.shadow_prog, "u_light_vp", mathx.to_bytes(vp))
            set_uniform(self.shadow_prog, "u_rot", rot.T.astype("f4").tobytes())
            lim = radius * 1.42
            rel = origins - centre
            inside = ((np.abs(rel @ xl) <= lim + radii) & (np.abs(rel @ yl) <= lim + radii)
                      & (rel @ L >= -radius * 1.5 - radii))
            u_origin = self.shadow_prog["u_origin"]
            for i in np.flatnonzero(inside):
                u_origin.write(origin_bytes[i])
                chunks[i].shadow_vao.render(moderngl.TRIANGLES)
            if k < 2:
                set_uniform(self.shadow_mesh_prog, "u_light_vp", mathx.to_bytes(vp))
                for caster in casters:
                    set_uniform(self.shadow_mesh_prog, "u_model", mathx.to_bytes(caster.matrix))
                    self._mesh_vao(caster.mesh).render(moderngl.TRIANGLES)
        previous.use()
        ctx.viewport, ctx.scissor = viewport, scissor
        ctx.depth_func = ">" if depth.reversed_z(ctx) else "<"

    # Drawing -------------------------------------------------------------------------------------------------------
    def draw(self, view: FrameView, frame_origin: np.ndarray, rot: np.ndarray, light: dict[str, Any],
             lamps: list[Lamp], footprints: np.ndarray | None = None) -> None:
        """The selected chunks (and the footprints). ``light``: sun_dir, sun, earth_dir, earth (render,
        irradiance after exposure), albedo, tint."""
        ctx = self.ctx
        p = self.prog
        view_frustum = _Frustum(view)
        tan = math.tan(view.fov / 2)
        uniforms: dict[str, Any] = {
            "u_vp": mathx.to_bytes(depth.gpu(ctx, view.view_proj)), "u_eye": view.eye,
            "u_rot": rot.T.astype("f4").tobytes(), "u_sun_dir": light["sun_dir"], "u_sun": light["sun"],
            "u_earth_dir": light["earth_dir"], "u_earth": light["earth"], "u_albedo": light["albedo"],
            "u_tint": light["tint"], "u_px": view.size[1] * 0.5 / tan, "u_noise3d": NOISE3D_UNIT,
            "u_clip01": 1 if depth.reversed_z(ctx) else 0,
        }
        self.r.noise3d.use(NOISE3D_UNIT)
        lp, ld, lc = [], [], []
        for lamp in lamps[:MAX_LAMPS]:
            lp.extend((*lamp.pos, lamp.cos_outer))
            ld.extend((*lamp.direction, lamp.cos_inner))
            lc.extend(lamp.color)
        uniforms["u_lamps"] = len(lp) // 4
        pad = MAX_LAMPS * 4 - len(lp)
        uniforms["u_lamp_pos"] = np.array(lp + [0.0] * pad, dtype="f4").tobytes()
        uniforms["u_lamp_dir"] = np.array(ld + [0.0] * pad, dtype="f4").tobytes()
        uniforms["u_lamp_col"] = np.array(lc + [0.0] * (MAX_LAMPS * 3 - len(lc)), dtype="f4").tobytes()
        count = len(self.shadow_vps)
        uniforms["u_cascades"] = count
        if count:
            vps = list(self.shadow_vps) + [self.shadow_vps[-1]] * (3 - count)
            uniforms["u_shadow_vp"] = b"".join(mathx.to_bytes(v) for v in vps)
            cas = []
            for radius, texel in list(self.shadow_radii) + [self.shadow_radii[-1]] * (3 - count):
                cas.extend((radius, texel, 0.0, 0.0))
            uniforms["u_cascade"] = np.array(cas, dtype="f4").tobytes()
            for k in range(3):
                self._shadow_tex[min(k, count - 1)].use(SHADOW_UNIT + k)
                uniforms[f"u_shadow{k}"] = SHADOW_UNIT + k
        if self.planet:
            for name in ("u_air", "u_beta_r", "u_beta_m", "u_mie_col", "u_h_r", "u_h_m", "u_mie_g", "u_sky",
                         "u_centre", "u_radius", "u_time", "u_glow"):
                if name in light:
                    uniforms[name] = light[name]
        for name, value in uniforms.items():
            set_uniform(p, name, value)
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.CULL_FACE | moderngl.BLEND)
        ctx.depth_func = ">" if depth.reversed_z(ctx) else "<"
        self.drawn = 0
        chunks, origins, radii, origin_bytes = self._placed(frame_origin, rot)
        u_origin, u_detail = p["u_origin"], p["u_detail_origin"]
        for i in np.flatnonzero(view_frustum.spheres(origins, radii)):
            c = chunks[i]
            u_origin.write(origin_bytes[i])
            u_detail.write(c.detail)
            c.vao.render(moderngl.TRIANGLES)
            self.drawn += 1
        self.r.draw_calls += self.drawn
        self.r.triangles += self.drawn * (self.index_count // 3)
        if footprints is not None and len(footprints):
            self._draw_footprints(view, footprints)
        ctx.enable(moderngl.CULL_FACE)

    def _placed(self, frame_origin: np.ndarray, rot: np.ndarray) -> tuple[list, np.ndarray, np.ndarray, list]:
        """The selected chunks with their centres in render space (from the frame origin), radii and the
        centres as uniform bytes, all at once (cached for the frame: the shadows and the main pass share
        them)."""
        sel = self.selected
        key = (self.frame, id(sel))
        if self._placed_cache is not None and self._placed_cache[0] == key:
            return self._placed_cache[1]
        if self._sel_cache is None or self._sel_cache[0] != sel:
            chunks = [self.chunks[k] for k in sel]
            centres = np.array([c.b[:3] for c in chunks], dtype=np.float64).reshape(-1, 3)
            radii = np.array([c.radius for c in chunks], dtype=np.float64)
            self._sel_cache = (list(sel), chunks, centres, radii)
        _, chunks, centres, radii = self._sel_cache
        origins = frame_origin + centres @ rot.T
        f4 = origins.astype("f4")
        out = (chunks, origins, radii, [row.tobytes() for row in f4])
        self._placed_cache = (key, out)
        return out

    def _draw_footprints(self, view: FrameView, data: np.ndarray) -> None:
        ctx = self.ctx
        n = min(len(data), 1000)
        self.decal_vbo.write(data[:n].astype("f4").tobytes())
        set_uniform(self.decal_prog, "u_vp", mathx.to_bytes(depth.gpu(ctx, view.view_proj)))
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.ZERO, moderngl.SRC_COLOR
        fbo = ctx.fbo
        fbo.depth_mask = False
        self.decal_vao.render(moderngl.TRIANGLE_STRIP, vertices=4, instances=n)
        fbo.depth_mask = True
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        ctx.disable(moderngl.BLEND)
        self.r.draw_calls += 1


class _Frustum:
    def __init__(self, view: FrameView) -> None:
        self.eye = np.asarray(view.eye, dtype=np.float64)
        self.f = np.asarray(view.forward, dtype=np.float64)
        self.r = np.asarray(view.right, dtype=np.float64)
        self.u = np.asarray(view.up, dtype=np.float64)
        ty = math.tan(view.fov / 2)
        tx = ty * view.size[0] / max(1, view.size[1])
        self.t = (tx, ty)
        self.k = (math.sqrt(1 + tx * tx), math.sqrt(1 + ty * ty))

    def spheres(self, p: np.ndarray, radius: np.ndarray) -> np.ndarray:
        """Which of many spheres (rows of ``p``) may be in view."""
        d = p - self.eye
        z = d @ self.f
        return ((z >= -radius) & (np.abs(d @ self.r) - z * self.t[0] <= radius * self.k[0])
                & (np.abs(d @ self.u) - z * self.t[1] <= radius * self.k[1]))

    def sphere(self, p: np.ndarray, radius: float) -> bool:
        d = p - self.eye
        z = float(d @ self.f)
        if z < -radius:
            return False
        if abs(float(d @ self.r)) - z * self.t[0] > radius * self.k[0]:
            return False
        return abs(float(d @ self.u)) - z * self.t[1] <= radius * self.k[1]


def footprint_instances(prints: list, body_rel_frame: np.ndarray, rot: np.ndarray, eye_body: np.ndarray,
                        reach: float = FOOTPRINT_RANGE) -> np.ndarray:
    """Instance data for the footprints near the eye: centre (render, from the frame origin), along, across,
    side. ``body_rel_frame`` is the frame origin in the body's frame (m)."""
    if not prints:
        return np.zeros((0, 10), dtype="f4")
    pos = np.array([p.pos for p in prints], dtype=np.float64)
    near = np.linalg.norm(pos - eye_body, axis=-1) < reach
    if not near.any():
        return np.zeros((0, 10), dtype="f4")
    pos = pos[near]
    head = np.array([p.heading for i, p in enumerate(prints) if near[i]], dtype=np.float64)
    side = np.array([p.side for i, p in enumerate(prints) if near[i]], dtype=np.float64)
    up = pos / np.linalg.norm(pos, axis=-1, keepdims=True)
    across = np.cross(up, head)
    centre = (pos + up * 0.04 - body_rel_frame) @ rot.T
    out = np.concatenate([centre, head @ rot.T, across @ rot.T, side[:, None]], axis=-1)
    return out.astype("f4")


def body_rotation(axes) -> np.ndarray:  # type: ignore[no-untyped-def]
    """Body-fixed → render: the columns are the body's axes in render space (ecliptic x, z, -y)."""
    a = np.asarray(axes, dtype=np.float64)  # rows: body x, y, z in the ecliptic
    m = np.stack([a[:, 0], a[:, 2], -a[:, 1]], axis=0)  # render component rows
    return m


__all__ = ["LunarTerrain", "Lamp", "Caster", "TERRAIN_PX", "IMPOSTOR_DROP", "footprint_instances", "body_rotation",
           "pack_chunk", "chunk_indices", "pack_rocks"]
