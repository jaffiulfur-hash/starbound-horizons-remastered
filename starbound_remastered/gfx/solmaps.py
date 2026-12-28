"""Baked maps of the real Solar System's planets: what each one actually looks like, as procedures.

Each world has its own GLSL ``world()`` below, written for this game from general planetary knowledge: where the
real features are (IAU names, planetographic degrees, east longitudes), what colour they are to the eye and
which way their winds blow. No photograph, map or dataset is used. They are baked once, on the GPU, into the
octahedral textures of ``gfx.planetmaps`` (whose atlas, tiers and background ``Bakery`` this reuses):

* ``albedo``: sqrt(albedo) and a mask in alpha (see each world);
* ``grad``: the relief's gradient (rock: craters, volcanoes, canyons; clouds: the deck's own relief).

**Clouds** (the giants, Venus and Earth's weather) are advected: every texel is followed back in time through a
divergence-free wind (the planet's zonal jets, turbulence where they shear, and its named vortices), and the
pattern is read where it came from. That is what winds the festoons and the filaments round the Great Red Spot.

Colours are the ones seen by eye. Neptune is the pale blue of the 2024 re-calibration of Voyager 2's pictures
(Irwin et al.), not the deep blue of the contrast-stretched 1989 releases.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import moderngl

from starbound_remastered.gfx import bake
from starbound_remastered.gfx.planetmaps import (
    PLANET_GRAD_FS,
    PlanetAtlas,
    PlanetMaps,
    maps_bytes,
    octaves_for,
    wanted_size,
)

#: Steps of the back-trace through the wind.
FLOW_STEPS = 36

COMMON = """
uniform float u_size;
uniform int u_octaves;
layout(location = 0) out vec4 o_albedo;  // sqrt(albedo), mask
layout(location = 1) out vec2 o_height;  // height (radii), extra mask

const float PI = 3.14159265359;
vec3 srgb(float r, float g, float b) { return pow(vec3(r, g, b) / 255.0, vec3(2.2)); }
vec3 at(float lon, float lat) {
    float a = radians(lon), b = radians(lat);
    return vec3(cos(b) * cos(a), cos(b) * sin(a), sin(b));
}
// Position about (lon, lat) in degrees of arc: x east, y north. Far side: a large distance.
vec2 local(vec3 n, float lon, float lat) {
    vec3 c = at(lon, lat);
    float a = radians(lon);
    vec3 e = vec3(-sin(a), cos(a), 0.0);
    vec3 u = cross(c, e);
    float along = dot(n, c);
    vec2 q = vec2(dot(n, e), dot(n, u));
    float s = length(q);
    return s < 1e-6 ? vec2(along > 0.0 ? 0.0 : 180.0) : q / s * degrees(atan(s, along));
}
// An ellipse of half-axes (a, b) degrees turned ``rot`` degrees anticlockwise: 1 inside, soft edge.
float blob(vec3 n, float lon, float lat, float a, float b, float rot, float soft) {
    vec2 q = local(n, lon, lat);
    float r = radians(rot);
    q = vec2(q.x * cos(r) + q.y * sin(r), -q.x * sin(r) + q.y * cos(r)) / vec2(a, b);
    return smoothstep(1.0 + soft, 1.0 - soft, length(q));
}
// Distance (degrees) from the great-circle-ish segment between two points, and the share along it.
vec2 seg(vec3 n, float lon0, float lat0, float lon1, float lat1) {
    vec2 b = local(at(lon1, lat1), lon0, lat0), p = local(n, lon0, lat0);
    float t = clamp(dot(p, b) / dot(b, b), 0.0, 1.0);
    return vec2(length(p - b * t), t);
}
vec3 wobble(vec3 p, float f, int oct) {
    return vec3(fbm3(p * f + 7.1, oct), fbm3(p * f + 31.3, oct), fbm3(p * f + 55.9, oct)) - 0.5;
}

// Rock --------------------------------------------------------------------------------------------------
// One size of crater: (height in crater radii, brightness). Deep and sharp when young.
vec2 crater_layer(vec3 p, float density, float depth) {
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
        float k = fract(id * 97.13);
        float r = 0.12 + 0.3 * k * k;
        float q = length(vec3(x, y, z) + h3(c) - f) / r;
        if (q > 2.4) continue;
        float age = fract(id * 351.7);
        float fresh = age * age;
        float floor_ = depth < 0.07 ? 0.55 : 0.2;
        float bowl = -smoothstep(1.0, floor_, q);
        float peak = depth < 0.07 ? 0.35 * smoothstep(0.2, 0.0, q) : 0.0;
        float rim = 0.28 * exp(-pow((q - 1.0) / 0.16, 2.0)) + 0.1 * exp(-max(q - 1.0, 0.0) * 3.0) * step(1.0, q);
        float skirt = step(1.0, q) * exp(-(q - 1.0) * 2.4) * smoothstep(2.4, 1.7, q);
        acc += vec2((bowl + peak + rim) * r * depth * (0.35 + 0.65 * fresh),
                    (skirt * 0.35 * step(0.9, age) + 0.05 * smoothstep(1.1, 0.8, q) * (fresh - 0.35)));
    }
    return acc;
}
// Craters at every size the map can hold. ``wear`` 0..1 thins them out (young or eroded ground).
vec2 craters(vec3 n, float wear, int layers) {
    vec2 sum = vec2(0.0);
    float s = 4.0;
    for (int i = 0; i < 9; i++) {
        if (i >= layers) break;
        float depth = mix(0.035, 0.2, smoothstep(0.0, 5.0, float(i)));
        vec2 c = crater_layer(n * s + float(i) * 13.7, (i == 0 ? 0.3 : 0.55) * (1.0 - wear), depth);
        sum += vec2(c.x / s, c.y);
        s *= 2.05;
    }
    return sum;
}
// A young crater's bright rays, out to ``reach`` crater radii (degrees).
float rays(vec3 n, float lon, float lat, float r, float reach, float seed) {
    vec2 q = local(n, lon, lat);
    float d = length(q) / r;
    if (d > reach) return 0.0;
    vec2 u = q / max(length(q), 1e-5);
    float streak = pow(vn3(vec3(u * 2.3 + 9.0 + 0.06 * d, seed)), 2.5) * 0.9 + pow(vn3(vec3(u * 9.0 + 40.0 + 0.12 * d, seed)), 3.0) * 1.1;
    float mottle = 0.1 + 1.6 * fbm3(n * 60.0 + seed, 4);
    return smoothstep(1.5, 0.7, d) + step(0.7, d) * streak * mottle * pow(max(1.0 - d / reach, 0.0), 1.6);
}
int crater_layers() { return clamp(u_octaves - 2, 3, 9); }

// Wind --------------------------------------------------------------------------------------------------
// Value noise and its gradient.
vec4 vnd(vec3 p) {
    vec3 fl = floor(p);
    ivec3 i = ivec3(fl);
    vec3 f = p - fl;
    vec3 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    vec3 du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
    float a = h1(i), b = h1(i + ivec3(1, 0, 0)), c = h1(i + ivec3(0, 1, 0)), d = h1(i + ivec3(1, 1, 0));
    float e = h1(i + ivec3(0, 0, 1)), g = h1(i + ivec3(1, 0, 1)), h = h1(i + ivec3(0, 1, 1)), k = h1(i + ivec3(1, 1, 1));
    float k1 = b - a, k2 = c - a, k3 = e - a, k4 = a - b - c + d, k5 = a - c - e + h, k6 = a - b - e + g;
    float k7 = -a + b + c - d + e - g - h + k;
    return vec4(a + k1 * u.x + k2 * u.y + k3 * u.z + k4 * u.x * u.y + k5 * u.y * u.z + k6 * u.z * u.x + k7 * u.x * u.y * u.z,
                du * vec3(k1 + k4 * u.y + k6 * u.z + k7 * u.y * u.z, k2 + k5 * u.z + k4 * u.x + k7 * u.z * u.x,
                          k3 + k6 * u.x + k5 * u.y + k7 * u.x * u.y));
}
// The turning wind of an oval vortex at (lon, lat), half-axes (a, b) degrees: strongest at its edge.
// ``sense`` +1 anticlockwise seen from above.
vec3 vortex(vec3 n, float lon, float lat, float a, float b, float sense) {
    vec2 q = local(n, lon, lat);
    vec2 s = q / vec2(a, b);
    float r = length(s);
    if (r > 3.0) return vec3(0.0);
    float w = r * exp(1.0 - r * r) + 0.12 * r * exp(-r);
    vec2 t = vec2(-s.y * a, s.x * b) / max(r, 1e-4) / max(a, b);
    float l = radians(lon);
    vec3 e = vec3(-sin(l), cos(l), 0.0);
    vec3 v = sense * w * (e * t.x + cross(at(lon, lat), e) * t.y);
    return v - n * dot(v, n);
}
"""

ROCK_MAIN = """
void main() {
    vec3 d = octa_decode(gl_FragCoord.xy / u_size);
    world(vec3(d.x, -d.z, d.y));
}
"""

MERCURY = """
void world(vec3 n) {
    vec3 w = n + wobble(n, 5.0, 5) * 0.12;
    vec2 c = craters(n, 0.0, crater_layers());
    float plains = max(blob(w, 170.2, 30.5, 22.0, 20.0, 0.0, 0.15), smoothstep(0.5, 0.62, fbm3(n * 2.2 + 3.0, 5)) * 0.7);
    plains = max(plains, smoothstep(0.80, 0.93, n.z + 0.3 * (fbm3(n * 4.0, 5) - 0.5)) * 0.9);
    c.x *= 1.0 - 0.55 * plains;
    float tone = 0.8 + 0.4 * fbm3(n * 9.0, u_octaves) + 0.25 * (fbm3(n * 2.4 + 9.0, 4) - 0.5);
    vec3 col = mix(srgb(108., 105., 102.), srgb(128., 122., 115.), plains) * tone;
    // Low-reflectance material: dark, slightly blue ground dug up round the big basins.
    float dark = smoothstep(0.55, 0.7, fbm3(n * 3.3 + 17.0, 5));
    col = mix(col, srgb(84., 83., 84.) * tone, 0.6 * dark);
    float r = 0.0;
    r += rays(n, 16.8, 57.8, 1.2, 38.0, 1.0);    // Hokusai
    r += rays(n, -31.3, -11.3, 0.75, 22.0, 2.0); // Kuiper
    r += rays(n, 12.5, -33.9, 1.0, 26.0, 3.0);   // Debussy
    r += rays(n, 123.0, 10.4, 0.8, 18.0, 4.0);
    r += rays(n, -99.0, 21.0, 0.7, 20.0, 5.0);
    r += rays(n, -150.0, -30.0, 0.8, 22.0, 6.0);
    r += rays(n, 75.0, -42.0, 0.6, 20.0, 7.0);
    col *= 1.0 + c.y * 1.6;
    col = mix(col, srgb(196., 194., 190.), clamp(r, 0.0, 1.0) * 0.75);
    // Caloris: ringed by its mountains, wrinkle ridges and orange volcanic spots.
    float cd = length(local(w, 170.2, 30.5));
    float h = c.x + 0.0009 * exp(-pow((cd - 23.0) / 2.0, 2.0)) - 0.0010 * smoothstep(23.0, 18.0, cd);
    col = mix(col, srgb(170., 128., 92.), 0.5 * smoothstep(3.0, 1.0, abs(cd - 19.0)) * smoothstep(0.52, 0.7, fbm3(n * 24.0, 4)));
    // Lobate scarps: the shrinking planet's thrust faults.
    float sc = fbm3(n * 2.7 + 40.0, 3);
    h += 0.0006 * smoothstep(0.495, 0.505, sc);
    o_albedo = vec4(sqrt(max(col, 0.0)), 1.0);
    o_height = vec2(h + 0.0012 * fbm3(n * 24.0, max(u_octaves - 3, 2)) , 0.0);
}
"""

MARS = """
float dark_ground(vec3 n) {
    vec3 w = n + wobble(n, 2.6, 7) * 0.30 + wobble(n, 13.0, 6) * 0.07;
    float d = 0.0;
    d = max(d, blob(w, 69.5, 9.0, 6.5, 11.0, 8.0, 0.22));             // Syrtis Major
    d = max(d, blob(w, 68.5, 17.0, 3.0, 5.5, 5.0, 0.4) * 0.9);
    d = max(d, blob(w, 72.0, -3.0, 13.0, 5.0, -8.0, 0.4) * 0.85);
    d = max(d, blob(w, 25.0, -8.5, 21.0, 3.2, 3.0, 0.4) * 0.95);      // Sinus Sabaeus
    d = max(d, blob(w, -2.0, -4.0, 6.0, 4.0, 0.0, 0.3));              // Sinus Meridiani
    d = max(d, blob(w, -24.0, -8.0, 7.0, 10.0, -35.0, 0.4) * 0.85);   // Margaritifer Sinus
    d = max(d, blob(w, -33.0, -27.0, 24.0, 10.0, -4.0, 0.5) * 0.75);  // Mare Erythraeum
    d = max(d, blob(w, -52.0, -13.0, 9.0, 3.5, 5.0, 0.4) * 0.8);      // Aurorae Sinus
    d = max(d, blob(w, -86.0, -26.0, 4.5, 3.6, 0.0, 0.35) * 0.75);    // Solis Lacus
    d = max(d, blob(w, -155.0, -30.0, 24.0, 6.5, -10.0, 0.4) * 0.85); // Mare Sirenum
    d = max(d, blob(w, 140.0, -20.0, 28.0, 7.0, -16.0, 0.4) * 0.9);   // Mare Cimmerium
    d = max(d, blob(w, 98.0, -19.0, 20.0, 9.0, -20.0, 0.4) * 0.9);    // Mare Tyrrhenum
    d = max(d, blob(w, 40.0, -35.0, 26.0, 7.0, 6.0, 0.5) * 0.6);      // Noachis
    d = max(d, blob(w, 120.0, -52.0, 36.0, 7.0, 0.0, 0.5) * 0.6);
    d = max(d, blob(w, -110.0, -52.0, 34.0, 6.0, 0.0, 0.5) * 0.55);
    d = max(d, blob(w, -31.0, 45.0, 13.0, 12.0, 0.0, 0.3) * 0.95);    // Mare Acidalium
    d = max(d, blob(w, -52.0, 31.0, 9.0, 3.5, 30.0, 0.5) * 0.5);      // Nilokeras
    d = max(d, blob(w, 112.0, 48.0, 24.0, 9.0, 4.0, 0.5) * 0.55);     // Utopia
    d = max(d, blob(w, -170.0, 65.0, 60.0, 5.0, 0.0, 0.5) * 0.5);     // the northern sand seas
    d = max(d, blob(w, 40.0, 68.0, 50.0, 5.0, 0.0, 0.5) * 0.45);
    d = max(d, blob(w, 148.0, 16.0, 9.0, 3.0, 20.0, 0.5) * 0.35);     // Cerberus
    return d;
}
float shield(vec3 n, float lon, float lat, float r, float h, float caldera) {
    float d = length(local(n, lon, lat)) / r;
    float s = pow(max(1.0 - d, 0.0), 1.25) * h;
    return s - h * 0.16 * smoothstep(caldera * 1.25, caldera, d);
}
float canyon(vec3 w, float a, float b, float c, float d, float width) {
    vec2 s = seg(w, a, b, c, d);
    return smoothstep(width, width * 0.45, s.x);
}
void world(vec3 n) {
    float dark = dark_ground(n);
    float grain = fbm3(n * 16.0, u_octaves);
    float broad = fbm3(n * 3.1 + 21.0, 5);
    // The crustal dichotomy: old cratered highlands in the south, smooth plains in the north, bare Tharsis.
    float high = smoothstep(0.10, -0.12, n.z - 0.12 * sin(atan(n.y, n.x) * 2.0 + 0.6) + 0.35 * (broad - 0.5));
    float tharsis = blob(n, -108.0, 3.0, 36.0, 32.0, 0.0, 0.3);
    float wear = clamp(0.72 - 0.62 * high + 0.6 * tharsis, 0.05, 0.96);
    vec2 c = craters(n, wear, crater_layers());
    vec3 dust = mix(srgb(180., 142., 114.), srgb(200., 166., 138.), smoothstep(0.3, 0.7, broad));
    dust = mix(dust, srgb(162., 118., 92.), 0.4 * smoothstep(0.45, 0.7, fbm3(n * 6.0 + 2.0, 5)));
    vec3 basalt = mix(srgb(88., 70., 62.), srgb(70., 62., 60.), smoothstep(0.4, 0.6, grain));
    vec3 col = mix(dust, basalt, clamp(dark * (0.75 + 0.5 * grain), 0.0, 0.95));
    // Wind streaks: bright dust and dark sand drawn out along the trades.
    float streak = fbm3(vec3(n.xy * 9.0, n.z * 34.0) + wobble(n, 4.0, 3) * 2.0, 5);
    col *= 0.86 + 0.28 * streak;
    col *= 0.90 + 0.2 * grain;
    col = mix(col, srgb(214., 178., 146.), 0.6 * blob(n + wobble(n, 5.0, 4) * 0.06, 70.5, -42.4, 19.0, 14.0, -12.0, 0.2)); // Hellas
    col = mix(col, srgb(208., 168., 134.), 0.5 * blob(n + wobble(n, 7.0, 4) * 0.05, -43.0, -50.0, 11.0, 10.0, 0.0, 0.2));  // Argyre
    float h = c.x * 0.8;
    col *= 1.0 + c.y * 0.8;
    // Basins and volcanoes (their slopes about three times the real ones, to be seen from orbit).
    h -= 0.0052 * blob(n, 70.5, -42.4, 19.0, 14.0, -12.0, 0.2) + 0.0032 * blob(n, -43.0, -50.0, 9.0, 8.5, 0.0, 0.25);
    h += shield(n, -133.8, 18.6, 5.4, 0.0150, 0.13);  // Olympus Mons
    h += 0.0022 * smoothstep(5.3, 5.0, length(local(n + wobble(n, 20.0, 3) * 0.02, -133.8, 18.6)));  // its scarp
    h += shield(n, -104.1, 11.8, 4.2, 0.0100, 0.12);  // Ascraeus Mons
    h += shield(n, -112.9, 1.5, 3.5, 0.0080, 0.17);   // Pavonis Mons
    h += shield(n, -120.1, -8.4, 4.0, 0.0090, 0.30);  // Arsia Mons
    h += shield(n, 147.2, 25.0, 3.8, 0.0075, 0.08);   // Elysium Mons
    h += shield(n, -109.5, 40.3, 9.0, 0.0030, 0.10);  // Alba Mons
    // Valles Marineris, from Noctis Labyrinthus to the outflow channels.
    vec3 w = n + wobble(n, 26.0, 5) * 0.030;
    float v = canyon(w, -92.0, -7.0, -78.0, -7.5, 1.0);
    v = max(v, canyon(w, -78.0, -8.0, -60.0, -13.0, 1.5));
    v = max(v, canyon(w, -76.5, -5.6, -69.0, -6.5, 1.3));
    v = max(v, canyon(w, -60.0, -13.0, -47.0, -14.0, 1.3));
    v = max(v, canyon(w, -47.0, -14.0, -37.0, -8.0, 1.9) * 0.8);
    float maze = smoothstep(0.03, 0.0, abs(fbm3(n * 34.0, 4) - 0.5)) * blob(n, -98.0, -7.0, 6.0, 4.0, 0.0, 0.4);
    v = max(v, maze * 0.7);
    float chaos = max(canyon(w, -37.0, -8.0, -34.0, 14.0, 1.6), canyon(w, -34.0, 14.0, -42.0, 25.0, 1.8)) * 0.35;
    h -= 0.0062 * v + 0.0030 * chaos;
    col = mix(col, srgb(92., 58., 46.), 0.72 * v + 0.25 * chaos);
    // Polar caps: a spiral of troughs in the ice; the southern one small and off the pole.
    float lat = degrees(asin(clamp(n.z, -1.0, 1.0))), lon = atan(n.y, n.x);
    float edge = 3.0 * (fbm3(n * 24.0, 5) - 0.5);
    float north = smoothstep(80.0, 81.6, lat + edge);
    float trough = smoothstep(0.62, 0.95, sin(lon * 3.0 + (90.0 - lat) * 1.15 + 2.0 * fbm3(n * 30.0, 3)) * 0.5 + 0.5);
    float gap = blob(n, -45.0, 84.0, 4.2, 0.8, 35.0, 0.4);  // Chasma Boreale
    float south = smoothstep(4.6, 3.6, length(local(n, -45.0, -87.0)) + edge * 0.6);
    float frost = smoothstep(-73.0, -80.0, lat + edge * 2.0) * 0.35;
    vec3 ice = srgb(236., 230., 222.);
    float cap = max(north * (1.0 - 0.55 * trough * smoothstep(89.0, 86.0, lat)) * (1.0 - gap), max(south, frost));
    col = mix(col, ice, cap);
    h += 0.0010 * north * (1.0 - 0.4 * trough);
    // Clouds: morning haze on the volcanoes' shoulders and thin water-ice hoods, kept apart in alpha.
    float cl = 0.0;
    cl = max(cl, blob(n + wobble(n, 12.0, 4) * 0.07, -138.0, 19.0, 6.0, 4.0, 10.0, 0.7));
    cl = max(cl, blob(n + wobble(n, 12.0, 4) * 0.07, -108.0, 12.0, 5.0, 3.5, 15.0, 0.7) * 0.9);
    cl = max(cl, blob(n + wobble(n, 12.0, 4) * 0.07, -117.0, 2.0, 4.5, 3.0, 15.0, 0.7) * 0.8);
    cl = max(cl, blob(n + wobble(n, 12.0, 4) * 0.07, -125.0, -8.0, 6.5, 3.5, 10.0, 0.7));
    cl = max(cl, blob(n + wobble(n, 12.0, 4) * 0.07, 143.0, 25.0, 4.5, 3.0, 10.0, 0.7) * 0.8);
    vec3 q = n * vec3(5.0, 5.0, 13.0) + wobble(n, 3.0, 4) * 2.4;
    float hood = smoothstep(56.0, 74.0, lat) * 0.7 + smoothstep(-48.0, -66.0, lat) * 0.6 + 0.28 * exp(-pow((lat - 8.0) / 16.0, 2.0));
    cl = max(cl * smoothstep(0.35, 0.75, fbm3(n * vec3(16.0, 16.0, 26.0) + wobble(n, 9.0, 4) * 3.0, 6)) * 0.8, hood * smoothstep(0.5, 0.78, fbm3(q, 7)));
    o_albedo = vec4(sqrt(max(col, 0.0)), clamp(cl, 0.0, 1.0));
    o_height = vec2(h + 0.0014 * high * fbm3(n * 22.0, max(u_octaves - 3, 2)), 0.0);
}
"""

PLUTO = """
void world(vec3 n) {
    vec3 w = n + wobble(n, 4.0, 7) * 0.12;
    vec3 wd = n + wobble(n, 2.8, 7) * 0.32;
    // The heart, Tombaugh Regio: Sputnik Planitia's teardrop of nitrogen ice, and the paler uplands east of it.
    float west = max(blob(w, 176.0, 24.0, 13.0, 17.0, 0.0, 0.08), blob(w, 181.0, 5.0, 9.0, 16.0, 18.0, 0.10));
    float east = max(blob(w, 203.0, 14.0, 19.0, 15.0, -24.0, 0.25), blob(w, 191.0, -8.0, 12.0, 16.0, 22.0, 0.3));
    float base = fbm3(n * 6.0, u_octaves);
    vec3 col = mix(srgb(186., 160., 134.), srgb(212., 194., 170.), smoothstep(0.35, 0.65, base));
    float lat = degrees(asin(clamp(n.z, -1.0, 1.0)));
    col = mix(col, srgb(216., 200., 164.), 0.7 * smoothstep(48.0, 72.0, lat + 14.0 * (base - 0.5)));  // Lowell Regio
    // The dark equatorial belt of tholins: Belton Regio (the whale) and the "brass knuckles".
    float d = max(blob(wd, 108.0, -6.0, 40.0, 11.0, -3.0, 0.25), blob(wd, 148.0, -9.0, 15.0, 11.0, 0.0, 0.3));
    d = max(d, blob(wd, 226.0, -8.0, 11.0, 8.0, 0.0, 0.35) * 0.9);
    d = max(d, blob(wd, 258.0, -7.0, 14.0, 9.0, 0.0, 0.35) * 0.9);
    d = max(d, blob(wd, 296.0, -4.0, 15.0, 9.0, 5.0, 0.35) * 0.85);
    d = max(d, blob(wd, 338.0, -8.0, 16.0, 8.0, 0.0, 0.35) * 0.85);
    d *= 1.0 - max(west, 0.7 * east);
    col = mix(col, mix(srgb(74., 42., 32.), srgb(112., 72., 54.), smoothstep(0.35, 0.65, fbm3(n * 11.0 + 5.0, 6))), 0.92 * d);
    col = mix(col, srgb(232., 218., 198.), 0.75 * east);
    col = mix(col, srgb(240., 228., 208.), west);
    vec2 c = craters(n, clamp(0.35 + 0.65 * max(west, east * 0.6), 0.0, 0.99), crater_layers()) * (1.0 - west);
    col *= 1.0 + c.y;
    // Convection cells about 30 km across in the nitrogen glacier, and water-ice mountains along its shore.
    vec3 v = voro3(n * 38.0);
    float cell = smoothstep(0.02, 0.14, v.y - v.x);
    col *= mix(1.0, 0.9 + 0.1 * cell, west);
    float shore = smoothstep(0.03, 0.4, west) * smoothstep(0.98, 0.6, west);
    float h = c.x + 0.0030 * shore * ridged3(n * 46.0, 5) - 0.0035 * west + 0.0004 * cell * west;
    h += 0.0035 * (1.0 - west) * fbm3(n * 14.0, max(u_octaves - 2, 3));
    h += 0.0008 * (1.0 - west) * ridged3(n * 20.0 + 5.0, 5) * smoothstep(20.0, 45.0, lat);
    o_albedo = vec4(sqrt(max(col, 0.0)), 1.0);
    o_height = vec2(h, 0.0);
}
"""

FLOW_MAIN = """
void main() {
    vec3 d = octa_decode(gl_FragCoord.xy / u_size);
    vec3 n = vec3(d.x, -d.z, d.y);
    vec3 p = n;
    for (int i = 0; i < __STEPS__; i++) {
        vec3 v = wind(p);
        vec3 m = normalize(p - v * 0.5);
        p = normalize(p - wind(m));
    }
    world(n, p);
}
"""

JUPITER = """
float knot(float lat, float a, float b, float w) { return smoothstep(a - w, a + w, lat) * smoothstep(b + w, b - w, lat); }
vec3 wind(vec3 p) {
    float lat = degrees(asin(clamp(p.z, -1.0, 1.0)));
    float alat = abs(lat);
    // The jets: eastward beside the equator and at about 24 N, westward on the belts' poleward edges.
    float u = 1.05 * exp(-pow((alat - 7.0) / 3.6, 2.0)) + 0.55 * exp(-pow(lat / 6.0, 2.0)) - 0.42 * exp(-pow((lat + 19.5) / 2.2, 2.0))
            - 0.32 * exp(-pow((lat - 17.0) / 2.2, 2.0)) + 1.0 * exp(-pow((lat - 23.6) / 1.7, 2.0)) + 0.45 * exp(-pow((lat + 27.0) / 2.0, 2.0))
            + 0.28 * sin(radians(lat) * 26.0) * smoothstep(28.0, 36.0, alat) * smoothstep(72.0, 56.0, alat);
    vec3 v = vec3(-p.y, p.x, 0.0) * u * 0.0062;
    // Turbulence where they shear; strongest west of the Spot, in the southern belt, and towards the poles.
    float lon = degrees(atan(p.y, p.x));
    float wake = knot(lat, -21.0, -8.0, 2.0) * (0.35 + 0.65 * smoothstep(70.0, 5.0, abs(mod(lon + 68.0 + 180.0, 360.0) - 180.0)));
    float turb = 0.24 + 1.0 * wake + 0.5 * knot(lat, 7.0, 18.0, 2.0) + 0.8 * smoothstep(42.0, 60.0, alat);
    turb *= 1.0 - 0.6 * knot(lat, -5.0, 5.0, 2.0);
    v += cross(p, vnd(p * 15.0 + 3.0).yzw) * 0.0011 * turb + cross(p, vnd(p * 37.0 + 9.0).yzw) * 0.00062 * turb
       + cross(p, vnd(p * 83.0 + 5.0).yzw) * 0.00026 * turb;
    v += vortex(p, -40.0, -22.5, 9.6, 6.6, 1.0) * 0.0150;   // the Great Red Spot
    v += vortex(p, 38.0, -33.5, 4.4, 3.2, 1.0) * 0.0075;    // Oval BA
    for (int i = 0; i < 8; i++) {                              // the string of pearls
        float lo = -178.0 + float(i) * 25.0 + 9.0 * h1(ivec3(i, 5, 1));
        v += vortex(p, lo, -40.5, 2.4, 1.9, 1.0) * 0.0050;
    }
    for (int i = 0; i < 7; i++) {                              // brown barges and white ovals in the north
        float lo = -160.0 + float(i) * 51.0 + 20.0 * h1(ivec3(i, 9, 2));
        v += vortex(p, lo, i % 2 == 0 ? 15.5 : 33.0, 2.8, 1.5, i % 2 == 0 ? 1.0 : -1.0) * 0.0038;
    }
    return v;
}
vec3 bands(float lat) {
    vec3 zone = srgb(236., 226., 208.), cream = srgb(230., 212., 182.);
    vec3 belt = srgb(170., 132., 104.), rust = srgb(178., 138., 108.), grey = srgb(158., 146., 132.);
    vec3 c = srgb(132., 128., 124.);                                            // south polar region
    c = mix(c, srgb(172., 160., 144.), smoothstep(-66.0, -54.0, lat));
    c = mix(c, srgb(196., 180., 158.), smoothstep(-51.0, -48.0, lat));
    c = mix(c, srgb(160., 142., 124.), smoothstep(-45.5, -44.0, lat));
    c = mix(c, srgb(212., 198., 176.), smoothstep(-39.0, -37.0, lat));
    c = mix(c, srgb(178., 156., 134.), smoothstep(-33.5, -32.0, lat));          // South Temperate Belt
    c = mix(c, zone, smoothstep(-29.0, -26.5, lat));                            // South Tropical Zone
    c = mix(c, belt, smoothstep(-20.6, -19.4, lat));                            // South Equatorial Belt
    c = mix(c, srgb(204., 176., 146.), smoothstep(-16.4, -14.6, lat));
    c = mix(c, srgb(160., 122., 96.), smoothstep(-12.0, -10.6, lat));
    c = mix(c, cream, smoothstep(-7.8, -6.0, lat));                             // Equatorial Zone
    c = mix(c, zone, smoothstep(-3.5, 0.0, lat));
    c = mix(c, srgb(214., 196., 170.), smoothstep(3.6, 5.4, lat));
    c = mix(c, srgb(146., 106., 80.), smoothstep(6.8, 8.2, lat));                // North Equatorial Belt
    c = mix(c, rust, smoothstep(12.5, 15.0, lat));
    c = mix(c, zone, smoothstep(17.0, 18.8, lat));                              // North Tropical Zone
    c = mix(c, srgb(200., 160., 126.), smoothstep(23.0, 24.0, lat));             // North Temperate Belt
    c = mix(c, srgb(176., 146., 120.), smoothstep(27.0, 28.6, lat));
    c = mix(c, srgb(216., 204., 184.), smoothstep(30.4, 32.4, lat));
    c = mix(c, grey, smoothstep(36.0, 38.0, lat));
    c = mix(c, srgb(188., 176., 158.), smoothstep(41.0, 43.0, lat));
    c = mix(c, srgb(156., 146., 134.), smoothstep(46.0, 49.0, lat));
    return mix(c, srgb(128., 126., 124.), smoothstep(56.0, 70.0, lat));
}
void world(vec3 n, vec3 p) {
    float lat = degrees(asin(clamp(p.z, -1.0, 1.0)));
    float here = degrees(asin(clamp(n.z, -1.0, 1.0)));
    vec3 s = vec3(p.xy * 9.0, p.z * 58.0);
    float flow = fbm3(s, u_octaves);
    float fine = fbm3(vec3(p.xy * 34.0, p.z * 190.0) + 5.0, max(u_octaves - 2, 3));
    float cloudy = fbm3(p * 46.0 + 3.0, max(u_octaves - 3, 3));
    vec3 col = bands(lat + (flow - 0.5) * 4.2 + (fine - 0.5) * 1.2);
    col *= 0.80 + 0.26 * flow + 0.16 * fine;
    // Convective towers: small bright clouds in the churning belts.
    float belt = max(knot(lat, -20.0, -8.0, 2.0), knot(lat, 7.0, 17.0, 2.0));
    col = mix(col, srgb(236., 222., 200.), 0.55 * belt * smoothstep(0.58, 0.78, cloudy));
    col = mix(col, srgb(116., 82., 64.), 0.45 * belt * smoothstep(0.55, 0.72, fbm3(s * vec3(2.0, 2.0, 1.2) + 31.0, 6)));
    // Blue-grey hot spots along the northern belt's edge, with festoons trailing into the zone.
    float lon = atan(n.y, n.x);
    float wave = 0.5 + 0.5 * sin(lon * 11.0 + 2.5 * fbm3(vec3(n.xy * 2.0, 4.0), 3) + (7.0 - here) * 0.32);
    float fest = smoothstep(0.55, 0.95, wave) * smoothstep(-1.5, 6.0, here) * smoothstep(8.6, 7.0, here);
    col = mix(col, srgb(112., 122., 140.), 0.62 * fest * (0.6 + 0.8 * flow));
    // The poles: blue-grey, crowded with cyclones.
    float polar = smoothstep(58.0, 74.0, abs(here));
    col = mix(col, mix(srgb(96., 108., 126.), srgb(178., 172., 162.), smoothstep(0.36, 0.64, fbm3(p * 19.0 + 9.0, 7))), 0.7 * polar);
    // The Great Red Spot in its pale hollow.
    vec2 q = local(n, -40.0, -22.5) / vec2(8.0, 5.6);
    float r = length(q);
    vec2 pq = local(p, -40.0, -22.5) / vec2(8.0, 5.6);
    float swirl = fbm3(vec3(pq * 3.4, r * 7.0), 6);
    col = mix(col, srgb(238., 226., 206.), 0.75 * smoothstep(1.75, 1.25, r) * smoothstep(0.95, 1.15, r) * (0.6 + 0.6 * flow));
    vec3 red = mix(srgb(188., 112., 84.), srgb(212., 146., 114.), smoothstep(0.35, 0.66, swirl));
    red = mix(red, srgb(170., 92., 68.), smoothstep(0.5, 0.1, r) * 0.7);
    col = mix(col, red, smoothstep(1.10, 0.92, r));
    col = mix(col, srgb(120., 84., 66.), 0.35 * exp(-pow((r - 1.04) / 0.07, 2.0)));
    // Oval BA, a paler red ring; the pearls, white.
    vec2 b = local(n, 38.0, -33.5) / vec2(3.7, 2.7);
    float rb = length(b);
    col = mix(col, srgb(232., 214., 192.), smoothstep(1.15, 0.95, rb));
    col = mix(col, srgb(204., 146., 112.), smoothstep(0.9, 0.7, rb) * smoothstep(0.25, 0.5, rb));
    for (int i = 0; i < 8; i++) {
        float lo = -178.0 + float(i) * 25.0 + 9.0 * h1(ivec3(i, 5, 1));
        col = mix(col, srgb(240., 234., 222.), 0.9 * smoothstep(1.1, 0.7, length(local(n, lo, -40.5) / vec2(2.0, 1.6))));
    }
    for (int i = 0; i < 7; i++) {
        float lo = -160.0 + float(i) * 51.0 + 20.0 * h1(ivec3(i, 9, 2));
        float e = smoothstep(1.1, 0.7, length(local(n, lo, i % 2 == 0 ? 15.5 : 33.0) / vec2(3.0, 1.1)));
        col = mix(col, i % 2 == 0 ? srgb(108., 74., 58.) : srgb(238., 230., 216.), 0.8 * e);
    }
    o_albedo = vec4(sqrt(max(col * 0.80, 0.0)), 1.0);
    o_height = vec2(0.0010 * (flow + 0.5 * cloudy) + 0.0010 * smoothstep(1.2, 0.4, r), 0.0);
}
"""

SATURN = """
vec3 wind(vec3 p) {
    float lat = degrees(asin(clamp(p.z, -1.0, 1.0)));
    float u = 1.5 * exp(-pow(lat / 13.0, 2.0)) + 0.4 * cos(radians(lat) * 13.0) * smoothstep(14.0, 24.0, abs(lat));
    vec3 v = vec3(-p.y, p.x, 0.0) * u * 0.0055;
    float turb = 0.22 + 0.5 * smoothstep(28.0, 40.0, abs(lat));
    v += cross(p, vnd(p * 21.0 + 3.0).yzw) * 0.00055 * turb + cross(p, vnd(p * 57.0 + 9.0).yzw) * 0.00026 * turb;
    v += vortex(p, 40.0, 41.0, 2.2, 1.4, -1.0) * 0.003 + vortex(p, -120.0, -42.0, 2.4, 1.5, 1.0) * 0.003;
    return v;
}
void world(vec3 n, vec3 p) {
    float lat = degrees(asin(clamp(p.z, -1.0, 1.0)));
    float here = degrees(asin(clamp(n.z, -1.0, 1.0)));
    float flow = fbm3(vec3(p.xy * 6.0, p.z * 70.0), u_octaves);
    float l = lat + (flow - 0.5) * 1.6;
    vec3 c = srgb(170., 162., 140.);
    c = mix(c, srgb(198., 180., 144.), smoothstep(-74.0, -62.0, l));
    c = mix(c, srgb(212., 190., 146.), smoothstep(-52.0, -46.0, l));
    c = mix(c, srgb(198., 170., 122.), smoothstep(-38.0, -35.0, l));
    c = mix(c, srgb(222., 200., 154.), smoothstep(-28.0, -24.0, l));
    c = mix(c, srgb(204., 172., 120.), smoothstep(-18.0, -15.0, l));
    c = mix(c, srgb(240., 222., 178.), smoothstep(-9.5, -5.0, l));   // the Equatorial Zone
    c = mix(c, srgb(208., 176., 124.), smoothstep(7.0, 11.0, l));
    c = mix(c, srgb(226., 204., 158.), smoothstep(18.0, 22.0, l));
    c = mix(c, srgb(200., 174., 130.), smoothstep(31.0, 34.0, l));
    c = mix(c, srgb(214., 194., 150.), smoothstep(41.0, 45.0, l));
    c = mix(c, srgb(192., 174., 134.), smoothstep(54.0, 58.0, l));
    c = mix(c, srgb(202., 180., 132.), smoothstep(65.0, 69.0, l));
    // Hundreds of fine rings of haze: latitude-only shading at falling widths.
    float f = 0.0;
    f += 0.5 * (vn3(vec3(l * 0.55, 3.0, 1.0)) - 0.5) + 0.35 * (vn3(vec3(l * 1.4, 8.0, 1.0)) - 0.5) + 0.22 * (vn3(vec3(l * 3.7, 5.0, 2.0)) - 0.5);
    c *= 1.0 + 0.22 * f + 0.10 * (flow - 0.5);
    // The north polar hexagon, its jet about 78 N, and the hurricane at its middle; a round eye in the south.
    float lon = atan(n.y, n.x);
    float hexa = cos(PI / 6.0) / cos(mod(lon + 0.3, PI / 3.0) - PI / 6.0);
    float e = (90.0 - here) / hexa;
    c = mix(c, c * vec3(0.80, 0.86, 0.90), smoothstep(13.6, 12.4, e));
    c = mix(c, srgb(228., 206., 158.), 0.55 * exp(-pow((e - 13.4) / 0.55, 2.0)));
    c = mix(c, srgb(118., 92., 66.), 0.8 * smoothstep(1.7, 0.9, 90.0 - here));
    c = mix(c, srgb(236., 220., 186.), 0.6 * exp(-pow((90.0 - here - 2.0) / 0.4, 2.0)));
    c = mix(c, srgb(120., 104., 86.), 0.6 * smoothstep(2.6, 1.6, 90.0 + here));
    c = mix(c, srgb(240., 228., 198.), 0.6 * max(blob(n, 40.0, 41.0, 1.9, 1.1, 0.0, 0.3), blob(n, -120.0, -42.0, 2.1, 1.2, 0.0, 0.3)));
    o_albedo = vec4(sqrt(max(c * 0.78, 0.0)), 1.0);
    o_height = vec2(0.0004 * flow, 0.0);
}
"""

URANUS = """
vec3 wind(vec3 p) {
    float u = -0.6 + 1.6 * p.z * p.z;
    return vec3(-p.y, p.x, 0.0) * u * 0.008 + cross(p, vnd(p * 11.0).yzw) * 0.0005;
}
void world(vec3 n, vec3 p) {
    float lat = degrees(asin(clamp(p.z, -1.0, 1.0)));
    float flow = fbm3(vec3(p.xy * 5.0, p.z * 34.0), u_octaves);
    float l = lat + (flow - 0.5) * 2.0;
    vec3 c = srgb(168., 208., 224.);
    c = mix(c, srgb(174., 212., 226.), smoothstep(-34.0, -52.0, l));
    c = mix(c, srgb(204., 228., 236.), smoothstep(38.0, 58.0, l));           // the sunlit north's polar hood
    c = mix(c, srgb(220., 238., 242.), 0.4 * exp(-pow((l - 46.0) / 2.6, 2.0)));
    c *= 1.0 + 0.05 * sin(radians(l) * 17.0) + 0.05 * (flow - 0.5);
    float cl = smoothstep(0.66, 0.8, fbm3(vec3(p.xy * 7.0, p.z * 44.0) + 13.0, 7)) * (exp(-pow((l - 32.0) / 7.0, 2.0)) + 0.5 * exp(-pow((l + 36.0) / 4.0, 2.0)));
    c = mix(c, vec3(0.86, 0.93, 0.93), clamp(cl, 0.0, 0.8));
    c = mix(c, c * 0.86, blob(n, 30.0, 28.0, 3.2, 1.7, 0.0, 0.4));           // the 2006 dark spot
    o_albedo = vec4(sqrt(max(c * 0.80, 0.0)), 1.0);
    o_height = vec2(0.0);
}
"""

NEPTUNE = """
vec3 wind(vec3 p) {
    float u = -1.2 + 2.6 * p.z * p.z;
    float lat = degrees(asin(clamp(p.z, -1.0, 1.0)));
    vec3 v = vec3(-p.y, p.x, 0.0) * u * 0.009 + cross(p, vnd(p * 14.0 + 2.0).yzw) * 0.0008 + cross(p, vnd(p * 34.0).yzw) * 0.0003;
    v += vortex(p, 0.0, -22.0, 15.0, 7.0, 1.0) * 0.010 + vortex(p, 70.0, -54.0, 5.0, 2.6, 1.0) * 0.005;
    return v;
}
void world(vec3 n, vec3 p) {
    float lat = degrees(asin(clamp(p.z, -1.0, 1.0)));
    float flow = fbm3(vec3(p.xy * 6.0, p.z * 40.0), u_octaves);
    float l = lat + (flow - 0.5) * 4.0;
    vec3 c = srgb(120., 170., 214.);
    c = mix(c, srgb(104., 154., 204.), smoothstep(-44.0, -52.0, l) * smoothstep(-70.0, -62.0, l));
    c = mix(c, srgb(134., 182., 220.), smoothstep(-68.0, -76.0, l));
    c = mix(c, srgb(132., 180., 220.), exp(-pow((l - 6.0) / 16.0, 2.0)));
    c = mix(c, srgb(108., 158., 206.), smoothstep(34.0, 52.0, l));
    c *= 0.93 + 0.14 * flow;
    // Voyager's Great Dark Spot and the Small one, as in 1989, with their bright companions.
    vec3 w = n + wobble(n, 9.0, 4) * 0.03;
    c = mix(c, srgb(70., 112., 168.), 0.85 * blob(w, 0.0, -22.0, 13.0, 6.0, -4.0, 0.22));
    c = mix(c, srgb(78., 120., 174.), 0.8 * blob(w, 70.0, -54.0, 4.2, 2.2, 0.0, 0.3));
    // Methane-ice cirrus: thin white streaks tens of km above the deck, long along the wind.
    vec3 s = vec3(p.xy * 10.0, p.z * 90.0);
    float streaks = smoothstep(0.56, 0.74, fbm3(s + wobble(n, 6.0, 3) * 2.0, max(u_octaves, 6)));
    float where = 1.1 * exp(-pow((l + 32.0) / 5.0, 2.0)) * smoothstep(0.38, 0.6, fbm3(n * 2.6 + 4.0, 3))
                + 0.8 * exp(-pow((l - 29.0) / 5.0, 2.0)) * smoothstep(0.42, 0.62, fbm3(n * 2.9 + 14.0, 3))
                + 1.6 * blob(w, 3.0, -30.5, 13.0, 1.6, 3.0, 0.7) + 1.2 * blob(w, 40.0, -41.5, 4.0, 1.4, 5.0, 0.6)  // the Scooter
                + 1.0 * blob(w, 70.0, -54.0, 1.6, 0.8, 0.0, 0.5) + 0.25 * exp(-pow((l + 70.0) / 3.0, 2.0));
    float cl = clamp(streaks * where + 0.3 * where * where * streaks, 0.0, 0.92);
    c = mix(c, vec3(0.88, 0.93, 0.97), cl);
    o_albedo = vec4(sqrt(max(c * 0.80, 0.0)), 1.0);
    o_height = vec2(0.0016 * cl, 0.0);
}
"""

VENUS = """
vec3 wind(vec3 p) {
    // The cloud tops circle the planet westward in four days and drift towards the poles: the sideways Y.
    float lat = asin(clamp(p.z, -1.0, 1.0));
    vec3 v = -vec3(-p.y, p.x, 0.0) * (0.020 + 0.024 * lat * lat);
    v += (vec3(0.0, 0.0, 1.0) - p * p.z) * sin(lat * 2.0) * 0.0045;
    return v + cross(p, vnd(p * 7.0).yzw) * 0.0016 + cross(p, vnd(p * 19.0).yzw) * 0.0005;
}
void world(vec3 n, vec3 p) {
    float flow = fbm3(vec3(p.xy * 2.2, p.z * 9.0), u_octaves);
    float fine = fbm3(vec3(p.xy * 9.0, p.z * 46.0) + 7.0, max(u_octaves - 1, 4));
    float cells = fbm3(p * 24.0, 5) * smoothstep(0.35, 0.1, abs(n.z));
    float dark = smoothstep(0.30, 0.74, flow + 0.25 * (fine - 0.5) + 0.1 * (cells - 0.2));
    vec3 c = mix(srgb(242., 234., 214.), srgb(232., 217., 184.), dark);  // sulphur's unknown absorber, faint in white light
    c *= 0.95 + 0.08 * fine;
    float lat = degrees(asin(clamp(abs(n.z), 0.0, 1.0)));
    c = mix(c, srgb(250., 244., 226.), 0.6 * smoothstep(48.0, 62.0, lat) * smoothstep(82.0, 72.0, lat));  // the polar collars
    o_albedo = vec4(sqrt(max(c * 0.92, 0.0)), 1.0);
    o_height = vec2(0.0005 * flow, 0.0);
}
"""

# Earth's weather: red the thick cloud, green the high cirrus, blue the low broken cloud (the surface itself is
# drawn in ``solshaders`` from ``geography.earth_maps``).
EARTH = """
const int STORMS = 26;
vec4 storm(int i) {  // lon, lat, radius, strength
    vec3 h = h3(ivec3(i, 77, 13));
    float south = i % 2 == 0 ? -1.0 : 1.0;
    float lat = south * (38.0 + 24.0 * h.y);
    float r = 7.0 + 8.0 * h.z;
    if (i >= STORMS - 4) { lat = south * (12.0 + 8.0 * h.y); r = 3.6 + 1.6 * h.z; }  // tropical cyclones
    return vec4(h.x * 360.0, lat, r, south);
}
vec3 wind(vec3 p) {
    float lat = degrees(asin(clamp(p.z, -1.0, 1.0)));
    float jet = 1.1 * exp(-pow((abs(lat) - 42.0) / 13.0, 2.0)) - 0.55 * exp(-pow(lat / 17.0, 2.0));
    vec3 v = vec3(-p.y, p.x, 0.0) * jet * 0.0065;
    v += cross(p, vnd(p * 4.6 + 2.0).yzw) * 0.0044 + cross(p, vnd(p * 11.0 + 5.0).yzw) * 0.0013 + cross(p, vnd(p * 29.0).yzw) * 0.0004;
    for (int i = 0; i < STORMS; i++) {
        vec4 s = storm(i);
        v += vortex(p, s.x, s.y, s.z, s.z, s.w) * (i >= STORMS - 4 ? 0.016 : 0.013);
    }
    return v;
}
void world(vec3 n, vec3 p) {
    float lat = degrees(asin(clamp(n.z, -1.0, 1.0)));
    float alat = abs(lat);
    float moist = 0.14 + 0.24 * exp(-pow((lat - 6.0) / 7.0, 2.0)) - 0.12 * exp(-pow((alat - 23.0) / 9.0, 2.0))
                + 0.25 * exp(-pow((alat - 52.0) / 15.0, 2.0)) + 0.05 * smoothstep(60.0, 80.0, alat);
    float sweep = fbm3(p * 3.4 + 4.0, u_octaves);
    float mid = fbm3(p * 9.0 + 14.0, u_octaves);
    float puff = fbm3(n * 46.0 + p * 6.0, max(u_octaves - 2, 4));
    float spin = 0.0, eye = 0.0;
    for (int i = 0; i < STORMS; i++) {
        vec4 s = storm(i);
        vec2 q = local(n, s.x, s.y) / s.z;
        float r = length(q);
        if (r > 2.2) continue;
        // Spiral arms winding in: log-spiral bands, thicker towards the middle.
        float arm = 0.5 + 0.5 * cos(atan(q.y, q.x) * (i >= STORMS - 4 ? 2.0 : 1.0) - s.w * 3.4 * log(max(r, 0.05)) + s.x);
        spin += (i >= STORMS - 4 ? 0.5 : 0.30) * exp(-r * r * 1.3) * (0.35 + 0.9 * arm);
        if (i >= STORMS - 4) eye = max(eye, smoothstep(0.11, 0.05, r));
    }
    float x = 0.62 * sweep + 0.38 * mid + moist * 0.55 + spin * 0.42 + 0.16 * (puff - 0.5);
    float thick = smoothstep(0.60, 0.82, x) * (1.0 - eye);
    float cirrus = smoothstep(0.52, 0.80, fbm3(vec3(p.xy * 5.0, p.z * 13.0) + 41.0, u_octaves) + 0.35 * moist) * 0.6;
    // Trade-wind cumulus and marine stratocumulus: fine broken flecks gathered in fields.
    float field = smoothstep(0.46, 0.64, fbm3(p * 5.0 + 60.0, 6) + 0.10 * exp(-pow((alat - 22.0) / 12.0, 2.0)));
    float low = field * smoothstep(0.42, 0.80, fbm3(n * 110.0 + p * 20.0, max(u_octaves - 3, 4)) + 0.3 * (fbm3(p * 24.0, 5) - 0.4)) * 0.55;
    o_albedo = vec4(thick, cirrus, low, 1.0);
    o_height = vec2(0.0016 * thick * (0.5 + puff), 0.0);
}
"""

WORLDS = {"mercury": MERCURY, "venus": VENUS, "earth": EARTH, "mars": MARS, "jupiter": JUPITER, "saturn": SATURN,
          "uranus": URANUS, "neptune": NEPTUNE, "pluto": PLUTO}
FLOWING = ("venus", "earth", "jupiter", "saturn", "uranus", "neptune")
#: The relief's strength in the normal map: craters as they are, cloud tops a little stronger.
RELIEFS = {"mercury": 1.0, "mars": 1.0, "pluto": 0.9, "jupiter": 1.6, "saturn": 1.0, "neptune": 1.6, "venus": 1.0,
           "uranus": 0.0, "earth": 1.6}


def bake_fs(body_id: str) -> str:
    main = FLOW_MAIN.replace("__STEPS__", str(FLOW_STEPS)) if body_id in FLOWING else ROCK_MAIN
    return "#version 330 core\n" + bake.BAKE_NOISE + bake.OCTA + COMMON + WORLDS[body_id] + main


class SolAtlas(PlanetAtlas):
    """The real planets' maps: one bake program per world, compiled when it is first seen."""

    def __init__(self, ctx: moderngl.Context, bakery: bake.Bakery, quality: str) -> None:
        super().__init__(ctx, bakery, quality, programs=False)
        self.grad_prog = ctx.program(vertex_shader=bake.BAKE_VS, fragment_shader=PLANET_GRAD_FS)
        self.vaos = {self.grad_prog: ctx.vertex_array(self.grad_prog, [])}
        self.world_progs: dict[str, Any] = {}

    def world(self, body_id: str, px_radius: float) -> PlanetMaps:
        """The best maps so far of a real planet drawn ``px_radius`` pixels in radius (a small set is baked on
        the spot the first time; sharper ones follow in the background)."""
        entry = self.entries.get(body_id)  # type: ignore[call-overload]
        want = wanted_size(px_radius, self.quality, self.bakery.integrated)
        if entry is None:
            holder: list[PlanetMaps] = []
            self.bakery.run_now(self._bake_world(body_id, 256, holder))
            entry = self._install(body_id, holder[0])  # type: ignore[arg-type]
        else:
            self.entries.move_to_end(body_id)  # type: ignore[arg-type]
        key = ("sol", body_id)
        if want > entry.size and not self.bakery.busy(key):
            self.bakery.add(key, self._sharpen(body_id, min(want, entry.size * 4)))
        return entry

    def _sharpen(self, body_id: str, size: int) -> Iterator[float]:
        holder: list[PlanetMaps] = []
        yield from self._bake_world(body_id, size, holder)
        self._install(body_id, holder[0])  # type: ignore[arg-type]

    def _bake_world(self, body_id: str, size: int, out: list) -> Iterator[float]:
        from starbound_remastered.gfx.renderer import set_uniform

        ctx = self.ctx
        p = self.world_progs.get(body_id)
        if p is None:
            p = self.world_progs[body_id] = ctx.program(vertex_shader=bake.BAKE_VS, fragment_shader=bake_fs(body_id))
            self.vaos[p] = ctx.vertex_array(p, [])
        albedo = ctx.texture((size, size), 4)
        height = ctx.texture((size, size), 2, dtype="f4")
        grad = ctx.texture((size, size), 4)
        height.filter = (moderngl.LINEAR, moderngl.LINEAR)
        height.repeat_x = height.repeat_y = False
        fbo = ctx.framebuffer(color_attachments=[albedo, height])
        gfbo = ctx.framebuffer(color_attachments=[grad])
        octaves = octaves_for(size)
        weight = 90.0 if body_id in FLOWING else 40.0
        try:
            ctx.disable(moderngl.BLEND | moderngl.DEPTH_TEST | moderngl.CULL_FACE)
            for vp in bake.tiles(size):
                set_uniform(p, "u_size", float(size))
                set_uniform(p, "u_octaves", octaves)
                fbo.use()
                ctx.viewport = vp
                self.vaos[p].render(moderngl.TRIANGLES, vertices=3)
                yield vp[2] * vp[3] * weight
            for vp in bake.tiles(size):
                g = self.grad_prog
                height.use(15)
                set_uniform(g, "u_height", 15)
                set_uniform(g, "u_size", float(size))
                set_uniform(g, "u_relief", RELIEFS[body_id])
                gfbo.use()
                ctx.viewport = vp
                self.vaos[g].render(moderngl.TRIANGLES, vertices=3)
                yield vp[2] * vp[3] * 0.6
            for tex in (albedo, grad):
                tex.repeat_x = tex.repeat_y = False
                tex.build_mipmaps()
                tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
                tex.anisotropy = 8.0
            self.baked += 1
            out.append(PlanetMaps(size, albedo, grad, None, maps_bytes(size, False)))
        finally:
            fbo.release()
            gfbo.release()
            height.release()
            if not out:
                albedo.release()
                grad.release()
        yield 0.0

    def release(self) -> None:
        super().release()
        for prog in self.world_progs.values():
            prog.release()
        self.world_progs = {}


__all__ = ["SolAtlas", "WORLDS", "bake_fs", "FLOW_STEPS"]
