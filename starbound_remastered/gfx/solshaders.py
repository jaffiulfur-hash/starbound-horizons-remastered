"""GLSL for the real Solar System's bodies (``gfx.solar``).

One full-screen (or scissored) pass per body ray-traces it: the exact ellipsoid of its IAU radii (no mesh
facets at any distance, from a dot to a horizon seen from 6 m up), its atmosphere by single scattering,
and its rings, and writes the true depth so the ship and the other bodies sort against it.

**Precision.** Everything the shader solves is relative: the eye's offset from the body's centre is
computed on the CPU in float64 and passed in the body's own scaled frame (the ellipsoid becomes the unit
sphere), and the ray is solved through its closest approach to the centre, never by subtracting squares
of large numbers, so a disc is exact to float32's 1e-7 of its distance and a surface 6 m away to a
centimetre.

**Light** is in the renderer's sunlit units: ``u_sun`` is the solar irradiance at the body (``E``; a white
Lambertian surface facing the Sun shows ``E / π``), already divided by the square of its distance from the
Sun in AU.

**Atmospheres** (Nishita-style single scattering): Rayleigh and Mie extinction with exponential profiles,
``ATMO_STEPS`` samples along the view ray, and the optical depth towards the Sun from each sample by the
Chapman grazing-incidence approximation of Schüler (GPU Pro 3, 2012), so the light reddens at the
terminator and the planet shadows its own air.

**Surfaces** are procedural from the 3D noise texture at octaves set by each pixel's footprint, over
the large features of ``sim.sol.geography`` (Earth's land map; feature lists elsewhere). Airless rock uses
a Lommel-Seeliger and Lambert mix (the Moon's flat full disc), Earth's ocean a GGX sun glint with Schlick
Fresnel. Craters are cellular: bowl, rim and ejecta change the normal and the albedo.
"""

from starbound_remastered.gfx.shaders import NOISE_TEX, OUTPOST_LIGHTS

MAX_FEATURES = 26
MAX_OCCLUDERS = 4
ATMO_STEPS = 12
#: Samples along the view ray by the atmospheric-scattering setting (``DisplayConfig.atmosphere``).
ATMO_STEPS_BY_LEVEL = {"low": 8, "medium": 10, "high": ATMO_STEPS, "ultra": 20}

BODY_VS = """
#version 330 core
in vec2 in_pos;
out vec2 v_ndc;
void main() {
    v_ndc = in_pos;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

BODY_FS = """
#version 330 core
in vec2 v_ndc;
layout(location = 0) out vec4 f_color;

uniform mat4 u_vp;
uniform vec3 u_eye;            // camera, relative to the render origin (the ship)
uniform vec3 u_right, u_up, u_forward;
uniform vec2 u_tan;            // tan(half fov) * aspect, tan(half fov)
uniform int u_reversed;        // reversed-Z depth
uniform float u_depth_scale;   // scaled space without reversed-Z: distances shrink by this

uniform mat3 u_to_body;        // render -> body-fixed axes
uniform vec3 u_o;              // eye - centre, body-fixed, divided by the radii (unit-sphere frame)
uniform vec3 u_radii;          // a, a, c (metres)
uniform vec3 u_sun_dir;        // body-fixed unit vector towards the Sun from the centre
uniform float u_sun_ang;       // the Sun's angular radius seen from the body
uniform vec3 u_sun;            // irradiance at the body (colour included)
uniform int u_material;        // 0 rock, 1 earth, 2 venus, 3 mars, 4 gas giant, 5 ice giant, 6 pluto, 7 galaxy world
uniform int u_maps;             // 1: the world's baked maps are bound (``gfx.solmaps``)
uniform float u_polar_light;   // the aurora's radiance
uniform float u_flash;         // lightning's radiance on the night side
uniform float u_albedo;
uniform vec3 u_tint;
uniform float u_time;          // seconds, for clouds and storms
uniform float u_px;            // pixels per radian
uniform float u_opacity;       // fades a disc in from its point (small discs)

// Atmosphere
uniform int u_has_air;
uniform float u_air_top;       // shell radius over the equatorial radius
uniform vec3 u_rayleigh;       // 1/m at the reference level
uniform float u_mie;
uniform vec3 u_mie_color;
uniform float u_h_r, u_h_m;    // scale heights (m)
uniform float u_mie_g;
uniform float u_surface_offset; // the visible surface above the reference level (Venus's cloud tops), m

// Rings
uniform int u_has_rings;
uniform vec2 u_ring_span;      // inner, outer radius (m)
uniform sampler2D u_ring_tex;  // x: radius across the span; r optical depth (x4), g brightness
uniform vec3 u_ring_color;
uniform float u_ring_blur;     // m on the planet per pixel: the ring shadows' filter

// Features (Moon, Mars, Mercury, Pluto) and Earth's map
uniform int u_features;
uniform vec4 u_feat_a[__MAX_FEATURES__];  // xyz direction, w cos(radius)
uniform vec2 u_feat_b[__MAX_FEATURES__];  // x albedo change, y kind
uniform sampler2D u_earth;     // R land, G dryness, B mountains, A lights (equirectangular)
uniform float u_city;          // night lights' radiance

// A galaxy world's baked maps (``gfx.planetmaps``, octahedral, +Y on the pole): the galaxy view's own.
uniform sampler2D u_gmap;      // rgb: sqrt(albedo), a: roughness
uniform sampler2D u_ggrad;     // xyz: relief gradient (map space) * 0.5 + 0.5, a: lava glow
uniform sampler2D u_gcloud;
uniform float u_gsize;
uniform int u_gclouds;
uniform float u_glava;         // lava's radiance (after exposure)
uniform float u_glights;       // a galaxy world's outposts at night: their radiance (0: none)
uniform float u_glights_seed;

// Shadows cast on this body by others: xyz centre relative to this body's centre (body-fixed, m), w radius
uniform int u_occluders;
uniform vec4 u_occ[__MAX_OCCLUDERS__];

__NOISE__
__OCTA__

const float PI = 3.14159265359;

float hash13(vec3 p) {
    p = fract(p * 0.1031);
    p += dot(p, p.zyx + 31.32);
    return fract((p.x + p.y) * p.z);
}
vec3 hash33(vec3 p) {
    p = vec3(dot(p, vec3(127.1, 311.7, 74.7)), dot(p, vec3(269.5, 183.3, 246.1)), dot(p, vec3(113.5, 271.9, 124.6)));
    return fract(sin(p) * 43758.5453123);
}

float ofbm(vec3 p, int octaves) {
    float a = 0.5, s = 0.0;
    for (int i = 0; i < 10; i++) {
        if (i >= octaves) break;
        s += a * vnoise(p);
        p = p * 2.07 + vec3(1.7, 9.2, 3.1);
        a *= 0.5;
    }
    return s;
}

// Ray against the unit sphere of radius r in the scaled frame, through its closest approach (see above).
bool sphere(vec3 o, vec3 d, float r, out float t0, out float t1) {
    float dd = dot(d, d);
    float tc = -dot(o, d) / dd;
    vec3 q = o + tc * d;
    float h2 = dot(q, q);
    if (h2 > r * r) return false;
    float half_len = sqrt((r * r - h2) / dd);
    t0 = tc - half_len;
    t1 = tc + half_len;
    return t1 > 0.0;
}

float chapman(float X, float h, float coschi) {
    // Optical depth (in units of H x reference density) from scaled height h = alt/H with X = R/H.
    float c = sqrt(X + h);
    if (coschi >= 0.0) return c / (c * coschi + 1.0) * exp(-h);
    float x0 = sqrt(max(1.0 - coschi * coschi, 0.0)) * (X + h);
    float c0 = sqrt(x0);
    return min(2.0 * c0 * exp(min(X - x0, 60.0)) - c / (1.0 - c * coschi) * exp(-h), 1e6);
}

vec3 sun_extinction(float alt, float coschi) {
    float R = u_radii.x;
    float tr = chapman(R / u_h_r, max(alt, 0.0) / u_h_r, coschi) * u_h_r;
    float tm = chapman(R / u_h_m, max(alt, 0.0) / u_h_m, coschi) * u_h_m;
    return exp(-(u_rayleigh * tr + 1.1 * u_mie * tm));
}

float shadow_of_others(vec3 p) {
    float lit = 1.0;
    for (int i = 0; i < __MAX_OCCLUDERS__; i++) {
        if (i >= u_occluders) break;
        vec3 to = u_occ[i].xyz - p;
        float d = length(to);
        float along = dot(to / d, u_sun_dir);
        if (along <= 0.0) continue;
        float sep = acos(clamp(along, -1.0, 1.0));
        float ang = asin(clamp(u_occ[i].w / d, 0.0, 1.0));
        float covered = 1.0 - smoothstep(abs(ang - u_sun_ang), ang + u_sun_ang, sep);
        float full = ang >= u_sun_ang ? 1.0 : (ang * ang) / (u_sun_ang * u_sun_ang);
        lit = min(lit, 1.0 - covered * full);
    }
    return lit;
}

// Rings ------------------------------------------------------------------------------------------------
vec2 ring_at(float r, float width) {
    float x = (r - u_ring_span.x) / (u_ring_span.y - u_ring_span.x);
    if (x < 0.0 || x > 1.0) return vec2(0.0);
    float lod = log2(max(width / (u_ring_span.y - u_ring_span.x) * float(textureSize(u_ring_tex, 0).x), 1.0));
    vec4 s = textureLod(u_ring_tex, vec2(x, 0.5), lod);
    return vec2(s.r * 4.0, s.g);
}
float ring_shadow(vec3 p_body) {
    // Sunlight through the ring plane (z = 0 in the body frame) on the way to p.
    if (u_has_rings == 0 || abs(u_sun_dir.z) < 1e-4) return 1.0;
    float t = -p_body.z / u_sun_dir.z;
    if (t <= 0.0) return 1.0;
    vec3 q = p_body + u_sun_dir * t;
    vec2 ring = ring_at(length(q.xy), length(q) * u_sun_ang * 2.0 + u_ring_blur);
    return exp(-ring.x / abs(u_sun_dir.z));
}

// Craters and features ----------------------------------------------------------------------------------
// Cellular craters at one scale: returns (albedo change, height gradient along x, y, z).
vec4 craters(vec3 p, float cell, float density) {
    vec3 q = p / cell;
    vec3 base = floor(q);
    vec4 acc = vec4(0.0);
    for (int i = 0; i < 8; i++) {
        vec3 c = base + vec3(float(i & 1), float((i >> 1) & 1), float((i >> 2) & 1));
        float h = hash13(c + 1.0);
        if (h > density) continue;
        vec3 centre = c + hash33(c + 7.3) * 0.8 + 0.1;
        vec3 rel = q - centre;
        float radius = 0.18 + 0.32 * hash13(c + 3.1);
        float r = length(rel) / radius;
        if (r > 2.2) continue;
        vec3 dir = rel / max(length(rel), 1e-6);
        // Bowl, raised rim, ejecta: a radial height profile and its slope.
        float slope = r < 1.0 ? 1.6 * r : (r < 1.25 ? -3.0 * (r - 1.0) / 0.25 + 1.6 : -0.3 * exp(-(r - 1.25) * 3.0));
        float young = step(0.82, hash13(c + 9.7));
        float alb = r < 1.0 ? -0.08 : (r < 1.25 ? 0.12 : 0.08 * young * exp(-(r - 1.25) * 1.5));
        acc += vec4(alb, dir * slope / radius);
    }
    return acc;
}

float feature_albedo(vec3 n, out float rays) {
    float a = 0.0;
    rays = 0.0;
    for (int i = 0; i < __MAX_FEATURES__; i++) {
        if (i >= u_features) break;
        vec4 f = u_feat_a[i];
        float c = dot(n, f.xyz);
        float edge = 1.0 - f.w;
        float x = (c - f.w) / max(edge, 1e-6);   // >0 inside
        float kind = u_feat_b[i].y;
        if (kind < 0.5) {
            a += u_feat_b[i].x * smoothstep(-0.25, 0.35, x + 0.12 * (vnoise(n * 40.0 + float(i)) - 0.5));
        } else if (kind < 1.5) {
            // Young crater: bright floor and rays out to ~12 radii.
            float ang = acos(clamp(c, -1.0, 1.0));
            float rad = acos(clamp(f.w, -1.0, 1.0));
            float core = smoothstep(1.3, 0.8, ang / rad);
            vec3 t1 = normalize(cross(f.xyz, abs(f.z) < 0.9 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0)));
            vec3 t2 = cross(f.xyz, t1);
            float az = atan(dot(n, t2), dot(n, t1));
            float streak = pow(vnoise(vec3(az * 9.0, float(i), 0.0)), 3.0);
            float reach = exp(-max(ang / rad - 1.0, 0.0) / 9.0) * step(ang / rad, 14.0);
            a += u_feat_b[i].x * core;
            rays += u_feat_b[i].x * 0.5 * streak * reach * (1.0 - core);
        } else if (kind < 2.5) {
            a += u_feat_b[i].x * smoothstep(-0.05, 0.1, x);
        } else {
            a += u_feat_b[i].x * smoothstep(-0.4, 0.6, x);
        }
    }
    return a;
}

// Earth -------------------------------------------------------------------------------------------------
vec2 lonlat(vec3 n) {
    return vec2(atan(n.y, n.x), asin(clamp(n.z, -1.0, 1.0)));
}
vec4 earth_map(vec3 n, float footprint) {
    // An explicit level: the hardware's own, from neighbouring pixels that miss the disc, was not a number
    // along the limb (black dashes) and jumped at the date line.
    vec2 ll = lonlat(n);
    float lod = log2(max(1.0, footprint * float(textureSize(u_earth, 0).x) / (2.0 * PI * u_radii.x)));
    return textureLod(u_earth, vec2(ll.x / (2.0 * PI) + 0.5, 0.5 - ll.y / PI), lod);
}
// The weather (``gfx.solmaps``): x thick cloud, y cirrus, z low broken cloud. It drifts slowly round.
vec3 weather(vec3 n, float footprint) {
    float w = u_time * 2.0e-6;
    vec3 m = vec3(n.x * cos(w) - n.y * sin(w), n.x * sin(w) + n.y * cos(w), n.z);
    float lod = log2(max(1.0, footprint * u_gsize / (PI * u_radii.x)));
    vec3 c = textureLod(u_gmap, octa_encode(vec3(m.x, m.z, -m.y)), lod).rgb;
    float near = smoothstep(9000.0, 1500.0, footprint);
    if (near > 0.0) {  // finer than the map: ragged edges and cumulus
        float f = ofbm(m * 700.0, 6) - 0.48;
        c = clamp(c + near * f * vec3(0.9, 0.45, 1.3) * smoothstep(0.0, 0.25, c) * (1.2 - c), 0.0, 1.0);
    }
    return c;
}
float cover(vec3 c) { return clamp(1.0 - (1.0 - 0.96 * c.x) * (1.0 - 0.45 * c.y) * (1.0 - 0.8 * c.z), 0.0, 1.0); }

// Lightning under the night side's clouds: a few cells at a time, flickering.
float lightning(vec3 n, float scale) {
    vec3 c = floor(n * scale);
    float beat = floor(u_time * 7.0);
    float seed = hash13(c + 0.37);
    float on = step(0.9965, hash13(c + vec3(mod(beat, 977.0), seed * 91.0, 3.0)));
    vec3 f = fract(n * scale) - 0.5;
    return on * exp(-dot(f, f) * 14.0);
}

// The auroral oval round a planet's magnetic pole (``pole``, body-fixed), curtains that fold and drift.
float oval(vec3 n, vec3 pole) {
    float c = dot(n, pole);
    vec3 a = normalize(cross(pole, vec3(0.0, 1.0, 0.0)));
    float az = atan(dot(n, cross(pole, a)), dot(n, a));
    float colat = degrees(acos(clamp(abs(c), 0.0, 1.0)));
    float fold = 2.4 * (vnoise(vec3(cos(az), sin(az), 0.0) * 5.0 + u_time * 0.004) - 0.5)
               + 1.0 * (vnoise(vec3(cos(az), sin(az), 0.3) * 23.0 - u_time * 0.02) - 0.5);
    float d = colat - 21.0 - fold;
    float curtain = exp(-d * d * (d < 0.0 ? 3.0 : 0.55));
    float ray = 0.35 + 0.9 * vnoise(vec3(cos(az), sin(az), 0.0) * 150.0 + vec3(u_time * 0.05));
    float patches = smoothstep(0.25, 0.7, vnoise(vec3(cos(az), sin(az), 2.0) * 3.0 + u_time * 0.002));
    return curtain * ray * patches;
}
vec3 aurora(vec3 n) {
    // Green oxygen light low in the curtain and red at its top, on the night side.
    float night = smoothstep(0.02, -0.18, dot(n, u_sun_dir));
    if (night <= 0.0 || abs(n.z) < 0.6) return vec3(0.0);
    float o = oval(n, vec3(0.16 * cos(-1.26), 0.16 * sin(-1.26), 0.987));
    return night * o * u_polar_light * (u_material == 1 ? vec3(0.22, 1.0, 0.42) : vec3(0.75, 0.45, 1.0));
}

void main() {
    vec3 dir = normalize(u_forward + u_right * v_ndc.x * u_tan.x + u_up * v_ndc.y * u_tan.y);
    vec3 db = u_to_body * dir;                  // body-fixed, unit length
    vec3 ds = db / u_radii;                     // scaled frame
    vec3 o = u_o;
    float shell = u_has_air == 1 ? u_air_top : 1.0;
    float bound = max(shell, u_has_rings == 1 ? u_ring_span.y / u_radii.x * 1.02 : 1.0);
    float b0, b1;
    if (!sphere(o, ds, bound, b0, b1)) discard;

    float surf_r = 1.0 + u_surface_offset / u_radii.x;
    float t0, t1;
    bool hit = sphere(o, ds, surf_r, t0, t1) && t0 > 0.0;
    float t_surface = hit ? t0 : 1e30;

    // The pixel's footprint on the surface sets the detail.
    float footprint = max(t_surface < 1e29 ? t_surface : length(o) * u_radii.x, 1.0) / u_px;

    vec3 colour = vec3(0.0);
    float alpha = 0.0;
    float depth_t = -1.0;

    if (hit) {
        vec3 ps = o + ds * t_surface;           // on the (offset) unit sphere
        vec3 pb = ps * u_radii;                 // metres
        vec3 n = normalize(ps / u_radii);       // ellipsoid normal
        vec3 sph = normalize(ps);               // for maps
        vec3 L = u_sun_dir;
        vec3 V = -db;
        float lat = asin(clamp(n.z, -1.0, 1.0));
        float lit = shadow_of_others(pb) * ring_shadow(pb);
        float cos_i = dot(n, L);
        float cos_e = max(dot(n, V), 1e-4);
        int oct = int(clamp(log2(u_radii.x * 0.35 / (footprint * 2.0)), 1.0, 10.0));
        vec3 albedo = u_tint * u_albedo;
        vec3 radiance = vec3(0.0);
        vec3 sunlight = u_sun * lit;
        if (u_has_air == 1) sunlight *= sun_extinction(u_surface_offset, cos_i);

        if (u_maps == 1 && u_material != 1) {
            // A real planet from its baked maps (body z is the map's +Y).
            float lod = log2(max(1.0, footprint * u_gsize / (PI * u_radii.x)));
            vec2 uv = octa_encode(vec3(sph.x, sph.z, -sph.y));
            vec4 A = textureLod(u_gmap, uv, lod);
            vec3 g = textureLod(u_ggrad, uv, lod).xyz * 2.0 - 1.0;
            vec3 slope = vec3(g.x, -g.z, g.y);
            bool rock = u_material == 0 || u_material == 6 || u_material == 3;
            albedo = A.rgb * A.rgb;
            // Closer than the map can show: grain (rock), or wisps drawn out along the wind (clouds).
            float near = smoothstep(1.6, 0.4, footprint * u_gsize / (PI * u_radii.x));
            if (near > 0.0) {
                float f = u_gsize * 0.2;
                float grain = rock ? ofbm(sph * f, clamp(oct - 5, 2, 7)) : ofbm(sph * vec3(f * 0.5, f * 0.5, f * 1.6), 5);
                albedo *= 1.0 + near * (rock ? 0.5 : 0.22) * (grain - 0.48);
                if (rock) {
                    vec4 cr = craters(sph * f * 0.5, 1.0, 0.45) * (u_material == 3 ? 0.4 : 1.0);
                    albedo *= clamp(1.0 + near * cr.x * 0.5, 0.4, 1.6);
                    slope += near * (cr.yzw - n * dot(cr.yzw, n)) * 0.07;
                }
            }
            vec3 nn = normalize(n - slope);
            nn = normalize(mix(n, nn, smoothstep(-0.16, 0.05, cos_i)));
            float ci = max(dot(nn, L), 0.0);
            if (u_material == 0 || u_material == 6) {
                float ls = ci / (ci + cos_e);
                radiance = albedo * sunlight * mix(ls * 0.5, ci / PI, u_material == 6 ? 0.7 : 0.3) * 1.15;
            } else if (u_material == 3) {
                float cl = A.a * smoothstep(-0.05, 0.25, cos_i);
                radiance = albedo * sunlight * ci / PI;
                radiance = mix(radiance, vec3(0.62, 0.60, 0.60) * sunlight * max(cos_i, 0.0) / PI, cl * 0.6);
            } else {
                // Cloud decks: soft at the terminator, darker towards the limb (Minnaert).
                float soft = max(ci, 0.0) * 0.92 + 0.08 * max(cos_i + 0.12, 0.0);
                radiance = albedo * sunlight * soft / PI * pow(cos_e, u_material == 2 ? 0.05 : 0.18);
                if (u_flash > 0.0) radiance += vec3(0.8, 0.88, 1.0) * u_flash * lightning(sph, 60.0) * smoothstep(0.0, -0.15, cos_i);
            }
        } else if (u_material == 0 || u_material == 6) {
            // Airless rock (or Pluto's ices): features, craters at three scales, regolith grain.
            float rays;
            float feat = feature_albedo(sph, rays);
            vec4 c1 = craters(sph * 6.0, 1.0, 0.3);
            vec4 c2 = oct > 3 ? craters(sph * 40.0, 1.0, 0.6) : vec4(0.0);
            vec4 c3 = oct > 6 ? craters(sph * 300.0, 1.0, 0.65) : vec4(0.0);
            vec4 c4 = oct > 8 ? craters(sph * 2400.0, 1.0, 0.7) : vec4(0.0);
            float maria = clamp(-feat, 0.0, 1.0);
            float a = 1.0 + feat + rays + (c1.x * 0.5 + c2.x * 0.7 + c3.x * 0.6 + c4.x * 0.5) * (1.0 - 0.6 * maria);
            a *= 0.88 + 0.24 * ofbm(sph * 18.0, oct);
            albedo *= clamp(a, 0.15, 2.5);
            vec3 grad = c1.yzw * 0.02 + c2.yzw * 0.004 + c3.yzw * 0.0006 + c4.yzw * 0.00008;
            vec3 bump = grad - n * dot(grad, n);
            vec3 nn = normalize(n - bump * (1.0 - 0.7 * maria) * 6.0);
            float ci = dot(nn, L);
            float ls = max(ci, 0.0) / (max(ci, 0.0) + cos_e);
            float lambert = max(ci, 0.0) / PI;
            radiance = albedo * sunlight * mix(ls * 0.5, lambert, u_material == 6 ? 0.7 : 0.25) * 1.15;
        } else if (u_material == 7) {
            // A galaxy world: its maps, as the galaxy view draws it (body z is the map's +Y).
            vec3 md = vec3(sph.x, sph.z, -sph.y);
            float lod = log2(max(1.0, footprint * u_gsize / (PI * u_radii.x)));
            vec2 uv = octa_encode(md);
            vec4 A = textureLod(u_gmap, uv, lod);
            vec4 Gm = textureLod(u_ggrad, uv, lod);
            vec3 alb = A.rgb * A.rgb;
            float rgh = A.a;
            vec3 g = Gm.xyz * 2.0 - 1.0;
            vec3 nn = normalize(n - vec3(g.x, -g.z, g.y));
            nn = normalize(mix(n, nn, smoothstep(-0.12, 0.08, cos_i)));
            float ci = max(dot(nn, L), 0.0);
            radiance = alb * sunlight * ci / PI;
            if (rgh < 0.3 && cos_i > 0.0) {
                // Open water: a GGX glint, Schlick Fresnel.
                vec3 H = normalize(L + V);
                float nh = max(dot(n, H), 0.0);
                float a2 = 0.02;
                float dd = nh * nh * (a2 - 1.0) + 1.0;
                float D = a2 / (PI * dd * dd);
                float F = 0.02 + 0.98 * pow(1.0 - max(dot(H, V), 0.0), 5.0);
                radiance += sunlight * D * F * cos_i / (4.0 * cos_e + 1e-3) * (0.3 - rgh) / 0.3;
            }
            float gcover = 0.0;
            if (u_gclouds == 1) {
                float w = u_time * 1.5e-5;
                vec3 dc = vec3(md.x * cos(w) + md.z * sin(w), md.y, -md.x * sin(w) + md.z * cos(w));
                float cl = textureLod(u_gcloud, octa_encode(dc), max(lod - 1.0, 0.0)).r;
                gcover = cl;
                radiance = mix(radiance, vec3(0.78, 0.8, 0.82) * sunlight * max(cos_i, 0.0) / PI, cl * 0.88);
                alb = mix(alb, vec3(0.78, 0.8, 0.82), cl * 0.88);
            }
            radiance += vec3(4.0, 1.1, 0.25) * Gm.a * u_glava;
            if (u_glights > 0.0)
                radiance += vec3(1.0, 0.72, 0.42) * u_glights * smoothstep(0.02, -0.12, cos_i) * step(0.3, rgh)
                            * (1.0 - 0.75 * gcover) * outpost_lights(md, u_glights_seed);
            albedo = alb;
        } else if (u_material == 1) {
            // Earth: land map with fractal coasts, climates, ice, ocean glint, clouds and their shadows, lights.
            vec4 map = earth_map(sph, footprint);
            float coast = map.r + 0.22 * (ofbm(sph * 90.0, min(oct, 8)) - 0.5) + 0.08 * (ofbm(sph * 900.0, max(oct - 3, 1)) - 0.5);
            float land = smoothstep(0.47, 0.53, coast);
            float alat = abs(lat);
            float grain = ofbm(sph * 60.0, oct);
            float warp = ofbm(sph * 7.0 + 3.0, 5) - 0.5;  // breaks the climate fields' smooth outlines
            vec3 forest = vec3(0.045, 0.07, 0.035);
            vec3 grass = vec3(0.12, 0.13, 0.065);
            vec3 desert = vec3(0.42, 0.31, 0.19);
            vec3 tundra = vec3(0.12, 0.11, 0.09);
            vec3 rock = vec3(0.17, 0.15, 0.13);
            vec3 snow = vec3(0.85, 0.88, 0.92);
            float tropic = smoothstep(0.55, 0.15, alat);
            vec3 ground = mix(grass, forest, clamp(tropic * 0.8 + smoothstep(0.6, 0.85, alat) * 0.7 + (grain - 0.5), 0.0, 1.0));
            float dry = map.g + 0.75 * warp + 0.45 * (ofbm(sph * 19.0 + 8.0, 5) - 0.5) + 0.2 * (grain - 0.5);
            ground = mix(ground, mix(desert, desert * vec3(0.8, 0.72, 0.62), smoothstep(0.5, 0.8, grain)),
                         smoothstep(0.32, 0.62, dry));
            ground = mix(ground, tundra, smoothstep(1.0, 1.15, alat));
            ground = mix(ground, rock, smoothstep(0.35, 0.8, map.b + 0.45 * warp + 0.2 * (grain - 0.5)));
            float ice = smoothstep(1.13, 1.2, alat + 0.1 * (grain - 0.5)) + smoothstep(0.65, 0.9, map.b) * smoothstep(0.4, 0.7, alat + 0.3);
            ground = mix(ground, snow, clamp(ice, 0.0, 1.0));
            float sea_ice = smoothstep(1.28, 1.36, alat + 0.12 * (grain - 0.5) + (lat < 0.0 ? 0.12 : 0.0));
            vec3 ocean = vec3(0.008, 0.022, 0.06);
            vec3 surf = mix(ocean, ground, land);
            surf = mix(surf, snow * 0.9, sea_ice * (1.0 - land));
            vec3 sky = weather(sph, footprint);
            float cl = cover(sky);
            // Cloud shadow: the cloud deck (~2 km up) between this point and the Sun.
            vec3 off = (L - n * cos_i) * (2000.0 / max(cos_i, 0.08)) / u_radii.x;
            float cl_shadow = cover(weather(normalize(sph + off), max(footprint, 6000.0)));
            vec3 direct = sunlight * max(cos_i, 0.0) / PI * (1.0 - 0.65 * cl_shadow);
            radiance = surf * direct;
            // Sun glint off open water: GGX, roughness 0.12, Schlick Fresnel (F0 0.02).
            float water = (1.0 - land) * (1.0 - sea_ice);
            if (water > 0.0 && cos_i > 0.0) {
                vec3 H = normalize(L + V);
                float nh = max(dot(n, H), 0.0);
                float a2 = 0.0144 * 0.0144 * 100.0;
                float dd = nh * nh * (a2 - 1.0) + 1.0;
                float D = a2 / (PI * dd * dd);
                float F = 0.02 + 0.98 * pow(1.0 - max(dot(H, V), 0.0), 5.0);
                float G = cos_i * cos_e / mix(cos_i, 1.0, 0.25) / mix(cos_e, 1.0, 0.25);
                radiance += water * sunlight * D * F * G / (4.0 * cos_e) * (1.0 - cl_shadow * 0.8);
            }
            // The clouds' own relief: towers lit on their sunward side.
            float wt = u_time * 2.0e-6;
            vec3 wm = vec3(sph.x * cos(wt) - sph.y * sin(wt), sph.x * sin(wt) + sph.y * cos(wt), sph.z);
            vec3 cg = textureLod(u_ggrad, octa_encode(vec3(wm.x, wm.z, -wm.y)), log2(max(1.0, footprint * u_gsize / (PI * u_radii.x)))).xyz * 2.0 - 1.0;
            cg = vec3(cg.x, -cg.z, cg.y);
            cg = vec3(cg.x * cos(wt) + cg.y * sin(wt), -cg.x * sin(wt) + cg.y * cos(wt), cg.z);
            float ccos = max(dot(normalize(n - cg * step(0.5, u_gsize)), L), 0.0);
            vec3 cloud = vec3(0.77, 0.80, 0.84) * mix(0.75, 1.0, sky.x) * sunlight * mix(max(cos_i, 0.0), ccos, 0.7) / PI + 0.04 * sunlight * max(cos_i + 0.15, 0.0);
            radiance = mix(radiance, cloud, cl);
            // Night: cities, warm sodium and white LED light, through the clouds.
            float night = smoothstep(0.02, -0.12, cos_i);
            float towns = map.a * smoothstep(0.55, 0.85, ofbm(sph * 220.0, 6)) * land;
            towns += map.a * map.a * 0.5 * smoothstep(0.6, 0.95, vnoise(sph * 1400.0)) * land;
            radiance += night * towns * u_city * vec3(1.0, 0.72, 0.42) * (1.0 - 0.75 * cl);
            radiance += vec3(0.75, 0.85, 1.0) * u_flash * lightning(sph, 90.0) * night * smoothstep(0.45, 0.9, sky.x) * smoothstep(0.8, 0.3, abs(sph.z));
            albedo = surf;
        }
        colour = radiance;
        alpha = 1.0;
        depth_t = t_surface;
    }

    // Rings: the plane z = 0 of the body frame.
    vec4 front_ring = vec4(0.0);
    if (u_has_rings == 1 && abs(db.z) > 1e-7) {
        float tr = -(o.z * u_radii.z) / db.z;
        if (tr > 0.0 && tr < t_surface) {
            vec3 q = o * u_radii + db * tr;
            float along = abs(dot(normalize(q.xy), db.xy)) / max(abs(db.z), 0.02);
            vec2 ring = ring_at(length(q.xy), tr / u_px * max(along, 1.0));
            if (ring.x > 0.0) {
                // (A floor under the Sun's height: near equinox the rings still shine by light passed between them.)
                float mu_v = abs(db.z), mu_s = max(abs(u_sun_dir.z), 0.12);
                float a_ring = 1.0 - exp(-ring.x / mu_v);
                // In the planet's shadow?
                vec3 qs = q / u_radii;
                float s0, s1;
                float shade = sphere(qs, u_sun_dir / u_radii, 1.0, s0, s1) && s0 > 0.0 ? 0.0 : 1.0;
                bool lit_side = sign(u_sun_dir.z) == sign(-db.z);
                float refl = (1.0 - exp(-ring.x / max(mu_s, 0.02))) * mu_s / (mu_s + mu_v);
                float trans = ring.x * exp(-ring.x / max(mu_s, 0.02)) * 0.6 + 0.10 * refl;
                vec3 rc = u_ring_color * ring.y * u_sun * shade * (lit_side ? refl : trans) * 0.85
                          * shadow_of_others(q);
                // Nearer than the air: drawn after it, or the planet's haze would lie over the rings.
                float e0, e1;
                bool front = u_has_air == 1 && (!sphere(o, ds, shell, e0, e1) || tr < e0);
                if (front) {
                    front_ring = vec4(rc, a_ring);
                } else {
                    colour = rc + colour * (1.0 - a_ring);
                    alpha = a_ring + alpha * (1.0 - a_ring);
                }
                if (depth_t < 0.0 && a_ring > 0.5) depth_t = tr;
            }
        }
    }

    // Atmosphere: single scattering along the view ray inside the shell, up to the surface.
    if (u_has_air == 1) {
        float a0, a1;
        if (sphere(o, ds, shell, a0, a1)) {
            float start = max(a0, 0.0);
            float stop = min(a1, t_surface);
            if (stop > start) {
                // From inside the air the steps crowd near the eye (spacing grows as the square): a thick
                // atmosphere's light comes from its first few kilometres, which even steps along a path
                // hundreds of km long to the horizon step over. Each sample sees the depth to its midpoint.
                bool inside = a0 < 0.0;
                float len = stop - start;
                vec3 tau = vec3(0.0);
                vec3 sum_r = vec3(0.0), sum_m = vec3(0.0);
                for (int i = 0; i < __ATMO_STEPS__; i++) {
                    float x0 = float(i) / float(__ATMO_STEPS__), x1 = float(i + 1) / float(__ATMO_STEPS__);
                    float xm = 0.5 * (x0 + x1);
                    float seg = inside ? len * (x1 * x1 - x0 * x0) : len * (x1 - x0);
                    float t = start + (inside ? len * xm * xm : len * xm);
                    vec3 ps = o + ds * t;
                    float r = length(ps);
                    float alt = (r - 1.0) * u_radii.x;
                    vec3 up = ps / r;
                    float dr = exp(-alt / u_h_r), dm = exp(-alt / u_h_m);
                    vec3 dtau = (u_rayleigh * dr + 1.1 * u_mie * dm) * seg;
                    vec3 ext = exp(-(tau + 0.5 * dtau)) * sun_extinction(alt, dot(up, u_sun_dir)) * shadow_of_others(ps * u_radii);
                    if (u_has_rings == 1) ext *= ring_shadow(ps * u_radii);
                    tau += dtau;
                    sum_r += dr * ext * seg;
                    sum_m += dm * ext * seg;
                }
                float mu = dot(db, u_sun_dir);
                float pr = 3.0 / (16.0 * PI) * (1.0 + mu * mu);
                float g = u_mie_g;
                float pm = 3.0 / (8.0 * PI) * (1.0 - g * g) * (1.0 + mu * mu) / ((2.0 + g * g) * pow(1.0 + g * g - 2.0 * g * mu, 1.5));
                vec3 inscatter = u_sun * (sum_r * u_rayleigh * pr + sum_m * u_mie * u_mie_color * pm);
                vec3 trans = exp(-tau);
                if (alpha > 0.0) {
                    colour = colour * trans + inscatter;
                } else {
                    float through = dot(trans, vec3(0.2126, 0.7152, 0.0722));
                    colour = inscatter;
                    alpha = 1.0 - through;
                }
            }
        }
    }
    // The aurora: a thin shell of light 110 km up (both of its walls beyond the limb).
    if (u_polar_light > 0.0) {
        float a0, a1;
        if (sphere(o, ds, 1.0 + 1.1e5 / u_radii.x, a0, a1)) {
            float slant = 1.0;
            for (int i = 0; i < 2; i++) {
                float t = i == 0 ? a0 : a1;
                if (t <= 0.0 || t > t_surface) continue;
                vec3 q = normalize(o + ds * t);
                slant = min(1.0 / max(abs(dot(q, db)), 0.08), 9.0);
                colour += aurora(q) * slant;
            }
        }
    }
    colour = front_ring.rgb + colour * (1.0 - front_ring.a);
    alpha = front_ring.a + alpha * (1.0 - front_ring.a);
    if (alpha <= 0.0 && dot(colour, colour) <= 0.0) discard;

    colour *= u_opacity;
    alpha *= u_opacity;
    f_color = vec4(colour, alpha);
    float d = depth_t > 0.0 ? depth_t : -1.0;
    if (d > 0.0) {
        vec4 clip = u_vp * vec4(u_eye + dir * d * u_depth_scale, 1.0);
        float z = clip.z / clip.w;
        gl_FragDepth = u_reversed == 1 ? clamp(z, 0.0, 1.0) : clamp(z * 0.5 + 0.5, 0.0, 1.0);
    } else {
        gl_FragDepth = u_reversed == 1 ? 0.0 : 1.0;
    }
}
"""


def body_fs(atmo_steps: int = ATMO_STEPS) -> str:
    from starbound_remastered.gfx.bake import OCTA

    return (BODY_FS.replace("__NOISE__", NOISE_TEX + OUTPOST_LIGHTS).replace("__OCTA__", OCTA)
            .replace("__MAX_FEATURES__", str(MAX_FEATURES))
            .replace("__MAX_OCCLUDERS__", str(MAX_OCCLUDERS))
            .replace("__ATMO_STEPS__", str(atmo_steps)))
