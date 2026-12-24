"""Shaders for stars and what they send out (``sim.stellar`` has the physics they draw).

* ``STAR_FS``: the photosphere, on the star's sphere. Every class gets the Sun's real detail, scaled by its
  activity: convective granulation (bright cells, dark lanes, evolving), the supergranular network,
  differential rotation, wavelength-dependent limb darkening (the limb is darker and redder), sunspots
  (dark cool umbra, filamentary penumbra, in pairs in the activity belts, growing and decaying), faculae
  (bright near the limb), and flares (two bright ribbons and a white-light flash).
* ``HALO_FS``: what lies outside the limb, on a camera-facing quad behind the star: the chromosphere
  (a thin H-alpha pink layer with spicules), prominences (arches of plasma, eruptive in big flares), the
  corona (K-corona falling off steeply, helmet streamers over the activity belts, polar plumes) and,
  for big flares, a coronal mass ejection front.
* ``PARTICLE_VS/FS``: instanced, stateless particles around a star (positions are functions of time):
  the solar wind along the Parker spiral (protons, electrons, alphas and heavier ions; slow near the
  equator, fast at high latitudes), solar energetic particles released by a flare along its field line,
  photons, and neutrinos (only on the particle scanner, ``u_scanner``). In the normal view the wind and
  light are faint; the scanner colour-codes every kind.
"""

from __future__ import annotations

from starbound_remastered.gfx.shaders import NOISE_TEX

MAX_SPOTS = 10
MAX_PROMS = 4

# Kinds of particle (the instance attribute ``in_kind``), in drawing order.
P_PROTON, P_ELECTRON, P_ION, P_SEP_PROTON, P_SEP_ELECTRON, P_SEP_ION, P_PHOTON, P_NEUTRINO = range(8)
#: Scanner colours (linear rgb), one per kind, for the legend too.
SCANNER_COLORS = {
    P_PROTON: (1.0, 0.28, 0.2),        # protons: red
    P_ELECTRON: (0.25, 0.75, 1.0),     # electrons: cyan
    P_ION: (1.0, 0.62, 0.15),          # alphas and heavy ions: orange
    P_SEP_PROTON: (1.0, 0.45, 0.55),   # energetic protons: hot pink
    P_SEP_ELECTRON: (0.55, 0.95, 1.0), # energetic electrons: pale cyan
    P_SEP_ION: (1.0, 0.9, 0.3),        # energetic heavy ions: yellow
    P_PHOTON: (1.0, 0.97, 0.85),       # photons: white
    P_NEUTRINO: (0.35, 1.0, 0.45),     # neutrinos: green
}

_COMMON = """
float h11(float n) { return fract(sin(n * 127.1) * 43758.5453); }
vec3 h33(vec3 p) {
    p = vec3(dot(p, vec3(127.1, 311.7, 74.7)), dot(p, vec3(269.5, 183.3, 246.1)), dot(p, vec3(113.5, 271.9, 124.6)));
    return fract(sin(p) * 43758.5453123);
}
"""

STAR_FS = """
#version 330 core
""" + NOISE_TEX + _COMMON + f"""
const int MAX_SPOTS = {MAX_SPOTS};
""" + """
uniform vec3 u_color;       // blackbody colour, brightest channel 1
uniform float u_bright;     // HDR scale
uniform float u_time;
uniform float u_seed;
uniform float u_rot;        // equatorial rotation angle (rad)
uniform float u_diff;       // differential rotation (pole slower by this share)
uniform float u_omega;      // equatorial angular velocity (rad/s)
uniform vec2 u_gran;        // contrast, cells around the star
uniform vec2 u_spots;       // slots, largest umbra (star radii)
uniform float u_faculae;
uniform vec3 u_limb;        // linear limb darkening per channel
uniform float u_limb2;
uniform vec4 u_flare;       // world direction of the flare (xyz) and its light (0..1)
uniform vec3 u_eye;
in vec3 v_pos;
in vec3 v_normal;
in vec3 v_dir;
out vec4 f_color;

// Worley cells: x = distance to the nearest point, y = to the second.
vec2 worley(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    float d1 = 8.0, d2 = 8.0;
    for (int z = -1; z <= 1; z++)
    for (int y = -1; y <= 1; y++)
    for (int x = -1; x <= 1; x++) {
        vec3 g = vec3(x, y, z);
        vec3 o = h33(i + g);
        vec3 r = g + o - f;
        float d = dot(r, r);
        if (d < d1) { d2 = d1; d1 = d; } else if (d < d2) { d2 = d; }
    }
    return sqrt(vec2(d1, d2));
}

// Granulation: hot rising cells, cool sinking lanes. Two generations cross-fade so the pattern evolves.
float granules(vec3 q, float scale) {
    float t = u_time / 9.0;
    float k = floor(t);
    float w = fract(t);
    vec2 a = worley(q * scale + vec3(k * 17.0, 0.0, u_seed));
    vec2 b = worley(q * scale + vec3((k + 1.0) * 17.0, 0.0, u_seed));
    float ga = smoothstep(0.0, 0.32, a.y - a.x) * (1.0 - a.x * 0.6);
    float gb = smoothstep(0.0, 0.32, b.y - b.x) * (1.0 - b.x * 0.6);
    return mix(ga, gb, smoothstep(0.0, 1.0, w));
}

void main() {
    vec3 n = normalize(v_normal);
    vec3 v = normalize(u_eye - v_pos);
    float mu = clamp(dot(n, v), 0.0, 1.0);
    vec3 d = normalize(v_dir);
    // Into the star's rotating frame (longitude grows with time, as the wind streams assume). Differential
    // rotation (the equator lapping the poles) is applied to each spot over its own life below: applied to
    // the whole surface over hours of game time it would wind everything into streaks, as it would on the
    // Sun if its features lived that long.
    float lat = asin(clamp(d.y, -1.0, 1.0));
    float ang = u_rot;
    float ca = cos(ang), sa = sin(ang);
    vec3 q = vec3(d.x * ca + d.z * sa, d.y, -d.x * sa + d.z * ca);

    float I = 1.0;
    vec3 tint = vec3(1.0);
    // Granulation and the supergranular network.
    if (u_gran.x > 0.0) {
        float g = granules(q, u_gran.y);
        I *= 1.0 + u_gran.x * (g - 0.55) * (0.35 + 0.65 * mu);
        vec2 sg = worley(q * u_gran.y * 0.16 + vec3(u_seed * 0.3));
        float network = 1.0 - smoothstep(0.0, 0.12, sg.y - sg.x);
        I *= 1.0 + u_faculae * network * 0.5 * pow(1.0 - mu, 1.5);
    } else {
        // Radiative surfaces: only a faint mottling.
        I *= 0.97 + 0.06 * fbm(q * 6.0 + vec3(u_seed, u_time * 0.01, 0.0), 3);
    }
    // Sunspots: bipolar pairs in the activity belts; each slot grows, lives and decays, then reappears elsewhere.
    float umbra = 0.0, penumbra = 0.0, facula = 0.0;
    for (int i = 0; i < MAX_SPOTS; i++) {
        if (float(i) >= u_spots.x) break;
        float fi = float(i) + u_seed * 3.1;
        float period = 50.0 + 60.0 * h11(fi + 0.3);
        float cyc = u_time / period + h11(fi + 0.7);
        float gen = floor(cyc);
        float life = fract(cyc);
        float hs = h11(fi * 1.7 + gen * 13.1);
        float slat = (h11(fi + gen * 5.3) < 0.5 ? -1.0 : 1.0) * radians(6.0 + 28.0 * h11(fi * 2.3 + gen * 7.9));
        float slon = 6.2831853 * h11(fi * 3.1 + gen * 11.7);
        // Since its birth the spot has lagged the equator by the differential rotation at its latitude.
        float st = sin(slat);
        slon -= u_omega * u_diff * st * st * fract(cyc) * period;
        float size = u_spots.y * (0.35 + 0.65 * hs) * pow(sin(3.14159 * life), 0.6);
        for (int j = 0; j < 2; j++) {
            float lon = slon + (j == 0 ? 0.0 : -3.2 * u_spots.y * (0.6 + hs));
            float sz = size * (j == 0 ? 1.0 : 0.65);
            float lt = slat * (j == 0 ? 0.97 : 1.03);
            vec3 c = vec3(cos(lt) * cos(lon), sin(lt), cos(lt) * sin(lon));
            float a = acos(clamp(dot(q, c), -1.0, 1.0));
            if (a < sz * 3.2 && sz > 1e-4) {
                // Penumbral filaments run radially out of the spot.
                vec3 e1 = normalize(cross(c, vec3(0.0, 1.0, 0.0)) + vec3(1e-4));
                vec3 e2 = cross(c, e1);
                float th = atan(dot(q, e2), dot(q, e1));
                float fil = vnoise(vec3(th * 9.0, a / sz * 2.0, fi));
                umbra = max(umbra, 1.0 - smoothstep(sz * 0.38, sz * 0.48, a));
                penumbra = max(penumbra, (1.0 - smoothstep(sz * 0.9, sz * 1.05, a)) * (0.75 + 0.5 * fil));
                facula = max(facula, smoothstep(sz * 1.1, sz * 1.6, a) * (1.0 - smoothstep(sz * 2.2, sz * 3.2, a)));
            }
        }
    }
    penumbra = clamp(penumbra, 0.0, 1.0);
    I *= mix(1.0, 0.72, penumbra);
    tint = mix(tint, vec3(1.0, 0.9, 0.78), penumbra);
    I *= mix(1.0, 0.24, umbra);
    tint = mix(tint, vec3(1.0, 0.68, 0.45), umbra);
    I *= 1.0 + u_faculae * facula * 0.45 * (1.0 - mu);
    // Limb darkening, stronger in the blue: the limb is darker and redder.
    float m1 = 1.0 - mu;
    vec3 limb = vec3(1.0) - u_limb * m1 - vec3(u_limb2) * m1 * m1;
    limb = max(limb, vec3(0.03));
    // A flare: two bright ribbons straddling the polarity line, and a white-light flash around them.
    float flare = 0.0;
    if (u_flare.w > 0.0) {
        vec3 fdir = normalize(u_flare.xyz);
        float a = acos(clamp(dot(n, fdir), -1.0, 1.0));
        vec3 e1 = normalize(cross(fdir, vec3(0.0, 1.0, 0.0)) + vec3(1e-4));
        vec3 e2 = cross(fdir, e1);
        float x = dot(n, e1), y = dot(n, e2);
        float ribbons = exp(-pow((abs(y) - 0.022) / 0.007, 2.0)) * exp(-pow(x / 0.06, 2.0));
        ribbons *= 0.7 + 0.6 * vnoise(vec3(x * 120.0, y * 40.0, u_time * 2.0));
        flare = u_flare.w * (ribbons * 6.0 + exp(-pow(a / 0.07, 2.0)) * 1.5);
    }
    vec3 c = u_color * tint * limb * I * u_bright + vec3(1.0, 0.97, 0.94) * flare * u_bright;
    f_color = vec4(c, 1.0);
}
"""

HALO_VS = """
#version 330 core
uniform mat4 u_vp;
in vec3 in_pos;
in vec2 in_uv;
out vec2 v_q;   // star radii from the centre, in the view plane (x right, y up)
uniform float u_extent;
void main() {
    v_q = (in_uv * 2.0 - 1.0) * u_extent;
    gl_Position = u_vp * vec4(in_pos, 1.0);
}
"""

HALO_FS = """
#version 330 core
""" + NOISE_TEX + _COMMON + f"""
const int MAX_PROMS = {MAX_PROMS};
""" + """
uniform float u_time;
uniform float u_seed;
uniform vec2 u_axis;        // the star's north pole, projected (unit, view plane)
uniform float u_corona;     // corona and streamer strength
uniform float u_chromo;     // chromosphere and prominence strength (0 for stars without them)
uniform float u_proms;      // prominence slots
uniform vec4 u_flare;       // view-plane direction of the flare (xy), its light (z), age in its durations (w)
uniform vec3 u_color;
uniform float u_extent;     // the quad's half-size, in star radii
in vec2 v_q;
out vec4 f_color;

void main() {
    float rho = length(v_q);
    if (rho < 0.995) discard;  // the disc
    // Position angle from the star's equator (0 on the right limb, +90° at north).
    vec2 axis = normalize(u_axis);
    vec2 east = vec2(axis.y, -axis.x);
    float pa = atan(dot(v_q, axis), dot(v_q, east));
    float lat = asin(clamp(dot(v_q / rho, axis), -1.0, 1.0));  // the latitude a radial line leaves from
    float h = rho - 1.0;
    vec3 c = vec3(0.0);

    // Chromosphere: a thin pink H-alpha layer, ragged with spicules.
    if (u_chromo > 0.0) {
        float spic = vnoise(vec3(pa * 160.0, u_time * 0.6, u_seed));
        float top = 0.012 + 0.016 * spic * spic;
        float chromo = (1.0 - smoothstep(top * 0.6, top, h)) * smoothstep(-0.004, 0.002, h);
        c += vec3(1.0, 0.22, 0.32) * chromo * 2.6 * u_chromo;
        // Prominences: arches of cooler plasma held up by magnetic loops over the activity belts.
        for (int i = 0; i < MAX_PROMS; i++) {
            if (float(i) >= u_proms) break;
            float fi = float(i) + u_seed * 2.3;
            float period = 70.0 + 50.0 * h11(fi + 0.4);
            float cyc = u_time / period + h11(fi + 0.9);
            float gen = floor(cyc);
            float life = sin(3.14159 * fract(cyc));
            float side = h11(fi + gen * 3.7) < 0.5 ? 0.0 : 3.14159;
            float centre = side + (h11(fi * 1.3 + gen * 5.1) - 0.5) * radians(70.0);
            float width = radians(4.0 + 7.0 * h11(fi * 2.1 + gen * 9.3));
            float height = (0.05 + 0.18 * h11(fi * 4.7 + gen * 2.9)) * life;
            float dpa = atan(sin(pa - centre), cos(pa - centre));
            float u = dpa / width;
            if (abs(u) < 1.15) {
                float arch = height * sqrt(max(0.0, 1.0 - u * u));
                float threads = vnoise(vec3(u * 9.0, h * 60.0, u_time * 0.15 + fi));
                float thick = 0.012 + 0.02 * threads;
                float band = exp(-pow((h - arch) / thick, 2.0));
                float fill = smoothstep(arch + 0.01, arch - 0.02, h) * smoothstep(1.05, 0.7, abs(u)) * 0.35;
                c += vec3(1.0, 0.3, 0.38) * (band + fill * threads) * life * 1.4 * u_chromo;
            }
        }
    }

    // The corona: a steep K-corona, helmet streamers over the activity belts that narrow into rays, and
    // fine polar plumes.
    if (u_corona > 0.0) {
        float k = 0.55 * pow(rho, -7.0) + 0.45 * pow(rho, -2.4);
        float streamers = 0.0;
        for (int s = 0; s < 4; s++) {
            float fs = float(s);
            float sc = (s < 2 ? 0.0 : 3.14159) + (h11(u_seed + fs * 3.3) - 0.5) * radians(50.0);
            float w = radians(10.0 + 14.0 * h11(u_seed + fs * 7.1)) / (0.6 + 0.6 * rho);
            float dpa = atan(sin(pa - sc), cos(pa - sc));
            streamers += exp(-pow(dpa / w, 2.0)) * (0.6 + 0.4 * h11(u_seed + fs));
        }
        float polar = pow(abs(sin(lat)), 6.0) * (0.5 + 0.5 * vnoise(vec3(pa * 70.0, rho * 0.6, u_seed)));
        float rays = 0.75 + 0.5 * vnoise(vec3(pa * 38.0, rho * 0.35 - u_time * 0.01, u_seed + 4.0));
        float corona = k * (0.35 + 1.4 * streamers + 0.6 * polar) * rays;
        // Far fainter than the disc (a millionth, really): drawn faint enough that the dark limb still shows.
        c += mix(vec3(1.0, 0.97, 0.93), u_color, 0.25) * corona * 0.22 * u_corona;
    }

    // A coronal mass ejection after a big flare: a bright expanding loop front over the flare site.
    if (u_flare.z > 0.0 && u_flare.w > 0.0) {
        vec2 fd = normalize(u_flare.xy + vec2(1e-5));
        float fpa = atan(dot(fd, axis), dot(fd, east));
        float dpa = atan(sin(pa - fpa), cos(pa - fpa));
        float front = 1.0 + u_flare.w * 1.6;
        float shell = exp(-pow((rho - front) / (0.05 + 0.05 * u_flare.w), 2.0));
        float cone = exp(-pow(dpa / radians(28.0), 2.0));
        float core = exp(-pow((rho - front * 0.7) / 0.08, 2.0)) * exp(-pow(dpa / radians(10.0), 2.0));
        c += vec3(1.0, 0.95, 0.9) * (shell * cone + core * 0.6) * u_flare.z * max(0.0, 1.0 - u_flare.w * 0.45) * 1.5;
    }
    f_color = vec4(c * (1.0 - smoothstep(u_extent * 0.65, u_extent * 0.98, rho)), 1.0);
}
"""

PARTICLE_VS = """
#version 330 core
uniform mat4 u_vp;
uniform vec3 u_centre;
uniform float u_radius;       // star radius, in drawn units
uniform float u_unit;         // metres per drawn unit: everything below is in drawn units
uniform float u_time;
uniform float u_reach;        // drawn units past the surface where particles fade out
uniform vec2 u_wind;          // visible slow and fast wind speeds (units/s)
uniform float u_rot;          // star's angular velocity (rad/s)
uniform float u_light;        // visible light speed (units/s)
uniform vec4 u_flare;         // flare: start time, footpoint longitude at the start, strength, SEP speed
uniform float u_scanner;
uniform float u_density;      // share of the wind drawn (by class)
uniform float u_neutrinos;    // 0 for white dwarfs
uniform vec3 u_cam_right;
uniform vec3 u_colors[8];     // scanner colours, per kind
uniform vec3 u_visible[8];    // colour and brightness in the normal view, per kind
in vec2 in_corner;            // -1..1
in vec4 in_seed;              // four random numbers
in float in_kind;
out vec3 v_color;
out vec2 v_uv;

vec3 dir_from(float lon, float lat) { return vec3(cos(lat) * cos(lon), sin(lat), cos(lat) * sin(lon)); }

void main() {
    int kind = int(in_kind + 0.5);
    vec3 pos = vec3(0.0);
    vec3 vel = vec3(1.0, 0.0, 0.0);
    float alpha = 0.0;
    float len = 2.0, wid = 0.8;
    float reach = u_radius + u_reach;
    if (kind <= 2) {
        // Solar wind: emitted radially from a point on the rotating star, so each stream traces a Parker spiral.
        float lat = (in_seed.y - 0.5) * 2.2;
        float fast = smoothstep(0.35, 0.7, abs(lat));
        float v = mix(u_wind.x, u_wind.y, fast) * (kind == 1 ? 1.08 : kind == 2 ? 0.96 : 1.0);
        float life = reach / max(v, 1.0);
        float age = fract(u_time / life + in_seed.z) * life;
        float r = u_radius * 1.05 + v * age;
        float lon = in_seed.x * 6.2831853 + u_rot * (u_time - age);
        vec3 d = dir_from(lon, lat);
        pos = d * r;
        if (kind == 1) pos += vec3(sin(u_time * 9.0 + in_seed.w * 40.0), cos(u_time * 7.0 + in_seed.w * 31.0), 0.0) * 0.6;
        vel = d;
        alpha = smoothstep(0.0, 0.05, age / life) * (1.0 - smoothstep(0.6, 1.0, age / life)) * step(in_seed.w, u_density);
        len = kind == 2 ? 2.2 : 1.6;
        wid = kind == 2 ? 0.9 : 0.6;
    } else if (kind <= 5) {
        // Solar energetic particles: released by the flare, streaming out along the field line rooted at it.
        float since = u_time - u_flare.x;
        float speed = u_flare.w * (kind == 4 ? 1.5 : kind == 5 ? 0.6 : 1.0);
        float delay = in_seed.z * 6.0;
        float r = u_radius * 1.02 + speed * max(0.0, since - delay);
        float v = u_wind.x;
        float root = u_flare.y + u_rot * since;
        float lon = root - u_rot * (r - u_radius) / max(v, 1.0) + (in_seed.x - 0.5) * 0.45;
        float lat = (in_seed.y - 0.5) * 0.4;
        vec3 d = dir_from(lon, lat);
        pos = d * r;
        vel = d;
        alpha = u_flare.z * step(delay, since) * (1.0 - smoothstep(reach * 0.7, reach * 1.3, r));
        len = 3.5;
        wid = 0.9;
    } else {
        // Photons and neutrinos: straight out at the speed of light (scaled), the neutrinos from the core,
        // through the star itself.
        float lon = in_seed.x * 6.2831853;
        float lat = asin(in_seed.y * 2.0 - 1.0) * (kind == 6 ? 0.35 : 0.6);
        vec3 d = dir_from(lon, lat);
        float start = kind == 6 ? u_radius : 0.0;
        float life = (reach - start) / u_light;
        float age = fract(u_time / life + in_seed.z) * life;
        pos = d * (start + u_light * age);
        vel = d;
        alpha = (1.0 - smoothstep(0.7, 1.0, age / life)) * (kind == 7 ? u_neutrinos : 1.0);
        len = kind == 6 ? 12.0 : 7.0;
        wid = kind == 6 ? 0.45 : 0.6;
    }
    v_color = (u_scanner > 0.5 ? u_colors[kind] * (kind == 7 ? 1.2 : 0.9) : u_visible[kind]) * alpha;
    // A streak along the motion, in the plane facing the camera as well as it can.
    vec3 side = normalize(cross(vel, normalize(cross(u_cam_right, vel)) + vec3(0.0, 1e-4, 0.0)));
    float scale = u_scanner > 0.5 ? 1.6 : 1.0;
    vec3 world = u_centre + (pos + vel * in_corner.x * len * scale + side * in_corner.y * wid * scale) * u_unit;
    v_uv = in_corner;
    gl_Position = u_vp * vec4(world, 1.0);
}
"""

PARTICLE_FS = """
#version 330 core
in vec3 v_color;
in vec2 v_uv;
out vec4 f_color;
void main() {
    float a = exp(-dot(v_uv, v_uv) * 2.5);
    f_color = vec4(v_color * a, 1.0);
}
"""
