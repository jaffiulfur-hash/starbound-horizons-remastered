"""GLSL 330 core shaders. Everything renders in linear HDR; ``POST`` tone-maps at the end.

Conventions: positions are camera-relative world units (the focus is the origin), +Y up. Lights:
one key light (the nearest star, or a cool fill in deep space) as a direction, a hemisphere ambient,
and a Fresnel rim, so shapes read well against black space.
"""

FBM = """
float fbm(vec3 p, int octaves) {
    float a = 0.5, s = 0.0;
    for (int i = 0; i < 8; i++) {
        if (i >= octaves) break;
        s += a * vnoise(p);
        p = p * 2.03 + vec3(1.7, 9.2, 3.1);
        a *= 0.5;
    }
    return s;
}
"""

NOISE = """
float hash31(vec3 p) {
    p = fract(p * 0.1031);
    p += dot(p, p.zyx + 31.32);
    return fract((p.x + p.y) * p.z);
}
float vnoise(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    vec3 u = f * f * (3.0 - 2.0 * f);
    float n000 = hash31(i), n100 = hash31(i + vec3(1, 0, 0));
    float n010 = hash31(i + vec3(0, 1, 0)), n110 = hash31(i + vec3(1, 1, 0));
    float n001 = hash31(i + vec3(0, 0, 1)), n101 = hash31(i + vec3(1, 0, 1));
    float n011 = hash31(i + vec3(0, 1, 1)), n111 = hash31(i + vec3(1, 1, 1));
    return mix(mix(mix(n000, n100, u.x), mix(n010, n110, u.x), u.y),
               mix(mix(n001, n101, u.x), mix(n011, n111, u.x), u.y), u.z);
}
""" + FBM

# The same smoothed value noise read from a tiling 3D texture (``Renderer.noise3d``): one trilinear fetch
# instead of eight hashes. Moving the sample point along the smoothstep curve before the fetch gives the
# hashed version's C1 interpolation, so the pattern differs but the look matches. The texture has no
# mipmaps, like the hashed noise: no derivatives are needed, so it is safe inside branches.
from starbound_remastered.gfx.bake import OCTA  # noqa: E402  (octahedral mapping for baked planet maps)

NOISE3D_SIZE = 64  # texels per side of the tiling 3D noise texture (a power of two: the exact path masks)

NOISE_TEX = f"""
const float NOISE3D_SIZE = {NOISE3D_SIZE}.0;
const int NOISE3D_N = {NOISE3D_SIZE};
""" + """
uniform sampler3D u_noise3d;
float vnoise(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    return texture(u_noise3d, (i + f * f * (3.0 - 2.0 * f) + 0.5) * (1.0 / NOISE3D_SIZE)).r;
}
// Hardware filtering keeps only about 8 bits of the blend weights. That is invisible in soft gradients, but a
// thin threshold band (lava cracks) turns ragged. This exact version reads the same lattice, so it gives the
// same pattern at eight fetches a sample: use it only where a narrow band needs it.
float vnoise_exact(vec3 p) {
    vec3 fl = floor(p);
    vec3 f = p - fl;
    vec3 u = f * f * (3.0 - 2.0 * f);
    ivec3 i = ivec3(fl) & (NOISE3D_N - 1);
    ivec3 j = (i + 1) & (NOISE3D_N - 1);
    float n000 = texelFetch(u_noise3d, i, 0).r, n100 = texelFetch(u_noise3d, ivec3(j.x, i.y, i.z), 0).r;
    float n010 = texelFetch(u_noise3d, ivec3(i.x, j.y, i.z), 0).r, n110 = texelFetch(u_noise3d, ivec3(j.x, j.y, i.z), 0).r;
    float n001 = texelFetch(u_noise3d, ivec3(i.x, i.y, j.z), 0).r, n101 = texelFetch(u_noise3d, ivec3(j.x, i.y, j.z), 0).r;
    float n011 = texelFetch(u_noise3d, ivec3(i.x, j.y, j.z), 0).r, n111 = texelFetch(u_noise3d, j, 0).r;
    return mix(mix(mix(n000, n100, u.x), mix(n010, n110, u.x), u.y),
               mix(mix(n001, n101, u.x), mix(n011, n111, u.x), u.y), u.z);
}
float fbm_exact(vec3 p, int octaves) {
    float a = 0.5, s = 0.0;
    for (int i = 0; i < 8; i++) {
        if (i >= octaves) break;
        s += a * vnoise_exact(p);
        p = p * 2.03 + vec3(1.7, 9.2, 3.1);
        a *= 0.5;
    }
    return s;
}
""" + FBM

LIGHTING = """
uniform vec3 u_light_dir;     // towards the light
uniform vec3 u_light_color;   // linear, with intensity
uniform vec3 u_sky_color;     // hemisphere ambient from above
uniform vec3 u_ground_color;  // and from below
uniform vec3 u_eye;           // camera position (camera-relative space)
// Stylised realism (see docs/remaster.md): physically based light, nudged towards a painted look.
uniform vec3 u_rim_color;     // cool silhouette light, tinted by the surroundings (0 = none)
uniform float u_wrap;         // wrapped diffuse: how far light creeps past the terminator
uniform float u_paint;        // 0..1: broad tonal bands in the diffuse ramp, warm terminator, coloured shade

float g_sun = 1.0;            // how much of the light arrives (ray-traced shadows; see RAY_TRACED)

vec3 shade(vec3 albedo, vec3 n, vec3 p, float metal, float rough, vec3 emissive) {
    vec3 v = normalize(u_eye - p);
    vec3 l = normalize(u_light_dir);
    vec3 h = normalize(l + v);
    float nl = dot(n, l);
    float ndl = max(nl, 0.0);
    float ndv = max(dot(n, v), 1e-3);
    float ndh = max(dot(n, h), 0.0);
    float a = max(rough * rough, 0.02);
    float a2 = a * a;
    float d = ndh * ndh * (a2 - 1.0) + 1.0;
    float D = a2 / (3.14159 * d * d);
    float k = (rough + 1.0) * (rough + 1.0) / 8.0;
    float G = (ndl / (ndl * (1.0 - k) + k)) * (ndv / (ndv * (1.0 - k) + k));
    vec3 F0 = mix(vec3(0.04), albedo, metal);
    vec3 F = F0 + (1.0 - F0) * pow(1.0 - max(dot(h, v), 0.0), 5.0);
    vec3 spec = D * G * F / max(4.0 * ndl * ndv, 1e-3) * ndl * 3.14159;
    // Highlights roll off instead of clipping: glints stay bright without burning a hole in the hull.
    spec /= 1.0 + max(spec.r, max(spec.g, spec.b)) * 0.06;
    // Diffuse is wrapped: light creeps a little past the terminator, which softens it.
    float w = clamp((nl + u_wrap) / (1.0 + u_wrap), 0.0, 1.0) * g_sun;
    vec3 dif = (1.0 - F) * (1.0 - metal) * albedo;
    float up = n.y * 0.5 + 0.5;
    vec3 hemi = mix(u_ground_color, u_sky_color, up);
    vec3 c = hemi * (albedo * (1.0 - metal * 0.6) + F0 * 0.5) + emissive;
    // (Uniform branches: whole draws skip what they don't use, which matters for full-screen terrain.)
    if (u_paint > 0.0) {
        // A faint hint of broad painted tonal steps, and light that warms near the terminator.
        float x = w * 3.0;
        w = mix(w, (floor(x) + smoothstep(0.3, 0.7, fract(x))) / 3.0, 0.16 * u_paint);
        dif *= mix(vec3(1.0), vec3(1.12, 0.98, 0.84), w * (1.0 - w) * 2.0 * u_paint);
    }
    c += (dif * w + spec * g_sun) * u_light_color;
    if (u_rim_color.b > 0.0) {
        // The unlit side picks up the cool colour of the surroundings instead of falling to black...
        c += u_rim_color * 0.22 * (1.0 - w) * u_paint * albedo * (1.0 - metal * 0.6);
        // ...and a soft fresnel band keeps silhouettes readable against dark space, stronger when backlit.
        float fr = smoothstep(0.45, 1.0, 1.0 - ndv);
        float back = clamp(dot(-v, l) * 0.5 + 0.5, 0.0, 1.0);
        vec3 rim = fr * fr * (u_rim_color * (0.6 + 0.4 * up) + u_light_color * 0.1 * back * back * max(nl + 0.4, 0.0) * g_sun);
        c += rim * (0.35 + 0.65 * dot(albedo, vec3(0.33)) + metal * 0.3);
    }
    return c;
}
"""

# Sun shadows and mirror images from gfx/raytrace.py, one texel per pixel. A pixel on an edge has parts of several
# surfaces (MSAA) but only one was traced: use the neighbour at this surface's distance, or nothing.
RAY_TRACED = """
uniform float u_rt;               // 1 when this frame was ray traced
uniform sampler2D u_rt_light;     // sunlight, distance from the eye (0 = nothing there)
uniform sampler2D u_rt_reflect;   // reflected colour, 1 where something is reflected
vec4 g_mirror = vec4(0.0);
void ray_traced(vec3 p) {
    float dist = distance(u_eye, p);
    float slope = fwidth(dist);
    if (u_rt < 0.5) return;
    ivec2 c = ivec2(gl_FragCoord.xy), last = textureSize(u_rt_light, 0) - 1, at = c;
    vec2 best = texelFetch(u_rt_light, c, 0).rg;
    if (abs(best.g - dist) > slope + 0.002 * dist) {
        const ivec2 STEP[4] = ivec2[4](ivec2(1, 0), ivec2(-1, 0), ivec2(0, 1), ivec2(0, -1));
        for (int i = 0; i < 4; i++) {
            ivec2 q = clamp(c + STEP[i], ivec2(0), last);
            vec2 s = texelFetch(u_rt_light, q, 0).rg;
            if (abs(s.g - dist) < abs(best.g - dist)) { best = s; at = q; }
        }
        if (abs(best.g - dist) > slope * 3.0 + 0.01 * dist) return;
    }
    g_sun = best.r;
    g_mirror = texelFetch(u_rt_reflect, at, 0);
}
"""

# Meshes with per-vertex material: position, normal, albedo (linear), (metal, rough, emissive).
MESH_VS = """
#version 330 core
uniform mat4 u_vp;
uniform mat4 u_model;
in vec3 in_pos;
in vec3 in_normal;
in vec3 in_color;
in vec3 in_mat;
out vec3 v_pos;
out vec3 v_normal;
out vec3 v_color;
out vec3 v_mat;
out vec3 v_obj;
void main() {
    vec4 wp = u_model * vec4(in_pos, 1.0);
    v_pos = wp.xyz;
    v_normal = normalize(mat3(u_model) * in_normal);
    v_color = in_color;
    v_mat = in_mat;
    v_obj = in_pos;
    gl_Position = u_vp * wp;
}
"""

PACK_DETAIL = """// Texture pack detail, projected three ways and blended by the weights w. A projection that would barely show
// is skipped (most of a globe or a rock needs one of the three), which saves most of the texture reads. The
// gradients are given because the reads sit in branches. L: albedo, H: height; returns the tangent-space bump.
vec3 pack_detail(vec3 q, vec3 gx, vec3 gy, vec3 w, float layer, vec3 side, out float L, out float H) {
    w = max(w - 0.04, 0.0);
    w /= w.x + w.y + w.z;
    vec3 bump = vec3(0.0);
    vec2 lh = vec2(0.0);
    if (w.x > 0.0) {
        lh += textureGrad(u_detail_lh, vec3(q.zy, layer), gx.zy, gy.zy).rg * w.x;
        vec2 t = textureGrad(u_detail_n, vec3(q.zy, layer), gx.zy, gy.zy).rg * 2.0 - 1.0;
        bump += vec3(0.0, t.y, t.x) * (side.x * w.x);
    }
    if (w.y > 0.0) {
        lh += textureGrad(u_detail_lh, vec3(q.xz, layer), gx.xz, gy.xz).rg * w.y;
        vec2 t = textureGrad(u_detail_n, vec3(q.xz, layer), gx.xz, gy.xz).rg * 2.0 - 1.0;
        bump += vec3(t.x, 0.0, t.y) * (side.y * w.y);
    }
    if (w.z > 0.0) {
        lh += textureGrad(u_detail_lh, vec3(q.xy, layer), gx.xy, gy.xy).rg * w.z;
        vec2 t = textureGrad(u_detail_n, vec3(q.xy, layer), gx.xy, gy.xy).rg * 2.0 - 1.0;
        bump += vec3(t.x, t.y, 0.0) * (side.z * w.z);
    }
    L = lh.r;
    H = lh.g;
    return bump;
}
"""

MESH_FS = """
#version 330 core
""" + NOISE + LIGHTING + RAY_TRACED + """
uniform vec3 u_tint;           // multiplies albedo
uniform vec3 u_emissive_color; // colour of emissive parts (engines, lights)
uniform float u_emissive_gain;  // engines brighten with thrust
uniform float u_wear;           // grime and panel noise, 0..1
uniform float u_flash;          // hit flash
uniform vec3 u_flash_color;
uniform float u_panels;         // hull plating (meshes.PANELS): 0 none, 1 ship (1.25 pack only), 2 station,
                                // 3 derelict, 4 alien, 5 Bastion, 6 Quiet-touched
uniform float u_detail;         // quality: 0 low .. 1 ultra (panel variation, environment glints)
uniform samplerCube u_env_cube; // the baked sky, mipmapped (unit 5)
uniform float u_env;            // 0..1: how much of it reflects (0 until a sky is drawn this frame)
uniform sampler2DArray u_detail_lh;  // texture pack detail layers (units 2, 3): albedo + height, normal
uniform sampler2DArray u_detail_n;
uniform float u_hd;                  // 1 when they are loaded
uniform mat4 u_model;
in vec3 v_pos;
in vec3 v_normal;
in vec3 v_color;
in vec3 v_mat;
in vec3 v_obj;
uniform sampler2D u_noise;
out vec4 f_color;
float hash21(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
void main() {
    vec3 n = normalize(v_normal);
    if (!gl_FrontFacing) n = -n;
    // Grime from the tiling noise texture, projected along the dominant axis (cheap triplanar).
    vec3 an = abs(n);
    float axis = an.y > max(an.x, an.z) ? 1.0 : (an.x > an.z ? 0.0 : 2.0);
    vec2 face = axis == 1.0 ? v_obj.xz : (axis == 0.0 ? v_obj.zy : v_obj.xy);
    // Texture gradients from the continuous object position, projected the same way as the lookup: where
    // the projection axis flips across a 2x2 pixel quad, implicit derivatives jump and the GPU picks the
    // smallest mip for that quad, which crawled along the hull as the ship turned. These are also taken
    // here, in uniform control flow, because the hull plating below samples inside per-material branches.
    vec3 ox = dFdx(v_obj), oy = dFdy(v_obj);
    vec2 fx = axis == 1.0 ? ox.xz : (axis == 0.0 ? ox.zy : ox.xy);
    vec2 fy = axis == 1.0 ? oy.xz : (axis == 0.0 ? oy.zy : oy.xy);
    vec2 uv = face * (0.9 / 256.0);
    vec2 ux = fx * (0.9 / 256.0), uy = fy * (0.9 / 256.0);
    float grime = 0.5 * textureGrad(u_noise, uv, ux, uy).r
                + 0.25 * textureGrad(u_noise, uv * 2.03 + 0.37, ux * 2.03, uy * 2.03).r
                + 0.125 * textureGrad(u_noise, uv * 4.1 + 0.61, ux * 4.1, uy * 4.1).r;
    vec2 panel_g = face * vec2(0.46, 0.68);
    vec2 panel_w = (abs(fx) + abs(fy)) * vec2(0.46, 0.68);  // fwidth of the plate grid, without the axis jump
    float panel = step(0.93, fract(v_obj.x * 0.55)) + step(0.95, fract(v_obj.z * 0.7));
    vec3 albedo = v_color * u_tint * (1.0 - u_wear * (0.35 * grime + 0.12 * min(panel, 1.0)));
    float rough = clamp(v_mat.y + u_wear * 0.25 * grime, 0.04, 1.0);
    vec3 emissive = u_emissive_color * v_mat.z * u_emissive_gain;
    if (u_hd > 0.5 && u_panels > 0.0 && v_mat.z < 0.5 && v_mat.y > 0.1) {
        // Hull plating from the texture pack (panels, seams, rivets, vents, hatches, scratches, grime),
        // projected along the dominant axis in object space, at a fixed size in world units.
        mat3 m3 = mat3(u_model);
        float scale = length(m3[0]);
        vec3 on = normalize(transpose(m3) * n);
        vec3 ao = abs(on);
        vec3 p = v_obj * scale;
        // Close-up array layers (texpack.CLOSE_LAYERS): 0 ship, 1 station, 4 derelict, 5 alien, 6 Bastion,
        // 7 Quiet; and the size of one texture repeat in world units.
        int pk = int(u_panels + 0.5);
        float layer = pk <= 1 ? 0.0 : (pk == 2 ? 1.0 : float(pk + 1));
        float span = pk == 2 || pk == 5 ? 56.0 : (pk == 4 ? 18.0 : (pk <= 1 ? 22.0 : 30.0));
        int ax = ao.y > max(ao.x, ao.z) ? 1 : (ao.x > ao.z ? 0 : 2);
        vec2 st = (ax == 1 ? p.xz : (ax == 0 ? p.zy : p.xy)) / span;
        vec2 sx = (ax == 1 ? ox.xz : (ax == 0 ? ox.zy : ox.xy)) * (scale / span);
        vec2 sy = (ax == 1 ? oy.xz : (ax == 0 ? oy.zy : oy.xy)) * (scale / span);
        vec4 lh = textureGrad(u_detail_lh, vec3(st, layer), sx, sy);
        vec2 dn = textureGrad(u_detail_n, vec3(st, layer), sx, sy).rg * 2.0 - 1.0;
        // Fine plating seen from far away: the mipmapped normals still carry contrast a pixel can't resolve,
        // which glitters in the highlight. Fade the bump as a texel grows past about a pixel.
        float texels = max(length(sx), length(sy)) * float(textureSize(u_detail_n, 0).x);
        dn *= clamp(1.5 - 0.25 * texels, 0.35, 1.0);
        vec3 bump = ax == 1 ? vec3(dn.x, 0.0, dn.y) * sign(on.y)
                  : (ax == 0 ? vec3(0.0, dn.y, dn.x) * sign(on.x) : vec3(dn.x, dn.y, 0.0) * sign(on.z));
        float k = min(u_panels, 1.0);
        albedo *= mix(1.0, (0.55 + 0.9 * lh.r) * mix(0.72, 1.0, smoothstep(0.15, 0.55, lh.g)), k);
        rough = clamp(rough + k * ((0.5 - lh.r) * 0.25 + (0.6 - lh.g) * 0.12), 0.04, 1.0);
        n = normalize(n + m3 * bump / scale * k);
    } else if (u_panels > 0.0 && u_panels < 1.1 && v_mat.z < 0.5 && v_mat.y > 0.1) {
        // Hull plating (ships; stations only get plating from the texture pack): a staggered grid of plates with anti-aliased seams that fade out with distance,
        // and a slight per-plate tone and roughness change so the hull reads as assembled panels.
        vec2 g = panel_g;
        g.x += floor(g.y) * 0.5;
        vec2 cell = floor(g) + axis * 17.0;
        vec2 f = fract(g);
        vec2 w = panel_w;
        vec2 e = smoothstep(vec2(0.0), w * 1.5 + 0.02, f) * smoothstep(vec2(0.0), w * 1.5 + 0.02, 1.0 - f);
        float seam = (1.0 - e.x * e.y) * clamp(1.0 - max(w.x, w.y) * 3.0, 0.0, 1.0);
        float h = hash21(cell);
        float k = min(u_panels, 1.0);
        albedo *= (1.0 + (h - 0.5) * 0.12 * u_detail * k) * (1.0 - 0.5 * seam * k);
        rough = clamp(rough + (h - 0.5) * 0.14 * u_detail * k + seam * 0.2 * k, 0.04, 1.0);
    }
    // Specular anti-aliasing: widen the highlight where the normal changes fast across a pixel.
    vec3 dn = fwidth(n);
    rough = sqrt(min(rough * rough + dot(dn, dn) * 0.5, 1.0));
    ray_traced(v_pos);
    vec3 c = shade(albedo, n, v_pos, v_mat.x, rough, emissive);
    // Environment glint: metals and gloss pick up the sky/ground gradient and a soft image of the light.
    vec3 v = normalize(u_eye - v_pos);
    vec3 rd = reflect(-v, n);
    float fres = pow(1.0 - max(dot(n, v), 0.0), 5.0);
    vec3 F0 = mix(vec3(0.04), albedo, v_mat.x);
    vec3 env = mix(u_ground_color, u_sky_color, smoothstep(-0.3, 0.5, rd.y)) * 2.0;
    if (u_env > 0.0) {
        // The real sky (nebulae, galaxy band) blurred by roughness: metal picks up the colour of where it is.
        vec3 sky = textureLod(u_env_cube, rd, 1.5 + rough * 6.0).rgb;
        env = mix(env, sky * 3.0 + env * 0.5, u_env);
    }
    env += u_light_color * 0.06 * pow(max(dot(rd, normalize(u_light_dir)), 0.0), 6.0) * u_detail * g_sun;
    env = mix(env, g_mirror.rgb, g_mirror.a * smoothstep(0.8, 0.4, rough));  // a real object is in the way
    c += env * (F0 + (1.0 - F0) * fres) * (1.0 - rough) * (1.0 - rough);
    c += u_flash_color * u_flash;
    f_color = vec4(c, 1.0);
}
"""

# Instanced asteroids: per-instance offset, scale, yaw, tilt, colour.
ROCK_VS = """
#version 330 core
uniform mat4 u_vp;
in vec3 in_pos;
in vec3 in_normal;
in vec3 i_offset;
in vec4 i_rot;   // scale, yaw, tilt, seed
in vec3 i_color;
out vec3 v_pos;
out vec3 v_normal;
out vec3 v_color;
out vec3 v_obj;
out float v_scale;
out vec3 v_onormal;  // object-space normal and the rotation to the world (texture pack detail)
out mat3 v_rot;
out float v_seed;
mat3 rot(float yaw, float tilt) {
    float cy = cos(yaw), sy = sin(yaw), ct = cos(tilt), st = sin(tilt);
    mat3 ry = mat3(cy, 0.0, -sy, 0.0, 1.0, 0.0, sy, 0.0, cy);
    mat3 rx = mat3(1.0, 0.0, 0.0, 0.0, ct, st, 0.0, -st, ct);
    return ry * rx;
}
void main() {
    mat3 r = rot(i_rot.y, i_rot.z);
    vec3 wp = i_offset + r * (in_pos * i_rot.x);
    v_pos = wp;
    v_normal = r * in_normal;
    v_color = i_color;
    v_obj = in_pos * 3.0 + vec3(i_rot.w);
    v_scale = i_rot.x;
    v_onormal = in_normal;
    v_rot = r;
    v_seed = i_rot.w;
    gl_Position = u_vp * vec4(wp, 1.0);
}
"""

ROCK_FS = """
#version 330 core
""" + NOISE + LIGHTING + RAY_TRACED + """
in vec3 v_pos;
in vec3 v_normal;
in vec3 v_color;
in vec3 v_obj;
in float v_scale;
in vec3 v_onormal;
in mat3 v_rot;
in float v_seed;
uniform float u_bump;   // relief from the colour noise (0 = smooth, low quality)
uniform sampler2DArray u_detail_lh;  // texture pack detail layers (units 2, 3)
uniform sampler2DArray u_detail_n;
uniform float u_hd;
out vec4 f_color;
""" + PACK_DETAIL + """void main() {
    vec3 n = normalize(v_normal);
    float d = fbm(v_obj, 4);
    float speck = smoothstep(0.72, 0.8, vnoise(v_obj * 4.0));
    vec3 albedo = v_color * (0.6 + 0.65 * d) + vec3(0.25) * speck * v_color;
    if (u_hd > 0.5) {
        // Fractured or cratered rock from the texture pack, projected three ways and blended by the normal.
        vec3 on = normalize(v_onormal);
        vec3 w = pow(abs(on), vec3(4.0));
        w /= w.x + w.y + w.z;
        float layer = fract(v_seed * 3.7) < 0.5 ? 2.0 : 3.0;
        vec3 p = v_obj * 0.18;
        float L, H;
        vec3 bump = pack_detail(p, dFdx(p), dFdy(p), w, layer, sign(on), L, H);
        albedo = mix(albedo, v_color * 0.95, 0.4) * (0.35 + 1.3 * L) * mix(0.6, 1.0, smoothstep(0.15, 0.6, H));
        n = normalize(n + v_rot * bump * 2.2);
    }
    // Cavities darker than ridges, and a slightly muted colour: rock, not plastic.
    albedo = mix(vec3(dot(albedo, vec3(0.3, 0.55, 0.15))), albedo, 0.82) * (0.78 + 0.3 * smoothstep(0.3, 0.7, d));
    if (u_bump > 0.0) {
        // Bump from the same noise (surface-gradient method on screen derivatives): pitted, lumpy relief
        // that catches the light without more geometry.
        vec3 dpx = dFdx(v_pos), dpy = dFdy(v_pos);
        float hs = v_scale * 0.22 * u_bump;
        float hx = dFdx(d) * hs, hy = dFdy(d) * hs;
        vec3 r1 = cross(dpy, n), r2 = cross(n, dpx);
        float det = dot(dpx, r1);
        vec3 grad = sign(det) * (hx * r1 + hy * r2);
        vec3 nb = abs(det) * n - grad;
        if (dot(nb, nb) > 1e-12) n = normalize(nb);
    }
    ray_traced(v_pos);
    f_color = vec4(shade(albedo, n, v_pos, 0.0, 0.88 - speck * 0.4, vec3(0.0)), 1.0);
}
"""

# Planets and moons: procedural surface from the profile, clouds, night side, lava glow.
# The rings of procedural gas giants (``sim.planet.rings`` has the same envelope for six-axis flight): how much
# light they stop at ``t`` across their span (0 inner edge, 1 outer), and their fine bands. Needs NOISE_TEX.
RING_PROFILE = """
float ring_bands(float t, float seed) {
    return vnoise(vec3(t * 40.0, seed, 0.0)) * 0.6 + vnoise(vec3(t * 140.0, seed, 1.0)) * 0.4;
}
float ring_alpha(float t, float bands) {
    if (t <= 0.0 || t >= 1.0) return 0.0;
    float gap = smoothstep(0.015, 0.03, abs(t - 0.62)) * (0.6 + 0.4 * smoothstep(0.01, 0.025, abs(t - 0.3)));
    return smoothstep(0.0, 0.08, t) * smoothstep(1.0, 0.85, t) * (0.15 + 0.75 * bands * bands) * gap;
}
"""

# Night lights of the outposts on a world with a station in orbit (``starsystem.outpost_worlds``): a few
# clusters at places set by the world's seed, in map space (+y the pole), so they turn with the ground and
# are the same in the galaxy view and in six-axis flight. Needs NOISE_TEX.
OUTPOST_SITES = 5
OUTPOST_LIGHTS = """
// (Whole-number hashing: exact on every driver, where the usual fract(sin()) hash gives different places
// depending on whether the compiler folds it. The seed is a whole number below 1000.)
float outpost_hash(float seed, int i, uint salt) {
    uint x = uint(seed) * 31u + uint(i) * 7919u + salt;
    x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16;
    return float(x & 0xffffffu) / 16777216.0;
}
vec3 outpost_site(float seed, int i) {
    float a = outpost_hash(seed, i, 11u) * 6.2831853;
    float y = outpost_hash(seed, i, 23u) * 1.4 - 0.7;  // away from the poles
    float r = sqrt(1.0 - y * y);
    return vec3(r * cos(a), y, r * sin(a));
}
float outpost_lights(vec3 d, float seed) {
    float reach = 0.0;
    for (int i = 0; i < __SITES__; i++) {
        // A settlement a few degrees across, each a different size, densest at its centre.
        float size = 0.5 + outpost_hash(seed, i, 37u);
        float c = dot(d, outpost_site(seed, i));
        reach = max(reach, smoothstep(1.0 - 0.0032 * size, 1.0, c));
    }
    if (reach <= 0.0) return 0.0;
    // Lit blocks and the dark ground between them: nearly solid at the centre, scattered specks at the edge.
    float n = vnoise(d * 300.0) * 0.6 + vnoise(d * 900.0) * 0.4;
    float bar = 1.0 - 0.62 * sqrt(reach);
    return smoothstep(bar, bar + 0.1, n) * (0.35 + 0.65 * reach);
}
""".replace("__SITES__", str(OUTPOST_SITES))

PLANET_VS = """
#version 330 core
uniform mat4 u_vp;
uniform mat4 u_model;
uniform mat3 u_spin;
in vec3 in_pos;
in vec3 in_normal;
out vec3 v_pos;
out vec3 v_normal;
out vec3 v_dir;
void main() {
    vec4 wp = u_model * vec4(in_pos, 1.0);
    v_pos = wp.xyz;
    v_normal = normalize(mat3(u_model) * in_normal);
    v_dir = u_spin * normalize(in_pos);
    gl_Position = u_vp * wp;
}
"""

PLANET_FS = """
#version 330 core
""" + NOISE_TEX + LIGHTING + OCTA + RING_PROFILE + OUTPOST_LIGHTS + """
// Baked maps (gfx/planetmaps.py): sqrt(albedo) + roughness, relief gradient + lava glow, clouds.
uniform sampler2D u_albedo_map;
uniform sampler2D u_grad_map;
uniform sampler2D u_cloud_map;
uniform float u_map_size;   // texels per side of the surface maps; 0 = not baked yet, draw u_flat
uniform vec3 u_flat;
uniform int u_kind;         // 0 rocky, 1 desert, 2 oceanic, 3 volcanic, 4 frozen, 5 gaseous
uniform float u_seed;
uniform float u_time;
uniform float u_clouds;     // 1 when the world has a cloud map
uniform vec3 u_atmo;        // atmosphere colour for the limb
uniform mat3 u_spin;
uniform sampler2DArray u_detail_lh;  // texture pack detail layers (units 2, 3): close-orbit surface detail
uniform sampler2DArray u_detail_n;
uniform float u_hd;
// Rings, for the shadow they cast on the world: inner and outer radius (y = 0: no rings), the plane's
// normal, the world's centre, the opacity of the densest ring and the bands' seed.
uniform vec2 u_ring_span;
uniform vec3 u_ring_normal;
uniform vec3 u_ring_centre;
uniform float u_ring_opacity;
uniform float u_ring_seed;
uniform float u_lights;        // outposts' night lights: their radiance (0: an empty world)
uniform float u_lights_seed;
in vec3 v_pos;
in vec3 v_normal;
in vec3 v_dir;
out vec4 f_color;
vec3 spin_y(vec3 d, float a) {
    float c = cos(a), s = sin(a);
    return vec3(c * d.x - s * d.z, d.y, s * d.x + c * d.z);
}
// The share of the star's light that reaches p through the rings (1 without rings).
float ring_light(vec3 p, vec3 l) {
    if (u_ring_span.y <= 0.0) return 1.0;
    float ln = dot(l, u_ring_normal);
    if (abs(ln) < 1e-4) return 1.0;
    float tr = dot(u_ring_centre - p, u_ring_normal) / ln;
    if (tr <= 0.0) return 1.0;
    float t = (length(p + l * tr - u_ring_centre) - u_ring_span.x) / (u_ring_span.y - u_ring_span.x);
    float a = ring_alpha(t, ring_bands(t, u_ring_seed)) * u_ring_opacity;
    // Light crossing the plane at a slant passes through more of the rings.
    return pow(1.0 - a, 1.0 / max(abs(ln), 0.2));
}
""" + PACK_DETAIL + """void main() {
    vec3 n0 = normalize(v_normal);
    vec3 d = normalize(v_dir);
    if (u_kind == 5) d = spin_y(d, u_time * 0.004 * sin(d.y * 7.0 + u_seed));  // bands drift apart
    // Mip level from how fast the direction changes per pixel (uv jumps at the octahedral folds, so
    // derivatives of uv would blur the seams).
    // Also the gradients of every texture-pack lookup below: those sit in branches that differ from pixel to
    // pixel (rough > 0.3, the near-detail loop), where implicit derivatives are undefined.
    vec3 ddx = dFdx(d), ddy = dFdy(d);
    float rad_px = max(length(ddx), length(ddy));
    float lod = log2(max(rad_px * u_map_size * 0.32, 1e-6));
    vec3 l = normalize(u_light_dir);
    vec3 albedo = u_flat;
    float rough = 0.85;
    vec3 n = n0;
    vec3 emissive = vec3(0.0);
    float land = 1.0;   // 0 on open water (smooth in the map): nobody builds there
    float cover = 0.0;  // cloud over this point
    if (u_map_size > 0.0) {
        vec2 uv = octa_encode(d);
        vec4 A = textureLod(u_albedo_map, uv, lod);
        vec4 G = textureLod(u_grad_map, uv, lod);
        albedo = A.rgb * A.rgb;
        rough = A.a;
        land = step(0.3, rough);
        vec3 g = G.xyz * 2.0 - 1.0;
        if (u_hd > 0.5) {
            // The texture pack's globe-scale layer for this kind of world (orbit_*: 9 + kind), seen from
            // space: basins and rays, canyon systems, mountain chains, lineae, band turbulence. Each world
            // turns the projection its own way, so worlds of a kind don't share a layout. Mipmaps fade it
            // out on small discs.
            float layer_o = 5.0 + float(u_kind);  // globe array: orbit_* (texpack.GLOBE_LAYERS)
            if (u_kind == 5) {
                // Gas giants: longitude x latitude, so the turbulence runs along the bands (4 tiles around,
                // 2 pole to pole). Derivatives come from whichever longitude branch has no wrap here.
                float lon = atan(d.z, d.x) * (4.0 / 6.28318);
                float lon2 = atan(-d.z, -d.x) * (4.0 / 6.28318);
                vec2 uv = vec2(lon + u_seed * 0.31, asin(clamp(d.y, -1.0, 1.0)) * (2.0 / 3.14159));
                vec2 gx = vec2(abs(dFdx(lon)) < abs(dFdx(lon2)) ? dFdx(lon) : dFdx(lon2), dFdx(uv.y));
                vec2 gy = vec2(abs(dFdy(lon)) < abs(dFdy(lon2)) ? dFdy(lon) : dFdy(lon2), dFdy(uv.y));
                float L = textureGrad(u_detail_lh, vec3(uv, layer_o), gx, gy).r;
                float pole = smoothstep(0.97, 0.8, abs(d.y));
                albedo *= max(0.3, 1.0 + (L - 0.5) * 1.7 * pole);
            } else if (rough > 0.3) {
                float a = u_seed * 2.39, b = u_seed * 1.17;
                mat3 turn = mat3(cos(a), 0.0, sin(a), 0.0, 1.0, 0.0, -sin(a), 0.0, cos(a))
                          * mat3(1.0, 0.0, 0.0, 0.0, cos(b), sin(b), 0.0, -sin(b), cos(b));
                vec3 od = turn * d;
                vec3 w = pow(abs(od), vec3(8.0));
                w /= w.x + w.y + w.z;
                vec3 q = od * 1.25 + 0.5;
                vec3 qx = turn * ddx * 1.25, qy = turn * ddy * 1.25;
                float L, H;
                vec3 on = pack_detail(q, qx, qy, w, layer_o, sign(od), L, H);
                albedo *= max(0.25, 1.0 + (L - 0.5) * 2.0);
                g -= transpose(turn) * on * 0.9;
            }
        }
        // Closer than the map can resolve: procedural grain keeps the ground from going soft.
        float mag = clamp(-lod * 0.5, 0.0, 1.0);
        float hd_mag = clamp((1.5 - lod) * 0.45, 0.0, 1.0);  // the pack resolves far more: fade in earlier
        if (hd_mag > 0.0 && u_kind != 5 && rough > 0.3 && u_hd > 0.5) {
            // The texture pack's surface detail for this kind of world, projected three ways at two scales:
            // landforms (mesas, dune fields, crater fields) and, nearer, the relief within them.
            mag = hd_mag;
            vec3 w = pow(abs(d), vec3(8.0));
            w /= w.x + w.y + w.z;
            float layer = float(u_kind);  // globe array: planet_*
            float near_k = clamp((0.5 - lod) * 0.5, 0.0, 1.0);
            vec3 detail_n = vec3(0.0);
            float detail_l = 0.0;
            for (int o = 0; o < 2; o++) {
                float k = o == 0 ? 0.8 : near_k;
                if (k <= 0.0) break;
                float f = o == 0 ? 8.0 : 64.0;
                vec3 q = d * f + float(o) * 0.37;
                vec3 qx = ddx * f, qy = ddy * f;
                float L, H;
                detail_n += k * pack_detail(q, qx, qy, w, layer, sign(d), L, H);
                detail_l += k * (L - 0.5);
            }
            albedo *= max(0.2, 1.0 + mag * detail_l * 1.1);
            g -= mag * detail_n * 0.7;
        } else if (mag > 0.0 && u_kind != 5 && rough > 0.3) {
            vec3 q = d * u_map_size * 0.5;
            float a = vnoise(q), b = vnoise(q * 3.1 + 7.0);
            albedo *= 1.0 + mag * ((a - 0.5) * 0.18 + (b - 0.5) * 0.1);
            g += mag * (vec3(vnoise(q + 3.1), vnoise(q + 9.7), vnoise(q + 5.3)) - 0.5) * 0.12;
        }
        n = normalize(n0 - transpose(u_spin) * g);
        if (G.a > 0.0) emissive = vec3(4.0, 1.1, 0.25) * G.a * (0.6 + 0.4 * sin(u_time * 0.7 + A.r * 40.0));
        if (u_clouds > 0.0) {
            vec3 dc = spin_y(d, u_time * 0.003);
            float c = textureLod(u_cloud_map, octa_encode(dc), lod - 1.0).r;
            cover = c;
            // Cloud shadows: the cover a little way towards the sun.
            vec3 lp = u_spin * l;
            float cs = textureLod(u_cloud_map, octa_encode(normalize(dc + lp * 0.025)), lod).r;
            albedo *= 1.0 - 0.5 * cs * (1.0 - c);
            albedo = mix(albedo, vec3(0.78, 0.8, 0.82), c * 0.88);
            rough = mix(rough, 0.95, c);
            n = normalize(mix(n, n0, c));
            emissive *= 1.0 - 0.75 * c;
        }
    }
    float ndl = dot(n0, l);
    // Relief only on the day side: past the terminator a tilted normal would catch light it can't see.
    n = normalize(mix(n0, n, smoothstep(-0.12, 0.08, ndl)));
    vec3 col = shade(albedo, n, v_pos, 0.0, rough, emissive);
    // The rings' shadow: the star's light is cut, the sky's fill is not.
    col *= 0.12 + 0.88 * ring_light(v_pos, l);
    // Soft terminator and a little night-side scattering.
    float night = smoothstep(0.1, -0.25, ndl);
    col += u_atmo * 0.02 * night;
    // Outposts under the station: warm lights after dark, dimmed by cloud.
    if (u_lights > 0.0)
        col += vec3(1.0, 0.72, 0.42) * u_lights * smoothstep(0.02, -0.12, ndl) * land * (1.0 - 0.75 * cover)
               * outpost_lights(d, u_lights_seed);
    // The night side keeps a dim, cool silhouette from the light of the sky around it, never a hole.
    col += albedo * (u_sky_color * 0.45 + u_rim_color * 0.2) * night * u_paint;
    // Sunset band: where the light grazes through the air it reddens (stylised, gentle).
    float air = clamp(dot(u_atmo, vec3(0.33)) * 3.0, 0.0, 1.0);
    float dusk = smoothstep(-0.12, 0.04, ndl) * smoothstep(0.32, 0.02, ndl);
    col += albedo * u_light_color * vec3(1.0, 0.5, 0.25) * dusk * (0.06 + 0.16 * air) * u_paint;
    // Limb glow on the lit side.
    float ndv = max(dot(n0, normalize(u_eye - v_pos)), 0.0);
    col += u_atmo * pow(1.0 - ndv, 2.5) * smoothstep(-0.3, 0.6, ndl) * 1.2;
    f_color = vec4(col, 1.0);
}
"""

# Atmosphere shell: drawn additively on a slightly larger sphere, back faces culled.
# The air of a world in the galaxy view: single scattering through a thin shell, marched along the view ray.
# Each sample is lit by the star through the air above it (or not at all in the planet's shadow) and dimmed
# on the way to the eye, so the limb is bright, the terminator reddens to the air's complementary colour, and
# the night side is dark. The air's colour (``u_atmo``) is what it scatters most. Lengths are in planet radii.
ATMO_SHELL = 1.045   # the shell's radius: where the air ends, as drawn (the mesh is this size)
ATMO_SAMPLES = 8
ATMO_FS = """
#version 330 core
uniform vec3 u_light_dir;
uniform vec3 u_light_color;
uniform vec3 u_eye;
uniform vec3 u_atmo;
uniform float u_density;
uniform vec3 u_centre;
uniform float u_planet_radius;
in vec3 v_pos;
out vec4 f_color;
const float SHELL = __SHELL__;
const float H = (SHELL - 1.0) * 0.22;   // scale height
const int N = __SAMPLES__;
// Air mass towards the star for a sample whose zenith angle has cosine mu (Kasten and Young's fit, which
// stays finite at the horizon where 1/mu does not: 38 there). Past the horizon, where the fit ends, the light
// comes through ever deeper air: twilight fades within a few degrees.
float air_mass(float mu) {
    if (mu < 0.0) return 38.0 * (1.0 - 60.0 * mu);
    float deg = degrees(acos(min(mu, 1.0)));
    return 1.0 / (mu + 0.50572 * pow(96.07995 - deg, -1.6364));
}
void main() {
    vec3 o = (u_eye - u_centre) / u_planet_radius;
    vec3 d = normalize(v_pos - u_eye);
    vec3 l = normalize(u_light_dir);
    // The stretch of the ray inside the shell, cut short where it meets the ground.
    float b = dot(o, d), c = dot(o, o);
    float shell = b * b - c + SHELL * SHELL;
    if (shell <= 0.0) discard;
    float t0 = max(-b - sqrt(shell), 0.0), t1 = -b + sqrt(shell);
    float ground = b * b - c + 1.0;
    if (ground > 0.0 && -b - sqrt(ground) > 0.0) t1 = -b - sqrt(ground);
    if (t1 <= t0) discard;
    // What the air scatters, per planet radius at the ground: its colour, with a vertical optical depth of
    // 0.2 x density in its strongest channel.
    vec3 sigma = u_atmo / max(max(u_atmo.r, u_atmo.g), max(u_atmo.b, 1e-4)) * (0.2 * u_density / H);
    float mu = dot(d, l);
    float rayleigh = 0.0596831 * (1.0 + mu * mu);
    float mie = 0.0795775 * 0.4375 / pow(1.5776 - 1.52 * mu, 1.5);   // Henyey-Greenstein, g = 0.76
    float ds = (t1 - t0) / float(N);
    vec3 sum = vec3(0.0);
    float tau_view = 0.0;
    for (int i = 0; i < N; i++) {
        vec3 p = o + d * (t0 + (float(i) + 0.5) * ds);
        float r = length(p);
        float dens = exp(-max(r - 1.0, 0.0) / H);
        tau_view += dens * ds * 0.5;
        // In the planet's shadow? (The way to the star passes within one radius of the centre.)
        float pl = dot(p, l);
        float lit = pl >= 0.0 ? 1.0 : smoothstep(0.985, 1.02, sqrt(max(r * r - pl * pl, 0.0)));
        float tau_sun = dens * H * air_mass(pl / r);
        sum += dens * lit * exp(-sigma * (tau_view + tau_sun)) * ds;
        tau_view += dens * ds * 0.5;
    }
    vec3 col = sum * (sigma * rayleigh + vec3(0.04 * u_density / H) * mie) * u_light_color * 4.0;
    f_color = vec4(col, 1.0);
}
""".replace("__SHELL__", str(ATMO_SHELL)).replace("__SAMPLES__", str(ATMO_SAMPLES))

# Stars: ``gfx.starfx`` (photosphere, halo and particles).

SKY_VS = """
#version 330 core
out vec2 v_ndc;
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    v_ndc = p * 2.0 - 1.0;
    gl_Position = vec4(v_ndc, 1.0, 1.0);
}
"""

# The sky, baked once per seed into a cubemap (``Renderer._bake_sky``), so it may be costly per pixel:
# * a galaxy: a Milky-Way band along a per-seed galactic plane, a warm bulge towards the galactic centre,
#   clumpy unresolved star clouds, dark dust lanes along the plane, and a few far galaxies;
# * faint resolved stars at texel scale (the brighter ones are point sprites, ``STARS_VS``);
# * emission nebulae, ray-marched through a shell of domain-warped noise: H-alpha reds and pinks, OIII
#   teal near their hot young stars, blue reflection haze, filaments, and dust that hides what is behind it.
SKY_NEBULAE = 8  # the cinematic style's skies use up to 8 (``sky_layout(dramatic=True)``); 2-4 otherwise
SKY_GALAXIES = 6
SKY_HOT_STARS = 12
SKY_FS = """
#version 330 core
""" + NOISE_TEX + f"""
const int NEB = {SKY_NEBULAE};
const int GAL = {SKY_GALAXIES};
const int HOT = {SKY_HOT_STARS};
""" + """
uniform vec3 u_right;
uniform vec3 u_up;
uniform vec3 u_forward;
uniform vec2 u_tan;
uniform float u_seed;
uniform vec3 u_neb_a;            // the scene's nebula colour hints (linear)
uniform vec3 u_neb_b;
uniform float u_neb_strength;
uniform vec3 u_gal_pole;         // galactic north pole
uniform vec3 u_gal_centre;       // direction of the galactic centre (in the plane)
uniform float u_band;            // overall brightness of the galaxy band
uniform vec4 u_neb[NEB];         // nebula centre direction (xyz), angular radius (w; 0 = none)
uniform vec4 u_neb_mix[NEB];     // x: hydrogen vs oxygen, y: reflection share, z: dust, w: seed offset
uniform vec4 u_gal[GAL];         // far galaxies: direction, angular size
uniform vec4 u_gal_shape[GAL];   // position angle, axis ratio, brightness, spiral/elliptical
uniform vec4 u_hot[HOT];         // young stars lighting the nebulae: direction, halo size
uniform int u_detail;            // 0 low, 1 high: march steps and star layers
uniform float u_texel;           // angular size of a texel (radians)
uniform float u_real;            // 1: the cinematic style's sky, after photographs of the Milky Way
in vec2 v_ndc;
out vec4 f_color;

float hash13(vec3 p) {
    p = fract(p * vec3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
}
vec3 hash33(vec3 p) {
    p = fract(p * vec3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return fract((p.xxy + p.yxx) * p.zyx);
}
// Colour of a star of a given temperature class t (0 = cool M/K orange ... 1 = hot O/B blue-white).
vec3 star_colour(float t) {
    vec3 cool = vec3(1.0, 0.55, 0.28), sun = vec3(1.0, 0.9, 0.78), hot = vec3(0.62, 0.74, 1.0);
    return t < 0.5 ? mix(cool, sun, t * 2.0) : mix(sun, hot, (t - 0.5) * 2.0);
}
float ridged(vec3 p, int octaves);
// The Milky Way in a long exposure: a warm oval bulge, a band of blue-white star clouds fading towards the
// anticentre, split by the Great Rift, whose dust sends ragged fingers off the plane.
vec3 milky_way(vec3 d, vec3 seedv, float lat, float lon, out float dens, out float tau) {
    float warp = (fbm(d * 2.2 + seedv, 3) - 0.5) * 0.07;
    float b = lat - warp;
    float inner = exp(-lon * lon * 0.9);
    float along = 0.34 + 0.66 * inner + 0.30 * exp(-pow((lon - 1.35) / 0.28, 2.0))   // Cygnus
                + 0.22 * exp(-pow((lon + 1.25) / 0.25, 2.0));                          // and Carina
    float thick = 0.125 + 0.125 * inner;  // about twice as wide as from Earth: it should fill the view
    float band = exp(-pow(abs(b) / thick, 1.5));
    float glow = exp(-abs(b) / (thick * 2.2)) * 0.22;
    float bulge = exp(-1.7 * length(vec2(lon / 0.66, b / 0.36)));
    // Star clouds, a little stretched along the plane, down to a fine grain of unresolved stars.
    vec3 q = d * 4.2 + seedv * 1.3;
    float clouds = smoothstep(0.30, 0.72, fbm(q, 5));
    float knots = smoothstep(0.38, 0.75, fbm(d * 15.0 - seedv, 4));
    float grain = fbm(d * 130.0 + seedv, 3);
    float light = (0.25 + 1.0 * clouds + 0.8 * knots * clouds) * (0.65 + 0.7 * grain);
    vec3 col = mix(vec3(0.72, 0.80, 1.0), vec3(1.0, 0.86, 0.68), smoothstep(0.1, 0.9, inner));
    vec3 c = col * (band * light + glow) * along * 0.095;
    c += vec3(1.0, 0.76, 0.48) * bulge * (0.55 + 0.5 * light) * 0.26;
    // Far off the plane: starlight on thin wisps of dust, only just there.
    float wisps = fbm(d * 2.6 + seedv * 0.4 + (fbm(d * 3.7 - seedv, 3) - 0.5) * 1.5, 5);
    c += vec3(0.62, 0.70, 0.95) * smoothstep(0.42, 0.8, wisps) * 0.010;
    // The Great Rift: a winding lane just off the middle, strongest from the centre round to Cygnus.
    vec3 p = d * 3.0 + seedv * 0.7;
    vec3 w = vec3(fbm(p, 4), fbm(p + 5.2, 4), fbm(p + 9.7, 4)) - 0.5;
    float path = b - 0.012 - 0.03 * sin(lon * 2.3 + seedv.x) - w.x * 0.18;
    float wide = 0.045 + 0.035 * inner;
    float rift = exp(-pow(path / wide, 2.0));
    float reach = exp(-pow(path / (wide * 2.9), 2.0));
    float veil = fbm(p * 2.3 + w * 3.0, 6);
    float thread = ridged(p * 3.1 + w * 4.5, 6);
    float side = smoothstep(-1.5, -0.5, lon) * (1.0 - smoothstep(1.5, 2.2, lon));
    tau = rift * (0.35 + 2.4 * smoothstep(0.30, 0.62, veil)) * (0.35 + 0.65 * side)
        + reach * (3.2 * smoothstep(0.50, 0.72, veil) + 1.9 * smoothstep(0.50, 0.85, thread)) * (0.4 + 0.6 * side);
    dens = clamp(band * along + bulge, 0.0, 1.0);
    return c;
}
float ridged(vec3 p, int octaves) {
    float a = 0.5, s = 0.0;
    for (int i = 0; i < 6; i++) {
        if (i >= octaves) break;
        float n = 1.0 - abs(vnoise(p) * 2.0 - 1.0);
        s += a * n * n;
        p = p * 2.07 + vec3(4.1, 1.3, 7.7);
        a *= 0.5;
    }
    return s;
}
// Faint resolved stars: one candidate per cell of a grid on the sphere, kept with a probability that
// follows the galaxy's density; a Gaussian a texel wide, so they stay pin-sharp.
vec3 star_layer(vec3 d, float cells, float keep, float bright, float salt) {
    vec3 q = d * cells;
    vec3 cell = floor(q);
    vec3 h = hash33(cell + salt);
    if (h.x > keep) return vec3(0.0);
    vec3 pos = normalize((cell + 0.2 + 0.6 * hash33(cell + salt + 17.0)) / cells);
    float ang = length(cross(d, pos));
    float sigma = max(u_texel, 0.00077) * 0.62;  // a finer bake keeps the size of a 2048-texel face's stars
    float lum = bright * pow(h.y, 7.0) + bright * 0.05;
    return star_colour(h.z) * lum * exp(-ang * ang / (2.0 * sigma * sigma));
}

void main() {
    vec3 d = normalize(u_forward + u_right * v_ndc.x * u_tan.x + u_up * v_ndc.y * u_tan.y);
    vec3 seedv = vec3(u_seed, u_seed * 0.61, u_seed * 1.37);
    // Galactic coordinates.
    vec3 pole = u_gal_pole;
    vec3 cdir = u_gal_centre;
    vec3 side = cross(pole, cdir);
    float lat = asin(clamp(dot(d, pole), -1.0, 1.0));
    float lon = atan(dot(d, side), dot(d, cdir));
    float to_centre = acos(clamp(dot(d, cdir), -1.0, 1.0));

    // The band: thicker towards the bulge, with a wavy mid-plane.
    float warp = (fbm(d * 3.0 + seedv, 3) - 0.5) * 0.08;
    float thick = 0.10 + 0.10 * exp(-lon * lon * 1.2);
    float bl = (lat - warp) / thick;
    float band = exp(-bl * bl);
    float halo = exp(-abs(lat) * 2.2) * 0.25;
    float bulge = exp(-pow(lon / 0.42, 2.0) - pow((lat - warp) / 0.17, 2.0));
    // Star clouds: clumpy, at a few scales.
    float clouds = fbm(d * 7.0 + seedv * 1.3, 5);
    float knots = fbm(d * 23.0 - seedv, 4);
    float grain = fbm(d * 90.0 + seedv, 3);
    float clump = smoothstep(0.32, 0.78, clouds) * (0.55 + 0.9 * smoothstep(0.4, 0.75, knots))
                * (0.7 + 0.6 * grain);
    vec3 band_col = mix(vec3(0.75, 0.78, 0.9), vec3(1.0, 0.86, 0.66), smoothstep(0.0, 1.0, bulge * 1.5));
    vec3 galaxy = band_col * (band * (0.2 + 1.8 * clump) + halo * 0.15) * 0.034 * u_band;
    galaxy += vec3(1.0, 0.8, 0.55) * bulge * (0.6 + 0.6 * clump) * 0.06 * u_band;
    // Dust lanes: dark, filamentary, hugging the mid-plane and splitting the band.
    float lane_mask = exp(-pow((lat - warp - 0.012) / (thick * 0.55), 2.0));
    vec3 dp = d * 5.0 + seedv * 0.7;
    dp += (vec3(fbm(dp * 1.3, 3), fbm(dp * 1.3 + 5.2, 3), fbm(dp * 1.3 + 9.7, 3)) - 0.5) * 1.6;
    float dust = smoothstep(0.36, 0.78, fbm(dp, 5)) * lane_mask;
    dust += smoothstep(0.5, 0.9, ridged(dp * 1.7, 4)) * lane_mask * 0.35 * dust;
    float tau = dust * 2.8;

    // Resolved faint stars, denser in the band.
    float dens = 0.18 + 0.82 * (band + bulge * 0.6);
    if (u_real > 0.0) {
        galaxy = milky_way(d, seedv, lat, lon, dens, tau) * u_band;
        dens = 0.38 + 0.8 * dens;
    }
    vec3 stars = star_layer(d, 260.0, 0.22 * dens + 0.03, 0.08, 1.0);
    stars += star_layer(d, 520.0, 0.30 * dens + 0.02, 0.03, 2.0);
    if (u_detail > 0) {
        stars += star_layer(d, 900.0, 0.38 * dens + 0.01, 0.015, 3.0);
    }
    vec3 c = vec3(0.0006, 0.0008, 0.0016) + (galaxy + stars) * exp(-tau * (u_real > 0.0 ? vec3(0.80, 1.0, 1.28) : vec3(1.0)));
    if (u_real == 0.0) c *= mix(vec3(1.0), vec3(1.0, 0.82, 0.7), clamp(tau * 0.4, 0.0, 1.0)) ;  // reddening behind dust

    // Far galaxies: small tilted ellipses with a bright core (and a hint of arms).
    for (int i = 0; i < GAL; i++) {
        vec4 g = u_gal[i];
        if (g.w <= 0.0) continue;
        float dd = dot(d, g.xyz);
        if (dd < cos(g.w * 2.5)) continue;
        vec3 t1 = normalize(cross(g.xyz, abs(g.y) < 0.9 ? vec3(0, 1, 0) : vec3(1, 0, 0)));
        vec3 t2 = cross(g.xyz, t1);
        vec2 uv = vec2(dot(d, t1), dot(d, t2)) / g.w;
        vec4 sh = u_gal_shape[i];
        float ca = cos(sh.x), sa = sin(sh.x);
        uv = vec2(ca * uv.x - sa * uv.y, sa * uv.x + ca * uv.y);
        uv.y /= sh.y;
        float r = length(uv);
        float prof = exp(-4.5 * (pow(r, 0.5) - 0.2)) * 0.08;  // a Sersic-like fall-off
        float arms = 1.0;
        if (sh.w > 0.5) {
            float th = atan(uv.y, uv.x);
            arms = 0.6 + 0.8 * pow(0.5 + 0.5 * sin(2.0 * th - 6.0 * log(r + 0.05)), 3.0) * smoothstep(0.05, 0.4, r);
        }
        vec3 gc = mix(vec3(1.0, 0.85, 0.65), vec3(0.75, 0.82, 1.0), smoothstep(0.1, 0.8, r) * sh.w);
        c += gc * prof * arms * sh.z * exp(-tau) * (1.0 - smoothstep(1.0, 2.2, r));
    }

    // Emission nebulae: march through a shell of warped noise along d.
    vec3 neb = vec3(0.0);
    float trans = 1.0;
    int steps = u_detail > 0 ? 18 : 9;
    for (int i = 0; i < NEB; i++) {
        vec4 n = u_neb[i];
        if (n.w <= 0.0) continue;
        if (dot(d, n.xyz) < cos(min(1.5, n.w * 2.2))) continue;
        vec4 mixv = u_neb_mix[i];
        vec3 off = vec3(mixv.w, mixv.w * 1.7, mixv.w * 0.4);
        float fine = u_real > 0.0 ? max(0.42 / n.w, 1.8) : 1.0;  // small nebulae have the same detail as large ones
        // Elongated, tilted, with a ragged outline: the radius itself is noisy at two scales.
        vec3 t1 = normalize(cross(n.xyz, abs(n.y) < 0.9 ? vec3(0, 1, 0) : vec3(1, 0, 0)));
        vec3 t2 = cross(n.xyz, t1);
        vec2 uv = vec2(dot(d, t1), dot(d, t2));
        float pa = mixv.w * 0.7;
        uv = vec2(cos(pa) * uv.x - sin(pa) * uv.y, sin(pa) * uv.x + cos(pa) * uv.y);
        uv.y /= 0.45 + 0.4 * fract(mixv.w * 0.37);
        float ang = length(uv);
        float core_size = u_real > 0.0 ? 0.30 : 0.35;
        float edge_n = fbm(d * 5.0 * fine + off, 4) * 0.8 + fbm(d * 17.0 * fine - off, 3) * 0.5;
        float shape = smoothstep(n.w * (0.55 + 0.9 * edge_n), n.w * 0.1, ang);
        if (shape <= 0.0) continue;
        vec3 hcol = mix(vec3(1.0, 0.18, 0.3), u_neb_a * 8.0, 0.25 - 0.17 * u_real);   // H-alpha, nudged to the scene hint
        vec3 ocol = mix(vec3(0.15, 0.85, 0.78), u_neb_b * 10.0, 0.25 - 0.17 * u_real); // O-III
        if (u_real > 0.0) hcol = mix(hcol, vec3(1.0, 0.42, 0.38), 0.45);  // less of a neon pink
        vec3 rcol = vec3(0.35, 0.5, 1.0);                               // reflection haze
        float dt = 1.0 / float(steps);
        float core = exp(-pow(ang / (n.w * core_size), 2.0));  // ionised, hot centre
        for (int k = 0; k < 18; k++) {
            if (k >= steps) break;
            float t = 1.0 + (float(k) + 0.5) * dt;
            vec3 p = d * (9.0 * fine + 9.0 * (t - 1.0)) + off;
            // Domain warp: two levels of turbulence stretch the gas into veils and filaments.
            vec3 w1 = vec3(fbm(p * 0.7, 3), fbm(p * 0.7 + 3.3, 3), fbm(p * 0.7 + 7.1, 3)) - 0.5;
            vec3 q = p + w1 * 3.0;
            float fil = ridged(q * 2.2, 4);
            float body = fbm(q * 0.55 + 11.0, 4);
            float rho = shape * max(0.0, body * 1.3 - 0.4 + fil * 0.6 - 0.28);
            rho = rho * rho * 4.0 + shape * pow(fil, 6.0) * 1.6;  // bright thin filaments and fronts
            if (u_real > 0.0) {  // open gas between the filaments, as in the photographs
                float gaps = smoothstep(0.34, 0.66, fbm(q * 0.8 + 23.0, 4));
                rho = rho * (0.12 + 1.1 * gaps * gaps) + shape * gaps * pow(fil, 4.0) * 0.9;
            }
            float dusty = shape * smoothstep(0.52, 0.7, fbm(q * 1.4 - 4.0, 4)) * mixv.z;
            // Emission: hydrogen everywhere, oxygen towards the hot centre, blue reflection off dust.
            vec3 e = mix(hcol, ocol * 1.3, core * (1.0 - mixv.x) * 0.85) * rho
                   + rcol * dusty * mixv.y * 0.3 * (0.4 + core);
            neb += trans * e * dt * (u_real > 0.0 ? mix(0.8, 0.5, smoothstep(0.1, 0.4, n.w)) : 1.0);  // large ones are fainter
            trans *= exp(-(dusty * 3.0 + rho * 0.4) * dt);
        }
    }
    neb *= 0.42 * u_neb_strength;
    // Young stars inside the nebulae: soft halos (their cores are point sprites).
    for (int i = 0; i < HOT; i++) {
        vec4 h = u_hot[i];
        if (h.w <= 0.0) continue;
        float ang = length(cross(d, h.xyz));
        if (dot(d, h.xyz) < 0.0) continue;
        float g = exp(-ang * ang / (h.w * h.w));
        neb += vec3(0.55, 0.7, 1.0) * (g * 0.4 + exp(-ang / (h.w * 2.5)) * 0.03) * u_neb_strength * (1.0 - 0.75 * u_real);
    }
    // Nebula dust hides the galaxy behind it.
    c = c * mix(1.0, trans, 0.9) + neb;
    // The cube has 6 bits of mantissa: break up the steps in smooth dark gradients.
    c *= 1.0 + (hash33(d * 4096.0) - 0.5) * 0.03;
    f_color = vec4(c, 1.0);
}
"""

# Special relativity for the cruise drive (``sim.cruise``): the observer moves at ``u_beta`` (fraction of c)
# along ``u_vdir``.
# * Aberration: light from a source at angle θ to the motion arrives at θ' with
#   cos θ' = (cos θ + β) / (1 + β cos θ): the sky crowds towards the direction of travel.
# * Doppler: frequencies scale by D = 1 / (γ (1 - β cos θ)) = γ (1 + β cos θ'): blue ahead, red behind.
#   The rgb channels stand for 610, 550 and 465 nm; an observed wavelength λ comes from λ·D at the source,
#   read from the source colour as a spectrum (extended into the infrared and ultraviolet with
#   blackbody-like tails), and specific intensity scales by D³ (I_ν / ν³ is invariant).
RELATIVITY = """
uniform float u_beta;
uniform vec3 u_vdir;
vec3 source_dir(vec3 d_obs, out float D) {
    float b = u_beta;
    float mu_o = dot(d_obs, u_vdir);
    float mu = (mu_o - b) / (1.0 - b * mu_o);
    vec3 perp = d_obs - u_vdir * mu_o;
    float pl = length(perp);
    perp = pl > 1e-5 ? perp / pl : vec3(0.0);
    float g = inversesqrt(max(1e-6, 1.0 - b * b));
    D = g * (1.0 + b * mu_o);
    return normalize(u_vdir * mu + perp * sqrt(max(0.0, 1.0 - mu * mu)));
}
vec3 observed_dir(vec3 d_src, out float D) {
    float b = u_beta;
    float mu = dot(d_src, u_vdir);
    float mu_o = (mu + b) / (1.0 + b * mu);
    vec3 perp = d_src - u_vdir * mu;
    float pl = length(perp);
    perp = pl > 1e-5 ? perp / pl : vec3(0.0);
    float g = inversesqrt(max(1e-6, 1.0 - b * b));
    D = 1.0 / (g * (1.0 - b * mu));
    return normalize(u_vdir * mu_o + perp * sqrt(max(0.0, 1.0 - mu_o * mu_o)));
}
float spectrum(vec3 c, float lam) {
    // Piecewise-linear through the three channels, with tails beyond them.
    // Per-frequency intensity falls gently into the near infrared for starlight (a 5800 K star keeps ~85%
    // from 610 to 1600 nm), steeply into the ultraviolet (Wien).
    if (lam >= 610.0) return c.r * pow(610.0 / lam, 0.6);
    if (lam >= 550.0) return mix(c.g, c.r, (lam - 550.0) / 60.0);
    if (lam >= 465.0) return mix(c.b, c.g, (lam - 465.0) / 85.0);
    return c.b * pow(lam / 465.0, 4.0);
}
vec3 doppler(vec3 c, float D) {
    if (abs(D - 1.0) < 1e-4) return c;
    vec3 s = vec3(spectrum(c, 610.0 * D), spectrum(c, 550.0 * D), spectrum(c, 465.0 * D));
    return s * min(D * D * D, 60.0);
}
"""

# The baked nebula: the cubemap made from SKY_FS once per seed, sampled each frame (through the cruise
# drive's relativistic optics when it is engaged).
SKY_CUBE_FS = """
#version 330 core
uniform samplerCube u_sky;
uniform vec3 u_right;
uniform vec3 u_up;
uniform vec3 u_forward;
uniform vec2 u_tan;
uniform float u_sky_gain;  // 1; the cinematic style brightens the real sky's diffuse light (a long exposure)
""" + RELATIVITY + """
in vec2 v_ndc;
out vec4 f_color;
void main() {
    vec3 d = normalize(u_forward + u_right * v_ndc.x * u_tan.x + u_up * v_ndc.y * u_tan.y);
    vec3 c;
    if (u_beta > 1e-4) {
        float D;
        vec3 src = source_dir(d, D);
        c = doppler(texture(u_sky, src).rgb, D);
    } else {
        c = texture(u_sky, d).rgb;
    }
    f_color = vec4(c * u_sky_gain, 1.0);
}
"""

# Background stars as points with HDR brightness (direction only: infinitely far).
STARS_VS = """
#version 330 core
uniform mat4 u_vp_rot;
uniform float u_point_scale;
""" + RELATIVITY + """
in vec3 in_dir;
in vec4 in_color;  // rgb, size
out vec3 v_color;
void main() {
    vec3 d = normalize(in_dir);
    vec3 c = in_color.rgb;
    float size = in_color.a;
    if (u_beta > 1e-4) {
        float D;
        d = observed_dir(d, D);
        c = doppler(c, D);
        size *= clamp(sqrt(D), 0.6, 2.2);
    }
    vec4 p = u_vp_rot * vec4(d * 1000.0, 1.0);
    gl_Position = p.xyww;
    gl_PointSize = size * u_point_scale;
    v_color = c;
}
"""

STARS_FS = """
#version 330 core
in vec3 v_color;
out vec4 f_color;
void main() {
    vec2 q = gl_PointCoord * 2.0 - 1.0;
    float r = dot(q, q);
    float a = exp(-r * 4.0);
    f_color = vec4(v_color * a, 1.0);
}
"""

# The astronomical style's sky (``gfx.astrosky``; the model is ``sim.sky.DiskModel``, and this bake must stay
# equal to its numpy form: a GL test compares them). One cube face per pass, already in scene units.
ASTRO_MAX_CLUMPS = 6
ASTRO_MAX_CLOUDS = 8
ASTRO_SKY_FS = f"""
#version 330 core
const int STEPS = {{steps}};
const float NEAR = {{near}};
const int MAX_CLUMPS = {ASTRO_MAX_CLUMPS};
const int MAX_CLOUDS = {ASTRO_MAX_CLOUDS};
""" + """
uniform vec3 u_right;
uniform vec3 u_up;
uniform vec3 u_forward;
uniform vec2 u_tan;
uniform vec3 u_m0;              // render -> model, by rows
uniform vec3 u_m1;
uniform vec3 u_m2;
uniform vec3 u_obs;
uniform float u_j0;
uniform float u_rcut;
uniform float u_zh;
uniform float u_arms;
uniform float u_twist;
uniform float u_rot;
uniform float u_arm_amp;
uniform vec4 u_spur;            // R, theta, width, half-angle
uniform float u_spur_amp;
uniform vec3 u_bulge;           // radius, amplitude, flattening
uniform vec3 u_dust;            // amplitude, scale height, scale length
uniform vec4 u_clump[MAX_CLUMPS];      // centre, radius
uniform vec4 u_clump_amp[MAX_CLUMPS];  // x: peak emission (absolute)
uniform int u_nclump;
uniform vec4 u_cloud[MAX_CLOUDS];      // centre, radius
uniform vec4 u_cloud_tau[MAX_CLOUDS];  // x: optical depth through the centre
uniform int u_ncloud;
uniform float u_smax;
uniform float u_gain;
uniform float u_saturation;     // scotopic desaturation (sim.sky.DIFFUSE_SATURATION)
uniform vec3 u_disk_c;
uniform vec3 u_arm_c;
uniform vec3 u_bulge_c;
in vec2 v_ndc;
out vec4 f_color;
const vec3 EXT = vec3(0.83, 1.0, 1.22);
const float SQRT_PI = 1.7724538509055159;

float arm(vec3 p, float rr) {
    if (u_arms <= 0.0) return 0.0;
    float theta = atan(p.y, p.x) - u_rot;
    float c = (cos(u_arms * (theta - u_twist * log(rr / u_rcut + 0.05))) + 1.0) * 0.5;
    return c * c * c;
}
vec3 emission(vec3 p) {
    float rr = length(p.xy);
    float taper = 1.0 / (1.0 + exp((rr - u_rcut) / 0.15));
    float disk = exp(-rr - abs(p.z) / u_zh) * taper;
    float theta = atan(p.y, p.x);
    float dth = atan(sin(theta - u_spur.y), cos(theta - u_spur.y));
    float spur = u_spur_amp * exp(-pow((rr - u_spur.x) / u_spur.z, 2.0) - pow(dth / u_spur.w, 2.0));
    float rb = sqrt(rr * rr + pow(p.z / u_bulge.z, 2.0));
    float bulge = u_bulge.y * exp(-pow(rb / u_bulge.x, 2.0));
    float young = disk * (u_arm_amp * arm(p, rr) + spur);
    return u_j0 * (disk * u_disk_c + young * u_arm_c + bulge * u_bulge_c);
}
float dust(vec3 p) {
    float rr = length(p.xy);
    float taper = 1.0 / (1.0 + exp((rr - u_rcut) / 0.15));
    float k = u_dust.x * exp(-rr / u_dust.z - abs(p.z) / u_dust.y) * (1.0 + 1.5 * arm(p, rr)) * taper;
    for (int i = 0; i < MAX_CLOUDS; i++) {
        if (i >= u_ncloud) break;
        vec3 q = p - u_cloud[i].xyz;
        float r = u_cloud[i].w;
        k += u_cloud_tau[i].x / (r * SQRT_PI) * exp(-dot(q, q) / (r * r));
    }
    return k;
}
float erf_as(float x) {
    float a = abs(x);
    float t = 1.0 / (1.0 + 0.3275911 * a);
    float y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592)
        * t * exp(-a * a);
    return sign(x) * y;
}
void main() {
    vec3 dr = normalize(u_forward + u_right * v_ndc.x * u_tan.x + u_up * v_ndc.y * u_tan.y);
    vec3 d = vec3(dot(u_m0, dr), dot(u_m1, dr), dot(u_m2, dr));
    float ratio = log(u_smax / NEAR);
    vec3 acc = vec3(0.0);
    float tau = 0.0;
    for (int i = 0; i < STEPS; i++) {
        float s = NEAR * exp(ratio * (float(i) + 0.5) / float(STEPS));
        float ds = s * ratio / float(STEPS);
        vec3 p = u_obs + d * s;
        float k = dust(p) * ds;
        acc += emission(p) * ds * exp(-(tau + 0.5 * k) * EXT);
        tau += k;
    }
    vec3 clumps = vec3(0.0);
    for (int i = 0; i < MAX_CLUMPS; i++) {
        if (i >= u_nclump) break;
        vec3 rel = u_clump[i].xyz - u_obs;
        float r = u_clump[i].w;
        float t = dot(d, rel);
        float perp2 = max(0.0, dot(rel, rel) - t * t);
        clumps += u_disk_c * u_clump_amp[i].x * r * SQRT_PI * exp(-perp2 / (r * r)) * 0.5 * (1.0 + erf_as(t / r));
    }
    acc += clumps * exp(-tau * EXT);
    // Faint diffuse light is seen by the rods, which have no colour: keep the luminance, lose most of the hue.
    float luma = dot(acc, vec3(0.2126, 0.7152, 0.0722));
    f_color = vec4(mix(vec3(luma), acc, u_saturation) * u_gain, 1.0);
}
"""

# Resolved stars as energy-conserving point sprites: ``in_flux`` is colour * V flux (sky units); the sprite's
# Gaussian over its disc integrates to the star's flux times ``u_flux_scale``.
# Brighter stars spread wider (the eye's and a lens's scatter) but keep their energy. No twinkling: no air.
ASTRO_STARS_VS = """
#version 330 core
uniform mat4 u_vp_rot;
uniform float u_flux_scale;   // scene energy (radiance x pixels) per unit flux (sim.sky.star_flux_scale)
uniform float u_px;           // sprite size of a faint star, pixels
uniform float u_spread_ref;   // energy at which sprites start to grow
uniform float u_energy_cap;   // the brightest a point can be drawn (sim.sky.BRIGHTEST_DRAWN)
""" + RELATIVITY + """
in vec3 in_dir;
in vec3 in_flux;
out vec3 v_color;
void main() {
    vec3 d = normalize(in_dir);
    vec3 c = in_flux;
    if (u_beta > 1e-4) {
        float D;
        d = observed_dir(d, D);
        c = doppler(c, D);
    }
    vec3 e = c * u_flux_scale;
    float energy = dot(e, vec3(0.2126, 0.7152, 0.0722));
    if (energy > u_energy_cap) {
        e *= u_energy_cap / energy;
        energy = u_energy_cap;
    }
    float size = u_px * clamp(pow(max(energy / u_spread_ref, 1.0), 0.3), 1.0, 6.0);
    vec4 p = u_vp_rot * vec4(d * 1000.0, 1.0);
    gl_Position = p.xyww;
    gl_PointSize = size;
    // The disc's Gaussian exp(-4 r^2) integrates to 0.1926 size^2 pixels.
    v_color = e / (0.1926 * size * size);
}
"""

ASTRO_STARS_FS = """
#version 330 core
in vec3 v_color;
out vec4 f_color;
void main() {
    vec2 q = gl_PointCoord * 2.0 - 1.0;
    float r = dot(q, q);
    if (r > 1.0) discard;
    f_color = vec4(v_color * exp(-r * 4.0), 1.0);
}
"""

# Additive camera-facing effects (glows, beams, sparks): pre-expanded quads.
FX_VS = """
#version 330 core
uniform mat4 u_vp;
in vec3 in_pos;
in vec2 in_uv;
in vec4 in_color;  // linear rgb * intensity, shape
out vec2 v_uv;
out vec4 v_color;
void main() {
    v_uv = in_uv;
    v_color = in_color;
    gl_Position = u_vp * vec4(in_pos, 1.0);
}
"""

FX_FS = """
#version 330 core
uniform float u_time;
in vec2 v_uv;
in vec4 v_color;
out vec4 f_color;

// The mining beam: a white-hot core inside a coloured sheath, energy pulses running down its length,
// a wobble that never moves the ends, and a flare where it leaves the lens. Shape 4 + length / 1000
// carries the beam's world length so the pulses keep their spacing however long the beam is.
vec3 mining_beam(vec2 q, float u, float len) {
    float x = u * len;
    float t = u_time;
    float ends = sin(clamp(u, 0.0, 1.0) * 3.14159);
    float wob = (sin(x * 0.21 - t * 13.0) * 0.75 + sin(x * 0.57 + t * 23.0) * 0.25) * 0.09 * ends;
    float y = q.y - wob;
    // Pulses travel outwards from the ship; a second, slower train beats against them.
    float pulse = pow(0.5 + 0.5 * sin(x * 0.55 - t * 60.0), 3.0);
    float surge = 0.5 + 0.5 * sin(x * 0.12 - t * 21.0);
    float ripple = 0.5 + 0.5 * sin(x * 2.1 - t * 95.0 + sin(x * 0.7) * 2.0);
    float sheath_w = 3.5 - 1.5 * pulse;  // pulses swell the sheath
    float sheath = exp(-y * y * sheath_w) * (0.25 + 0.35 * surge + 0.55 * pulse);
    float core = exp(-y * y * 70.0) * (1.6 + 0.6 * ripple);
    float hot = exp(-y * y * 18.0) * (0.5 + 0.8 * pulse);
    // Square caps (the end glows hide them) with a short fade, and a flare at the lens.
    float caps = smoothstep(0.0, 0.015, u) * smoothstep(1.0, 0.985, u);
    float lens = exp(-u * len * 0.5);
    vec3 tint = v_color.rgb;
    float lum = max(max(tint.r, tint.g), tint.b);
    vec3 white = vec3(lum);
    return (tint * sheath + mix(tint, white, 0.6) * hot + white * 1.15 * core) * caps * (1.0 + lens * 0.8);
}

void main() {
    vec2 q = v_uv * 2.0 - 1.0;
    if (v_color.a > 3.5) {
        f_color = vec4(mining_beam(q, v_uv.x, (v_color.a - 4.0) * 1000.0), 1.0);
        return;
    }
    float a;
    if (v_color.a < 0.5) {
        float r = dot(q, q);
        a = exp(-r * 3.5) * smoothstep(1.0, 0.6, r);
    } else if (v_color.a < 1.5) {
        a = exp(-q.y * q.y * 5.0) * smoothstep(1.0, 0.75, abs(q.x));
    } else if (v_color.a > 2.5) {
        // Tapered jet: full at the nozzle (u = 0), narrowing and fading to the tip.
        float u = clamp(v_uv.x, 0.0, 1.0);
        a = exp(-q.y * q.y * (4.0 + u * 14.0)) * pow(1.0 - u, 1.6) * smoothstep(0.0, 0.06, u + 0.02);
    } else {
        float r = length(q);
        a = smoothstep(1.0, 0.85, r) * smoothstep(0.6, 0.85, r);
    }
    f_color = vec4(v_color.rgb * a, 1.0);
}
"""

# Thin lines and rings in the plane (orbits, shields): alpha blended.
RING_VS = """
#version 330 core
uniform mat4 u_vp;
uniform mat4 u_model;
in vec2 in_pos;  // x = angle (0..1), y = -1 inner / +1 outer
uniform float u_radius;
uniform float u_half_width;
out float v_edge;
out vec3 v_world;
void main() {
    float a = in_pos.x * 6.2831853;
    float r = u_radius + in_pos.y * u_half_width;
    v_edge = in_pos.y;
    vec4 wp = u_model * vec4(cos(a) * r, 0.0, sin(a) * r, 1.0);
    v_world = wp.xyz;
    gl_Position = u_vp * wp;
}
"""

RING_FS = """
#version 330 core
uniform vec4 u_color;
in float v_edge;
out vec4 f_color;
void main() {
    float a = 1.0 - smoothstep(0.4, 1.0, abs(v_edge));
    f_color = vec4(u_color.rgb, u_color.a * a);
}
"""

# Planetary rings: a flat annulus with procedural bands, lit from the star.
DISC_FS = """
#version 330 core
""" + NOISE_TEX + RING_PROFILE + """
uniform vec4 u_color;
uniform vec3 u_color2;
uniform float u_seed;
uniform vec3 u_light_color;
uniform vec3 u_light_dir;
uniform vec3 u_eye;
uniform vec3 u_centre;         // the planet's centre
uniform float u_planet_radius; // 0: no planet to shade the rings
uniform vec3 u_normal;         // the ring plane's normal
in float v_edge;
in vec3 v_world;
out vec4 f_color;
void main() {
    float t = v_edge * 0.5 + 0.5;
    float bands = ring_bands(t, u_seed);
    float a = ring_alpha(t, bands);
    vec3 c = mix(u_color.rgb, u_color2, bands) * u_light_color * 0.32;
    vec3 l = normalize(u_light_dir);
    // The planet's shadow across the rings: does the way to the star pass through the planet?
    vec3 oc = v_world - u_centre;
    float along = dot(oc, l);
    float miss = sqrt(max(dot(oc, oc) - along * along, 0.0));
    float lit = along < 0.0 && u_planet_radius > 0.0 ? smoothstep(0.985, 1.03, miss / u_planet_radius) : 1.0;
    // Seen from the side the star doesn't light, the rings show only what passes through them: the dense
    // bands go dark and the thin ones glow.
    bool lit_side = dot(l, u_normal) * dot(u_eye - v_world, u_normal) >= 0.0;
    float through = lit_side ? 1.0 : 0.25 + 0.5 * (1.0 - bands * bands);
    f_color = vec4(c * (0.04 + 0.96 * lit) * through, a * u_color.a);
}
"""

# Soft volumetric-looking gas clouds: camera-facing billboard with fbm.
GAS_FS = """
#version 330 core
""" + NOISE_TEX + """
uniform vec3 u_c0;
uniform vec3 u_c1;
uniform float u_seed;
uniform float u_time;
in vec2 v_uv;
in vec4 v_color;
out vec4 f_color;
void main() {
    vec2 q = v_uv * 2.0 - 1.0;
    float r = length(q);
    vec3 p = vec3(q * 2.2, u_seed + u_time * 0.03);
    float n = fbm(p + fbm(p * 1.5, 3), 5);
    float a = smoothstep(1.0, 0.2, r) * smoothstep(0.35, 0.75, n);
    f_color = vec4(mix(u_c0, u_c1, n) * a * v_color.rgb, 1.0);
}
"""

# Terrain for planet surfaces: vertex colours with height and slope shading.
TERRAIN_VS = """
#version 330 core
uniform mat4 u_vp;
uniform vec3 u_offset;
in vec3 in_pos;
in vec3 in_normal;
in vec3 in_color;
in vec3 in_mat;
out vec3 v_pos;
out vec3 v_normal;
out vec3 v_color;
out vec3 v_mat;
out vec3 v_world;
out vec3 v_warp;               // the material borders' wobble, in tiles (xy), and how much of it to keep (z)
uniform sampler2D u_noise4;    // 4-channel tiling value noise
uniform vec4 u_pad_box;        // the landing pad's bounding box in table tiles (min xy, max xy)
uniform vec2 u_table;          // (margin tiles, table side)
uniform float u_tile_size;
uniform float u_mat_simple;
uniform sampler2D u_tiles;     // per tile: colour, layer * 4 + kind (kind 2: landing pad)
void main() {
    vec3 p = in_pos + u_offset;
    v_pos = p;
    v_world = in_pos;
    // Border wobble (texel periods 24 and 4 world units, vertices every 4: interpolating it is exact
    // enough, and keeps the pixel shader within an iGPU's fast register budget). Sampling noise a texel
    // per fraction of a unit made the borders fray into pixel speckles.
    vec2 wp = in_pos.xz;
    vec2 tp_grid = wp / u_tile_size + u_table.x;
    // The landing pad is built, not grown: the wobble fades out over the last two tiles before it, so
    // its edges follow the tile grid exactly while the ground around keeps its shape. (Only near the
    // pad's bounding box, and per vertex: a pixel shader can't afford this search.)
    float wobble = 1.0;
    vec2 out_box = max(max(u_pad_box.xy - tp_grid, tp_grid - u_pad_box.zw), 0.0);
    if (max(out_box.x, out_box.y) < 3.0) {
        float near = 4.0;  // distance to the nearest pad tile's edge, in tiles
        ivec2 base = ivec2(floor(tp_grid));
        int side = int(u_table.y) - 1;
        for (int j = -3; j <= 3; j++)
            for (int i = -3; i <= 3; i++) {
                ivec2 t = base + ivec2(i, j);
                float code = texelFetch(u_tiles, clamp(t, ivec2(0), ivec2(side)), 0).a + 0.5;
                if (mod(floor(code), 4.0) == 2.0) {
                    vec2 gap = max(max(vec2(t) - tp_grid, tp_grid - vec2(t) - 1.0), 0.0);
                    near = min(near, max(gap.x, gap.y));
                }
            }
        wobble = clamp((near - 0.15) * 0.5, 0.0, 1.0);
    }
    vec2 warp = (textureLod(u_noise4, wp / (256.0 * 24.0), 0.0).xy - 0.5) * 1.6;
    if (u_mat_simple < 0.5)
        warp += textureLod(u_noise4, wp / (256.0 * 4.0) + 0.37, 0.0).zw - 0.5;
    v_warp = vec3(warp * wobble, wobble);
    v_normal = in_normal;
    v_color = in_color;
    v_mat = in_mat;
    gl_Position = u_vp * vec4(p, 1.0);
}
"""

TERRAIN_FS = """
#version 330 core
""" + NOISE + LIGHTING + """
uniform float u_time;
uniform vec3 u_fog;
uniform float u_fog_density;
uniform sampler2D u_noise;  // tiling value noise (bilinear random), far cheaper than hashing per pixel
// Baked ground materials (gfx/materials.py): albedo, height, normal xy per layer.
uniform sampler2DArray u_mats;
uniform sampler2DArray u_mats_n;   // the texture pack's normal maps (unit 14), when u_pack is 1
uniform float u_pack;              // 1: u_mats holds the pack's albedo + height (RG) and u_mats_n its normals
uniform vec2 u_mat_shift;          // where this zone starts in the pack's materials
uniform sampler2D u_tiles;     // per tile of the padded zone table (texelFetch): colour, layer * 4 + kind
uniform sampler2D u_noise4;    // 4-channel tiling value noise (terrain border wobble)
in vec3 v_warp;                // the coarse wobble, from the vertices, and how much to keep (z)
uniform float u_mat_ready;     // 0 until the zone's materials exist: plain noise detail instead
uniform vec2 u_table;          // (margin tiles, table side)
uniform vec4 u_pad_box;        // the landing pad's bounding box in table tiles (min xy, max xy)
uniform float u_tile_size;
uniform float u_mat_span;      // world units per material texture
uniform float u_rock_layer;
uniform vec3 u_mat_lo[10];
uniform vec3 u_mat_hi[10];
uniform vec2 u_mat_rough[10];
uniform float u_mat_simple;    // 1 on low quality: one material fetch per pixel, hard borders, no side projection
in vec3 v_pos;
in vec3 v_normal;
in vec3 v_color;
in vec3 v_mat;
in vec3 v_world;
out vec4 f_color;
float tnoise(vec3 p) {
    // Planar lookups blended by the surface slope, so cliffs get detail too.
    vec3 w = abs(normalize(v_normal));
    float top = texture(u_noise, p.xz).r;
    float side = texture(u_noise, p.xy + p.zy * 0.71).r;
    return mix(side, top, smoothstep(0.35, 0.75, w.y));
}
float tfbm(vec3 p, int octaves) {
    float a = 0.5, s = 0.0;
    for (int i = 0; i < 4; i++) {
        if (i >= octaves) break;
        s += a * tnoise(p);
        p = p * 2.03 + vec3(0.37, 0.11, 0.61);
        a *= 0.5;
    }
    return s;  // same range as fbm()
}
// Per tile: colour (rgb) and layer * 4 + kind (2 landing pad, 1 crystal, 0 anything else).
vec4 tile_raw(ivec2 t) { return texelFetch(u_tiles, clamp(t, ivec2(0), ivec2(int(u_table.y) - 1)), 0); }
int tile_layer(vec4 v) { return int(v.a + 0.5) / 4; }
int tile_kind(vec4 v) { int code = int(v.a + 0.5); return code - (code / 4) * 4; }
float tile_metal(vec4 v) { int k = tile_kind(v); return k == 2 ? 0.35 : (k == 1 ? 0.1 : 0.0); }
// Accumulates height-blended material samples. Plain variables, not arrays: indexed local arrays spill to
// scratch memory on some GPUs (Intel), which costs more than the sampling itself.
struct Blend { vec4 m; vec3 bump; vec3 col; float rough; float w; };
void add_mat(inout Blend b, int layer, vec4 m, float w, vec3 tint) {
    b.m += m * w;
    b.bump += vec3(m.b * 2.0 - 1.0, 0.0, m.a * 2.0 - 1.0) * w;
    b.col += mix(u_mat_lo[layer], u_mat_hi[layer], m.r) * tint * w;
    b.rough += mix(u_mat_rough[layer].x, u_mat_rough[layer].y, m.g) * w;
    b.w += w;
}
// Explicit gradients: the lookups sit in branches that differ between neighbouring pixels (tile borders,
// slopes, the water line), where implicit derivatives are undefined and the GPU picks a mip level at random.
// That made the ground, the 8K pack's above all, sparkle along every border as the camera moved.
vec4 mat_at(int layer, vec2 uv, vec2 gx, vec2 gy) {
    vec3 c = vec3(uv + u_mat_shift, float(layer));
    vec4 m = textureGrad(u_mats, c, gx, gy);
    if (u_pack > 0.5) m.ba = textureGrad(u_mats_n, c, gx, gy).rg;
    return m;
}
float mat_height_lod(int layer, vec2 uv, float lod) { return textureLod(u_mats, vec3(uv + u_mat_shift, float(layer)), lod).g; }
void main() {
    vec3 n = normalize(v_normal);
    float dist = length(v_pos - u_eye);
    float inv_span = 1.0 / max(u_mat_span, 1e-3);
    vec3 wdx = dFdx(v_world) * inv_span, wdy = dFdy(v_world) * inv_span;  // uniform control flow here
    vec3 albedo;
    float rough = v_mat.y;
    float metal = v_mat.x;
    vec3 emissive = vec3(0.0);
    if (u_mat_ready > 0.5 && v_mat.z < 0.5) {
        // Which tiles' materials meet here: the four nearest tile centres, with borders pushed around by
        // low-frequency noise so they don't follow the grid.
        vec2 wp = v_world.xz;
        // Two scales: broad swings, and a tile-sized wobble that rounds off lone tiles.
        bool simple = u_mat_simple > 0.5;
        vec2 tp = wp / u_tile_size + u_table.x + v_warp.xy;
        if (!simple && dist < 70.0)  // a finer ripple so near edges never run straight along the grid
            tp += (texture(u_noise4, wp / (256.0 * 1.3) + 0.61).xy - 0.5) * (0.4 * v_warp.z);
        // Two materials at most: this tile's and the neighbour across the nearest border, blended only
        // near that border. (Blending all four neighbours made pixel groups diverge and cost ~4 ms more
        // on an iGPU for corners nobody notices.)
        vec2 cell = floor(tp);
        vec2 d = tp - cell - 0.5;                       // -0.5..0.5 inside the tile
        bool alongx = abs(d.x) > abs(d.y);
        ivec2 c = ivec2(cell);
        ivec2 step_ = alongx ? ivec2(d.x > 0.0 ? 1 : -1, 0) : ivec2(0, d.y > 0.0 ? 1 : -1);
        float edge = 0.5 - max(abs(d.x), abs(d.y));     // distance to that border, in tiles
        // Each tile's own colour comes with it, blended across the same border as its material (not
        // smeared across the whole tile by vertex interpolation).
        vec4 r0 = tile_raw(c);
        int i0 = tile_layer(r0);
        // Steep ground is rock. The simple path just swaps the layer: no extra fetch, but cliffs smear.
        float steep = smoothstep(0.42, 0.72, 1.0 - n.y);
        if (simple && steep > 0.5) i0 = int(u_rock_layer);
        vec4 r1 = r0;
        if (!simple && edge < 0.3) r1 = tile_raw(c + step_);
        int i1 = simple ? i0 : tile_layer(r1);
        bool differ = r1 != r0;
        bool crisp = tile_kind(r0) == 2 || tile_kind(r1) == 2;  // either side of the pad's edge: a clean cut
        vec2 uv = wp / u_mat_span;
        Blend b = Blend(vec4(0.0), vec3(0.0), vec3(0.0), 0.0, 0.0);
        vec4 m0 = mat_at(i0, uv, wdx.xz, wdy.xz);
        float w1 = 0.0;
        if (differ && dist < 220.0) {
            // The border follows this material's own relief (cracks, pebbles, ripples) instead of the tile
            // grid, from a blurred mip (the fine texels made it fray into pixel speckles).
            if (!crisp) edge += (mat_height_lod(i0, uv, 4.0) - 0.5) * 0.45;
            w1 = crisp ? 0.5 * smoothstep(0.04, 0.0, edge) : 0.5 * smoothstep(0.22, -0.05, edge);
        }
        bool near1 = false;  // the neighbour's material is the stronger one here
        if (w1 > 0.0) {
            vec4 m1 = i1 == i0 ? m0 : mat_at(i1, uv, wdx.xz, wdy.xz);
            float k0 = 1.0 - w1, k1 = w1;  // the pad: a clean cut
            if (!crisp) {
                // Height blend: the higher material wins near the border (sand settles between pebbles
                // instead of a soft cross-fade), from mostly blurred heights for the same reason.
                float h0 = mix(mat_height_lod(i0, uv, 3.0), m0.g, 0.3);
                float h1 = mix(mat_height_lod(i1, uv, 3.0), m1.g, 0.3);
                float s0 = (1.0 - w1) + h0 * 0.45, s1 = w1 + h1 * 0.45;
                float best = max(s0, s1);
                k0 = max(s0 - best + 0.2, 0.0);
                k1 = max(s1 - best + 0.2, 0.0);
            }
            // Each tile's own colour goes with its material, across the same border (not smeared across the
            // whole tile by vertex interpolation).
            add_mat(b, i0, m0, k0, r0.rgb);
            add_mat(b, i1, m1, k1, r1.rgb);
            near1 = k1 > k0;
        } else {
            add_mat(b, i0, m0, 1.0, r0.rgb);
        }
        b.m /= b.w; b.bump /= b.w; b.col /= b.w; b.rough /= b.w;
        // Slope shading the vertices used to carry: steep faces read as darker, greyer bare rock.
        float slope = sqrt(max(1.0 / max(n.y * n.y, 1e-4) - 1.0, 0.0));
        float steepv = clamp((slope - 0.7) * 0.8, 0.0, 1.0);
        float dim = (1.0 - steepv * 0.5) * (1.0 - 0.3 * steepv);
        b.col = b.col * dim + 0.05 * steepv * (1.0 - 0.3 * steepv) * dot(b.col, vec3(0.333));
        vec3 tint = vec3(1.0);  // already in b.col
        metal = tile_metal(near1 ? r1 : r0);
        // Otherwise rock is projected from the side so cliffs don't smear.
        if (!simple && steep > 0.0) {
            int R = int(u_rock_layer);
            vec3 a = abs(n);
            vec4 mx = mat_at(R, v_world.zy / u_mat_span, wdx.zy, wdy.zy);
            vec4 mz = mat_at(R, v_world.xy / u_mat_span, wdx.xy, wdy.xy);
            float bx = a.x / (a.x + a.z + 1e-4);
            vec4 rock = mix(mz, mx, bx);
            vec3 rbump = mix(vec3(mz.b * 2.0 - 1.0, mz.a * 2.0 - 1.0, 0.0) * sign(n.z),
                             vec3(0.0, mx.a * 2.0 - 1.0, mx.b * 2.0 - 1.0) * sign(n.x), bx);
            float k = clamp(steep * 1.4 - (b.m.g - rock.g) * 0.5, 0.0, 1.0);
            b.m = mix(b.m, rock, k);
            b.bump = mix(b.bump, rbump, k);
            b.col = mix(b.col, mix(u_mat_lo[R], u_mat_hi[R], rock.r), k);
            b.rough = mix(b.rough, mix(u_mat_rough[R].x, u_mat_rough[R].y, rock.g), k);
        }
        // Cavities darken a little (cheap ambient occlusion from the baked height).
        float cavity = mix(0.62, 1.0, smoothstep(0.05, 0.5, b.m.g));
        albedo = tint * b.col * cavity;
        rough = b.rough;
        n = normalize(n + b.bump);
        if (tile_kind(r0) == 2 && u_pad_box.z > u_pad_box.x) {
            // Pad markings, centred on the pad itself (the deck texture tiles; these don't): engine scorch
            // at the middle, a painted touchdown ring and target, and hazard stripes along the edge.
            vec2 lo = u_pad_box.xy, hi = u_pad_box.zw;
            vec2 pc = tp - v_warp.xy - (lo + hi) * 0.5;      // tiles from the pad's centre
            float R = 0.5 * min(hi.x - lo.x, hi.y - lo.y);
            float r = length(pc) / max(R, 1e-3);
            float aa = fwidth(r) * 1.5 + 1e-4;
            float burn = (1.0 - smoothstep(0.05, 0.62, r + 0.12 * (texture(u_noise, wp / 64.0).r - 0.5)));
            float ring = smoothstep(0.035 + aa, 0.035, abs(r - 0.78));
            float target = smoothstep(0.018 + aa, 0.018, abs(r - 0.3))
                         + smoothstep(0.012 * R + aa * R, 0.012 * R, min(abs(pc.x), abs(pc.y))) * step(r, 0.22);
            float edge = min(min(tp.x - v_warp.x - lo.x, hi.x - tp.x + v_warp.x), min(tp.y - v_warp.y - lo.y, hi.y - tp.y + v_warp.y));
            float band = 1.0 - smoothstep(0.32, 0.36, edge);
            float stripe = step(0.5, fract((pc.x + pc.y) * 1.25));
            vec3 paint = vec3(0.95, 0.72, 0.18);
            float worn = smoothstep(0.35, 0.75, texture(u_noise, wp / 9.0 + 0.3).r);   // paint scuffed by landings
            float marks = max(ring, min(target, 1.0)) * (1.0 - 0.5 * worn);
            albedo = mix(albedo, vec3(0.82, 0.82, 0.78), marks * 0.85);
            albedo = mix(albedo, mix(vec3(0.06), paint, stripe), band * (1.0 - 0.35 * worn));
            albedo *= mix(1.0, 0.32, burn);
            rough = mix(rough, 0.55, max(marks, band) * 0.6);
        }
    } else {
        // Detail noise costs most of this shader: fewer octaves where it can't be seen anyway.
        float detail = dist < 260.0 ? tfbm(v_world * 0.35 / 256.0, dist < 90.0 ? 4 : 2) : 0.5;
        albedo = v_color * (0.78 + 0.35 * detail + 0.1 * tnoise(v_world * 2.1 / 256.0));
    }
    if (v_mat.z > 0.5 && v_mat.z < 1.5) {          // water: animated normal, glossy
        float w = texture(u_noise, v_world.xz * 0.25 / 256.0 + vec2(u_time * 0.02, 0.0)).r + texture(u_noise, v_world.xz * 0.6 / 256.0 - vec2(0.0, u_time * 0.03)).r;
        n = normalize(n + vec3(w - 1.0, 0.0, tnoise(v_world * 2.1 / 256.0) - 0.5) * 0.25);
        rough = 0.08;
    } else if (v_mat.z > 1.5) {                     // lava: glowing cracks
        float detail = tfbm(v_world * 0.35 / 256.0, 2);
        float crack = smoothstep(0.08, 0.0, abs(tfbm((v_world * 0.12 + vec3(0.0, u_time * 0.05, 0.0)) / 256.0, dist < 200.0 ? 4 : 2) - 0.5));
        emissive = vec3(2.4, 0.55, 0.08) * (0.3 + 1.6 * crack) * (0.7 + 0.3 * sin(u_time * 2.0 + detail * 9.0));
    }
    vec3 c = shade(albedo, n, v_pos, metal, rough, emissive);
    float fog = 1.0 - exp(-dist * u_fog_density);
    // Aerial perspective: distance first softens and cools the colour, then the haze takes over; looking
    // towards the sun the haze glows with it (only where there is air to scatter in).
    vec3 haze = u_fog;
    float air = clamp(dot(u_fog, vec3(0.33)) * 4.0, 0.0, 1.0) * u_paint;
    if (air > 0.0) {
        float s = max(dot(v_pos - u_eye, u_light_dir), 0.0) / max(dist, 1e-3);
        float s2 = s * s;
        haze += u_light_color * (0.1 * s2 * s2 * s * air);
        float luma = dot(c, vec3(0.2126, 0.7152, 0.0722));
        c = mix(c, mix(vec3(luma), c, 0.75) * vec3(0.96, 0.99, 1.04), min(fog * 2.0, 1.0) * 0.3 * air);
    }
    f_color = vec4(mix(c, haze, fog), 1.0);
}
"""

FULLSCREEN_VS = """
#version 330 core
out vec2 v_uv;
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    v_uv = p;
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
"""

# The same at a chosen depth, so what is nearer hides it.
FULLSCREEN_FAR_VS = FULLSCREEN_VS.replace("out vec2 v_uv;", "out vec2 v_uv;\nuniform float u_depth;").replace(
    "0.0, 1.0);", "u_depth, 1.0);")

# A static cloud of glow puffs (instanced): billboards are expanded here, so the CPU only uploads once.
CLOUD_VS = """
#version 330 core
uniform mat4 u_vp;
uniform vec3 u_right;
uniform vec3 u_up;
uniform vec2 u_focus;
uniform float u_radius;
uniform float u_gain;
in vec2 in_corner;              // -1..1
in vec4 i_pos_size;             // x, h, z, size
in vec4 i_color_density;        // linear rgb, density
out vec2 v_uv;
out vec4 v_color;
void main() {
    vec2 d = i_pos_size.xz - u_focus;
    float fade = 1.0 - dot(d, d) / (u_radius * u_radius);
    float size = fade > 0.0 ? i_pos_size.w : 0.0;   // outside the radius: a degenerate quad
    vec3 p = i_pos_size.xyz + (u_right * in_corner.x + u_up * in_corner.y) * size;
    v_uv = in_corner * 0.5 + 0.5;
    v_color = vec4(i_color_density.rgb * u_gain * (0.25 + 0.75 * i_color_density.a) * max(fade, 0.0), 0.0);
    gl_Position = u_vp * vec4(p, 1.0);
}
"""

# Adds the half-resolution soft-glow buffer back onto the scene (bilinear upsampling).
SOFT_COMPOSITE_FS = """
#version 330 core
uniform sampler2D u_src;
in vec2 v_uv;
out vec4 f_color;
void main() {
    f_color = vec4(texture(u_src, v_uv).rgb, 1.0);
}
"""

# Bloom: 13-tap downsample (with a soft threshold on the first pass), tent upsample.
DOWN_FS = """
#version 330 core
uniform sampler2D u_src;
uniform vec2 u_texel;
uniform float u_threshold;  // < 0: no threshold
in vec2 v_uv;
out vec4 f_color;
vec3 s(vec2 o) {
    vec3 c = texture(u_src, v_uv + o * u_texel).rgb;
    // NaN/Inf from any shader would smear across the whole bloom chain: drop it here.
    return (any(isnan(c)) || any(isinf(c))) ? vec3(0.0) : min(c, vec3(64.0));
}
void main() {
    vec3 a = s(vec2(-2, 2)), b = s(vec2(0, 2)), c = s(vec2(2, 2));
    vec3 d = s(vec2(-2, 0)), e = s(vec2(0, 0)), f = s(vec2(2, 0));
    vec3 g = s(vec2(-2, -2)), h = s(vec2(0, -2)), i = s(vec2(2, -2));
    vec3 j = s(vec2(-1, 1)), k = s(vec2(1, 1)), l = s(vec2(-1, -1)), m = s(vec2(1, -1));
    vec3 col = e * 0.125 + (a + c + g + i) * 0.03125 + (b + d + f + h) * 0.0625 + (j + k + l + m) * 0.125;
    if (u_threshold >= 0.0) {
        float br = max(col.r, max(col.g, col.b));
        float soft = clamp(br - u_threshold + 0.5, 0.0, 1.0);
        soft = soft * soft * 0.5;
        float w = max(soft, br - u_threshold) / max(br, 1e-4);
        col *= w;
        col = min(col, vec3(64.0));
    }
    f_color = vec4(col, 1.0);
}
"""

UP_FS = """
#version 330 core
uniform sampler2D u_src;
uniform vec2 u_texel;
uniform float u_radius;
in vec2 v_uv;
out vec4 f_color;
void main() {
    vec2 o = u_texel * u_radius;
    vec3 c = texture(u_src, v_uv).rgb * 4.0;
    c += (texture(u_src, v_uv + vec2(-o.x, 0)).rgb + texture(u_src, v_uv + vec2(o.x, 0)).rgb
        + texture(u_src, v_uv + vec2(0, -o.y)).rgb + texture(u_src, v_uv + vec2(0, o.y)).rgb) * 2.0;
    c += texture(u_src, v_uv + vec2(-o.x, -o.y)).rgb + texture(u_src, v_uv + vec2(o.x, -o.y)).rgb
       + texture(u_src, v_uv + vec2(-o.x, o.y)).rgb + texture(u_src, v_uv + vec2(o.x, o.y)).rgb;
    f_color = vec4(c / 16.0, 1.0);
}
"""

# Eye adaptation (``GLWindow``): the scene's centre-weighted mean luminance at low resolution (red: weight x
# luminance, green: weight; averaged down the mipmaps to one texel) ...
LUM_FS = """
#version 330 core
uniform sampler2D u_scene;
uniform vec2 u_step;      // source texels between taps
in vec2 v_uv;
out vec4 f_color;
void main() {
    float sum = 0.0;
    for (int y = 0; y < 4; y++) {
        for (int x = 0; x < 4; x++) {
            vec3 c = texture(u_scene, v_uv + (vec2(x, y) - 1.5) * u_step).rgb;
            // A star's disc or a glint must not decide the exposure alone; NaNs never.
            float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
            sum += (isnan(l) || isinf(l)) ? 0.0 : min(l, 4.0);
        }
    }
    vec2 q = v_uv - 0.5;
    float w = 0.25 + exp(-dot(q, q) / (2.0 * 0.18 * 0.18));  // the eye looks where the camera looks
    f_color = vec4(w * sum / 16.0, w, 0.0, 1.0);
}
"""

# ... and the adapted exposure, one texel kept on the GPU from frame to frame: it moves towards
# key / luminance within the scene's range, quickly to brighter light (the pupil), slowly to darker (the
# retina). Manual: the dark-adapted end of the range.
ADAPT_FS = """
#version 330 core
uniform sampler2D u_lum;
uniform sampler2D u_prev;
uniform float u_level;    // the 1x1 mip level of u_lum
uniform vec2 u_range;     // exposure limits (1, 1 where the scene does not adapt)
uniform float u_key;
uniform float u_dt;
uniform float u_manual;
out vec4 f_color;
void main() {
    vec2 lw = textureLod(u_lum, vec2(0.5), u_level).rg;
    float lum = lw.x / max(lw.y, 1e-6);
    float target = u_manual > 0.5 ? u_range.y : clamp(u_key / max(lum, 1e-6), u_range.x, u_range.y);
    float prev = texture(u_prev, vec2(0.5)).r;
    if (!(prev > 0.0) || isinf(prev)) {
        f_color = vec4(target, 0.0, 0.0, 1.0);
        return;
    }
    float tau = target < prev ? 0.35 : 2.2;
    float k = 1.0 - exp(-u_dt / tau);
    f_color = vec4(exp(mix(log(prev), log(target), k)), 0.0, 0.0, 1.0);
}
"""

# Final: exposure, bloom, ACES filmic tone mapping, vignette, optional background blur, sRGB.
POST_FS = """
#version 330 core
uniform sampler2D u_scene;
uniform sampler2D u_bloom;
uniform sampler2D u_bloom_wide;  // a coarser bloom level: smooth source for the streak
uniform float u_bloom_strength;
uniform float u_exposure;
uniform sampler2D u_adapt;  // the eye's adapted exposure (1x1, ADAPT_FS)
uniform float u_blur;       // 0..1: menus over the game blur and dim it
uniform float u_fade;       // 0..1: fade to black (transitions)
uniform vec3 u_flash;       // full-screen flash (jump arrival, damage)
uniform float u_time;
uniform float u_flare;      // 0..1: lens ghosts and a horizontal streak from the bloom (quality)
uniform float u_aberration; // 0..1: colour fringing towards the screen edges (quality)
uniform float u_grade;      // 0..1: colour grade (cool shadows, warm highlights, a little contrast)
uniform vec2 u_aspect;      // (width / height, 1)
uniform sampler2D u_flare_tex;  // lens ghosts and streak, computed at low resolution (FLARE_FS)
uniform sampler2D u_shafts_tex; // light shafts from a star, at low resolution (SHAFTS_FS)
uniform float u_shafts;     // 0: none
uniform float u_grain;      // 0..1: film grain (the cinematic style)
uniform float u_vignette;   // darkening towards the corners
uniform float u_letterbox;  // 0: none; else the picture's half-height in uv (bars above and below)
in vec2 v_uv;
out vec4 f_color;
vec3 aces(vec3 x) {
    const float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}
float rnd(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
vec3 bloom_at(vec2 uv) {
    vec2 inside = step(vec2(0.0), uv) * step(uv, vec2(1.0));
    return texture(u_bloom, uv).rgb * inside.x * inside.y;
}
void main() {
    vec2 q = v_uv - 0.5;
    vec3 hdr;
    if (u_aberration > 0.0) {
        // Under a pixel even in the corners: stronger fringing smears every background star into a rainbow dash.
        vec2 shift = q * dot(q, q) * 0.0035 * u_aberration;
        hdr = vec3(texture(u_scene, v_uv + shift).r, texture(u_scene, v_uv).g, texture(u_scene, v_uv - shift).b);
    } else {
        hdr = texture(u_scene, v_uv).rgb;
    }
    if (u_blur > 0.0) {
        vec3 blurred = textureLod(u_scene, v_uv, 4.0).rgb * 0.5 + textureLod(u_scene, v_uv, 5.0).rgb * 0.5;
        hdr = mix(hdr, blurred, u_blur);
    }
    vec3 bloom = texture(u_bloom, v_uv).rgb;
    hdr += bloom * u_bloom_strength;
    if (u_flare > 0.0 && u_bloom_strength > 0.0) {
        hdr += texture(u_flare_tex, v_uv).rgb;
    }
    if (u_shafts > 0.0) {
        hdr += texture(u_shafts_tex, v_uv).rgb * u_shafts;
    }
    hdr += u_flash;
    vec3 c = aces(hdr * u_exposure * texture(u_adapt, vec2(0.5)).r);
    if (u_grade > 0.0) {
        // The film grade: vibrance (muted colours gain more saturation than vivid ones: painterly, not neon),
        // a teal-and-amber split tone (cool shadows, warm highlights), a filmic S-curve with a lifted toe so
        // space reads as a deep blue-black rather than a dead one, and the highlights' roll-off kept soft.
        float luma = dot(c, vec3(0.2126, 0.7152, 0.0722));
        float sat = max(c.r, max(c.g, c.b)) - min(c.r, min(c.g, c.b));
        vec3 graded = mix(vec3(luma), c, 1.10 + 0.22 * (1.0 - smoothstep(0.0, 0.45, sat)));
        float shadow = 1.0 - smoothstep(0.0, 0.45, luma);
        float light = smoothstep(0.35, 1.0, luma);
        graded += vec3(-0.012, 0.004, 0.026) * shadow * smoothstep(0.0, 0.05, luma + 0.01)  // teal shadows
                + vec3(0.030, 0.010, -0.024) * light;                                       // amber highlights
        graded = mix(graded, graded * graded * (3.0 - 2.0 * graded), 0.22);  // S-curve: contrast
        graded += vec3(0.0010, 0.0015, 0.0030) * (1.0 - smoothstep(0.0, 0.08, luma));  // lifted, blue toe
        c = mix(c, clamp(graded, 0.0, 1.0), u_grade);
    }
    c *= 1.0 - dot(q, q) * u_vignette;

    c *= 1.0 - u_blur * 0.45;
    if (u_letterbox > 0.0 && abs(v_uv.y - 0.5) > u_letterbox) {
        c = vec3(0.0);
    }
    c = pow(c, vec3(1.0 / 2.2));
    if (u_grain > 0.0) {
        // Film grain, on the displayed values: animated, a little coarser than a pixel, strongest in the
        // mid-tones as on film stock, and barely there in the black of space.
        float luma = dot(c, vec3(0.2126, 0.7152, 0.0722));
        vec2 cell = floor(v_uv * vec2(textureSize(u_scene, 0)) * 0.7);
        float g = rnd(cell + fract(u_time * 13.7) * 91.0) + rnd(cell * 1.3 + 7.0 + fract(u_time * 7.3) * 53.0) - 1.0;
        c += g * u_grain * 0.018 * (0.2 + 0.8 * (1.0 - abs(luma * 2.0 - 1.0)));
    }
    c += (rnd(v_uv * 913.0 + u_time) - 0.5) / 255.0;  // dither against banding
    f_color = vec4(c * (1.0 - u_fade), 1.0);
}
"""

# Lens ghosts and the anamorphic streak, drawn at a quarter of the 3D resolution: they only read the coarse
# bloom, so they are smooth, and at the screen's resolution they cost about 30 texture reads a pixel.
FLARE_FS = """
#version 330 core
uniform sampler2D u_bloom_wide;
uniform float u_anamorphic; // 0: the plain streak; the cinematic film look stretches it
uniform float u_glare;      // 0: none; star glare spikes (the cinematic style)
uniform float u_flare;
uniform float u_bloom_strength;
uniform vec2 u_aspect;
in vec2 v_uv;
out vec4 f_color;
void main() {
    vec2 q = v_uv - 0.5;
    // Ghosts: only very bright light (stars, flares) away from the centre, mirrored through the centre at
    // a few scales and tinted like lens coatings. Sources near the centre (the ship's own engines) cast none.
    vec3 ghosts = vec3(0.0);
    float scales[3] = float[3](0.55, 1.3, -0.35);
    vec3 tints[3] = vec3[3](vec3(0.35, 0.55, 1.0), vec3(1.0, 0.6, 0.35), vec3(0.5, 1.0, 0.7));
    for (int i = 0; i < 3; i++) {
        vec2 src = -q * scales[i];
        float away = smoothstep(0.18, 0.42, length(src * u_aspect));
        // The coarse bloom level keeps ghosts soft: a long bright beam must not leave a sharp mirrored line.
        ghosts += max(texture(u_bloom_wide, 0.5 + src).rgb - 1.2, 0.0) * tints[i] * away;
    }
    ghosts *= smoothstep(0.7, 0.05, length(q * u_aspect)) * 0.025;
    // Anamorphic streak: a thin horizontal smear of the very brightest light, blue-tinted, long and tapering
    // (``u_anamorphic`` lengthens it in the cinematic film look).
    // Taps closer than the coarse bloom's texel, so the streak is a smooth line and not a row of dots.
    vec3 streak = vec3(0.0);
    float reach = 0.006 * (1.0 + u_anamorphic * 0.6);
    float wsum = 0.0;
    for (int i = 1; i <= 20; i++) {
        float o = float(i) * reach;
        float w = exp(-float(i) * 0.14);
        wsum += w;
        streak += (max(texture(u_bloom_wide, v_uv + vec2(o, 0.0)).rgb - 1.5, 0.0)
                 + max(texture(u_bloom_wide, v_uv - vec2(o, 0.0)).rgb - 1.5, 0.0)) * w;
    }
    streak *= vec3(0.45, 0.7, 1.2) * 0.03 * 3.5 / wsum * (1.0 + u_anamorphic * 0.4);
    // Star glare: four diffraction spikes from the brightest points (a camera's aperture blades).
    vec3 glare = vec3(0.0);
    if (u_glare > 0.0) {
        vec2 dirs[2] = vec2[2](vec2(0.7071, 0.7071), vec2(0.7071, -0.7071));
        for (int k = 0; k < 2; k++) {
            vec2 dv = dirs[k] / u_aspect;
            for (int i = 1; i <= 7; i++) {
                float o = float(i) * 0.011;
                float w = exp(-float(i) * 0.38);
                glare += (max(texture(u_bloom_wide, v_uv + dv * o).rgb - 2.0, 0.0)
                        + max(texture(u_bloom_wide, v_uv - dv * o).rgb - 2.0, 0.0)) * w;
            }
        }
        glare *= 0.035 * u_glare;
    }
    f_color = vec4((ghosts + streak + glare) * u_flare * u_bloom_strength / 0.21, 1.0);
}
"""

# Light shafts (the cinematic style): from each pixel, march towards the star on screen through the bright
# part of the image near it (bloom level 0), so whatever stands in front of the star (a planet's limb, a ship,
# a rock) cuts dark lanes through its rays. Drawn at a quarter of the 3D resolution.
SHAFTS_FS = """
#version 330 core
uniform sampler2D u_bright;
uniform vec2 u_light;     // the star's position on screen (uv)
uniform float u_radius;   // the size of the bright region around it that casts rays (uv, along the height)
uniform vec2 u_aspect;
in vec2 v_uv;
out vec4 f_color;
float rnd(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
void main() {
    const int N = 48;
    vec2 stepv = (v_uv - u_light) * (0.92 / float(N));
    vec2 uv = v_uv;  // no jitter: at this resolution its noise would show as blotches once stretched
    vec3 acc = vec3(0.0);
    float decay = 1.0;
    for (int i = 0; i < N; i++) {
        uv -= stepv;
        vec2 dd = (uv - u_light) * u_aspect;  // in heights
        float m = exp(-dot(dd, dd) / (u_radius * u_radius));
        acc += max(texture(u_bright, uv).rgb - 1.5, 0.0) * m * decay;
        decay *= 0.968;
    }
    f_color = vec4(acc / float(N), 1.0);
}
"""

# The cinematic camera (cutscenes, the title screen): motion blur from the camera's turn since the last frame
# (each pixel's view direction, seen through the last frame's camera: exact for a turning camera and for
# everything far away, which in space is nearly everything), then depth of field around the subject's
# distance, from the scene's depth (reversed-Z: near / distance; else the standard depth range).
CINE_FS = """
#version 330 core
uniform sampler2D u_scene;
uniform sampler2D u_depth;
uniform vec3 u_right;
uniform vec3 u_up;
uniform vec3 u_forward;
uniform vec2 u_tan;
uniform vec3 u_prev_right;
uniform vec3 u_prev_up;
uniform vec3 u_prev_forward;
uniform float u_motion;   // shutter (fraction of a frame); 0: no motion blur
uniform float u_focus;    // distance in focus (m); 0: no depth of field
uniform float u_aperture; // circle of confusion at infinity (fraction of the height)
uniform float u_near;
uniform float u_far;
uniform int u_reversed;
uniform vec2 u_texel;
in vec2 v_uv;
out vec4 f_color;
float rnd(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
float distance_at(vec2 uv) {
    float d = texture(u_depth, uv).r;
    if (u_reversed == 1) return d <= 0.0 ? 1e30 : u_near / d;
    float z = d * 2.0 - 1.0;
    return 2.0 * u_near * u_far / max(1e-6, u_far + u_near - z * (u_far - u_near));
}
float coc(vec2 uv) {  // radius in uv along the height
    float dist = distance_at(uv);
    return min(1.0, abs(1.0 - u_focus / dist)) * u_aperture;
}
void main() {
    vec2 ndc = v_uv * 2.0 - 1.0;
    vec3 c = texture(u_scene, v_uv).rgb;
    float aspect = u_tan.x / u_tan.y;
    if (u_motion > 0.0) {
        vec3 d = normalize(u_forward + u_right * ndc.x * u_tan.x + u_up * ndc.y * u_tan.y);
        float z = dot(d, u_prev_forward);
        if (z > 0.05) {
            vec2 prev = vec2(dot(d, u_prev_right) / (z * u_tan.x), dot(d, u_prev_up) / (z * u_tan.y));
            vec2 vel = (ndc - prev) * 0.5 * u_motion;  // uv the pixel moved during the shutter
            float len = length(vel);
            if (len > 0.06) vel *= 0.06 / len;
            if (length(vel / u_texel) > 0.75) {
                vec3 acc = c;
                float j = rnd(v_uv * 557.0);
                for (int i = 1; i <= 8; i++) {
                    float t = (float(i) - j) / 8.0 - 0.5;
                    acc += texture(u_scene, v_uv + vel * t).rgb;
                }
                c = acc / 9.0;
            }
        }
    }
    if (u_focus > 0.0) {
        float r = coc(v_uv);
        if (r * u_tan.y > 0.0 && r / u_texel.y > 0.6) {
            // A golden-angle disc of 24 taps; a tap nearer than the pixel and sharp does not bleed into it.
            vec3 acc = c;
            float wsum = 1.0;
            float here = distance_at(v_uv);
            for (int i = 1; i <= 24; i++) {
                float a = float(i) * 2.39996;
                float rr = sqrt(float(i) / 24.0) * r;
                vec2 o = vec2(cos(a) / aspect, sin(a)) * rr;
                vec2 uv = v_uv + o;
                float rs = coc(uv);
                float w = distance_at(uv) < here ? smoothstep(0.0, r, rs + u_texel.y) : 1.0;
                acc += texture(u_scene, uv).rgb * w;
                wsum += w;
            }
            c = acc / wsum;
        }
    }
    f_color = vec4(c, 1.0);
}
"""

# The finished image, drawn below the screen's resolution, stretched to the screen: bilinear, then
# contrast-adaptive sharpening (after AMD's CAS): strong where neighbours are alike, gentle across edges
# that are already contrasty, so there are no halos.
UPSCALE_FS = """
#version 330 core
uniform sampler2D u_src;
uniform vec2 u_texel;    // 1 / the source's size
uniform float u_sharpen; // 0..1
uniform float u_time;
in vec2 v_uv;
out vec4 f_color;
float rnd(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
void main() {
    vec3 c = texture(u_src, v_uv).rgb;
    if (u_sharpen > 0.0) {
        vec3 n = texture(u_src, v_uv + vec2(0.0, u_texel.y)).rgb;
        vec3 s = texture(u_src, v_uv - vec2(0.0, u_texel.y)).rgb;
        vec3 e = texture(u_src, v_uv + vec2(u_texel.x, 0.0)).rgb;
        vec3 w = texture(u_src, v_uv - vec2(u_texel.x, 0.0)).rgb;
        vec3 lo = min(c, min(min(n, s), min(e, w)));
        vec3 hi = max(c, max(max(n, s), max(e, w)));
        vec3 amp = sqrt(clamp(min(lo, 1.0 - hi) / max(hi, vec3(1e-4)), 0.0, 1.0));
        vec3 wgt = -amp * mix(0.125, 0.2, u_sharpen);
        c = clamp((c + wgt * (n + s + e + w)) / (1.0 + 4.0 * wgt), 0.0, 1.0);
    }
    c += (rnd(v_uv * 1291.0 + u_time) - 0.5) / 255.0;  // dither the stretched 8-bit image
    f_color = vec4(c, 1.0);
}
"""

# The interface layer: straight-alpha RGBA from pygame, drawn over the tone-mapped image.
UI_FS = """
#version 330 core
uniform sampler2D u_ui;
in vec2 v_uv;
out vec4 f_color;
void main() {
    f_color = texture(u_ui, vec2(v_uv.x, 1.0 - v_uv.y));
}
"""
