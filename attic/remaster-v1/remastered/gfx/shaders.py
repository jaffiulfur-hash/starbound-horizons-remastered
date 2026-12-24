"""GLSL 330 core shader sources."""

LIT_VS = """
#version 330 core
uniform mat4 u_vp;
uniform mat4 u_model;
in vec3 in_pos;
in vec3 in_normal;
in vec3 in_color;
out vec3 v_normal;
out vec3 v_color;
out vec3 v_world;
void main() {
    vec4 world = u_model * vec4(in_pos, 1.0);
    v_world = world.xyz;
    v_normal = mat3(u_model) * in_normal;
    v_color = in_color;
    gl_Position = u_vp * world;
}
"""

# Instanced rocks: model matrix built in the shader from offset, scale, yaw and a fixed tumble.
ROCK_VS = """
#version 330 core
uniform mat4 u_vp;
in vec3 in_pos;
in vec3 in_color;
in vec3 i_offset;
in float i_scale;
in float i_yaw;
in float i_tilt;
in vec3 i_color;
in vec3 i_light;
out vec3 v_color;
out vec3 v_world;
out vec3 v_light;
void main() {
    float cy = cos(i_yaw), sy = sin(i_yaw);
    float ct = cos(i_tilt), st = sin(i_tilt);
    vec3 p = in_pos;
    p = vec3(p.x, p.y * ct - p.z * st, p.y * st + p.z * ct);   // tumble about X
    p = vec3(p.x * cy + p.z * sy, p.y, -p.x * sy + p.z * cy);  // yaw about Y
    vec3 world = i_offset + p * i_scale;
    v_world = world;
    v_color = in_color * i_color;
    v_light = i_light;
    gl_Position = u_vp * vec4(world, 1.0);
}
"""

_LIGHTING = """
uniform vec3 u_eye;
uniform vec3 u_light_color;
uniform vec3 u_ambient;
uniform vec3 u_rim;
uniform vec3 u_emissive;
vec3 shade(vec3 n, vec3 base, vec3 light_dir) {
    vec3 v = normalize(u_eye - v_world);
    float diffuse = max(dot(n, light_dir), 0.0);
    // Quantise the diffuse term a little: a nod to the original's banded sprite shading.
    diffuse = floor(diffuse * 6.0 + 0.5) / 6.0;
    vec3 h = normalize(light_dir + v);
    float spec = pow(max(dot(n, h), 0.0), 24.0) * 0.25;
    float rim = pow(1.0 - max(dot(n, v), 0.0), 3.0);
    return base * (u_ambient + u_light_color * diffuse) + u_light_color * spec + u_rim * rim + u_emissive;
}
"""

LIT_FS = """
#version 330 core
uniform vec3 u_light;
uniform int u_flat;
in vec3 v_normal;
in vec3 v_color;
in vec3 v_world;
out vec4 f_color;
""" + _LIGHTING + """
void main() {
    vec3 n = u_flat == 1 ? normalize(cross(dFdx(v_world), dFdy(v_world))) : normalize(v_normal);
    f_color = vec4(shade(n, v_color, normalize(u_light)), 1.0);
}
"""

ROCK_FS = """
#version 330 core
in vec3 v_color;
in vec3 v_world;
in vec3 v_light;
out vec4 f_color;
""" + _LIGHTING + """
void main() {
    vec3 n = normalize(cross(dFdx(v_world), dFdy(v_world)));
    f_color = vec4(shade(n, v_color, normalize(v_light)), 1.0);
}
"""

# Worlds: the original planet art (a lit-from-nowhere disc) is projected onto the sphere from above,
# so seen from the game's camera a planet shows exactly its 2D texture, now with real lighting.
PLANET_FS = """
#version 330 core
uniform sampler2D u_tex;
uniform sampler2D u_emit;
uniform int u_has_emit;
uniform int u_has_tex;
uniform vec3 u_flat_color;
uniform vec3 u_light;
uniform mat4 u_model_inv_rot;
in vec3 v_normal;
in vec3 v_color;
in vec3 v_world;
out vec4 f_color;
""" + _LIGHTING + """
void main() {
    vec3 n = normalize(v_normal);
    vec3 local = mat3(u_model_inv_rot) * n;
    vec2 uv = vec2(local.x, local.z) * 0.49 + 0.5;
    vec3 base = u_flat_color;
    if (u_has_tex == 1) {
        vec4 t = texture(u_tex, uv);
        base = mix(u_flat_color, t.rgb, t.a);
    }
    vec3 colour = shade(n, base, normalize(u_light));
    if (u_has_emit == 1) {
        vec4 e = texture(u_emit, uv);
        colour += e.rgb * e.a * 0.6;
    }
    f_color = vec4(colour, 1.0);
}
"""

STAR_FS = """
#version 330 core
uniform vec3 u_core;
uniform vec3 u_glow;
uniform vec3 u_eye;
uniform float u_time;
in vec3 v_normal;
in vec3 v_color;
in vec3 v_world;
out vec4 f_color;
void main() {
    vec3 n = normalize(v_normal);
    vec3 v = normalize(u_eye - v_world);
    float mu = max(dot(n, v), 0.0);
    float granules = 0.04 * sin(n.x * 23.0 + u_time * 0.7) * sin(n.z * 19.0 - u_time * 0.5);
    vec3 hot = mix(u_core, vec3(1.0), 0.45);
    vec3 colour = mix(mix(u_glow, u_core, 0.55), hot, pow(mu, 1.5)) * (0.75 + 0.25 * mu + granules);
    f_color = vec4(colour, 1.0);
}
"""

# Textured quads (sprites as billboards or laid on the plane) and soft additive effects.
SPRITE_VS = """
#version 330 core
uniform mat4 u_vp;
in vec3 in_pos;
in vec2 in_uv;
out vec2 v_uv;
void main() {
    v_uv = in_uv;
    gl_Position = u_vp * vec4(in_pos, 1.0);
}
"""

SPRITE_FS = """
#version 330 core
uniform sampler2D u_tex;
uniform float u_alpha;
in vec2 v_uv;
out vec4 f_color;
void main() {
    vec4 t = texture(u_tex, v_uv);
    if (t.a < 0.01) discard;
    f_color = vec4(t.rgb, t.a * u_alpha);
}
"""

FX_VS = """
#version 330 core
uniform mat4 u_vp;
in vec3 in_pos;
in vec2 in_uv;
in vec4 in_color;
in float in_shape;
out vec2 v_uv;
out vec4 v_color;
out float v_shape;
void main() {
    v_uv = in_uv;
    v_color = in_color;
    v_shape = in_shape;
    gl_Position = u_vp * vec4(in_pos, 1.0);
}
"""

FX_FS = """
#version 330 core
in vec2 v_uv;
in vec4 v_color;
in float v_shape;
out vec4 f_color;
void main() {
    vec2 p = v_uv * 2.0 - 1.0;
    float a;
    if (v_shape < 0.5) {          // soft round glow
        float d = length(p);
        a = clamp(1.0 - d, 0.0, 1.0);
        a = a * a;
    } else if (v_shape < 1.5) {   // beam: soft across, solid along
        a = clamp(1.0 - abs(p.y), 0.0, 1.0);
        a = a * a * (3.0 - 2.0 * a);
    } else {                      // hard square pixel (retro sparks)
        a = 1.0;
    }
    f_color = vec4(v_color.rgb * v_color.a * a, 0.0);  // additive (ONE, ONE)
}
"""

RING_VS = """
#version 330 core
uniform mat4 u_vp;
uniform mat4 u_model;
uniform float u_radius;
uniform float u_half_width;
in vec2 in_angle_side;
out float v_side;
void main() {
    float r = u_radius + in_angle_side.y * u_half_width;
    vec3 p = vec3(cos(in_angle_side.x) * r, 0.0, sin(in_angle_side.x) * r);
    v_side = in_angle_side.y;
    gl_Position = u_vp * u_model * vec4(p, 1.0);
}
"""

RING_FS = """
#version 330 core
uniform vec4 u_color;
in float v_side;
out vec4 f_color;
void main() {
    float a = 1.0 - abs(v_side);
    f_color = vec4(u_color.rgb, u_color.a * smoothstep(0.0, 0.6, a));
}
"""

SKY_VS = """
#version 330 core
uniform mat4 u_vp_rot;
uniform float u_point_scale;
in vec3 in_dir;
in vec3 in_color;
in float in_size;
out vec3 v_color;
void main() {
    v_color = in_color;
    vec4 p = u_vp_rot * vec4(in_dir, 1.0);
    gl_Position = p.xyww;  // on the far plane
    gl_PointSize = in_size * u_point_scale;
}
"""

SKY_FS = """
#version 330 core
in vec3 v_color;
out vec4 f_color;
void main() {
    vec2 p = gl_PointCoord * 2.0 - 1.0;
    float a = clamp(1.0 - dot(p, p), 0.0, 1.0);
    f_color = vec4(v_color * a, 1.0);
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

# Nebula backdrop: direction-based fractal noise in the palette's violets and teals, behind everything.
NEBULA_FS = """
#version 330 core
uniform vec3 u_right;
uniform vec3 u_up;
uniform vec3 u_forward;
uniform vec2 u_tan;  // tan(fov/2) * aspect, tan(fov/2)
uniform float u_seed;
in vec2 v_uv;
out vec4 f_color;
float hash(vec3 p) { return fract(sin(dot(p, vec3(12.9898, 78.233, 37.719)) + u_seed) * 43758.5453); }
float noise(vec3 p) {
    vec3 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float n000 = hash(i), n100 = hash(i + vec3(1,0,0)), n010 = hash(i + vec3(0,1,0)), n110 = hash(i + vec3(1,1,0));
    float n001 = hash(i + vec3(0,0,1)), n101 = hash(i + vec3(1,0,1)), n011 = hash(i + vec3(0,1,1)), n111 = hash(i + vec3(1,1,1));
    return mix(mix(mix(n000, n100, f.x), mix(n010, n110, f.x), f.y), mix(mix(n001, n101, f.x), mix(n011, n111, f.x), f.y), f.z);
}
float fbm(vec3 p) { float s = 0.0, a = 0.5; for (int i = 0; i < 4; i++) { s += a * noise(p); p *= 2.03; a *= 0.5; } return s; }
void main() {
    vec2 ndc = v_uv * 2.0 - 1.0;
    vec3 dir = normalize(u_forward + ndc.x * u_tan.x * u_right + ndc.y * u_tan.y * u_up);
    float n = fbm(dir * 2.2);
    float m = fbm(dir * 4.1 + 7.0);
    float v = smoothstep(0.45, 0.85, n);
    vec3 violet = vec3(92.0, 62.0, 148.0) / 255.0, indigo = vec3(52.0, 50.0, 116.0) / 255.0;
    vec3 teal = vec3(18.0, 72.0, 86.0) / 255.0, space = vec3(11.0, 12.0, 30.0) / 255.0;
    vec3 c = mix(space, mix(indigo, violet, m), v * 0.55);
    c = mix(c, teal, smoothstep(0.6, 0.9, m) * 0.25 * v);
    c = floor(c * 48.0 + 0.5) / 48.0;  // banding, like the original's stepped nebula tiles
    f_color = vec4(c, 1.0);
}
"""

BLIT_FS = """
#version 330 core
uniform sampler2D u_tex;
in vec2 v_uv;
out vec4 f_color;
void main() { f_color = vec4(texture(u_tex, v_uv).rgb, 1.0); }
"""

# The 640x360 HUD, scaled with nearest sampling into its viewport; optional CRT scanlines and vignette.
HUD_VS = """
#version 330 core
uniform vec4 u_rect;  // x0, y0, x1, y1 in NDC
out vec2 v_uv;
void main() {
    vec2 p = vec2(gl_VertexID & 1, gl_VertexID >> 1);  // triangle strip of 4
    v_uv = vec2(p.x, 1.0 - p.y);  // pygame rows run top-down
    gl_Position = vec4(mix(u_rect.xy, u_rect.zw, p), 0.0, 1.0);
}
"""

HUD_FS = """
#version 330 core
uniform sampler2D u_tex;
uniform float u_scanlines;
uniform float u_vignette;
uniform vec2 u_size;  // HUD texture size
in vec2 v_uv;
out vec4 f_color;
void main() {
    vec4 t = texture(u_tex, v_uv);
    vec2 texel = v_uv * u_size;
    float row = fract(texel.y);
    float scan = (u_scanlines > 0.0 && row > 0.5) ? u_scanlines : 0.0;
    vec2 q = v_uv * 2.0 - 1.0;
    float vig = u_vignette * clamp((q.x * q.x * 0.55 + q.y * q.y * 0.75 - 0.35) * 0.55, 0.0, 1.0);
    float dark = clamp(scan + vig, 0.0, 1.0);
    // Straight alpha from pygame; darkening is drawn as extra black coverage.
    float a = clamp(t.a + dark * (1.0 - t.a), 0.0, 1.0);
    vec3 rgb = a > 0.0 ? t.rgb * t.a * (1.0 - dark) / a : vec3(0.0);
    f_color = vec4(rgb, a);
}
"""

# Planet-surface terrain: the original chunk art as the texture, lit by the sun from above.
TERRAIN_VS = """
#version 330 core
uniform mat4 u_vp;
uniform vec3 u_offset;  // chunk position relative to the camera focus
in vec3 in_pos;
in vec3 in_normal;
in vec2 in_uv;
out vec3 v_normal;
out vec2 v_uv;
out float v_height;
void main() {
    v_normal = in_normal;
    v_uv = in_uv;
    v_height = in_pos.y;
    gl_Position = u_vp * vec4(in_pos + u_offset, 1.0);
}
"""

TERRAIN_FS = """
#version 330 core
uniform sampler2D u_tex;
uniform vec3 u_sun;
uniform vec3 u_sun_color;
uniform float u_ambient;
in vec3 v_normal;
in vec2 v_uv;
in float v_height;
out vec4 f_color;
void main() {
    vec3 base = texture(u_tex, v_uv).rgb;
    vec3 n = normalize(v_normal);
    float d = max(dot(n, normalize(u_sun)), 0.0);
    float low = clamp(-v_height * 0.08, 0.0, 0.25);  // sunken ground (water, craters) a little darker
    vec3 c = base * (u_ambient + u_sun_color * d) * (1.0 - low);
    f_color = vec4(c, 1.0);
}
"""

# Upright sprites (explorer, structures, deposits): alpha-tested, so they write depth like solid objects.
CUTOUT_FS = """
#version 330 core
uniform sampler2D u_tex;
uniform float u_alpha;
uniform float u_light;
in vec2 v_uv;
out vec4 f_color;
void main() {
    vec4 t = texture(u_tex, v_uv);
    if (t.a < 0.5) discard;
    f_color = vec4(t.rgb * u_light, u_alpha);
}
"""
