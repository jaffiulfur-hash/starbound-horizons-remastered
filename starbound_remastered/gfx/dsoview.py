"""Deep-sky objects drawn in the sky (``sim.dso``): one procedural sprite each, at its true direction and
apparent size, with its real mean surface brightness.

Each object is a quad on the sky, its major axis at its position angle. The fragment shader makes the
object's shape (``STYLE``): an inclined spiral disk with a bulge, arms, dust lanes and star-forming knots; an
emission nebula's turbulent glow; the Eagle's pillars; the Horsehead's silhouette on IC 434; the Pleiades'
blue reflection wisps; the Crab's filaments round its synchrotron glow. The pattern's mean over the object is
measured once on the GPU (``_normalise``) so that the drawn light averages exactly the catalogue's surface
brightness, on the sky's own scale (``sim.sky.SKY_GAIN``). The dark-adapted eye sees diffuse light with its
rods, nearly without colour (``sim.sky.DIFFUSE_SATURATION``); the telescope's exposures show the colours.
These shapes are generated: they are not images of the objects.
"""

from __future__ import annotations

import math
from array import array
from typing import Any

import moderngl
import numpy as np

from starbound_remastered.gfx import depth, mathx
from starbound_remastered.gfx.camera import FrameView
from starbound_remastered.gfx.renderer import set_uniform
from starbound_remastered.sim import astro, dso, sky

STYLE = {"spiral": 0, "emission": 1, "eagle": 2, "horsehead": 3, "reflection": 4, "crab": 5}

DSO_VS = """
#version 330 core
uniform mat4 u_vp_rot;
uniform vec3 u_dir;
uniform vec3 u_major;     // unit vector along the major axis, on the sky
uniform vec3 u_minor;
uniform vec2 u_half;      // half extents of the quad (radians, tangent plane)
in vec2 in_corner;
out vec2 v_uv;            // -1..1 over the ellipse's bounding box (x along the major axis)
void main() {
    v_uv = in_corner * 1.25;
    vec3 d = normalize(u_dir + u_major * v_uv.x * u_half.x + u_minor * v_uv.y * u_half.y);
    vec4 p = u_vp_rot * vec4(d * 1000.0, 1.0);
    gl_Position = p.xyww;
}
"""

DSO_FS = """
#version 330 core
uniform int u_style;
uniform float u_seed;
uniform float u_axis;      // minor / major (spirals: the cosine of the inclination)
uniform vec3 u_colour;
uniform float u_radiance;  // scene radiance of the object's mean surface brightness
uniform float u_norm;      // 1 / the pattern's mean over the ellipse
uniform float u_saturation;
in vec2 v_uv;
out vec4 f_color;

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7)) + u_seed) * 43758.5453); }
float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), u.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), u.x), u.y);
}
float fbm(vec2 p) {
    float a = 0.5, s = 0.0;
    for (int i = 0; i < 6; ++i) { s += a * noise(p); p = p * 2.03 + vec2(1.7, 9.2); a *= 0.5; }
    return s;
}
float ridge(vec2 p) {
    float a = 0.5, s = 0.0;
    for (int i = 0; i < 5; ++i) { s += a * (1.0 - abs(noise(p) * 2.0 - 1.0)); p = p * 2.1 + vec2(3.1, 0.7); a *= 0.5; }
    return s;
}

// Each pattern returns light (rgb, before the colour's luminance is normalised) inside the bounding box.
vec3 spiral(vec2 uv) {
    vec2 q = vec2(uv.x, uv.y / max(u_axis, 0.05));     // de-projected into the disk's plane
    float r = length(q);
    if (r > 1.15) return vec3(0.0);
    float th = atan(q.y, q.x);
    float disk = exp(-r / 0.28);
    float bulge = exp(-7.67 * pow(r / 0.10, 0.25)) * 260.0;
    float arms = 0.5 + 0.5 * cos(2.0 * (th - log(max(r, 0.02)) / tan(radians(13.0))));
    arms = pow(arms, 3.0);
    float knots = smoothstep(0.62, 0.9, fbm(q * 18.0)) * arms;
    float dust = 1.0 - 0.85 * smoothstep(0.5, 0.95, 0.5 + 0.5 * cos(2.0 * (th - 0.35 - log(max(r, 0.02)) / tan(radians(13.0))))) * smoothstep(0.08, 0.25, r);
    vec3 old = vec3(1.0, 0.82, 0.62);
    vec3 young = vec3(0.7, 0.8, 1.0);
    vec3 c = old * (bulge + disk * 0.5) + young * disk * (0.25 + 2.2 * arms) + vec3(1.0, 0.45, 0.6) * knots * disk * 2.5;
    return c * dust * smoothstep(1.15, 0.95, r);
}

vec3 emission(vec2 uv) {
    float r = length(uv);
    float env = exp(-r * r * 2.2);
    float n = fbm(uv * 3.0 + 4.0 * vec2(fbm(uv * 2.0), fbm(uv * 2.0 + 7.0)));
    float glow = env * pow(n, 2.2) * 3.0;
    float core = exp(-dot(uv - vec2(0.05, 0.1), uv - vec2(0.05, 0.1)) * 18.0);  // the hot core (Trapezium)
    vec3 ha = vec3(1.0, 0.3, 0.35), oiii = vec3(0.35, 0.95, 0.85);
    float dark = smoothstep(0.55, 0.75, fbm(uv * 4.0 + 13.0)) * 0.8;
    return (ha * glow + oiii * core * 2.0 * n) * (1.0 - dark);
}

vec3 eagle(vec2 uv) {
    vec3 c = emission(uv * 0.9);
    // Three pillars rising from the lower left, dark with bright rims.
    float m = 1.0;
    for (int i = 0; i < 3; ++i) {
        float x0 = -0.15 + 0.13 * float(i);
        float top = 0.05 + 0.22 * float(i == 0) - 0.08 * float(i == 2);
        float w = 0.045 + 0.012 * float(i == 0);
        float edge = fbm(uv * 22.0 + float(i) * 5.0) * 0.03;
        float xi = abs(uv.x - x0 - (uv.y + 0.6) * 0.12) - w - edge;
        float inside = (1.0 - smoothstep(-0.01, 0.01, xi)) * step(-0.75, uv.y) * (1.0 - smoothstep(top - 0.03, top + 0.03, uv.y));
        m *= 1.0 - inside * 0.92;
        c += vec3(1.0, 0.7, 0.5) * exp(-abs(xi) * 120.0) * step(uv.y, top) * step(-0.7, uv.y) * 0.4;
    }
    return c * m;
}

vec3 horsehead(vec2 q) {
    // The quad's major axis points north: p.y is up (north), p.x across.
    vec2 uv = vec2(q.y, q.x);
    // IC 434: glowing hydrogen streaked north-south, brightest towards sigma Orionis (north), its edge with
    // the Orion B cloud running across the field.
    float band = smoothstep(-0.45, 0.4, uv.y) * (0.55 + 0.6 * fbm(uv * 2.5));
    float streak = 0.75 + 0.5 * fbm(vec2(uv.x * 10.0, uv.y * 1.2));
    vec3 glow = vec3(1.0, 0.3, 0.38) * band * streak;
    // The silhouette: the cloud along the bottom with a ragged top, the neck rising from it, the head bowed to
    // one side with its muzzle down, an ear behind.
    float rag = 0.05 * (fbm(uv * 9.0) - 0.5);
    float cloud = 1.0 - smoothstep(-0.42, -0.36, uv.y + rag);
    vec2 n = uv - vec2(0.04, -0.2);
    float neck = (1.0 - smoothstep(0.075, 0.105, abs(n.x - n.y * 0.18) + rag)) * step(n.y, 0.42) * step(-0.25, n.y);
    vec2 h = mat2(0.87, 0.5, -0.5, 0.87) * (uv - vec2(-0.06, 0.24));
    float head = 1.0 - smoothstep(0.9, 1.05, length(h / vec2(0.19, 0.105)) + rag * 3.0);
    vec2 m = mat2(0.6, 0.8, -0.8, 0.6) * (uv - vec2(-0.21, 0.12));
    float muzzle = 1.0 - smoothstep(0.85, 1.05, length(m / vec2(0.09, 0.06)) + rag * 3.0);
    vec2 ea = uv - vec2(0.07, 0.38);
    float ear = 1.0 - smoothstep(0.8, 1.0, length(ea / vec2(0.03, 0.075)));
    float sil = max(max(cloud, neck), max(max(head, muzzle), ear));
    sil = clamp(sil + (fbm(uv * 30.0) - 0.5) * 0.2 * sil, 0.0, 1.0);
    // Bright rims where the cloud's edge is lit, a faint glow through its thinner parts.
    float rim = smoothstep(0.15, 0.5, sil) * (1.0 - smoothstep(0.5, 0.95, sil));
    return glow * (1.0 - 0.96 * sil) + vec3(1.0, 0.45, 0.45) * rim * band * 0.6 + vec3(0.5, 0.3, 0.3) * 0.03 * sil;
}

vec3 reflection(vec2 uv) {
    float r = length(uv);
    vec3 c = vec3(0.0);
    // Wisps round the brightest stars (Merope, Alcyone, Maia, Electra), streaked along the dust's flow.
    vec2 stars[4] = vec2[4](vec2(0.05, -0.2), vec2(0.15, 0.05), vec2(-0.2, 0.15), vec2(-0.35, 0.0));
    for (int i = 0; i < 4; ++i) {
        vec2 d = uv - stars[i];
        float e = exp(-dot(d, d) * 12.0);
        float s = fbm(vec2(d.x * 3.0 + d.y * 8.0, d.y * 2.0 - d.x * 6.0) * 2.0 + float(i) * 3.0);
        c += vec3(0.6, 0.72, 1.0) * e * pow(s, 1.6) * 2.0;
    }
    return c * smoothstep(1.0, 0.6, r);
}

vec3 crab(vec2 uv) {
    float r = length(uv);
    float shell = smoothstep(1.0, 0.7, r + 0.15 * (fbm(uv * 4.0) - 0.5));
    float fil = pow(ridge(uv * 5.0 + 2.0 * vec2(fbm(uv * 3.0), fbm(uv * 3.0 + 4.0))), 3.0);
    vec3 red = vec3(1.0, 0.35, 0.25) * fil * 2.0;
    vec3 sync = vec3(0.55, 0.7, 1.0) * exp(-r * r * 3.5) * 1.2;
    return (red + sync) * shell;
}

void main() {
    // Nebulae fade out towards their catalogued size (a galaxy's own profile ends its disk).
    float inside = 1.0 - smoothstep(0.55, 1.2, length(v_uv));
    vec3 c;
    if (u_style == 0) c = spiral(v_uv);
    else if (u_style == 1) c = emission(v_uv);
    else if (u_style == 2) c = eagle(v_uv);
    else if (u_style == 3) c = horsehead(v_uv);
    else if (u_style == 4) c = reflection(v_uv);
    else c = crab(v_uv);
    if (u_style != 0) c *= inside;
    c *= u_norm * u_radiance;
    float lum = dot(c, vec3(0.2126, 0.7152, 0.0722));
    c = mix(vec3(lum), c, u_saturation);
    f_color = vec4(max(c, vec3(0.0)), 1.0);
}
"""

#: The size of the offscreen grid the patterns' means are measured on.
NORM_SIZE = 128
GEOMETRY_STEP_PC = 1.0e-5  # the observer moves this far (about 2 AU) before the objects' geometry is redone
#: The measuring view (column-major): the quad's direction (1.25 u, 1.25 v, 1), normalised, lands at clip
#: (u, v) with w = its z, so the bounding box fills the target.
MEASURE_VIEW = (1 / 1.25, 0.0, 0.0, 0.0, 0.0, 1 / 1.25, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0)


class DeepSkyView:
    """Draws ``sim.dso.CATALOGUE`` (the objects with a ``style``)."""

    def __init__(self, ctx: moderngl.Context) -> None:
        self.ctx = ctx
        self.prog = ctx.program(vertex_shader=DSO_VS, fragment_shader=DSO_FS)
        corners = array("f", (-1, -1, 1, -1, -1, 1, 1, 1))
        self.vbo = ctx.buffer(corners.tobytes())
        self.vao = ctx.vertex_array(self.prog, [(self.vbo, "2f", "in_corner")])
        self._norm: dict[str, float] = {}
        self.drawn: list[str] = []
        self._geometry_key: tuple | None = None
        self._geometry: list[tuple[dso.DeepSkyObject, dict[str, Any], float]] = []

    def release(self) -> None:
        for obj in (self.vao, self.vbo, self.prog):
            obj.release()

    def _uniforms(self, obj: dso.DeepSkyObject) -> dict[str, Any]:
        return {"u_style": STYLE[obj.style], "u_seed": float(sum(map(ord, obj.id)) % 97),
                "u_axis": obj.minor_arcmin / obj.major_arcmin if obj.major_arcmin else 1.0,
                "u_colour": obj.colour}

    def _normalise(self, obj: dso.DeepSkyObject) -> float:
        """1 / the pattern's mean over its ellipse (rendered face-on to a small target and read back)."""
        hit = self._norm.get(obj.id)
        if hit is not None:
            return hit
        ctx = self.ctx
        tex = ctx.texture((NORM_SIZE, NORM_SIZE), 4, dtype="f4")
        fbo = ctx.framebuffer(color_attachments=[tex])
        previous, viewport = ctx.fbo, ctx.viewport
        fbo.use()
        ctx.viewport = (0, 0, NORM_SIZE, NORM_SIZE)
        fbo.clear(0.0, 0.0, 0.0, 0.0)
        p = self.prog
        # Face-on: the quad's corners map straight to the target.
        set_uniform(p, "u_vp_rot", mathx.to_bytes(MEASURE_VIEW))
        set_uniform(p, "u_dir", (0.0, 0.0, 1.0))
        set_uniform(p, "u_major", (1.0, 0.0, 0.0))
        set_uniform(p, "u_minor", (0.0, 1.0, 0.0))
        set_uniform(p, "u_half", (1.0, 1.0))
        for name, value in self._uniforms(obj).items():
            set_uniform(p, name, value)
        for name, value in (("u_radiance", 1.0), ("u_norm", 1.0), ("u_saturation", 1.0)):
            set_uniform(p, name, value)
        ctx.disable(moderngl.DEPTH_TEST | moderngl.BLEND | moderngl.CULL_FACE)
        self.vao.render(moderngl.TRIANGLE_STRIP)
        data = np.frombuffer(fbo.read(components=4, dtype="f4"), dtype=np.float32).reshape(NORM_SIZE, NORM_SIZE, 4)
        previous.use()
        ctx.viewport = viewport
        fbo.release()
        tex.release()
        # Pixels inside the unit ellipse (the quad spans 1.25 of it each way).
        g = (np.arange(NORM_SIZE) + 0.5) / NORM_SIZE * 2.5 - 1.25
        inside = (g[None, :] ** 2 + g[:, None] ** 2) <= 1.0
        lum = data[..., :3] @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
        mean = float(lum[inside].mean()) if inside.any() else 0.0
        norm = 1.0 / mean if mean > 1e-9 else 0.0
        self._norm[obj.id] = norm
        return norm

    def _geometry_from(self, observer_pc) -> list[tuple[dso.DeepSkyObject, dict[str, Any], float]]:  # type: ignore[no-untyped-def]
        """Each visible object's uniforms as seen from ``observer_pc``. They change only with parallax, so
        they are worked out again only when the observer moves by ``GEOMETRY_STEP_PC`` (10^-5 pc, about
        2 AU: under 0.02 arcseconds of parallax for the nearest object), not every frame."""
        key = tuple(round(float(x) / GEOMETRY_STEP_PC) for x in observer_pc)
        if key == self._geometry_key:
            return self._geometry
        to_render = np.asarray(astro.EQUATORIAL_TO_RENDER, dtype=np.float64)
        out = []
        for obj in dso.CATALOGUE:
            if not obj.drawn:
                continue
            seen = dso.seen_from(obj, tuple(observer_pc))
            if seen is None:
                continue
            d, major, minor = seen
            north, east = dso.sky_axes(d)
            pa = math.radians(obj.pa_deg)
            maj = tuple(math.cos(pa) * north[i] + math.sin(pa) * east[i] for i in range(3))
            mino = tuple(-math.sin(pa) * north[i] + math.cos(pa) * east[i] for i in range(3))
            uniforms = {
                "u_dir": tuple(float(x) for x in to_render @ np.asarray(d)),
                "u_major": tuple(float(x) for x in to_render @ np.asarray(maj)),
                "u_minor": tuple(float(x) for x in to_render @ np.asarray(mino)),
                "u_half": (math.radians(major / 60.0) / 2.0, math.radians(minor / 60.0) / 2.0),
                **self._uniforms(obj),
                "u_norm": self._normalise(obj),
            }
            out.append((obj, uniforms, float(sky.SKY_GAIN * dso.radiance(obj))))
        self._geometry_key, self._geometry = key, out
        return out

    def draw(self, view: FrameView, observer_pc, gain: float = 1.0, saturation: float | None = None) -> None:  # type: ignore[no-untyped-def]
        """Every drawn object as seen from ``observer_pc`` (parsecs from the Sun, equatorial); ``gain``
        multiplies the light (the telescope's simulated exposure)."""
        ctx = self.ctx
        p = self.prog
        rot = list(view.view)
        rot[12] = rot[13] = rot[14] = 0.0
        vp = mathx.to_bytes(depth.gpu(ctx, mathx.mul(view.proj, tuple(rot))))
        sat = sky.DIFFUSE_SATURATION if saturation is None else saturation
        self.drawn = []
        todo = self._geometry_from(observer_pc)
        if not todo:
            return
        set_uniform(p, "u_vp_rot", vp)
        set_uniform(p, "u_saturation", float(sat))
        ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.ONE, moderngl.ONE
        for obj, uniforms, radiance in todo:
            for name, value in uniforms.items():
                set_uniform(p, name, value)
            set_uniform(p, "u_radiance", radiance * gain)
            self.vao.render(moderngl.TRIANGLE_STRIP)
            self.drawn.append(obj.id)
        ctx.disable(moderngl.BLEND)
        ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)

