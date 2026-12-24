"""Black holes (SHR-017): gravitational lensing, the shadow, the photon ring and, where matter falls in, a
thin accretion disk, drawn as a full-screen pass over what is behind them.

**What is simulated.** Each pixel's ray is traced backwards through a non-rotating (Schwarzschild) black
hole's spacetime: light moves in a plane through the hole's centre, and the inverse radius u = 1/r along it
obeys the exact null-geodesic equation u'' = -u + (3/2) r_s u² (the Binet equation of general relativity),
integrated with fourth-order Runge-Kutta from the eye. A ray that falls inside r_s is lost (the shadow, whose
edge sits at the critical impact parameter b = (3√3/2) r_s); one that escapes leaves in the direction it has
at infinity, and the scene is looked up there: the frame drawn so far when that direction is on screen, the
baked sky when it is not. Light that skims the photon sphere (1.5 r_s) loops round it and forms the thin
photon ring, and the sky behind is mirrored in the Einstein ring and its higher-order images, as they come out
of the integration. Far from the hole, where deflection is weak, the angle is the first-order
α = (r_s / b)(1 - cos ψ) for an observer at a finite distance (ψ: the ray's angle to the outward radial).

**The disk** (Cygnus X-1 only: Gaia BH1 is dormant) is a geometrically thin, optically thick
Shakura-Sunyaev disk from the innermost stable circular orbit (3 r_s) outwards, with the temperature profile
T ∝ r^(-3/4) (1 - √(r_in/r))^(1/4) and its peak set from the observed inner temperature. Each crossing of the
disk plane is coloured by the Planck spectrum at the observed temperature g·T, where the shift g combines the
circular orbit's Doppler shift (v = c √(r_s / 2(r - r_s)), half light speed at the inner edge) with the
gravitational redshift √(1 - r_s/r); this is the relativistic beaming that makes the approaching side
brighter, since I_ν / ν³ is invariant.

**What is approximated.** The holes are drawn without spin (Cygnus X-1 is thought to spin near the maximum:
a Kerr shadow would be slightly flattened and shifted); the disk has no thickness, corona, jets or wind; it is
lit only by its own heat; the observer is treated as static (no aberration from the ship's own speed); and
what lies between the eye and the hole, in front of it, is lensed with the background (the frame copy has no
depth). The disk's brightness is compressed onto the scale of the stars' discs (``DISK_CURVE``). In visible
light a disk this hot is on the Rayleigh-Jeans side of its spectrum, where the beamed brightness goes only as g
(not the bolometric g⁴): the visible asymmetry is real but mild, strongest in the cooler outer disk.
"""

from __future__ import annotations

import math
from typing import Any

import moderngl

from starbound_remastered.gfx.camera import FrameView
from starbound_remastered.gfx.renderer import Renderer, set_uniform

LENS_VS = """
#version 330 core
out vec2 v_ndc;
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    v_ndc = p * 2.0 - 1.0;
    gl_Position = vec4(v_ndc, 0.0, 1.0);
}
"""

LENS_FS = """
#version 330 core
uniform sampler2D u_scene;
uniform samplerCube u_sky;
uniform int u_has_sky;
uniform vec3 u_right;
uniform vec3 u_up;
uniform vec3 u_forward;
uniform vec2 u_tan;
uniform vec3 u_hole;        // the hole's centre from the eye, in units of r_s (render axes)
uniform float u_weak;       // impact parameter (r_s) above which the first-order deflection is used
uniform int u_disk;
uniform vec3 u_disk_n;      // the disk's normal (render axes): orbits turn right-handed about it
uniform vec2 u_disk_span;   // inner, outer radius (r_s)
uniform float u_disk_t;     // the disk's temperature scale (K): T(r) = u_disk_t * f(r)
uniform float u_disk_gain;  // the disc's brightness scale (a star's surface close up)
uniform float u_disk_curve; // the power its surface brightness is compressed by
uniform float u_disk_ref;   // the Planck luminance (relative to the Sun's surface) shown at the star scale
in vec2 v_ndc;
out vec4 f_color;

const int MAX_STEPS = 700;
uniform int u_steps;         // the integration's step budget (the lensing setting), at most MAX_STEPS
uniform float u_step_scale;  // coarser steps with a smaller budget

// Planck's law at three wavelengths (610, 550, 465 nm), relative to a 5772 K body at 550 nm.
vec3 planck(float T) {
    const vec3 lam = vec3(610e-9, 550e-9, 465e-9);
    const float hc_k = 0.014388;  // m K
    vec3 x = hc_k / (lam * max(T, 1.0));
    vec3 b = 1.0 / (pow(lam / 550e-9, vec3(5.0)) * (exp(min(x, vec3(80.0))) - 1.0));
    float ref = 1.0 / (exp(0.014388 / (550e-9 * 5772.0)) - 1.0);
    return b / ref;
}

// The disk's colour where a ray meets it at radius r (r_s), the photon travelling along k towards the eye.
vec3 disk_colour(vec3 rp, float r, vec3 k) {
    vec3 vdir = normalize(cross(u_disk_n, rp));
    float beta = sqrt(1.0 / (2.0 * (r - 1.0)));
    float gamma = inversesqrt(1.0 - beta * beta);
    float g = sqrt(1.0 - 1.0 / r) / (gamma * (1.0 - beta * dot(vdir, k)));
    float f = pow(r / u_disk_span.x, -0.75) * pow(max(1.0 - sqrt(u_disk_span.x / r), 0.0), 0.25);
    vec3 c = planck(g * u_disk_t * f);
    float lum = max(dot(c, vec3(0.2126, 0.7152, 0.0722)), 1e-30);
    return c / lum * u_disk_gain * pow(lum / u_disk_ref, u_disk_curve);
}

vec3 look(vec3 d) {
    // On screen: the frame drawn so far; elsewhere, the baked sky.
    float z = dot(d, u_forward);
    if (z > 1e-4) {
        vec2 ndc = vec2(dot(d, u_right) / (z * u_tan.x), dot(d, u_up) / (z * u_tan.y));
        if (abs(ndc.x) < 0.999 && abs(ndc.y) < 0.999) return texture(u_scene, ndc * 0.5 + 0.5).rgb;
    }
    return u_has_sky == 1 ? texture(u_sky, d).rgb : vec3(0.0);
}

// u'' = -u + 1.5 u² with u in units of 1/r_s.
vec2 deriv(vec2 s) { return vec2(s.y, -s.x + 1.5 * s.x * s.x); }

void main() {
    vec3 d = normalize(u_forward + u_right * v_ndc.x * u_tan.x + u_up * v_ndc.y * u_tan.y);
    float r0 = length(u_hole);
    vec3 e1 = -u_hole / r0;                 // from the hole to the eye
    float cpsi = dot(d, e1);                // the ray's angle to the outward radial
    vec3 perp = d - cpsi * e1;
    float spsi = length(perp);
    float b = r0 * spsi;                    // impact parameter (r_s)
    if (spsi < 1e-6) {
        f_color = vec4(cpsi < 0.0 ? vec3(0.0) : look(d), 1.0);
        return;
    }
    vec3 e2 = perp / spsi;
    if (b > u_weak) {
        // Rays aimed inside the critical impact parameter (3√3/2 r_s) fall in: the shadow, when the cheap
        // first-order bending is used near the hole too (the lensing setting's Low).
        if (b < 2.598076 && cpsi < 0.0) {
            f_color = vec4(0.0, 0.0, 0.0, 1.0);
            return;
        }
        // Weak field: the disk where the (nearly straight) ray meets its plane, else the bent background.
        if (u_disk == 1) {
            float dn = dot(d, u_disk_n);
            float s0 = -dot(-u_hole, u_disk_n) / (abs(dn) > 1e-9 ? dn : 1e-9);
            if (s0 > 0.0) {
                vec3 hit = -u_hole + d * s0;
                float r = length(hit);
                if (r >= u_disk_span.x && r <= u_disk_span.y) {
                    f_color = vec4(disk_colour(hit / r, r, -d), 1.0);
                    return;
                }
            }
        }
        float a = (1.0 / b) * (1.0 - cpsi);
        float psi = atan(spsi, cpsi) + a;
        f_color = vec4(look(cos(psi) * e1 + sin(psi) * e2), 1.0);
        return;
    }
    // Integrate in phi from the eye (phi = 0 at e1, increasing towards e2).
    vec2 s = vec2(1.0 / r0, -(1.0 / r0) * cpsi / spsi);
    float phi = 0.0;
    vec3 colour = vec3(0.0);
    bool done = false;
    float prev_side = 0.0;
    if (u_disk == 1) prev_side = dot(e1, u_disk_n);
    for (int i = 0; i < MAX_STEPS; ++i) {
        if (i >= u_steps) break;
        // Finer steps near the hole (u large) and where u changes fast.
        float h = min(0.04 / (1.0 + 6.0 * s.x), 0.15 * max(s.x, 1e-4) / max(abs(s.y), 1e-6));
        h = clamp(h * u_step_scale, 0.0015, 0.05 * u_step_scale);
        vec2 k1 = deriv(s);
        vec2 k2 = deriv(s + 0.5 * h * k1);
        vec2 k3 = deriv(s + 0.5 * h * k2);
        vec2 k4 = deriv(s + h * k3);
        vec2 n = s + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        float phi_n = phi + h;
        if (n.x >= 1.0) {               // inside the horizon: no light comes back
            done = true;
            break;
        }
        if (n.x <= 0.0) {               // out to infinity: leaving along its position direction
            float t = s.x / max(s.x - n.x, 1e-12);
            float pf = phi + h * t;
            colour = look(cos(pf) * e1 + sin(pf) * e2);
            done = true;
            break;
        }
        if (u_disk == 1) {
            vec3 pos_dir = cos(phi_n) * e1 + sin(phi_n) * e2;
            float side = dot(pos_dir, u_disk_n);
            if (side * prev_side < 0.0) {
                // Crossed the plane between phi and phi_n: interpolate where.
                vec3 pd0 = cos(phi) * e1 + sin(phi) * e2;
                float s0 = dot(pd0, u_disk_n);
                float t = s0 / (s0 - side);
                float pc = phi + h * t;
                float uc = mix(s.x, n.x, t);
                float r = 1.0 / uc;
                if (r >= u_disk_span.x && r <= u_disk_span.y) {
                    vec3 rp = cos(pc) * e1 + sin(pc) * e2;
                    // The photon's direction of travel there (towards the eye: against the integration).
                    float du = mix(s.y, n.y, t);
                    vec3 tangent = normalize(-du / (uc * uc) * rp + r * (-sin(pc) * e1 + cos(pc) * e2));
                    colour = disk_colour(rp, r, -tangent);
                    done = true;
                    break;
                }
            }
            prev_side = side;
        }
        s = n;
        phi = phi_n;
    }
    f_color = vec4(done ? colour : vec3(0.0), 1.0);
}
"""

#: Rays with impact parameters beyond this many r_s use the first-order deflection (under 1% of a degree's
#: error there at the screen scale; the integration costs grow with the number of pixels inside it).
WEAK_FIELD = 400.0
#: The lensing setting (``DisplayConfig.lensing``): (strong-field limit in r_s, step budget, step scale).
#: Low bends every ray to first order only (the shadow by the critical impact parameter, no photon ring or
#: secondary images); Medium integrates with a third of the steps, each about twice as long.
LENSING = {"low": (0.0, 0, 1.0), "medium": (WEAK_FIELD, 250, 2.2), "high": (WEAK_FIELD, 700, 1.0),
           "ultra": (WEAK_FIELD, 700, 1.0)}
#: The eye adaptation's lowest exposure while a disk is in view (elsewhere in Sol it is 1: lit scenes are
#: tuned for that): a disk across the view is as bright as a star's surface.
DISK_ADAPT_MIN = 0.2
#: The telescope's camera (its automatic exposure) stops down further: a magnified field can be all disk.
DISK_ADAPT_MIN_CAMERA = 0.01
#: Draw the pass only where the deflection exceeds this many pixels (outside it nothing visibly moves).
MIN_SHIFT_PX = 0.35
#: The disk's peak temperature: Cygnus X-1's inner disk is ~0.4 keV (about 5 million K; Gou et al. 2011),
#: which the profile reaches near 1.36 r_in, where f peaks at 0.488.
DISK_PEAK_K = 4.6e6
#: The disk's outer edge: Cygnus X-1's is not measured; a wind-fed disk well inside the hole's Roche lobe
#: (about 2×10⁵ r_s across the 0.2 AU orbit) is assumed at 2×10⁴ r_s, where the profile has cooled to ~13,000 K.
DISK_OUTER = 2.0e4  # r_s
#: The disk's surface is far brighter than a star's (some 500 times the Sun's at 10⁵ K in visible light): its
#: brightness is put on the scale the star discs use (``Renderer.star``: the eye's adaptation, which the star
#: shader also stands in for) as DISK_GAIN × (Planck luminance relative to the Sun's surface)^DISK_CURVE, so
#: that its temperature gradient and its Doppler asymmetry still show. DISK_REF is the luminance shown at the
#: star scale: that of a 120,000 K surface (380 times the Sun's at 550 nm), the disk's middle; its range from
#: 13,000 K at the edge (14x) to the 4.6 million K inner rim (16,000x) becomes a factor of ten on screen.
DISK_GAIN = 1.05
DISK_CURVE = 1.0 / 3.0
DISK_REF = 380.0
#: The holes with an accretion disk (fed by their companion's wind); the others are dormant.
ACCRETING = frozenset({"cygnus-x1"})


class BlackHoleView:
    """Draws the lensing pass for the black holes of the system the ship is in."""

    def __init__(self, renderer: Renderer) -> None:
        self.r = renderer
        ctx = renderer.ctx
        self.ctx = ctx
        self.prog = ctx.program(vertex_shader=LENS_VS, fragment_shader=LENS_FS)
        self.vao = ctx.vertex_array(self.prog, [])
        self._copy: moderngl.Texture | None = None
        self._copy_fbo: moderngl.Framebuffer | None = None
        self.drawn: list[str] = []
        self.last_region: tuple[int, int, int, int] | None = None
        self.disk_drawn = False  # an accretion disk was in this frame (the eye may stop down for it)

    def release(self) -> None:
        for obj in (self.vao, self.prog, self._copy_fbo, self._copy):
            if obj is not None:
                obj.release()
        self._copy = self._copy_fbo = None

    def _target(self, size: tuple[int, int]) -> tuple[moderngl.Texture, moderngl.Framebuffer]:
        if self._copy is None or self._copy.size != size:
            if self._copy_fbo is not None:
                self._copy_fbo.release()
            if self._copy is not None:
                self._copy.release()
            self._copy = self.ctx.texture(size, 4, dtype="f2")
            self._copy.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self._copy.repeat_x = self._copy.repeat_y = False
            self._copy_fbo = self.ctx.framebuffer(color_attachments=[self._copy])
        assert self._copy_fbo is not None
        return self._copy, self._copy_fbo

    @staticmethod
    def region(view: FrameView, rel: tuple[float, float, float], rs: float) -> tuple[int, int, int, int] | None:
        """The screen rectangle where a hole at ``rel`` (render, from the eye) moves the image by more than
        ``MIN_SHIFT_PX`` (the whole screen when the eye is close), or None when it moves nothing on screen."""
        w, h = view.size
        dist = math.sqrt(rel[0] ** 2 + rel[1] ** 2 + rel[2] ** 2)
        if dist <= 0.0:
            return (0, 0, w, h)
        px_per_rad = h * 0.5 / math.tan(view.fov / 2)
        # Deflection 2 r_s / b for b = dist * angle: the angle where it equals MIN_SHIFT_PX pixels.
        shift = MIN_SHIFT_PX / px_per_rad
        ang = math.sqrt(2.0 * rs / (dist * shift)) if shift > 0 else math.pi
        ang = max(ang, 2.0 * DISK_OUTER * rs / dist)
        if ang > 0.6 or dist < 50.0 * rs:
            return (0, 0, w, h)
        z = (rel[0] * view.forward[0] + rel[1] * view.forward[1] + rel[2] * view.forward[2]) / dist
        half_diag = math.atan(math.tan(view.fov / 2) * math.hypot(w / max(1, h), 1.0))
        if math.acos(max(-1.0, min(1.0, z))) > half_diag + ang:
            return None
        if z < 0.2:
            return (0, 0, w, h)
        tan = math.tan(view.fov / 2)
        zz = z * dist
        x = (rel[0] * view.right[0] + rel[1] * view.right[1] + rel[2] * view.right[2]) / zz / tan * h * 0.5 + w * 0.5
        y = (rel[0] * view.up[0] + rel[1] * view.up[1] + rel[2] * view.up[2]) / zz / tan * h * 0.5 + h * 0.5
        rad = math.tan(ang) / tan * h * 0.5 / (z * z) + 2.0
        if rad < 1.0:
            return None
        x0, y0 = max(0, int(x - rad)), max(0, int(y - rad))
        x1, y1 = min(w, int(x + rad) + 1), min(h, int(y + rad) + 1)
        if x1 <= x0 or y1 <= y0:
            return None
        return (x0, y0, x1 - x0, y1 - y0)

    def draw(self, view: FrameView, holes: list[tuple[Any, tuple[float, float, float], tuple[float, float, float] | None]],
             sky: moderngl.TextureCube | None) -> None:
        """``holes``: (body, centre in render space from the frame origin, disk normal in render space or None)."""
        self.drawn = []
        self.last_region = None
        self.disk_drawn = False
        ctx = self.ctx
        from starbound_remastered.core.config import detail

        weak, steps, step_scale = LENSING.get(detail(self.r.config, "lensing"), LENSING["high"])
        for body, centre, disk_n in holes:
            rs = body.radius
            rel = (centre[0] - view.eye[0], centre[1] - view.eye[1], centre[2] - view.eye[2])
            box = self.region(view, rel, rs)
            if box is None:
                continue
            target = ctx.fbo
            size = view.size
            tex, fbo = self._target(size)
            ctx.copy_framebuffer(fbo, target)
            target.use()
            tex.use(7)
            p = self.prog
            aspect = view.size[0] / max(1, view.size[1])
            tan = math.tan(view.fov / 2)
            uniforms: dict[str, Any] = {
                "u_scene": 7, "u_sky": 5, "u_has_sky": 1 if sky is not None else 0,
                "u_right": view.right, "u_up": view.up, "u_forward": view.forward, "u_tan": (tan * aspect, tan),
                "u_hole": tuple(c / rs for c in rel), "u_weak": weak, "u_steps": steps, "u_step_scale": step_scale,
                "u_disk": 1 if disk_n is not None else 0, "u_disk_n": disk_n or (0.0, 1.0, 0.0),
                "u_disk_span": (3.0, DISK_OUTER), "u_disk_t": DISK_PEAK_K / 0.488, "u_disk_gain": DISK_GAIN,
                "u_disk_curve": DISK_CURVE, "u_disk_ref": DISK_REF,
            }
            if sky is not None:
                sky.use(5)
            for name, value in uniforms.items():
                set_uniform(p, name, value)
            ctx.disable(moderngl.DEPTH_TEST | moderngl.BLEND | moderngl.CULL_FACE)
            ctx.scissor = box
            self.vao.render(moderngl.TRIANGLES, vertices=3)
            ctx.scissor = None
            ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
            self.r.draw_calls += 1
            self.drawn.append(body.id)
            self.last_region = box
            self.disk_drawn = self.disk_drawn or disk_n is not None


def disk_normal(axes) -> tuple[float, float, float]:  # type: ignore[no-untyped-def]
    """The accretion disk's normal in render space: the hole's pole (``axes`` rows: body x, y, z, ecliptic)."""
    z = axes[2]
    return (z[0], z[2], -z[1])


__all__ = ["ACCRETING", "BlackHoleView", "disk_normal", "LENS_FS"]
