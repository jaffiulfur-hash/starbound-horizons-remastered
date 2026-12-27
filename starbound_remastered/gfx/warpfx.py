"""Warp drive effects around the player's ship, in the galaxy and in six-axis flight.

* **Spooling:** a bubble of light closes in on the ship while light gathers ahead of the nose.
* **Engaging and dropping out:** a ring of light bursts from the ship, sweeping back along the hull on the way in and
  running ahead of it on the way out.
* **In warp:** a tunnel of glowing plasma and starlight round the flight line, bluer ahead and redder behind, with the
  ship in its bubble. The starlight of the sky crowds forward (``sky_beta``).

Presentation only: reads the drive (``world.warp``, or the Solar System's ``session.trip``) and the scene's eased
``warp_level``. The tunnel, bubble and rings are one full-screen pass (``WARP_FS``, ``Renderer.warp_tunnel``)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from starbound_remastered.gfx import mathx, meshes
from starbound_remastered.gfx.camera import FrameView
from starbound_remastered.gfx.shaders import NOISE
from starbound_remastered.ui.theme import linear

CORE = linear((235, 245, 255))
HOT = linear((120, 160, 255))
ENTRY_SECONDS = 0.9  # how long the ring of the drive engaging lasts
EXIT_SECONDS = 1.1  # and of dropping out
SKY_BETA = 0.62  # the most the sky's starlight crowds forward (as at this share of light speed)
DETAIL = {"low": 0, "medium": 1, "high": 2, "ultra": 2}
Vec = tuple[float, float, float]

WARP_FS = """
#version 330 core
uniform vec3 u_right;
uniform vec3 u_up;
uniform vec3 u_forward;
uniform vec2 u_tan;
uniform vec3 u_eye;     // from the ship, m
uniform vec3 u_axis;    // the way the ship goes
uniform vec3 u_side;
uniform vec3 u_over;
uniform float u_level;  // 0..1: the tunnel
uniform float u_spool;  // 0..1: the bubble closing in
uniform float u_flow;   // m the tunnel has run past the ship
uniform float u_time;
uniform vec3 u_entry;   // the ring of engaging: radius (m), place along the axis, strength
uniform vec3 u_exit;    // the ring of dropping out
uniform int u_detail;
in vec2 v_uv;
out vec4 f_color;
""" + NOISE + """
// The light of the tunnel at x (-1 behind .. 1 ahead): blue-white ahead, violet to ember behind.
vec3 hue(float x) {
    vec3 ahead = vec3(0.34, 0.66, 1.0), beside = vec3(0.20, 0.30, 1.0), behind = vec3(0.50, 0.16, 0.62);
    return x > 0.0 ? mix(beside, ahead, x) : mix(beside, behind, -x);
}

// Starlight drawn out along a wall of the tunnel: each lane round it has a streak every ``gap`` metres.
vec3 streaks(float angle, float z, float t, float lanes, float gap, float len, float pace, float seed) {
    float a = (angle / 6.2831853 + 0.5) * lanes;
    float lane = mod(floor(a), lanes);
    float h = hash31(vec3(lane, seed, 3.7));
    float s = (z + u_flow * pace * (0.75 + 0.5 * h)) / gap + h * 37.0;
    float cell = floor(s);
    float r = hash31(vec3(lane, cell, seed + 9.1));
    if (r < 0.80) return vec3(0.0);
    // Never thinner than a pixel: farther ones are fainter instead.
    float across = abs(fract(a) - 0.5 - (r - 0.90) * 2.4);
    float px = max(fwidth(a), 1e-4);
    float drawn = 1.0 - smoothstep(0.35, 0.8, px);  // lanes narrower than a pixel or so: left to the glow
    if (drawn <= 0.0) return vec3(0.0);
    float thin = 0.022 + 0.03 * h;
    float half_w = max(thin, px * 0.9);
    float along = fract(s);                       // the head leads, the tail fades
    float body = smoothstep(0.0, len, along) * smoothstep(len + 0.06, len, along);
    float fade = drawn * min(1.0, 1.6 * thin / half_w);
    float w = 1.0 - smoothstep(half_w * 0.35, half_w, across);
    vec3 c = mix(vec3(0.62, 0.80, 1.0), vec3(1.0, 0.86, 0.70), step(0.965, r));
    return c * w * body * fade * (0.5 + 1.8 * fract(r * 57.0));
}

void main() {
    vec2 n = v_uv * 2.0 - 1.0;
    vec3 d = normalize(u_forward + u_right * n.x * u_tan.x + u_up * n.y * u_tan.y);
    vec3 dl = vec3(dot(d, u_axis), dot(d, u_side), dot(d, u_over));
    vec3 ol = vec3(dot(u_eye, u_axis), dot(u_eye, u_side), dot(u_eye, u_over));
    vec3 c = vec3(0.0);
    float across2 = max(dot(dl.yz, dl.yz), 1e-7);

    if (u_level > 0.004) {
        float b = dot(ol.yz, dl.yz), o2 = dot(ol.yz, ol.yz);
        float mu = dl.x;
        for (int i = 0; i < 3; i++) {
            float R = i == 0 ? 34.0 : i == 1 ? 62.0 : 115.0;
            float disc = b * b - across2 * (o2 - R * R);
            if (disc <= 0.0) continue;
            float t = (-b + sqrt(disc)) / across2;
            if (t <= 0.0) continue;
            vec3 h = ol + dl * t;
            float ang = atan(h.z, h.y);
            float far = exp(-t / (R * 13.0));     // fades into the glow at the end
            float near = smoothstep(6.0, 40.0, t);
            c += streaks(ang, h.x, t, i == 0 ? 54.0 : i == 1 ? 110.0 : 190.0, R * 7.0, 0.55 + 0.3 * u_level,
                         i == 0 ? 1.0 : i == 1 ? 0.8 : 0.6, float(i) * 11.0) * far * near * (i == 0 ? 1.0 : 1.4);
            if (i == 1 || (i == 2 && u_detail > 0)) {
                // Plasma on the wall: long filaments that wind slowly round it.
                float turn = ang + h.x * 0.0022 + u_time * 0.10 * float(i * 2 - 3);
                vec3 q = vec3(cos(turn) * 2.6, sin(turn) * 2.6, (h.x + u_flow * 0.55) * (i == 1 ? 0.0085 : 0.005));
                q.xy += (vnoise(q * 1.3 + 7.0) - 0.5) * 1.6;
                float f = fbm(q * vec3(1.6, 1.6, 1.0) + float(i) * 19.0, u_detail > 1 ? 5 : 3);
                float threads = pow(clamp(1.0 - abs(f * 2.0 - 0.96) * 3.4, 0.0, 1.0), 2.5);
                float veil = smoothstep(0.42, 0.78, f);
                float plasma = threads * 0.17 + veil * 0.07;
                c += mix(hue(mu), vec3(0.75, 0.9, 1.0), threads * 0.35) * plasma * far * near * (i == 1 ? 1.0 : 0.7);
            }
        }
        // The far end ahead: the light of everything in front, crowded into a point with a ring round it.
        float off = acos(clamp(mu, -1.0, 1.0));
        float breathe = 0.93 + 0.07 * sin(u_time * 2.3);
        c += vec3(0.55, 0.78, 1.0) * (0.55 * exp(-off * off * 300.0) + 0.10 * exp(-off * 7.0)) * breathe;
        c += vec3(0.30, 0.50, 1.0) * 0.05 * exp(-pow((off - 0.30) / 0.05, 2.0));
        c += vec3(0.55, 0.13, 0.22) * 0.10 * exp(-(3.14159 - off) * 4.0);
        c *= u_level;
    }

    // The bubble: only its rim shows, with ripples running along it from the nose.
    float bubble = max(u_spool, u_level);
    if (bubble > 0.01) {
        float size = mix(46.0, 17.0, smoothstep(0.0, 1.0, max(u_spool, u_level)));
        vec3 squash = vec3(0.82, 1.0, 1.25);       // longer than wide, and flat like the ship
        vec3 o = ol * squash, v = dl * squash;
        float vv = dot(v, v), b = dot(o, v), k = dot(o, o) - size * size;
        float disc = b * b - vv * k;
        if (disc > 0.0 && k > 0.0 && b < 0.0) {
            vec3 h = (o + v * ((-b - sqrt(disc)) / vv)) / size;
            float facing = sqrt(disc / vv) / size;  // 0 at the rim, 1 in the middle
            float rim = pow(1.0 - facing, 3.5);
            float soft = smoothstep(0.0, 0.10, facing);
            float ripple = 0.5 + 0.5 * sin(h.x * 16.0 + u_time * 9.0 + 3.0 * vnoise(h * 4.0 + u_time * 0.6));
            float veins = pow(clamp(1.0 - abs(vnoise(h * 5.0 + vec3(u_time * 1.4, 0.0, 0.0)) - 0.5) * 5.0, 0.0, 1.0), 3.0);
            float bow = smoothstep(0.2, 1.0, h.x);
            float power = u_spool * u_spool * 0.8 + u_level * 0.30;
            vec3 tint = mix(vec3(0.30, 0.45, 1.0), vec3(0.65, 0.88, 1.0), bow);
            c += tint * power * soft * (rim * (0.55 + 0.6 * ripple) + veins * (0.05 + 0.25 * u_spool * (1.0 - u_level))
                                        + bow * bow * 0.22);
        }
    }

    // The rings of engaging and dropping out, each in a plane across the flight line.
    for (int i = 0; i < 2; i++) {
        vec3 ring = i == 0 ? u_entry : u_exit;
        if (ring.z <= 0.003 || abs(dl.x) < 1e-4) continue;
        float t = (ring.y - ol.x) / dl.x;
        if (t <= 0.0) continue;
        vec3 h = ol + dl * t;
        float r = length(h.yz);
        float w = 1.5 + ring.x * 0.10;
        float x = (r - ring.x) / w;
        float wave = exp(-x * x) + 0.35 * exp(-pow((r - ring.x * 0.72) / (w * 1.8), 2.0));
        float ragged = 0.55 + 0.9 * vnoise(vec3(h.yz / max(r, 0.1) * 5.0, ring.x * 0.05));
        c += mix(vec3(0.35, 0.60, 1.0), vec3(0.9, 0.97, 1.0), exp(-x * x * 3.0)) * wave * ragged * ring.z;
    }
    f_color = vec4(min(c, vec3(8.0)), 1.0);
}
"""


@dataclass
class WarpState:
    """What the effects remember between frames, kept on the scene (``warp_fx``)."""

    time: float = 0.0
    flow: float = 0.0  # added up step by step, so the tunnel never jumps when the speed changes
    was_in: bool = False
    entry: float = 99.0  # seconds since the drive engaged
    exit: float = 99.0  # and since it dropped out
    axis: Vec = (1.0, 0.0, 0.0)

    def step(self, time: float, speed: float, in_warp: bool, level: float) -> None:
        dt = max(0.0, min(0.1, time - self.time))
        self.time = time
        self.flow = (self.flow + dt * flow_speed(speed) * (0.25 + 0.75 * level)) % 1.0e5
        self.entry += dt
        self.exit += dt
        if in_warp and not self.was_in:
            self.entry = 0.0
        elif self.was_in and not in_warp:
            self.exit = 0.0
        self.was_in = in_warp


def flow_speed(speed: float) -> float:
    """How fast the tunnel runs past (m/s) at a warp speed (m/s): real ones span ten factors of ten."""
    return 260.0 + 95.0 * math.log10(1.0 + max(0.0, speed))


def sky_beta(level: float) -> float:
    """How far the sky's starlight crowds forward at a ``warp_level``: not while the drive only spools."""
    k = max(0.0, min(1.0, (level - 0.4) / 0.6))
    return SKY_BETA * k * k * (3.0 - 2.0 * k)


def adaptation(level: float, most: float) -> tuple[float, float]:
    """The eye's range in warp: it doesn't open up to the dark of space (``most``), or the tunnel would glare."""
    k = max(0.0, min(1.0, level * 1.6))
    return 1.0, most + (1.0 - most) * k


def rings(state: WarpState) -> tuple[Vec, Vec]:
    """The two bursts now, as (radius, place along the axis, strength)."""
    def burst(age: float, seconds: float, reach: float, travel: float, gain: float) -> Vec:
        u = age / seconds
        if u >= 1.0:
            return (0.0, 0.0, 0.0)
        out = 1.0 - (1.0 - u) ** 2.5
        return (6.0 + reach * out, travel * out, gain * min(1.0, 5.0 * u) * (1.0 - u) ** 2)

    return burst(state.entry, ENTRY_SECONDS, 90.0, -30.0, 0.75), burst(state.exit, EXIT_SECONDS, 150.0, 110.0, 0.6)


def _state(scene: Any) -> WarpState:
    state = getattr(scene, "warp_fx", None)
    if state is None:
        state = scene.warp_fx = WarpState(time=scene.time)
    return state


def draw(r: Any, scene: Any, view: FrameView, alpha: float, quality: str = "high") -> None:
    """The galaxy's warp drive."""
    drive = scene.world.warp
    ship = scene.world.ship
    pos, angle = ship.interpolated(alpha)
    axis = (math.cos(angle), 0.0, math.sin(angle))
    if drive.active:
        d = drive.end - pos
        if d.length_squared() > 1e-6:
            d = d.normalize()
            axis = (d.x, 0.0, d.y)
    model = mathx.model(*view.rel(pos.x, pos.y), yaw=mathx.heading_to_yaw(angle))
    _draw(r, scene, view, model, axis, drive.speed if drive.in_warp else 0.0,
          drive.spool if drive.phase == "spool" else 0.0, drive.in_warp, quality)


def draw_sol(r: Any, scene: Any, view: FrameView, model: mathx.Mat4, quality: str = "high") -> None:
    """The warp drive in six-axis flight. ``model``: the ship's matrix (nose +X)."""
    from starbound_remastered.sim.sol.session import SPOOL_SECONDS

    trip = scene.world.sol.trip
    phase = trip.phase if trip is not None else ""
    axis = mathx.normalize((model[0], model[1], model[2]))
    spool = min(1.0, trip.timer / SPOOL_SECONDS) if trip is not None and phase == "spool" else 0.0
    _draw(r, scene, view, model, axis, trip.speed if trip is not None and phase == "travel" else 0.0, spool,
          phase == "travel", quality)


def _draw(r: Any, scene: Any, view: FrameView, model: mathx.Mat4, axis: Vec, speed: float, spool: float,
          in_warp: bool, quality: str) -> None:
    state = _state(scene)
    level = max(0.0, min(1.0, scene.warp_level))
    state.step(scene.time, speed, in_warp, level)
    if in_warp or spool > 0:
        state.axis = axis  # kept while the tunnel fades, though the ship may turn or stop
    entry, leave = rings(state)
    tunnel = 0.0 if spool > 0 else max(0.0, (level - 0.05) / 0.95)  # the level rises a little as the drive spools
    if tunnel < 0.004 and spool <= 0 and entry[2] <= 0.003 and leave[2] <= 0.003:
        return
    p = (model[12], model[13], model[14])
    r.warp_tunnel(p, state.axis, tunnel, spool, state.flow, entry, leave, DETAIL.get(quality, 2))
    # Light gathering at the nose, and long plumes from the engines.
    if spool > 0:
        nose = mathx.transform(model, (10.0, 0.0, 0.0))[:3]
        r.glow(nose, 1.2 + 2.2 * spool * spool, CORE, 0.4 + 1.6 * spool * spool)
    if tunnel > 0.02:
        a = state.axis
        flick = 0.92 + 0.08 * math.sin(scene.time * 9.0)
        for nx, ny, nz in meshes.NOZZLES:
            base = mathx.transform(model, (nx, ny, nz))[:3]
            for length, width, colour, gain in ((46.0, 2.6, HOT, 0.9), (17.0, 1.2, CORE, 1.6)):
                reach = length * tunnel * flick
                tail = (base[0] - a[0] * reach, base[1] - a[1] * reach, base[2] - a[2] * reach)
                r.beam(base, tail, width, colour, gain * tunnel, taper=True)
            r.glow(base, 2.2 * flick, CORE, 0.9 * tunnel)
