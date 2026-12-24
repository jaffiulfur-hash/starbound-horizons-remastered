"""GPU texture baking, shared by planet maps and surface materials.

Baked textures are made of many small tile draws. :class:`Bakery` runs queued bake jobs a few tiles a
frame, inside a per-frame GPU time budget that it measures with timer queries, so a 4K bake never
stalls a frame. Jobs are generators: each ``next()`` issues one tile's GL work and yields its cost
(texels times the shader's weight), and the generator returning means the job is finished.

GLSL helpers live here too:

* ``BAKE_NOISE``: integer-hash value noise with full-precision interpolation. Bakes feed normal maps,
  which differentiate the height field, so the runtime texture noise (8-bit filtering weights) would
  show as terraces. Periodic variants (``pn2``, ``pfbm2``, ``voro2``) tile exactly over a power-of-two
  period, for seamless surface materials.
* ``OCTA``: octahedral mapping between a unit direction and a square texture. One texture covers the
  whole sphere with fairly even texel density and no pole pinching; the fold seams sit at the south pole.
"""

from __future__ import annotations

import re
import time
from collections import deque
from collections.abc import Callable, Iterator
from typing import Any

import moderngl

# Largest baked texture side per quality level (planets and surface materials).
MAX_SIZE = {"low": 2048, "medium": 2048, "high": 4096, "ultra": 4096}
TILE = 128  # bake tile side in texels: small enough that one tile fits a frame budget on an iGPU
TARGET_MS = 2.5  # GPU time per frame spent baking, once calibrated
QUERY_LAG = 4  # frames between issuing a timer query and reading it
FIRST_BUDGET = 400_000.0  # cost units per frame before the first measurement
BUDGET_RANGE = (60_000.0, 64_000_000.0)

BAKE_VS = """
#version 330 core
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2) * 2.0 - 1.0;
    gl_Position = vec4(p, 0.0, 1.0);
}
"""

BAKE_NOISE = """
uvec3 pcg3(uvec3 v) {
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v ^= v >> 16u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return v;
}
float h1(ivec3 c) { return float(pcg3(uvec3(c)).x >> 8u) * (1.0 / 16777216.0); }
vec3 h3(ivec3 c) { return vec3(pcg3(uvec3(c)) >> 8u) * (1.0 / 16777216.0); }

// 3D value noise (planets: the sphere is a closed domain, no period needed).
float vn3(vec3 p) {
    vec3 fl = floor(p);
    ivec3 i = ivec3(fl);
    vec3 f = p - fl;
    vec3 u = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(h1(i), h1(i + ivec3(1, 0, 0)), u.x), mix(h1(i + ivec3(0, 1, 0)), h1(i + ivec3(1, 1, 0)), u.x), u.y),
               mix(mix(h1(i + ivec3(0, 0, 1)), h1(i + ivec3(1, 0, 1)), u.x), mix(h1(i + ivec3(0, 1, 1)), h1(i + ivec3(1, 1, 1)), u.x), u.y), u.z);
}
float fbm3(vec3 p, int octaves) {
    float a = 0.5, s = 0.0;
    for (int i = 0; i < 12; i++) {
        if (i >= octaves) break;
        s += a * vn3(p);
        p = p * 2.03 + vec3(1.7, 9.2, 3.1);
        a *= 0.5;
    }
    return s;
}
// Ridged multifractal: sharp crests where the noise crosses its midline.
float ridged3(vec3 p, int octaves) {
    float a = 0.5, s = 0.0, w = 1.0;
    for (int i = 0; i < 12; i++) {
        if (i >= octaves) break;
        float r = 1.0 - abs(vn3(p) * 2.0 - 1.0);
        r *= r * w;
        w = clamp(r * 1.6, 0.0, 1.0);
        s += a * r;
        p = p * 2.07 + vec3(4.1, 2.3, 7.7);
        a *= 0.5;
    }
    return s;
}
// Cellular noise: (distance to nearest feature point, to the second nearest, nearest cell's hash).
vec3 voro3(vec3 p) {
    vec3 fl = floor(p);
    ivec3 i = ivec3(fl);
    vec3 f = p - fl;
    float d1 = 8.0, d2 = 8.0, id = 0.0;
    for (int z = -1; z <= 1; z++)
    for (int y = -1; y <= 1; y++)
    for (int x = -1; x <= 1; x++) {
        ivec3 c = i + ivec3(x, y, z);
        vec3 o = vec3(x, y, z) + h3(c) - f;
        float d = dot(o, o);
        if (d < d1) { d2 = d1; d1 = d; id = h1(c + ivec3(91, 17, 53)); }
        else if (d < d2) { d2 = d; }
    }
    return vec3(sqrt(d1), sqrt(d2), id);
}

// GLSL leaves % undefined for negative operands, so shift into positive range first (callers stay
// within a few periods of zero).
ivec2 wrap2(ivec2 c, ivec2 P) { return (c + P * 64) % P; }
// Periodic 2D noise on slice z: tiles exactly over P.x by P.y cells.
float pn2xy(vec2 p, ivec2 P, int z) {
    vec2 fl = floor(p);
    ivec2 i = ivec2(fl);
    vec2 f = p - fl;
    vec2 u = f * f * (3.0 - 2.0 * f);
    ivec2 a = wrap2(i, P);
    ivec2 b = wrap2(i + 1, P);
    return mix(mix(h1(ivec3(a.x, a.y, z)), h1(ivec3(b.x, a.y, z)), u.x),
               mix(h1(ivec3(a.x, b.y, z)), h1(ivec3(b.x, b.y, z)), u.x), u.y);
}
float pn2(vec2 p, int P, int z) { return pn2xy(p, ivec2(P), z); }
// uv in [0, 1) tile space; base period P cells; every octave doubles the period, so it stays seamless.
float pfbm2(vec2 uv, int P, int octaves, int z) {
    float a = 0.5, s = 0.0;
    for (int i = 0; i < 10; i++) {
        if (i >= octaves) break;
        s += a * pn2(uv * float(P), P, z + i * 131);
        P *= 2;
        a *= 0.5;
    }
    return s;
}
// Periodic cellular noise over P cells: (F1, F2, nearest cell hash, unused) and the nearest feature
// point's offset.
vec4 voro2(vec2 uv, int P, int z, out vec2 nearest) {
    vec2 p = uv * float(P);
    vec2 fl = floor(p);
    ivec2 i = ivec2(fl);
    vec2 f = p - fl;
    float d1 = 8.0, d2 = 8.0, id = 0.0;
    nearest = vec2(0.0);
    for (int y = -1; y <= 1; y++)
    for (int x = -1; x <= 1; x++) {
        ivec2 c = wrap2(i + ivec2(x, y), ivec2(P));
        vec3 h = h3(ivec3(c, z));
        vec2 o = vec2(x, y) + h.xy - f;
        float d = dot(o, o);
        if (d < d1) { d2 = d1; d1 = d; id = h.z; nearest = o; }
        else if (d < d2) { d2 = d; }
    }
    return vec4(sqrt(d1), sqrt(d2), id, 0.0);
}
"""

OCTA = """
// Octahedral map, +Y up: the upper hemisphere fills the central diamond, the lower one folds into the
// corners (its seams meet at the south pole). uv in [0, 1].
vec2 octa_encode(vec3 n) {
    n /= abs(n.x) + abs(n.y) + abs(n.z);
    vec2 p = n.xz;
    if (n.y < 0.0) {
        vec2 s = vec2(p.x >= 0.0 ? 1.0 : -1.0, p.y >= 0.0 ? 1.0 : -1.0);
        p = (1.0 - abs(p.yx)) * s;
    }
    return p * 0.5 + 0.5;
}
vec3 octa_decode(vec2 uv) {
    vec2 p = uv * 2.0 - 1.0;
    vec3 n = vec3(p.x, 1.0 - abs(p.x) - abs(p.y), p.y);
    float t = max(-n.y, 0.0);
    n.x += n.x >= 0.0 ? -t : t;
    n.z += n.z >= 0.0 ? -t : t;
    return normalize(n);
}
"""


_INTEGRATED = ("intel", "llvmpipe", "softpipe", "swiftshader", "radeon(tm) graphics", "radeon graphics",
               "vega", "mali", "adreno", "powervr")


def is_integrated(renderer: str) -> bool:
    """Whether a GL_RENDERER string names an integrated (or software) GPU."""
    name = renderer.lower()
    discrete_intel = re.search(r"\barc\b", name) is not None  # Intel Arc cards are discrete
    return any(tag in name for tag in _INTEGRATED) and not discrete_intel


def max_size(quality: str, integrated: bool = False) -> int:
    """Largest baked texture side. Integrated GPUs stop at 2048 on high: 4K bakes take them half a minute
    and the extra texels cost frame time there; ``ultra`` still asks for 4K anywhere."""
    size = MAX_SIZE.get(quality, 4096)
    if integrated and quality != "ultra":
        size = min(size, 2048)
    return size


def tiles(size: int, tile: int = TILE) -> Iterator[tuple[int, int, int, int]]:
    """Viewports ``(x, y, w, h)`` covering a ``size`` square, row by row."""
    for y in range(0, size, tile):
        for x in range(0, size, tile):
            yield x, y, min(tile, size - x), min(tile, size - y)


class Bakery:
    """Runs bake jobs within a measured per-frame GPU budget (see the module docstring)."""

    def __init__(self, ctx: moderngl.Context | None) -> None:
        self.ctx = ctx
        self.integrated = ctx is not None and is_integrated(ctx.info.get("GL_RENDERER", ""))
        self.jobs: deque[tuple[Any, Iterator[float]]] = deque()
        self.keys: set[Any] = set()
        self.budget = FIRST_BUDGET
        # A ring of timer queries, read QUERY_LAG frames after they were issued: reading last frame's
        # result would make the CPU wait for the GPU every frame while a bake runs.
        self._queries: list[Any] = []
        self._costs: list[float] = []
        self._frame = 0
        self.frames_busy = 0
        self.vao: Any = None
        self._boost_ms = 0.0
        self._boost_frames = 0
        if ctx is not None:
            self._queries = [ctx.query(time=True) for _ in range(QUERY_LAG + 1)]
            self._costs = [0.0] * (QUERY_LAG + 1)

    def busy(self, key: Any) -> bool:
        return key in self.keys

    def add(self, key: Any, job: Iterator[float]) -> None:
        """Queue a job unless one with the same key is already queued."""
        if key in self.keys:
            return
        self.keys.add(key)
        self.jobs.append((key, job))

    def cancel(self, predicate: Callable[[Any], bool]) -> None:
        keep = deque()
        for key, job in self.jobs:
            if predicate(key):
                self.keys.discard(key)
                job.close()
            else:
                keep.append((key, job))
        self.jobs = keep

    def run_now(self, job: Iterator[float]) -> None:
        """Finish a job immediately (small bakes that must exist this frame)."""
        previous = self.ctx.fbo if self.ctx is not None else None
        for _ in job:
            pass
        if previous is not None:
            previous.use()

    def boost(self, target_ms: float, frames: int) -> None:
        """Spend up to ``target_ms`` of GPU time per frame for the next ``frames`` frames (while a cheap scene
        such as the landing descent is showing), instead of ``TARGET_MS``."""
        self._boost_ms = max(self._boost_ms, target_ms)
        self._boost_frames = max(self._boost_frames, frames)

    @property
    def target_ms(self) -> float:
        return self._boost_ms if self._boost_frames > 0 else TARGET_MS

    def _calibrate(self, slot: int) -> None:
        """Adjust the budget from the bake work issued QUERY_LAG frames ago (this slot's last use)."""
        cost = self._costs[slot]
        if cost <= 0:
            return
        ms = self._queries[slot].elapsed / 1e6
        if ms > 0.01:
            scale = max(0.5, min(2.0, self.target_ms / ms))
            # Never let one cheap frame balloon the budget: grow at most 2x per measurement.
            self.budget = max(BUDGET_RANGE[0], min(BUDGET_RANGE[1], min(cost * scale, self.budget * 2.0)))
        self._costs[slot] = 0.0

    def step(self, deadline_ms: float = 6.0) -> None:
        """Spend this frame's budget on queued jobs (call once per frame, outside any scene pass)."""
        if not self.jobs or self.ctx is None:
            return
        slot = self._frame % len(self._queries)
        self._frame += 1
        if self._boost_frames > 0:
            self._boost_frames -= 1
        self._calibrate(slot)
        ctx = self.ctx
        previous = ctx.fbo
        if self._boost_frames > 0:
            deadline_ms = max(deadline_ms, self._boost_ms + 4.0)
        cpu_end = time.perf_counter() + deadline_ms / 1000.0
        spent = 0.0
        with self._queries[slot]:
            while self.jobs and spent < self.budget and time.perf_counter() < cpu_end:
                key, job = self.jobs[0]
                try:
                    spent += next(job)
                except StopIteration:
                    self.jobs.popleft()
                    self.keys.discard(key)
        self._costs[slot] = spent
        self.frames_busy += 1
        previous.use()

    def release(self) -> None:
        self.cancel(lambda _key: True)
        self._queries = []
