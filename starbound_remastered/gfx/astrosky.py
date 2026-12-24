"""The astronomical style's sky on the GPU (SHR-002 to SHR-004): a baked cubemap of the galaxy's diffuse
light and the resolved stars as energy-conserving point sprites.

``sim.sky`` describes a sky (``SkySpec``); this module draws one. A new sky is baked one cube face per
frame into a back buffer and swapped in when complete, so moving through a galaxy never stalls a frame;
the very first sky is baked at once. Skies are built from the simulation on a worker thread
(``SkyBuilder``): sector generation and the star sampling take tens of milliseconds.
"""

from __future__ import annotations

import concurrent.futures
import logging
from array import array
from typing import Any, Callable

import moderngl

from starbound_remastered.core.config import detail
from starbound_remastered.gfx import depth, mathx, shaders
from starbound_remastered.gfx.camera import FrameView
from starbound_remastered.sim import astro, sky

log = logging.getLogger(__name__)

#: Cube face size by quality. The diffuse light is smooth; dust lanes want about 0.2 degrees.
FACE_SIZE = {"low": 256, "medium": 384, "high": 512, "ultra": 768}
#: Sprite size of a faint star, in pixels at 1080 lines (larger screens scale it).
STAR_PX = 2.6

# Cube faces as (forward, right, up), matching GL's face layout (as ``Renderer._CUBE_FACES``).
CUBE_FACES = (((1, 0, 0), (0, 0, -1), (0, -1, 0)), ((-1, 0, 0), (0, 0, 1), (0, -1, 0)),
              ((0, 1, 0), (1, 0, 0), (0, 0, 1)), ((0, -1, 0), (1, 0, 0), (0, 0, -1)),
              ((0, 0, 1), (1, 0, 0), (0, -1, 0)), ((0, 0, -1), (-1, 0, 0), (0, -1, 0)))


def _set(prog: moderngl.Program, name: str, value: Any) -> None:
    try:
        member = prog[name]
    except KeyError:
        return
    if isinstance(value, bytes):
        member.write(value)  # type: ignore[union-attr]
    else:
        member.value = value  # type: ignore[union-attr]


def _vec4s(rows: list[tuple[float, ...]], n: int) -> bytes:
    flat = array("f")
    for row in rows[:n]:
        flat.extend(float(v) for v in row)
    flat.extend([0.0] * (4 * n - len(flat)))
    return flat.tobytes()


def model_uniforms(model: sky.DiskModel) -> dict[str, Any]:
    """The bake shader's uniforms for a model (``ASTRO_SKY_FS``)."""
    m = model.to_model
    spur = model.spur
    return {
        "u_m0": tuple(m[0]), "u_m1": tuple(m[1]), "u_m2": tuple(m[2]),
        "u_obs": tuple(float(v) for v in model.observer),
        "u_j0": float(model.j0), "u_rcut": float(model.r_cut), "u_zh": float(model.z_h),
        "u_arms": float(model.arms), "u_twist": float(model.twist), "u_rot": float(model.rotation),
        "u_arm_amp": float(model.arm_amp),
        "u_spur": (float(spur[0]), float(spur[1]), float(spur[2]), float(spur[3])), "u_spur_amp": float(spur[4]),
        "u_bulge": (float(model.bulge_r), float(model.bulge_amp), float(model.bulge_flat)),
        "u_dust": (float(model.dust_amp), float(model.dust_hz), float(model.dust_hr)),
        "u_clump": _vec4s([c[:4] for c in model.clumps], shaders.ASTRO_MAX_CLUMPS),
        "u_clump_amp": _vec4s([(c[4], 0.0, 0.0, 0.0) for c in model.clumps], shaders.ASTRO_MAX_CLUMPS),
        "u_nclump": len(model.clumps),
        "u_cloud": _vec4s([c[:4] for c in model.clouds], shaders.ASTRO_MAX_CLOUDS),
        "u_cloud_tau": _vec4s([(c[4], 0.0, 0.0, 0.0) for c in model.clouds], shaders.ASTRO_MAX_CLOUDS),
        "u_ncloud": len(model.clouds),
        "u_smax": float(model.s_max),
        "u_disk_c": sky.DISK_COLOUR, "u_arm_c": sky.ARM_COLOUR, "u_bulge_c": sky.BULGE_COLOUR,
    }


class AstroSky:
    """Owns the baked cubemaps, the star buffer and their programs."""

    def __init__(self, ctx: moderngl.Context, config: Any) -> None:
        self.ctx = ctx
        self.config = config
        fs = shaders.ASTRO_SKY_FS.replace("{steps}", str(sky.MARCH_STEPS)).replace("{near}", repr(sky.MARCH_NEAR))
        self.bake_prog = ctx.program(vertex_shader=shaders.SKY_VS, fragment_shader=fs)
        self.bake_vao = ctx.vertex_array(self.bake_prog, [])
        self.stars_prog = ctx.program(vertex_shader=shaders.ASTRO_STARS_VS, fragment_shader=shaders.ASTRO_STARS_FS)
        self.star_vbo: moderngl.Buffer | None = None
        self.star_vao: moderngl.VertexArray | None = None
        self.star_count = 0
        self.front: moderngl.TextureCube | None = None
        self.back: moderngl.TextureCube | None = None
        self.key: tuple | None = None
        self.spec: sky.SkySpec | None = None
        self._pending: sky.SkySpec | None = None
        self._face = 0
        self._face_tex: moderngl.Texture | None = None
        self._face_fbo: moderngl.Framebuffer | None = None
        self.bakes = 0  # faces baked (diagnostics, tests)

    # Baking -------------------------------------------------------------------------------------------------
    def _size(self) -> int:
        return FACE_SIZE.get(detail(self.config, "star_density"), 512)

    def _cube(self, size: int) -> moderngl.TextureCube:
        cube = self.ctx.texture_cube((size, size), 3, dtype="f2")
        cube.filter = (moderngl.LINEAR, moderngl.LINEAR)
        return cube

    def _bake_face(self, target: moderngl.TextureCube, face: int, model: sky.DiskModel) -> None:
        ctx = self.ctx
        size = target.size[0]
        if self._face_tex is None or self._face_tex.size != (size, size):
            if self._face_fbo is not None:
                self._face_fbo.release()
                self._face_tex.release()  # type: ignore[union-attr]
            self._face_tex = ctx.texture((size, size), 3, dtype="f2")
            self._face_fbo = ctx.framebuffer(color_attachments=[self._face_tex])
        previous = ctx.fbo
        viewport = ctx.viewport
        assert self._face_fbo is not None
        self._face_fbo.use()
        ctx.viewport = (0, 0, size, size)
        p = self.bake_prog
        for name, value in model_uniforms(model).items():
            _set(p, name, value)
        _set(p, "u_gain", float(sky.SKY_GAIN))
        _set(p, "u_saturation", float(sky.DIFFUSE_SATURATION))
        _set(p, "u_tan", (1.0, 1.0))
        forward, right, up = CUBE_FACES[face]
        _set(p, "u_forward", forward)
        _set(p, "u_right", right)
        _set(p, "u_up", up)
        ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE | moderngl.BLEND)
        self.bake_vao.render(moderngl.TRIANGLES, vertices=3)
        target.write(face, self._face_fbo.read(components=3, dtype="f2"))
        previous.use()
        ctx.viewport = viewport
        self.bakes += 1

    def _upload_stars(self, stars: sky.SkyStars) -> None:
        data = stars.packed()
        if self.star_vbo is None or self.star_vbo.size < max(24, data.nbytes):
            if self.star_vao is not None:
                self.star_vao.release()
                self.star_vbo.release()  # type: ignore[union-attr]
            self.star_vbo = self.ctx.buffer(reserve=max(24, data.nbytes))
            self.star_vao = self.ctx.vertex_array(self.stars_prog, [(self.star_vbo, "3f 3f", "in_dir", "in_flux")])
        if data.nbytes:
            self.star_vbo.write(data.tobytes())
        self.star_count = len(stars)

    def set(self, spec: sky.SkySpec) -> None:
        """Show ``spec``: at once if nothing is shown yet, else bake it in the background, a face a frame."""
        if spec.key == self.key or (self._pending is not None and spec.key == self._pending.key):
            return
        size = self._size()
        if self.front is None or self.front.size != (size, size):
            if self.front is not None:
                self.front.release()
            self.front = self._cube(size)
            for face in range(6):
                self._bake_face(self.front, face, spec.model)
            self._finish(spec)
            return
        self._pending = spec
        self._face = 0

    def step(self) -> None:
        """Bake one face of a pending sky (call once a frame)."""
        spec = self._pending
        if spec is None:
            return
        size = self._size()
        if self.back is None or self.back.size != (size, size):
            if self.back is not None:
                self.back.release()
            self.back = self._cube(size)
        self._bake_face(self.back, self._face, spec.model)
        self._face += 1
        if self._face >= 6:
            self.front, self.back = self.back, self.front
            self._pending = None
            self._finish(spec)

    def _finish(self, spec: sky.SkySpec) -> None:
        self._upload_stars(spec.stars)
        self.key = spec.key
        self.spec = spec

    @property
    def busy(self) -> bool:
        return self._pending is not None

    # Drawing ------------------------------------------------------------------------------------------------
    def draw_stars(self, view: FrameView, beta: float, vdir: tuple[float, float, float], limit: int | None = None) -> None:
        if self.star_vao is None or self.star_count == 0:
            return
        ctx = self.ctx
        p = self.stars_prog
        rot = list(view.view)
        rot[12] = rot[13] = rot[14] = 0.0
        _set(p, "u_vp_rot", mathx.to_bytes(depth.gpu(ctx, mathx.mul(view.proj, tuple(rot)))))
        _set(p, "u_beta", float(beta))
        _set(p, "u_vdir", vdir)
        px = STAR_PX * max(1.0, view.size[1] / 1080.0)
        scale = sky.star_flux_scale(px)
        _set(p, "u_flux_scale", scale)
        _set(p, "u_px", px)
        _set(p, "u_spread_ref", scale * float(astro.flux(3.0)))  # sprites widen from magnitude 3 up
        _set(p, "u_energy_cap", scale * float(astro.flux(sky.BRIGHTEST_DRAWN)))
        ctx.enable(moderngl.PROGRAM_POINT_SIZE | moderngl.BLEND)
        ctx.blend_func = moderngl.ONE, moderngl.ONE
        count = self.star_count if limit is None else min(limit, self.star_count)
        self.star_vao.render(moderngl.POINTS, vertices=count)
        ctx.disable(moderngl.BLEND)

    def release(self) -> None:
        for obj in (self.front, self.back, self._face_fbo, self._face_tex, self.star_vao, self.star_vbo,
                    self.bake_vao, self.bake_prog, self.stars_prog):
            if obj is not None:
                obj.release()
        self.front = self.back = None
        self._face_fbo = self._face_tex = None
        self.star_vao = self.star_vbo = None


_POOL: concurrent.futures.ThreadPoolExecutor | None = None


def _pool() -> concurrent.futures.ThreadPoolExecutor:
    """One worker thread for every sky builder (a build is tens of milliseconds; they never pile up)."""
    global _POOL
    if _POOL is None:
        _POOL = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="sky")
    return _POOL


class SkyBuilder:
    """Builds skies off the frame: ``want(key, build)`` returns the newest finished spec, starting ``build``
    on a worker thread when ``key`` is new (the sky shown meanwhile stays). The first sky (nothing finished
    yet) is built at once. A build that fails is logged and not retried for that key; ``want`` then keeps
    returning the last good sky, or ``None`` if there never was one (the caller falls back)."""

    def __init__(self) -> None:
        self._future: concurrent.futures.Future | None = None
        self._future_key: tuple | None = None
        self._failed: set[tuple] = set()
        self.ready: sky.SkySpec | None = None

    @staticmethod
    def _run(key: tuple, build: Callable[[], sky.SkySpec]) -> sky.SkySpec:
        spec = build()
        spec.key = key
        return spec

    def _collect(self) -> None:
        if self._future is None or not self._future.done():
            return
        try:
            self.ready = self._future.result()
        except Exception:
            log.exception("Could not build the sky for %s", self._future_key)
            self._failed.add(self._future_key)  # type: ignore[arg-type]
        self._future = None

    def want(self, key: tuple, build: Callable[[], sky.SkySpec]) -> sky.SkySpec | None:
        self._collect()
        if self.ready is not None and self.ready.key == key:
            return self.ready
        if key in self._failed:
            return self.ready
        if self.ready is None and self._future is None:
            try:
                self.ready = self._run(key, build)
            except Exception:
                log.exception("Could not build the sky for %s", key)
                self._failed.add(key)
            return self.ready
        if self._future is None:
            self._future_key = key
            self._future = _pool().submit(self._run, key, build)
        return self.ready

    def wait(self, timeout: float = 10.0) -> None:
        """Let a build in progress finish (tests, screenshots)."""
        if self._future is not None:
            concurrent.futures.wait([self._future], timeout=timeout)
        self._collect()

    def close(self) -> None:
        """Forget a build in progress (its result is dropped)."""
        if self._future is not None:
            self._future.cancel()
            self._future = None
