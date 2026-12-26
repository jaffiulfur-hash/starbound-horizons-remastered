"""The OpenGL window and the frame pipeline.

Per frame::

    begin_frame()          bind the HDR scene target (RGBA16F, or R11F_G11F_B10F with compact HDR buffers;
                           MSAA) and clear it
    ...scenes draw 3D...   (Renderer methods, straight into the bound target)
    ...scenes draw UI...   (into ``ui_surface``: a pygame RGBA surface at window resolution)
    end_frame()            resolve MSAA, bloom, tone map to the window, composite the UI, flip

Sizes: ``screen_size`` is the window's drawable in pixels. ``size`` is the game's resolution, which the
interface is drawn at: the same as the screen, except in fullscreen with a lower ``fullscreen_height``,
where the image is stretched to the screen (high-DPI panels only offer their native mode, so this is
how a lower resolution is chosen). ``render_size`` is ``size`` times the render scale: the 3D resolution.
Below the screen's resolution, the post pass runs at the 3D resolution into an 8-bit image and a last
pass stretches it to the screen with contrast-adaptive sharpening, so post effects cost the 3D resolution.
Lens ghosts and the streak are drawn at a quarter of the 3D resolution (they only read the coarse bloom).

The interface surface is cleared and uploaded in bands of rows: only the bands that held something this
frame or the last. At 3408 x 2130 a full copy and upload cost about 6 ms a frame, more than the 3D scene.

The pygame window is opened before the ModernGL context (pygame owns the GL context), and every GPU
object is released before the context goes away (resize keeps the context; only targets change).
"""

from __future__ import annotations

import logging
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import moderngl
import numpy as np
import pygame

from starbound_remastered.core import pointer
from starbound_remastered.gfx import depth, shaders

log = logging.getLogger(__name__)

BLOOM_LEVELS = 6
GL_REQUIRED = 330
UI_BAND = 16  # rows per band of the interface surface that is cleared and uploaded as one piece
#: Heights offered for fullscreen below the screen's own; the width follows the screen's shape.
FULLSCREEN_HEIGHTS = (2160, 1800, 1600, 1440, 1200, 1080, 900, 800, 720)
GPU_QUERY_LAG = 3  # frames between a frame's GPU timer query and reading it (reading sooner stalls)
#: Byte masks of a pygame RGBA surface whose memory is B, G, R, A: uploaded as is and swizzled by the GPU.
_BGRA_MASKS = (0xFF0000, 0xFF00, 0xFF, 0xFF000000)


def fullscreen_sizes(screen: tuple[int, int]) -> list[tuple[int, int]]:
    """Resolutions for fullscreen on a screen of ``screen`` pixels: its own first, then the listed heights
    below it, each as wide as the screen's shape makes it (even numbers)."""
    sw, sh = screen
    out = [(sw, sh)]
    for h in FULLSCREEN_HEIGHTS:
        if h < sh:
            w = max(2, round(h * sw / sh / 2) * 2)
            out.append((w, h))
    return out


def game_size(screen: tuple[int, int], fullscreen: bool, height: int) -> tuple[int, int]:
    """The resolution the game draws at for a screen of ``screen`` pixels."""
    sw, sh = screen
    if not fullscreen or height <= 0 or height >= sh:
        return screen
    return (max(2, round(height * sw / sh / 2) * 2), height)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(first, end) index pairs of the runs of True in a 1-D boolean array."""
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    breaks = np.flatnonzero(np.diff(idx) > 1)
    starts = np.concatenate(([idx[0]], idx[breaks + 1]))
    ends = np.concatenate((idx[breaks], [idx[-1]])) + 1
    return list(zip(starts.tolist(), ends.tolist()))


class _SonameLoader:
    """Finds OpenGL functions for the current context through the runtime libraries ``libEGL.so.1`` and
    ``libGL.so.1``. moderngl before 5.13 (Debian 13 ships 5.12) opens the development names ``libEGL.so``
    and ``libGL.so``, which only exist when the -dev packages are installed."""

    def __init__(self) -> None:
        import ctypes

        def funcptr(lib, name: str) -> int:  # type: ignore[no-untyped-def]
            return ctypes.cast(getattr(lib, name, 0), ctypes.c_void_p).value or 0

        self.load_opengl_function = None
        try:
            egl = ctypes.CDLL("libEGL.so.1")
            if egl.eglGetCurrentContext():
                proc = ctypes.cast(egl.eglGetProcAddress, ctypes.CFUNCTYPE(ctypes.c_ulonglong, ctypes.c_char_p))
                self.load_opengl_function = lambda name: proc(name.encode())
                return
        except (OSError, AttributeError):
            pass
        gl = ctypes.CDLL("libGL.so.1")
        if not gl.glXGetCurrentContext():
            raise RuntimeError("no current OpenGL context")
        glx = ctypes.cast(gl.glXGetProcAddress, ctypes.CFUNCTYPE(ctypes.c_ulonglong, ctypes.c_char_p))
        self.load_opengl_function = lambda name: glx(name.encode()) or funcptr(gl, name)

    def __enter__(self) -> None:
        pass

    def __exit__(self, *args: object) -> None:
        pass

    def release(self) -> None:
        pass


def create_context() -> "moderngl.Context":
    """moderngl's context for the window, with the runtime-library loader on Linux when moderngl takes one."""
    if sys.platform.startswith("linux") and hasattr(moderngl, "init_context"):
        try:
            moderngl.init_context(_SonameLoader())
        except (OSError, RuntimeError) as error:
            log.debug("Falling back to moderngl's own GL loader: %s", error)
    ctx = moderngl.create_context(require=GL_REQUIRED)
    if ctx.version_code < GL_REQUIRED:
        raise GraphicsInitError(f"OpenGL {GL_REQUIRED // 100}.{GL_REQUIRED % 100 // 10} is needed, "
                                f"this driver has {ctx.version_code // 100}.{ctx.version_code % 100 // 10}")
    return ctx


class GraphicsInitError(RuntimeError):
    """OpenGL 3.3 core is not available (or the window could not be created)."""


#: Post effects by quality: (lens flare, edge colour fringing, colour grade). Low skips the extra taps.
POST_QUALITY = {"low": (0.0, 0.0, 1.0), "medium": (0.6, 0.0, 1.0), "high": (1.0, 0.6, 1.0),
                "ultra": (1.0, 0.8, 1.0)}


def _set_uniform(prog: moderngl.Program, name: str, value: Any) -> None:
    try:
        member = prog[name]
    except KeyError:
        return  # optimised out by the driver
    if isinstance(value, bytes):
        member.write(value)  # type: ignore[union-attr]
    else:
        member.value = value  # type: ignore[union-attr]


#: Eye adaptation: the luminance pyramid's size, and its one-texel mip level.
LUM_SIZE = 128
LUM_LEVELS = 7
#: The mean scene luminance the adapted eye settles on, at most: every lit scene (a sunlit ship or planet
#: in view) is at or above it and keeps exposure 1, the look the game is tuned for; only darker frames
#: (deep space, the night side) open the eye further, up to the scene's range.
ADAPT_KEY = 0.03
#: Bloom in the astronomical style, relative to the cinematic one.
ASTRO_BLOOM = 0.55


#: The cinematic style's look: bloom relative to its base, the anamorphic streak's extra length, the vignette,
#: the light shafts' strength, the letterbox's aspect, and the cinematic camera's shutter (fraction of a frame)
#: and aperture (circle of confusion at infinity, as a fraction of the height).
CINEMATIC_BLOOM = 1.25
CINEMATIC_ANAMORPHIC = 1.6
CINEMATIC_VIGNETTE = 0.7
SHAFTS_STRENGTH = 0.4
LETTERBOX_ASPECT = 2.39
CINE_SHUTTER = 0.5
CINE_APERTURE = 0.006


@dataclass(frozen=True)
class CinemaShot:
    """A cinematic camera this frame: its axes, vertical field of view (radians), focus distance and planes."""

    right: tuple
    up: tuple
    forward: tuple
    fov: float
    focus: float
    near: float
    far: float


#: GL_R11F_G11F_B10F: packed unsigned floats, 4 bytes a pixel instead of RGBA16F's 8 (the "compact" HDR buffers).
R11F_G11F_B10F = 0x8C3A


class Targets:
    """Offscreen targets sized to the render resolution. ``compact``: the HDR buffers in the packed 11/11/10-bit
    float format (no alpha, which no pass reads) instead of RGBA16F."""

    def __init__(self, ctx: moderngl.Context, size: tuple[int, int], samples: int, ldr: bool = False,
                 compact: bool = False) -> None:
        self.size = size
        self.samples = samples
        self.compact = compact

        def hdr_texture(sz: tuple[int, int]) -> moderngl.Texture:
            if compact:
                return ctx.texture(sz, 3, dtype="f2", internal_format=R11F_G11F_B10F)
            return ctx.texture(sz, 4, dtype="f2")

        self.color = hdr_texture(size)
        self.color.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.color.repeat_x = self.color.repeat_y = False
        self.depth = depth.DepthBuffer(ctx, size)
        self.resolved = self.depth.framebuffer([self.color])
        if samples > 1:
            if compact:
                self.ms_color = ctx.texture(size, 3, samples=samples, dtype="f2", internal_format=R11F_G11F_B10F,
                                            renderbuffer=True)
            else:
                self.ms_color = ctx.renderbuffer(size, 4, samples=samples, dtype="f2")
            self.ms_depth = depth.DepthBuffer(ctx, size, samples)
            self.scene = self.ms_depth.framebuffer([self.ms_color])
        else:
            self.ms_color = self.ms_depth = None
            self.scene = self.resolved
        self.bloom: list[tuple[moderngl.Texture, moderngl.Framebuffer]] = []
        w, h = size
        for _ in range(BLOOM_LEVELS):
            w, h = max(1, w // 2), max(1, h // 2)
            tex = hdr_texture((w, h))
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            tex.repeat_x = tex.repeat_y = False
            self.bloom.append((tex, ctx.framebuffer([tex])))
        # Lens ghosts and streak at a quarter of the 3D resolution (the second bloom level's size).
        fw, fh = self.bloom[min(1, len(self.bloom) - 1)][0].size
        self.flare = hdr_texture((fw, fh))
        self.flare.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.flare.repeat_x = self.flare.repeat_y = False
        self.flare_fbo = ctx.framebuffer([self.flare])
        # Light shafts, at the flare's size (the cinematic style).
        self.shafts = hdr_texture((fw, fh))
        self.shafts.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.shafts.repeat_x = self.shafts.repeat_y = False
        self.shafts_fbo = ctx.framebuffer([self.shafts])
        # The cinematic camera's output (motion blur, depth of field) and its copy of the depth: made on first use.
        self.cine: moderngl.Texture | None = None
        self.cine_fbo: moderngl.Framebuffer | None = None
        self.depth_copy: depth.DepthCopy | None = None
        self._hdr_texture = hdr_texture
        # Below the screen's resolution, the post pass writes the finished image here and a last pass stretches
        # and sharpens it to the screen (so the post effects cost the 3D resolution, not the screen's).
        self.ldr: moderngl.Texture | None = None
        self.ldr_fbo: moderngl.Framebuffer | None = None
        if ldr:
            self.ldr = ctx.texture(size, 4)
            self.ldr.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self.ldr.repeat_x = self.ldr.repeat_y = False
            self.ldr_fbo = ctx.framebuffer([self.ldr])

    def release(self) -> None:
        if self.ldr_fbo is not None:
            self.ldr_fbo.release()
            self.ldr.release()  # type: ignore[union-attr]
        self.flare_fbo.release()
        self.flare.release()
        self.shafts_fbo.release()
        self.shafts.release()
        if self.cine_fbo is not None:
            self.cine_fbo.release()
            self.cine.release()  # type: ignore[union-attr]
        if self.depth_copy is not None:
            self.depth_copy.release()
        for tex, fbo in self.bloom:
            fbo.release()
            tex.release()
        if self.ms_color is not None:
            self.scene.release()
            self.ms_color.release()
            self.ms_depth.release()  # type: ignore[union-attr]
        self.resolved.release()
        self.depth.release()
        self.color.release()


class GLWindow:
    def __init__(self, display_config: Any, title: str, headless: bool = False) -> None:
        self.config = display_config
        self.title = title
        self.headless = headless
        self.ctx: moderngl.Context | None = None
        self.size = (display_config.width, display_config.height)
        self.screen_size = self.size
        self.render_size = self.size
        self.targets: Targets | None = None
        self.ui_surface = pygame.Surface(self.size, pygame.SRCALPHA)
        self.ui_texture: moderngl.Texture | None = None
        self.renderer: Any = None
        self.blur = 0.0
        self.fade = 0.0
        self.flash = (0.0, 0.0, 0.0)
        self.exposure = 1.0
        self.capture_next: Any = None
        self.gpu_ms = 0.0  # CPU time of end_frame (post, interface upload), ms
        self.gpu_frame_ms = 0.0  # GPU time of the last measured frame, ms (timer queries; 0 when unsupported)
        self.ui_upload_rows = 0  # interface rows uploaded last frame (diagnostics)
        self._ui_bands: np.ndarray | None = None  # bands of the interface surface that held something last frame
        self._gpu_queries: list[Any] = []
        self._gpu_frame = 0
        self._gpu_open = False
        self.gl_info: dict[str, str] = {}
        self._time = time.perf_counter()
        self._programs: dict[str, moderngl.Program] = {}
        self._fs_vao: moderngl.VertexArray | None = None
        #: The eye adaptation's exposure range this frame: (1, 1) unless the scene asks for more (in space, in
        #: the astronomical style: ``(1, sim.sky.ADAPT_MAX)``). Reset every frame.
        self.adapt_range = (1.0, 1.0)
        #: The cinematic camera this frame (``cinema_shot``): set by cutscenes and the title screen.
        self.cinema: CinemaShot | None = None
        self._prev_cinema: CinemaShot | None = None
        #: Letterbox bars this frame (the flight scenes set it when the setting is on).
        self.letterbox = False
        self.shafts_strength = 0.0  # the light shafts' strength last frame (diagnostics, checks)
        self._lum: moderngl.Texture | None = None
        self._lum_fbo: moderngl.Framebuffer | None = None
        self._adapt: list[tuple[moderngl.Texture, moderngl.Framebuffer]] = []
        self._adapt_i = 0
        self._adapt_clock: float | None = None

    # Window ------------------------------------------------------------------------------------------
    @property
    def gl_ready(self) -> bool:
        return self.ctx is not None

    def open(self) -> None:
        cfg = self.config
        if self.headless:
            self.size = (cfg.width, cfg.height)
            self.ui_surface = pygame.Surface(self.size, pygame.SRCALPHA)
            pygame.display.set_mode((1, 1))
            return
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
        pygame.display.gl_set_attribute(pygame.GL_DOUBLEBUFFER, 1)
        pygame.display.gl_set_attribute(pygame.GL_DEPTH_SIZE, 24)
        flags = pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE
        if cfg.fullscreen:
            flags |= pygame.FULLSCREEN
            desktop = pygame.display.get_desktop_sizes()[0] if pygame.display.get_desktop_sizes() else (1920, 1080)
            size = desktop
        else:
            size = (cfg.width, cfg.height)
        icon = Path(__file__).resolve().parent.parent / "assets" / "icon.png"
        try:
            pygame.display.set_icon(pygame.image.load(str(icon)))  # before set_mode, so the window gets it
        except (pygame.error, FileNotFoundError):
            pass
        try:
            pygame.display.set_mode(size, flags, vsync=1 if cfg.vsync else 0)
        except pygame.error:
            try:
                pygame.display.set_mode(size, flags)
            except pygame.error as error:
                raise GraphicsInitError(f"could not open an OpenGL 3.3 window: {error}") from error
        pygame.display.set_caption(self.title)
        try:
            self.ctx = create_context()
        except Exception as error:  # noqa: BLE001 - any failure means no usable GL
            raise GraphicsInitError(f"OpenGL 3.3 core is not available: {error}") from error
        info = self.ctx.info
        self.gl_info = {"renderer": str(info.get("GL_RENDERER", "?")), "version": str(info.get("GL_VERSION", "?")),
                        "vendor": str(info.get("GL_VENDOR", "?"))}
        log.info("OpenGL: %s / %s / %s", self.gl_info["vendor"], self.gl_info["renderer"], self.gl_info["version"])
        from starbound_remastered.gfx import camera

        camera.configure_depth(depth.setup(self.ctx))
        self._build_programs()
        try:
            self._gpu_queries = [self.ctx.query(time=True) for _ in range(GPU_QUERY_LAG + 1)]
        except Exception:  # noqa: BLE001 - timer queries are optional (diagnostics only)
            self._gpu_queries = []
        self.screen_size = pygame.display.get_window_size()
        self.size = self._game_size()
        self._layout()

    def _game_size(self) -> tuple[int, int]:
        return game_size(self.screen_size, bool(self.config.fullscreen), int(getattr(self.config, "fullscreen_height", 0)))

    @property
    def scaled(self) -> bool:
        """True when the game draws at a lower resolution than the screen and the image is stretched."""
        return self.size != self.screen_size

    def _build_programs(self) -> None:
        ctx = self.ctx
        assert ctx is not None
        vs = shaders.FULLSCREEN_VS
        self._programs = {name: ctx.program(vertex_shader=vs, fragment_shader=fs)
                          for name, fs in (("down", shaders.DOWN_FS), ("up", shaders.UP_FS),
                                           ("post", shaders.POST_FS), ("ui", shaders.UI_FS),
                                           ("flare", shaders.FLARE_FS), ("upscale", shaders.UPSCALE_FS),
                                           ("lum", shaders.LUM_FS), ("adapt", shaders.ADAPT_FS),
                                           ("shafts", shaders.SHAFTS_FS), ("cine", shaders.CINE_FS))}
        self._fs_vao = ctx.vertex_array(self._programs["post"], [])
        self._vaos = {name: ctx.vertex_array(p, []) for name, p in self._programs.items()}
        # Eye adaptation: the luminance pyramid and two one-texel exposures (read one, write the other).
        self._lum = ctx.texture((LUM_SIZE, LUM_SIZE), 2, dtype="f2")
        self._lum.repeat_x = self._lum.repeat_y = False
        self._lum_fbo = ctx.framebuffer([self._lum])
        self._adapt = []
        for _ in range(2):
            tex = ctx.texture((1, 1), 1, dtype="f4")
            tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
            fbo = ctx.framebuffer([tex])
            fbo.clear(0.0, 0.0, 0.0, 0.0)  # no exposure yet: the first frame takes its target at once
            self._adapt.append((tex, fbo))
        self._adapt_i = 0
        self._adapt_clock = None

    def _layout(self) -> None:
        ctx = self.ctx
        w, h = self.size
        scale = max(0.5, min(1.0, float(self.config.render_scale)))
        rs = (max(1, int(w * scale)), max(1, int(h * scale)))
        samples = int(self.config.msaa)
        if ctx is not None:
            max_samples = ctx.max_samples
            samples = min(samples, max_samples) if samples > 1 else 0
            ldr = rs != tuple(self.screen_size)
            compact = getattr(self.config, "hdr_buffers", "full") == "compact"
            if (self.targets is None or self.targets.size != rs or self.targets.samples != samples
                    or (self.targets.ldr is not None) != ldr or self.targets.compact != compact):
                if self.targets is not None:
                    self.targets.release()
                try:
                    self.targets = Targets(ctx, rs, samples, ldr, compact)
                except moderngl.Error:
                    if not compact:
                        raise
                    log.warning("Compact HDR buffers are not supported here: using 16-bit float buffers")
                    self.targets = Targets(ctx, rs, samples, ldr)
                    self.targets.compact = True  # don't retry every frame
            if self.ui_texture is None or self.ui_texture.size != (w, h):
                if self.ui_texture is not None:
                    self.ui_texture.release()
                self.ui_texture = ctx.texture((w, h), 4)
                self._ui_bands = None
            # Stretched to a larger screen: filter the interface so text isn't blocky.
            smooth = moderngl.LINEAR if self.scaled else moderngl.NEAREST
            self.ui_texture.filter = (smooth, smooth)
        self.render_size = rs
        if self.ui_surface.get_size() != (w, h):
            self.ui_surface = pygame.Surface((w, h), pygame.SRCALPHA)
            self._ui_bands = None
        if self.ui_texture is not None:
            self.ui_texture.swizzle = "BGRA" if self._ui_direct() else "RGBA"
        sw, sh = self.screen_size
        pointer.set_scale(w / max(1, sw), h / max(1, sh))

    def handle_resize(self) -> None:
        if self.headless:
            return
        self.screen_size = pygame.display.get_window_size()
        if not self.config.fullscreen:
            self.config.width, self.config.height = self.screen_size
        self.size = self._game_size()
        self._layout()

    def settings_changed(self) -> None:
        """MSAA, render scale, vsync or the fullscreen resolution changed in the settings menu."""
        if not self.headless:
            self.size = self._game_size()
        self._layout()

    def toggle_fullscreen(self) -> None:
        if self.headless:
            return
        self.config.fullscreen = not self.config.fullscreen
        pygame.display.toggle_fullscreen()
        self.handle_resize()

    def resize(self, size: tuple[int, int]) -> None:
        """Programmatic resize (settings, tests)."""
        if self.headless:
            self.size = self.screen_size = size
            self.config.width, self.config.height = size
            self.ui_surface = pygame.Surface(size, pygame.SRCALPHA)
            return
        pygame.display.set_mode(size, pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE,
                                vsync=1 if self.config.vsync else 0)
        self.handle_resize()

    def release(self) -> None:
        """Free every GPU object (before pygame quits)."""
        if self.renderer is not None:
            self.renderer.release()
            self.renderer = None
        if self.targets is not None:
            self.targets.release()
            self.targets = None
        if self.ui_texture is not None:
            self.ui_texture.release()
            self.ui_texture = None
        for query in self._gpu_queries:
            release = getattr(query, "release", None)  # moderngl 5 queries have none: the context frees them
            if release is not None:
                release()
        self._gpu_queries = []
        for vao in getattr(self, "_vaos", {}).values():
            vao.release()
        if self._fs_vao is not None:
            self._fs_vao.release()
            self._fs_vao = None
        for prog in self._programs.values():
            prog.release()
        self._programs = {}
        for tex, fbo in self._adapt:
            fbo.release()
            tex.release()
        self._adapt = []
        if self._lum_fbo is not None:
            self._lum_fbo.release()
            self._lum.release()  # type: ignore[union-attr]
            self._lum_fbo = self._lum = None
        if self.ctx is not None:
            self.ctx.release()
            self.ctx = None

    # Frame -------------------------------------------------------------------------------------------
    def cinema_shot(self, view: Any, focus: float) -> None:
        """This frame is a cinematic shot (a cutscene, the title screen): in the cinematic style, motion blur
        from the camera's turn and depth of field focused ``focus`` metres from the eye."""
        self.cinema = CinemaShot(tuple(view.right), tuple(view.up), tuple(view.forward), float(view.fov),
                                 float(focus), float(view.near), float(view.far))

    def begin_frame(self) -> None:
        self._clear_ui()
        self.blur = 0.0
        self.fade = 0.0
        self.flash = (0.0, 0.0, 0.0)
        self.adapt_range = (1.0, 1.0)
        self._prev_cinema = self.cinema
        self.cinema = None
        self.letterbox = False
        if self.renderer is not None:
            self.renderer.lights = []
        if self.ctx is None or self.targets is None:
            return
        if self.renderer is not None:
            # Background texture bakes, before the scene pass binds its own targets and state.
            self.renderer.bakery.step()
        self._gpu_begin()
        self.targets.scene.use()
        self.ctx.viewport = (0, 0, *self.targets.size)
        self.ctx.clear(0.0, 0.0, 0.0, 1.0, depth=depth.clear_value(self.ctx))

    def _shafts_pass(self, t: Targets, aspect: tuple[float, float]) -> float:
        """Light shafts from the brightest star on or near the screen (``Renderer.lights``) into ``t.shafts``.
        Returns their strength for the post pass (0: none this frame)."""
        lights = getattr(self.renderer, "lights", None) or []
        best = None
        for light in lights:
            u, v, size, power = light
            if -0.25 <= u <= 1.25 and -0.25 <= v <= 1.25 and (best is None or power > best[3]):
                best = light
        if best is None:
            return 0.0
        u, v, size, power = best
        ctx = self.ctx
        sp = self._programs["shafts"]
        t.shafts_fbo.use()
        ctx.viewport = (0, 0, *t.shafts.size)
        t.bloom[0][0].use(location=0)
        _set_uniform(sp, "u_bright", 0)
        _set_uniform(sp, "u_light", (u, v))
        _set_uniform(sp, "u_radius", max(0.03, min(0.2, size * 2.5)))
        _set_uniform(sp, "u_aspect", aspect)
        self._vaos["shafts"].render(moderngl.TRIANGLES, vertices=3)
        # Fainter as the star leaves the screen (its rays would come from nowhere).
        edge = max(0.0, max(-u, u - 1.0, -v, v - 1.0)) / 0.25
        return SHAFTS_STRENGTH * max(0.0, 1.0 - edge)

    def _cinema_pass(self, t: Targets) -> moderngl.Texture | None:
        """The cinematic camera: motion blur and depth of field into ``t.cine`` (``None`` if both are off)."""
        cfg, shot, ctx = self.config, self.cinema, self.ctx
        assert shot is not None and ctx is not None
        prev = self._prev_cinema
        motion = CINE_SHUTTER if getattr(cfg, "motion_blur", True) and prev is not None else 0.0
        focus = shot.focus if getattr(cfg, "depth_of_field", True) and shot.focus > 0 else 0.0
        if motion <= 0.0 and focus <= 0.0:
            return None
        if t.cine is None:
            t.cine = t._hdr_texture(t.size)
            t.cine.filter = (moderngl.LINEAR, moderngl.LINEAR)
            t.cine.repeat_x = t.cine.repeat_y = False
            t.cine_fbo = ctx.framebuffer([t.cine])
        cp = self._programs["cine"]
        if focus > 0.0:
            try:
                if t.depth_copy is None:
                    t.depth_copy = depth.DepthCopy(ctx, t.size)
                t.depth_copy.blit(t.scene)
                t.depth_copy.texture.use(location=1)
            except OSError:
                log.warning("Depth of field unavailable: no readable depth copy", exc_info=True)
                focus = 0.0
        tan_y = math.tan(shot.fov / 2)
        tan = (tan_y * self.size[0] / max(1, self.size[1]), tan_y)
        assert t.cine_fbo is not None
        t.cine_fbo.use()
        ctx.viewport = (0, 0, *t.size)
        t.color.use(location=0)
        _set_uniform(cp, "u_scene", 0)
        _set_uniform(cp, "u_depth", 1)
        _set_uniform(cp, "u_right", shot.right)
        _set_uniform(cp, "u_up", shot.up)
        _set_uniform(cp, "u_forward", shot.forward)
        _set_uniform(cp, "u_tan", tan)
        p = prev or shot
        _set_uniform(cp, "u_prev_right", p.right)
        _set_uniform(cp, "u_prev_up", p.up)
        _set_uniform(cp, "u_prev_forward", p.forward)
        _set_uniform(cp, "u_motion", motion)
        _set_uniform(cp, "u_focus", focus)
        _set_uniform(cp, "u_aperture", CINE_APERTURE)
        _set_uniform(cp, "u_near", shot.near)
        _set_uniform(cp, "u_far", shot.far if math.isfinite(shot.far) else 1e30)
        _set_uniform(cp, "u_reversed", 1 if depth.reversed_z(ctx) else 0)
        _set_uniform(cp, "u_texel", (1.0 / t.size[0], 1.0 / t.size[1]))
        self._vaos["cine"].render(moderngl.TRIANGLES, vertices=3)
        return t.cine

    def _adapt_step(self, t: Targets) -> None:
        """Measure the frame's luminance and move the adapted exposure towards it (all on the GPU)."""
        ctx = self.ctx
        assert ctx is not None and self._lum_fbo is not None and self._lum is not None
        now = time.perf_counter()
        dt = 0.0 if self._adapt_clock is None else max(0.0, min(0.25, now - self._adapt_clock))
        self._adapt_clock = now
        lum = self._programs["lum"]
        self._lum_fbo.use()
        ctx.viewport = (0, 0, LUM_SIZE, LUM_SIZE)
        t.color.use(location=0)
        _set_uniform(lum, "u_scene", 0)
        w, h = t.size
        _set_uniform(lum, "u_step", (w / LUM_SIZE / 4.0 / w, h / LUM_SIZE / 4.0 / h))
        self._vaos["lum"].render(moderngl.TRIANGLES, vertices=3)
        self._lum.build_mipmaps()
        prev_tex, _ = self._adapt[self._adapt_i]
        nxt = 1 - self._adapt_i
        _, out_fbo = self._adapt[nxt]
        out_fbo.use()
        ctx.viewport = (0, 0, 1, 1)
        ad = self._programs["adapt"]
        self._lum.use(location=0)
        prev_tex.use(location=1)
        _set_uniform(ad, "u_lum", 0)
        _set_uniform(ad, "u_prev", 1)
        _set_uniform(ad, "u_level", float(LUM_LEVELS))
        lo, hi = self.adapt_range
        _set_uniform(ad, "u_range", (float(lo), float(hi)))
        _set_uniform(ad, "u_key", ADAPT_KEY)
        # The adaptation-speed setting scales the eye's time constants (0.35 s darkening, 2.2 s brightening).
        _set_uniform(ad, "u_dt", dt * max(0.25, min(4.0, float(getattr(self.config, "adaptation_speed", 1.0)))))
        _set_uniform(ad, "u_manual", 0.0 if getattr(self.config, "eye_adaptation", True) else 1.0)
        self._vaos["adapt"].render(moderngl.TRIANGLES, vertices=3)
        self._adapt_i = nxt

    def adapted_exposure(self) -> float:
        """The eye's current exposure (reads back from the GPU: for tests and diagnostics, not per frame)."""
        if not self._adapt:
            return 1.0
        return float(np.frombuffer(self._adapt[self._adapt_i][0].read(), dtype="f4")[0])

    def end_frame(self) -> None:
        if self.ctx is None or self.targets is None:
            return
        ctx = self.ctx
        t = self.targets
        t0 = time.perf_counter()
        ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE | moderngl.BLEND)
        if t.scene is not t.resolved:
            ctx.copy_framebuffer(t.resolved, t.scene)
        if self.blur > 0:
            t.color.build_mipmaps()
            t.color.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        else:
            t.color.filter = (moderngl.LINEAR, moderngl.LINEAR)
        cfg = self.config
        self._adapt_step(t)
        astronomical = getattr(cfg, "visual_style", "cinematic") == "astronomical"
        scene_tex = t.color
        if not astronomical and self.cinema is not None:
            scene_tex = self._cinema_pass(t) or t.color
        # Bloom (restrained in the astronomical style: the eye's scatter, not a soft-focus lens; fuller in the
        # cinematic one, for engines, lasers and stars).
        bloom_on = bool(cfg.bloom) and cfg.bloom_strength > 0
        bloom_gain = float(cfg.bloom_strength) * 0.35 * (ASTRO_BLOOM if astronomical else CINEMATIC_BLOOM)
        if bloom_on:
            down, up = self._programs["down"], self._programs["up"]
            src = t.color
            for i, (tex, fbo) in enumerate(t.bloom):
                fbo.use()
                ctx.viewport = (0, 0, *tex.size)
                src.use(location=0)
                _set_uniform(down, "u_src", 0)
                _set_uniform(down, "u_texel", (1.0 / src.size[0], 1.0 / src.size[1]))
                _set_uniform(down, "u_threshold", 1.0 if i == 0 else -1.0)
                self._vaos["down"].render(moderngl.TRIANGLES, vertices=3)
                src = tex
            ctx.enable(moderngl.BLEND)
            ctx.blend_func = moderngl.ONE, moderngl.ONE
            for i in range(len(t.bloom) - 1, 0, -1):
                src_tex = t.bloom[i][0]
                dst_tex, dst_fbo = t.bloom[i - 1]
                dst_fbo.use()
                ctx.viewport = (0, 0, *dst_tex.size)
                src_tex.use(location=0)
                _set_uniform(up, "u_src", 0)
                _set_uniform(up, "u_texel", (1.0 / src_tex.size[0], 1.0 / src_tex.size[1]))
                _set_uniform(up, "u_radius", 1.0)
                self._vaos["up"].render(moderngl.TRIANGLES, vertices=3)
            ctx.disable(moderngl.BLEND)
        flare, aberration, grade = POST_QUALITY.get(cfg.quality, POST_QUALITY["high"])
        if astronomical:
            flare = aberration = grade = 0.0  # no lens ghosts, fringing or grade: the sky's own colours
        aspect = (self.size[0] / max(1, self.size[1]), 1.0)
        shafts = 0.0
        if not astronomical and bloom_on and getattr(cfg, "light_shafts", True):
            shafts = self._shafts_pass(t, aspect)
        self.shafts_strength = shafts
        if bloom_on and flare > 0:
            fp = self._programs["flare"]
            t.flare_fbo.use()
            ctx.viewport = (0, 0, *t.flare.size)
            t.bloom[min(2, len(t.bloom) - 1)][0].use(location=0)
            _set_uniform(fp, "u_bloom_wide", 0)
            _set_uniform(fp, "u_anamorphic", 0.0 if astronomical else CINEMATIC_ANAMORPHIC)
            _set_uniform(fp, "u_glare", 0.0 if astronomical else 1.0)
            _set_uniform(fp, "u_flare", flare)
            _set_uniform(fp, "u_bloom_strength", bloom_gain)
            _set_uniform(fp, "u_aspect", aspect)
            self._vaos["flare"].render(moderngl.TRIANGLES, vertices=3)
        # Tone map: straight to the window, or at the 3D resolution into ``ldr`` and then stretched to it.
        if t.ldr_fbo is not None:
            t.ldr_fbo.use()
            ctx.viewport = (0, 0, *t.size)
        else:
            ctx.screen.use()
            ctx.viewport = (0, 0, *self.screen_size)
            ctx.clear(0.0, 0.0, 0.0, 1.0)
        post = self._programs["post"]
        scene_tex.use(location=0)
        t.bloom[0][0].use(location=1)
        t.flare.use(location=3)
        t.shafts.use(location=5)
        _set_uniform(post, "u_scene", 0)
        _set_uniform(post, "u_bloom", 1)
        _set_uniform(post, "u_flare_tex", 3)
        _set_uniform(post, "u_shafts_tex", 5)
        _set_uniform(post, "u_shafts", shafts)
        _set_uniform(post, "u_grain", 0.0 if astronomical or not getattr(cfg, "film_grain", True) else 1.0)
        _set_uniform(post, "u_vignette", 0.45 if astronomical else CINEMATIC_VIGNETTE)
        letterbox = 0.0
        if self.letterbox and not astronomical:
            letterbox = min(0.5, 0.5 * (self.size[0] / max(1, self.size[1])) / LETTERBOX_ASPECT)
            letterbox = letterbox if letterbox < 0.499 else 0.0
        _set_uniform(post, "u_letterbox", letterbox)
        _set_uniform(post, "u_bloom_strength", bloom_gain if bloom_on else 0.0)
        adaptive = self.adapt_range != (1.0, 1.0)
        bias = 2.0 ** float(getattr(cfg, "exposure_ev", 0.0)) if adaptive else 1.0
        _set_uniform(post, "u_exposure", self.exposure * bias)
        self._adapt[self._adapt_i][0].use(location=4)
        _set_uniform(post, "u_adapt", 4)
        _set_uniform(post, "u_flare", flare)
        _set_uniform(post, "u_aberration", aberration)
        _set_uniform(post, "u_grade", grade)
        _set_uniform(post, "u_aspect", aspect)
        _set_uniform(post, "u_blur", max(0.0, min(1.0, self.blur)))
        _set_uniform(post, "u_fade", max(0.0, min(1.0, self.fade)))
        _set_uniform(post, "u_flash", tuple(self.flash))
        _set_uniform(post, "u_time", (time.perf_counter() - self._time) % 100.0)
        self._vaos["post"].render(moderngl.TRIANGLES, vertices=3)
        if t.ldr is not None:
            # Stretch to the screen and sharpen: more the further it is stretched.
            up = self._programs["upscale"]
            ctx.screen.use()
            ctx.viewport = (0, 0, *self.screen_size)
            t.ldr.use(location=0)
            stretch = t.size[0] / max(1, self.screen_size[0])
            _set_uniform(up, "u_src", 0)
            _set_uniform(up, "u_texel", (1.0 / t.size[0], 1.0 / t.size[1]))
            _set_uniform(up, "u_sharpen", min(1.0, 0.45 + (1.0 - stretch) * 0.9))
            _set_uniform(up, "u_time", (time.perf_counter() - self._time) % 100.0)
            self._vaos["upscale"].render(moderngl.TRIANGLES, vertices=3)
        # Interface.
        assert self.ui_texture is not None
        self._upload_ui()
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        self.ui_texture.use(location=0)
        _set_uniform(self._programs["ui"], "u_ui", 0)
        self._vaos["ui"].render(moderngl.TRIANGLES, vertices=3)
        ctx.disable(moderngl.BLEND)
        self._gpu_end()
        self.gpu_ms = (time.perf_counter() - t0) * 1000
        if self.capture_next is not None:
            self._capture(self.capture_next)
            self.capture_next = None

    # Interface surface ---------------------------------------------------------------------------------------
    def _ui_direct(self) -> bool:
        """The surface's memory can go to the GPU as it is (B, G, R, A rows with no padding)."""
        surf = self.ui_surface
        return (sys.byteorder == "little" and surf.get_masks() == _BGRA_MASKS
                and surf.get_pitch() == surf.get_width() * 4)

    def _clear_ui(self) -> None:
        """Clear the interface surface: only the bands that held something last frame (the rest are clear)."""
        surf = self.ui_surface
        bands = self._ui_bands
        if bands is None or self.ctx is None:
            surf.fill((0, 0, 0, 0))
            return
        w, h = surf.get_size()
        for b0, b1 in _runs(bands):
            surf.fill((0, 0, 0, 0), (0, b0 * UI_BAND, w, min(h, b1 * UI_BAND) - b0 * UI_BAND))

    def _upload_ui(self) -> None:
        """Send the interface surface to its texture: the bands that hold something now, and those that did
        last frame (to clear them on the GPU too)."""
        assert self.ui_texture is not None
        surf = self.ui_surface
        w, h = surf.get_size()
        if not self._ui_direct():
            self.ui_texture.write(pygame.image.tobytes(surf, "RGBA", False))
            self._ui_bands = None
            self.ui_upload_rows = h
            return
        pitch = w * 4
        proxy = surf.get_buffer()  # locks the surface until released below
        try:
            raw = memoryview(proxy).cast("B")
            words = np.frombuffer(raw, dtype=np.uint64 if (pitch * h) % 8 == 0 else np.uint32)
            per_row = pitch // words.itemsize
            full = h // UI_BAND
            n = full + (1 if h % UI_BAND else 0)
            now = np.zeros(n, dtype=bool)
            if full:
                now[:full] = words[: full * UI_BAND * per_row].reshape(full, UI_BAND * per_row).max(axis=1) != 0
            if n > full:
                now[full] = bool(words[full * UI_BAND * per_row:].max() != 0)
            if self._ui_bands is None or len(self._ui_bands) != n:
                send = np.ones(n, dtype=bool)  # the texture may hold anything: send it all once
            else:
                send = now | self._ui_bands
            rows = 0
            for b0, b1 in _runs(send):
                y0, y1 = b0 * UI_BAND, min(h, b1 * UI_BAND)
                self.ui_texture.write(raw[y0 * pitch: y1 * pitch], viewport=(0, y0, w, y1 - y0))
                rows += y1 - y0
            self.ui_upload_rows = rows
            self._ui_bands = now
            del words, raw
        finally:
            del proxy

    # GPU timing ---------------------------------------------------------------------------------------------
    def _gpu_begin(self) -> None:
        if not self._gpu_queries or self._gpu_open:
            return
        slot = self._gpu_frame % len(self._gpu_queries)
        query = self._gpu_queries[slot]
        if self._gpu_frame >= len(self._gpu_queries):
            try:
                self.gpu_frame_ms = query.elapsed / 1e6  # issued GPU_QUERY_LAG frames ago: ready by now
            except Exception:  # noqa: BLE001
                self.gpu_frame_ms = 0.0
        query.__enter__()
        self._gpu_open = True

    def _gpu_end(self) -> None:
        if not self._gpu_open:
            return
        slot = self._gpu_frame % len(self._gpu_queries)
        self._gpu_queries[slot].__exit__(None, None, None)
        self._gpu_open = False
        self._gpu_frame += 1

    def present(self) -> None:
        if self.ctx is None:
            return
        pygame.display.flip()

    def _capture(self, path: Any) -> None:
        ctx = self.ctx
        assert ctx is not None
        w, h = self.screen_size
        data = ctx.screen.read(viewport=(0, 0, w, h), components=3, alignment=1)
        # Some drivers flag the read of the window's own buffer (GL_INVALID_OPERATION) though the pixels arrive:
        # clear it here so it doesn't surface in the next call that checks for errors.
        error = ctx.error
        if error != "GL_NO_ERROR":
            log.debug("Screenshot read reported %s", error)
        image = pygame.image.frombytes(data, (w, h), "RGB", True)
        try:
            pygame.image.save(image, str(path))
        except (OSError, pygame.error):  # a full disk mustn't end the game
            log.exception("Can't save %s", path)
            return
        log.info("Saved screenshot %s", path)

    def screenshot_stats(self) -> dict[str, Any]:
        """Distinct colours and mean brightness of the window (smoke tests)."""
        ctx = self.ctx
        if ctx is None:
            return {"distinct_colours": 0, "mean": 0.0}
        w, h = self.screen_size
        data = ctx.screen.read(viewport=(0, 0, w, h), components=3, alignment=1)
        step = max(1, (w * h) // 20000) * 3
        samples = {data[i:i + 3] for i in range(0, len(data) - 2, step)}
        mean = sum(data[::step]) / max(1, len(data[::step]))
        return {"distinct_colours": len(samples), "mean": mean, "size": [w, h]}
