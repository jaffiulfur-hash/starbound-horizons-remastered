"""The remaster's window: an OpenGL 3.3 core window that presents a 3D view plus the original 2D HUD.

:class:`GLDisplay` subclasses the original :class:`~starbound_horizons.render.display.Display`, so
everything that talks to the display (settings, pointer mapping, the app loop) keeps working.

* Pygame creates the window (``OPENGL | DOUBLEBUF``, resizable) *before* ModernGL wraps its context.
* ``internal`` is a 640x360 surface with alpha. Every original scene still draws into it; the flight
  scene leaves it transparent where the 3D view should show through.
* ``present()``: if the flight scene submitted a 3D frame, draw it (optionally into an off-screen
  multisampled target at a render scale), then composite the HUD texture into the aspect-correct
  viewport with nearest sampling, CRT scanlines and vignette, then flip.
* Opening the window again (fullscreen, window scale, vsync) releases every GPU resource first and
  builds them again on the new context, so a driver that recreates the context loses nothing.
* ``headless=True`` keeps the original software path (no GL): for simulation tests under the dummy
  SDL video driver.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pygame

from starbound_horizons.core.config import INTERNAL_HEIGHT, INTERNAL_WIDTH, DisplayConfig
from starbound_horizons.render.display import Display, compute_viewport, max_window_scale

from remastered.settings import RemasterSettings

log = logging.getLogger(__name__)


class GraphicsInitError(RuntimeError):
    """OpenGL 3.3 could not be set up; the message says what to try."""


class GLDisplay(Display):
    def __init__(self, config: DisplayConfig, title: str, platform=None,  # type: ignore[no-untyped-def]
                 settings: RemasterSettings | None = None, headless: bool = False) -> None:
        super().__init__(config, title, platform)
        self.settings = settings if settings is not None else RemasterSettings()
        self.headless = headless
        self.internal = pygame.Surface((INTERNAL_WIDTH, INTERNAL_HEIGHT), pygame.SRCALPHA)
        self.ctx: Any = None
        self.renderer: Any = None
        self._hud_tex: Any = None
        self._hud_prog: Any = None
        self._hud_vao: Any = None
        self._blit_prog: Any = None
        self._blit_vao: Any = None
        self._offscreen: dict[str, Any] = {}
        self._offscreen_key: tuple | None = None
        self._frame: tuple[str, Any, float] | None = None  # what to draw in 3D this frame
        self._title: Any = None
        self.capture_next: Path | None = None
        self.last_capture: pygame.Surface | None = None
        self.gl_info: dict[str, str] = {}
        self.last_3d_ms = 0.0
        self.msaa_active = 0

    # Window -------------------------------------------------------------------------------------------
    def open(self) -> None:
        if self.headless:
            if self.window is None:
                self.window = pygame.display.set_mode((INTERNAL_WIDTH, INTERNAL_HEIGHT))
            self.window_size = self.window.get_size()
            self._layout()
            return
        self.release_gl()
        pygame.display.set_caption(self.title)
        windowed_size = (INTERNAL_WIDTH * 2, INTERNAL_HEIGHT * 2)
        if self.platform.display.windowed and not self.config.fullscreen:
            desktop = self.desktop_size()
            scale = min(self.config.window_scale, max_window_scale(desktop)) if desktop else self.config.window_scale
            windowed_size = (INTERNAL_WIDTH * scale, INTERNAL_HEIGHT * scale)
        size, flags = self.platform.window_mode(self.config.fullscreen, windowed_size)
        flags |= pygame.OPENGL | pygame.DOUBLEBUF
        if not flags & pygame.FULLSCREEN:
            flags |= pygame.RESIZABLE
        for attr, value in ((pygame.GL_CONTEXT_MAJOR_VERSION, 3), (pygame.GL_CONTEXT_MINOR_VERSION, 3),
                            (pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE),
                            (pygame.GL_DEPTH_SIZE, 24), (pygame.GL_DOUBLEBUFFER, 1)):
            pygame.display.gl_set_attribute(attr, value)
        try:
            self.window = self._set_mode(size, flags, 1 if self.config.vsync else 0)
        except pygame.error as exc:
            raise GraphicsInitError(f"could not open an OpenGL 3.3 core window: {exc}") from exc
        self._create_context()
        self.window_size = pygame.display.get_window_size()
        log.info("GL window %dx%d fullscreen=%s vsync=%s", *self.window_size, bool(flags & pygame.FULLSCREEN),
                 self.config.vsync)
        self._layout()

    def _create_context(self) -> None:
        try:
            import moderngl
        except ImportError as exc:
            raise GraphicsInitError("ModernGL is not installed (pip install -r requirements-remastered.txt)") from exc
        try:
            self.ctx = moderngl.create_context(require=330)
        except Exception as exc:  # noqa: BLE001 - every driver fails differently
            raise GraphicsInitError(f"OpenGL 3.3 core is not available: {exc}") from exc
        info = self.ctx.info
        self.gl_info = {k: str(info.get(k, "")) for k in ("GL_VENDOR", "GL_RENDERER", "GL_VERSION")}
        log.info("OpenGL: %s | %s | %s", self.gl_info["GL_VENDOR"], self.gl_info["GL_RENDERER"],
                 self.gl_info["GL_VERSION"])
        from remastered.gfx import shaders
        from remastered.gfx.renderer import SpaceRenderer

        try:
            self.renderer = SpaceRenderer(self.ctx, self.settings)
            self._hud_prog = self.ctx.program(vertex_shader=shaders.HUD_VS, fragment_shader=shaders.HUD_FS)
            self._hud_vao = self.ctx.vertex_array(self._hud_prog, [])
            self._blit_prog = self.ctx.program(vertex_shader=shaders.FULLSCREEN_VS, fragment_shader=shaders.BLIT_FS)
            self._blit_vao = self.ctx.vertex_array(self._blit_prog, [])
            self._hud_tex = self.ctx.texture((INTERNAL_WIDTH, INTERNAL_HEIGHT), 4)
            self._hud_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
            self._hud_tex.repeat_x = self._hud_tex.repeat_y = False
        except Exception as exc:  # noqa: BLE001 - a shader the driver rejects
            raise GraphicsInitError(f"shader setup failed: {exc}") from exc

    @property
    def gl_ready(self) -> bool:
        return self.ctx is not None and self.renderer is not None

    def release_gl(self) -> None:
        """Free every GPU object (before the window or context goes away). Safe to call twice."""
        self._frame = None
        for obj in self._offscreen.values():
            obj.release()
        self._offscreen = {}
        if self.renderer is not None:
            try:
                self.renderer.release()
            except Exception:  # noqa: BLE001 - releasing must not stop the shutdown
                log.exception("Error releasing renderer")
            self.renderer = None
        for name in ("_hud_vao", "_hud_prog", "_hud_tex", "_blit_vao", "_blit_prog"):
            obj = getattr(self, name)
            if obj is not None:
                obj.release()
                setattr(self, name, None)
        if self.ctx is not None:
            self.ctx.release()
            self.ctx = None

    def handle_resize(self) -> None:
        if not self.headless:
            w, h = pygame.display.get_window_size()
            self.window_size = (max(1, w), max(1, h))
        self._layout()

    def _layout(self) -> None:
        if self.window is None:
            return
        if self.headless:
            self.window_size = self.window.get_size()
        self.viewport = compute_viewport(self.window_size, integer_scaling=self.config.integer_scaling)
        self._drop_offscreen()

    def _drop_offscreen(self) -> None:
        for obj in self._offscreen.values():
            obj.release()
        self._offscreen = {}
        self._offscreen_key = None

    @property
    def supports_crt(self) -> bool:
        return True  # drawn by the HUD shader

    def rebuild_crt(self) -> None:
        pass

    def apply_config(self, reopen: bool) -> None:
        if reopen:
            self.open()
        else:
            self._layout()

    def settings_changed(self) -> None:
        """3D settings changed (MSAA, render scale, filters): rebuild what depends on them."""
        self._drop_offscreen()
        if self.renderer is not None:
            self.renderer.settings = self.settings
            for cache in (self.renderer.textures, self.renderer.sprite_textures):
                while cache:
                    _, value = cache.popitem(last=False)
                    cache.on_evict(value)

    # Frames -------------------------------------------------------------------------------------------
    def submit_3d(self, scene: Any, alpha: float) -> None:
        """Called by the flight scene while rendering: draw it in 3D under this frame's HUD."""
        self._frame = ("flight", scene, alpha)

    def submit_custom(self, draw: Any) -> None:
        """Draw ``draw(renderer, size)`` in 3D under this frame's HUD (the surface and descent views)."""
        self._frame = ("custom", draw, 0.0)

    def submit_title(self, t: float) -> None:
        """Called by the title screen: draw its 3D backdrop under the menu."""
        self._frame = ("title", t, 0.0)

    @property
    def hud_rect_window(self) -> tuple[int, int, int, int]:
        """The HUD viewport in window pixels, top-left origin."""
        v = self.viewport
        return v.x, v.y, v.w, v.h

    def _render_size(self) -> tuple[int, int]:
        scale = self.settings.render_scale
        return max(1, round(self.window_size[0] * scale)), max(1, round(self.window_size[1] * scale))

    def _targets(self) -> tuple[Any, Any]:
        """(framebuffer to draw the 3D view into, texture to blit from or None when drawing to the screen)."""
        import moderngl

        msaa = self.settings.msaa
        size = self._render_size()
        if msaa == 0 and size == tuple(self.window_size):
            self.msaa_active = 0
            return self.ctx.screen, None
        key = (size, msaa)
        if not self._offscreen or self._offscreen_key != key:
            self._drop_offscreen()
            color = self.ctx.texture(size, 3)
            color.filter = (moderngl.LINEAR, moderngl.LINEAR)
            resolve = self.ctx.framebuffer(color_attachments=[color])
            entries: dict[str, Any] = {"color": color, "resolve": resolve}
            samples = min(msaa, self.ctx.max_samples) if msaa else 0
            if samples:
                try:
                    entries["ms_color"] = self.ctx.renderbuffer(size, 3, samples=samples)
                    entries["ms_depth"] = self.ctx.depth_renderbuffer(size, samples=samples)
                    entries["ms"] = self.ctx.framebuffer(color_attachments=[entries["ms_color"]],
                                                         depth_attachment=entries["ms_depth"])
                except Exception:  # noqa: BLE001 - drivers without multisampled renderbuffers
                    log.warning("MSAA x%d unavailable; drawing without it", samples)
                    samples = 0
            if not samples:
                entries["depth"] = self.ctx.depth_renderbuffer(size)
                entries["draw"] = self.ctx.framebuffer(color_attachments=[color], depth_attachment=entries["depth"])
            self.msaa_active = samples
            self._offscreen = entries
            self._offscreen_key = key
        entries = self._offscreen
        return entries.get("ms", entries.get("draw")), entries["color"]

    def present(self) -> None:
        if self.headless or not self.gl_ready:
            self._frame = None
            return
        import time

        import moderngl

        ctx = self.ctx
        win_w, win_h = self.window_size
        frame, self._frame = self._frame, None
        if frame is not None:
            t0 = time.perf_counter()
            kind, subject, alpha = frame
            target, texture = self._targets()
            size = self._render_size() if texture is not None else (win_w, win_h)
            target.use()
            ctx.viewport = (0, 0, *size)
            if kind == "flight":
                camera = subject.camera
                camera.set_viewport((win_w, win_h), self.hud_rect_window)
                self.renderer.draw_flight(subject, camera.frame(alpha), alpha, size)
            elif kind == "custom":
                subject(self.renderer, size)
            else:
                if self._title is None:
                    from remastered.gfx.renderer import TitleBackdrop

                    self._title = TitleBackdrop()
                self._title.draw(self.renderer, subject, size)
            if texture is not None:
                if "ms" in self._offscreen:
                    ctx.copy_framebuffer(self._offscreen["resolve"], self._offscreen["ms"])
                ctx.screen.use()
                ctx.viewport = (0, 0, win_w, win_h)
                texture.use(location=0)
                self._blit_prog["u_tex"].value = 0
                ctx.disable(moderngl.BLEND | moderngl.DEPTH_TEST | moderngl.CULL_FACE)
                self._blit_vao.render(moderngl.TRIANGLES, vertices=3)
            self.last_3d_ms = (time.perf_counter() - t0) * 1000
        else:
            ctx.screen.use()
            ctx.viewport = (0, 0, win_w, win_h)
            ctx.clear(0.0, 0.0, 0.0, 1.0)
        # HUD pass: its own state (no depth, straight-alpha blending), aspect-correct viewport.
        ctx.screen.use()
        ctx.viewport = (0, 0, win_w, win_h)
        ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        self._hud_tex.write(pygame.image.tobytes(self.internal, "RGBA"))
        self._hud_tex.use(location=0)
        v = self.viewport
        x0, x1 = v.x / win_w * 2 - 1, (v.x + v.w) / win_w * 2 - 1
        y1, y0 = 1 - v.y / win_h * 2, 1 - (v.y + v.h) / win_h * 2
        prog = self._hud_prog
        prog["u_tex"].value = 0
        prog["u_rect"].value = (x0, y0, x1, y1)
        pixel_scale = v.w / INTERNAL_WIDTH
        crt = self.config.crt_enabled
        scan = self.config.crt_scanline_intensity if crt and pixel_scale >= 2 else 0.0
        vignette = 1.0 if crt and self.config.crt_vignette and self.config.quality != "low" else 0.0
        _set(prog, "u_scanlines", float(scan))
        _set(prog, "u_vignette", vignette)
        _set(prog, "u_size", (float(INTERNAL_WIDTH), float(INTERNAL_HEIGHT)))
        self._hud_vao.render(moderngl.TRIANGLE_STRIP, vertices=4)
        ctx.disable(moderngl.BLEND)
        if self.capture_next is not None:
            self._capture(self.capture_next)
            self.capture_next = None
        pygame.display.flip()

    def _capture(self, path: Path) -> None:
        w, h = self.window_size
        data = self.ctx.screen.read(viewport=(0, 0, w, h), components=3, alignment=1)
        image = pygame.image.frombytes(data, (w, h), "RGB", True)
        self.last_capture = image
        path.parent.mkdir(parents=True, exist_ok=True)
        pygame.image.save(image, str(path))
        log.info("Screenshot saved to %s", path)


def _set(prog: Any, name: str, value: Any) -> None:
    member = prog.get(name, None)
    if member is not None:
        member.value = value
