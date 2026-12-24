"""Planet surfaces and the landing descent in 3D.

:class:`Surface3DScene` is the original :class:`SurfaceScene`: same ``SurfaceSession`` rules
(walking speed, gravity, friction, impassable rock and water, hazards, vents, storms, tremors,
samples, structures, suit and recharging), same events, sounds, toasts and HUD. Only the picture
changes. The camera is a tilted :class:`Camera3D` following the explorer with the original's
stiffness and lookahead. The terrain is :mod:`remastered.gfx.terrain` with the original chunk art,
and the explorer, structures and deposits stand in it as their original sprites.

:class:`Landing3DScene` keeps the original descent (timing, background surface generation, veil,
streaks, panel) over a 3D fall towards the planet.
"""

from __future__ import annotations

import math

import pygame

from starbound_horizons.content.biomes import BIOMES
from starbound_horizons.core.rng import unit_float
from starbound_horizons.render.palette import PALETTE, UI
from starbound_horizons.render.sprites import translucent
from starbound_horizons.render.ui import draw_bar, draw_panel
from starbound_horizons.scenes.surface import LandingScene, SurfaceScene

from remastered.camera3d import Camera3D
from remastered.gfx.terrain import chunk_count, chunk_mesh

SURFACE_PITCH = math.radians(40.0)  # tilted further than flight: the relief is the point


def _gl_display(app):  # type: ignore[no-untyped-def]
    display = app.display
    return display if display is not None and getattr(display, "gl_ready", False) else None


class Surface3DScene(SurfaceScene):
    def __init__(self, *args, **kwargs) -> None:  # type: ignore[no-untyped-def]
        super().__init__(*args, **kwargs)
        settings = getattr(self.app, "remaster", None)
        fov = math.radians(settings.fov) if settings is not None else math.radians(50)
        width, height = self.view_size
        self.camera = Camera3D(width, height, lookahead=0.15, stiffness=9.0, fov=fov, pitch_override=SURFACE_PITCH)
        ex = self.session.explorer
        self.camera.snap_to(ex.pos.x, ex.pos.y)
        self._chunks: dict[tuple[int, int], tuple[list[float], list[int], pygame.Surface]] = {}
        n = chunk_count(self.map)
        self._keys = [(cx, cy) for cy in range(n) for cx in range(n)]

    # Terrain data (CPU) ----------------------------------------------------------------------------
    def chunk_keys(self) -> list[tuple[int, int]]:
        return self._keys

    def chunk_data(self, cx: int, cy: int):  # type: ignore[no-untyped-def]
        """Mesh and texture for a chunk, built on first request (the texture is the original chunk art)."""
        data = self._chunks.get((cx, cy))
        if data is None:
            verts, idx = chunk_mesh(self.map, cx, cy)
            art = self.renderer.chunks.get((cx, cy), lambda: self.renderer._make_chunk(cx, cy))
            data = (verts, idx, art)
            self._chunks[(cx, cy)] = data
        return data

    def prewarm_chunk(self) -> bool:
        """Called by the landing scene each step until it returns ``False``: build one missing chunk."""
        ex = self.session.explorer
        for key in sorted(self._keys, key=lambda k: abs((k[0] + 0.5) * 256 - ex.pos.x)
                          + abs((k[1] + 0.5) * 256 - ex.pos.y)):
            if key not in self._chunks:
                self.chunk_data(*key)
                return True
        return False

    def pause(self) -> None:
        from remastered.scenes.menus import RemasteredPauseScene

        self.app.scenes.push(RemasteredPauseScene(self.app))

    # Drawing ---------------------------------------------------------------------------------------------
    def render(self, surface: pygame.Surface, alpha: float) -> None:
        display = _gl_display(self.app)
        if display is None:
            super().render(surface, alpha)  # headless runs keep the original 2D picture
            return
        w, h = surface.get_size()
        surface.fill((0, 0, 0, 0))
        self.camera.set_viewport(tuple(display.window_size), display.hud_rect_window)
        view = self.camera.frame(alpha)
        display.submit_custom(lambda r, size: r.surface_painter.draw_surface(self, view, alpha, size))
        if self.tint is not None:
            if self._tint_surface is None or self._tint_surface.get_size() != (w, h):
                self._tint_surface = translucent((w, h), self.tint)
            surface.blit(self._tint_surface, (0, 0))
        cx, cy = self.camera.view_center(alpha)
        self._draw_hud(surface, cx - w / 2, cy - h / 2)
        if self.app.scenes.top is self:
            self.touch_hud.draw(surface, self.touch_contexts())


class Landing3DScene(LandingScene):
    def render(self, surface: pygame.Surface, alpha: float) -> None:
        display = _gl_display(self.app)
        if display is None:
            super().render(surface, alpha)
            return
        font = self.app.font
        assert font is not None
        w, h = surface.get_size()
        p = self.progress
        surface.fill((0, 0, 0, 0))
        reading = self.reading
        display.submit_custom(lambda r, size: r.surface_painter.draw_descent(reading, p, size))
        if p > 0.5:
            base = PALETTE[BIOMES[reading.profile.biomes[0].biome].colors[0]]
            veil = translucent((w, h), (*base, int(255 * min(1.0, (p - 0.5) * 2))))
            surface.blit(veil, (0, 0))
        for i in range(18):  # re-entry streaks, as in the original
            x = int(unit_float(i, 0x57) * w)
            y = int((unit_float(i, 0x58) * h + self.time * 420) % h)
            pygame.draw.line(surface, UI["text_bright"], (x, y), (x, y - 6 - int(10 * p)))
        draw_panel(surface, pygame.Rect(w // 2 - 110, h - 54, 220, 40), alpha=210)
        font.draw(surface, f"DESCENDING TO {reading.name.upper()}", (w // 2, h - 46), UI["title"], align="center")
        status = "SURVEYING LANDING ZONE" if not self.builder.done else "TOUCHDOWN"
        font.draw(surface, status, (w // 2, h - 34), UI["text_dim"], align="center")
        draw_bar(surface, pygame.Rect(w // 2 - 90, h - 24, 180, 5), p, UI["highlight"])
