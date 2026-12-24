"""The flight scene in 3D.

:class:`Flight3DScene` is the original :class:`GameplayScene` with a different picture: the same
``SpaceWorld`` simulation, input handling, sounds, notifications, docking, landing, combat, missions,
saving and menus, but the world is drawn by :mod:`remastered.gfx.renderer`, and the HUD and labels
(the original drawing code) are projected through :class:`~remastered.camera3d.Camera3D`.

Remaster-only keys (raw key events, so they never collide with rebindable flight actions):
* V: switch between the overhead camera (the original's north-up view) and the chase camera
* C: recentre the chase camera behind the ship
"""

from __future__ import annotations

import math

import pygame
from pygame.math import Vector2

from starbound_horizons.render.palette import PALETTE, UI, Color
from starbound_horizons.render.ui import draw_bar
from starbound_horizons.scenes.gameplay import JUMP_FLASH, GameplayScene, LabelLayout
from starbound_horizons.sim.missions import RESCUE_SECONDS
from starbound_horizons.sim.survival import REPAIR_SECONDS

from remastered.camera3d import Camera3D

#: Visual bank into turns (radians at full turn rate) and how fast it follows (per second).
BANK_ANGLE = 0.5
BANK_RATE = 6.0
CAMERA_KEY = pygame.K_v
RECENTER_KEY = pygame.K_c


class Flight3DScene(GameplayScene):
    def __init__(self, app, seed: int, world=None) -> None:  # type: ignore[no-untyped-def]
        super().__init__(app, seed, world)
        settings = getattr(app, "remaster", None)
        mode = settings.camera_mode if settings is not None else "overhead"
        fov = math.radians(settings.fov) if settings is not None else math.radians(50)
        width, height = self.view_size
        self.camera = Camera3D(width, height, mode=mode, fov=fov)
        ship = self.world.ship
        self.camera.snap_to(ship.pos.x, ship.pos.y)
        self.camera.recenter(ship.angle)
        self.bank = 0.0
        self.prev_bank = 0.0

    # Simulation-rate updates (visual only) ------------------------------------------------------------
    def update(self, dt: float) -> None:
        super().update(dt)
        ship = self.world.ship
        self.camera.follow_heading(ship.angle, dt)
        turn = (ship.angle - ship.prev_angle + math.pi) % (2 * math.pi) - math.pi
        rate = turn / dt / ship.spec.turn_rate if dt > 0 else 0.0
        goal = -max(-1.0, min(1.0, rate)) * BANK_ANGLE
        self.prev_bank = self.bank
        self.bank += (goal - self.bank) * (1.0 - math.exp(-BANK_RATE * dt))

    def _prewarm_one_sprite(self) -> None:
        """The original pre-builds 2D sprites here; the 3D view builds its meshes on first use instead."""

    # Input ------------------------------------------------------------------------------------------------
    def handle_event(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.KEYDOWN and event.key == CAMERA_KEY:
            self.toggle_camera()
            return True
        if event.type == pygame.KEYDOWN and event.key == RECENTER_KEY:
            self.camera.recenter(self.world.ship.angle)
            self.notify("CAMERA RECENTRED", UI["text_dim"])
            return True
        return super().handle_event(event)

    def toggle_camera(self) -> None:
        mode = "chase" if self.camera.mode == "overhead" else "overhead"
        self.camera.set_mode(mode, self.world.ship.angle)
        settings = getattr(self.app, "remaster", None)
        if settings is not None:
            settings.camera_mode = mode
            self.app.save_remaster_settings()
        self.notify(f"CAMERA: {mode.upper()}  (V TO SWITCH, C TO RECENTRE)", UI["text_dim"])

    def pause(self) -> None:
        from remastered.scenes.menus import RemasteredPauseScene

        self.app.scenes.push(RemasteredPauseScene(self.app))

    # Drawing ----------------------------------------------------------------------------------------------
    def render(self, surface: pygame.Surface, alpha: float) -> None:
        surface.fill((0, 0, 0, 0))
        display = self.app.display
        if display is not None and hasattr(display, "submit_3d"):
            self.camera.set_viewport(tuple(display.window_size), display.hud_rect_window)
            display.submit_3d(self, alpha)
        sectors = self.world.nearby_sectors()
        pois = [p for s in sectors for p in s.pois]
        systems = [s for sec in sectors for s in sec.systems]
        t = self.world.render_time(alpha)
        if self.world.mining_target is not None:
            self._draw_target_marker(surface, self.world.mining_target, alpha)
        self._draw_wreck_overlay(surface, alpha)
        self._draw_combat_overlay(surface, alpha)
        self._draw_ship_overlay(surface, alpha)
        self.labels = LabelLayout()
        self._scan_reading = self.world.nearest_world()
        self._scan_lines = self._scan_panel_lines(self._scan_reading) if self._scan_reading else []
        if self._scan_lines:
            self.labels.placed.append(self._scan_panel_rect(surface, self._scan_lines))
        self._draw_body_labels(surface, systems, t, alpha)
        self._draw_labels(surface, systems, pois, alpha)
        self._draw_hud(surface, alpha)
        if self.jump_flash > 0:
            veil = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
            veil.fill((*PALETTE["white"], round(255 * self.jump_flash / JUMP_FLASH)))
            surface.blit(veil, (0, 0))

    def _draw_wreck_overlay(self, surface: pygame.Surface, alpha: float) -> None:
        """Distress label and rescue progress (the wreck itself is a 3D model)."""
        font = self.app.font
        assert font is not None
        for mission in self.world.missions.active:
            if mission.kind != "rescue" or mission.target_pos is None or mission.progress >= RESCUE_SECONDS:
                continue
            x, y = mission.target_pos
            if not self.camera.is_visible(x, y, 20, alpha):
                continue
            sx, sy = self.camera.world_to_screen(x, y, alpha)
            font.draw(surface, f"DISTRESS: {mission.target_name}", (sx, sy + 12), UI["danger"], align="center",
                      shadow=(0, 0, 0))
            if mission.progress > 0:
                done = mission.progress / RESCUE_SECONDS
                pygame.draw.arc(surface, UI["good"], (sx - 16, sy - 16, 32, 32), 0, done * 2 * math.pi, 2)

    def _draw_combat_overlay(self, surface: pygame.Surface, alpha: float) -> None:
        """Target brackets and hull/shield bars over each hostile, as in the original."""
        for enemy in self.world.combat.enemies:
            pos = enemy.prev_pos.lerp(enemy.pos, alpha)
            if not self.camera.is_visible(pos.x, pos.y, 20, alpha):
                continue
            sx, sy = self.camera.world_to_screen(pos.x, pos.y, alpha)
            r = int(enemy.cls.radius) + 5
            color = UI["danger"] if enemy.hostile else PALETTE[enemy.color]
            for cx, cy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
                x, y = sx + cx * r, sy + cy * r
                pygame.draw.line(surface, color, (x, y), (x - cx * 3, y))
                pygame.draw.line(surface, color, (x, y), (x, y - cy * 3))
            if enemy.hull < enemy.max_hull or enemy.shield < enemy.max_shield:
                bar = pygame.Rect(sx - 10, sy - r - 6, 20, 3)
                draw_bar(surface, bar, enemy.hull / enemy.max_hull, UI["danger"])
                if enemy.max_shield > 0:
                    pygame.draw.line(surface, PALETTE["sky"], (bar.x, bar.y - 1),
                                     (bar.x + round(19 * enemy.shield / enemy.max_shield), bar.y - 1))

    def _draw_ship_overlay(self, surface: pygame.Surface, alpha: float) -> None:
        if not self.world.systems.repairing:
            return
        pos, _ = self.world.ship.interpolated(alpha)
        sx, sy = self.camera.world_to_screen(pos.x, pos.y, alpha)
        done = 1 - self.world.systems.repair_timer / REPAIR_SECONDS
        pygame.draw.arc(surface, UI["good"], (sx - 12, sy - 12, 24, 24), 0, done * 2 * math.pi, 1)

    def _draw_pointer(self, surface: pygame.Surface, target: Vector2, label: str, color: Color,
                      alpha: float, target_radius: float = 0.0) -> None:
        """The original edge arrow, with its direction taken through the camera's yaw."""
        if self.camera.is_visible(target.x, target.y, target_radius, alpha):
            return
        font = self.app.font
        assert font is not None
        cam_x, cam_y = self.camera.view_center(alpha)
        dx, dy = target.x - cam_x, target.y - cam_y
        if dx * dx + dy * dy < 1:
            return
        direction = Vector2(self.camera.screen_direction(dx, dy, alpha))
        width, height = surface.get_size()
        cx, cy = width / 2, height / 2
        margin_x, margin_y = 16, 46
        reach = min((cx - margin_x) / max(abs(direction.x), 1e-6), (cy - margin_y) / max(abs(direction.y), 1e-6))
        px, py = cx + direction.x * reach, cy + direction.y * reach
        tip = Vector2(px, py) + direction * 6
        side = Vector2(-direction.y, direction.x) * 4
        base = Vector2(px, py) - direction * 2
        pygame.draw.polygon(surface, color, [tip, base + side, base - side])
        text_w = font.text_width(label)
        if abs(direction.x) * (cy - margin_y) >= abs(direction.y) * (cx - margin_x):
            lx = px - 8 - text_w if direction.x > 0 else px + 8
            ly = py - 3
        else:
            lx = px - text_w / 2
            ly = py + 8 if direction.y < 0 else py - 16
        lx = max(2, min(width - text_w - 2, lx))
        rect = pygame.Rect(int(lx), int(ly), text_w, font.glyph_height + 1)
        for shift in (0, -10, 10, -20, 20, -30, 30):
            candidate = rect.move(0, shift)
            if candidate.collidelist(self._pointer_labels) == -1:
                rect = candidate
                break
        for block in self._hud_blocks:
            if rect.colliderect(block):
                rect.x = block.left - rect.w - 4 if rect.centerx > block.centerx else block.right + 4
        self._pointer_labels.append(rect)
        font.draw(surface, label, rect.topleft, color, shadow=(0, 0, 0))

    def diagnostics(self) -> list[str]:
        lines = super().diagnostics()[1:]  # the first line counts 2D sprites and background tiles
        display = self.app.display
        renderer = getattr(display, "renderer", None)
        if renderer is not None:
            lines.insert(0, f"3D {display.last_3d_ms:4.1f}MS  CALLS {renderer.draw_calls}  "
                            f"TRIS {renderer.triangles // 1000}K  MSAA {display.msaa_active}")
            lines.append(f"CAM {self.camera.mode.upper()}  RS {display.settings.render_scale:.2f}")
        return lines
