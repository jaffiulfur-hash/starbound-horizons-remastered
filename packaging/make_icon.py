"""Draws the game's icon as PNGs: a lit, banded, ringed planet, a moon and a ship under thrust, on deep space.

Run from the project root: ``.venv/bin/python packaging/make_icon.py``. Writes
``starbound_remastered/assets/icon.png`` (512 px: the window icon and the 512 px menu icon) and
``packaging/icon-256.png``.

The planet and its rings are rendered per pixel with numpy: a lit sphere with a soft day/night terminator,
an atmosphere rim and cloud bands; rings with gaps, tilted, passing behind the planet at the back and in
front of it at the front, with the planet's shadow falling across the back of the rings.
"""

import math
from pathlib import Path

import numpy as np
import pygame

SIZE = 512
SS = 3  # supersampling
LIGHT = np.array([-0.55, -0.62, 0.56])  # towards the light: upper left, in front
LIGHT = LIGHT / np.linalg.norm(LIGHT)


def smoothstep(a: float, b: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def over(dst: np.ndarray, rgb: np.ndarray, alpha: np.ndarray) -> None:
    """Paints premultiplied-free ``rgb`` with ``alpha`` over ``dst`` (both float, HxWx3 / HxW)."""
    dst[...] = dst * (1 - alpha[..., None]) + rgb * alpha[..., None]


def render() -> np.ndarray:
    n = SIZE * SS
    y, x = np.mgrid[0:n, 0:n].astype(np.float64) / n  # 0..1
    img = np.zeros((n, n, 3))
    # Deep space: a dark blue tile with a violet nebula glow and stars.
    img[...] = np.array([0.03, 0.045, 0.11])
    neb = np.exp(-(((x - 0.7) / 0.32) ** 2 + ((y - 0.3) / 0.26) ** 2))
    neb2 = np.exp(-(((x - 0.2) / 0.25) ** 2 + ((y - 0.85) / 0.18) ** 2))
    img += neb[..., None] * np.array([0.22, 0.10, 0.34]) + neb2[..., None] * np.array([0.04, 0.10, 0.22])
    rng = np.random.default_rng(7)
    for _ in range(150):
        sx, sy = rng.uniform(0.05, 0.95, 2)
        r = rng.uniform(0.6, 2.0) / SIZE
        b = rng.uniform(0.5, 1.0)
        star = np.exp(-(((x - sx) ** 2 + (y - sy) ** 2) / (r * r)))
        img += star[..., None] * np.array([0.85, 0.9, 1.0]) * b

    # The planet.
    cx, cy, pr = 0.47, 0.53, 0.235
    px, py = (x - cx) / pr, (y - cy) / pr
    d2 = px * px + py * py
    nz = np.sqrt(np.clip(1 - d2, 0, 1))
    lam = px * LIGHT[0] + py * LIGHT[1] + nz * LIGHT[2]
    day = smoothstep(-0.12, 0.35, lam)  # soft terminator
    # Bands by latitude, gently warped, plus a storm.
    lat = py + 0.06 * np.sin(px * 5.0 + py * 3.0)
    bands = 0.5 + 0.5 * np.sin(lat * 13.0) * 0.6 + 0.2 * np.sin(lat * 31.0 + 1.3)
    c1, c2 = np.array([0.93, 0.66, 0.42]), np.array([0.70, 0.38, 0.22])
    base = c1 * (1 - bands[..., None]) + c2 * bands[..., None]
    storm = np.exp(-(((px + 0.25) / 0.16) ** 2 + ((py - 0.32) / 0.08) ** 2))
    base = base * (1 - 0.5 * storm[..., None]) + np.array([0.98, 0.85, 0.7]) * 0.5 * storm[..., None]
    lit = base * (0.05 + 1.05 * day[..., None])
    spec = np.clip(lam, 0, 1) ** 24 * 0.25  # a soft highlight
    rim = (1 - nz) ** 3 * (0.35 + 0.65 * day)  # the atmosphere at the limb, brightest on the day side
    planet_rgb = lit + spec[..., None] + rim[..., None] * np.array([0.55, 0.75, 1.0]) * 0.8
    edge = smoothstep(1.0, 1.0 - 2.5 / (pr * n), np.sqrt(d2))  # anti-aliased disc
    # The atmosphere's glow just outside the disc.
    halo = np.exp(-((np.sqrt(d2) - 1) * pr * n / (5.0 * SS)) ** 2) * (np.sqrt(d2) > 1)
    halo_day = 0.3 + 0.7 * np.clip((px * LIGHT[0] + py * LIGHT[1]) / 0.8 + 0.5, 0, 1)  # brighter by day

    # The rings: an ellipse tilted in the image; front half below the planet's centre line (in ring space).
    tilt = math.radians(-16)
    rx = (x - cx) * math.cos(tilt) - (y - cy) * math.sin(tilt)
    ry = (x - cx) * math.sin(tilt) + (y - cy) * math.cos(tilt)
    squash = 0.27
    rr = np.sqrt(rx * rx + (ry / squash) ** 2) / pr  # radius in the ring plane, in planet radii
    inner, outer = 1.32, 2.15
    ring_a = smoothstep(inner - 0.02, inner + 0.03, rr) * (1 - smoothstep(outer - 0.05, outer, rr))
    ring_a *= 0.55 + 0.45 * np.sin(rr * 38.0) ** 2  # ringlets
    ring_a *= 1 - 0.85 * np.exp(-((rr - 1.78) / 0.035) ** 2)  # the big gap
    ring_rgb = np.array([0.78, 0.88, 1.0]) * (0.6 + 0.4 * np.cos(rr * 7.0))[..., None]
    front = ry > 0
    # The planet's shadow on the back of the rings (the light comes from the upper left, in front).
    shadow = (~front) & (rx > 0.0) & (np.abs(ry / squash) < pr * 1.0)
    ring_rgb = ring_rgb * np.where(shadow, 0.25, 1.0)[..., None]
    ring_lit = 0.55 + 0.45 * smoothstep(-0.2, 0.2, -rx / pr)  # brighter towards the sun

    back_a = ring_a * (~front) * (1 - edge)  # hidden behind the planet's disc
    img += (halo * 0.35 * halo_day)[..., None] * np.array([0.45, 0.65, 1.0])
    over(img, ring_rgb * ring_lit[..., None], back_a * 0.9)
    over(img, planet_rgb, edge)
    over(img, ring_rgb * ring_lit[..., None], ring_a * front * 0.92)

    # A small moon, lit from the same side.
    mx, my, mr = 0.80, 0.20, 0.052
    mpx, mpy = (x - mx) / mr, (y - my) / mr
    md2 = mpx * mpx + mpy * mpy
    mnz = np.sqrt(np.clip(1 - md2, 0, 1))
    mlam = mpx * LIGHT[0] + mpy * LIGHT[1] + mnz * LIGHT[2]
    moon_rgb = np.array([0.85, 0.87, 0.95]) * (0.04 + smoothstep(-0.1, 0.4, mlam))[..., None]
    over(img, moon_rgb, smoothstep(1.0, 1.0 - 2.5 / (mr * n), np.sqrt(md2)))

    # The tile's rounded corners.
    corner = 0.2
    qx = np.clip(np.abs(x - 0.5) - (0.5 - corner), 0, None)
    qy = np.clip(np.abs(y - 0.5) - (0.5 - corner), 0, None)
    dist = np.sqrt(qx * qx + qy * qy) - corner
    alpha = smoothstep(0.0, -1.5 / SIZE, dist)
    rgba = np.dstack([np.clip(img, 0, 1), alpha])
    return rgba


def draw_ship(surface: pygame.Surface) -> None:
    """The ship climbing away up and to the right, its exhaust flowing from the notch in its tail."""
    n = surface.get_width()
    layer = pygame.Surface((n, n), pygame.SRCALPHA)
    sx, sy, k = n * 0.75, n * 0.74, n * 0.07
    a = math.radians(-38)

    def p(u: float, v: float) -> tuple[float, float]:
        return (sx + u * math.cos(a) - v * math.sin(a), sy + u * math.sin(a) + v * math.cos(a))

    nose, left, notch, right = p(k, 0), p(-k, -k * 0.78), p(-k * 0.5, 0), p(-k, k * 0.78)
    # Exhaust: soft glow, then hot layers, all rooted inside the tail notch so the flame touches the hull.
    for i in range(14, 0, -1):
        t = i / 14
        glow = pygame.Surface((n, n), pygame.SRCALPHA)
        length = k * (0.9 + 1.5 * t)
        width = k * (0.18 + 0.32 * t)
        pts = [p(-k * 0.35, -width), p(-k * 0.35 - length, 0), p(-k * 0.35, width)]
        col = (255, int(120 + 110 * (1 - t)), int(40 + 160 * (1 - t) ** 2), int(28 + 30 * (1 - t)))
        pygame.draw.polygon(glow, col, pts)
        layer.blit(glow, (0, 0))
    pygame.draw.polygon(layer, (255, 250, 230, 255), [p(-k * 0.4, -k * 0.12), p(-k * 1.25, 0), p(-k * 0.4, k * 0.12)])
    # The hull, with a lit and a shaded half, drawn over the root of the flame.
    pygame.draw.polygon(layer, (236, 242, 255, 255), [nose, left, notch])
    pygame.draw.polygon(layer, (150, 165, 200, 255), [nose, notch, right])
    pygame.draw.polygon(layer, (90, 200, 255, 255), [p(k * 0.45, 0), p(k * 0.05, -k * 0.12), p(k * 0.05, k * 0.05)])
    surface.blit(layer, (0, 0))


def main() -> None:
    pygame.init()
    root = Path(__file__).resolve().parents[1]
    rgba = (render() * 255).astype(np.uint8)
    n = rgba.shape[0]
    big = pygame.image.frombuffer(np.ascontiguousarray(rgba).tobytes(), (n, n), "RGBA").copy()
    draw_ship(big)
    # Keep the ship inside the rounded tile.
    mask = pygame.image.frombuffer(np.ascontiguousarray(
        np.dstack([np.full(rgba.shape[:2] + (3,), 255, np.uint8), rgba[..., 3]])).tobytes(), (n, n), "RGBA")
    big.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
    icon = pygame.transform.smoothscale(big, (SIZE, SIZE))
    pygame.image.save(icon, str(root / "starbound_remastered/assets/icon.png"))
    pygame.image.save(pygame.transform.smoothscale(icon, (256, 256)), str(root / "packaging/icon-256.png"))


if __name__ == "__main__":
    main()
