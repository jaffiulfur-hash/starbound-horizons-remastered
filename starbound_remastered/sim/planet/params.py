"""A world's look, from its profile: the parameters the planet maps are baked with (``gfx.planetmaps``) and
the surface is generated from (``sim.planet.shape``), so the planet seen from orbit and the ground walked
on are the same."""

from __future__ import annotations

import math
from typing import Any

from starbound_remastered.content.biomes import BIOMES
from starbound_remastered.ui.theme import PALETTE, lerp_color, linear

PLANET_KINDS = {"rocky": 0, "desert": 1, "oceanic": 2, "volcanic": 3, "frozen": 4, "gaseous": 5}
ATMO_COLORS = {"breathable": (110, 170, 255), "thin": (150, 180, 220), "toxic": (190, 210, 90),
               "corrosive": (240, 150, 70), "dense": (240, 210, 150), "none": None}
CLOUDS = {"none": 0.0, "thin": 0.12, "breathable": 0.42, "toxic": 0.55, "corrosive": 0.5, "dense": 0.72}

_PARAMS_CACHE: dict[tuple, dict[str, Any]] = {}


def planet_params(profile: Any, seed: int) -> dict[str, Any]:
    """Shader parameters for a world, from its profile (biomes, atmosphere, type). Cached per world."""
    key = (seed, profile.planet_type, profile.atmosphere.kind, tuple(b.biome for b in profile.biomes))
    cached = _PARAMS_CACHE.get(key)
    if cached is not None:
        return cached
    kind = profile.planet_type
    shares = sorted(profile.biomes, key=lambda b: -b.coverage)
    defs = [BIOMES[b.biome] for b in shares] or [BIOMES[next(iter(BIOMES))]]
    first = defs[0]
    second = defs[1] if len(defs) > 1 else first
    c0, c1 = linear(first.colors[0]), linear(first.colors[1])
    c2 = linear(second.colors[0])
    has_water = any("water" in d.features for d in defs)
    if kind == "oceanic":
        water, c3 = 0.58, linear("indigo")
    elif has_water:
        water, c3 = 0.3, linear("sky", 0.8)
    else:
        water, c3 = 0.0, linear(second.colors[1])
    if kind == "gaseous":
        c3 = linear(lerp_color(PALETTE[first.colors[0]], PALETTE["white"], 0.4))
    atmo_kind = profile.atmosphere.kind
    atmo_rgb = ATMO_COLORS.get(atmo_kind)
    if kind == "gaseous":
        atmo_rgb = lerp_color(PALETTE[first.colors[0]], (200, 220, 255), 0.5)
    pressure = getattr(profile.atmosphere, "pressure", 0.0)
    strength = 0.0 if atmo_rgb is None else min(1.0, 0.35 + 0.35 * math.sqrt(max(pressure, 0.0)))
    params = {
        "kind": PLANET_KINDS.get(kind, 0),
        "colors": (c0, c1, c2, c3),
        "water": water,
        "clouds": 0.0 if kind == "gaseous" else CLOUDS.get(atmo_kind, 0.0),
        "atmo": linear(atmo_rgb, 0.6) if atmo_rgb else (0.0, 0.0, 0.0),
        "atmo_strength": strength,
        "seed": float(seed % 1000) * 0.173,
    }
    if len(_PARAMS_CACHE) > 4096:
        _PARAMS_CACHE.clear()
    _PARAMS_CACHE[key] = params
    return params
