"""Deterministic hashing and noise helpers.

Python's built-in ``hash`` is salted per process for strings, so procedural
content must never depend on it. These functions are pure and stable across
runs and platforms; procedural generation (starfields now, universe sectors
later) derives all randomness from them.
"""

from __future__ import annotations

import math
import random

_MASK64 = (1 << 64) - 1


def splitmix64(x: int) -> int:
    """One round of the SplitMix64 mixer: a fast, well-distributed 64-bit hash."""
    x = (x + 0x9E3779B97F4A7C15) & _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    return x ^ (x >> 31)


def hash_ints(*values: int) -> int:
    """Combine integers (e.g. seed and grid coordinates) into a stable 64-bit hash."""
    h = 0x2545F4914F6CDD1D
    for v in values:
        h = splitmix64(h ^ (v & _MASK64))
    return h


def string_seed(text: str) -> int:
    """Stable 64-bit integer seed derived from a string (FNV-1a)."""
    h = 0xCBF29CE484222325
    for byte in text.encode("utf-8"):
        h = ((h ^ byte) * 0x100000001B3) & _MASK64
    return h


def rng_for(*values: int) -> random.Random:
    """A ``random.Random`` deterministically seeded from integer coordinates."""
    return random.Random(hash_ints(*values))


def unit_float(*values: int) -> float:
    """Deterministic float in ``[0, 1)`` for the given integer coordinates."""
    return (hash_ints(*values) >> 11) / float(1 << 53)


def _smooth(t: float) -> float:
    return t * t * (3.0 - 2.0 * t)


def value_noise(seed: int, x: float, y: float) -> float:
    """Smooth 2D value noise in ``[0, 1)`` on a unit lattice."""
    x0 = math.floor(x)
    y0 = math.floor(y)
    tx = _smooth(x - x0)
    ty = _smooth(y - y0)
    a = unit_float(seed, x0, y0)
    b = unit_float(seed, x0 + 1, y0)
    c = unit_float(seed, x0, y0 + 1)
    d = unit_float(seed, x0 + 1, y0 + 1)
    top = a + (b - a) * tx
    bottom = c + (d - c) * tx
    return top + (bottom - top) * ty


def fractal_noise(seed: int, x: float, y: float, octaves: int = 4, persistence: float = 0.5) -> float:
    """Fractal (fBm) value noise normalised to ``[0, 1)``."""
    total = 0.0
    amplitude = 1.0
    frequency = 1.0
    norm = 0.0
    for octave in range(octaves):
        total += value_noise(seed + octave * 1013, x * frequency, y * frequency) * amplitude
        norm += amplitude
        amplitude *= persistence
        frequency *= 2.0
    return total / norm


def fractal_noise_grid(seed: int, x0: float, y0: float, width: int, height: int, step: float,
                       octaves: int = 4, persistence: float = 0.5) -> list[list[float]]:
    """Evaluate :func:`fractal_noise` on a regular grid, much faster than point-wise.

    Returns ``height`` rows of ``width`` values for points ``(x0 + i*step, y0 + j*step)``.
    Lattice corner values are hashed once per grid instead of four times per sample.
    Results are identical to calling :func:`fractal_noise` at each point.
    """
    result = [[0.0] * width for _ in range(height)]
    norm = 0.0
    amplitude = 1.0
    frequency = 1.0
    for octave in range(octaves):
        oseed = seed + octave * 1013
        lattice: dict[tuple[int, int], float] = {}
        xs = []
        for i in range(width):
            x = (x0 + i * step) * frequency
            fx = math.floor(x)
            xs.append((fx, _smooth(x - fx)))
        for j in range(height):
            y = (y0 + j * step) * frequency
            fy = math.floor(y)
            ty = _smooth(y - fy)
            row = result[j]
            for i, (fx, tx) in enumerate(xs):
                corners = []
                for cx, cy in ((fx, fy), (fx + 1, fy), (fx, fy + 1), (fx + 1, fy + 1)):
                    v = lattice.get((cx, cy))
                    if v is None:
                        v = unit_float(oseed, cx, cy)
                        lattice[(cx, cy)] = v
                    corners.append(v)
                a, b, c, d = corners
                top = a + (b - a) * tx
                bottom = c + (d - c) * tx
                row[i] += (top + (bottom - top) * ty) * amplitude
        norm += amplitude
        amplitude *= persistence
        frequency *= 2.0
    for row in result:
        for i in range(width):
            row[i] /= norm
    return result
