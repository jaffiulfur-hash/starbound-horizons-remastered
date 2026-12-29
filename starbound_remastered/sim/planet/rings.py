"""The rings of procedural gas giants: one definition for every view.

About a third of the galaxy's gas giants have rings (``PlanetProfile.has_rings``). The galaxy view draws
them with a procedural shader (``gfx.shaders.DISC_FS``) and six-axis flight with the Solar System's ring
shader, which wants a ``sim.sol.bodies.Rings``: radial bands of optical depth and brightness. Both take
their extent, plane, colours and gaps from here, so a ringed world looks the same from the galaxy's plane
and from one of its moons.

The rings lie in the planet's equatorial plane and run from ``INNER`` to ``OUTER`` planet radii. Across
that span (``t`` from 0 at the inner edge to 1 at the outer) they fade in over ``EDGE_IN``, fade out from
``EDGE_OUT``, and have a wide gap at ``GAP`` and a fainter one at ``MINOR_GAP``.
"""

from __future__ import annotations

import math

from starbound_remastered.core.rng import rng_for
from starbound_remastered.sim.sol.bodies import Rings
from starbound_remastered.ui.theme import linear

INNER = 1.35  # planet radii
OUTER = 2.25
EDGE_IN = 0.08
EDGE_OUT = 0.85
GAP = 0.62
GAP_HALF_WIDTH = 0.03
MINOR_GAP = 0.30
MINOR_GAP_HALF_WIDTH = 0.025
MINOR_GAP_DEPTH = 0.4  # share of the light the fainter gap lets through that the rings would have stopped
PALETTES: tuple[tuple[str, str], ...] = (("sand", "clay"), ("silver", "slate"), ("ice", "sky"))
#: The galaxy view's mean opacity where the rings are densest (``DISC_FS``: 0.85 x (0.15 + 0.75 <bands²>)).
MEAN_OPACITY = 0.36


def palette(seed: int) -> tuple[str, str]:
    """The two palette colours a world's rings are banded in."""
    return rng_for(seed, 0x2146).choice(PALETTES)


def span(radius: float) -> tuple[float, float]:
    """Inner and outer radius of the rings of a world of ``radius`` (same unit)."""
    return radius * INNER, radius * OUTER


def profile(t: float) -> float:
    """How dense the rings are at ``t`` across their span, 0 to 1 (the shader's envelope, without its fine
    bands)."""
    if not 0.0 < t < 1.0:
        return 0.0
    edge = min(1.0, t / EDGE_IN) * min(1.0, (1.0 - t) / (1.0 - EDGE_OUT))
    gap = min(1.0, abs(t - GAP) / GAP_HALF_WIDTH)
    minor = (1.0 - MINOR_GAP_DEPTH) + MINOR_GAP_DEPTH * min(1.0, abs(t - MINOR_GAP) / MINOR_GAP_HALF_WIDTH)
    return edge * gap * minor


def design(seed: int, radius: float, steps: int = 48) -> Rings:
    """The rings of the ringed world with this ``seed`` and ``radius`` (m), as six-axis flight draws them."""
    inner, outer = span(radius)
    tau_full = -math.log(1.0 - MEAN_OPACITY)
    bands = []
    for i in range(steps):
        density = profile((i + 0.5) / steps)
        lo = inner + (outer - inner) * i / steps
        hi = inner + (outer - inner) * (i + 1) / steps
        bands.append((lo, hi, tau_full * density, 0.75 + 0.25 * density))
    a, b = (linear(name) for name in palette(seed))
    colour = tuple(math.sqrt((x + y) / 2.0) for x, y in zip(a, b))  # the mean, lifted: these rings are ice-bright
    return Rings(tuple(bands), colour)  # type: ignore[arg-type]
