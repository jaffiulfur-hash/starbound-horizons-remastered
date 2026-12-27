"""The light on the ship comes from the nearest star that reaches it, whatever other stars are near."""

import pytest

from starbound_remastered.gfx.space import SpaceView


def test_a_star_without_planets_does_not_break_the_light():
    near = (0.0, 0.0, 1000.0, (2.0, 2.0, 2.0))
    bare = (5000.0, 0.0, 0.0, (9.0, 9.0, 9.0))  # no planets: it reaches nowhere
    alone = SpaceView._light_at([near], 900.0, 0.0)
    assert SpaceView._light_at([near, bare], 900.0, 0.0) == alone == SpaceView._light_at([bare, near], 900.0, 0.0)
    assert alone[1][0] == pytest.approx(2.0 * 0.35)
    assert SpaceView._light_at([bare], 0.0, 0.0)[1] == (1.3, 1.4, 1.7)  # between the stars
