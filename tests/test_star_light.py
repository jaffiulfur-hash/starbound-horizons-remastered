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


def test_the_heliosphere_sets_every_uniform_its_shader_declares() -> None:
    """The particles' clock was once lost behind a comment on the line above it, and the wind stood still:
    every uniform the particle shader declares must be a key the renderer really passes (comments don't count)."""
    import inspect
    import io
    import re
    import tokenize

    from starbound_remastered.gfx import starfx
    from starbound_remastered.gfx.renderer import Renderer

    declared = set(re.findall(r"^uniform \w+ (u_\w+)", starfx.PARTICLE_VS + starfx.PARTICLE_FS, re.M))
    assert "u_time" in declared and len(declared) >= 16
    source = inspect.getsource(Renderer.heliosphere)
    strings = {token.string.strip("\"'") for token in tokenize.generate_tokens(io.StringIO(source).readline)
               if token.type == tokenize.STRING}
    per_frame = {"u_vp", "u_eye"}  # set for every program when the frame begins
    assert declared - per_frame <= strings, sorted(declared - per_frame - strings)
