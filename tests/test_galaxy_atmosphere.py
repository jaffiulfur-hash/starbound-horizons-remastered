"""The air of worlds in the galaxy view (``shaders.ATMO_FS``): single scattering through a shell, on a GPU."""

from __future__ import annotations

import struct

import pytest

from starbound_remastered.gfx import shaders

SIZE = 96
SPAN = 1.2  # the picture covers -SPAN..SPAN planet radii, on the plane through the planet facing the eye
PLANE_VS = """
#version 330 core
out vec3 v_pos;
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2) * 2.0 - 1.0;
    v_pos = vec3(p * %s, 0.0);
    gl_Position = vec4(p, 0.0, 1.0);
}
""" % SPAN


@pytest.fixture(scope="module")
def ctx():  # type: ignore[no-untyped-def]
    moderngl = pytest.importorskip("moderngl")
    try:
        context = moderngl.create_standalone_context(require=330)
    except Exception as exc:  # noqa: BLE001 - no GPU or driver here
        pytest.skip(f"no OpenGL 3.3 context: {exc}")
    yield context
    context.release()


@pytest.fixture()
def air(ctx):  # type: ignore[no-untyped-def]
    prog = ctx.program(vertex_shader=PLANE_VS, fragment_shader=shaders.ATMO_FS)
    out = ctx.texture((SIZE, SIZE), 4, dtype="f4")
    fbo = ctx.framebuffer(color_attachments=[out])
    vao = ctx.vertex_array(prog, [])
    base = {"u_eye": (0.0, 0.0, 40.0), "u_centre": (0.0, 0.0, 0.0), "u_planet_radius": 1.0, "u_density": 1.0,
            "u_atmo": (0.1, 0.25, 0.6), "u_light_color": (3.0, 3.0, 3.0), "u_light_dir": (1.0, 0.0, 0.0)}

    def draw(**changes):  # type: ignore[no-untyped-def]
        for name, value in {**base, **changes}.items():
            prog[name].value = value
        fbo.use()
        fbo.clear(0.0, 0.0, 0.0, 0.0)
        vao.render(vertices=3)
        raw = fbo.read(components=4, dtype="f4")

        def at(x: float, y: float) -> tuple[float, float, float]:
            col, row = int((x / SPAN * 0.5 + 0.5) * SIZE), int((y / SPAN * 0.5 + 0.5) * SIZE)
            return struct.unpack_from("3f", raw, (row * SIZE + col) * 16)

        return at

    yield draw
    for obj in (fbo, out, vao, prog):
        obj.release()


LIMB = (1.0 + shaders.ATMO_SHELL) / 2  # in the air just above the ground


def test_the_limb_glows_on_the_day_side_and_not_at_night(air) -> None:  # type: ignore[no-untyped-def]
    at = air()  # the star to the right
    day, night, outside = at(LIMB, 0.0), at(-LIMB, 0.0), at(1.15, 0.0)
    assert outside == (0.0, 0.0, 0.0)  # nothing beyond the shell
    assert max(day) > 0.02 and max(night) < 0.02 * max(day)  # the planet's shadow keeps the night limb dark
    assert day[2] > day[1] > day[0]  # the air's own colour where the light comes straight down
    pole = at(0.0, LIMB)  # the terminator, seen edge on
    assert 0.0 < max(pole) < max(day)


def test_no_air_no_glow_and_more_air_more_glow(air) -> None:  # type: ignore[no-untyped-def]
    assert max(air(u_density=0.0)(LIMB, 0.0)) == 0.0
    thin, thick = air(u_density=0.5)(LIMB, 0.0), air(u_density=1.5)(LIMB, 0.0)
    assert sum(thick) > sum(thin) > 0.0


def test_sunsets_take_the_airs_complementary_colour(air) -> None:  # type: ignore[no-untyped-def]
    """Light that grazes through a lot of air has lost what the air scatters most: blue air, red sunsets."""
    overhead = air()(LIMB, 0.0)
    # The star a few degrees behind the limb we look at: its light skims the ground to reach that air.
    grazing = air(u_light_dir=(0.10, 0.0, -1.0))(LIMB, 0.0)
    assert max(grazing) > 0.0
    assert grazing[0] / grazing[2] > 2.0 * overhead[0] / overhead[2]


def test_the_star_behind_the_planet_lights_a_ring_of_air(air) -> None:  # type: ignore[no-untyped-def]
    at = air(u_light_dir=(0.0, 0.0, -1.0))  # seen from the night side
    assert max(at(LIMB, 0.0)) > 0.0 and max(at(-LIMB, 0.0)) > 0.0 and max(at(0.0, LIMB)) > 0.0
    assert at(0.0, 0.0) == (0.0, 0.0, 0.0)  # and none over the dark disc
