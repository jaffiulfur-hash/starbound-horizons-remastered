"""Night lights of the outposts on worlds with a station in orbit: which worlds have them, that both views are
told, and that the lights sit at the same seeded places."""

from __future__ import annotations

import math
import struct

import pytest

from starbound_remastered.gfx import shaders, solshaders
from starbound_remastered.sim.planet import system as planet_system
from starbound_remastered.sim.world import SpaceWorld


def home_with_outposts(max_seed: int = 60):  # type: ignore[no-untyped-def]
    for seed in range(1, max_seed):
        world = SpaceWorld(seed=seed)
        contents = world.system_contents(world.home)
        if contents.outpost_worlds():
            return world, contents
    raise AssertionError("no world with a station over it in any home system tried")


def test_worlds_with_a_station_over_solid_ground_have_outposts() -> None:
    seen_gas = False
    for seed in range(1, 40):
        world = SpaceWorld(seed=seed)
        contents = world.system_contents(world.home)
        settled = contents.outpost_worlds()
        hosts = {st.parent.id: st.parent for st in contents.stations if st.parent is not None}
        for pid, planet in hosts.items():
            gas = planet.profile.planet_type == "gaseous"
            seen_gas = seen_gas or gas
            assert (pid in settled) == (not gas)  # a station over a gas giant has nowhere to build
        assert settled <= set(hosts)  # and no world without a station is lit
        assert all(m.id not in settled for p in contents.planets for m in p.moons)
    assert seen_gas, "the sample never had a station over a gas giant: widen it"


def test_six_axis_flight_is_told_which_worlds_are_lit() -> None:
    world, contents = home_with_outposts()
    sid = planet_system.register_system(world.home, contents)
    settled = contents.outpost_worlds()
    movers = planet_system.REGISTRY[sid].movers
    for planet in contents.planets:
        if planet.profile is not None:
            assert movers[planet_system.gx(planet.id)].lights == (planet.id in settled)
            for moon in planet.moons:
                if moon.profile is not None:
                    assert not movers[planet_system.gx(moon.id)].lights


def test_both_views_draw_the_same_lights() -> None:
    assert shaders.OUTPOST_LIGHTS in shaders.PLANET_FS
    assert "outpost_lights(d, u_lights_seed)" in shaders.PLANET_FS
    assert "outpost_lights(md, u_glights_seed)" in solshaders.BODY_FS
    assert "__SITES__" not in shaders.OUTPOST_LIGHTS


# --- On a GPU ---------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def ctx():  # type: ignore[no-untyped-def]
    moderngl = pytest.importorskip("moderngl")
    try:
        context = moderngl.create_standalone_context(require=330)
    except Exception as exc:  # noqa: BLE001 - no GPU or driver here
        pytest.skip(f"no OpenGL 3.3 context: {exc}")
    yield context
    context.release()


PROBE_FS = "#version 330 core\n" + shaders.NOISE_TEX + shaders.OUTPOST_LIGHTS + """
uniform float u_seed;
uniform int u_site;    // >= 0: look at that site's centre; -1: scan the globe (x: longitude, y: latitude)
in vec2 v_uv;
out vec4 f_color;
void main() {
    vec3 d;
    if (u_site >= 0) {
        d = outpost_site(u_seed, u_site);
    } else {
        float lon = v_uv.x * 6.2831853, lat = (v_uv.y - 0.5) * 3.14159265;
        d = vec3(cos(lat) * cos(lon), sin(lat), cos(lat) * sin(lon));
    }
    f_color = vec4(outpost_lights(d, u_seed), d);
}
"""


def test_lights_cluster_at_a_few_seeded_sites(ctx) -> None:  # type: ignore[no-untyped-def]
    prog = ctx.program(vertex_shader=shaders.FULLSCREEN_VS, fragment_shader=PROBE_FS)
    n = shaders.NOISE3D_SIZE
    tex = ctx.texture3d((n, n, n), 1, struct.pack("f", 0.95) * n ** 3, dtype="f4")  # every block lit
    tex.use(0)
    prog["u_noise3d"].value = 0
    w, h = 512, 256
    out = ctx.texture((w, h), 4, dtype="f4")
    fbo = ctx.framebuffer(color_attachments=[out])
    vao = ctx.vertex_array(prog, [])

    def draw(seed: float, site: int) -> list[float]:
        prog["u_seed"].value = seed
        prog["u_site"].value = site
        fbo.use()
        vao.render(vertices=3)
        return list(struct.unpack(f"{w * h * 4}f", fbo.read(components=4, dtype="f4")))

    for site in range(shaders.OUTPOST_SITES):
        centre = draw(321.0, site)[:4]
        assert centre[0] > 0.9  # a settlement's centre is lit
        assert abs(centre[2]) <= 0.7001 and math.hypot(*centre[1:]) == pytest.approx(1.0, abs=1e-3)  # off the poles
    globe = draw(321.0, -1)
    lit = [globe[i] for i in range(0, len(globe), 4)]
    rows = [sum(lit[r * w:(r + 1) * w]) for r in range(h)]
    weights = [math.cos((r + 0.5) / h * math.pi - math.pi / 2) for r in range(h)]
    share = sum(x * k for x, k in zip(rows, weights)) / (w * sum(weights))
    assert 0.0005 < share < 0.02  # a few settlements, not a lit planet
    other = draw(322.0, -1)
    assert [other[i] for i in range(0, len(other), 4)] != lit  # another world, other places
    for obj in (fbo, out, vao, tex, prog):
        obj.release()
